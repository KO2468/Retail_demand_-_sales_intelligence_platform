"""Filtering, aggregation and metric maths over the project's result files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Literal

import numpy as np
import pandas as pd

from app.core.errors import BadRequestError
from app.schemas.common import DateRange, PageMeta
from app.schemas.forecast import DailyPoint, ForecastRow, ForecastSummary, GroupBreakdown
from app.schemas.validation import ErrorGroup, ValidationRow, ValidationSummary

GroupBy = Literal["store", "family", "date"]
SortField = Literal["date", "sales", "store_nbr", "family", "actual_sales", "predicted_sales", "absolute_error"]


@dataclass(frozen=True)
class QueryFilters:
    """The filter set a caller asked for, already parsed and validated."""

    store_nbr: tuple[int, ...] = ()
    family: tuple[str, ...] = ()
    start_date: date | None = None
    end_date: date | None = None
    family_search: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "store_nbr": list(self.store_nbr) or None,
            "family": list(self.family) or None,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "end_date": self.end_date.isoformat() if self.end_date else None,
            "family_search": self.family_search,
        }


def normalise_families(values: Iterable[str], known: Iterable[str]) -> tuple[str, ...]:
    """Accept any letter case and return the canonical family names."""
    lookup = {name.upper(): name for name in known}
    resolved: list[str] = []
    unknown: list[str] = []
    for raw in values:
        value = raw.strip()
        if not value:
            continue
        match = lookup.get(value.upper())
        if match is None:
            unknown.append(value)
        elif match not in resolved:
            resolved.append(match)
    if unknown:
        raise BadRequestError(
            "Unknown product family in the request.",
            details={"unknown": unknown, "hint": "Call /api/v1/meta/families for the full list."},
        )
    return tuple(resolved)


def validate_store_numbers(values: Iterable[int], known: Iterable[int]) -> tuple[int, ...]:
    known_set = set(known)
    resolved = sorted({int(value) for value in values})
    unknown = [value for value in resolved if value not in known_set]
    if unknown:
        raise BadRequestError(
            "Unknown store number in the request.",
            details={"unknown": unknown, "hint": "Call /api/v1/meta/stores for the full list."},
        )
    return tuple(resolved)


def validate_date_range(start: date | None, end: date | None) -> None:
    if start and end and start > end:
        raise BadRequestError(
            "start_date is after end_date.",
            details={"start_date": start.isoformat(), "end_date": end.isoformat()},
        )


def apply_filters(frame: pd.DataFrame, filters: QueryFilters, *, value_column: str = "sales") -> pd.DataFrame:
    mask = np.ones(len(frame), dtype=bool)
    if filters.store_nbr:
        mask &= frame["store_nbr"].isin(filters.store_nbr).to_numpy()
    if filters.family:
        mask &= frame["family"].isin(filters.family).to_numpy()
    if filters.start_date:
        mask &= (frame["date"] >= pd.Timestamp(filters.start_date)).to_numpy()
    if filters.end_date:
        mask &= (frame["date"] <= pd.Timestamp(filters.end_date)).to_numpy()
    if filters.family_search:
        mask &= frame["family"].str.contains(filters.family_search, case=False, regex=False).to_numpy()
    return frame.loc[mask]


def sort_frame(frame: pd.DataFrame, sort_by: str, order: str) -> pd.DataFrame:
    if sort_by not in frame.columns:
        raise BadRequestError(f"Cannot sort by '{sort_by}'.")
    ascending = order.lower() != "desc"
    return frame.sort_values([sort_by, "store_nbr", "family"], ascending=ascending, kind="mergesort")


def page_meta(total: int, returned: int, limit: int, offset: int) -> PageMeta:
    return PageMeta(total=total, returned=returned, limit=limit, offset=offset, has_more=offset + returned < total)


def date_range_of(frame: pd.DataFrame) -> DateRange:
    if frame.empty:
        return DateRange(start=None, end=None, days=0)
    return DateRange(
        start=frame["date"].min().date(),
        end=frame["date"].max().date(),
        days=int(frame["date"].nunique()),
    )


# --------------------------------------------------------------------- forecast
def forecast_rows(frame: pd.DataFrame) -> list[ForecastRow]:
    return [
        ForecastRow(id=int(row.id), date=row.date.date(), store_nbr=int(row.store_nbr), family=str(row.family), sales=round(float(row.sales), 4))
        for row in frame.itertuples(index=False)
    ]


def summarise_forecast(frame: pd.DataFrame) -> ForecastSummary:
    window = date_range_of(frame)
    total = float(frame["sales"].sum()) if not frame.empty else 0.0
    days = max(window.days, 1)
    rows = int(len(frame))
    return ForecastSummary(
        rows=rows,
        window=window,
        total_sales=round(total, 2),
        average_daily_sales=round(total / days, 2),
        average_per_store_family_day=round(total / rows, 4) if rows else 0.0,
        stores=int(frame["store_nbr"].nunique()) if rows else 0,
        families=int(frame["family"].nunique()) if rows else 0,
    )


def daily_forecast(frame: pd.DataFrame) -> list[DailyPoint]:
    if frame.empty:
        return []
    grouped = frame.groupby("date", as_index=False).agg(sales=("sales", "sum"), rows=("sales", "size"))
    return [
        DailyPoint(date=row.date.date(), sales=round(float(row.sales), 2), rows=int(row.rows))
        for row in grouped.itertuples(index=False)
    ]


def breakdown(frame: pd.DataFrame, group_by: GroupBy, value_column: str = "sales") -> list[GroupBreakdown]:
    if frame.empty:
        return []
    if group_by == "store":
        keys = frame["store_nbr"].astype(str)
    elif group_by == "family":
        keys = frame["family"]
    elif group_by == "date":
        keys = frame["date"].dt.strftime("%Y-%m-%d")
    else:
        raise BadRequestError("group_by must be one of: store, family, date.")

    grouped = frame.groupby(keys, as_index=False)[value_column].sum()
    total = float(grouped[value_column].sum()) or 1.0
    grouped = grouped.sort_values(value_column, ascending=False)
    return [
        GroupBreakdown(key=str(row[0]), sales=round(float(row[1]), 2), share_pct=round(float(row[1]) / total * 100, 2))
        for row in grouped.itertuples(index=False)
    ]


# ------------------------------------------------------------------- validation
def validation_rows(frame: pd.DataFrame) -> list[ValidationRow]:
    return [
        ValidationRow(
            id=int(row.id),
            date=row.date.date(),
            store_nbr=int(row.store_nbr),
            family=str(row.family),
            actual_sales=round(float(row.actual_sales), 4),
            predicted_sales=round(float(row.predicted_sales), 4),
            absolute_error=round(float(row.absolute_error), 4),
        )
        for row in frame.itertuples(index=False)
    ]


def summarise_validation(frame: pd.DataFrame) -> ValidationSummary:
    window = date_range_of(frame)
    if frame.empty:
        return ValidationSummary(
            rows=0,
            window=window,
            actual_sales=0.0,
            predicted_sales=0.0,
            mae=0.0,
            rmse=0.0,
            rmsle=0.0,
            bias_pct=0.0,
            zero_actual_rows=0,
        )

    actual = frame["actual_sales"].to_numpy(dtype=float)
    predicted = frame["predicted_sales"].to_numpy(dtype=float)
    errors = predicted - actual
    actual_total = float(actual.sum())
    predicted_total = float(predicted.sum())
    rmsle = float(np.sqrt(np.mean((np.log1p(np.clip(predicted, 0, None)) - np.log1p(np.clip(actual, 0, None))) ** 2)))

    return ValidationSummary(
        rows=int(len(frame)),
        window=window,
        actual_sales=round(actual_total, 2),
        predicted_sales=round(predicted_total, 2),
        mae=round(float(np.mean(np.abs(errors))), 4),
        rmse=round(float(np.sqrt(np.mean(errors**2))), 4),
        rmsle=round(rmsle, 4),
        bias_pct=round((predicted_total - actual_total) / actual_total * 100, 2) if actual_total else 0.0,
        zero_actual_rows=int((actual == 0).sum()),
    )


def validation_error_groups(frame: pd.DataFrame, group_by: GroupBy) -> list[ErrorGroup]:
    if frame.empty:
        return []
    if group_by == "store":
        keys = frame["store_nbr"].astype(str)
    elif group_by == "family":
        keys = frame["family"]
    elif group_by == "date":
        keys = frame["date"].dt.strftime("%Y-%m-%d")
    else:
        raise BadRequestError("group_by must be one of: store, family, date.")

    work = frame.assign(_key=keys)
    groups: list[ErrorGroup] = []
    for key, chunk in work.groupby("_key", sort=False):
        actual = chunk["actual_sales"].to_numpy(dtype=float)
        predicted = chunk["predicted_sales"].to_numpy(dtype=float)
        actual_total = float(actual.sum())
        rmsle = float(
            np.sqrt(np.mean((np.log1p(np.clip(predicted, 0, None)) - np.log1p(np.clip(actual, 0, None))) ** 2))
        )
        groups.append(
            ErrorGroup(
                key=str(key),
                mae=round(float(np.mean(np.abs(predicted - actual))), 4),
                rmsle=round(rmsle, 4),
                bias_pct=round((float(predicted.sum()) - actual_total) / actual_total * 100, 2) if actual_total else 0.0,
                rows=int(len(chunk)),
            )
        )
    return sorted(groups, key=lambda item: item.mae, reverse=True)
