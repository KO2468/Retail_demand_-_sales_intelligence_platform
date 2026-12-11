"""Feature engineering for new records.

This reproduces the notebook's feature block exactly, so a row built here has
the same meaning as a row the tuned LightGBM model was trained on:

* calendar features from the date,
* store metadata (city, state, type, cluster),
* a holiday count that respects national, regional and local holidays,
* oil price, carried forward onto every calendar day,
* sales lags of 16, 21 and 30 calendar days,
* rolling means of 7 and 30 days ending 16 days before the date,
* the average number of transactions for that store on that weekday.

Lags and rolling means are computed on a calendar, not on row position, because
train.csv has no 25 December rows: a row shift would reach one day too far back
around Christmas. History comes from cleaned/train.csv, and any record you send
with real sales joins that history, so chained forecasts work.
"""

from __future__ import annotations

import threading
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.core.logging import get_logger
from app.data.store import DatasetStore

logger = get_logger("app.features")

LAG_DAYS: tuple[int, ...] = (16, 21, 30)
ROLLING_WINDOWS: tuple[int, ...] = (7, 30)
ROLLING_SHIFT_DAYS = 16
PRODUCE_GAP_CUTOFF = pd.Timestamp("2016-01-01")

MODEL_FEATURES: list[str] = [
    "store_nbr",
    "family",
    "onpromotion",
    "city",
    "state",
    "type",
    "cluster",
    "is_holiday_count",
    "year",
    "month",
    "day",
    "dayofweek",
    "is_weekend",
    "sales_lag_16",
    "sales_lag_21",
    "sales_lag_30",
    "rolling_mean_7_lag16",
    "rolling_mean_30_lag16",
    "is_new_year",
    "avg_transactions_weekday",
]

EXTRA_FEATURES: list[str] = ["oil_price"]

FEATURE_CATALOG: list[dict[str, Any]] = [
    {
        "name": "store_nbr",
        "category": "identity",
        "description": "Store number, treated as a numeric identifier by the model.",
        "formula": "record.store_nbr",
        "used_by_final_model": True,
    },
    {
        "name": "family",
        "category": "identity",
        "description": "Product family, a categorical column in the model.",
        "formula": "record.family",
        "used_by_final_model": True,
    },
    {
        "name": "onpromotion",
        "category": "demand",
        "description": "How many items in that family were on promotion that day.",
        "formula": "record.onpromotion",
        "used_by_final_model": True,
    },
    {
        "name": "city",
        "category": "store",
        "description": "City of the store, joined from cleaned/stores.csv.",
        "formula": "stores[store_nbr].city",
        "used_by_final_model": True,
    },
    {
        "name": "state",
        "category": "store",
        "description": "State of the store, used to attach regional holidays.",
        "formula": "stores[store_nbr].state",
        "used_by_final_model": True,
    },
    {
        "name": "type",
        "category": "store",
        "description": "Store type A-E.",
        "formula": "stores[store_nbr].type",
        "used_by_final_model": True,
    },
    {
        "name": "cluster",
        "category": "store",
        "description": "Store cluster grouping similar stores.",
        "formula": "stores[store_nbr].cluster",
        "used_by_final_model": True,
    },
    {
        "name": "is_holiday_count",
        "category": "calendar",
        "description": "Number of holidays that apply to that store's city and state on that date. Transferred holidays and Work Day rows are excluded.",
        "formula": "national(date) + regional(date, state) + local(date, city)",
        "used_by_final_model": True,
    },
    {
        "name": "year",
        "category": "calendar",
        "description": "Calendar year.",
        "formula": "date.year",
        "used_by_final_model": True,
    },
    {
        "name": "month",
        "category": "calendar",
        "description": "Calendar month, 1-12.",
        "formula": "date.month",
        "used_by_final_model": True,
    },
    {
        "name": "day",
        "category": "calendar",
        "description": "Day of the month.",
        "formula": "date.day",
        "used_by_final_model": True,
    },
    {
        "name": "dayofweek",
        "category": "calendar",
        "description": "Day of week, Monday = 0.",
        "formula": "date.dayofweek",
        "used_by_final_model": True,
    },
    {
        "name": "is_weekend",
        "category": "calendar",
        "description": "1 for Saturday and Sunday, else 0.",
        "formula": "dayofweek in (5, 6)",
        "used_by_final_model": True,
    },
    {
        "name": "is_new_year",
        "category": "calendar",
        "description": "1 on 1 January, a day with a strong sales spike.",
        "formula": "month == 1 and day == 1",
        "used_by_final_model": True,
    },
    {
        "name": "sales_lag_16",
        "category": "lag",
        "description": "Sales for the same store and family 16 calendar days earlier. 16 days matches the forecast horizon.",
        "formula": "sales[date - 16 days]",
        "used_by_final_model": True,
    },
    {
        "name": "sales_lag_21",
        "category": "lag",
        "description": "Sales 21 calendar days earlier.",
        "formula": "sales[date - 21 days]",
        "used_by_final_model": True,
    },
    {
        "name": "sales_lag_30",
        "category": "lag",
        "description": "Sales 30 calendar days earlier.",
        "formula": "sales[date - 30 days]",
        "used_by_final_model": True,
    },
    {
        "name": "rolling_mean_7_lag16",
        "category": "rolling",
        "description": "Mean daily sales over the 7 days ending 16 days before the date.",
        "formula": "mean(sales[date-22 .. date-16])",
        "used_by_final_model": True,
    },
    {
        "name": "rolling_mean_30_lag16",
        "category": "rolling",
        "description": "Mean daily sales over the 30 days ending 16 days before the date.",
        "formula": "mean(sales[date-45 .. date-16])",
        "used_by_final_model": True,
    },
    {
        "name": "avg_transactions_weekday",
        "category": "store",
        "description": "Average number of transactions for that store on that weekday, using only transaction records dated before the row's date.",
        "formula": "mean(transactions[store, same weekday, date < row date])",
        "used_by_final_model": True,
    },
    {
        "name": "oil_price",
        "category": "macro",
        "description": "Daily oil price, forward filled. Returned for completeness; the final model dropped it because it was not a real driver.",
        "formula": "oil.csv dcoilwtico, forward filled",
        "used_by_final_model": False,
    },
]


class FeatureEngine:
    """Builds model-ready rows, with the heavy history cached after first use."""

    def __init__(self, store: DatasetStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._history: dict[tuple[int, str], pd.Series] | None = None
        self._holidays: dict[str, Any] | None = None
        self._transactions: pd.DataFrame | None = None
        self._transaction_fallback: float = 0.0
        self._oil: pd.Series | None = None
        self._stores: dict[int, dict[str, Any]] | None = None
        self._history_start: date | None = None
        self._history_end: date | None = None
        self._history_rows: int = 0

    # ---------------------------------------------------------------- history
    def warm_up(self) -> None:
        """Load the history once. Safe to call from several threads."""
        if self._history is not None:
            return
        with self._lock:
            if self._history is not None:
                return
            self._build_history()

    def _build_history(self) -> None:
        train = self._store.train
        logger.info("Building sales history from %s rows", f"{len(train):,}")

        produce_gap = (
            (train["family"] == "PRODUCE") & (train["sales"] == 0) & (train["date"] < PRODUCE_GAP_CUTOFF)
        )
        sales = train["sales"].astype("float64").where(~produce_gap)

        history: dict[tuple[int, str], pd.Series] = {}
        work = pd.DataFrame({"store_nbr": train["store_nbr"], "family": train["family"], "date": train["date"], "sales": sales})
        for (store_nbr, family), chunk in work.groupby(["store_nbr", "family"], sort=False):
            series = chunk.set_index("date")["sales"].sort_index()
            history[(int(store_nbr), str(family))] = series

        self._history = history
        self._history_rows = int(sales.notna().sum())
        self._history_start = train["date"].min().date()
        self._history_end = train["date"].max().date()
        logger.info("Sales history ready: %s store/family series", f"{len(history):,}")

    @property
    def history_info(self) -> dict[str, Any]:
        self.warm_up()
        return {
            "rows": self._history_rows,
            "start": self._history_start,
            "end": self._history_end,
            "series": len(self._history or {}),
        }

    # --------------------------------------------------------------- holidays
    @property
    def holidays(self) -> dict[str, Any]:
        if self._holidays is None:
            frame = self._store.holidays
            national = frame[frame["locale"] == "National"].groupby("date").size()
            regional = (
                frame[frame["locale"] == "Regional"].groupby(["date", "locale_name"]).size()
            )
            local = frame[frame["locale"] == "Local"].groupby(["date", "locale_name"]).size()
            self._holidays = {"national": national, "regional": regional, "local": local}
        return self._holidays

    @property
    def stores(self) -> dict[int, dict[str, Any]]:
        if self._stores is None:
            frame = self._store.stores
            self._stores = {
                int(row.store_nbr): {
                    "city": str(row.city),
                    "state": str(row.state),
                    "type": str(row.type),
                    "cluster": int(row.cluster),
                }
                for row in frame.itertuples(index=False)
            }
        return self._stores

    @property
    def oil(self) -> pd.Series:
        if self._oil is None:
            frame = self._store.oil
            self._oil = frame.set_index("date")["oil_price"]
        return self._oil

    @property
    def transactions(self) -> tuple[pd.DataFrame, float]:
        if self._transactions is None:
            frame = self._store.transactions.copy()
            frame["store_nbr"] = frame["store_nbr"].astype("int32")
            frame = frame.sort_values(["store_nbr", "dayofweek", "date"], kind="mergesort")
            frame["cum_transactions"] = frame.groupby(["store_nbr", "dayofweek"])["transactions"].cumsum()
            frame["cum_count"] = frame.groupby(["store_nbr", "dayofweek"]).cumcount() + 1
            frame["running_avg"] = frame["cum_transactions"] / frame["cum_count"]
            fallback = float(frame["running_avg"].median())
            self._transactions = frame
            self._transaction_fallback = fallback
        return self._transactions, self._transaction_fallback

    # ------------------------------------------------------------------ build
    def build(self, records: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Return the engineered frame plus a small info dict about the history used."""
        self.warm_up()

        frame = pd.DataFrame(records)
        frame["date"] = pd.to_datetime(frame["date"])
        frame["store_nbr"] = frame["store_nbr"].astype("int32")
        frame["family"] = frame["family"].astype(str)
        frame["onpromotion"] = frame["onpromotion"].fillna(0).astype("int64")
        if "sales" not in frame:
            frame["sales"] = np.nan
        frame["sales"] = pd.to_numeric(frame["sales"], errors="coerce")

        frame = self._add_store_metadata(frame)
        frame = self._add_calendar(frame)
        frame = self._add_holidays(frame)
        frame = self._add_oil(frame)
        frame = self._add_transaction_average(frame)
        frame = self._add_lags_and_rolling(frame)

        return frame, self.history_info

    def _add_store_metadata(self, frame: pd.DataFrame) -> pd.DataFrame:
        known = self.stores
        unknown = sorted({int(value) for value in frame["store_nbr"] if int(value) not in known})
        if unknown:
            from app.core.errors import BadRequestError

            raise BadRequestError(
                "Unknown store number in the request.",
                details={"unknown": unknown, "hint": "Call /api/v1/meta/stores for the full list."},
            )
        frame["city"] = frame["store_nbr"].map(lambda value: known[int(value)]["city"])
        frame["state"] = frame["store_nbr"].map(lambda value: known[int(value)]["state"])
        frame["type"] = frame["store_nbr"].map(lambda value: known[int(value)]["type"])
        frame["cluster"] = frame["store_nbr"].map(lambda value: known[int(value)]["cluster"]).astype("int64")
        return frame

    def _add_calendar(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame["year"] = frame["date"].dt.year
        frame["month"] = frame["date"].dt.month
        frame["day"] = frame["date"].dt.day
        frame["dayofweek"] = frame["date"].dt.dayofweek
        frame["is_weekend"] = frame["dayofweek"].isin([5, 6]).astype(int)
        frame["is_new_year"] = ((frame["month"] == 1) & (frame["day"] == 1)).astype(int)
        return frame

    def _add_holidays(self, frame: pd.DataFrame) -> pd.DataFrame:
        holidays = self.holidays
        national = holidays["national"]
        regional = holidays["regional"]
        local = holidays["local"]

        national_count = frame["date"].map(national).fillna(0)
        regional_count = pd.Series(
            [regional.get((stamp, state), 0) for stamp, state in zip(frame["date"], frame["state"])], index=frame.index
        )
        local_count = pd.Series(
            [local.get((stamp, city), 0) for stamp, city in zip(frame["date"], frame["city"])], index=frame.index
        )
        frame["is_holiday_count"] = (national_count + regional_count + local_count).astype(int)
        return frame

    def _add_oil(self, frame: pd.DataFrame) -> pd.DataFrame:
        oil = self.oil
        frame["oil_price"] = frame["date"].map(oil)
        return frame

    def _add_transaction_average(self, frame: pd.DataFrame) -> pd.DataFrame:
        table, fallback = self.transactions
        left = frame[["store_nbr", "dayofweek", "date"]].copy()
        left["_row"] = np.arange(len(left))
        left = left.sort_values("date", kind="mergesort")
        left["store_nbr"] = left["store_nbr"].astype("int32")
        left["dayofweek"] = left["dayofweek"].astype("int8")

        right = table[["store_nbr", "dayofweek", "date", "running_avg"]].sort_values("date", kind="mergesort")
        merged = pd.merge_asof(
            left,
            right,
            on="date",
            by=["store_nbr", "dayofweek"],
            direction="backward",
            allow_exact_matches=False,
        )
        merged = merged.sort_values("_row")
        average = merged["running_avg"].fillna(fallback).to_numpy()
        frame["avg_transactions_weekday"] = average
        return frame

    def _add_lags_and_rolling(self, frame: pd.DataFrame) -> pd.DataFrame:
        for column in [f"sales_lag_{lag}" for lag in LAG_DAYS] + [
            f"rolling_mean_{window}_lag{ROLLING_SHIFT_DAYS}" for window in ROLLING_WINDOWS
        ]:
            frame[column] = np.nan

        history = self._history or {}
        lookback = max(max(LAG_DAYS), max(ROLLING_WINDOWS) + ROLLING_SHIFT_DAYS) + 5

        for (store_nbr, family), chunk in frame.groupby(["store_nbr", "family"], sort=False):
            key = (int(store_nbr), str(family))
            series = history.get(key)
            request_dates = pd.DatetimeIndex(chunk["date"].unique()).sort_values()
            start = request_dates.min() - pd.Timedelta(days=lookback)
            end = request_dates.max()

            index = pd.date_range(start, end, freq="D")
            daily = pd.Series(np.nan, index=index, dtype="float64")

            if series is not None and not series.empty:
                window = series.loc[(series.index >= start) & (series.index <= end)]
                if not window.empty:
                    daily.loc[window.index] = window.to_numpy(dtype="float64")
                    end = max(end, window.index.max())

            observed = chunk.loc[chunk["sales"].notna(), ["date", "sales"]]
            if not observed.empty:
                daily.loc[observed["date"].to_numpy()] = observed["sales"].to_numpy(dtype="float64")
                end = max(end, observed["date"].max())

            if end > daily.index.max():
                daily = daily.reindex(pd.date_range(start, end, freq="D"))

            values: dict[str, pd.Series] = {}
            for lag in LAG_DAYS:
                values[f"sales_lag_{lag}"] = daily.shift(lag, freq="D")
            for window_size in ROLLING_WINDOWS:
                values[f"rolling_mean_{window_size}_lag{ROLLING_SHIFT_DAYS}"] = (
                    daily.rolling(window_size, min_periods=1).mean().shift(ROLLING_SHIFT_DAYS, freq="D")
                )

            positions = frame.index.get_indexer(chunk.index)
            for column, shifted in values.items():
                aligned = shifted.reindex(pd.DatetimeIndex(chunk["date"])).to_numpy(dtype="float64")
                frame.loc[chunk.index, column] = aligned
            del positions

        return frame


def frame_to_payload(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Turn the engineered frame into the JSON rows the API returns."""
    payload: list[dict[str, Any]] = []
    for row in frame.itertuples(index=False):
        features: dict[str, float | int | str | None] = {}
        missing: list[str] = []
        for name in MODEL_FEATURES + EXTRA_FEATURES:
            value = getattr(row, name, None)
            if isinstance(value, (np.floating, float)):
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    features[name] = None
                    missing.append(name)
                else:
                    features[name] = round(float(value), 6)
            elif isinstance(value, (np.integer, int)):
                features[name] = int(value)
            else:
                features[name] = None if value is None else str(value)

        payload.append(
            {
                "id": int(row.id) if getattr(row, "id", None) is not None and not pd.isna(getattr(row, "id")) else None,
                "date": row.date.date(),
                "store_nbr": int(row.store_nbr),
                "family": str(row.family),
                "onpromotion": int(row.onpromotion),
                "features": features,
                "missing": missing,
            }
        )
    return payload
