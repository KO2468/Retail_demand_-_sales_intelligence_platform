"""Forecast endpoints: filtered rows, daily series, breakdowns and a CSV export."""

from __future__ import annotations

import io
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Response

from app.api.deps import FiltersDep, PaginationDep, StoreDep
from app.schemas.forecast import (
    BreakdownResponse,
    DailySeriesResponse,
    ForecastResponse,
    ForecastRow,
    ForecastSummary,
)
from app.services.analytics import (
    apply_filters,
    breakdown,
    daily_forecast,
    forecast_rows,
    page_meta,
    sort_frame,
    summarise_forecast,
)

router = APIRouter(prefix="/forecast", tags=["Forecast"])

SORT_FIELDS = ("date", "sales", "store_nbr", "family")


@router.get(
    "",
    response_model=ForecastResponse,
    summary="Filtered 16-day forecast",
    description=(
        "Rows of the 16-day forward forecast (16-31 August 2017). "
        "Filter by store, family or date range, then page through the result. "
        "The summary block is computed on the whole filtered selection, not just the page."
    ),
)
async def list_forecast(
    store: StoreDep,
    filters: FiltersDep,
    page: PaginationDep,
    sort_by: Annotated[Literal["date", "sales", "store_nbr", "family"], Query(description="Column to sort by.")] = "date",
    order: Annotated[Literal["asc", "desc"], Query(description="Sort direction.")] = "asc",
) -> ForecastResponse:
    limit, offset = page
    selection = sort_frame(apply_filters(store.forecast, filters), sort_by, order)
    window = selection.iloc[offset : offset + limit]
    rows = forecast_rows(window)
    return ForecastResponse(
        filters=filters.as_dict(),
        summary=summarise_forecast(selection),
        page=page_meta(total=len(selection), returned=len(rows), limit=limit, offset=offset),
        data=rows,
    )


@router.get("/daily", response_model=DailySeriesResponse, summary="Forecast totals per day")
async def forecast_daily(store: StoreDep, filters: FiltersDep) -> DailySeriesResponse:
    selection = apply_filters(store.forecast, filters)
    points = daily_forecast(selection)
    return DailySeriesResponse(
        filters=filters.as_dict(),
        total_sales=round(float(selection["sales"].sum()), 2) if not selection.empty else 0.0,
        data=points,
    )


@router.get("/breakdown", response_model=BreakdownResponse, summary="Forecast sales grouped by store, family or date")
async def forecast_breakdown(
    store: StoreDep,
    filters: FiltersDep,
    group_by: Annotated[Literal["store", "family", "date"], Query(description="Grouping key.")] = "family",
    limit: Annotated[int, Query(ge=1, le=200, description="Number of groups to return.")] = 20,
) -> BreakdownResponse:
    selection = apply_filters(store.forecast, filters)
    groups = breakdown(selection, group_by)
    return BreakdownResponse(
        group_by=group_by,
        total_sales=round(float(selection["sales"].sum()), 2) if not selection.empty else 0.0,
        data=groups[:limit],
    )


@router.get(
    "/export",
    summary="Download the filtered forecast as CSV",
    description="Same filters as /forecast, returned as a CSV file with the project's original column names.",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}}},
)
async def export_forecast(store: StoreDep, filters: FiltersDep) -> Response:
    selection = apply_filters(store.forecast, filters)
    export = selection[["id", "date", "store_nbr", "family", "sales"]].copy()
    export["date"] = export["date"].dt.strftime("%Y-%m-%d")
    buffer = io.StringIO()
    export.to_csv(buffer, index=False)
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="forecast_export.csv"'},
    )
