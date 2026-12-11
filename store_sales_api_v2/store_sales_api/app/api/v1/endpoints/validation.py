"""Holdout validation endpoints.

The holdout is the last 16 days of train.csv, 31 July to 15 August 2017, the
only window where both actual and predicted values exist.
"""

from __future__ import annotations

import io
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Response

from app.api.deps import FiltersDep, PaginationDep, StoreDep
from app.schemas.validation import ErrorGroupResponse, ValidationResponse, ValidationRow, ValidationSummary
from app.services.analytics import (
    apply_filters,
    page_meta,
    sort_frame,
    summarise_validation,
    validation_error_groups,
    validation_rows,
)

router = APIRouter(prefix="/validation", tags=["Validation"])


@router.get(
    "",
    response_model=ValidationResponse,
    summary="Filtered actual vs predicted rows on the holdout",
    description=(
        "Actual and predicted sales for the holdout window (31 July to 15 August 2017). "
        "MAE, RMSE, RMSLE and bias in the summary are recomputed on the filtered selection, "
        "so you can score one store, one family or one date range."
    ),
)
async def list_validation(
    store: StoreDep,
    filters: FiltersDep,
    page: PaginationDep,
    sort_by: Annotated[
        Literal["date", "absolute_error", "actual_sales", "predicted_sales", "store_nbr", "family"],
        Query(description="Column to sort by."),
    ] = "date",
    order: Annotated[Literal["asc", "desc"], Query(description="Sort direction.")] = "asc",
) -> ValidationResponse:
    limit, offset = page
    selection = sort_frame(apply_filters(store.validation, filters), sort_by, order)
    window = selection.iloc[offset : offset + limit]
    rows = validation_rows(window)
    return ValidationResponse(
        filters=filters.as_dict(),
        summary=summarise_validation(selection),
        page=page_meta(total=len(selection), returned=len(rows), limit=limit, offset=offset),
        data=rows,
    )


@router.get("/errors", response_model=ErrorGroupResponse, summary="Error by store, family or date")
async def validation_errors(
    store: StoreDep,
    filters: FiltersDep,
    group_by: Annotated[Literal["store", "family", "date"], Query(description="Grouping key.")] = "family",
    limit: Annotated[int, Query(ge=1, le=200, description="Number of groups to return.")] = 20,
) -> ErrorGroupResponse:
    selection = apply_filters(store.validation, filters)
    summary = summarise_validation(selection)
    groups = validation_error_groups(selection, group_by)
    return ErrorGroupResponse(
        group_by=group_by,
        overall_mae=summary.mae,
        overall_rmsle=summary.rmsle,
        data=groups[:limit],
    )


@router.get("/worst", response_model=ValidationResponse, summary="Largest absolute errors first")
async def worst_rows(
    store: StoreDep,
    filters: FiltersDep,
    page: PaginationDep,
) -> ValidationResponse:
    limit, offset = page
    selection = apply_filters(store.validation, filters).sort_values("absolute_error", ascending=False, kind="mergesort")
    window = selection.iloc[offset : offset + limit]
    rows = validation_rows(window)
    return ValidationResponse(
        filters=filters.as_dict(),
        summary=summarise_validation(selection),
        page=page_meta(total=len(selection), returned=len(rows), limit=limit, offset=offset),
        data=rows,
    )


@router.get("/export", summary="Download the filtered holdout as CSV", response_class=Response, responses={200: {"content": {"text/csv": {}}}})
async def export_validation(store: StoreDep, filters: FiltersDep) -> Response:
    selection = apply_filters(store.validation, filters)
    export = selection[["id", "date", "store_nbr", "family", "actual_sales", "predicted_sales", "absolute_error"]].copy()
    export["date"] = export["date"].dt.strftime("%Y-%m-%d")
    buffer = io.StringIO()
    export.to_csv(buffer, index=False)
    return Response(
        content=buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="validation_export.csv"'},
    )
