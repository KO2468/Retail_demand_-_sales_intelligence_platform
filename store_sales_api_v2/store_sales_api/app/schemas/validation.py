"""Holdout validation models."""

from __future__ import annotations

from datetime import date as DateType

from pydantic import BaseModel, Field

from app.schemas.common import DateRange, PageMeta


class ValidationRow(BaseModel):
    id: int
    date: DateType
    store_nbr: int
    family: str
    actual_sales: float
    predicted_sales: float
    absolute_error: float


class ValidationSummary(BaseModel):
    rows: int
    window: DateRange
    actual_sales: float = Field(description="Sum of actual sales in the selection.")
    predicted_sales: float = Field(description="Sum of predicted sales in the selection.")
    mae: float = Field(description="Mean absolute error of the selection.")
    rmse: float = Field(description="Root mean squared error of the selection.")
    rmsle: float = Field(description="Root mean squared log error of the selection.")
    bias_pct: float = Field(description="(predicted - actual) / actual, in percent. Positive means over-forecasting.")
    zero_actual_rows: int = Field(description="Rows where the real value was zero.")


class ValidationResponse(BaseModel):
    filters: dict[str, object]
    summary: ValidationSummary
    page: PageMeta
    data: list[ValidationRow]


class ErrorGroup(BaseModel):
    key: str
    mae: float
    rmsle: float
    bias_pct: float
    rows: int


class ErrorGroupResponse(BaseModel):
    group_by: str
    overall_mae: float
    overall_rmsle: float
    data: list[ErrorGroup]
