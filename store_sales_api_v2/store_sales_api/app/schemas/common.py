"""Shared response models."""

from __future__ import annotations

from datetime import date as DateType, datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class ErrorBody(BaseModel):
    code: str = Field(description="Stable machine-readable error code.")
    message: str = Field(description="Human readable explanation.")
    details: Any | None = Field(default=None, description="Extra context, when available.")


class ErrorResponse(BaseModel):
    error: ErrorBody


class PageMeta(BaseModel):
    total: int = Field(description="Rows matching the filters, before pagination.")
    returned: int = Field(description="Rows in this response.")
    limit: int = Field(description="Page size used.")
    offset: int = Field(description="Rows skipped.")
    has_more: bool = Field(description="Whether another page exists.")


class DateRange(BaseModel):
    start: DateType | None = Field(default=None, description="First date in the selection.")
    end: DateType | None = Field(default=None, description="Last date in the selection.")
    days: int = Field(default=0, description="Distinct days in the selection.")


class Page(BaseModel, Generic[T]):
    data: list[T]
    page: PageMeta


class HealthResponse(BaseModel):
    status: str = Field(description="ok when every required dataset loaded.")
    version: str
    project_dir: str = Field(description="Folder the API is reading the project files from.")
    uptime_seconds: float
    datasets: dict[str, bool] = Field(description="Which files are present on disk.")
    missing_files: list[str] = Field(default_factory=list)
    generated_at: datetime


class DatasetInfoModel(BaseModel):
    name: str
    path: str
    rows: int
    columns: list[str]
    exists: bool
    size_bytes: int


class StoreModel(BaseModel):
    store_nbr: int
    city: str
    state: str
    store_type: str = Field(description="Store type A-E, as in the original data.")
    cluster: int


class OverviewResponse(BaseModel):
    project_dir: str
    forecast_window: DateRange
    holdout_window: DateRange
    train_window: DateRange
    stores: int
    families: int
    forecast_rows: int
    validation_rows: int
    total_forecast_sales: float
    holdout_mae: float
    holdout_rmsle: float
    best_model: str
    datasets: list[DatasetInfoModel]
