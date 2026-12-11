"""Forecast models."""

from __future__ import annotations

from datetime import date as DateType

from pydantic import BaseModel, Field

from app.schemas.common import DateRange, PageMeta


class ForecastRow(BaseModel):
    id: int = Field(description="Row id from the competition test set.")
    date: DateType
    store_nbr: int
    family: str
    sales: float = Field(description="Predicted unit sales for that store, family and day.")


class ForecastSummary(BaseModel):
    rows: int
    window: DateRange
    total_sales: float = Field(description="Sum of predicted sales in the selection.")
    average_daily_sales: float = Field(description="Total sales divided by the number of days.")
    average_per_store_family_day: float
    stores: int
    families: int


class GroupBreakdown(BaseModel):
    key: str = Field(description="Store number, family name or date, depending on group_by.")
    sales: float
    share_pct: float = Field(description="Share of the selection's total sales.")


class ForecastResponse(BaseModel):
    filters: dict[str, object]
    summary: ForecastSummary
    page: PageMeta
    data: list[ForecastRow]


class DailyPoint(BaseModel):
    date: DateType
    sales: float
    rows: int


class DailySeriesResponse(BaseModel):
    filters: dict[str, object]
    total_sales: float
    data: list[DailyPoint]


class BreakdownResponse(BaseModel):
    group_by: str
    total_sales: float
    data: list[GroupBreakdown]
