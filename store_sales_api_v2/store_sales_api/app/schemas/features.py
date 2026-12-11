"""Feature engineering models."""

from __future__ import annotations

from datetime import date as DateType

from pydantic import BaseModel, Field


class FeatureRecordIn(BaseModel):
    date: DateType = Field(description="Calendar date of the row to score.")
    store_nbr: int = Field(description="Store number, 1-54.")
    family: str = Field(description="Product family, for example GROCERY I.")
    onpromotion: int = Field(default=0, ge=0, description="Number of promoted items that day.")
    sales: float | None = Field(
        default=None,
        description="Real sales, when you have them. Rows with sales become history for later rows in the same request.",
    )
    id: int | None = Field(default=None, description="Optional id to echo back.")


class FeatureBuildRequest(BaseModel):
    records: list[FeatureRecordIn] = Field(min_length=1, max_length=5000)


class FeatureRecordOut(BaseModel):
    id: int | None = None
    date: DateType
    store_nbr: int
    family: str
    onpromotion: int
    features: dict[str, float | int | str | None] = Field(
        description="Every engineered column for this row, in model order."
    )
    missing: list[str] = Field(default_factory=list, description="Features with no value, usually short history.")


class FeatureBuildResponse(BaseModel):
    count: int
    model_features: list[str] = Field(description="The 20 features the tuned LightGBM model was trained on.")
    history_rows_used: int
    history_start: DateType | None
    history_end: DateType | None
    data: list[FeatureRecordOut]


class FeatureDefinition(BaseModel):
    name: str
    category: str
    description: str
    formula: str
    used_by_final_model: bool


class FeatureCatalogResponse(BaseModel):
    count: int
    data: list[FeatureDefinition]
