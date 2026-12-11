"""Model reporting models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ModelScore(BaseModel):
    model: str
    mae: float
    rmse: float
    rmsle: float
    improvement_vs_baseline_pct: float
    is_best: bool = Field(description="True for the model with the lowest RMSLE.")


class ModelEvaluationResponse(BaseModel):
    metric: str = Field(description="Metric used to rank the models: RMSLE, lower is better.")
    holdout_start: str
    holdout_end: str
    best_model: str
    data: list[ModelScore]


class FeatureImportanceRow(BaseModel):
    rank: int
    feature: str
    gain_importance: float
    split_importance: int
    gain_share_pct: float = Field(description="Share of total gain across all features.")
    cumulative_gain_pct: float
    used_by_final_model: bool


class FeatureImportanceResponse(BaseModel):
    total_gain: float
    data: list[FeatureImportanceRow]


class CleaningCheck(BaseModel):
    check: str
    action: str
    result: str


class DataQualityResponse(BaseModel):
    checks: list[CleaningCheck]
    passed: int
    limitations: list[CleaningCheck]
