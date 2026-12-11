"""Model reporting: comparison table, feature importance and data quality."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import StoreDep
from app.schemas.model import (
    CleaningCheck,
    DataQualityResponse,
    FeatureImportanceResponse,
    FeatureImportanceRow,
    ModelEvaluationResponse,
    ModelScore,
)
from app.services.features import MODEL_FEATURES

router = APIRouter(prefix="/model", tags=["Model"])


@router.get("/evaluation", response_model=ModelEvaluationResponse, summary="Model comparison on the holdout")
async def evaluation(store: StoreDep) -> ModelEvaluationResponse:
    frame = store.model_evaluation
    best_row = frame.sort_values("RMSLE").iloc[0]
    validation = store.validation
    return ModelEvaluationResponse(
        metric="RMSLE (lower is better)",
        holdout_start=validation["date"].min().strftime("%Y-%m-%d"),
        holdout_end=validation["date"].max().strftime("%Y-%m-%d"),
        best_model=str(best_row["Model"]),
        data=[
            ModelScore(
                model=str(row.Model),
                mae=round(float(row.MAE), 4),
                rmse=round(float(row.RMSE), 4),
                rmsle=round(float(row.RMSLE), 4),
                improvement_vs_baseline_pct=round(float(row.improvement_vs_baseline_pct), 4),
                is_best=str(row.Model) == str(best_row["Model"]),
            )
            for row in frame.itertuples(index=False)
        ],
    )


@router.get(
    "/feature-importance",
    response_model=FeatureImportanceResponse,
    summary="Feature importance of the tuned LightGBM model",
)
async def feature_importance(
    store: StoreDep,
    limit: int = 100,
) -> FeatureImportanceResponse:
    frame = store.feature_importance.head(max(limit, 1)).copy()
    total_gain = float(store.feature_importance["gain_importance"].sum())
    frame["gain_share_pct"] = frame["gain_importance"] / total_gain * 100 if total_gain else 0.0
    frame["cumulative_gain_pct"] = frame["gain_share_pct"].cumsum()

    return FeatureImportanceResponse(
        total_gain=round(total_gain, 2),
        data=[
            FeatureImportanceRow(
                rank=index + 1,
                feature=str(row.Feature),
                gain_importance=round(float(row.gain_importance), 2),
                split_importance=int(row.split_importance),
                gain_share_pct=round(float(row.gain_share_pct), 2),
                cumulative_gain_pct=round(float(row.cumulative_gain_pct), 2),
                used_by_final_model=str(row.Feature) in MODEL_FEATURES,
            )
            for index, row in enumerate(frame.itertuples(index=False))
        ],
    )


@router.get("/data-quality", response_model=DataQualityResponse, summary="Cleaning checks and known limitations")
async def data_quality(store: StoreDep) -> DataQualityResponse:
    frame = store.cleaning_report
    checks: list[CleaningCheck] = []
    limitations: list[CleaningCheck] = []
    for row in frame.itertuples(index=False):
        item = CleaningCheck(check=str(row.Check), action=str(row.Action), result=str(row.Result))
        if item.check.strip().lower() == "limitation":
            limitations.append(item)
        else:
            checks.append(item)
    return DataQualityResponse(checks=checks, passed=len(checks), limitations=limitations)
