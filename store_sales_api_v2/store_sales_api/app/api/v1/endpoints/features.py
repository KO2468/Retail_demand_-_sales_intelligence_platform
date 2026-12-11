"""Feature engineering endpoint: build model-ready rows for new data."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import StoreDep
from app.schemas.features import (
    FeatureBuildRequest,
    FeatureBuildResponse,
    FeatureCatalogResponse,
    FeatureDefinition,
    FeatureRecordOut,
)
from app.services.features import EXTRA_FEATURES, FEATURE_CATALOG, MODEL_FEATURES, FeatureEngine, frame_to_payload

router = APIRouter(prefix="/features", tags=["Features"])

_ENGINES: dict[int, FeatureEngine] = {}


def _engine(store: StoreDep) -> FeatureEngine:
    key = id(store)
    if key not in _ENGINES:
        _ENGINES[key] = FeatureEngine(store)
    return _ENGINES[key]


@router.get("/catalog", response_model=FeatureCatalogResponse, summary="Every engineered feature and how it is built")
async def catalog() -> FeatureCatalogResponse:
    return FeatureCatalogResponse(
        count=len(FEATURE_CATALOG),
        data=[FeatureDefinition(**item) for item in FEATURE_CATALOG],
    )


@router.post(
    "/build",
    response_model=FeatureBuildResponse,
    summary="Build lag and rolling features for new records",
    description=(
        "Send store, family, date and promotion flag, and get back the same 20 features the "
        "tuned LightGBM model uses. Lags and rolling means are computed on the calendar against "
        "cleaned/train.csv history, so a row dated 16 August 2017 sees sales up to 15 August 2017. "
        "Records that include real sales are added to the history for later records in the same request."
    ),
)
async def build_features(store: StoreDep, payload: FeatureBuildRequest) -> FeatureBuildResponse:
    engine = _engine(store)
    records = [record.model_dump() for record in payload.records]
    frame, info = engine.build(records)
    rows = [FeatureRecordOut(**item) for item in frame_to_payload(frame)]

    return FeatureBuildResponse(
        count=len(rows),
        model_features=MODEL_FEATURES + EXTRA_FEATURES,
        history_rows_used=int(info["rows"]),
        history_start=info["start"],
        history_end=info["end"],
        data=rows,
    )
