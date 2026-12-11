"""Liveness and readiness."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter

from app import __version__
from app.api.deps import StoreDep
from app.schemas.common import HealthResponse

router = APIRouter(tags=["System"])

_STARTED_AT = time.time()


@router.get("/health", response_model=HealthResponse, summary="Service and data health")
async def health(store: StoreDep) -> HealthResponse:
    missing = store.settings.missing_files()
    present = {name: True for name in ("forecast", "validation", "model_evaluation", "feature_importance")}
    present.update({f"missing:{path}": False for path in missing})
    return HealthResponse(
        status="ok" if not missing else "degraded",
        version=__version__,
        project_dir=str(store.project_dir),
        uptime_seconds=round(time.time() - _STARTED_AT, 2),
        datasets=present,
        missing_files=missing,
        generated_at=datetime.now(timezone.utc),
    )
