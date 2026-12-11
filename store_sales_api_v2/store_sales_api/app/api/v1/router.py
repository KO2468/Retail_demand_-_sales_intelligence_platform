"""All version 1 routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.v1.endpoints import features, forecast, health, meta, model, validation
from app.core.security import require_api_key

api_router = APIRouter(dependencies=[Depends(require_api_key)])
api_router.include_router(health.router)
api_router.include_router(meta.router)
api_router.include_router(forecast.router)
api_router.include_router(validation.router)
api_router.include_router(model.router)
api_router.include_router(features.router)
