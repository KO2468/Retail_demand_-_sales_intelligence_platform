"""FastAPI application for the Store Sales Forecasting project.

Run it with:  uvicorn app.main:app --reload
Then open:    http://127.0.0.1:8000
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app import __version__
from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.data.store import get_store

configure_logging()
logger = get_logger("app")

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

TAGS_METADATA = [
    {"name": "Forecast", "description": "The 16-day forward forecast for 16-31 August 2017, filtered and aggregated."},
    {
        "name": "Validation",
        "description": "Actual vs predicted on the holdout, 31 July to 15 August 2017, with metrics recomputed on any filter.",
    },
    {"name": "Model", "description": "Model comparison, feature importance and data quality checks."},
    {"name": "Features", "description": "Build the same lag and rolling features the model uses, for new records."},
    {"name": "Metadata", "description": "What the service is reading: datasets, stores, families and date windows."},
    {"name": "System", "description": "Health and readiness."},
]

DESCRIPTION = """
A REST layer over the Store Sales Forecasting project (Corporacion Favorita, 54 stores,
33 product families).

**What it gives you**

* `GET /api/v1/forecast` - the 16-31 August 2017 forecast, filtered by store, family and date.
* `GET /api/v1/validation` - actual vs predicted on the 31 July-15 August 2017 holdout, with
  MAE, RMSE, RMSLE and bias recomputed on whatever you filter.
* `GET /api/v1/model/evaluation` and `/model/feature-importance` - the model comparison table
  and the tuned LightGBM feature importances.
* `POST /api/v1/features/build` - lag and rolling features for new records, built exactly the
  way the notebook builds them.

Every list endpoint takes `store_nbr`, `family`, `start_date`, `end_date`, `limit` and `offset`.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    store = get_store()
    settings = store.settings
    logger.info("Project folder: %s", settings.project_dir)
    missing = settings.missing_files()
    if missing:
        logger.warning("Missing data files: %s", ", ".join(missing))
    else:
        # Warm the two small result files so the first request is instant.
        store.forecast
        store.validation
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description=DESCRIPTION,
        openapi_tags=TAGS_METADATA,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
        contact={"name": "Al Basel Waleed"},
        license_info={"name": "MIT"},
    )

    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        if not request.url.path.startswith(("/static", "/docs", "/redoc", "/openapi")):
            logger.info("%s %s -> %s in %.1f ms", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_prefix)

    app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
            tags=TAGS_METADATA,
            contact=app.contact,
            license_info=app.license_info,
        )
        schema.setdefault("servers", [{"url": "/", "description": "This server"}])
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[assignment]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def landing(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "landing.html",
            {
                "app_name": settings.app_name,
                "version": __version__,
                "stats": _landing_stats(),
                "api_prefix": settings.api_prefix,
            },
        )

    @app.get("/demo", response_class=HTMLResponse, include_in_schema=False)
    async def demo_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request,
            "demo.html",
            {
                "app_name": settings.app_name,
                "version": __version__,
                "forecast_window": _forecast_window_label(),
            },
        )

    @app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
    async def swagger_ui(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "docs.html", {"app_name": settings.app_name, "version": __version__}
        )

    @app.get("/redoc", response_class=HTMLResponse, include_in_schema=False)
    async def redoc_ui(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "redoc.html", {"app_name": settings.app_name, "version": __version__}
        )

    @app.get("/health", include_in_schema=False)
    async def health_root() -> JSONResponse:
        store = get_store()
        missing = store.settings.missing_files()
        return JSONResponse(
            {"status": "ok" if not missing else "degraded", "version": __version__, "missing_files": missing}
        )

    return app


def _forecast_window_label() -> str:
    """The forecast window in words, for the demo page. Never fails the page."""
    try:
        forecast = get_store().forecast
        return f"{forecast['date'].min():%d %b %Y} to {forecast['date'].max():%d %b %Y}"
    except Exception as exc:  # pragma: no cover - the page still has to render
        logger.warning("Forecast window unavailable: %s", exc)
        return "the forecast window"


def _landing_stats() -> dict[str, object]:
    """Numbers for the landing page. Falls back to blanks instead of failing."""
    try:
        store = get_store()
        forecast = store.forecast
        validation = store.validation
        evaluation = store.model_evaluation
        best = evaluation.sort_values("RMSLE").iloc[0]
        actual = validation["actual_sales"].to_numpy(dtype=float)
        predicted = validation["predicted_sales"].to_numpy(dtype=float)
        rmsle = float(np.sqrt(np.mean((np.log1p(np.clip(predicted, 0, None)) - np.log1p(np.clip(actual, 0, None))) ** 2)))
        return {
            "ready": True,
            "forecast_rows": int(len(forecast)),
            "validation_rows": int(len(validation)),
            "stores": int(forecast["store_nbr"].nunique()),
            "families": int(forecast["family"].nunique()),
            "holdout_start": validation["date"].min().strftime("%d %b %Y"),
            "holdout_end": validation["date"].max().strftime("%d %b %Y"),
            "forecast_start": forecast["date"].min().strftime("%d %b %Y"),
            "forecast_end": forecast["date"].max().strftime("%d %b %Y"),
            "total_forecast_sales": f"{forecast['sales'].sum():,.0f}",
            "mae": f"{np.mean(np.abs(predicted - actual)):.2f}",
            "rmsle": f"{rmsle:.4f}",
            "best_model": str(best["Model"]),
            "best_rmsle": f"{float(best['RMSLE']):.4f}",
            "best_improvement": f"{float(best['improvement_vs_baseline_pct']):.1f}%",
            "train_rows": f"{len(store.train):,}",
        }
    except Exception as exc:  # pragma: no cover - the page still has to render
        logger.warning("Landing page stats unavailable: %s", exc)
        return {"ready": False}


app = create_app()
