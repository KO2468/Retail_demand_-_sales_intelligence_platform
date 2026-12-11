"""Application settings.

Everything is driven by environment variables so the same code runs locally,
in Docker, or on a server without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

APP_NAME = "Store Sales Forecasting API"
APP_VERSION = "1.0.0"
API_V1_PREFIX = "/api/v1"


def _is_project_dir(path: Path) -> bool:
    """A project folder is one that holds the reports and the cleaned data."""
    reports = path / "reports"
    cleaned = path / "cleaned"
    if (reports / "forecast.csv").exists():
        return True
    return cleaned.is_dir() and (cleaned / "train.csv").exists()


def _discover_project_dir() -> Path:
    """Find the forecasting project folder.

    Order: explicit env var, then walk up from the current directory, then a
    few common layouts (the API folder sitting inside the project folder).
    """
    env = os.getenv("STORE_SALES_PROJECT_DIR")
    if env:
        return Path(env).expanduser().resolve()

    here = Path(__file__).resolve()
    candidates: list[Path] = [Path.cwd(), Path.cwd().parent]
    candidates += list(here.parents)[:6]
    candidates += [Path.cwd() / "f project", Path.cwd().parent / "f project"]

    for candidate in candidates:
        try:
            if candidate.is_dir() and _is_project_dir(candidate):
                return candidate.resolve()
        except OSError:
            continue

    # Nothing found: keep the conventional layout so the error message is useful.
    return Path.cwd().resolve()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if not raw:
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    app_name: str = APP_NAME
    version: str = APP_VERSION
    api_prefix: str = API_V1_PREFIX
    project_dir: Path = field(default_factory=_discover_project_dir)
    api_key: str | None = field(default_factory=lambda: os.getenv("STORE_SALES_API_KEY") or None)
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: _env_list("STORE_SALES_CORS_ORIGINS", ("*",))
    )
    max_page_size: int = field(default_factory=lambda: int(os.getenv("STORE_SALES_MAX_PAGE_SIZE", "5000")))
    default_page_size: int = field(default_factory=lambda: int(os.getenv("STORE_SALES_DEFAULT_PAGE_SIZE", "100")))
    enable_docs: bool = field(default_factory=lambda: _env_bool("STORE_SALES_ENABLE_DOCS", True))
    log_level: str = field(default_factory=lambda: os.getenv("STORE_SALES_LOG_LEVEL", "INFO").upper())

    @property
    def reports_dir(self) -> Path:
        return self.project_dir / "reports"

    @property
    def cleaned_dir(self) -> Path:
        return self.project_dir / "cleaned"

    def missing_files(self) -> list[str]:
        expected = [
            self.reports_dir / "forecast.csv",
            self.reports_dir / "validation_actual_vs_predicted.csv",
            self.reports_dir / "model_evaluation.csv",
            self.reports_dir / "feature_importance.csv",
            self.cleaned_dir / "stores.csv",
        ]
        return [str(path) for path in expected if not path.exists()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
