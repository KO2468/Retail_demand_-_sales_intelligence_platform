"""Test fixtures.

The API folder is meant to sit inside the forecasting project, so the default
project folder is two levels above this file. Set STORE_SALES_PROJECT_DIR to
point somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

DEFAULT_PROJECT_DIR = Path(__file__).resolve().parents[2]
os.environ.setdefault("STORE_SALES_PROJECT_DIR", str(DEFAULT_PROJECT_DIR))

from app.main import app  # noqa: E402  (import after the env var is set)


@pytest.fixture(scope="session")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def project_dir() -> Path:
    return Path(os.environ["STORE_SALES_PROJECT_DIR"])
