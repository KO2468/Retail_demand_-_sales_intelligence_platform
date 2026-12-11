"""CSV backed dataset store.

The forecasting project ships its results as CSV files (reports/ and cleaned/).
They are small enough to hold in memory, so the API loads each one once, keeps
it in a typed DataFrame, and serves every request from memory. A single lock
guards loading so the first burst of requests only reads each file once.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.core.config import Settings, get_settings
from app.core.errors import DataUnavailableError
from app.core.logging import get_logger

logger = get_logger("app.data")

TRAIN_DTYPES: dict[str, Any] = {
    "id": "int64",
    "store_nbr": "int16",
    "sales": "float32",
    "onpromotion": "int32",
}


@dataclass(frozen=True)
class DatasetInfo:
    name: str
    path: str
    rows: int
    columns: list[str]
    exists: bool
    size_bytes: int


class DatasetStore:
    """Lazy, thread-safe cache of the project's CSV files."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._lock = threading.Lock()
        self._cache: dict[str, pd.DataFrame] = {}
        self._derived: dict[str, Any] = {}

    # ------------------------------------------------------------------ paths
    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def project_dir(self) -> Path:
        return self._settings.project_dir

    def _read_csv(self, path: Path, **kwargs: Any) -> pd.DataFrame:
        if not path.exists():
            raise DataUnavailableError(
                f"Required data file is missing: {path.name}",
                details={"path": str(path), "project_dir": str(self.project_dir)},
            )
        frame = pd.read_csv(path, **kwargs)
        logger.info("Loaded %s (%s rows)", path.name, f"{len(frame):,}")
        return frame

    def _cached(self, key: str, loader) -> pd.DataFrame:
        if key in self._cache:
            return self._cache[key]
        with self._lock:
            if key not in self._cache:
                self._cache[key] = loader()
            return self._cache[key]

    # --------------------------------------------------------------- datasets
    @property
    def forecast(self) -> pd.DataFrame:
        """reports/forecast.csv - the 16-day forward forecast (no actuals)."""

        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.reports_dir / "forecast.csv")
            frame["date"] = pd.to_datetime(frame["date"])
            frame["family"] = frame["family"].astype(str)
            frame["store_nbr"] = frame["store_nbr"].astype("int32")
            frame["sales"] = frame["sales"].astype("float64")
            return frame.sort_values(["date", "store_nbr", "family"], ignore_index=True)

        return self._cached("forecast", load)

    @property
    def validation(self) -> pd.DataFrame:
        """reports/validation_actual_vs_predicted.csv - the holdout."""

        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.reports_dir / "validation_actual_vs_predicted.csv")
            frame["date"] = pd.to_datetime(frame["date"])
            frame["family"] = frame["family"].astype(str)
            frame["store_nbr"] = frame["store_nbr"].astype("int32")
            for column in ("actual_sales", "predicted_sales", "absolute_error"):
                frame[column] = frame[column].astype("float64")
            return frame.sort_values(["date", "store_nbr", "family"], ignore_index=True)

        return self._cached("validation", load)

    @property
    def model_evaluation(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.reports_dir / "model_evaluation.csv")
            frame = frame.rename(columns={"Improvement vs baseline (%)": "improvement_vs_baseline_pct"})
            for column in ("MAE", "RMSE", "RMSLE", "improvement_vs_baseline_pct"):
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            return frame

        return self._cached("model_evaluation", load)

    @property
    def feature_importance(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.reports_dir / "feature_importance.csv")
            frame = frame.rename(columns={"Gain Importance": "gain_importance", "Split Importance": "split_importance"})
            frame["gain_importance"] = pd.to_numeric(frame["gain_importance"], errors="coerce")
            frame["split_importance"] = pd.to_numeric(frame["split_importance"], errors="coerce")
            return frame.sort_values("gain_importance", ascending=False, ignore_index=True)

        return self._cached("feature_importance", load)

    @property
    def cleaning_report(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            path = self._settings.reports_dir / "data_cleaning_report.csv"
            if not path.exists():
                return pd.DataFrame(columns=["Check", "Action", "Result"])
            return self._read_csv(path)

        return self._cached("cleaning_report", load)

    @property
    def stores(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.cleaned_dir / "stores.csv")
            frame["store_nbr"] = frame["store_nbr"].astype("int32")
            frame["cluster"] = frame["cluster"].astype("int32")
            for column in ("city", "state", "type"):
                frame[column] = frame[column].astype(str)
            return frame.sort_values("store_nbr", ignore_index=True)

        return self._cached("stores", load)

    @property
    def oil(self) -> pd.DataFrame:
        """Daily oil price, forward filled onto every calendar day."""

        def load() -> pd.DataFrame:
            path = self._settings.cleaned_dir / "oil.csv"
            frame = self._read_csv(path)
            frame["date"] = pd.to_datetime(frame["date"])
            frame = frame.sort_values("date").set_index("date")["dcoilwtico"]
            daily = frame.asfreq("D").ffill().bfill()
            return daily.rename("oil_price").reset_index()

        return self._cached("oil", load)

    @property
    def holidays(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.cleaned_dir / "holidays_events.csv")
            frame["date"] = pd.to_datetime(frame["date"])
            for column in ("type", "locale", "locale_name", "description"):
                frame[column] = frame[column].astype(str).str.strip()
            frame["transferred"] = frame["transferred"].astype(str).str.strip().str.lower() == "true"
            # Transferred holidays and Work Day rows behave like normal days,
            # exactly as the notebook does before building the holiday count.
            frame = frame[(~frame["transferred"]) & (frame["type"] != "Work Day")]
            return frame.reset_index(drop=True)

        return self._cached("holidays", load)

    @property
    def transactions(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            frame = self._read_csv(self._settings.cleaned_dir / "transactions.csv")
            frame["date"] = pd.to_datetime(frame["date"])
            frame["store_nbr"] = frame["store_nbr"].astype("int16")
            frame["transactions"] = frame["transactions"].astype("float32")
            frame["dayofweek"] = frame["date"].dt.dayofweek.astype("int8")
            return frame.sort_values(["store_nbr", "dayofweek", "date"], ignore_index=True)

        return self._cached("transactions", load)

    @property
    def train(self) -> pd.DataFrame:
        """cleaned/train.csv - 3M rows, only loaded when features are requested."""
        return self._cached("train", self._load_train)

    def _load_train(self) -> pd.DataFrame:
        path = self._settings.cleaned_dir / "train.csv"
        frame = self._read_csv(path, dtype=TRAIN_DTYPES, parse_dates=["date"])
        frame["family"] = frame["family"].astype(str)
        return frame

    @property
    def test(self) -> pd.DataFrame:
        def load() -> pd.DataFrame:
            path = self._settings.cleaned_dir / "test.csv"
            frame = self._read_csv(path)
            frame["date"] = pd.to_datetime(frame["date"])
            frame["family"] = frame["family"].astype(str)
            frame["store_nbr"] = frame["store_nbr"].astype("int32")
            return frame

        return self._cached("test", load)

    # --------------------------------------------------------------- helpers
    @property
    def families(self) -> list[str]:
        return sorted(self.forecast["family"].unique().tolist())

    @property
    def store_numbers(self) -> list[int]:
        return sorted(int(value) for value in self.forecast["store_nbr"].unique())

    def dataset_inventory(self) -> list[DatasetInfo]:
        files = [
            ("forecast", self._settings.reports_dir / "forecast.csv"),
            ("validation", self._settings.reports_dir / "validation_actual_vs_predicted.csv"),
            ("model_evaluation", self._settings.reports_dir / "model_evaluation.csv"),
            ("feature_importance", self._settings.reports_dir / "feature_importance.csv"),
            ("data_cleaning_report", self._settings.reports_dir / "data_cleaning_report.csv"),
            ("train", self._settings.cleaned_dir / "train.csv"),
            ("test", self._settings.cleaned_dir / "test.csv"),
            ("stores", self._settings.cleaned_dir / "stores.csv"),
            ("oil", self._settings.cleaned_dir / "oil.csv"),
            ("transactions", self._settings.cleaned_dir / "transactions.csv"),
            ("holidays_events", self._settings.cleaned_dir / "holidays_events.csv"),
        ]
        inventory: list[DatasetInfo] = []
        for name, path in files:
            cached = self._cache.get(name)
            inventory.append(
                DatasetInfo(
                    name=name,
                    path=str(path),
                    rows=int(len(cached)) if cached is not None else 0,
                    columns=list(cached.columns) if cached is not None else [],
                    exists=path.exists(),
                    size_bytes=path.stat().st_size if path.exists() else 0,
                )
            )
        return inventory

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._derived.clear()


_store: DatasetStore | None = None


def get_store() -> DatasetStore:
    global _store
    if _store is None:
        _store = DatasetStore()
    return _store
