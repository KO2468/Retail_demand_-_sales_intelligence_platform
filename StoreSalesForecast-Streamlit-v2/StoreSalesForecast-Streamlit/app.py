"""Store Sales Forecasting - Streamlit dashboard for the capstone defense.

Corporacion Favorita grocery data, 54 stores and 33 product families.
The app reads only the small result files in the project's reports/ folder,
so it starts in a couple of seconds and never needs train.csv or the API.

Run:
    streamlit run app.py

Project layout it expects:
    project/
        reports/
            forecast.csv
            forecast_detailed.csv                 (optional)
            validation_actual_vs_predicted.csv
            model_evaluation.csv
            feature_importance.csv
            data_cleaning_report.csv
        cleaned/stores.csv                        (optional, store labels)
        app.py
"""

from __future__ import annotations

import html
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except Exception:  # pragma: no cover - plotly is in requirements.txt
    HAS_PLOTLY = False


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Store Sales Forecasting - Capstone Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent

TEAL = "#2dd4bf"
INDIGO = "#7c8cff"
AMBER = "#f5b85a"
TEXT = "#eef2ff"
MUTED = "#97a3bd"

# --------------------------------------------------------------------------- #
# Power BI embed
# --------------------------------------------------------------------------- #
# Paste the published report link here, or set the POWERBI_EMBED_URL environment
# variable. In Power BI: File > Publish > Publish to web > Create embed code, then
# copy the link that starts with https://app.powerbi.com/view?r=
POWERBI_EMBED_URL_DEFAULT = (
    "https://app.powerbi.com/view?r=eyJrIjoiMjVmYzkyNjQtYjMxMy00ZTRkLTlmYzYtYjA2MjNjNmY2ZjViIiwidCI6IjJiNzczZDk5LWYyMjktNDcwNC1iNTYyLTVhMzE5ODgzMTc3OSIsImMiOjh9"
)
POWERBI_EMBED_HEIGHT = 900

POWERBI_URL = (os.getenv("POWERBI_EMBED_URL") or "").strip() or POWERBI_EMBED_URL_DEFAULT.strip()

PLOT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.015)",
    font=dict(color=MUTED, size=12),
    margin=dict(l=10, r=14, t=18, b=10),
    hoverlabel=dict(bgcolor="#0b1020", bordercolor="rgba(255,255,255,0.14)", font=dict(color="#eef2ff")),
)


def style_axes(fig):
    """Muted grid on the dark surface, matching the API landing page."""
    grid = "rgba(255,255,255,0.055)"
    line = "rgba(255,255,255,0.10)"
    fig.update_xaxes(gridcolor=grid, zerolinecolor=line, linecolor=line, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=grid, zerolinecolor=line, linecolor=line, tickfont=dict(color=MUTED))
    return fig

st.markdown(
    """
    <style>
    :root {
        --bg: #060911;
        --bg-soft: #0b1020;
        --panel: rgba(255, 255, 255, 0.035);
        --border: rgba(255, 255, 255, 0.09);
        --text: #eef2ff;
        --muted: #97a3bd;
        --faint: #6b7793;
        --teal: #2dd4bf;
        --indigo: #7c8cff;
        --amber: #f5b85a;
        --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
    }

    .stApp {
        background-color: #060911;
        background-image:
            radial-gradient(900px 520px at 12% -8%, rgba(45, 212, 191, 0.16), transparent 62%),
            radial-gradient(820px 480px at 88% 4%, rgba(124, 140, 255, 0.18), transparent 60%),
            radial-gradient(700px 420px at 50% 110%, rgba(244, 114, 182, 0.07), transparent 65%);
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] {background: transparent;}
    .block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1220px;}

    .brandbar {
        display: flex; align-items: center; justify-content: space-between;
        gap: 16px; padding-bottom: 18px; margin-bottom: 6px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.09);
    }
    .brand {display: flex; align-items: center; gap: 11px; font-weight: 650; letter-spacing: -0.01em; color: #eef2ff;}
    .logo {
        width: 32px; height: 32px; border-radius: 9px; background: #2dd4bf;
        display: inline-flex; align-items: center; justify-content: center;
        box-shadow: 0 0 22px rgba(45, 212, 191, 0.35);
    }
    .logo svg {width: 19px; height: 19px;}
    .brand-meta {color: #6b7793; font-size: 0.8rem; font-family: var(--mono);}

    .hero {padding: 26px 0 6px;}
    .eyebrow {
        display: inline-flex; align-items: center; gap: 8px;
        color: #97a3bd; font-size: 0.78rem; letter-spacing: 0.02em;
        text-transform: uppercase; font-weight: 600;
    }
    .eyebrow .dot {
        width: 7px; height: 7px; border-radius: 50%; background: #2dd4bf;
        box-shadow: 0 0 10px rgba(45, 212, 191, 0.9);
    }
    .hero h1 {
        font-size: 2.55rem; line-height: 1.08; letter-spacing: -0.025em;
        margin: 14px 0 12px; font-weight: 700; color: #eef2ff;
    }
    .hero h1 span {
        background: linear-gradient(90deg, #2dd4bf 0%, #7c8cff 100%);
        -webkit-background-clip: text; background-clip: text; color: transparent;
    }
    .lede {color: #97a3bd; font-size: 1rem; max-width: 760px; margin: 0 0 16px; line-height: 1.65;}
    .lede code {font-family: var(--mono); font-size: 0.88em; color: #2dd4bf;
        background: rgba(45, 212, 191, 0.08); padding: 1px 6px; border-radius: 6px;}
    .chips {display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 4px;}
    .chip {
        display: inline-block; padding: 4px 11px; border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.12); color: #97a3bd;
        font-size: 0.76rem; font-weight: 550; background: rgba(255, 255, 255, 0.02);
    }
    .chip-accent {border-color: rgba(245, 184, 90, 0.45); color: #f5b85a; background: rgba(245, 184, 90, 0.07);}
    .chip-mono {font-family: var(--mono); font-size: 0.72rem; padding: 2px 8px;}

    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.74rem; letter-spacing: 0.06em; text-transform: uppercase;
        color: #6b7793; font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.6rem; color: #eef2ff; letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums; font-weight: 650;
    }
    div[data-testid="stMetricDelta"] {font-family: var(--mono);}

    [data-testid="stTabs"] button[role="tab"] {color: #97a3bd; font-weight: 550;}
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {color: #eef2ff;}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {background-color: #2dd4bf;}
    [data-testid="stTabs"] [data-baseweb="tab-border"] {background-color: rgba(255, 255, 255, 0.09);}

    [data-testid="stSidebar"] {
        background: #0b1020; border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-testid="stSidebar"] h3 {color: #eef2ff; letter-spacing: -0.01em;}

    [data-testid="stDataFrame"] {border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 14px; overflow: hidden;}
    [data-testid="stExpander"] {
        border: 1px solid rgba(255, 255, 255, 0.09); border-radius: 12px;
        background: rgba(255, 255, 255, 0.02);
    }
    [data-testid="stCaptionContainer"] p {color: #6b7793;}
    [data-testid="stDownloadButton"] button {
        background: #2dd4bf; color: #04140f; font-weight: 650; border: 0; border-radius: 10px;
    }
    [data-testid="stDownloadButton"] button:hover {background: #5eead4; color: #04140f;}
    hr {border-color: rgba(255, 255, 255, 0.08);}
    a {color: #2dd4bf;}
    .section-note {color: #6b7793; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Locating the reports folder
# --------------------------------------------------------------------------- #
def find_reports_dir() -> Path:
    """Find the project's reports/ folder.

    Order: STORE_SALES_REPORTS_DIR, ./reports next to app.py, ../reports
    (app.py inside a subfolder of the project), then the working directory.
    """
    candidates: list[Path] = []
    env = os.getenv("STORE_SALES_REPORTS_DIR")
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        APP_DIR / "reports",
        APP_DIR.parent / "reports",
        Path.cwd() / "reports",
        Path.cwd().parent / "reports",
    ]
    for candidate in candidates:
        try:
            if candidate.is_dir() and any(candidate.glob("*.csv")):
                return candidate.resolve()
        except OSError:
            continue
    return (APP_DIR / "reports").resolve()


REPORTS_DIR = find_reports_dir()
PROJECT_DIR = REPORTS_DIR.parent


# --------------------------------------------------------------------------- #
# Column detection
# --------------------------------------------------------------------------- #
def _key(name: object) -> str:
    """Normalise a column name so 'Store Nbr', 'store_nbr' and 'STORE-NBR' match."""
    text = str(name).strip().lower()
    for char in ("_", "-", "(", ")", "[", "]", "'", '"', "%"):
        text = text.replace(char, " ")
    return " ".join(text.split())


def find_col(
    df: pd.DataFrame,
    exact: tuple[str, ...] = (),
    contains: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
) -> str | None:
    """Return the first column matching an exact name, then a substring rule."""
    lookup = {_key(c): c for c in df.columns}
    for name in exact:
        if _key(name) in lookup:
            return lookup[_key(name)]
    for column in df.columns:
        key = _key(column)
        if any(token in key for token in contains) and not any(bad in key for bad in exclude):
            return column
    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
@dataclass
class Table:
    name: str
    filename: str
    expected: str
    df: pd.DataFrame | None = None
    error: str | None = None
    source_file: str = ""
    extra: dict = field(default_factory=dict)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_forecast(reports_dir: str) -> Table:
    table = Table(
        name="Forward forecast",
        filename="forecast.csv",
        expected="date, store_nbr, family, sales (units)   [id is optional]",
    )
    base = Path(reports_dir)
    used = None
    for candidate in ("forecast.csv", "forecast_detailed.csv"):
        path = base / candidate
        if path.exists():
            used = path
            break
    if used is None:
        table.error = (
            f"Missing file: **{table.filename}** in `reports/`. "
            f"Expected columns: {table.expected}"
        )
        return table

    try:
        raw = read_csv(used)
    except Exception as exc:  # noqa: BLE001
        table.error = f"Could not read `{used.name}`: {exc}"
        return table

    date_col = find_col(raw, exact=("date", "ds"), contains=("date",))
    store_col = find_col(
        raw, exact=("store_nbr", "store", "store_number", "store_id"), contains=("store",),
        exclude=("city", "state", "type", "cluster"),
    )
    family_col = find_col(raw, exact=("family", "product_family"), contains=("family", "product"))
    sales_col = find_col(
        raw, exact=("sales", "forecast", "forecast_sales", "units", "predicted_sales"),
        contains=("sales", "forecast", "unit", "prediction", "yhat"),
        exclude=("actual", "error", "lower", "upper", "onpromotion", "pct"),
    )

    missing = [
        label
        for label, col in (
            ("date", date_col), ("store_nbr", store_col), ("family", family_col), ("sales", sales_col)
        )
        if col is None
    ]
    if missing:
        table.error = (
            f"`{used.name}` is missing the column(s) **{', '.join(missing)}**. "
            f"Found columns: {', '.join(map(str, raw.columns))}. Expected: {table.expected}"
        )
        return table

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce"),
            "store_nbr": pd.to_numeric(raw[store_col], errors="coerce"),
            "family": raw[family_col].astype(str).str.strip(),
            "units": numeric(raw[sales_col]),
        }
    ).dropna(subset=["date", "units"])
    df["store_nbr"] = df["store_nbr"].fillna(-1).astype("int64")

    promo_col = find_col(raw, exact=("onpromotion",), contains=("promotion",))
    if promo_col is not None:
        df["onpromotion"] = pd.to_numeric(raw[promo_col], errors="coerce").fillna(0).astype("int64")

    table.df = df.sort_values(["date", "store_nbr", "family"], ignore_index=True)
    table.source_file = used.name
    if used.name != table.filename:
        table.extra["fallback"] = True
    return table


@st.cache_data(show_spinner=False)
def load_validation(reports_dir: str) -> Table:
    table = Table(
        name="Holdout (actual vs predicted)",
        filename="validation_actual_vs_predicted.csv",
        expected="date, store_nbr, family, actual_sales, predicted_sales   [absolute_error is optional]",
    )
    path = Path(reports_dir) / table.filename
    if not path.exists():
        table.error = (
            f"Missing file: **{table.filename}** in `reports/`. Expected columns: {table.expected}"
        )
        return table
    try:
        raw = read_csv(path)
    except Exception as exc:  # noqa: BLE001
        table.error = f"Could not read `{table.filename}`: {exc}"
        return table

    date_col = find_col(raw, exact=("date", "ds"), contains=("date",))
    store_col = find_col(
        raw, exact=("store_nbr", "store", "store_number", "store_id"), contains=("store",),
        exclude=("city", "state", "type", "cluster"),
    )
    family_col = find_col(raw, exact=("family", "product_family"), contains=("family", "product"))
    actual_col = find_col(raw, exact=("actual_sales", "actual", "y_true", "sales"), contains=("actual", "true"))
    pred_col = find_col(
        raw, exact=("predicted_sales", "predicted", "prediction", "yhat", "forecast", "sales"),
        contains=("predict", "yhat", "forecast"),
        exclude=("actual", "error", "lower", "upper"),
    )

    missing = [
        label
        for label, col in (
            ("date", date_col), ("store_nbr", store_col), ("family", family_col),
            ("actual_sales", actual_col), ("predicted_sales", pred_col),
        )
        if col is None
    ]
    if missing:
        table.error = (
            f"`{table.filename}` is missing the column(s) **{', '.join(missing)}**. "
            f"Found columns: {', '.join(map(str, raw.columns))}. Expected: {table.expected}"
        )
        return table

    df = pd.DataFrame(
        {
            "date": pd.to_datetime(raw[date_col], errors="coerce"),
            "store_nbr": pd.to_numeric(raw[store_col], errors="coerce"),
            "family": raw[family_col].astype(str).str.strip(),
            "actual": numeric(raw[actual_col]),
            "predicted": numeric(raw[pred_col]),
        }
    ).dropna(subset=["date", "actual", "predicted"])
    df["store_nbr"] = df["store_nbr"].fillna(-1).astype("int64")
    df["absolute_error"] = (df["predicted"] - df["actual"]).abs()
    table.df = df.sort_values(["date", "store_nbr", "family"], ignore_index=True)
    table.source_file = table.filename
    return table


@st.cache_data(show_spinner=False)
def load_model_eval(reports_dir: str) -> Table:
    table = Table(
        name="Model comparison",
        filename="model_evaluation.csv",
        expected="Model, MAE, RMSE, RMSLE, Improvement vs baseline (%)",
    )
    path = Path(reports_dir) / table.filename
    if not path.exists():
        table.error = (
            f"Missing file: **{table.filename}** in `reports/`. Expected columns: {table.expected}"
        )
        return table
    try:
        raw = read_csv(path)
    except Exception as exc:  # noqa: BLE001
        table.error = f"Could not read `{table.filename}`: {exc}"
        return table

    model_col = find_col(raw, exact=("model", "model_name", "name"), contains=("model", "name"))
    mae_col = find_col(raw, exact=("mae",), contains=("mae",))
    rmse_col = find_col(raw, exact=("rmse",), contains=("rmse",))
    rmsle_col = find_col(raw, exact=("rmsle",), contains=("rmsle",))
    imp_col = find_col(raw, exact=("improvement vs baseline (%)", "improvement", "improvement_pct"),
                       contains=("improve",))

    missing = [
        label for label, col in (("Model", model_col), ("MAE", mae_col), ("RMSLE", rmsle_col)) if col is None
    ]
    if missing:
        table.error = (
            f"`{table.filename}` is missing the column(s) **{', '.join(missing)}**. "
            f"Found columns: {', '.join(map(str, raw.columns))}. Expected: {table.expected}"
        )
        return table

    df = pd.DataFrame({"model": raw[model_col].astype(str).str.strip(), "mae": numeric(raw[mae_col])})
    df["rmse"] = numeric(raw[rmse_col]) if rmse_col is not None else float("nan")
    df["rmsle"] = numeric(raw[rmsle_col])
    df["improvement"] = numeric(raw[imp_col]) if imp_col is not None else float("nan")
    df = df.dropna(subset=["rmsle"]).sort_values("rmsle", ignore_index=True)

    baseline = df[df["model"].str.lower().str.contains("baseline|naive|seasonal")]
    best = df.iloc[0] if len(df) else None
    if baseline.empty is False and best is not None:
        base_rmsle = float(baseline["rmsle"].iloc[0])
        if base_rmsle:
            table.extra["improvement_calc"] = (base_rmsle - float(best["rmsle"])) / base_rmsle * 100
            table.extra["baseline_rmsle"] = base_rmsle
    table.df = df
    table.source_file = table.filename
    return table


@st.cache_data(show_spinner=False)
def load_features(reports_dir: str) -> Table:
    table = Table(
        name="Feature importance",
        filename="feature_importance.csv",
        expected="Feature, Gain Importance, Split Importance",
    )
    path = Path(reports_dir) / table.filename
    if not path.exists():
        table.error = (
            f"Missing file: **{table.filename}** in `reports/`. Expected columns: {table.expected}"
        )
        return table
    try:
        raw = read_csv(path)
    except Exception as exc:  # noqa: BLE001
        table.error = f"Could not read `{table.filename}`: {exc}"
        return table

    feature_col = find_col(raw, exact=("feature", "feature_name", "name"), contains=("feature", "name"))
    gain_col = find_col(raw, exact=("gain importance", "gain", "importance"), contains=("gain", "importance"))
    split_col = find_col(raw, exact=("split importance", "split"), contains=("split",))

    missing = [
        label for label, col in (("Feature", feature_col), ("Gain Importance", gain_col)) if col is None
    ]
    if missing:
        table.error = (
            f"`{table.filename}` is missing the column(s) **{', '.join(missing)}**. "
            f"Found columns: {', '.join(map(str, raw.columns))}. Expected: {table.expected}"
        )
        return table

    df = pd.DataFrame({"feature": raw[feature_col].astype(str).str.strip(), "gain": numeric(raw[gain_col])})
    df["split"] = numeric(raw[split_col]) if split_col is not None else float("nan")
    df = df.dropna(subset=["gain"]).sort_values("gain", ascending=False, ignore_index=True)
    table.df = df
    table.source_file = table.filename
    return table


@st.cache_data(show_spinner=False)
def load_cleaning(reports_dir: str) -> Table:
    table = Table(
        name="Data quality report",
        filename="data_cleaning_report.csv",
        expected="Check, Action, Result",
    )
    path = Path(reports_dir) / table.filename
    if not path.exists():
        table.error = (
            f"Missing file: **{table.filename}** in `reports/`. Expected columns: {table.expected}"
        )
        return table
    try:
        raw = read_csv(path)
    except Exception as exc:  # noqa: BLE001
        table.error = f"Could not read `{table.filename}`: {exc}"
        return table

    check_col = find_col(raw, exact=("check", "issue", "step"), contains=("check", "issue", "step"))
    action_col = find_col(raw, exact=("action", "handling"), contains=("action", "handling", "fix"))
    result_col = find_col(raw, exact=("result", "outcome"), contains=("result", "outcome", "status"))

    if check_col is None:
        table.error = (
            f"`{table.filename}` is missing the **Check** column. "
            f"Found columns: {', '.join(map(str, raw.columns))}. Expected: {table.expected}"
        )
        return table

    df = pd.DataFrame({"check": raw[check_col].astype(str).str.strip()})
    df["action"] = raw[action_col].astype(str).str.strip() if action_col else ""
    df["result"] = raw[result_col].astype(str).str.strip() if result_col else ""
    table.df = df
    table.source_file = table.filename
    return table


@st.cache_data(show_spinner=False)
def load_stores(project_dir: str) -> pd.DataFrame | None:
    """Optional cleaned/stores.csv, used only for nicer store labels."""
    for candidate in (Path(project_dir) / "cleaned" / "stores.csv", Path(project_dir) / "stores.csv"):
        if candidate.exists():
            try:
                raw = read_csv(candidate)
            except Exception:  # noqa: BLE001
                return None
            store_col = find_col(raw, exact=("store_nbr", "store"), contains=("store",))
            if store_col is None:
                return None
            df = pd.DataFrame({"store_nbr": pd.to_numeric(raw[store_col], errors="coerce")})
            df["city"] = raw[find_col(raw, exact=("city",), contains=("city",))].astype(str) if find_col(
                raw, exact=("city",), contains=("city",)
            ) else ""
            df["state"] = raw[find_col(raw, exact=("state",), contains=("state",))].astype(str) if find_col(
                raw, exact=("state",), contains=("state",)
            ) else ""
            return df.dropna(subset=["store_nbr"]).astype({"store_nbr": "int64"})
    return None


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def rmsle(actual: pd.Series, predicted: pd.Series) -> float:
    a = np.log1p(actual.clip(lower=0).to_numpy(dtype=float))
    p = np.log1p(predicted.clip(lower=0).to_numpy(dtype=float))
    return float(np.sqrt(np.mean((p - a) ** 2)))


def fmt_units(value: float) -> str:
    return f"{value:,.2f}"


def fmt_int(value: float) -> str:
    return f"{value:,.0f}"


# --------------------------------------------------------------------------- #
# Load everything
# --------------------------------------------------------------------------- #
forecast_t = load_forecast(str(REPORTS_DIR))
validation_t = load_validation(str(REPORTS_DIR))
models_t = load_model_eval(str(REPORTS_DIR))
features_t = load_features(str(REPORTS_DIR))
cleaning_t = load_cleaning(str(REPORTS_DIR))
stores_df = load_stores(str(PROJECT_DIR))

forecast = forecast_t.df
validation = validation_t.df

core = forecast if forecast is not None else validation
if core is None or core.empty:
    st.error(
        "No forecast data could be loaded.\n\n"
        f"Looking in: `{REPORTS_DIR}`\n\n"
        f"- **{forecast_t.filename}** -> {forecast_t.error or 'no rows'}\n"
        f"- **{validation_t.filename}** -> {validation_t.error or 'no rows'}\n\n"
        f"Expected forecast columns: {forecast_t.expected}"
    )
    st.stop()


# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
store_labels: dict[int, str] = {}
if stores_df is not None:
    for _, row in stores_df.iterrows():
        label = f"Store {int(row['store_nbr'])}"
        if str(row.get("city", "")).strip():
            label += f" - {str(row['city']).strip()}"
        store_labels[int(row["store_nbr"])] = label

all_stores = sorted({int(s) for s in core["store_nbr"].unique()})
all_families = sorted(core["family"].unique())

with st.sidebar:
    st.markdown("### Filters")
    st.caption("Every figure in every tab is recalculated from this selection.")

    store_choice = st.selectbox(
        "Store",
        options=[None] + all_stores,
        format_func=lambda s: "All stores" if s is None else store_labels.get(s, f"Store {s}"),
    )
    family_choice = st.selectbox("Product family", options=["All families"] + all_families)

    date_source = forecast if forecast is not None else core
    dmin = date_source["date"].min().date()
    dmax = date_source["date"].max().date()
    if dmin < dmax:
        start, end = st.slider(
            "Date range (forward forecast window)",
            min_value=dmin,
            max_value=dmax,
            value=(dmin, dmax),
            format="DD MMM YYYY",
        )
    else:
        start = end = dmin
        st.caption(f"Single forecast day: {dmin:%d %b %Y}")

    st.divider()
    with st.expander("Data files"):
        for t in (forecast_t, validation_t, models_t, features_t, cleaning_t):
            icon = "✅" if t.df is not None else "❌"
            st.caption(f"{icon} {t.filename}")
        st.caption(f"Folder: `{REPORTS_DIR}`")


def apply_filters(df: pd.DataFrame, use_dates: bool) -> pd.DataFrame:
    out = df
    if store_choice is not None:
        out = out[out["store_nbr"] == store_choice]
    if family_choice != "All families":
        out = out[out["family"] == family_choice]
    if use_dates:
        out = out[(out["date"] >= pd.Timestamp(start)) & (out["date"] <= pd.Timestamp(end))]
    return out


f_forecast = apply_filters(forecast, True) if forecast is not None else pd.DataFrame()
f_validation = apply_filters(validation, False) if validation is not None else pd.DataFrame()

# headline numbers
n_rows = len(f_forecast)
total_units = float(f_forecast["units"].sum()) if n_rows else 0.0
holdout_mae = float(f_validation["absolute_error"].mean()) if len(f_validation) else None
holdout_rmsle = (
    rmsle(f_validation["actual"], f_validation["predicted"]) if len(f_validation) else None
)

best_model = models_t.df.iloc[0] if models_t.df is not None and len(models_t.df) else None
best_improvement = None
if best_model is not None:
    best_improvement = models_t.extra.get("improvement_calc")
    if best_improvement is None and pd.notna(best_model.get("improvement")):
        best_improvement = float(best_model["improvement"])


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
forecast_window = ""
if forecast is not None and len(forecast):
    forecast_window = f"{forecast['date'].min():%d %b %Y} to {forecast['date'].max():%d %b %Y}"
holdout_window = ""
if validation is not None and len(validation):
    holdout_window = f"{validation['date'].min():%d %b %Y} to {validation['date'].max():%d %b %Y}"

st.markdown(
    """
    <div class="brandbar">
      <div class="brand">
        <span class="logo">
          <svg viewBox="0 0 24 24" fill="none" stroke="#04140f" stroke-width="2.2"
               stroke-linecap="round" stroke-linejoin="round">
            <path d="M4 17l5-6 4 3 7-9" />
            <path d="M4 21h16" />
          </svg>
        </span>
        <span>Store Sales Dashboard</span>
        <span class="chip chip-mono">v1.0</span>
      </div>
      <div class="brand-meta">streamlit &middot; reports/ &middot; no API needed</div>
    </div>
    <div class="hero">
      <span class="eyebrow"><span class="dot"></span>Streamlit &middot; Python 3.10 &middot; 54 stores &middot; 33 families</span>
      <h1>Your sales forecast,<br /><span>in one view.</span></h1>
      <p class="lede">
        One page for the whole project: the forward forecast, the holdout check, the model comparison
        and feature importance, and the data quality notes. It reads the project's own
        <code>reports/</code> folder, so it opens in seconds and needs no API.
      </p>
      <div class="chips">
        <span class="chip">Corporacion Favorita</span>
        <span class="chip">54 stores</span>
        <span class="chip">33 product families</span>
        <span class="chip chip-accent">Units of volume, not revenue</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    f"Holdout (actual vs predicted): {holdout_window or 'n/a'}  ·  "
    f"Forward forecast (no actuals): {forecast_window or 'n/a'}  ·  "
    f"Best model: {best_model['model'] if best_model is not None else 'n/a'}"
)

tab_overview, tab_forecast, tab_model, tab_quality, tab_powerbi = st.tabs(
    [
        "Overview",
        "Forecast explorer",
        "Model performance",
        "Data quality and limitations",
        "Power BI dashboard",
    ]
)

# --------------------------------------------------------------------------- #
# Tab 1 - Overview
# --------------------------------------------------------------------------- #
with tab_overview:
    st.markdown("#### Headline results")
    st.caption(
        "Forecast figures follow the sidebar filters. Holdout MAE and RMSLE are recomputed on the "
        "same store and family selection over the full holdout window."
    )

    days = f_forecast["date"].dt.date.nunique() if n_rows else 0
    per_day = total_units / days if days else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Forecast rows", fmt_int(n_rows), help="Store x family x day rows in the selection")
    c2.metric("Total forecast units", fmt_units(total_units), help="Sum of predicted units, not revenue")
    c3.metric("Average units per day", fmt_units(per_day))

    st.markdown("")
    d1, d2, d3 = st.columns(3)
    d1.metric("Holdout MAE", f"{holdout_mae:,.4f}" if holdout_mae is not None else "n/a",
              help="Mean absolute error on the 31 Jul - 15 Aug 2017 holdout, units per store-family-day")
    d2.metric("Holdout RMSLE", f"{holdout_rmsle:.4f}" if holdout_rmsle is not None else "n/a",
              help="Root mean squared log error on the same holdout")
    d3.metric("Improvement vs baseline", f"{best_improvement:.1f}%" if best_improvement is not None else "n/a",
              help="RMSLE reduction of the best model against the baseline, from model_evaluation.csv")

    st.markdown("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Stores in selection", fmt_int(f_forecast["store_nbr"].nunique()) if n_rows else "0")
    m2.metric("Families in selection", fmt_int(f_forecast["family"].nunique()) if n_rows else "0")
    m3.metric("Forecast days", fmt_int(days))

    st.markdown("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("##### What the model does")
        st.markdown(
            "- Predicts daily unit volume for each **store and product family** pair.\n"
            "- Trained on 2013-2017 history, validated on the last 16 days of training data "
            "(31 Jul - 15 Aug 2017).\n"
            "- Then used to forecast the competition window, 16-31 Aug 2017, where no actuals exist.\n"
            "- Features: calendar, store metadata, holiday counts, oil price, promotions, and "
            "lag / rolling means at 16, 21 and 30 days."
        )
    with right:
        st.markdown("##### Read the numbers this way")
        st.markdown(
            "- **MAE** is in units per store-family-day: an average miss of about "
            f"{holdout_mae:,.1f} units where a series sells a few hundred a day.\n"
            if holdout_mae is not None
            else "- MAE is in units per store-family-day.\n"
        )
        st.markdown(
            "- **RMSLE** is scale free, so small families count as much as GROCERY I.\n"
            "- Every quantity on this dashboard is **units of product**, never currency."
        )

    if n_rows == 0:
        st.warning("The current filters select no forecast rows. Widen the date range or pick another family.")

# --------------------------------------------------------------------------- #
# Tab 2 - Forecast explorer
# --------------------------------------------------------------------------- #
with tab_forecast:
    if forecast is None:
        st.error(forecast_t.error)
    elif n_rows == 0:
        st.warning("No forecast rows for this selection. Adjust the filters in the sidebar.")
    else:
        st.markdown("#### Forward forecast: 16-31 Aug 2017")
        st.caption(
            "No actual values exist in this window, so nothing here is scored. "
            "The holdout below is a different period and is kept apart on purpose."
        )

        daily = (
            f_forecast.groupby("date", as_index=False)["units"].sum().sort_values("date")
        )
        if HAS_PLOTLY:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=daily["date"],
                    y=daily["units"],
                    mode="lines+markers",
                    name="Forecast units",
                    line=dict(color=TEAL, width=3),
                    marker=dict(size=7, color=TEAL, line=dict(color="#04140f", width=1)),
                    fill="tozeroy",
                    fillcolor="rgba(45, 212, 191, 0.10)",
                    hovertemplate="%{x|%a %d %b}<br>%{y:,.0f} units<extra></extra>",
                )
            )
            fig.update_layout(
                **PLOT_BASE,
                height=360,
                yaxis_title="Units per day",
                xaxis_title=None,
                showlegend=False,
                hovermode="x unified",
            )
            st.plotly_chart(style_axes(fig), use_container_width=True)
        else:
            st.line_chart(daily.set_index("date")["units"])

        st.markdown("##### Forecast rows")
        table_df = f_forecast[["date", "store_nbr", "family", "units"]].copy()
        if "onpromotion" in f_forecast.columns:
            table_df["onpromotion"] = f_forecast["onpromotion"].values
        st.dataframe(
            table_df.sort_values(["date", "store_nbr", "family"]),
            use_container_width=True,
            hide_index=True,
            height=320,
            column_config={
                "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                "store_nbr": st.column_config.NumberColumn("Store", format="%d"),
                "family": st.column_config.TextColumn("Product family", width="medium"),
                "units": st.column_config.NumberColumn("Units", format="%,.2f"),
                "onpromotion": st.column_config.NumberColumn("On promotion", format="%d"),
            },
        )

        dl_col, info_col = st.columns([1, 3])
        csv_bytes = table_df.to_csv(index=False).encode("utf-8")
        dl_col.download_button(
            "Download this selection (CSV)",
            data=csv_bytes,
            file_name="forecast_selection.csv",
            mime="text/csv",
            use_container_width=True,
        )
        info_col.caption(f"{len(table_df):,} rows, {total_units:,.2f} units in total.")

        st.divider()
        st.markdown("#### Holdout check: 31 Jul - 15 Aug 2017")
        st.caption(
            "The last 16 days of training data, where actual and predicted both exist. "
            "These are the rows behind the MAE and RMSLE in the Overview. Kept separate from the "
            "forward forecast above: a different period, and actuals are known here."
        )

        if validation is None:
            st.error(validation_t.error)
        elif len(f_validation) == 0:
            st.info("No holdout rows for this store and family selection.")
        else:
            vd = (
                f_validation.groupby("date", as_index=False)[["actual", "predicted"]].sum().sort_values("date")
            )
            if HAS_PLOTLY:
                fig2 = go.Figure()
                fig2.add_trace(
                    go.Scatter(
                        x=vd["date"], y=vd["actual"], mode="lines+markers", name="Actual units",
                        line=dict(color=TEXT, width=3),
                        hovertemplate="%{x|%a %d %b}<br>actual %{y:,.0f}<extra></extra>",
                    )
                )
                fig2.add_trace(
                    go.Scatter(
                        x=vd["date"], y=vd["predicted"], mode="lines+markers", name="Predicted units",
                        line=dict(color=AMBER, width=2.5, dash="dash"),
                        hovertemplate="%{x|%a %d %b}<br>predicted %{y:,.0f}<extra></extra>",
                    )
                )
                fig2.update_layout(
                    **PLOT_BASE,
                    height=340,
                    yaxis_title="Units per day",
                    xaxis_title=None,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                                bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
                    hovermode="x unified",
                )
                st.plotly_chart(style_axes(fig2), use_container_width=True)
            else:
                st.line_chart(vd.set_index("date")[["actual", "predicted"]])
            st.caption(
                "The vertical axis is zoomed to show how close the two lines run; it does not start at zero."
            )

            h1, h2, h3 = st.columns(3)
            h1.metric("Holdout rows", fmt_int(len(f_validation)))
            h2.metric("MAE", f"{holdout_mae:,.4f}")
            h3.metric("RMSLE", f"{holdout_rmsle:.4f}")

            with st.expander("Holdout rows (actual vs predicted)"):
                vt = f_validation[["date", "store_nbr", "family", "actual", "predicted", "absolute_error"]]
                st.dataframe(
                    vt.sort_values(["date", "store_nbr", "family"]),
                    use_container_width=True,
                    hide_index=True,
                    height=300,
                    column_config={
                        "date": st.column_config.DateColumn("Date", format="DD MMM YYYY"),
                        "store_nbr": st.column_config.NumberColumn("Store", format="%d"),
                        "actual": st.column_config.NumberColumn("Actual units", format="%,.2f"),
                        "predicted": st.column_config.NumberColumn("Predicted units", format="%,.2f"),
                        "absolute_error": st.column_config.NumberColumn("Abs. error", format="%,.2f"),
                    },
                )
                st.download_button(
                    "Download holdout selection (CSV)",
                    data=vt.to_csv(index=False).encode("utf-8"),
                    file_name="holdout_selection.csv",
                    mime="text/csv",
                )

# --------------------------------------------------------------------------- #
# Tab 3 - Model performance
# --------------------------------------------------------------------------- #
with tab_model:
    if models_t.df is None:
        st.error(models_t.error)
    else:
        models = models_t.df
        best = models.iloc[0]
        st.markdown("#### Model comparison")
        st.caption(
            "All models are scored on the same holdout window (31 Jul - 15 Aug 2017). "
            "Lower is better on every metric."
        )

        k1, k2, k3, k4 = st.columns([1.7, 1, 1, 1.2])
        k1.metric("Best model", best["model"])
        k2.metric("RMSLE", f"{best['rmsle']:.4f}")
        k3.metric("MAE", f"{best['mae']:,.2f}")
        k4.metric(
            "Improvement vs baseline",
            f"{best_improvement:.1f}%" if best_improvement is not None else "n/a",
        )

        show = models.copy()
        show.insert(0, "Rank", range(1, len(show) + 1))
        show["Best"] = ["yes" if i == 0 else "" for i in range(len(show))]
        show = show.rename(
            columns={"model": "Model", "mae": "MAE", "rmse": "RMSE", "rmsle": "RMSLE",
                     "improvement": "Improvement vs baseline (%)"}
        )
        st.dataframe(
            show[["Rank", "Model", "MAE", "RMSE", "RMSLE", "Improvement vs baseline (%)", "Best"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Rank": st.column_config.NumberColumn(width="small"),
                "MAE": st.column_config.NumberColumn(format="%,.2f"),
                "RMSE": st.column_config.NumberColumn(format="%,.2f"),
                "RMSLE": st.column_config.NumberColumn(format="%.4f"),
                "Improvement vs baseline (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Best": st.column_config.TextColumn(width="small"),
            },
        )

        if models_t.extra.get("baseline_rmsle"):
            st.caption(
                f"Baseline RMSLE {models_t.extra['baseline_rmsle']:.4f} → best {best['rmsle']:.4f}, "
                f"a {(models_t.extra['improvement_calc']):.1f}% reduction in log error."
            )

        st.divider()
        st.markdown("#### What drives the forecast")
        if features_t.df is None:
            st.error(features_t.error)
        else:
            features = features_t.df
            top_n = min(15, len(features))
            top = features.head(top_n).iloc[::-1]
            if HAS_PLOTLY:
                fig3 = go.Figure(
                    go.Bar(
                        x=top["gain"],
                        y=top["feature"],
                        orientation="h",
                        marker=dict(color=TEAL),
                        hovertemplate="%{y}: gain %{x:,.0f}<extra></extra>",
                    )
                )
                fig3.update_layout(
                    **PLOT_BASE,
                    height=max(360, 28 * top_n),
                    xaxis_title="Gain importance (LightGBM)",
                    yaxis_title=None,
                    showlegend=False,
                )
                st.plotly_chart(style_axes(fig3), use_container_width=True)
            else:
                st.bar_chart(top.set_index("feature")["gain"])

            st.caption(
                "Lag and rolling-mean features carry most of the signal, which is what you expect "
                "for daily unit volume: the same store and family on the same weekday one to four "
                "weeks earlier."
            )
            with st.expander("Full feature table"):
                ft = features.rename(columns={"feature": "Feature", "gain": "Gain importance",
                                              "split": "Split importance"})
                st.dataframe(
                    ft,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Gain importance": st.column_config.NumberColumn(format="%,.0f"),
                        "Split importance": st.column_config.NumberColumn(format="%,.0f"),
                    },
                )

# --------------------------------------------------------------------------- #
# Tab 4 - Data quality and limitations
# --------------------------------------------------------------------------- #
with tab_quality:
    st.markdown("#### Data quality checks")
    if cleaning_t.df is None:
        st.error(cleaning_t.error)
    else:
        cq = cleaning_t.df.rename(columns={"check": "Check", "action": "Action", "result": "Result"})
        st.dataframe(cq, use_container_width=True, hide_index=True, height=min(430, 40 * len(cq) + 60))
        st.caption(f"Source: reports/{cleaning_t.filename}")

    st.markdown("#### Files the dashboard reads")
    status_rows = []
    for t in (forecast_t, validation_t, models_t, features_t, cleaning_t):
        status_rows.append(
            {
                "File": f"reports/{t.filename}",
                "Status": "loaded" if t.df is not None else "missing or unreadable",
                "Rows": fmt_int(len(t.df)) if t.df is not None else "-",
                "Expected columns": t.expected,
            }
        )
    detailed = REPORTS_DIR / "forecast_detailed.csv"
    status_rows.append(
        {
            "File": "reports/forecast_detailed.csv",
            "Status": "available (fallback)" if detailed.exists() else "not found (optional)",
            "Rows": "-",
            "Expected columns": forecast_t.expected + "   [extra columns are ignored]",
        }
    )
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True, hide_index=True)

    st.markdown("#### Limitations worth saying out loud")
    st.markdown(
        """
- **Units, not revenue.** `sales` in this dataset is the number of units sold. There is no price
  column, so this dashboard never claims money. Total units is a volume measure only.
- **Two periods, never one line.** The holdout (31 Jul - 15 Aug 2017) has actuals and is scored.
  The forward forecast (16-31 Aug 2017) has no actuals and cannot be scored. They are shown as
  separate charts with separate labels.
- **The holdout is the last 16 days of training data.** It is a fair time split, but it is still
  August, so it says little about performance in a different month or after a regime change.
- **Zero-sales rows.** Many store-family-day rows sell nothing. MAE treats those misses in units,
  RMSLE in log space, which is why the two numbers tell slightly different stories.
- **Aggregate error hides the tail.** A 61-unit average miss is dominated by high-volume families;
  small families can be off by 100% and barely move MAE.
- **Forecast horizon is 16 days.** Nothing here supports a monthly or quarterly plan.
- **Store metadata and holidays come from static files.** New stores, new families or a changed
  holiday calendar would need a retrain, not a rerun of this app.
- **The app reads precomputed results.** It does not train or call the model at request time, so
  what you see is exactly what the notebook produced.
        """
    )
    st.caption(
        "Built for the capstone defense. Data: Corporacion Favorita grocery sales (Kaggle Store Sales)."
    )

# --------------------------------------------------------------------------- #
# Tab 5 - Power BI dashboard
# --------------------------------------------------------------------------- #
with tab_powerbi:
    st.markdown("#### Power BI dashboard")
    st.caption(
        "The Power BI report published from this project, embedded live in the page. "
        "Same model, same numbers: units of volume, not revenue."
    )

    if not POWERBI_URL:
        st.info(
            "Add your published Power BI link to show the report here. "
            "The other four tabs do not depend on it and work exactly as before."
        )
        st.markdown(
            "**1. Publish the report.** In Power BI Desktop: **File > Publish > Publish to web "
            "> Create embed code**, then copy the link that starts with "
            "`https://app.powerbi.com/view?r=`."
        )
        st.markdown("**2. Give the link to the app**, either way:")
        st.code(
            "# Option A: environment variable, then start the app\n"
            "set POWERBI_EMBED_URL=https://app.powerbi.com/view?r=YOUR_REPORT_ID\n"
            "streamlit run app.py",
            language="bat",
        )
        st.code(
            "# Option B: paste it at the top of app.py\n"
            'POWERBI_EMBED_URL_DEFAULT = "https://app.powerbi.com/view?r=YOUR_REPORT_ID"',
            language="python",
        )
        st.caption(
            "On Streamlit Community Cloud, paste the link into the same place at the top of app.py."
        )
    elif not POWERBI_URL.lower().startswith(("http://", "https://")):
        st.error(
            "POWERBI_EMBED_URL must start with https:// and be a Power BI 'Publish to web' link "
            "(https://app.powerbi.com/view?r=...)."
        )
    else:
        components.html(
            f'<iframe title="Power BI report" width="100%" height="{POWERBI_EMBED_HEIGHT}" '
            f'src="{html.escape(POWERBI_URL, quote=True)}" frameborder="0" allowfullscreen="true" '
            'style="border:1px solid rgba(255,255,255,0.09);border-radius:14px;'
            'background:#0b1020;display:block;"></iframe>',
            height=POWERBI_EMBED_HEIGHT + 16,
            scrolling=False,
        )
        st.caption(
            "Live embed of the published report. If the frame stays empty, open the link in a "
            "browser first: it has to be a 'Publish to web' link, not the workspace link."
        )
