from __future__ import annotations

import numpy as np
import pandas as pd


def _history(project_dir):
    train = pd.read_csv(project_dir / "cleaned" / "train.csv", parse_dates=["date"])
    return train[(train["store_nbr"] == 1) & (train["family"] == "AUTOMOTIVE")].set_index("date")["sales"]


def test_features_match_the_notebook_maths(client, project_dir):
    response = client.post(
        "/api/v1/features/build",
        json={"records": [{"date": "2017-08-16", "store_nbr": 1, "family": "AUTOMOTIVE", "onpromotion": 0}]},
    )
    assert response.status_code == 200
    body = response.json()
    row = body["data"][0]
    features = row["features"]

    history = _history(project_dir)
    daily = history.reindex(pd.date_range(history.index.min(), "2017-08-16", freq="D"))

    target = pd.Timestamp("2017-08-16")
    assert features["sales_lag_16"] == round(float(daily.get(target - pd.Timedelta(days=16), np.nan)), 6)
    assert features["sales_lag_21"] == round(float(daily.get(target - pd.Timedelta(days=21), np.nan)), 6)
    assert features["sales_lag_30"] == round(float(daily.get(target - pd.Timedelta(days=30), np.nan)), 6)

    window_7 = daily.loc[target - pd.Timedelta(days=22) : target - pd.Timedelta(days=16)]
    window_30 = daily.loc[target - pd.Timedelta(days=45) : target - pd.Timedelta(days=16)]
    assert abs(features["rolling_mean_7_lag16"] - float(window_7.mean())) < 1e-6
    assert abs(features["rolling_mean_30_lag16"] - float(window_30.mean())) < 1e-6

    assert features["year"] == 2017 and features["month"] == 8 and features["day"] == 16
    assert features["dayofweek"] == 2
    assert features["is_weekend"] == 0
    assert features["city"] == "Quito"
    assert features["state"] == "Pichincha"
    assert features["type"] == "D"
    assert features["cluster"] == 13
    assert features["family"] == "AUTOMOTIVE"
    assert features["avg_transactions_weekday"] > 0
    assert len(body["model_features"]) == 21


def test_features_are_calendar_based_across_the_missing_christmas_day(client, project_dir):
    """train.csv has no 25 December rows.

    The notebook's warning is that a row based shift would reach 24 December
    instead. A calendar based lag must return nothing rather than the value of
    the day before.
    """
    response = client.post(
        "/api/v1/features/build",
        json={"records": [{"date": "2017-01-10", "store_nbr": 1, "family": "AUTOMOTIVE", "onpromotion": 0}]},
    )
    assert response.status_code == 200
    row = response.json()["data"][0]
    features = row["features"]

    history = _history(project_dir)
    assert pd.Timestamp("2016-12-25") not in history.index
    assert features["sales_lag_16"] is None
    assert "sales_lag_16" in row["missing"]
    assert features["sales_lag_21"] is not None


def test_records_with_sales_extend_the_history(client):
    payload = {
        "records": [
            {"date": "2017-08-14", "store_nbr": 1, "family": "AUTOMOTIVE", "sales": 100.0},
            {"date": "2017-08-30", "store_nbr": 1, "family": "AUTOMOTIVE"},
        ]
    }
    response = client.post("/api/v1/features/build", json=payload)
    assert response.status_code == 200
    second = response.json()["data"][1]["features"]
    # 30 August minus 16 days is 14 August, the row supplied in the same request.
    assert second["sales_lag_16"] == 100.0


def test_features_reject_unknown_store(client):
    response = client.post(
        "/api/v1/features/build",
        json={"records": [{"date": "2017-08-16", "store_nbr": 999, "family": "AUTOMOTIVE"}]},
    )
    assert response.status_code == 400


def test_features_reject_empty_payload(client):
    response = client.post("/api/v1/features/build", json={"records": []})
    assert response.status_code == 422


def test_feature_catalog(client):
    response = client.get("/api/v1/features/catalog")
    body = response.json()
    assert body["count"] == 21
    names = [item["name"] for item in body["data"]]
    assert "rolling_mean_7_lag16" in names
