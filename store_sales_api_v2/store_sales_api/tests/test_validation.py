from __future__ import annotations

import numpy as np
import pandas as pd


def test_holdout_metrics_match_the_report(client, project_dir):
    response = client.get("/api/v1/validation")
    body = response.json()

    source = pd.read_csv(project_dir / "reports" / "validation_actual_vs_predicted.csv")
    actual = source["actual_sales"].to_numpy()
    predicted = source["predicted_sales"].to_numpy()
    expected_rmsle = float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2)))

    assert body["summary"]["rows"] == len(source)
    assert body["summary"]["window"]["start"] == "2017-07-31"
    assert body["summary"]["window"]["end"] == "2017-08-15"
    assert body["summary"]["mae"] == round(float(np.mean(np.abs(predicted - actual))), 4)
    assert body["summary"]["rmsle"] == round(expected_rmsle, 4)
    # The project reports 61.16 MAE and 0.3956 RMSLE on this holdout.
    assert abs(body["summary"]["mae"] - 61.16) < 0.02
    assert abs(body["summary"]["rmsle"] - 0.3956) < 0.0002


def test_validation_metrics_are_recomputed_on_the_filter(client):
    response = client.get("/api/v1/validation", params={"family": "BEVERAGES"})
    body = response.json()
    assert body["summary"]["rows"] == 16 * 54
    assert body["summary"]["mae"] != 61.16


def test_validation_error_groups(client):
    response = client.get("/api/v1/validation/errors", params={"group_by": "store", "limit": 54})
    body = response.json()
    assert len(body["data"]) == 54
    assert body["data"][0]["mae"] >= body["data"][-1]["mae"]


def test_validation_worst_rows_are_sorted(client):
    response = client.get("/api/v1/validation/worst", params={"limit": 10})
    errors = [row["absolute_error"] for row in response.json()["data"]]
    assert errors == sorted(errors, reverse=True)


def test_validation_export_columns(client):
    response = client.get("/api/v1/validation/export", params={"store_nbr": 1, "family": "DAIRY"})
    header = response.text.splitlines()[0]
    assert header == "id,date,store_nbr,family,actual_sales,predicted_sales,absolute_error"
