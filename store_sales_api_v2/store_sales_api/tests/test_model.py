from __future__ import annotations


def test_model_evaluation_ranking(client):
    response = client.get("/api/v1/model/evaluation")
    body = response.json()
    assert len(body["data"]) == 4
    assert body["best_model"].startswith("LightGBM tuned")
    best = [row for row in body["data"] if row["is_best"]]
    assert len(best) == 1
    assert best[0]["rmsle"] == min(row["rmsle"] for row in body["data"])


def test_feature_importance(client):
    response = client.get("/api/v1/model/feature-importance")
    body = response.json()
    assert len(body["data"]) == 20
    assert body["data"][0]["feature"] == "rolling_mean_7_lag16"
    assert body["data"][0]["rank"] == 1
    assert all(row["used_by_final_model"] for row in body["data"])
    shares = [row["gain_share_pct"] for row in body["data"]]
    assert abs(sum(shares) - 100) < 0.5


def test_data_quality_separates_limitations(client):
    response = client.get("/api/v1/model/data-quality")
    body = response.json()
    assert body["passed"] == 12
    assert len(body["limitations"]) == 5


def test_overview_windows(client):
    response = client.get("/api/v1/meta/overview")
    body = response.json()
    assert body["forecast_window"]["start"] == "2017-08-16"
    assert body["holdout_window"]["end"] == "2017-08-15"
    assert body["stores"] == 54
    assert body["families"] == 33
