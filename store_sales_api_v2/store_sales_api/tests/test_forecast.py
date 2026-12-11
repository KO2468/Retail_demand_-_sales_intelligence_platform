from __future__ import annotations

import pandas as pd


def test_forecast_full_file_summary(client, project_dir):
    response = client.get("/api/v1/forecast", params={"limit": 5})
    assert response.status_code == 200
    body = response.json()

    source = pd.read_csv(project_dir / "reports" / "forecast.csv")
    assert body["summary"]["rows"] == len(source)
    assert body["summary"]["total_sales"] == round(float(source["sales"].sum()), 2)
    assert body["summary"]["window"]["start"] == "2017-08-16"
    assert body["summary"]["window"]["end"] == "2017-08-31"
    assert body["summary"]["window"]["days"] == 16
    assert body["page"]["returned"] == 5
    assert body["page"]["has_more"] is True


def test_forecast_filter_by_store_and_family(client, project_dir):
    response = client.get("/api/v1/forecast", params={"store_nbr": 1, "family": "GROCERY I"})
    body = response.json()

    source = pd.read_csv(project_dir / "reports" / "forecast.csv")
    expected = source[(source["store_nbr"] == 1) & (source["family"] == "GROCERY I")]

    assert body["summary"]["rows"] == len(expected) == 16
    assert body["summary"]["total_sales"] == round(float(expected["sales"].sum()), 2)
    assert all(row["store_nbr"] == 1 for row in body["data"])
    assert all(row["family"] == "GROCERY I" for row in body["data"])


def test_forecast_accepts_comma_separated_and_lowercase_filters(client):
    response = client.get("/api/v1/forecast", params={"store_nbr": "1,2", "family": "grocery i,BEVERAGES"})
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["stores"] == 2
    assert body["summary"]["families"] == 2
    assert body["summary"]["rows"] == 2 * 2 * 16


def test_forecast_date_window(client):
    response = client.get(
        "/api/v1/forecast",
        params={"store_nbr": 1, "family": "PRODUCE", "start_date": "2017-08-20", "end_date": "2017-08-22"},
    )
    body = response.json()
    assert body["summary"]["rows"] == 3
    assert body["summary"]["window"]["start"] == "2017-08-20"
    assert body["summary"]["window"]["end"] == "2017-08-22"


def test_forecast_daily_series(client):
    response = client.get("/api/v1/forecast/daily", params={"family": "BEVERAGES"})
    body = response.json()
    assert len(body["data"]) == 16
    assert abs(body["total_sales"] - sum(point["sales"] for point in body["data"])) < 0.05


def test_forecast_breakdown_shares_add_up(client):
    response = client.get("/api/v1/forecast/breakdown", params={"group_by": "family", "limit": 50})
    body = response.json()
    assert body["group_by"] == "family"
    assert len(body["data"]) == 33
    assert abs(sum(item["share_pct"] for item in body["data"]) - 100) < 0.5


def test_forecast_export_is_csv(client):
    response = client.get("/api/v1/forecast/export", params={"store_nbr": 3, "family": "DAIRY"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    lines = response.text.strip().splitlines()
    assert lines[0] == "id,date,store_nbr,family,sales"
    assert len(lines) == 17


def test_unknown_family_is_rejected(client):
    response = client.get("/api/v1/forecast", params={"family": "UNICORNS"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_request"


def test_unknown_store_is_rejected(client):
    response = client.get("/api/v1/forecast", params={"store_nbr": 999})
    assert response.status_code == 400


def test_bad_date_is_rejected(client):
    response = client.get("/api/v1/forecast", params={"start_date": "16-08-2017"})
    assert response.status_code == 400


def test_reversed_date_range_is_rejected(client):
    response = client.get("/api/v1/forecast", params={"start_date": "2017-08-31", "end_date": "2017-08-16"})
    assert response.status_code == 400
