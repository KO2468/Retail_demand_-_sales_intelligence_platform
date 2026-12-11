from __future__ import annotations


def test_health_reports_ok(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["missing_files"] == []


def test_root_health_alias(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_landing_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Store Sales API" in response.text
    assert "api/v1/forecast" in response.text


def test_openapi_schema_lists_every_route(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    for expected in (
        "/api/v1/forecast",
        "/api/v1/forecast/daily",
        "/api/v1/validation",
        "/api/v1/model/evaluation",
        "/api/v1/model/feature-importance",
        "/api/v1/features/build",
        "/api/v1/meta/overview",
    ):
        assert expected in paths


def test_unknown_route_returns_json_error(client):
    response = client.get("/api/v1/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
