"""Tests for the interactive demo page and the explicit query parameters."""

from __future__ import annotations

FILTER_PARAMS = ("store_nbr", "family", "start_date", "end_date")

LIST_PATHS = (
    "/api/v1/forecast",
    "/api/v1/forecast/daily",
    "/api/v1/forecast/breakdown",
    "/api/v1/forecast/export",
    "/api/v1/validation",
    "/api/v1/validation/errors",
    "/api/v1/validation/worst",
    "/api/v1/validation/export",
)


def _parameters(schema: dict, path: str) -> dict:
    return {item["name"]: item for item in schema["paths"][path]["get"]["parameters"]}


def _schema_types(parameter: dict) -> set[str]:
    """The JSON types a parameter accepts, unwrapping an optional anyOf."""
    schema = parameter.get("schema", {})
    types = {schema["type"]} if "type" in schema else set()
    for option in schema.get("anyOf", []):
        if "type" in option:
            types.add(option["type"])
    return types


def test_demo_page_renders(client):
    response = client.get("/demo")
    assert response.status_code == 200
    html = response.text
    for control in ('id="store"', 'id="family"', 'id="start_date"', 'id="end_date"', 'id="limit"', 'id="copy"'):
        assert control in html
    assert "/api/v1/forecast" in html
    assert 'href="/docs"' in html


def test_demo_page_needs_no_internet(client):
    html = client.get("/demo").text
    assert "cdn." not in html
    assert "<script src" not in html
    assert 'href="http' not in html


def test_landing_page_links_to_demo(client):
    html = client.get("/").text
    assert 'href="/demo"' in html
    assert 'href="/docs"' in html


def test_filter_parameters_are_explicit_query_params(client):
    schema = client.get("/openapi.json").json()
    for path in LIST_PATHS:
        params = _parameters(schema, path)
        for name in FILTER_PARAMS:
            assert name in params, f"{name} is missing from the OpenAPI parameters of {path}"
            assert params[name]["in"] == "query"
            assert params[name]["schema"]

    forecast = _parameters(schema, "/api/v1/forecast")
    # A text input in Swagger, not a hidden dependency object or a list widget.
    for name in FILTER_PARAMS:
        assert "string" in _schema_types(forecast[name]), name
        assert forecast[name]["description"], name


def test_repeated_and_comma_separated_filters_agree(client):
    repeated = client.get(
        "/api/v1/forecast",
        params=[("store_nbr", "1"), ("store_nbr", "2"), ("family", "BEVERAGES")],
    )
    joined = client.get("/api/v1/forecast", params={"store_nbr": "1,2", "family": "BEVERAGES"})

    assert repeated.status_code == 200
    assert joined.status_code == 200
    assert repeated.json()["summary"] == joined.json()["summary"]
    assert repeated.json()["summary"]["stores"] == 2


def test_lowercase_family_still_resolves(client):
    response = client.get("/api/v1/forecast", params={"family": "grocery i", "store_nbr": 1})
    assert response.status_code == 200
    assert all(row["family"] == "GROCERY I" for row in response.json()["data"])


def test_family_name_with_a_comma_is_accepted(client):
    response = client.get("/api/v1/forecast", params={"family": "LIQUOR,WINE,BEER", "store_nbr": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["rows"] == 16
    assert all(row["family"] == "LIQUOR,WINE,BEER" for row in body["data"])


def test_demo_default_selection_matches_the_readme_example(client):
    """The page opens on store 1 / GROCERY I, so that call has to be the documented one."""
    response = client.get(
        "/api/v1/forecast",
        params={"store_nbr": 1, "family": "GROCERY I", "limit": 50},
    )
    assert response.status_code == 200
    summary = response.json()["summary"]
    assert summary["rows"] == 16
    assert summary["stores"] == 1
    assert summary["families"] == 1
