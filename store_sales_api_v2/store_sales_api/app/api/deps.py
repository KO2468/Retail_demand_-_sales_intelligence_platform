"""Request dependencies: dataset access, filter parsing and pagination."""

from __future__ import annotations

from datetime import date
from typing import Annotated

from fastapi import Depends, Query, Request

from app.core.config import Settings, get_settings
from app.core.errors import BadRequestError
from app.data.store import DatasetStore, get_store
from app.services.analytics import QueryFilters, normalise_families, validate_date_range, validate_store_numbers


def dataset_store() -> DatasetStore:
    return get_store()


def settings_dep() -> Settings:
    return get_settings()


StoreDep = Annotated[DatasetStore, Depends(dataset_store)]
SettingsDep = Annotated[Settings, Depends(settings_dep)]


def _split_values(raw_values: list[str], known: tuple[str, ...] = ()) -> list[str]:
    """Flatten repeated and comma separated values into one list.

    A value that is itself a known family name is kept whole, so a family whose
    name contains a comma ("LIQUOR,WINE,BEER") can be requested directly.
    """
    known_upper = {name.upper() for name in known}
    values: list[str] = []
    for raw in raw_values:
        text = raw.strip()
        if text and text.upper() in known_upper:
            values.append(text)
            continue
        for part in raw.split(","):
            part = part.strip()
            if part:
                values.append(part)
    return values


def _parse_date(value: str | None, field: str) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError as exc:
        raise BadRequestError(
            f"{field} must be a date in YYYY-MM-DD format.",
            details={"field": field, "value": value},
        ) from exc


async def query_filters(
    request: Request,
    store: StoreDep,
    store_nbr: Annotated[
        str | None,
        Query(
            description=(
                "Store number to keep. One value (1), a comma separated list (1,2), or the "
                "parameter repeated (?store_nbr=1&store_nbr=2). Omit for every store."
            ),
            examples=["1"],
        ),
    ] = None,
    family: Annotated[
        str | None,
        Query(
            description=(
                "Product family to keep, case insensitive. One value (BEVERAGES), a comma "
                "separated list, or the parameter repeated. Omit for every family."
            ),
            examples=["GROCERY I"],
        ),
    ] = None,
    start_date: Annotated[
        str | None,
        Query(
            description="First day to keep, as YYYY-MM-DD. Omit for the start of the file.",
            examples=["2017-08-16"],
        ),
    ] = None,
    end_date: Annotated[
        str | None,
        Query(
            description="Last day to keep, as YYYY-MM-DD. Omit for the end of the file.",
            examples=["2017-08-31"],
        ),
    ] = None,
    family_search: Annotated[
        str | None,
        Query(description="Substring match on the family name, case insensitive."),
    ] = None,
) -> QueryFilters:
    """Read store_nbr, family, start_date, end_date and family_search.

    The filters are plain query parameters, so Swagger shows them as input boxes
    and they appear in the generated OpenAPI schema. store_nbr and family take a
    single value, a comma separated list (?store_nbr=1,2) or a repeated
    parameter (?store_nbr=1&store_nbr=2); the repeated form is read from the
    query string so both spellings keep working.
    """
    raw_store_values = request.query_params.getlist("store_nbr") or ([store_nbr] if store_nbr else [])
    store_numbers: list[int] = []
    for raw in _split_values(raw_store_values):
        try:
            store_numbers.append(int(raw))
        except ValueError as exc:
            raise BadRequestError(
                "store_nbr must be a whole number.",
                details={"value": raw},
            ) from exc

    raw_family_values = request.query_params.getlist("family") or ([family] if family else [])
    raw_families = _split_values(raw_family_values, tuple(store.families))
    start = _parse_date(start_date, "start_date")
    end = _parse_date(end_date, "end_date")
    validate_date_range(start, end)

    return QueryFilters(
        store_nbr=validate_store_numbers(store_numbers, store.store_numbers) if store_numbers else (),
        family=normalise_families(raw_families, store.families) if raw_families else (),
        start_date=start,
        end_date=end,
        family_search=(family_search or None),
    )


FiltersDep = Annotated[QueryFilters, Depends(query_filters)]


async def pagination(
    settings: SettingsDep,
    limit: Annotated[int | None, Query(ge=1, le=5000, description="Rows per page.")] = None,
    offset: Annotated[int, Query(ge=0, description="Rows to skip.")] = 0,
) -> tuple[int, int]:
    resolved = limit or settings.default_page_size
    if resolved > settings.max_page_size:
        raise BadRequestError(
            "limit is larger than this server allows.",
            details={"limit": resolved, "max_page_size": settings.max_page_size},
        )
    return resolved, offset


PaginationDep = Annotated[tuple[int, int], Depends(pagination)]
