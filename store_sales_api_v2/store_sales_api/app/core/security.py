"""Optional API key protection.

The service is open by default (it is meant to run on your machine or a private
server). Set STORE_SALES_API_KEY to require an X-API-Key header on every
/api/v1 call.
"""

from __future__ import annotations

import secrets

from fastapi import Header

from app.core.config import get_settings
from app.core.errors import APIError


class UnauthorizedError(APIError):
    status_code = 401
    code = "unauthorized"


async def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
    expected = get_settings().api_key
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise UnauthorizedError(
            "A valid API key is required. Send it in the X-API-Key header.",
            details={"header": "X-API-Key"},
        )
