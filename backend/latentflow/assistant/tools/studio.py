"""Calling the studio's own API from inside the process, so tools get the same checks as the interface."""

from __future__ import annotations

from typing import Any

import httpx

from latentflow.core.auth import get_auth_password, is_auth_enabled, verify_credentials


async def call(method: str, path: str, payload: Any | None = None, params: dict[str, Any] | None = None) -> Any:
    from latentflow.main import app

    headers = {}
    if is_auth_enabled():
        headers["Authorization"] = f"Bearer {verify_credentials(get_auth_password())}"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1", headers=headers, timeout=60) as client:
        response = await client.request(method, path, json=payload, params=params)
    if response.status_code >= 400:
        raise RuntimeError(f"The studio refused ({response.status_code}): {response.text[:1500]}")
    return response.json()
