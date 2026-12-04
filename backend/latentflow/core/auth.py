from __future__ import annotations

import functools
import hashlib
import hmac
import os
import secrets
import time
from urllib.parse import urlsplit
from latentflow.core.database import get_db_path
from fastapi import Request, HTTPException
from starlette.requests import HTTPConnection

# Paths the HTTP auth middleware in main.py lets through without authentication, for every method.
# The custom-module route policy (core/custom_modules.py) refuses any module route that would answer
# one of them, so both read this one constant.
PUBLIC_API_PATHS = frozenset({"/api/health", "/api/auth/status", "/api/auth/login"})

_session_secrets: dict[str, bytes] = {}


def _session_secret() -> bytes:
    """Random per installation, so tokens cannot be derived from the password, and kept in a private file next to
    the database, so restarting the server does not silently sign everybody out."""
    path = get_db_path().with_name(".session_secret")
    key = str(path)
    if key not in _session_secrets:
        try:
            handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(handle, "wb") as file:
                file.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
        except OSError:  # read only location: fall back to a secret for this process
            _session_secrets[key] = secrets.token_bytes(32)
        if key not in _session_secrets:
            _session_secrets[key] = path.read_bytes() or secrets.token_bytes(32)
    return _session_secrets[key]


def is_auth_enabled() -> bool:
    """
    Controlled by LATENTFLOW_AUTH_ENABLED env var.
    Enabled by default in Docker / Cloud Pods ('true'); can be toggled via env var.
    """
    val = os.getenv("LATENTFLOW_AUTH_ENABLED", "false").strip().lower()
    return val in ("1", "true", "yes", "on")


def get_auth_password() -> str:
    configured = os.getenv("LATENTFLOW_PASSWORD", "").strip() or os.getenv("LATENTFLOW_AUTH_TOKEN", "").strip()
    return configured or _generated_password()


@functools.lru_cache(maxsize=1)
def _generated_password() -> str:
    """No built-in default password: generate one per process and show it only in the server log."""
    password = secrets.token_urlsafe(18)
    print(f"[LatentFlow] LATENTFLOW_PASSWORD is not set. One-time password for this session: {password}", flush=True)
    return password


def _compute_token(password: str) -> str:
    return hmac.new(_session_secret(), f"latentflow-session::{password}".encode("utf-8"), hashlib.sha256).hexdigest()


def verify_credentials(password: str) -> str | None:
    expected = get_auth_password()
    if hmac.compare_digest(password.strip(), expected):
        return _compute_token(expected)
    return None


def verify_request_auth(request: HTTPConnection) -> None:
    if not is_auth_enabled():
        return
    expected_token = _compute_token(get_auth_password())
    auth_header = request.headers.get("Authorization", "")
    token = auth_header.replace("Bearer ", "").strip() if auth_header.startswith("Bearer ") else ""
    if not token:
        token = request.cookies.get("lf_token", "")
    if not token or not secrets.compare_digest(token, expected_token):
        raise HTTPException(status_code=401, detail="Authentication required.")


_TICKET_SECONDS = 60


def issue_ws_ticket(now: float | None = None) -> str:
    """Proof for the websocket handshake. Only a same-origin page can read it (CORS is closed),
    so it works behind proxies that rewrite the Host header."""
    expires = int((now or time.time()) + _TICKET_SECONDS)
    signature = hmac.new(_session_secret(), f"ws::{expires}".encode(), hashlib.sha256).hexdigest()
    return f"{expires}.{signature}"


def verify_ws_ticket(ticket: str) -> bool:
    expires, _, signature = ticket.partition(".")
    if not expires.isdigit() or int(expires) < time.time():
        return False
    expected = hmac.new(_session_secret(), f"ws::{int(expires)}".encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature.encode(), expected.encode())


def cors_origins() -> list[str]:
    """Extra browser origins allowed to call the API. Same-origin needs no entry."""
    return [o.strip().rstrip("/") for o in os.getenv("LATENTFLOW_CORS_ORIGINS", "").split(",") if o.strip()]


def is_origin_allowed(connection: HTTPConnection) -> bool:
    """Reject websocket handshakes started by other websites (CORS does not cover websockets)."""
    origin = connection.headers.get("origin", "")
    if not origin:
        return True  # non-browser clients
    return urlsplit(origin).netloc == connection.headers.get("host", "") or origin.rstrip("/") in cors_origins()
