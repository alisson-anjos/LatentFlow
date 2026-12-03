"""Types and validation helpers for external and built-in MCP servers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,40}$")


def validate_server_name(name: str) -> str:
    clean = str(name or "").strip()
    if not _NAME_RE.match(clean):
        raise ValueError("Server name must be 1-40 characters using only letters, digits, '-' or '_'.")
    return clean


def validate_http_url(url: str) -> str:
    clean = str(url or "").strip()
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("MCP server URL must start with http:// or https:// and include a valid host.")
    return clean


@dataclass
class MCPServerConfig:
    name: str
    transport: Literal["http", "stdio"] = "http"
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    command: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    read_only: bool = False
    trust_annotations: bool = False
    source: Literal["builtin", "ui", "file"] = "ui"
    description: str = ""
    list_timeout: float = 15.0

    @classmethod
    def from_raw(cls, raw: dict[str, Any], *, source: Literal["builtin", "ui", "file"] = "file") -> "MCPServerConfig":
        name = str(raw.get("name", "") or "").strip()
        url = str(raw.get("url", "") or "").strip()
        transport: Literal["http", "stdio"] = "http" if url else "stdio"
        return cls(
            name=name,
            transport=transport,
            url=url,
            headers={str(k): str(v) for k, v in (raw.get("headers") or {}).items()},
            command=[str(c) for c in (raw.get("command") or [])],
            env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
            enabled=bool(raw.get("enabled", True)),
            read_only=bool(raw.get("read_only", False)),
            trust_annotations=bool(raw.get("trust_annotations", False)),
            source=source,
            description=str(raw.get("description", "") or ""),
            list_timeout=float(raw.get("list_timeout", 15.0) or 15.0),
        )

    def to_storage_dict(self) -> dict[str, Any]:
        """Serialize UI-managed HTTP server for SQLite persistence."""
        return {
            "name": self.name,
            "url": self.url,
            "headers": dict(self.headers),
            "enabled": self.enabled,
            "read_only": self.read_only,
            "trust_annotations": self.trust_annotations,
            "description": self.description,
        }

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize safely for the UI (masks tokens/headers)."""
        return {
            "name": self.name,
            "transport": self.transport,
            "url": self.url if self.transport == "http" else "",
            "enabled": self.enabled,
            "read_only": self.read_only,
            "source": self.source,
            "description": self.description,
            "has_auth": bool(self.headers),
        }
