"""Message history per thread ("global" or "tab:<id>"), in the studio database."""

from __future__ import annotations

import json
import time
from typing import Any

from latentflow.core.database import _connect, _DB_LOCK, init_db

KEEP = 60  # messages sent back to the model
PICTURED = 2  # only the latest results keep their pictures, which are expensive to resend


def _table(conn) -> None:
    conn.execute("CREATE TABLE IF NOT EXISTS assistant_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, thread TEXT NOT NULL,"
                 " body TEXT NOT NULL, created_at REAL NOT NULL)")


def history(thread: str) -> list[dict[str, Any]]:
    init_db()
    with _DB_LOCK, _connect() as conn:
        _table(conn)
        rows = conn.execute("SELECT body FROM assistant_messages WHERE thread = ? ORDER BY id", (thread,)).fetchall()
    return [json.loads(r[0]) for r in rows]


def append(thread: str, message: dict[str, Any]) -> None:
    init_db()
    with _DB_LOCK, _connect() as conn:
        _table(conn)
        conn.execute("INSERT INTO assistant_messages (thread, body, created_at) VALUES (?, ?, ?)",
                     (thread, json.dumps(message, ensure_ascii=False), time.time()))
        conn.commit()


def clear(thread: str) -> None:
    init_db()
    with _DB_LOCK, _connect() as conn:
        _table(conn)
        conn.execute("DELETE FROM assistant_messages WHERE thread = ?", (thread,))
        conn.commit()


def carry(source: str, target: str) -> None:
    """Continue a conversation in another thread (the assistant opened a new tab); an existing one is left alone."""
    if source == target or history(target):
        return
    for message in history(source):
        append(target, message)


def fit(messages: list[dict[str, Any]], budget_chars: int) -> list[dict[str, Any]]:
    """Drops whole exchanges from the start until the text fits; always keeps the last request of the person."""
    size = lambda ms: sum(len(str(m.get("content") or "")) + len(str(m.get("calls") or "")) for m in ms)  # noqa: E731
    out = list(messages)
    while size(out) > budget_chars:
        nxt = next((i for i, m in enumerate(out) if i > 0 and m["role"] == "user"), None)
        if nxt is None:
            break
        out = out[nxt:]
    return out


def window(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The recent past, starting at something the person said so no tool result loses its request."""
    recent = messages[-KEEP:]
    start = next((i for i, m in enumerate(recent) if m["role"] == "user"), None)
    if start is None:
        recent = messages[max((i for i, m in enumerate(messages) if m["role"] == "user"), default=0):]
    else:
        recent = recent[start:]
    with_pictures = [i for i, m in enumerate(recent) if m.get("images")]
    old = set(with_pictures[:-PICTURED])
    return [{k: v for k, v in m.items() if k != "images"} if i in old else m for i, m in enumerate(recent)]
