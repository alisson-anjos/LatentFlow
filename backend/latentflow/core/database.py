from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = REPO_ROOT / "workspace" / "latentflow.db"

_DB_LOCK = threading.RLock()


def get_db_path() -> Path:
    env_path = os.getenv("LATENTFLOW_DB_PATH")
    if env_path:
        p = Path(env_path).expanduser()
    else:
        p = DEFAULT_DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(get_db_path()), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> Path:
    db_path = get_db_path()
    with _DB_LOCK, _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                tab_id TEXT NOT NULL,
                workflow_name TEXT NOT NULL,
                modality TEXT NOT NULL DEFAULT 'image',
                status TEXT NOT NULL DEFAULT 'queued',
                target_node_id TEXT,
                backend_engine TEXT,
                current_step INTEGER NOT NULL DEFAULT 0,
                max_steps INTEGER NOT NULL DEFAULT 0,
                final_loss REAL,
                final_psnr REAL,
                error_message TEXT,
                summary_json TEXT,
                graph_json TEXT,
                logs_json TEXT,
                samples_json TEXT,
                target_image TEXT,
                per_node_json TEXT,
                created_at REAL NOT NULL,
                started_at REAL,
                finished_at REAL
            );

            CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);

            CREATE TABLE IF NOT EXISTS run_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                loss REAL NOT NULL,
                grad_norm REAL,
                lr REAL,
                psnr REAL,
                vram_mb INTEGER DEFAULT 0,
                step_ms REAL DEFAULT 0,
                loss_breakdown_json TEXT,
                sample_name TEXT,
                sample_path TEXT,
                gpu_temp REAL,
                gpu_power REAL,
                block_grads_json TEXT,
                created_at REAL NOT NULL,
                FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_run_metrics_run_step ON run_metrics(run_id, step);

            CREATE TABLE IF NOT EXISTS workspaces (
                tab_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                modality TEXT NOT NULL DEFAULT 'image',
                is_active INTEGER NOT NULL DEFAULT 0,
                sort_order INTEGER NOT NULL DEFAULT 0,
                graph_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sample_exclusions (
                tab_id TEXT NOT NULL,
                path TEXT NOT NULL,
                step INTEGER NOT NULL,
                PRIMARY KEY (tab_id, path)
            );

            CREATE TABLE IF NOT EXISTS app_config (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        # Safe additive schema migration for existing SQLite DBs
        existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(runs)").fetchall()}
        for col_name, col_type in (
            ("samples_json", "TEXT"),
            ("target_image", "TEXT"),
            ("per_node_json", "TEXT"),
        ):
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_type}")
        metric_cols = {r[1] for r in conn.execute("PRAGMA table_info(run_metrics)").fetchall()}
        for col_name, col_type in (
            ("sample_name", "TEXT"),
            ("sample_path", "TEXT"),
            ("gpu_temp", "REAL"),
            ("gpu_power", "REAL"),
            ("block_grads_json", "TEXT"),
            ("step_samples_json", "TEXT"),
            ("alignment_json", "TEXT"),
        ):
            if col_name not in metric_cols:
                conn.execute(f"ALTER TABLE run_metrics ADD COLUMN {col_name} {col_type}")
        conn.commit()
    _create_extension_tables()
    return db_path


def _create_extension_tables() -> None:
    from latentflow.core.node_history import SCHEMA  # it uses this module's connection, hence the late import

    with _DB_LOCK, _connect() as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def recover_interrupted_runs() -> int:
    """Marks any runs left in 'running' state after a server crash/restart as 'stopped'. Call ONCE on startup."""
    now = time.time()
    with _DB_LOCK, _connect() as conn:
        cur = conn.execute(
            """
            UPDATE runs
            SET status = 'stopped',
                finished_at = COALESCE(finished_at, ?),
                error_message = COALESCE(error_message, 'Interrupted by server restart')
            WHERE status = 'running'
            """,
            (now,),
        )
        conn.commit()
        return cur.rowcount


# ---------------------------------------------------------------------------
# Runs & Metrics
# ---------------------------------------------------------------------------

def db_create_run(
    run_id: str,
    tab_id: str,
    workflow_name: str,
    modality: str = "image",
    status: str = "running",
    target_node_id: str | None = None,
    backend_engine: str | None = None,
    max_steps: int = 0,
    summary: dict[str, Any] | None = None,
    graph: dict[str, Any] | None = None,
) -> None:
    now = time.time()
    started_at = now if status == "running" else None
    with _DB_LOCK, _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, tab_id, workflow_name, modality, status, target_node_id,
                backend_engine, current_step, max_steps, summary_json, graph_json,
                logs_json, created_at, started_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, '[]', ?, ?, NULL)
            """,
            (
                run_id,
                tab_id,
                workflow_name,
                modality,
                status,
                target_node_id,
                backend_engine,
                max_steps,
                json.dumps(summary or {}),
                json.dumps(graph) if graph is not None else None,
                now,
                started_at,
            ),
        )
        conn.commit()


def db_update_run_progress(
    run_id: str,
    current_step: int,
    max_steps: int,
    loss: float | None = None,
    psnr: float | None = None,
    backend_engine: str | None = None,
    status: str | None = None,
) -> None:
    with _DB_LOCK, _connect() as conn:
        fields = ["current_step = ?", "max_steps = ?"]
        vals: list[Any] = [current_step, max_steps]
        if loss is not None:
            fields.append("final_loss = ?")
            vals.append(loss)
        if psnr is not None:
            fields.append("final_psnr = ?")
            vals.append(psnr)
        if backend_engine is not None:
            fields.append("backend_engine = ?")
            vals.append(backend_engine)
        if status is not None:
            fields.append("status = ?")
            vals.append(status)
            if status == "running":
                fields.append("started_at = COALESCE(started_at, ?)")
                vals.append(time.time())
        vals.append(run_id)
        conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE run_id = ?", vals)
        conn.commit()


def db_finish_run(
    run_id: str,
    status: str,
    logs: list[dict[str, Any]] | None = None,
    error_message: str | None = None,
    samples: list[dict[str, Any]] | None = None,
    target_image: str | None = None,
    per_node: dict[str, Any] | None = None,
) -> None:
    now = time.time()
    with _DB_LOCK, _connect() as conn:
        conn.execute(
            """
            UPDATE runs
            SET status = ?,
                finished_at = ?,
                logs_json = COALESCE(?, logs_json),
                error_message = COALESCE(?, error_message),
                samples_json = COALESCE(?, samples_json),
                target_image = COALESCE(?, target_image),
                per_node_json = COALESCE(?, per_node_json)
            WHERE run_id = ?
            """,
            (
                status,
                now,
                json.dumps(logs[-100:]) if logs is not None else None,
                error_message,
                json.dumps(samples[-16:]) if samples is not None else None,
                target_image,
                json.dumps(per_node) if per_node is not None else None,
                run_id,
            ),
        )
        conn.commit()


def db_insert_metric(
    run_id: str,
    step: int,
    loss: float,
    grad_norm: float | None = None,
    lr: float | None = None,
    psnr: float | None = None,
    vram_mb: int = 0,
    step_ms: float = 0.0,
    loss_breakdown: dict[str, Any] | None = None,
    sample_name: str | None = None,
    sample_path: str | None = None,
    gpu_temp: float | None = None,
    gpu_power: float | None = None,
    block_grads: list[float] | None = None,
    step_samples: list[dict[str, Any]] | None = None,
    alignment_points: list[dict[str, Any]] | None = None,
) -> None:
    with _DB_LOCK, _connect() as conn:
        conn.execute(
            """
            INSERT INTO run_metrics (
                run_id, step, loss, grad_norm, lr, psnr, vram_mb, step_ms,
                loss_breakdown_json, sample_name, sample_path, gpu_temp, gpu_power,
                block_grads_json, step_samples_json, alignment_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step,
                loss,
                grad_norm,
                lr,
                psnr,
                vram_mb,
                step_ms,
                json.dumps(loss_breakdown or {}),
                sample_name,
                sample_path,
                gpu_temp,
                gpu_power,
                json.dumps(block_grads) if block_grads is not None else None,
                json.dumps(step_samples) if step_samples else None,
                json.dumps(alignment_points) if alignment_points else None,
                time.time(),
            ),
        )
        conn.commit()


def db_list_runs(limit: int = 50) -> list[dict[str, Any]]:
    with _DB_LOCK, _connect() as conn:
        rows = conn.execute(
            """
            SELECT run_id, tab_id, workflow_name, modality, status, target_node_id,
                   backend_engine, current_step, max_steps, final_loss, final_psnr,
                   error_message, summary_json, created_at, started_at, finished_at,
                   (graph_json IS NOT NULL) AS has_graph
            FROM runs
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["summary"] = json.loads(item.pop("summary_json") or "{}")
            item["has_graph"] = bool(item["has_graph"])
            out.append(item)
        return out


def db_previous_training_graphs(tab_id: str) -> list[tuple[str, dict[str, Any]]]:
    with _DB_LOCK, _connect() as conn:
        rows = conn.execute(
            """SELECT run_id, graph_json FROM runs WHERE tab_id = ? AND target_node_id IS NULL
               AND status IN ('completed', 'stopped', 'error') ORDER BY created_at DESC""",
            (tab_id,),
        ).fetchall()
    return [(row["run_id"], json.loads(row["graph_json"] or "{}")) for row in rows]


def db_completed_training_graphs() -> list[tuple[str, dict[str, Any]]]:
    """Completed full trainings of every tab, the most recently finished first (``@latest:`` references)."""
    with _DB_LOCK, _connect() as conn:
        rows = conn.execute(
            """SELECT run_id, graph_json FROM runs WHERE target_node_id IS NULL AND status = 'completed'
               ORDER BY COALESCE(finished_at, created_at) DESC""",
        ).fetchall()
    return [(row["run_id"], json.loads(row["graph_json"] or "{}")) for row in rows]


def db_run_trainer_params(limit: int = 500) -> list[dict[str, Any]]:
    """The Trainer Engine settings of the latest runs (where each one wrote its files)."""
    with _DB_LOCK, _connect() as conn:
        rows = conn.execute("SELECT graph_json FROM runs ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
    found: list[dict[str, Any]] = []
    for row in rows:
        try:
            graph = json.loads(row["graph_json"] or "{}")
        except ValueError:
            continue
        for node in graph.get("nodes", []):
            if node.get("type") == "trainer_engine":
                found.append(dict(node.get("params") or {}))
    return found


def db_get_run_artifact_scope(run_id: str) -> dict[str, Any] | None:
    with _DB_LOCK, _connect() as conn:
        row = conn.execute(
            "SELECT tab_id, graph_json, started_at, finished_at FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
    if not row:
        return None
    return {"tab_id": row["tab_id"], "graph": json.loads(row["graph_json"] or "{}"), "started_at": row["started_at"],
            "finished_at": row["finished_at"]}


def db_get_run_detail(run_id: str) -> dict[str, Any] | None:
    with _DB_LOCK, _connect() as conn:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["summary"] = json.loads(item.pop("summary_json") or "{}")
        item["graph"] = json.loads(item.pop("graph_json")) if item.get("graph_json") else None
        item["logs"] = json.loads(item.pop("logs_json") or "[]")
        item["samples"] = json.loads(item.pop("samples_json") or "[]")
        item["per_node"] = json.loads(item.pop("per_node_json") or "{}")
        metrics_rows = conn.execute(
            """
            SELECT step, loss, grad_norm, lr, psnr, vram_mb, step_ms, loss_breakdown_json,
                   sample_name, sample_path, gpu_temp, gpu_power, block_grads_json, step_samples_json, alignment_json, created_at
            FROM run_metrics
            WHERE run_id = ?
            ORDER BY step ASC
            """,
            (run_id,),
        ).fetchall()
        metrics = []
        for m in metrics_rows:
            md = dict(m)
            md["loss_breakdown"] = json.loads(md.pop("loss_breakdown_json") or "{}")
            bg_raw = md.pop("block_grads_json", None)
            if bg_raw:
                md["block_grads"] = json.loads(bg_raw)
            aligned_raw = md.pop("alignment_json", None)
            if aligned_raw:
                md["alignment_points"] = json.loads(aligned_raw)
            used_raw = md.pop("step_samples_json", None)
            if used_raw:
                md["step_samples"] = json.loads(used_raw)
            metrics.append(md)
        item["sample_exclusions"] = dict(conn.execute(
            "SELECT path, step FROM sample_exclusions WHERE tab_id = ?", (item["tab_id"],)))
        item["metrics"] = metrics
        return item


def db_delete_run(run_id: str) -> bool:
    with _DB_LOCK, _connect() as conn:
        conn.execute("DELETE FROM run_node_metrics WHERE run_id = ?", (run_id,))
        cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        conn.commit()
        return cur.rowcount > 0


def db_clear_finished_runs() -> int:
    with _DB_LOCK, _connect() as conn:
        conn.execute("DELETE FROM run_node_metrics WHERE run_id IN "
                     "(SELECT run_id FROM runs WHERE status IN ('completed', 'stopped', 'error'))")
        cur = conn.execute("DELETE FROM runs WHERE status IN ('completed', 'stopped', 'error')")
        conn.commit()
        return cur.rowcount


# ---------------------------------------------------------------------------
# Workspaces / Tabs
# ---------------------------------------------------------------------------

def db_list_workspaces() -> list[dict[str, Any]]:
    with _DB_LOCK, _connect() as conn:
        rows = conn.execute(
            """
            SELECT tab_id, name, modality, is_active, sort_order, graph_json, updated_at
            FROM workspaces
            ORDER BY sort_order ASC, updated_at ASC
            """
        ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["is_active"] = bool(item["is_active"])
            item["graph"] = json.loads(item.pop("graph_json"))
            out.append(item)
        return out


def db_save_workspaces(tabs: list[dict[str, Any]]) -> int:
    now = time.time()
    with _DB_LOCK, _connect() as conn:
        keep_ids = [str(t["tab_id"]) for t in tabs]
        if keep_ids:
            placeholders = ",".join("?" for _ in keep_ids)
            conn.execute(f"DELETE FROM workspaces WHERE tab_id NOT IN ({placeholders})", keep_ids)
        else:
            conn.execute("DELETE FROM workspaces")

        for idx, t in enumerate(tabs):
            conn.execute(
                """
                INSERT OR REPLACE INTO workspaces (
                    tab_id, name, modality, is_active, sort_order, graph_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(t["tab_id"]),
                    str(t.get("name") or "Untitled"),
                    str(t.get("modality") or "image"),
                    1 if t.get("is_active") else 0,
                    idx,
                    json.dumps(t.get("graph") or {}),
                    now,
                ),
            )
        conn.commit()
    return len(tabs)


# ---------------------------------------------------------------------------
# App Config (Integrations, Paths, Preferences)
# ---------------------------------------------------------------------------

def db_get_config(key: str) -> Any | None:
    with _DB_LOCK, _connect() as conn:
        row = conn.execute("SELECT value_json FROM app_config WHERE key = ?", (key,)).fetchone()
        if not row:
            return None
        return json.loads(row["value_json"])


def db_set_config(key: str, value: Any) -> None:
    with _DB_LOCK, _connect() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO app_config (key, value_json, updated_at)
            VALUES (?, ?, ?)
            """,
            (key, json.dumps(value), time.time()),
        )
        conn.commit()


def db_get_info() -> dict[str, Any]:
    db_path = get_db_path()
    size_bytes = db_path.stat().st_size if db_path.exists() else 0
    with _DB_LOCK, _connect() as conn:
        counts = {}
        for tbl in ("runs", "run_metrics", "workspaces", "app_config"):
            counts[tbl] = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
    return {
        "path": str(db_path),
        "size_kb": round(size_bytes / 1024.0, 1),
        "counts": counts,
    }

def db_sample_exclusions(tab_id: str) -> dict[str, int]:
    with _DB_LOCK, _connect() as conn:
        return dict(conn.execute("SELECT path, step FROM sample_exclusions WHERE tab_id = ?", (tab_id,)))


def db_change_sample_exclusion(run_id: str, step: int, path: str, exclude: bool) -> dict[str, int] | None:
    with _DB_LOCK, _connect() as conn:
        if not exclude:
            run = conn.execute("SELECT tab_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not run:
                return None
            tab_id = run["tab_id"]
            conn.execute("DELETE FROM sample_exclusions WHERE tab_id = ? AND path = ?", (tab_id, path))
            return dict(conn.execute("SELECT path, step FROM sample_exclusions WHERE tab_id = ?", (tab_id,)))
        row = conn.execute(
            """SELECT runs.tab_id, run_metrics.sample_path, run_metrics.step_samples_json
               FROM runs JOIN run_metrics USING (run_id) WHERE run_id = ? AND step = ?""",
            (run_id, step),
        ).fetchone()
        if not row or path not in {row["sample_path"], *(sample.get("path") for sample in json.loads(row["step_samples_json"] or "[]"))}:
            return None
        tab_id = row["tab_id"]
        conn.execute("INSERT OR IGNORE INTO sample_exclusions VALUES (?, ?, ?)", (tab_id, path, step))
        return dict(conn.execute("SELECT path, step FROM sample_exclusions WHERE tab_id = ?", (tab_id,)))
