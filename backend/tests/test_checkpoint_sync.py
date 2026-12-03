from __future__ import annotations

import asyncio
from pathlib import Path

from latentflow.core.compiler import GraphCompiler
from latentflow.core.types import GraphEdge, GraphNode, GraphPayload
from latentflow.engine.checkpoint_sync import CheckpointSyncEngine


def test_checkpoint_sync_local_copy_and_noop(tmp_path: Path) -> None:
    ckpt = tmp_path / "lora_step500.safetensors"
    ckpt.write_bytes(b"fake-safetensors-data")
    backup_dir = tmp_path / "backups"

    graph = GraphPayload(
        name="Sync Test",
        modality="image",
        nodes=[
            GraphNode(id="tr", type="trainer_engine", params={}),
            GraphNode(
                id="sync",
                type="checkpoint_sync",
                params={
                    "provider": "local_copy",
                    "upload_trigger": "both",
                    "local_backup_dir": str(backup_dir),
                },
            ),
        ],
        edges=[
            GraphEdge(id="e1", source="tr", source_handle="metrics", target="sync", target_handle="metrics"),
        ],
    )
    plan = GraphCompiler.compile(graph)
    logs: list[str] = []

    async def _emit(_s, _lvl, msg):
        logs.append(msg)

    engine = CheckpointSyncEngine(plan, session=None, emit_log=_emit)
    assert engine.enabled is True
    synced = asyncio.run(engine.sync_checkpoint(ckpt, is_final=False))
    assert len(synced) == 1
    assert (backup_dir / "lora_step500.safetensors").read_bytes() == b"fake-safetensors-data"
