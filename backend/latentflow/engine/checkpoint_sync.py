"""Optional Checkpoint Auto-Upload & Auto-Download Sync Engine.

Zero overhead when no `checkpoint_sync` node is present in the graph.
Supports HuggingFace Hub (private by default), S3/Cloudflare R2/B2, and local/mounted backup folders.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Any, Awaitable, Callable

from latentflow.core.types import CompiledPlan


class CheckpointSyncEngine:
    def __init__(
        self,
        plan: CompiledPlan,
        session: Any,
        emit_log: Callable[[Any, str, str], Awaitable[None]],
    ) -> None:
        self._nodes = [n for n in plan.nodes_by_id.values() if n.type == "checkpoint_sync"]
        self._session = session
        self._emit_log = emit_log

    @property
    def enabled(self) -> bool:
        return len(self._nodes) > 0

    async def sync_checkpoint(self, ckpt_path: Path, is_final: bool = False) -> list[str]:
        """Upload/copy a saved checkpoint (and optional *_state.pt) to all connected CheckpointSync nodes."""
        if not self._nodes or not ckpt_path.is_file():
            return []

        synced: list[str] = []
        rolling_state = ckpt_path.parent / "latest_optimizer_state.pt"
        legacy_state = ckpt_path.with_name(f"{ckpt_path.stem}_state.pt")
        state_path = rolling_state if rolling_state.is_file() else legacy_state

        for node in self._nodes:
            p = node.params
            trigger = str(p.get("upload_trigger", "both"))
            if trigger == "on_run_complete" and not is_final:
                continue
            if trigger == "every_checkpoint" and is_final:
                continue

            files_to_send = [ckpt_path]
            if bool(p.get("include_optimizer_state", False)) and state_path.is_file():
                files_to_send.append(state_path)

            provider = str(p.get("provider", "huggingface_hub"))
            try:
                if provider == "local_copy":
                    dst_dir = Path(str(p.get("local_backup_dir") or "./workspace/backups")).expanduser()
                    if not dst_dir.is_absolute():
                        dst_dir = (Path(__file__).resolve().parents[3] / dst_dir).resolve()
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    for f in files_to_send:
                        dst = dst_dir / f.name
                        await asyncio.to_thread(shutil.copy2, f, dst)
                        synced.append(str(dst))
                    await self._emit_log(
                        self._session,
                        "info",
                        f"[CheckpointSync] Backed up {len(files_to_send)} file(s) -> {dst_dir}",
                    )
                elif provider == "huggingface_hub":
                    repo_id = str(p.get("hf_repo_id", "")).strip()
                    if not repo_id:
                        await self._emit_log(self._session, "warn", "[CheckpointSync] Skipped HF upload: hf_repo_id is empty.")
                        continue
                    token = str(p.get("hf_token", "")).strip() or os.environ.get("HF_TOKEN") or None
                    private = bool(p.get("hf_private", True))
                    prefix = str(p.get("hf_path_prefix", "")).strip().strip("/")

                    def _do_hf_upload() -> list[str]:
                        from huggingface_hub import HfApi

                        api = HfApi(token=token)
                        api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
                        urls = []
                        for f in files_to_send:
                            path_in_repo = f"{prefix}/{f.name}" if prefix else f.name
                            api.upload_file(
                                path_or_fileobj=str(f),
                                path_in_repo=path_in_repo,
                                repo_id=repo_id,
                                repo_type="model",
                            )
                            urls.append(f"hf://{repo_id}/{path_in_repo}")
                        return urls

                    uploaded = await asyncio.to_thread(_do_hf_upload)
                    synced.extend(uploaded)
                    await self._emit_log(
                        self._session,
                        "info",
                        f"[CheckpointSync] Uploaded {len(uploaded)} file(s) to HuggingFace ({repo_id}, private={private})",
                    )
                elif provider == "s3_r2_b2":
                    bucket_url = str(p.get("s3_bucket_url", "")).strip()
                    if not bucket_url.startswith("s3://"):
                        await self._emit_log(self._session, "warn", "[CheckpointSync] Skipped S3 upload: invalid s3:// URL.")
                        continue
                    endpoint = str(p.get("s3_endpoint_url", "")).strip() or None
                    parts = bucket_url[5:].split("/", 1)
                    bucket = parts[0]
                    prefix = parts[1].strip("/") if len(parts) > 1 else ""

                    def _do_s3_upload() -> list[str]:
                        import boto3

                        s3 = boto3.client("s3", endpoint_url=endpoint)
                        out = []
                        for f in files_to_send:
                            key = f"{prefix}/{f.name}" if prefix else f.name
                            s3.upload_file(str(f), bucket, key)
                            out.append(f"s3://{bucket}/{key}")
                        return out

                    uploaded = await asyncio.to_thread(_do_s3_upload)
                    synced.extend(uploaded)
                    await self._emit_log(
                        self._session,
                        "info",
                        f"[CheckpointSync] Uploaded {len(uploaded)} file(s) to {bucket_url}",
                    )
            except Exception as exc:
                await self._emit_log(self._session, "warn", f"[CheckpointSync] Upload failed ({provider}): {exc}")

        return synced
