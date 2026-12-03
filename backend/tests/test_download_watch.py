from __future__ import annotations

import asyncio
import time
from pathlib import Path

from latentflow.models.common.download_watch import listen, watching


def test_progress_follows_the_cache_growth_from_a_worker_thread(tmp_path: Path) -> None:
    (tmp_path / "already").write_bytes(b"x" * 50)
    seen: list[tuple[int, int]] = []

    def download() -> None:
        with watching("org/model", tmp_path, 100, every=0.02):
            (tmp_path / "part").write_bytes(b"x" * 40)
            time.sleep(0.15)
            (tmp_path / "part").write_bytes(b"x" * 500)
            time.sleep(0.15)

    async def run() -> None:
        listen(lambda repo, done, total: seen.append((done, total)))
        await asyncio.to_thread(download)

    asyncio.run(run())
    assert (40, 100) in seen and seen[-1] == (100, 100)


def test_nothing_is_watched_without_a_listener_or_a_size(tmp_path: Path) -> None:
    with watching("org/model", tmp_path, 0):
        pass
    with watching("org/model", tmp_path, 10):
        pass
