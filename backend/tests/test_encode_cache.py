from __future__ import annotations

import os
from pathlib import Path

import torch
from PIL import Image

from latentflow.engine.data_pipeline import Item
from latentflow.models.minimax_h3.video_sequence import Guide
from latentflow.training.encode_cache import EncodeCache, item_identity


def _picture(path: Path, colour: int) -> None:
    Image.new("RGB", (8, 8), (colour, 0, 0)).save(path)


def test_a_value_is_made_once_and_survives_a_new_run(tmp_path: Path) -> None:
    made = []

    def make():
        made.append(1)
        return torch.randn(2, 3), {"embeds": torch.ones(2), "tags": [1, 2]}, [{"guide": Guide(3, 1), "audio": None}]

    first = EncodeCache(tmp_path, {"backend": "x"}).fetch("k", make)
    again = EncodeCache(tmp_path, {"backend": "x"})
    second = again.fetch("k", make)
    assert len(made) == 1 and again.hits == 1
    torch.testing.assert_close(first[0], second[0])
    assert second[2][0]["guide"] == Guide(3, 1) and second[1]["tags"] == [1, 2]
    (tmp_path / "k.pt").write_bytes(b"cut short")
    EncodeCache(tmp_path, {}).fetch("k", make)
    assert len(made) == 2


def test_the_key_changes_with_anything_that_shapes_the_result(tmp_path: Path) -> None:
    picture = tmp_path / "a.png"
    _picture(picture, 10)
    cache = EncodeCache(tmp_path / "c", {"backend": "x", "encoders": [["vae_encoder", {"dtype": "bf16"}]]})
    item = Item(path=picture, caption="a", bucket=(512, 512))
    key = cache.key("target", item_identity(item))
    assert key == cache.key("target", item_identity(Item(path=picture, caption="another", bucket=(512, 512), score=9.0)))
    assert key != cache.key("target", item_identity(Item(path=picture, bucket=(768, 512))))
    assert key != cache.key("target", item_identity(Item(path=picture, bucket=(512, 512), augment={"flip": True}, seed=3)))
    other = EncodeCache(tmp_path / "c", {"backend": "x", "encoders": [["vae_encoder", {"dtype": "fp16"}]]})
    assert key != other.key("target", item_identity(item))
    _picture(picture, 200)
    os.utime(picture, ns=(1, 1))
    assert key != cache.key("target", item_identity(item))


def test_a_smaller_storage_type_gives_the_first_run_what_later_runs_read(tmp_path: Path) -> None:
    value = torch.randn(64)
    first = EncodeCache(tmp_path, {}, storage="fp16").fetch("k", lambda: value)
    second = EncodeCache(tmp_path, {}, storage="fp16").fetch("k", lambda: value)
    assert first.dtype == torch.float32 and torch.equal(first, second) and not torch.equal(first, value)


def test_concurrent_writers_publish_a_complete_entry(tmp_path: Path, monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    writing = Barrier(2, timeout=5)
    save = torch.save

    def concurrent_save(value, filename):
        writing.wait()
        save(value, filename)

    monkeypatch.setattr(torch, "save", concurrent_save)

    def write(number):
        return EncodeCache(tmp_path, {}).fetch("shared", lambda: torch.tensor([number]))

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert [int(value.item()) for value in pool.map(write, (1, 2))] == [1, 2]
    restored = EncodeCache(tmp_path, {}).fetch("shared", lambda: torch.tensor([0]))
    assert int(restored.item()) in (1, 2)
    assert list(tmp_path.iterdir()) == [tmp_path / "shared.pt"]


def test_keys_do_not_depend_on_where_the_files_are(tmp_path: Path) -> None:
    """A cache folder copied to another machine (other paths, other dates) is reused there."""
    import shutil

    here, there = tmp_path / "here", tmp_path / "pod" / "data"
    here.mkdir()
    there.mkdir(parents=True)
    _picture(here / "a.png", 10)
    (here / "model.safetensors").write_bytes(b"weights" * 1000)
    shutil.copy(here / "a.png", there / "a.png")
    shutil.copy(here / "model.safetensors", there / "model.safetensors")
    os.utime(there / "a.png", ns=(5, 5))

    def key(root: Path) -> str:
        cache = EncodeCache(tmp_path / "c", {"backend": "x", "local_model": root / "model.safetensors",
                                              "encoders": [["text_encoder", {"model_repo_or_path": str(root / "model.safetensors")}]]})
        return cache.key("target", item_identity(Item(path=root / "a.png", bucket=(512, 512), guides=(root / "a.png",))))

    assert key(here) == key(there)
    _picture(there / "a.png", 200)
    assert key(here) != key(there)


def test_entries_written_with_the_older_path_keys_are_adopted(tmp_path: Path) -> None:
    import hashlib
    import json

    from latentflow.training.encode_cache import VERSION, canonical, file_stamp

    picture = tmp_path / "a.png"
    _picture(picture, 10)
    item = Item(path=picture, bucket=(512, 512))
    legacy = {"backend": "x", "local_model": file_stamp(picture)}
    # what the older code wrote: the item canonicalized in item_identity and again in key
    old_parts = ["target", canonical(canonical(dataclasses_replace(item), False), False)]
    old_key = hashlib.sha256(json.dumps([VERSION, canonical(legacy, False), old_parts], sort_keys=True).encode()).hexdigest()[:40]
    folder = tmp_path / "c"
    EncodeCache(folder, {}).fetch(old_key, lambda: torch.tensor([7.0]))

    made = []
    cache = EncodeCache(folder, {"backend": "x", "local_model": picture}, legacy_setup=legacy)
    value = cache.fetch(cache.key("target", item_identity(item)), lambda: made.append(1) or torch.tensor([0.0]))
    assert not made and float(value) == 7.0 and cache.migrated == 1
    assert not (folder / f"{old_key}.pt").exists()


def dataclasses_replace(item: Item) -> Item:
    import dataclasses

    return dataclasses.replace(item, score=None, caption="", mask=None)


def test_memory_settings_are_not_part_of_the_key() -> None:
    from latentflow.training.encoding import MEMORY_ONLY_PARAMS

    assert {"block_swap_layers", "offload_strategy", "gradient_checkpointing"} <= MEMORY_ONLY_PARAMS
