"""Turns a Dataset Loader source (local folder, zip archive, Hugging Face repo) into a local folder."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Callable

from latentflow.engine.dataset_stream import IMAGE_EXTS, VIDEO_EXTS

MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS
SIDECAR_EXTS = {".txt", ".json", ".jsonl", ".csv"}
CAPTION_COLUMNS = ("text", "caption", "prompt")

Log = Callable[[str], None]


def prepare_dataset_params(
    params: dict[str, Any], datasets_dir: Path, resolve_path: Callable[[str], Path], log: Log = lambda _: None
) -> dict[str, Any]:
    """Return loader params that point at a local folder, downloading or extracting if needed."""
    kind = str(params.get("source_type", "local_folder"))
    uri = str(params.get("source_uri", "")).strip()
    if kind == "local_folder":
        return {**params, "source_uri": str(resolve_path(uri)) if uri else ""}
    if kind == "zip_archive":
        folder = extract_zip(resolve_path(uri), datasets_dir / "zip")
    elif kind == "huggingface":
        folder = fetch_hf_dataset(uri, params, datasets_dir / "hf", log)
    else:
        raise RuntimeError(f"Dataset Loader: source '{kind}' is not implemented yet.")
    return {**params, "source_type": "local_folder", "source_uri": str(folder)}


def extract_zip(archive: Path, root: Path) -> Path:
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise RuntimeError(f"Dataset Loader: not a zip archive: {archive}")
    stat = archive.stat()
    key = hashlib.sha1(f"{archive.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:10]
    target = root / f"{archive.stem}_{key}"
    if (target / ".complete").exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        _require_space(target, sum(i.file_size for i in zf.infolist()))
        for info in zf.infolist():
            destination = (target / info.filename).resolve()
            if info.is_dir() or not destination.is_relative_to(target.resolve()):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, destination.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    (target / ".complete").touch()
    return target


def parse_repo_id(uri: str) -> str:
    repo = uri.replace("hf://", "").replace("https://huggingface.co/datasets/", "").strip("/")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise RuntimeError(f"Dataset Loader: invalid Hugging Face dataset ID '{uri}' (expected org/name).")
    return repo


def wanted_count(params: dict[str, Any]) -> int | None:
    """How many items must be present locally for the iteration settings (None = all)."""
    mode = str(params.get("iteration_mode", "all_once"))
    if mode in ("first_n", "range_slice", "fixed_count") and not params.get("resume_cursor"):
        start = int(params.get("start_index", 0)) if mode != "first_n" else 0
        return start + max(1, int(params.get("item_limit", 10)))
    return None


def fetch_hf_dataset(uri: str, params: dict[str, Any], root: Path, log: Log) -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    from latentflow.core.cancel import run_interruptible
    from latentflow.core.hf_auth import hf_token

    repo = parse_repo_id(uri)
    split = str(params.get("hf_split", "train")).strip() or "train"
    limit = wanted_count(params)
    target = root / f"{repo.replace('/', '__')}__{split}__{limit or 'all'}"
    if (target / ".complete").exists():
        log(f"Using cached copy of {repo}")
        return target
    info = HfApi(token=hf_token()).dataset_info(repo, files_metadata=True, timeout=30)
    sizes = {f.rfilename: f.size or 0 for f in info.siblings or []}
    in_split = [n for n in sizes if split in re.split(r"[/_\-.]", n)]
    media = sorted((n for n in sizes if Path(n).suffix.lower() in MEDIA_EXTS), key=str.lower)
    shards = sorted(n for n in sizes if n.endswith(".parquet"))
    target.mkdir(parents=True, exist_ok=True)

    def image_archive() -> Path | None:
        archives = [name for name in sizes if name.lower().endswith(".zip")]
        matching = [name for name in archives if name in in_split]
        choices = matching or archives
        if len(choices) != 1:
            return None
        name = choices[0]
        _require_space(target, sizes[name] * 2)
        log(f"Downloading image archive {name} from {repo}")
        archive = run_interruptible(lambda: hf_hub_download(repo, name, repo_type="dataset", token=hf_token()))
        return extract_zip(Path(archive), root / "archives")

    if media:
        if any(n in in_split for n in media):
            media = [n for n in media if n in in_split]
        media = media[:limit] if limit else media
        stems = {str(Path(n).with_suffix("")) for n in media}
        extras = [
            n for n in sizes
            if Path(n).suffix.lower() in SIDECAR_EXTS and (str(Path(n).with_suffix("")) in stems or Path(n).stem == "metadata")
        ]
        _require_space(target, sum(sizes[n] for n in media + extras))
        log(f"Downloading {len(media)} media file(s) from {repo}")
        for name in media + extras:
            run_interruptible(lambda: hf_hub_download(repo, name, repo_type="dataset", local_dir=target, token=hf_token()))
    elif shards:
        if any(n in in_split for n in shards):
            shards = [n for n in shards if n in in_split]
        written = 0
        for shard in shards:
            _require_space(target, sizes[shard] * 2)
            log(f"Downloading {shard} from {repo}")
            local = hf_hub_download(repo, shard, repo_type="dataset", token=hf_token())
            written = _unpack_parquet(Path(local), target, params, written, limit)
            if limit and written >= limit:
                break
        if not written:
            archive = image_archive()
            if archive is not None:
                return archive
            raise RuntimeError(f"Dataset Loader: {repo} has no embedded media or uniquely selectable ZIP in split '{split}'. "
                               "For a prompt dataset, select Text and connect Prompt / Text.")
    else:
        archive = image_archive()
        if archive is not None:
            return archive
        raise RuntimeError(f"Dataset Loader: {repo} contains no images, videos, parquet files or uniquely selectable ZIP.")
    (target / ".complete").touch()
    return target


def _unpack_parquet(shard: Path, target: Path, params: dict[str, Any], written: int, limit: int | None) -> int:
    """Write the embedded media of a parquet shard as files with .txt captions."""
    import pyarrow.parquet as pq

    wanted_key = str(params.get("caption_json_key", "")).strip()
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            if limit and written >= limit:
                return written
            blob = next((v for v in row.values() if isinstance(v, dict) and v.get("bytes")), None)
            if blob is None:
                continue
            suffix = Path(str(blob.get("path") or "")).suffix.lower()
            if suffix not in MEDIA_EXTS:
                suffix = _sniff_suffix(blob["bytes"])
            media = target / f"{written:06d}{suffix}"
            media.write_bytes(blob["bytes"])
            caption = next((row[k] for k in (wanted_key, *CAPTION_COLUMNS) if isinstance(row.get(k), str)), "")
            if caption:
                media.with_suffix(".txt").write_text(caption.strip() + "\n", encoding="utf-8")
            written += 1
    return written


def _sniff_suffix(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[8:12] == b"WEBP":
        return ".webp"
    return ".mp4" if data[4:8] == b"ftyp" else ".png"


def _require_space(folder: Path, needed: int) -> None:
    free = shutil.disk_usage(folder if folder.exists() else folder.parent).free
    if needed > free:
        raise RuntimeError(f"Not enough disk space: needs {needed / 1024**3:.1f} GB, {free / 1024**3:.1f} GB free in {folder}.")


def caption_metadata_path(folder: Path, params: dict[str, Any]) -> Path:
    raw = str(params.get("caption_json_file", "metadata.jsonl"))
    if raw.startswith("./workspace/"):  # workspace file picker
        return Path(__file__).resolve().parents[3] / raw
    return folder / raw


def read_captions(folder: Path, params: dict[str, Any]) -> dict[str, str]:
    """Captions from a metadata JSONL file, keyed by media file name."""
    meta = caption_metadata_path(folder, params)
    if not meta.is_file():
        return {}
    key = str(params.get("caption_json_key", "caption"))
    out: dict[str, str] = {}
    for line in meta.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = row.get("file_name") or row.get("file") or row.get("image")
        caption = next((row[k] for k in (key, *CAPTION_COLUMNS) if isinstance(row.get(k), str)), None)
        if name and caption is not None:
            out[Path(str(name)).name] = caption.strip()
    return out


def annotation_repos(uri: str) -> list[str]:
    """Comma-separated Hugging Face dataset repos, one per annotation set."""
    return [parse_repo_id(part.strip()) for part in str(uri or "").split(",") if part.strip()]


def fetch_annotation_tables(uri: str, root: Path, log: Log = lambda _: None) -> tuple[Path, list[str]]:
    """Download only the parquet tables of each repo into ``root/<repo name>/``; returns (root, set names).

    The result has the same layout as a local annotation folder: ``<set>/data/<split>-*.parquet``.
    """
    from huggingface_hub import snapshot_download

    from latentflow.core.cancel import run_interruptible
    from latentflow.core.hf_auth import hf_token

    repos = annotation_repos(uri)
    if not repos:
        raise RuntimeError("Dataset Loader: enter one or more Hugging Face annotation repos (org/name, comma-separated).")
    names = []
    for repo in repos:
        name = repo.split("/", 1)[1]
        target = root / name
        if not (target / ".complete").exists():
            log(f"Downloading annotation tables of {repo}")
            run_interruptible(lambda r=repo, t=target: snapshot_download(
                r, repo_type="dataset", allow_patterns=["*.parquet"], local_dir=str(t), token=hf_token()))
            (target / ".complete").touch()
        else:
            log(f"Using cached annotation tables of {repo}")
        names.append(name)
    return root, names
