from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

DEFAULT_ENDPOINTS: dict[str, str] = {
    "local_ollama": "http://127.0.0.1:11434/v1/chat/completions",
    "local_lmstudio": "http://127.0.0.1:1234/v1/chat/completions",
    "local_vllm": "http://127.0.0.1:8010/v1/chat/completions",
    "local_qwen35_9b": "http://127.0.0.1:8010/v1/chat/completions",
    "local_qwen25_vl": "http://127.0.0.1:8010/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic_claude": "https://api.anthropic.com/v1/messages",
    "google_gemini": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
}


def _pil_to_b64_jpeg(img: Image.Image, max_side: int = 1024) -> str:
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def extract_frames_as_b64(media_path: Path, max_frames: int = 4, max_side: int = 1024) -> tuple[list[str], str | None]:
    """Extracts 1 image or up to `max_frames` uniformly sampled video frames as base64 JPEGs.

    Returns (list_of_b64_jpegs, first_frame_data_uri).
    """
    ext = media_path.suffix.lower()
    if ext in IMAGE_EXTS:
        with Image.open(media_path) as img:
            b64 = _pil_to_b64_jpeg(img, max_side=max_side)
            return [b64], f"data:image/jpeg;base64,{b64}"

    if ext not in VIDEO_EXTS:
        return [], None

    frames_b64: list[str] = []
    # Try OpenCV first if installed
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(media_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        count = max(1, min(max_frames, total if total > 0 else max_frames))
        indices = (
            [int(round(i * (total - 1) / max(1, count - 1))) for i in range(count)]
            if total > 1
            else [0]
        )
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames_b64.append(_pil_to_b64_jpeg(Image.fromarray(rgb), max_side=max_side))
        cap.release()
    except Exception:
        frames_b64 = []

    # Fallback to ffmpeg CLI if cv2 is unavailable or failed
    if not frames_b64 and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory(prefix="lf_vlm_frames_") as tmpdir:
            out_pat = str(Path(tmpdir) / "frame_%03d.jpg")
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(media_path),
                "-vf",
                f"fps=1,scale='min({max_side},iw)':-2",
                "-vframes",
                str(max(1, max_frames)),
                out_pat,
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False, timeout=30)
            for fp in sorted(Path(tmpdir).glob("frame_*.jpg"))[:max_frames]:
                with Image.open(fp) as img:
                    frames_b64.append(_pil_to_b64_jpeg(img, max_side=max_side))

    first_uri = f"data:image/jpeg;base64,{frames_b64[0]}" if frames_b64 else None
    return frames_b64, first_uri


def _resolve_api_key(provider: str, explicit_key: str) -> str:
    if explicit_key.strip():
        return explicit_key.strip()
    stored = {"openai": "openai", "anthropic_claude": "anthropic"}.get(provider)
    if stored:  # the key saved under Integrations (which falls back to the environment variable)
        from latentflow.ai_loop.integrations import load_raw_config

        return str(load_raw_config()[stored].get("api_key", "")).strip()
    if provider == "google_gemini":
        return os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "")).strip()
    return os.environ.get("VLM_API_KEY", "").strip()


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 90) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="ignore"))


def chat_request(provider: str, model: str, content: list[dict[str, Any]]) -> dict[str, Any]:
    """The body of a chat completion. OpenAI's newer models refuse ``max_tokens`` and a chosen temperature, and
    spend part of the allowance thinking; local servers still expect the older fields."""
    request: dict[str, Any] = {"model": model, "messages": [{"role": "user", "content": content}]}
    if provider == "openai":
        return {**request, "max_completion_tokens": 2048}
    return {**request, "temperature": 0.2, "max_tokens": 512}


def caption_media_with_vlm(
    media_path: Path,
    vlm_params: dict[str, Any],
) -> tuple[str, str | None, str | None]:
    """Captions an image or video using the configured VLM provider.

    Returns (caption_text, preview_data_uri, warning_or_error_msg).
    """
    provider = str(vlm_params.get("provider", "local_ollama") or "local_ollama").strip()
    model_name = str(vlm_params.get("model_name", "qwen3.5:9b") or "qwen3.5:9b").strip()
    instruction = str(
        vlm_params.get("rubric")
        or "Write a detailed, accurate training caption describing the subject, clothing, pose, lighting, camera angle, background, and motion (if video). Output only the caption."
    ).strip()
    max_frames = max(1, min(16, int(vlm_params.get("video_frames_to_sample", 4) or 4)))
    trigger_prefix = str(vlm_params.get("trigger_prefix", "") or "").strip()
    raw_endpoint = str(vlm_params.get("endpoint_url", "") or "").strip()
    api_key = _resolve_api_key(provider, str(vlm_params.get("api_key", "") or ""))

    frames_b64, preview_uri = extract_frames_as_b64(media_path, max_frames=max_frames)
    if not frames_b64:
        return "", None, f"Could not decode media frames from {media_path.name}"

    is_video = media_path.suffix.lower() in VIDEO_EXTS
    prompt_text = (
        f"{instruction}\n\n(These {len(frames_b64)} chronological frames were sampled from a video clip; describe the scene and motion coherently.)"
        if is_video and len(frames_b64) > 1
        else instruction
    )

    try:
        caption = ""
        if provider == "google_gemini":
            url = raw_endpoint or DEFAULT_ENDPOINTS["google_gemini"].format(model=model_name)
            if api_key and "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={api_key}"
            parts: list[dict[str, Any]] = [{"text": prompt_text}]
            for b64 in frames_b64:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
            res = _http_post_json(url, {"contents": [{"parts": parts}]}, headers={})
            cands = res.get("candidates") or []
            if cands:
                p_list = (cands[0].get("content") or {}).get("parts") or []
                caption = " ".join(str(p.get("text", "")).strip() for p in p_list if p.get("text")).strip()

        elif provider == "anthropic_claude":
            url = raw_endpoint or DEFAULT_ENDPOINTS["anthropic_claude"]
            content: list[dict[str, Any]] = []
            for b64 in frames_b64:
                content.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                    }
                )
            content.append({"type": "text", "text": prompt_text})
            res = _http_post_json(
                url,
                {
                    "model": model_name,
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": content}],
                },
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            )
            blocks = res.get("content") or []
            caption = " ".join(str(b.get("text", "")).strip() for b in blocks if b.get("type") == "text").strip()

        else:
            # OpenAI-compatible: Ollama, LM Studio, vLLM, OpenAI
            url = raw_endpoint or DEFAULT_ENDPOINTS.get(provider, DEFAULT_ENDPOINTS["local_ollama"])
            if url.rstrip("/").endswith("/v1"):
                url = url.rstrip("/") + "/chat/completions"
            user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
            for b64 in frames_b64:
                user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
            res = _http_post_json(url, chat_request(provider, model_name, user_content), headers=headers)
            choices = res.get("choices") or []
            if choices:
                caption = str((choices[0].get("message") or {}).get("content", "")).strip()

        if not caption:
            return "", preview_uri, f"VLM ({provider}) returned an empty caption for {media_path.name}"

        if trigger_prefix and not caption.lower().startswith(trigger_prefix.lower()):
            caption = f"{trigger_prefix}, {caption}"
        return caption, preview_uri, None

    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        if isinstance(exc, urllib.error.HTTPError):  # the service says what it did not like
            exc = ValueError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}")
        where = str(vlm_params.get("endpoint_url") or DEFAULT_ENDPOINTS.get(provider, "")).split("?")[0]
        return "", preview_uri, f"VLM request failed ({provider} @ {model_name}, {where}): {exc}"
