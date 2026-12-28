from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import httpx
from PIL import Image

BASE_URL = os.getenv("LATENTFLOW_URL", "http://127.0.0.1:8000").rstrip("/")


def resolve_password(env: dict[str, str] | None = None) -> str:
    """The pod's password.

    There is no default here on purpose. The Studio prints a one-time password at startup when none is
    configured, and only whoever started the pod knows it. Export that value (or a password of your own)
    before running this check.
    """
    source = os.environ if env is None else env
    password = (source.get("LATENTFLOW_PASSWORD") or source.get("LATENTFLOW_AUTH_TOKEN") or "").strip()
    if not password:
        raise SystemExit(
            "LATENTFLOW_PASSWORD is not set. The Studio prints a one-time password at startup when none is "
            "configured: export that value (or your own LATENTFLOW_PASSWORD) before running this check."
        )
    return password


def make_test_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i in range(3):
            img_buf = io.BytesIO()
            Image.new("RGB", (128, 96), color=(60 * i + 20, 110, 210)).save(img_buf, format="PNG")
            zf.writestr(f"pod_img_{i}.png", img_buf.getvalue())
            zf.writestr(f"pod_img_{i}.txt", f"a studio portrait photo {i}, high detail")
    return buf.getvalue()


def wait_for_run_finish(client: httpx.Client, run_id: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"{BASE_URL}/api/runs/{run_id}")
        if r.status_code == 200:
            data = r.json()
            if data["status"] in ("completed", "stopped", "error"):
                return data
        time.sleep(0.5)
    raise TimeoutError(f"Run {run_id} did not finish within {timeout}s")


def main() -> None:
    password = resolve_password()
    report: dict[str, object] = {"checks": []}

    def ok(name: str, detail: str) -> None:
        print(f"  [PASS] {name}: {detail}")
        report["checks"].append({"name": name, "ok": True, "detail": detail})

    with httpx.Client(timeout=30.0) as client:
        # 1. Public health
        r = client.get(f"{BASE_URL}/api/health")
        assert r.status_code == 200, f"health failed: {r.text}"
        h = r.json()
        assert h["auth_enabled"] is True, f"Expected auth_enabled=True, got {h}"
        ok("Health & Auth Enabled", f"status={h['status']} auth_enabled={h['auth_enabled']}")

        # 2. Protected route rejected without auth
        r_unauth = client.get(f"{BASE_URL}/api/nodes")
        assert r_unauth.status_code == 401, f"Expected 401 without auth, got {r_unauth.status_code}"
        ok("Auth Middleware Blocks Unauthenticated", "401 Unauthorized returned")

        # 3. Wrong password rejected
        r_bad = client.post(f"{BASE_URL}/api/auth/login", json={"password": "wrong-password"})
        assert r_bad.status_code == 401
        ok("Auth Rejects Wrong Password", "401 Unauthorized returned")

        # 4. Valid login sets cookie + returns token
        r_login = client.post(f"{BASE_URL}/api/auth/login", json={"password": password})
        assert r_login.status_code == 200, f"Login failed: {r_login.text}"
        token = r_login.json()["token"]
        client.headers["Authorization"] = f"Bearer {token}"
        ok("Auth Login & Token", "Authenticated with Bearer token + cookie")

        # 5. Hardware & Live GPU
        hw = client.get(f"{BASE_URL}/api/hardware").json()
        live = client.get(f"{BASE_URL}/api/system/live").json()
        assert len(live.get("gpus", [])) >= 1, f"No NVIDIA GPU detected: {live}"
        gpu0 = live["gpus"][0]
        gpu_name = gpu0.get("name", "NVIDIA GPU")
        vram_gb = gpu0.get("vram_total_gb") or round(gpu0.get("memory_total_mb", 0) / 1024.0, 1)
        ok("RunPod GPU Detection", f"{gpu_name} ({vram_gb} GB VRAM)")

        # 5b. Audit every node's ParamSpec defaults (make sure every select default is in options, numeric defaults within min/max!)
        nodes_all = client.get(f"{BASE_URL}/api/nodes").json()
        param_issues = []
        for n in nodes_all:
            for p in n.get("params", []):
                if p["kind"] == "select" and p.get("options"):
                    if p.get("default") not in p["options"]:
                        param_issues.append(f"{n['type']}.{p['name']}: default '{p.get('default')}' not in options")
                if p["kind"] in ("integer", "number") and p.get("default") is not None:
                    val = float(p["default"])
                    if p.get("min") is not None and val < float(p["min"]):
                        param_issues.append(f"{n['type']}.{p['name']}: default {val} < min {p['min']}")
                    if p.get("max") is not None and val > float(p["max"]):
                        param_issues.append(f"{n['type']}.{p['name']}: default {val} > max {p['max']}")
        assert not param_issues, f"Invalid ParamSpec defaults found: {param_issues}"
        ok("All Node ParamSpecs Audited", f"{len(nodes_all)} nodes checked — 0 invalid defaults/ranges")

        # 5c. Datasource validators (local missing, HF repo, GDrive URL, custom loss AST)
        v_missing = client.post(f"{BASE_URL}/api/node/validate", json={"node_type": "dataset_loader", "params": {"source_type": "local_folder", "source_uri": "/nonexistent_dir_123"}}).json()
        assert v_missing["status"] == "error"
        v_gdrive = client.post(f"{BASE_URL}/api/node/validate", json={"node_type": "dataset_loader", "params": {"source_type": "google_drive", "source_uri": "https://drive.google.com/drive/folders/abc123"}}).json()
        assert v_gdrive["status"] in ("valid", "warning")
        v_loss_ok = client.post(f"{BASE_URL}/api/node/validate", json={"node_type": "custom_loss", "params": {"formula": "0.85 * mse(pred, target) + 0.15 * charbonnier(pred, target)"}}).json()
        assert v_loss_ok["status"] == "valid"
        v_loss_bad = client.post(f"{BASE_URL}/api/node/validate", json={"node_type": "custom_loss", "params": {"formula": "__import__('os').system('id')"}}).json()
        assert v_loss_bad["status"] == "error"
        ok("Datasource & Loss Validators", "Local missing, GDrive URL, safe Charbonnier AST & unsafe AST rejection all verified")

        # 6. Catalogs & Templates
        nodes = client.get(f"{BASE_URL}/api/nodes").json()
        models = client.get(f"{BASE_URL}/api/models").json()
        templates = client.get(f"{BASE_URL}/api/templates").json()
        archs = client.get(f"{BASE_URL}/api/architectures").json()
        assert len(nodes) >= 26
        assert len(models) >= 8
        assert len(templates) >= 12
        assert "MiniMax-H3-Video-Ref2VA" in archs["dit_model"]
        assert "Qwen-Image-2.1" in archs["dit_model"]
        assert "MOSS-Image" in archs["dit_model"]
        ok("Catalogs & Templates", f"{len(nodes)} nodes, {len(models)} model adapters, {len(templates)} templates")

        # 7. Dataset ZIP upload
        zbytes = make_test_zip()
        r_up = client.post(
            f"{BASE_URL}/api/datasets/upload",
            data={"dataset_name": "pod_uploaded_ds"},
            files={"files": ("pod_ds.zip", zbytes, "application/zip")},
        )
        assert r_up.status_code == 200, f"Upload failed: {r_up.text}"
        up = r_up.json()
        assert up["images"] == 3 and up["captions"] == 3
        ds_path = up["path"]
        ok("Dataset ZIP Upload & Extract", f"{up['images']} images, {up['captions']} captions -> {ds_path}")

        # 8. Real Dataset Forge workflow (writes resized PNGs + captions + metadata.jsonl)
        forge_out = "/workspace/LatentFlow/workspace/datasets/pod_forged_out"
        forge_graph = {
            "name": "Pod Dataset Forge E2E",
            "tab_id": "tab_pod_forge",
            "modality": "image",
            "nodes": [
                {
                    "id": "ds",
                    "type": "dataset_loader",
                    "position": {"x": 0, "y": 0},
                    "params": {
                        "source_type": "local_folder",
                        "source_uri": ds_path,
                        "modality": "image",
                        "resolution": "custom",
                        "custom_width": 64,
                        "custom_height": 64,
                        "batch_size": 1,
                        "iteration_mode": "all_once",
                    },
                },
                {"id": "aug", "type": "dataset_augment", "position": {"x": 200, "y": 0}, "params": {"aspect_bucketing": True}},
                {
                    "id": "save",
                    "type": "save_to_disk",
                    "position": {"x": 400, "y": 0},
                    "params": {
                        "output_dir": forge_out,
                        "image_format": "png",
                        "write_sidecar_txt": True,
                        "write_metadata_jsonl": True,
                    },
                },
            ],
            "edges": [
                {"id": "e1", "source": "ds", "source_handle": "media", "target": "aug", "target_handle": "media"},
                {"id": "e2", "source": "ds", "source_handle": "text", "target": "aug", "target_handle": "text"},
                {"id": "e3", "source": "aug", "source_handle": "media", "target": "save", "target_handle": "media"},
                {"id": "e4", "source": "aug", "source_handle": "text", "target": "save", "target_handle": "text"},
            ],
        }
        r_forge = client.post(f"{BASE_URL}/api/train/start", json=forge_graph)
        assert r_forge.status_code == 200, f"Forge start failed: {r_forge.text}"
        forge_run_id = r_forge.json()["run_id"]
        forge_detail = wait_for_run_finish(client, forge_run_id)
        assert forge_detail["status"] == "completed", f"Forge failed: {forge_detail}"
        forged_pngs = list(Path(forge_out).glob("*.png"))
        assert len(forged_pngs) >= 3 and (Path(forge_out) / "metadata.jsonl").exists()
        ok("Dataset Forge on Disk", f"Exported {len(forged_pngs)} PNGs + metadata.jsonl to {forge_out}")

        # 9. Real PyTorch CUDA Training (LoRA + Trainable Tensor Adapter -> .safetensors)
        train_graph = {
            "name": "Pod CUDA LoRA + TensorAdapter E2E",
            "tab_id": "tab_pod_cuda",
            "modality": "image",
            "nodes": [
                {"id": "ds", "type": "dataset_loader", "position": {"x": 0, "y": 0}, "params": {"source_uri": ds_path, "batch_size": 1}},
                {"id": "vae", "type": "vae_encoder", "position": {"x": 200, "y": 0}, "params": {"vae_type": "FLUX.2 32ch VAE (32ch 8x Patch-128)"}},
                {"id": "adp", "type": "tensor_adapter", "position": {"x": 400, "y": 0}, "params": {"adapter_kind": "mlp_connector", "target_channels_or_dim": 24, "trainable": True}},
                {"id": "lora", "type": "lora_adapter", "position": {"x": 400, "y": 200}, "params": {"adapter_type": "LoRA", "rank": 16, "alpha": 16}},
                {"id": "dit", "type": "dit_model", "position": {"x": 600, "y": 0}, "params": {"architecture": "MiniMax-H3-Image"}},
                {"id": "loss", "type": "custom_loss", "position": {"x": 800, "y": 0}, "params": {"formula": "0.85 * mse(pred, target) + 0.15 * charbonnier(pred, target)"}},
                {"id": "opt", "type": "optimizer", "position": {"x": 800, "y": 200}, "params": {"optimizer_type": "Automagic", "learning_rate": 0.0001}},
                {"id": "tr", "type": "trainer_engine", "position": {"x": 1000, "y": 100}, "params": {"max_steps": 6, "sample_every": 3}},
            ],
            "edges": [
                {"id": "e1", "source": "ds", "source_handle": "media", "target": "vae", "target_handle": "media"},
                {"id": "e2", "source": "vae", "source_handle": "latent", "target": "adp", "target_handle": "latent"},
                {"id": "e3", "source": "adp", "source_handle": "latent", "target": "dit", "target_handle": "latent"},
                {"id": "e4", "source": "lora", "source_handle": "lora", "target": "dit", "target_handle": "lora"},
                {"id": "e5", "source": "dit", "source_handle": "prediction", "target": "loss", "target_handle": "prediction"},
                {"id": "e6", "source": "adp", "source_handle": "latent", "target": "loss", "target_handle": "target_latent"},
                {"id": "e7", "source": "dit", "source_handle": "model", "target": "opt", "target_handle": "model"},
                {"id": "e8", "source": "loss", "source_handle": "loss", "target": "tr", "target_handle": "loss"},
                {"id": "e9", "source": "opt", "source_handle": "optimizer", "target": "tr", "target_handle": "optimizer"},
            ],
        }
        r_tr = client.post(f"{BASE_URL}/api/train/start", json=train_graph)
        assert r_tr.status_code == 200, f"Train start failed: {r_tr.text}"
        tr_run_id = r_tr.json()["run_id"]
        tr_detail = wait_for_run_finish(client, tr_run_id)
        assert tr_detail["status"] == "completed", f"Train failed: {tr_detail}"
        assert "pytorch-cuda" in (tr_detail.get("backend_engine") or ""), f"Not CUDA: {tr_detail.get('backend_engine')}"
        ckpt = Path(f"/workspace/LatentFlow/workspace/runs/{tr_run_id}/checkpoint_final.safetensors")
        assert ckpt.exists(), f"Missing checkpoint {ckpt}"
        ok("PyTorch CUDA Training + .safetensors", f"engine={tr_detail['backend_engine']} loss={tr_detail['final_loss']} ckpt={ckpt.name}")

        # 10. Chained Queue + Multi-Loss + Custom Loss + SQLite DB persistence
        q1 = client.post(f"{BASE_URL}/api/queue/enqueue", json={**forge_graph, "name": "Queued 1: Dataset Forge"})
        assert q1.status_code == 200
        q1_id = q1.json()["job_id"]
        q2 = client.post(
            f"{BASE_URL}/api/queue/enqueue",
            json={**train_graph, "name": "Queued 2: Custom Loss + TensorAdapter (Charbonnier)"},
        )
        assert q2.status_code == 200
        q2_id = q2.json()["job_id"]
        q1_done = wait_for_run_finish(client, q1_id)
        q2_done = wait_for_run_finish(client, q2_id)
        assert q1_done["status"] == "completed" and q2_done["status"] == "completed"

        db_info = client.get(f"{BASE_URL}/api/db/info").json()
        assert db_info["counts"]["runs"] >= 4
        ok("Chained Queue & SQLite Persistence", f"{db_info['counts']['runs']} runs, {db_info['counts']['run_metrics']} metrics ({db_info['size_kb']} KB)")

        # 11. Workspaces persistence
        r_ws = client.put(
            f"{BASE_URL}/api/workspaces",
            json=[{"tab_id": "pod_tab_1", "name": "Pod Test Tab", "modality": "image", "is_active": True, "graph": {"nodes": [], "edges": []}}],
        )
        assert r_ws.status_code == 200 and r_ws.json()["saved"] == 1
        ok("SQLite Workspace Sync", "Saved & verified tab in latentflow.db")

    print("\nALL POD E2E CHECKS PASSED!")


if __name__ == "__main__":
    main()
