from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from latentflow.ai_loop.integrations import load_raw_config


class ExperimentTracker:
    """Optional Weights & Biases and TensorBoard logger activated by MetricsMonitorNode."""

    def __init__(self, metrics_params: dict[str, Any], workflow_name: str, summary: dict[str, Any]) -> None:
        self.backend = str(metrics_params.get("log_backend", "local_ui"))
        self.params = metrics_params
        self.workflow_name = workflow_name
        self.summary = summary
        self._wandb_run: Any = None
        self._tb_writer: Any = None
        self.notices: list[str] = []

    def start(self) -> list[str]:
        if self.backend in ("wandb", "wandb_and_tensorboard"):
            try:
                import wandb

                cfg = load_raw_config().get("wandb", {})
                api_key = cfg.get("api_key") or os.getenv("WANDB_API_KEY")
                if api_key:
                    wandb.login(key=api_key, relogin=True)
                project = str(self.params.get("wandb_project") or cfg.get("default_project") or "latentflow-training")
                entity = str(self.params.get("wandb_entity") or cfg.get("default_entity") or "") or None
                run_name = str(self.params.get("wandb_run_name") or self.workflow_name)
                self._wandb_run = wandb.init(project=project, entity=entity, name=run_name, config=self.summary)
                self.notices.append(f"[W&B] Connected to project '{project}' (run: {run_name}).")
            except ImportError:
                self.notices.append("[W&B] Package 'wandb' not installed yet (pip install wandb). Streaming to Local UI only.")
            except Exception as exc:
                self.notices.append(f"[W&B] Could not initialize run: {exc}")

        if self.backend in ("tensorboard", "wandb_and_tensorboard"):
            try:
                from torch.utils.tensorboard import SummaryWriter

                log_dir = Path(str(self.params.get("tb_log_dir", "./runs/tensorboard"))).expanduser()
                log_dir.mkdir(parents=True, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=str(log_dir))
                self.notices.append(f"[TensorBoard] Writing event files to {log_dir}")
            except ImportError:
                self.notices.append("[TensorBoard] Package 'tensorboard' not installed yet (pip install tensorboard). Streaming to Local UI only.")
            except Exception as exc:
                self.notices.append(f"[TensorBoard] Could not start writer: {exc}")

        return self.notices

    def log_scalars(self, step: int, metrics: dict[str, float]) -> None:
        if self._wandb_run is not None:
            try:
                self._wandb_run.log(metrics, step=step)
            except Exception:
                pass
        if self._tb_writer is not None:
            try:
                for k, v in metrics.items():
                    self._tb_writer.add_scalar(f"train/{k}", v, step)
            except Exception:
                pass

    def close(self) -> None:
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass
        if self._tb_writer is not None:
            try:
                self._tb_writer.flush()
                self._tb_writer.close()
            except Exception:
                pass
