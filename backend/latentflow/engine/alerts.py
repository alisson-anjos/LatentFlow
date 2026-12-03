from __future__ import annotations

import asyncio
import json
import urllib.request
from typing import Any, Awaitable, Callable

from latentflow.core.types import CompiledPlan


class AlertEngine:
    """Evaluates `trigger_alert` nodes in a CompiledPlan during training.

    Supports:
    - Conditions: loss_below, loss_above, grad_norm_spike, checkpoint_saved, training_completed, training_error, every_n_steps
    - Actions: sound_chime, sound_beep, sound_alarm, webhook_post, sound_and_webhook
    - Cooldown / fire_once deduplication
    """

    def __init__(
        self,
        plan: CompiledPlan,
        session: Any,
        emit_log: Callable[[Any, str, str], Awaitable[None]],
        broadcast: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self.plan = plan
        self.session = session
        self.emit_log = emit_log
        self.broadcast = broadcast
        self.alert_nodes = [n for n in plan.nodes_by_id.values() if n.type == "trigger_alert"]
        self._fired_count: dict[str, int] = {}
        self._last_fired_step: dict[str, int] = {}

    async def evaluate(
        self,
        event: str,
        *,
        step: int = 0,
        max_steps: int = 0,
        loss: float | None = None,
        grad_norm: float | None = None,
        lr: float | None = None,
        checkpoint_path: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if not self.alert_nodes:
            return

        for node in self.alert_nodes:
            p = node.params or {}
            cond = str(p.get("trigger_event", "training_completed"))
            threshold = float(p.get("threshold", 0.25) or 0.0)
            repeat_mode = str(p.get("repeat_mode") or ("once" if p.get("fire_once", True) else "always"))
            max_fires = max(1, int(p.get("max_fires", 3) or 3))
            cooldown = max(0, int(p.get("cooldown_steps", 25) or 0))

            fired = self._fired_count.get(node.id, 0)
            if repeat_mode == "once" and fired >= 1:
                continue
            if repeat_mode == "max_n_times" and fired >= max_fires:
                continue
            if repeat_mode != "once" and cooldown > 0 and step > 0 and (step - self._last_fired_step.get(node.id, -999999)) < cooldown:
                continue

            matched = False
            reason = ""
            if event == "step":
                if cond == "loss_below" and loss is not None and loss < threshold:
                    matched = True
                    reason = f"Loss {loss:.5f} dropped below {threshold}"
                elif cond == "loss_above" and loss is not None and loss > threshold:
                    matched = True
                    reason = f"Loss {loss:.5f} exceeded {threshold}"
                elif cond == "grad_norm_spike" and grad_norm is not None and grad_norm > threshold:
                    matched = True
                    reason = f"Grad Norm {grad_norm:.3f} spiked above {threshold}"
                elif cond == "every_n_steps" and threshold >= 1 and step > 0 and step % int(threshold) == 0:
                    matched = True
                    reason = f"Reached step {step}/{max_steps}"
            elif event == cond:
                matched = True
                if event == "checkpoint_saved":
                    reason = f"Checkpoint saved: {checkpoint_path or 'checkpoint.safetensors'}"
                elif event == "training_completed":
                    reason = f"Training completed ({step}/{max_steps} steps, loss={loss:.5f})" if loss is not None else "Training completed"
                elif event == "training_error":
                    reason = f"Training error: {error_message or 'unknown error'}"

            if not matched:
                continue

            self._fired_count[node.id] = self._fired_count.get(node.id, 0) + 1
            self._last_fired_step[node.id] = step

            action = str(p.get("action_type", "sound_chime"))
            sound = str(p.get("sound_style", "chime"))
            webhook_url = str(p.get("webhook_url", "") or "").strip()
            custom_msg = str(p.get("custom_message", "") or "").strip()

            ctx_vars = {
                "run_id": getattr(self.session, "run_id", ""),
                "workflow_name": getattr(self.session, "workflow_name", ""),
                "step": step,
                "max_steps": max_steps,
                "loss": round(loss, 5) if loss is not None else None,
                "grad_norm": round(grad_norm, 4) if grad_norm is not None else None,
                "lr": lr,
                "checkpoint": checkpoint_path or "",
                "error": error_message or "",
                "event": cond,
            }
            if custom_msg:
                try:
                    formatted_msg = custom_msg.format(**ctx_vars)
                except Exception:
                    formatted_msg = custom_msg
            else:
                formatted_msg = reason

            play_sound = action in ("sound_chime", "sound_beep", "sound_alarm", "sound_and_webhook")
            if action == "sound_beep":
                sound = "beep"
            elif action == "sound_alarm":
                sound = "alarm"

            await self.broadcast(
                {
                    "type": "trigger_alert",
                    "tab_id": self.session.tab_id,
                    "run_id": self.session.run_id,
                    "node_id": node.id,
                    "event": cond,
                    "sound": sound if play_sound else "none",
                    "message": formatted_msg,
                    "step": step,
                }
            )
            await self.emit_log(self.session, "warn", f"[TriggerAlert:{node.id}] {formatted_msg}")

            if action in ("webhook_post", "sound_and_webhook") and webhook_url.startswith(("http://", "https://")):
                payload = {
                    "content": formatted_msg,  # Discord-compatible
                    "text": formatted_msg,     # Slack-compatible
                    **ctx_vars,
                }
                asyncio.create_task(self._post_webhook(webhook_url, payload, node.id))

    async def _post_webhook(self, url: str, payload: dict[str, Any], node_id: str) -> None:
        def _send() -> int:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "LatentFlow-TriggerAlert/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return int(resp.status)

        try:
            code = await asyncio.to_thread(_send)
            await self.emit_log(self.session, "info", f"[Webhook:{node_id}] POST {url} -> HTTP {code}")
        except Exception as exc:
            await self.emit_log(self.session, "warn", f"[Webhook:{node_id}] Failed POST {url}: {exc}")
