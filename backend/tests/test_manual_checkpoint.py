import asyncio
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from latentflow.engine.runner import RunSession, TrainingManager
from latentflow.training.trainer import TrainingRun


def test_manual_checkpoint_coalesces_with_schedule_and_saves_optimizer(tmp_path):
    async def scenario():
        trainer = TrainingRun.__new__(TrainingRun)
        trainer.config = SimpleNamespace(steps=5, save_every=2, output_dir=tmp_path, output_name="adapter",
                                         save_training_metadata=False, save_optimizer_state=True)
        trainer.session = RunSession("tab", "run", "Training", "image")
        trainer.stages = SimpleNamespace(enter=lambda *_: None)
        writes, logs = [], []

        def save_lora(path):
            writes.append(path.name)
            save_file({"adapter": torch.ones(1)}, str(path))

        async def sync(path, *, is_final):
            if path.name == "adapter_step000002.safetensors":
                trainer.session.save_now_event.set()

        async def log(message):
            logs.append(message)

        async def alert(*args, **kwargs):
            pass

        trainer.backend = SimpleNamespace(name="Test backend", transformer=SimpleNamespace(), save_lora=save_lora)
        trainer.optimizer = SimpleNamespace(state_dict=lambda: {"state": {}})
        trainer.sync = SimpleNamespace(sync_checkpoint=sync)
        trainer.alerts = SimpleNamespace(evaluate=alert)
        trainer.log = log

        await trainer._checkpoint_after_step(1)
        assert not writes
        trainer.session.save_now_event.set()
        await trainer._checkpoint_after_step(2)
        assert writes == ["adapter_step000002.safetensors"]
        assert trainer.session.save_now_event.is_set()
        await trainer._checkpoint_after_step(3)
        assert writes[-1] == "adapter_step000003.safetensors"
        assert not trainer.session.save_now_event.is_set()
        state = torch.load(tmp_path / "latest_optimizer_state.pt", weights_only=True)
        assert state["step"] == 3
        assert "[Checkpoint] Manual save completed at step 3." in logs

        trainer.session.save_now_event.set()
        await trainer._checkpoint_after_step(5)
        assert trainer.session.save_now_event.is_set()
        await trainer._checkpoint(5, final=True)
        assert writes[-1] == "adapter.safetensors"
        assert not trainer.session.save_now_event.is_set()

    asyncio.run(scenario())


def test_missing_tab_does_not_queue_a_save_for_another_run():
    manager = TrainingManager()
    session = RunSession("tab", "run", "Training", "image")
    manager._sessions[session.tab_id] = session
    assert manager.request_save_checkpoint("missing") == []
    assert not session.save_now_event.is_set()
    assert manager.request_save_checkpoint("tab") == ["run"]
    assert session.save_now_event.is_set()
