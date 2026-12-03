from types import SimpleNamespace

import pytest
import torch

from latentflow.training.data_parallel import NativeDataParallel


class TinyBackend:
    encoder_params = {}
    sigma_grid = ()
    dtype = torch.float32

    def __init__(self, params, device):
        self.params, self.device = params, device

    def load_transformer(self, checkpointing):
        self.transformer = torch.nn.Linear(4, 4, bias=False).to(self.device)

    def add_lora(self, *args):
        return list(self.transformer.parameters())

    def predict(self, noisy, sigma, conditioning):
        return self.transformer(noisy)

    def extra_loss(self):
        return None


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two CUDA GPUs required")
def test_two_gpu_gradient_reduction_matches_serial_and_broadcast(monkeypatch):
    monkeypatch.setattr(torch, "randn_like", lambda tensor: torch.zeros_like(tensor))
    primary = TinyBackend({}, torch.device("cuda:0"))
    primary.load_transformer(False)
    config = SimpleNamespace(gradient_checkpointing=False, lora={}, grad_accum=2, batch_size=1,
                             preview_x0=False, snr_gamma=0.0)
    parallel = NativeDataParallel(primary, 2, config)
    try:
        samples = [(torch.full((1, 4), value), {}, []) for value in (1., 2., 3., 4.)]
        selected = [[(0, 0.), (1, 0.)], [(2, 0.), (3, 0.)]]
        serial = torch.nn.Linear(4, 4, bias=False).to("cuda:0")
        serial.load_state_dict(primary.transformer.state_dict())
        expected = sum((serial(x.to("cuda:0")) + x.to("cuda:0")).square().mean() / 4 for x, _, _ in samples)
        expected.backward()
        loss, _ = parallel.backward(selected, samples, config, lambda pred, target, **kw: (pred-target).square().mean(), 1)
        assert loss == pytest.approx(float(expected), rel=1e-5)
        torch.testing.assert_close(primary.transformer.weight.grad, serial.weight.grad)
        before = primary.transformer.weight.detach().clone()
        torch.optim.SGD(primary.transformer.parameters(), lr=0.01).step()
        parallel.broadcast()
        assert not torch.equal(before, primary.transformer.weight)
        torch.testing.assert_close(primary.transformer.weight, parallel.backends[1].transformer.weight.to("cuda:0"))
    finally:
        parallel.close()
