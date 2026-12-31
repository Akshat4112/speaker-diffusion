import pytest
import torch
from speakerdiff.diffusion import Schedule
from speakerdiff.ema import EMA
from speakerdiff.models import ConditionalMLP, ConditionalUNet
from speakerdiff.smoke import run_smoke


def test_known_forward_and_reverse_values():
    schedule = Schedule(torch.tensor([0.1, 0.2], dtype=torch.float64))
    torch.testing.assert_close(schedule.alpha_bar, torch.tensor([0.9, 0.72], dtype=torch.float64))
    assert schedule.posterior_variance[0].item() == 0
    assert schedule.posterior_variance[1].item() == pytest.approx(0.2 * 0.1 / 0.28)
    x = torch.tensor([[2., 3.], [2., 3.]], dtype=torch.float64)
    t = torch.tensor([0, 1])
    noise = torch.ones_like(x)
    q = schedule.q_sample(x, t, noise)
    expected = schedule.alpha_bar[:, None].sqrt() * x + (1 - schedule.alpha_bar[:, None]).sqrt()
    torch.testing.assert_close(q, expected)
    z = torch.tensor([[100000., 100000.], [1., 1.]], dtype=torch.float64)
    reverse = schedule.reverse_step(q, t, noise, z)
    alpha, beta, abar = schedule.alphas[:, None], schedule.betas[:, None], schedule.alpha_bar[:, None]
    torch.testing.assert_close(reverse, (q - beta / (1 - abar).sqrt()) / alpha.sqrt()
                               + schedule.posterior_variance[:, None].sqrt() * z)
    torch.testing.assert_close(reverse[0], x[0])


def test_final_step_no_rng_dependence_and_ddim_clean():
    schedule = Schedule.cosine(8)
    x = torch.ones(3, 8)
    t = torch.zeros(3, dtype=torch.long)
    eps = torch.zeros_like(x)
    a = schedule.reverse_step(x, t, eps, torch.ones_like(x))
    b = schedule.reverse_step(x, t, eps, torch.full_like(x, 1000))
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    torch.testing.assert_close(schedule.ddim_step(x, 0, -1, eps, torch.ones_like(x)), a)
    assert schedule.terminal_signal < 0.01
    assert bool((schedule.alpha_bar[1:] < schedule.alpha_bar[:-1]).all())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dimension", [64, 128, 704])
@pytest.mark.parametrize("kind", [ConditionalMLP, ConditionalUNet])
def test_shapes_conditioning_backward(dtype, dimension, kind):
    torch.manual_seed(3)
    model = kind(dimension, 8).to(dtype=dtype)
    x = torch.randn(2, dimension, dtype=dtype)
    t0 = torch.zeros(2, dtype=torch.long)
    t1 = torch.ones(2, dtype=torch.long)
    a, b = model(x, t0), model(x, t1)
    assert a.shape == x.shape and a.dtype == dtype and a.device == x.device
    assert not torch.allclose(a, b)
    (a.square().mean()).backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ema_copy_and_roundtrip(dtype):
    model = torch.nn.Linear(2, 3, dtype=dtype)
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.fill_(1)
    ema = EMA(model, 0.5)
    with torch.no_grad():
        model.weight.fill_(3)
        model.bias.fill_(3)
    ema.update(model)
    sampled = ema.copy_for_sampling(model)
    assert not sampled.training
    torch.testing.assert_close(sampled.weight, torch.full_like(model.weight, 2))
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 3))
    restored = EMA(model)
    state = ema.state_dict()
    restored.load_state_dict(state)
    state["shadow"]["weight"].zero_()
    torch.testing.assert_close(restored.copy_for_sampling(model).weight, sampled.weight)
    torch.testing.assert_close(ema.copy_for_sampling(model).weight, sampled.weight)
    with pytest.raises(ValueError):
        ema.update(torch.nn.Linear(2, 4, dtype=dtype))


def test_sampler_deterministic_and_invalid_inputs():
    schedule = Schedule.cosine(8)
    model = ConditionalMLP(8, 8, (16,))
    model.train()
    a = schedule.sample(model, 3, 8, seed=2, method="ddim", sampling_steps=4)
    b = schedule.sample(model, 3, 8, seed=2, method="ddim", sampling_steps=4)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert model.training
    assert not torch.allclose(a, schedule.sample(model, 3, 8, seed=3, method="ddim", sampling_steps=4))
    with pytest.raises(ValueError, match="terminal"):
        Schedule(torch.tensor([0.01, 0.02])).sample(model, 3, 8)
    with pytest.raises(ValueError, match="outside"):
        schedule.q_sample(a, torch.full((3,), 8), a)
    with pytest.raises(ValueError, match="match"):
        schedule.reverse_step(a, torch.zeros(3, dtype=torch.long), a[:, :1], a)
    with pytest.raises(ValueError):
        Schedule(torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("architecture", ["mlp", "unet"])
def test_real_synthetic_training(architecture):
    receipt = run_smoke(seed=5, architecture=architecture)
    assert receipt["fixture_only"] is True
    assert receipt["ddpm_shape"] == receipt["ddim_shape"] == [4, 64]
    assert len(receipt["training_losses"]) == 2
    assert all(x >= 0 and x < float("inf") for x in receipt["training_losses"])

def test_schedule_precision_boundary_rejected():
    # Valid float64 schedule whose early alpha_bar rounds to exactly one in float32.
    schedule = Schedule(torch.tensor([1e-10, 0.1], dtype=torch.float64))
    values = torch.ones(1, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="model dtype"):
        schedule.q_sample(values, torch.tensor([0]), values)

def test_odd_embedding_length_unet():
    model = ConditionalUNet(65, 8)
    x = torch.randn(2, 65)
    t = torch.tensor([2, 3])
    output = model(x, t)
    assert output.shape == x.shape
    output.square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())
