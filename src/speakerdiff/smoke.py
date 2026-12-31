"""A bounded training/sampling smoke on invented numeric data, never real speech."""
import torch
from .data import Normalizer, split_dataset, synthetic
from .diffusion import Schedule
from .ema import EMA
from .models import ConditionalMLP, ConditionalUNet


def run_smoke(seed=42, dimension=64, architecture="mlp"):
    if architecture not in ("mlp", "unet") or dimension not in (64, 128, 704):
        raise ValueError("unsupported smoke architecture or dimension")
    # Keep global RNG state scoped; fixture/partition use their own seeded RNGs.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fixture = synthetic(seed=seed, dimension=dimension, groups=10, per_group=2)
        split = split_dataset(fixture, seed=seed)
        scaler = Normalizer.fit_training(fixture, split)
        x = torch.tensor(scaler.transform([fixture.vectors[i] for i in split.train]),
                         dtype=torch.float32)
        schedule = Schedule.cosine(8)
        model = (ConditionalMLP(dimension, schedule.steps, (32, 32))
                 if architecture == "mlp" else ConditionalUNet(dimension, schedule.steps, 8))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        ema = EMA(model, 0.9)
        losses = []
        for _ in range(2):
            t = torch.randint(0, schedule.steps, (len(x),))
            noise = torch.randn_like(x)
            optimizer.zero_grad()
            loss = schedule.training_loss(model, x, t, noise)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite fixture training loss")
            loss.backward()
            optimizer.step()
            ema.update(model)
            losses.append(float(loss.detach()))
        sampling_model = ema.copy_for_sampling(model)
        ddpm = schedule.sample(sampling_model, 4, dimension, seed=seed)
        ddim = schedule.sample(sampling_model, 4, dimension, seed=seed,
                               method="ddim", sampling_steps=4)
        torch.testing.assert_close(ddim, schedule.sample(
            sampling_model, 4, dimension, seed=seed, method="ddim", sampling_steps=4
        ), rtol=0, atol=0)
        return {
            "schema": "speakerdiff.synthetic-smoke.v1", "fixture_only": True,
            "architecture": architecture, "dimension": dimension,
            "train_rows": len(split.train), "val_rows": len(split.validation),
            "test_rows": len(split.test), "parameter_count": sum(p.numel() for p in model.parameters()),
            "training_losses": losses, "ddpm_shape": list(ddpm.shape), "ddim_shape": list(ddim.shape),
            "terminal_signal": schedule.terminal_signal,
            "limitations": "Invented numeric vectors; no speech, privacy or model-quality result.",
        }
