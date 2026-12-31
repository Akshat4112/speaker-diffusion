"""Reference epsilon-parameterized DDPM, fixed posterior variance, and DDIM."""
import math
import torch


class Schedule:
    def __init__(self, betas):
        if betas.ndim != 1 or len(betas) < 2 or not betas.is_floating_point() or (
            not bool(torch.isfinite(betas).all()) or not bool(((betas > 0) & (betas < 1)).all())
        ):
            raise ValueError("betas must be a finite vector in (0, 1)")
        self.betas = betas.detach().clone()
        self.alphas = 1 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)
        if not bool(((self.alpha_bar > 0) & (self.alpha_bar < 1)).all()):
            raise ValueError("schedule underflow/rounding; choose stable floating dtype")
        previous = torch.cat((torch.ones_like(self.alpha_bar[:1]), self.alpha_bar[:-1]))
        self.posterior_variance = self.betas * (1 - previous) / (1 - self.alpha_bar)

    @classmethod
    def cosine(cls, steps=100, *, dtype=torch.float64, device="cpu"):
        if type(steps) is not int or not 2 <= steps <= 10_000:
            raise ValueError("steps must be in [2, 10000]")
        times = torch.linspace(0, 1, steps + 1, dtype=dtype, device=device)
        abar = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
        abar = abar / abar[0]
        return cls((1 - abar[1:] / abar[:-1]).clamp(max=0.999))

    @property
    def steps(self):
        return len(self.betas)

    @property
    def terminal_signal(self):
        return float(self.alpha_bar[-1])

    def _values(self, values, t, x):
        if x.ndim != 2 or x.shape[1] == 0 or not x.is_floating_point() or not bool(torch.isfinite(x).all()) or (
            t.shape != (x.shape[0],) or t.dtype != torch.long or t.device != x.device
        ):
            raise ValueError("expected finite float [batch, dimension] and matching long timesteps")
        if t.numel() == 0 or bool(((t < 0) | (t >= self.steps)).any()):
            raise ValueError("time step outside schedule")
        extracted = values.to(device=x.device, dtype=x.dtype)[t, None]
        if values is self.alpha_bar or values is self.alphas or values is self.betas:
            if not bool(((extracted > 0) & (extracted < 1)).all()):
                raise ValueError("schedule rounds outside (0, 1) at model dtype")
        return extracted

    @staticmethod
    def _noise(x, noise):
        if noise.shape != x.shape or noise.dtype != x.dtype or noise.device != x.device or (
            not bool(torch.isfinite(noise).all())
        ):
            raise ValueError("noise/prediction must match input shape, dtype, device and finiteness")
        return noise

    def q_sample(self, x0, t, noise):
        abar = self._values(self.alpha_bar, t, x0)
        return abar.sqrt() * x0 + (1 - abar).sqrt() * self._noise(x0, noise)

    def training_loss(self, model, x0, t, noise):
        predicted = self._noise(x0, model(self.q_sample(x0, t, noise), t))
        return (predicted - noise).square().mean()

    def reverse_step(self, x, t, predicted_noise, noise):
        """Posterior fixed-small variance, t=0 deterministic (zero added noise)."""
        eps = self._noise(x, predicted_noise)
        z = self._noise(x, noise)
        alpha = self._values(self.alphas, t, x)
        abar = self._values(self.alpha_bar, t, x)
        beta = self._values(self.betas, t, x)
        var = self._values(self.posterior_variance, t, x)
        return (x - beta / (1 - abar).sqrt() * eps) / alpha.sqrt() + var.sqrt() * z

    def ddim_step(self, x, t, previous_t, predicted_noise, noise, eta=0.0):
        """Nonincreasing time schedule; previous_t=-1 denotes clean x0."""
        if type(t) is not int or type(previous_t) is not int or not -1 <= previous_t < t < self.steps:
            raise ValueError("invalid DDIM time transition")
        if not math.isfinite(eta) or not 0 <= eta <= 1:
            raise ValueError("eta must be in [0,1]")
        batch_t = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        abar = self._values(self.alpha_bar, batch_t, x)
        eps = self._noise(x, predicted_noise)
        z = self._noise(x, noise)
        previous = torch.ones_like(abar) if previous_t == -1 else self._values(
            self.alpha_bar, torch.full_like(batch_t, previous_t), x
        )
        x0 = (x - (1 - abar).sqrt() * eps) / abar.sqrt()
        sigma2 = eta ** 2 * (1 - previous) / (1 - abar) * (1 - abar / previous)
        direction = (1 - previous - sigma2).clamp(min=0).sqrt() * eps
        return previous.sqrt() * x0 + direction + sigma2.clamp(min=0).sqrt() * z

    @torch.no_grad()
    def sample(self, model, count, dimension, *, seed=42, method="ddpm", sampling_steps=None, eta=0.0):
        if type(count) is not int or type(dimension) is not int or count < 1 or dimension < 1:
            raise ValueError("positive count and dimension required")
        p = next(model.parameters())
        if self.terminal_signal > 0.01:
            raise ValueError("terminal signal too high for standard Gaussian initialization")
        if method not in ("ddpm", "ddim") or type(seed) is not int:
            raise ValueError("invalid sampling method or seed")
        if method == "ddpm":
            if sampling_steps is not None and sampling_steps != self.steps or eta != 0:
                raise ValueError("DDPM requires every training step and fixed posterior variance")
            indices = list(range(self.steps - 1, -1, -1))
        else:
            steps = self.steps if sampling_steps is None else sampling_steps
            if type(steps) is not int or not 2 <= steps <= self.steps or not 0 <= eta <= 1:
                raise ValueError("invalid DDIM steps or eta")
            indices = [round(i * (self.steps - 1) / (steps - 1)) for i in reversed(range(steps))]
        rng = torch.Generator(device=p.device).manual_seed(seed)
        x = torch.randn((count, dimension), dtype=p.dtype, device=p.device, generator=rng)
        was_training = model.training
        model.eval()
        try:
            for index, t in enumerate(indices):
                current_t = torch.full((count,), t, dtype=torch.long, device=p.device)
                predicted = model(x, current_t)
                z = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=rng)
                if method == "ddpm":
                    x = self.reverse_step(x, current_t, predicted, z)
                else:
                    previous_t = indices[index + 1] if index + 1 < len(indices) else -1
                    x = self.ddim_step(x, t, previous_t, predicted, z, eta)
            if not bool(torch.isfinite(x).all()):
                raise ValueError("sampler produced nonfinite embeddings")
            return x
        finally:
            model.train(was_training)
