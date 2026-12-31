"""Timestep-conditioned epsilon estimators for numeric embeddings."""
import torch
from torch import nn
from torch.nn import functional as F


class ConditionalLinear(nn.Module):
    """Preserves the original multiplicative timestep embedding design."""
    def __init__(self, num_in, num_out, steps):
        super().__init__()
        self.lin = nn.Linear(num_in, num_out)
        self.embed = nn.Embedding(steps, num_out)
        nn.init.uniform_(self.embed.weight)

    def forward(self, x, t):
        return self.lin(x) * self.embed(t)


class ConditionalMLP(nn.Module):
    def __init__(self, dimension, steps, widths=(128, 264, 128, 100)):
        super().__init__()
        if dimension < 1 or steps < 2 or not widths or min(widths) < 1:
            raise ValueError("invalid MLP configuration")
        self.dimension, self.steps = dimension, steps
        self.layers = nn.ModuleList(ConditionalLinear(a, b, steps) for a, b in
                                    zip((dimension, *widths[:-1]), widths))
        self.output = nn.Linear(widths[-1], dimension)

    def forward(self, x, t):
        if x.ndim != 2 or x.shape[1] != self.dimension or t.shape != (x.shape[0],) or (
            t.dtype != torch.long or t.device != x.device
        ):
            raise ValueError("expected [batch, embedding_dim] and int64 batch timesteps")
        for layer in self.layers:
            x = F.softplus(layer(x, t))
        return self.output(x)


class ConditionalUNet(nn.Module):
    """Small 1-D U-Net with exact original-length output, including odd lengths.

    Embedding dimensions are not time samples. This is an architectural baseline,
    not evidence that local adjacency in embedding space is meaningful.
    """
    def __init__(self, dimension, steps, width=16):
        super().__init__()
        if dimension < 1 or steps < 2 or width < 2:
            raise ValueError("invalid U-Net configuration")
        self.dimension, self.steps = dimension, steps
        self.in_conv = nn.Conv1d(1, width, 3, padding=1)
        self.t0 = nn.Embedding(steps, width)
        self.down = nn.Conv1d(width, width * 2, 3, stride=2, padding=1)
        self.t1 = nn.Embedding(steps, width * 2)
        self.middle = nn.Conv1d(width * 2, width * 2, 3, padding=1)
        self.up = nn.Conv1d(width * 3, width, 3, padding=1)
        self.t2 = nn.Embedding(steps, width)
        self.output = nn.Conv1d(width, 1, 3, padding=1)

    def forward(self, x, t):
        if x.ndim != 2 or x.shape[1] != self.dimension or t.shape != (x.shape[0],) or (
            t.device != x.device or t.dtype != torch.long
        ):
            raise ValueError("expected [batch, embedding_dim] and int64 batch timesteps")
        skip = F.silu(self.in_conv(x[:, None]) + self.t0(t)[:, :, None])
        low = F.silu(self.down(skip) + self.t1(t)[:, :, None])
        low = F.silu(self.middle(low))
        up = F.interpolate(low, size=self.dimension, mode="nearest")
        combined = F.silu(self.up(torch.cat((skip, up), dim=1)) + self.t2(t)[:, :, None])
        return self.output(combined).squeeze(1)
