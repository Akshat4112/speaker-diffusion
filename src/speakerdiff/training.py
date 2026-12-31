"""Tiny invented-vector training with verified interruption/resume on CPU only."""
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import platform
import torch

from . import __version__
from .checkpoint import read_checkpoint, save_checkpoint
from .data import Normalizer, split_dataset, synthetic
from .diffusion import Schedule
from .ema import EMA
from .models import ConditionalMLP, ConditionalUNet


@dataclass(frozen=True)
class FixtureConfig:
    dimension: int = 64
    seed: int = 42
    architecture: str = "mlp"

    def __post_init__(self):
        if type(self.dimension) is not int or self.dimension not in (64, 128, 704) or (
            type(self.seed) is not int or not 0 <= self.seed < 2**31
        ) or self.architecture not in ("mlp", "unet"):
            raise ValueError("invalid fixture configuration")

    def as_dict(self):
        return {"dimension": self.dimension, "seed": self.seed, "architecture": self.architecture}


class FixtureTrainer:
    """Fixed-test protocol; no real corpus or checkpoint interface is exposed."""
    def __init__(self, config):
        if torch.get_default_dtype() != torch.float32 or str(torch.get_default_device()) != 'cpu':
            raise ValueError("fixture protocol requires default float32 and CPU device")
        self.config = config
        self.fixture = synthetic(dimension=config.dimension, seed=config.seed, groups=10, per_group=2)
        self.split = split_dataset(self.fixture, seed=config.seed)
        self.scaler = Normalizer.fit_training(self.fixture, self.split)
        self.x = torch.tensor(self.scaler.transform([self.fixture.vectors[i] for i in self.split.train]),
                              dtype=torch.float32)
        self.schedule = Schedule.cosine(8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.model = (ConditionalMLP(config.dimension, self.schedule.steps, (32, 32))
                          if config.architecture == "mlp" else
                          ConditionalUNet(config.dimension, self.schedule.steps, width=8))
        self.ema = EMA(self.model, 0.9)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.generator = torch.Generator(device="cpu").manual_seed(config.seed + 1)
        self.losses = []

    @staticmethod
    def _runtime():
        root = Path(__file__).parent
        files = ("__init__.py", "data.py", "models.py", "diffusion.py", "ema.py", "checkpoint.py",
                 "training.py", "cli.py")
        source = hashlib.sha256()
        for filename in files:
            source.update(filename.encode() + b":" + hashlib.sha256((root / filename).read_bytes()).digest())
        return {"source_sha256": source.hexdigest(), "torch": str(torch.__version__), "python": platform.python_version(),
                "system": platform.system(), "machine": platform.machine(),
                "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                "default_dtype": str(torch.get_default_dtype()), "default_device": str(torch.get_default_device()),
                "package": __version__}

    def train_to(self, total_steps):
        if type(total_steps) is not int or not len(self.losses) <= total_steps <= 50:
            raise ValueError("total_steps must not rewind and must be at most 50")
        self.model.train()
        for _ in range(len(self.losses), total_steps):
            t = torch.randint(0, self.schedule.steps, (len(self.x),), generator=self.generator,
                              dtype=torch.long, device='cpu')
            z = torch.randn(self.x.shape, generator=self.generator, dtype=self.x.dtype, device='cpu')
            self.optimizer.zero_grad()
            loss = self.schedule.training_loss(self.model, self.x, t, z)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite fixture training")
            loss.backward()
            self.optimizer.step()
            self.ema.update(self.model)
            self.losses.append(float(loss.detach()))
        return self.losses.copy()

    def generate(self, count=4, *, seed=42, method="ddpm", sampling_steps=None, eta=0.0):
        if not self.losses:
            raise ValueError("train at least one fixture step before generation")
        if type(count) is not int or not 1 <= count <= 32:
            raise ValueError("fixture generation count must be between 1 and 32")
        return self.schedule.sample(self.ema.copy_for_sampling(self.model), count, self.config.dimension,
                                    seed=seed, method=method, sampling_steps=sampling_steps, eta=eta)

    def state(self):
        return {"fixture_only": True, "config": self.config.as_dict(), "runtime": self._runtime(),
                "dataset_hash": self.fixture.fingerprint, "split": self.split.to_json(),
                "scaler": self.scaler.to_json(), "betas": self.schedule.betas,
                "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "ema": self.ema.state_dict(), "rng": self.generator.get_state(),
                "losses": self.losses.copy()}

    def save(self, path):
        if not self.losses:
            raise ValueError("no completed fixture training step")
        return save_checkpoint(path, self.state())

    @classmethod
    def restore(cls, path, *, expected_sha256):
        state = read_checkpoint(path, expected_sha256=expected_sha256)
        required = {"fixture_only", "config", "runtime", "dataset_hash", "split", "scaler",
                    "betas", "model", "optimizer", "ema", "rng", "losses"}
        if type(state) is not dict or set(state) != required or state["fixture_only"] is not True:
            raise ValueError("unsupported checkpoint protocol")
        if state["runtime"] != cls._runtime():
            raise ValueError("runtime differs from saved fixture training")
        if type(state["config"]) is not dict or set(state["config"]) != {"dimension", "seed", "architecture"}:
            raise ValueError("invalid fixture checkpoint config")
        trainer = cls(FixtureConfig(**state["config"]))
        if trainer.fixture.fingerprint != state["dataset_hash"] or trainer.split.to_json() != state["split"] or (
            trainer.scaler != Normalizer.from_json(state["scaler"])
        ) or not isinstance(state["betas"], torch.Tensor) or not torch.equal(
            state["betas"], trainer.schedule.betas
        ):
            raise ValueError("fixture, split, scaler or schedule differs")
        losses = state["losses"]
        if type(losses) is not list or not 1 <= len(losses) <= 50 or any(
            type(x) is not float or not math.isfinite(x) or x < 0 for x in losses
        ):
            raise ValueError("invalid fixture history")
        if type(state["model"]) is not dict or not all(isinstance(x, torch.Tensor) for x in state["model"].values()):
            raise ValueError("invalid model checkpoint state")
        if type(state["ema"]) is not dict or type(state["ema"].get("shadow")) is not dict or not all(
            isinstance(x, torch.Tensor) for x in state["ema"]["shadow"].values()
        ):
            raise ValueError("invalid EMA checkpoint state")
        EMA._validate(state["model"], trainer.model.state_dict())
        trainer.model.load_state_dict(state["model"], strict=True)
        trainer.ema.load_state_dict(state["ema"])
        if trainer.ema.decay != 0.9:
            raise ValueError("changed fixture EMA decay")
        trainer._validate_optimizer(state["optimizer"], len(losses))
        trainer.optimizer.load_state_dict(state["optimizer"])
        if not isinstance(state["rng"], torch.Tensor) or state["rng"].dtype != torch.uint8 or (
            state["rng"].shape != trainer.generator.get_state().shape
        ):
            raise ValueError("invalid fixture RNG state")
        trainer.generator.set_state(state["rng"])
        trainer.losses = losses.copy()
        return trainer

    def _validate_optimizer(self, state, steps):
        """Require complete known Adam state rather than arbitrary optimizer schema."""
        if type(state) is not dict or set(state) != {"param_groups", "state"} or (
            state["param_groups"] != self.optimizer.state_dict()["param_groups"]
        ):
            raise ValueError("optimizer configuration differs")
        mapping = state["state"]
        parameters = list(self.model.parameters())
        if type(mapping) is not dict or set(mapping) != set(range(len(parameters))):
            raise ValueError("optimizer state is incomplete")
        for idx, parameter in enumerate(parameters):
            values = mapping[idx]
            if type(values) is not dict or set(values) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("unexpected optimizer state names")
            if not isinstance(values["step"], torch.Tensor) or values["step"].shape != () or (
                values["step"].item() != steps
            ):
                raise ValueError("optimizer step mismatch")
            for key in ("exp_avg", "exp_avg_sq"):
                value = values[key]
                if not isinstance(value, torch.Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype:
                    raise ValueError("optimizer moment tensor mismatch")
            if bool((values["exp_avg_sq"] < 0).any()):
                raise ValueError("negative second moment")
