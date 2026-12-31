"""EMA of floating model state, with copy-only sampling and validated state."""
from copy import deepcopy
import math
import torch


class EMA:
    def __init__(self, model, decay=0.999):
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("decay must be in [0,1)")
        self.decay = float(decay)
        self.shadow = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}

    @staticmethod
    def _validate(state, reference):
        if state.keys() != reference.keys() or any(
            x.shape != reference[name].shape or x.dtype != reference[name].dtype
            or x.device != reference[name].device for name, x in state.items()
        ):
            raise ValueError("EMA state names, shapes, dtypes and devices must match")

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()
        self._validate(state, self.shadow)
        for name, tensor in state.items():
            if tensor.is_floating_point():
                self.shadow[name].mul_(self.decay).add_(tensor.detach(), alpha=1 - self.decay)
            else:
                self.shadow[name].copy_(tensor)

    def copy_for_sampling(self, model):
        self._validate(model.state_dict(), self.shadow)
        copied = deepcopy(model)
        copied.load_state_dict(self.shadow, strict=True)
        copied.eval()
        return copied

    def state_dict(self):
        return {"decay": self.decay, "shadow": {k: v.detach().clone() for k, v in self.shadow.items()}}

    def load_state_dict(self, state):
        if set(state) != {"decay", "shadow"} or type(state["decay"]) not in (float, int) or (
            not math.isfinite(state["decay"]) or not 0 <= state["decay"] < 1
        ):
            raise ValueError("invalid EMA state")
        self._validate(state["shadow"], self.shadow)
        self.shadow = {k: v.detach().clone() for k, v in state["shadow"].items()}
        self.decay = float(state["decay"])
