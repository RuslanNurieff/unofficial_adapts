from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn as nn


# initializers for the LoRA matrices A and B
LORA_INITS = {
    "kaiming_uniform": lambda w: nn.init.kaiming_uniform_(w, a=math.sqrt(5)),
    "kaiming_uniform_sqrt2": lambda w: nn.init.kaiming_uniform_(w, a=math.sqrt(2)),
    "kaiming_normal": lambda w: nn.init.kaiming_normal_(w),
    "xavier_uniform": lambda w: nn.init.xavier_uniform_(w),
    "normal": lambda w: nn.init.normal_(w, std=0.02),
    "orthogonal": lambda w: nn.init.orthogonal_(w),
}


@torch.no_grad()
def init_lora_weight(weight: torch.Tensor, init: str, std: float | None = None):
    """Fill `weight` with the named initializer. With `std`, rescale the result to
    that standard deviation, keeping only the shape of the distribution."""
    if init not in LORA_INITS:
        raise ValueError(f"unknown LoRA init {init!r}, options: {list(LORA_INITS)}")
    LORA_INITS[init](weight)
    if std is not None:
        weight.mul_(std / weight.std())


class LoraLayer(nn.Module):
    """Frozen linear layer plus a low-rank residual that can be switched off."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 8,
        alpha: float = 16,
        init_a: str = "kaiming_uniform",
        init_b: str = "normal",
        init_b_std: float | None = None,
    ):
        super().__init__()
        self.base = base
        in_features = self.base.in_features
        out_features = self.base.out_features
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.empty(out_features, rank))
        init_lora_weight(self.A, init_a)
        init_lora_weight(self.B, init_b, init_b_std)
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + (x @ self.A.T @ self.B.T) * self.scale

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale


def add_lora(
    module: nn.Module, targets=("proj", "qkv"), r: int = 8, alpha: float = 16, **init
):
    """Wrap every nn.Linear named in `targets`; `init` goes to LoraLayer."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoraLayer(child, r, alpha, **init))
        elif not isinstance(child, LoraLayer):
            add_lora(child, targets, r, alpha, **init)


def lora_layers(module: nn.Module):
    return [m for m in module.modules() if isinstance(m, LoraLayer)]


@contextmanager
def lora_mode(module: nn.Module, enabled: bool):
    """Temporarily enable or disable every LoRA residual under `module`."""
    layers = lora_layers(module)
    previous = [layer.enabled for layer in layers]
    for layer in layers:
        layer.enabled = enabled
    try:
        yield
    finally:
        for layer, was_enabled in zip(layers, previous):
            layer.enabled = was_enabled


def set_lora_trainable(module: nn.Module, trainable: bool) -> None:
    for layer in lora_layers(module):
        layer.A.requires_grad_(trainable)
        layer.B.requires_grad_(trainable)


def lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value
        for key, value in module.state_dict().items()
        if key.endswith(".A") or key.endswith(".B")
    }


def load_lora_state_dict(module: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = module.load_state_dict(state, strict=False)
    unexpected_lora = [k for k in unexpected if k.endswith(".A") or k.endswith(".B")]
    missing_lora = [k for k in missing if k.endswith(".A") or k.endswith(".B")]
    if unexpected_lora or missing_lora:
        raise RuntimeError(
            "LoRA checkpoint mismatch: "
            f"missing {missing_lora}, unexpected {unexpected_lora}"
        )
