from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn as nn


class LoraLayer(nn.Module):
    """Frozen linear layer plus a low-rank residual that can be switched off."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        in_features = self.base.in_features
        out_features = self.base.out_features
        self.A = nn.Parameter(torch.empty(rank, in_features))
        self.B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.normal_(self.B, std=0.02)
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        return y + (x @ self.A.T @ self.B.T) * self.scale

    def delta(self) -> torch.Tensor:
        return (self.B @ self.A) * self.scale


def add_lora(module: nn.Module, targets=("proj", "qkv"), r: int = 8, alpha: int = 16):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoraLayer(child, r, alpha))
        else:
            add_lora(child, targets, r, alpha)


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
