from __future__ import annotations

from collections.abc import Mapping
import torch
import torch.nn as nn
import math
import torch.nn as nn  ## noqa

class LoraLayer(nn.Module):
  def __init__(self, base, rank=8, alpha=16):
    super().__init__()
    self.base = base
    in_features = self.base.in_features
    out_features = self.base.out_features
    self.A = nn.Parameter(torch.empty(rank, in_features))   # [8, 96]
    self.B = nn.Parameter(torch.zeros(out_features, rank))  # [192, 8]
    nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
    self.scale = alpha / rank

  def forward(self, x):
    return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

  def delta(self):
    return (self.B @ self.A) * self.scale

def add_lora(module, targets=("proj", "qkv"), r=8, alpha=16):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoraLayer(child, r, alpha))
        else:
            add_lora(child, targets, r, alpha)
