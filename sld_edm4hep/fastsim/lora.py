"""Minimal LoRA for the Parnassus networks (no peft dependency, so it runs in a plain LCG view).

add_lora(net, rank, alpha, train_full)  wrap every nn.Linear under net.ca_blocks; freeze everything else except
                                        the parameters whose name matches the regex `train_full`
merge_lora(net)                         fold the adapters back into plain nn.Linear layers (W + alpha/r * B A),
                                        restoring the original module names, e.g. before export

Same parametrisation as peft's defaults: A ~ kaiming_uniform(a=sqrt(5)), B = 0 (the wrapped layer starts as an
exact copy of the base layer), scale alpha / rank."""
import math
import re

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.scale * self.lora_B @ self.lora_A)
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin.to(self.base.weight.device)


def _set(root: nn.Module, name: str, module: nn.Module):
    parent, _, leaf = name.rpartition(".")
    setattr(root.get_submodule(parent) if parent else root, leaf, module)


def add_lora(net: nn.Module, rank: int, alpha: float | None = None, train_full: str = r"(?!)") -> int:
    targets = [n for n, m in net.named_modules() if n.startswith("ca_blocks.") and isinstance(m, nn.Linear)]
    for n in targets:
        _set(net, n, LoRALinear(net.get_submodule(n), rank, alpha or 2 * rank))
    pat = re.compile(train_full)
    for n, p in net.named_parameters():
        p.requires_grad = ".lora_" in n or (bool(pat.search(n)) and ".base." not in n)
    return len(targets)


def merge_lora(net: nn.Module) -> int:
    names = [n for n, m in net.named_modules() if isinstance(m, LoRALinear)]
    for n in names:
        _set(net, n, net.get_submodule(n).merged())
    return len(names)
