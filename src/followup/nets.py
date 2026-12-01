"""Q-networks with prunable hidden units, plus structured pruning tools.

Two families share one width string:
- ``mlp``: hidden widths ``"64-32"`` -> Linear/ReLU stacks.
- ``cnn``: ``"C-H"`` -> Conv3x3(C) / ReLU / Flatten / Linear(H) / ReLU / Linear.

A *unit* is a hidden neuron (MLP, CNN dense layer) or a conv channel. Removing
a unit deletes its producer row/bias and its consumer columns (a conv channel
owns one column per spatial position after flattening, channel-major).
"""

from __future__ import annotations

import re

import torch
from torch import nn


def widths(arch: str) -> list[int]:
    if not isinstance(arch, str) or not re.fullmatch(r"[1-9][0-9]*(?:-[1-9][0-9]*)*", arch):
        raise ValueError(f"invalid widths: {arch!r}")
    return [int(w) for w in arch.split("-")]


def arch_of(model_widths) -> str:
    return "-".join(str(int(w)) for w in model_widths)


def build(net: dict, arch: str) -> nn.Sequential:
    kind, in_shape, n_actions = net["kind"], tuple(net["in_shape"]), net["n_actions"]
    ws = widths(arch)
    if kind == "mlp":
        layers, width = [], in_shape[0]
        for w in ws:
            layers += [nn.Linear(width, w), nn.ReLU()]
            width = w
        return nn.Sequential(*layers, nn.Linear(width, n_actions))
    if kind == "cnn":
        if len(ws) != 2:
            raise ValueError("cnn widths are 'channels-hidden'")
        c, h = ws
        channels, height, width = in_shape
        flat = c * (height - 2) * (width - 2)
        return nn.Sequential(
            nn.Conv2d(channels, c, 3), nn.ReLU(), nn.Flatten(),
            nn.Linear(flat, h), nn.ReLU(), nn.Linear(h, n_actions),
        )
    raise ValueError(f"unknown network kind: {kind}")


def param_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_arch(model: nn.Sequential) -> str:
    return arch_of(layer.out_channels if isinstance(layer, nn.Conv2d) else layer.out_features
                   for layer in model[:-1] if isinstance(layer, (nn.Linear, nn.Conv2d)))


def _weighted(model: nn.Sequential) -> list[nn.Module]:
    return [m for m in model if isinstance(m, (nn.Linear, nn.Conv2d))]


def unit_groups(model: nn.Sequential):
    """Yield (producer, consumer, columns-per-unit, activation module index)."""
    layers = _weighted(model)
    groups = []
    for producer, consumer in zip(layers, layers[1:]):
        n = producer.out_channels if isinstance(producer, nn.Conv2d) else producer.out_features
        per_unit = consumer.in_features // n
        groups.append((producer, consumer, per_unit))
    return groups


def _cols(consumer: nn.Linear, n_units: int, per_unit: int) -> torch.Tensor:
    """Consumer weight reshaped to (out, unit, per_unit)."""
    return consumer.weight.reshape(consumer.out_features, n_units, per_unit)


@torch.no_grad()
def unit_norms(model: nn.Sequential, kind: str) -> list[torch.Tensor]:
    out = []
    for producer, consumer, per in unit_groups(model):
        n = producer.weight.shape[0]
        incoming = producer.weight.reshape(n, -1)
        outgoing = _cols(consumer, n, per).permute(1, 0, 2).reshape(n, -1)
        if kind == "l1_out":
            out.append(outgoing.abs().sum(1))
        elif kind == "group":
            out.append((incoming.square().sum(1) + producer.bias.square() + outgoing.square().sum(1)).sqrt())
        else:
            raise ValueError(kind)
    return out


def group_lasso(model: nn.Sequential) -> torch.Tensor:
    """Sum over hidden units of the L2 norm of all weights touching the unit."""
    total = 0.0
    for producer, consumer, per in unit_groups(model):
        n = producer.weight.shape[0]
        incoming = producer.weight.reshape(n, -1).square().sum(1) + producer.bias.square()
        outgoing = _cols(consumer, n, per).square().sum(dim=(0, 2))
        total = total + (incoming + outgoing + 1e-12).sqrt().sum()
    return total


@torch.no_grad()
def mean_activations(model: nn.Sequential, states: torch.Tensor) -> list[torch.Tensor]:
    """Mean post-ReLU activation per unit, keeping conv spatial positions: (n, per_unit)."""
    means, x = [], states
    for module in model:
        x = module(x)
        if isinstance(module, nn.ReLU):
            flat = x.reshape(x.shape[0], x.shape[1], -1) if x.dim() > 2 else x.unsqueeze(-1)
            means.append(flat.mean(0))
    return means


def scores(model, method, *, states=None, generator=None) -> list[torch.Tensor]:
    if method in ("l1_out", "group"):
        return unit_norms(model, method)
    if method == "activation":
        return [m.sum(1) for m in mean_activations(model, states)]
    if method == "random":
        return [torch.rand(p.weight.shape[0], generator=generator) for p, _, _ in unit_groups(model)]
    raise ValueError(f"unknown ranking: {method}")


def keep_top(unit_scores: list[torch.Tensor], target: list[int]) -> list[list[int]]:
    keep = []
    for s, k in zip(unit_scores, target):
        if not 1 <= k <= s.numel():
            raise ValueError("target width must be between 1 and the current width")
        order = sorted(range(s.numel()), key=lambda i: (-float(s[i]), i))
        keep.append(sorted(order[:k]))
    return keep


@torch.no_grad()
def cut(model: nn.Sequential, net: dict, keep: list[list[int]], *, bias_states=None) -> nn.Sequential:
    """Return a dense smaller copy holding only ``keep`` units per group.

    With ``bias_states`` the mean contribution of every removed unit (measured
    on those states in the parent) is folded into its consumer's bias, so the
    consumer's mean pre-activation is unchanged by the cut.
    """
    groups = unit_groups(model)
    if len(keep) != len(groups):
        raise ValueError("one keep list per hidden group")
    means = mean_activations(model, bias_states) if bias_states is not None else None
    small = build(net, arch_of(len(k) for k in keep))
    old, new = _weighted(model), _weighted(small)
    in_keep = None  # input columns kept for the current layer
    for i, (src, dst) in enumerate(zip(old, new)):
        out_idx = keep[i] if i < len(keep) else list(range(src.weight.shape[0]))
        w = src.weight[out_idx]
        if in_keep is not None:
            w = w[:, in_keep]
        dst.weight.copy_(w)
        bias = src.bias[out_idx].clone()
        if means is not None and i > 0:
            producer, _, per = groups[i - 1]
            n = producer.weight.shape[0]
            removed = sorted(set(range(n)) - set(keep[i - 1]))
            if removed:
                cols = _cols(src, n, per)[out_idx][:, removed, :]  # (out, removed, per)
                bias += torch.einsum("orp,rp->o", cols, means[i - 1][removed])
        dst.bias.copy_(bias)
        if i < len(keep):
            producer, _, per = groups[i]
            in_keep = [u * per + p for u in keep[i] for p in range(per)]
    return small


class UnitMask:
    """Hard masks for gradual pruning: masked units are held at exactly zero."""

    def __init__(self, model: nn.Sequential):
        self.model = model
        self.alive = [torch.ones(p.weight.shape[0], dtype=torch.bool, device=p.weight.device)
                      for p, _, _ in unit_groups(model)]

    @torch.no_grad()
    def apply(self, model: nn.Sequential | None = None):
        for (producer, consumer, per), alive in zip(unit_groups(model or self.model), self.alive):
            dead = ~alive
            if not dead.any():
                continue
            producer.weight[dead] = 0
            producer.bias[dead] = 0
            n = producer.weight.shape[0]
            _cols(consumer, n, per)[:, dead, :] = 0

    @torch.no_grad()
    def prune_to(self, target: list[int]):
        """Drop the weakest alive units (outgoing L1) until each group has ``target``."""
        current = unit_norms(self.model, "l1_out")
        for g, (alive, k) in enumerate(zip(self.alive, target)):
            n_alive = int(alive.sum())
            if k >= n_alive:
                continue
            s = current[g].clone()
            s[~alive] = float("inf")
            drop = torch.argsort(s, stable=True)[: n_alive - k]
            alive[drop] = False
        self.apply()

    def keep_lists(self) -> list[list[int]]:
        return [alive.nonzero().flatten().tolist() for alive in self.alive]
