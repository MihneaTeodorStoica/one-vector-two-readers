"""Query-independent composition of frozen, ordered document vectors.

``model(x, counts, mask)`` accepts floating ``x[B, N, D]``, positive token
``counts[B, N]`` (integer or floating), and boolean ``mask[B, N]``. Native
leaves are normally unit vectors; nonunit finite vectors are also accepted.
Padding, including nonfinite padding, is ignored. Each nonempty row returns
one unit vector ``[B, D]`` in the input floating dtype. An exactly zero
resultant returns zero, without inventing a direction. Empty rows are errors;
singletons are normalized without applying learned parameters.

Weighted/mean/first/last are flat controls. ``normalized_tree`` recursively
normalizes token-weighted parents: counts alone do NOT make it associative.
``exact_tree`` instead retains direction AND additive magnitude, plus count
metadata, until returning only the root direction. Its merges never multiply
magnitude by count again. Exactness is algebraic, subject to floating-point
roundoff and representable weighted masses, not bitwise tree invariance.

Learned composers expose only normalized child vectors and their counts at
each merge, with full gradients through generated parents. ``recursive=False``
uses precisely the same network once on the flat sequence. No model, query
head, inherited checkpoint, or random seed is loaded here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TypeAlias

import torch
from torch import Tensor, nn


Tree: TypeAlias = int | list["Tree"] | tuple["Tree", ...]


def _direction_and_length(x: Tensor) -> tuple[Tensor, Tensor]:
    # Scaling avoids both norm underflow and norm overflow for finite vectors.
    scale = x.abs().amax(dim=-1, keepdim=True)
    scaled = x / torch.where(scale == 0, torch.ones_like(scale), scale)
    length = torch.linalg.vector_norm(scaled, dim=-1, keepdim=True)
    direction = scaled / torch.where(length == 0, torch.ones_like(length), length)
    return direction, (scale * length).squeeze(-1)


def unit_vector(x: Tensor) -> Tensor:
    """Normalize floating ``x[..., D]``; exact zero maps to zero, without epsilon.

    Inputs must be finite and have a nonempty last axis. The zero branch has a
    finite autograd extension; it does not claim a derivative of the undefined
    mathematical direction at zero.
    """
    return _direction_and_length(x)[0]


def _prepare_inputs(
    x: Tensor, counts: Tensor, mask: Tensor, dim: int
) -> tuple[Tensor, Tensor, Tensor]:
    if x.ndim != 3 or x.shape[-1] != dim:
        raise ValueError(f"x must have shape [B, N, {dim}]")
    if counts.shape != x.shape[:2] or mask.shape != x.shape[:2]:
        raise ValueError("counts and mask must have shape [B, N]")
    if not x.is_floating_point():
        raise TypeError("x must be floating point")
    if mask.dtype != torch.bool:
        raise TypeError("mask must be boolean")
    if counts.dtype == torch.bool or counts.is_complex():
        raise TypeError("counts must be real integer or floating values")
    if counts.device != x.device or mask.device != x.device:
        raise ValueError("x, counts, and mask must be on the same device")
    if x.shape[0] == 0 or x.shape[1] == 0 or not bool(mask.any(dim=1).all()):
        raise ValueError("empty batches or document rows are not supported")

    # Sanitize BEFORE arithmetic: multiplication by a zero mask does not remove
    # NaN/Inf, and log(0) on padding can poison otherwise masked gradients.
    x = x.masked_fill(~mask.unsqueeze(-1), 0)
    counts = counts.masked_fill(~mask, 0).to(dtype=x.dtype)
    if not bool(torch.isfinite(x).all()):
        raise ValueError("valid vectors must be finite")
    if not bool(torch.isfinite(counts).all()) or bool(((counts <= 0) & mask).any()):
        raise ValueError("valid token counts must be finite and positive")

    # Compact arbitrary masks while retaining relative leaf order. Padding
    # placement must not change which leaves share a recursive parent.
    order = mask.to(torch.int64).argsort(dim=1, descending=True, stable=True)
    width = int(mask.sum(dim=1).max())
    order = order[:, :width]
    x = x.gather(1, order.unsqueeze(-1).expand(-1, -1, dim))
    return x, counts.gather(1, order), mask.gather(1, order)


def _weighted_mean(x: Tensor, counts: Tensor) -> Tensor:
    # Rescale counts before summing, to avoid overflowing their denominator.
    scale = counts.amax(dim=-1, keepdim=True)
    weights = counts / torch.where(scale == 0, torch.ones_like(scale), scale)
    total = weights.sum(dim=-1, keepdim=True)
    weights = weights / torch.where(total == 0, torch.ones_like(total), total)
    return (x * weights.unsqueeze(-1)).sum(dim=-2)


def _group(x: Tensor, arity: int) -> Tensor:
    """Group axis 1, zero-padding it to an integer number of parents."""
    batch, length = x.shape[:2]
    padding = (-length) % arity
    if padding:
        zeros = x.new_zeros((batch, padding, *x.shape[2:]))
        x = torch.cat((x, zeros), dim=1)
    return x.reshape(batch, -1, arity, *x.shape[2:])


@dataclass(frozen=True)
class AdditiveState:
    """Exact weighted-sum control, not a learned composer's hidden side channel.

    ``direction[..., D]`` is unit or zero; ``magnitude[...]`` is the norm of
    the weighted sum; ``count[...]`` is separate token-count metadata. All are
    floating tensors on one device. A zero sum has zero direction AND magnitude,
    even when count is positive. Only ``direction`` is emitted for retrieval.
    """

    direction: Tensor
    magnitude: Tensor
    count: Tensor

    @property
    def mass(self) -> Tensor:
        """Reconstruct weighted mass ``[..., D]``; do not multiply by count."""
        return self.direction * self.magnitude.unsqueeze(-1)


def _state_from_mass(mass: Tensor, count: Tensor) -> AdditiveState:
    direction, magnitude = _direction_and_length(mass)
    return AdditiveState(direction, magnitude, count)


def _leaf_state(x: Tensor, counts: Tensor) -> AdditiveState:
    direction, length = _direction_and_length(x)
    return AdditiveState(direction, length * counts, counts)


def merge_additive_states(states: Sequence[AdditiveState]) -> AdditiveState:
    """Merge nonempty, equally shaped states without double-weighting counts.

    This is additive in real arithmetic. Reconstructing direction times
    magnitude, like any floating-point tree sum, introduces roundoff.
    """
    if not states:
        raise ValueError("cannot merge an empty sequence of additive states")
    mass = torch.stack([state.mass for state in states]).sum(dim=0)
    count = torch.stack([state.count for state in states]).sum(dim=0)
    return _state_from_mass(mass, count)


class Composer(nn.Module):
    """Common ordered-vector API; subclasses implement one merge operation."""

    def __init__(self, dim: int, arity: int, recursive: bool) -> None:
        super().__init__()
        if dim < 1 or arity < 2:
            raise ValueError("dim must be positive and arity must be at least two")
        self.dim = dim
        self.arity = arity
        self.recursive = recursive

    def _merge(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        raise NotImplementedError

    def _node(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        merged = unit_vector(self._merge(x, counts, mask))
        length = mask.sum(dim=-1)
        first_index = mask.to(torch.int64).argmax(dim=-1)
        first = x.gather(1, first_index[:, None, None].expand(-1, 1, self.dim))[:, 0]
        merged = torch.where((length == 1).unsqueeze(-1), unit_vector(first), merged)
        return merged.masked_fill((length == 0).unsqueeze(-1), 0)

    def forward(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        """Compose ``[B,N,D]`` leaves with ``[B,N]`` counts and boolean mask."""
        x, counts, mask = _prepare_inputs(x, counts, mask, self.dim)
        if not self.recursive:
            return self._node(x, counts, mask)
        while x.shape[1] > 1:
            grouped_x = _group(x, self.arity)
            grouped_counts = _group(counts, self.arity)
            grouped_mask = _group(mask, self.arity)
            batch, parents = grouped_counts.shape[:2]
            x = self._node(
                grouped_x.reshape(-1, self.arity, self.dim),
                grouped_counts.reshape(-1, self.arity),
                grouped_mask.reshape(-1, self.arity),
            ).reshape(batch, parents, self.dim)
            counts = grouped_counts.sum(dim=-1)
            mask = grouped_mask.any(dim=-1)
        return unit_vector(x[:, 0])


class PoolingComposer(Composer):
    """Flat pooling controls, or the deliberately nonassociative unit tree."""

    def __init__(self, kind: str, dim: int, arity: int, recursive: bool) -> None:
        super().__init__(dim, arity, recursive and kind == "normalized_tree")
        self.kind = kind

    def _merge(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        if self.kind in {"weighted", "normalized_tree"}:
            return _weighted_mean(x, counts)
        if self.kind == "mean":
            denominator = mask.sum(dim=-1, keepdim=True).clamp_min(1)
            return x.sum(dim=-2) / denominator
        if self.kind == "first":
            return x[:, 0]
        if self.kind == "last":
            index = (mask.sum(dim=-1) - 1).clamp_min(0)
            return x.gather(1, index[:, None, None].expand(-1, 1, self.dim))[:, 0]
        raise ValueError(f"unknown pooling kind: {self.kind}")


def _small_output(linear: nn.Linear) -> None:
    # A small, nonzero fresh correction retains gradients on the first step.
    nn.init.normal_(linear.weight, std=1e-3)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


class ResidualComposer(Composer):
    """Small freshly initialized MLP correction to token-weighted pooling."""

    def __init__(self, dim: int, hidden: int, arity: int, recursive: bool) -> None:
        super().__init__(dim, arity, recursive)
        self.correction = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        _small_output(self.correction[-1])

    def _merge(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        pooled = _weighted_mean(x, counts)
        return pooled + self.correction(pooled)


class AttentionComposer(Composer):
    """Permutation-invariant learned attention with token counts as a prior."""

    def __init__(self, dim: int, hidden: int, arity: int, recursive: bool) -> None:
        super().__init__(dim, arity, recursive)
        self.score = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))
        _small_output(self.score[-1])

    def _merge(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        safe_counts = torch.where(mask, counts, torch.ones_like(counts))
        logits = self.score(x).squeeze(-1) + safe_counts.log()
        logits = logits.masked_fill(~mask, -torch.inf)
        maximum = logits.amax(dim=-1, keepdim=True)
        maximum = torch.where(mask.any(dim=-1, keepdim=True), maximum, torch.zeros_like(maximum))
        weights = (logits - maximum).exp()
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / torch.where(total == 0, torch.ones_like(total), total)
        return (x * weights.unsqueeze(-1)).sum(dim=-2)


class TransformerComposer(Composer):
    """Ordered, bidirectional two-layer/four-head END-summary Transformer.

    Children are projected to ``hidden`` (128 by default), receive sinusoidal
    positions, and are followed by an END summary with its actual unpadded
    position. Padding is excluded as an attention key in both layers. The
    projected END state makes a small residual correction to weighted pooling.
    Dropout is zero; neither layer is cloned from the other's initialization.
    """

    def __init__(self, dim: int, hidden: int, arity: int, recursive: bool) -> None:
        super().__init__(dim, arity, recursive)
        if hidden % 4:
            raise ValueError("transformer hidden dimension must be divisible by four")
        self.hidden = hidden
        self.input_projection = nn.Linear(dim, hidden)
        self.end = nn.Parameter(torch.empty(hidden))
        nn.init.normal_(self.end, std=0.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=4,
                dim_feedforward=4 * hidden,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        )
        self.output_norm = nn.LayerNorm(hidden)
        self.output_projection = nn.Linear(hidden, dim)
        _small_output(self.output_projection)

    def _positions(self, length: int, x: Tensor) -> Tensor:
        position = torch.arange(length, dtype=x.dtype, device=x.device).unsqueeze(-1)
        frequency = torch.exp(
            torch.arange(0, self.hidden, 2, dtype=x.dtype, device=x.device)
            * (-math.log(10000.0) / self.hidden)
        )
        angles = position * frequency
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)

    def _merge(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        batch, length = mask.shape
        positions = self._positions(length + 1, x)
        child_position = (mask.cumsum(dim=1) - 1).clamp_min(0)
        children = self.input_projection(x) + positions[child_position]
        summary = self.end.unsqueeze(0) + positions[mask.sum(dim=1)]
        sequence = torch.cat((children, summary.unsqueeze(1)), dim=1)
        padding = torch.cat((~mask, mask.new_zeros((batch, 1))), dim=1)
        for layer in self.layers:
            sequence = layer(sequence, src_key_padding_mask=padding, is_causal=False)
        correction = self.output_projection(self.output_norm(sequence[:, -1]))
        return _weighted_mean(x, counts) + correction


class ExactTreeComposer(Composer):
    """Additive direction+magnitude control; count is never applied twice."""

    def forward(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        x, counts, mask = _prepare_inputs(x, counts, mask, self.dim)
        singleton = mask.sum(dim=-1) == 1
        singleton_direction = unit_vector(x[:, 0])
        if not self.recursive:
            root = unit_vector((x * counts.unsqueeze(-1)).sum(dim=-2))
        else:
            state = _leaf_state(x, counts)
            while state.count.shape[1] > 1:
                direction = _group(state.direction, self.arity)
                magnitude = _group(state.magnitude, self.arity)
                count = _group(state.count, self.arity)
                state = _state_from_mass(
                    (direction * magnitude.unsqueeze(-1)).sum(dim=-2),
                    count.sum(dim=-1),
                )
            root = state.direction[:, 0]
        return torch.where(singleton.unsqueeze(-1), singleton_direction, root)


def _check_tree(tree: Tree, leaves: int) -> None:
    indices: list[int] = []

    def visit(node: Tree) -> None:
        if isinstance(node, int) and not isinstance(node, bool):
            indices.append(node)
        elif isinstance(node, (list, tuple)) and node:
            for child in node:
                visit(child)
        else:
            raise ValueError("a tree contains leaf indices or nonempty lists/tuples")

    visit(tree)
    if sorted(indices) != list(range(leaves)):
        raise ValueError("a tree must contain every leaf index exactly once")


def _tree_inputs(x: Tensor, counts: Tensor, tree: Tree) -> tuple[Tensor, Tensor]:
    if x.ndim != 2 or counts.shape != x.shape[:1]:
        raise ValueError("tree utilities require x[N,D] and counts[N]")
    if x.shape[-1] < 1:
        raise ValueError("vector dimension must be positive")
    mask = torch.ones_like(counts, dtype=torch.bool)
    x_batch, counts_batch, _ = _prepare_inputs(x.unsqueeze(0), counts.unsqueeze(0), mask.unsqueeze(0), x.shape[-1])
    _check_tree(tree, x.shape[0])
    return x_batch[0], counts_batch[0]


def exact_tree_state(x: Tensor, counts: Tensor, tree: Tree) -> AdditiveState:
    """Return an additive state for an arbitrary unbalanced ordered tree.

    ``x[N,D]`` and positive ``counts[N]`` contain all leaves. Nested nonempty
    lists/tuples specify child order and may include unary nodes; integer leaves
    must use each index exactly once. Fanout need not match a model's default.
    Unlike normalized token-count pooling, tree shape cannot change the sum in
    real arithmetic. Autograd is retained throughout.
    """
    x, counts = _tree_inputs(x, counts, tree)

    def visit(node: Tree) -> AdditiveState:
        if isinstance(node, int):
            return _leaf_state(x[node], counts[node])
        return merge_additive_states([visit(child) for child in node])

    return visit(tree)


def compose_tree(model: Composer, x: Tensor, counts: Tensor, tree: Tree) -> Tensor:
    """Apply a model's node rule to an explicit tree; return ``[D]`` direction.

    Inputs and tree format are the same as :func:`exact_tree_state`. This
    explicitly supplied topology overrides ``model.recursive`` and can therefore
    expose nonassociativity even for a normally flat weighted control. Learned
    nodes see only their immediate normalized child vectors and total counts.
    """
    if not isinstance(model, Composer):
        raise TypeError("model must be built by build_model or subclass Composer")
    if x.ndim != 2 or x.shape[-1] != model.dim:
        raise ValueError(f"x must have shape [N, {model.dim}]")
    if isinstance(model, ExactTreeComposer):
        state = exact_tree_state(x, counts, tree)
        return unit_vector(x[0]) if x.shape[0] == 1 else state.direction
    x, counts = _tree_inputs(x, counts, tree)

    def visit(node: Tree) -> tuple[Tensor, Tensor]:
        if isinstance(node, int):
            return x[node], counts[node]
        children = [visit(child) for child in node]
        vectors = torch.stack([child[0] for child in children]).unsqueeze(0)
        child_counts = torch.stack([child[1] for child in children]).unsqueeze(0)
        mask = torch.ones_like(child_counts, dtype=torch.bool)
        return model._node(vectors, child_counts, mask)[0], child_counts.sum()

    return unit_vector(visit(tree)[0])


def parameter_count(model: nn.Module, trainable_only: bool = True) -> int:
    """Return the actual instantiated parameter size, with no performance claim."""
    return sum(parameter.numel() for parameter in model.parameters() if not trainable_only or parameter.requires_grad)


def build_model(
    kind: str, dim: int = 768, hidden: int = 128, arity: int = 4, recursive: bool = True
) -> nn.Module:
    """Freshly initialize a composer; never reseed or inherit parameter states.

    Kinds: weighted, mean, first, last, residual, transformer, attention,
    normalized_tree, exact_tree. The first four are always flat baselines;
    ``recursive`` controls the learned networks and both explicit tree controls.
    All learned kinds use ``hidden``; the Transformer requires a multiple of four.
    Use :func:`parameter_count` to report sizes for the selected configuration.
    """
    if hidden < 1:
        raise ValueError("hidden must be positive")
    if kind in {"weighted", "mean", "first", "last", "normalized_tree"}:
        return PoolingComposer(kind, dim, arity, recursive)
    if kind == "exact_tree":
        return ExactTreeComposer(dim, arity, recursive)
    constructors = {
        "residual": ResidualComposer,
        "attention": AttentionComposer,
        "transformer": TransformerComposer,
    }
    if kind not in constructors:
        raise ValueError(f"unknown composer kind: {kind}")
    return constructors[kind](dim, hidden, arity, recursive)
