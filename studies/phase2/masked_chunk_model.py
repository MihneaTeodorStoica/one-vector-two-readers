"""Flat masked chunk-vector reconstruction with an explicit retrieval readout.

``compose`` and ``composer.forward`` use every real chunk and never inherit
Composer's singleton shortcut. Pretraining replaces hidden vectors *before*
ModernComposer's input projection; hidden vectors are available only as detached
FP32 reconstruction targets. END/root decoding sees a unit root and deterministic
semantic-position features, not per-chunk states. ``objective='positions'`` is a
separate contextual-state control, not a root-bottleneck pretraining claim.

Readout/objective/architecture belong to the caller's explicit configuration,
not to state-dict inference. All arms construct the same parameters in the same
order, without setting a seed. The pooled control skips the Transformer and
freezes its unused parameters and the unused mask vector. Its decoder is still
trainable and identically initialized to the other arms' decoder. No training,
selection, retrieval-quality, or scientific-execution claim is made here.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from onevector.models import _weighted_mean, unit_vector

if __package__:
    from .modern_composer import ModernComposer
else:
    from modern_composer import ModernComposer


def _unit_fp32(value: Tensor) -> Tensor:
    """Scale-safe FP32 unit direction; an exact zero remains zero."""
    with torch.autocast(device_type=value.device.type, enabled=False):
        return unit_vector(value.float())


def _validate_inputs(
    leaves: Tensor, counts: Tensor, valid: Tensor, dim: int,
) -> tuple[Tensor, Tensor]:
    """Sanitize padding before arithmetic; retain the caller's original layout."""
    if leaves.ndim != 3 or leaves.shape[-1] != dim:
        raise ValueError(f"leaves must have shape [B, N, {dim}]")
    if counts.shape != leaves.shape[:2] or valid.shape != leaves.shape[:2]:
        raise ValueError("counts and valid must have shape [B, N]")
    if not leaves.is_floating_point():
        raise TypeError("leaves must be floating point")
    if valid.dtype != torch.bool:
        raise TypeError("valid must be boolean")
    if counts.dtype == torch.bool or counts.is_complex():
        raise TypeError("counts must be real integer or floating values")
    if counts.device != leaves.device or valid.device != leaves.device:
        raise ValueError("leaves, counts, and valid must be on the same device")
    if leaves.shape[0] == 0 or leaves.shape[1] == 0 or not bool(valid.any(dim=1).all()):
        raise ValueError("empty batches or document rows are not supported")

    clean_leaves = leaves.masked_fill(~valid.unsqueeze(-1), 0).float()
    clean_counts = counts.masked_fill(~valid, 0)
    if not bool(torch.isfinite(clean_leaves).all()):
        raise ValueError("real chunk vectors must be finite and representable in FP32")
    if not bool(torch.isfinite(clean_counts).all()) or bool(((clean_counts <= 0) & valid).any()):
        raise ValueError("real token counts must be finite and positive")
    return clean_leaves, clean_counts


def _compact(
    leaves: Tensor, counts: Tensor, valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Match Composer's stable valid-order compaction, retaining its inverse map."""
    order = valid.to(torch.int64).argsort(dim=1, descending=True, stable=True)
    width = int(valid.sum(dim=1).max())
    order = order[:, :width]
    return (
        leaves.gather(1, order.unsqueeze(-1).expand(-1, -1, leaves.shape[-1])),
        counts.gather(1, order),
        valid.gather(1, order),
        order,
    )


def _visible_pool(leaves: Tensor, counts: Tensor, visible: Tensor) -> Tensor:
    """The same FP32, visible-only weighted baseline for residual and pooled."""
    with torch.autocast(device_type=leaves.device.type, enabled=False):
        values = leaves.float().masked_fill(~visible.unsqueeze(-1), 0)
        weights = counts.masked_fill(~visible, 0)
        # Finite FP64 counts need not be representable as absolute FP32 counts;
        # only their relative weights enter the weighted mean.
        if weights.dtype == torch.float64:
            weights = weights / weights.amax(dim=-1, keepdim=True)
        return _weighted_mean(values, weights.float())


class _MaskedReadoutComposer(ModernComposer):
    """Inference-only exported module; no decoder, learned mask, or bypass.

    ``_compose_prepared`` is the outer model's masked-pretraining entry point.
    Its inputs must already be sanitized, stably compacted, and mask-substituted.
    ``visible`` controls pooling only, NOT attention: mask tokens remain real
    sequence positions. ``contextual=True`` obtains chunk states and END in a
    single Transformer pass and a single shared output projection.
    """

    def __init__(self, dim: int, architecture: dict, readout: str) -> None:
        super().__init__(
            dim=dim, arity=2, recursive=False, zero_init_output=False,
            **architecture,
        )
        self.readout = readout

    def _compose_prepared(
        self, leaves: Tensor, counts: Tensor, valid: Tensor, *,
        visible: Tensor, contextual: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        if self.readout == "pooled":
            if contextual:
                raise ValueError("pooled readout has no contextual-state objective")
            return _unit_fp32(_visible_pool(leaves, counts, visible)), None

        # ModernComposer owns END placement, semantic positions, attention-mask
        # conventions, local/global layers, and internal residual connections.
        sequence, positions, sequence_valid, lengths = self._sequence(
            leaves.to(dtype=self.input_projection.weight.dtype), valid,
        )
        global_allowed, local_allowed = self._attention_masks(positions, sequence_valid)
        for layer in self.layers:
            allowed = global_allowed if layer.is_global else local_allowed
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                sequence = checkpoint(
                    layer, sequence, positions, allowed,
                    use_reentrant=False, preserve_rng_state=True,
                )
            else:
                sequence = layer(sequence, positions, allowed)

        states = None
        if contextual:
            projected = self.output_projection(self.output_norm(sequence))
            summary = projected.gather(
                1, lengths[:, None, None].expand(-1, 1, self.dim),
            )[:, 0]
            states = _unit_fp32(projected[:, :leaves.shape[1]])
            states = states.masked_fill(~valid.unsqueeze(-1), 0)
        else:
            summary = sequence.gather(
                1, lengths[:, None, None].expand(-1, 1, self.hidden),
            )[:, 0]
            summary = self.output_projection(self.output_norm(summary))

        with torch.autocast(device_type=leaves.device.type, enabled=False):
            root = summary.float()
            if self.readout == "residual":
                root = root + _visible_pool(leaves, counts, visible)
            return _unit_fp32(root), states

    def forward(self, leaves: Tensor, counts: Tensor, valid: Tensor) -> Tensor:
        clean_leaves, clean_counts = _validate_inputs(leaves, counts, valid, self.dim)
        clean_leaves, clean_counts, compact_valid, _ = _compact(clean_leaves, clean_counts, valid)
        root, _ = self._compose_prepared(
            clean_leaves, clean_counts, compact_valid, visible=compact_valid,
        )
        return root


class MaskedChunkModel(nn.Module):
    """Masked chunk-vector pretraining, with END-only retrieval by default.

    ``architecture`` contains ModernComposer keyword arguments such as hidden,
    layers, heads, block, position, intermediate and gradient_checkpointing. It
    must omit dim/arity/recursive/zero_init_output. Composition is always flat
    with a nonzero initial output projection, shared across all arms.

    ``compose(leaves[B,N,D], counts[B,N], valid[B,N]) -> root[B,D]`` uses all
    real inputs. ``forward(..., masked[B,N])`` requires boolean masked to be a
    subset of valid, with at least one visible AND one masked chunk per row.
    It returns FP32 unit-or-zero ``predictions[B,N,D]``, ``root[B,D]``, detached
    FP32 unit-or-zero ``targets[B,N,D]`` and boolean ``reconstruction_mask[B,N]``.
    Predictions/targets are zero at padding; reconstruction_mask equals masked.
    Arbitrary padding placement preserves semantic valid-chunk order.

    The root decoder is a shared position-conditioned MLP. Its ONLY inputs are
    normalized root and fixed sinusoidal target-position features. The positions
    control substitutes normalized, output-projected contextual chunk states
    for root. No target vector enters either decoder. ``pooled+positions`` is
    invalid. Exact-zero normalization follows onevector.models.unit_vector;
    no epsilon, rounding, detached predictions, or hidden-target pooling is used.

    ``composer`` is independently callable and its state_dict is inference-only.
    The outer state_dict additionally contains mask_embedding and decoder. Both
    use ordinary strict PyTorch loading; callers must retain explicit constructor
    configuration and must not infer readout or objective from parameter keys.
    """

    def __init__(
        self, dim: int, architecture: dict, *, readout: str = "end",
        objective: str = "root", decoder_hidden: int = 256,
    ) -> None:
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer")
        if not isinstance(architecture, dict):
            raise TypeError("architecture must be a dictionary of ModernComposer kwargs")
        forbidden = {"dim", "arity", "recursive", "zero_init_output"}.intersection(architecture)
        if forbidden:
            raise ValueError(
                "architecture must omit " + ", ".join(sorted(forbidden))
                + "; masked chunk composition is flat with nonzero output initialization"
            )
        if readout not in {"end", "residual", "pooled"}:
            raise ValueError("readout must be end, residual, or pooled")
        if objective not in {"root", "positions"}:
            raise ValueError("objective must be root or positions")
        if readout == "pooled" and objective == "positions":
            raise ValueError("pooled readout does not support the positions objective")
        if isinstance(decoder_hidden, bool) or not isinstance(decoder_hidden, int) or decoder_hidden < 1:
            raise ValueError("decoder_hidden must be a positive integer")
        self.dim = dim
        self.architecture = dict(architecture)
        self.readout = readout
        self.objective = objective
        self.decoder_hidden = decoder_hidden

        # No arm-dependent allocation/initialization occurs before shared weights.
        # Caller controls RNG; even the pooled control constructs identical tensors.
        self.composer = _MaskedReadoutComposer(dim, self.architecture, readout)
        self.mask_embedding = nn.Parameter(torch.empty(dim))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.decoder = nn.Sequential(
            nn.Linear(dim + self.composer.hidden, decoder_hidden),
            nn.GELU(),
            nn.Linear(decoder_hidden, dim),
        )
        if readout == "pooled":
            self.composer.requires_grad_(False)
            self.mask_embedding.requires_grad_(False)

    def compose(self, leaves: Tensor, counts: Tensor, valid: Tensor) -> Tensor:
        return self.composer(leaves, counts, valid)

    def forward(
        self, leaves: Tensor, counts: Tensor, valid: Tensor, masked: Tensor,
    ) -> dict[str, Tensor]:
        clean_leaves, clean_counts = _validate_inputs(leaves, counts, valid, self.dim)
        if masked.shape != valid.shape:
            raise ValueError("masked must have shape [B, N]")
        if masked.dtype != torch.bool:
            raise TypeError("masked must be boolean")
        if masked.device != leaves.device:
            raise ValueError("masked must be on the leaves device")
        if bool((masked & ~valid).any()):
            raise ValueError("masked must be a subset of valid")
        visible = valid & ~masked
        if not bool(masked.any(dim=1).all()) or not bool(visible.any(dim=1).all()):
            raise ValueError("each pretraining row needs at least one masked and one visible chunk")

        targets = _unit_fp32(clean_leaves.detach())
        compact_leaves, compact_counts, compact_valid, order = _compact(
            clean_leaves, clean_counts, valid,
        )
        compact_masked = masked.gather(1, order)
        compact_visible = compact_valid & ~compact_masked
        # Select the learned vector in input dimension before input projection.
        # Pooling also receives these substituted inputs and excludes them by
        # compact_visible, so no original hidden value enters either root arm.
        substituted = torch.where(
            compact_masked.unsqueeze(-1), self.mask_embedding.float(), compact_leaves,
        )
        root, states = self.composer._compose_prepared(
            substituted, compact_counts, compact_valid,
            visible=compact_visible, contextual=self.objective == "positions",
        )
        width = compact_valid.shape[1]
        if self.objective == "root":
            decoder_state = root[:, None, :].expand(-1, width, -1)
        else:
            decoder_state = states
        # Reuse the composer's nonpersistent FP32 sinusoidal cache, independent
        # of its attention positional scheme. Compaction makes positions 0..L-1.
        position_features = self.composer._positions(width, root).unsqueeze(0)
        position_features = position_features.expand(root.shape[0], -1, -1)
        decoder_input = torch.cat((decoder_state, position_features), dim=-1)
        decoded = self.decoder(decoder_input.to(dtype=self.decoder[0].weight.dtype))
        compact_predictions = _unit_fp32(decoded).masked_fill(~compact_valid.unsqueeze(-1), 0)
        predictions = compact_predictions.new_zeros(clean_leaves.shape).scatter(
            1, order.unsqueeze(-1).expand(-1, -1, self.dim), compact_predictions,
        )
        return {
            "predictions": predictions,
            "root": root,
            "targets": targets,
            "reconstruction_mask": masked,
        }
