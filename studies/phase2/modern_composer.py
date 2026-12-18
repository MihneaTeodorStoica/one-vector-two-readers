"""Query-independent Transformer composition of frozen ordered chunk vectors.

``ModernComposer`` inherits the original Composer input, singleton, recursive,
normalization, and explicit-tree rules. Only one direction and total child count
cross each generated-parent boundary: there is no leaf/KV scoring side channel.
This is a composer, not a token language model or a from-scratch text encoder.

The standard block is the original bias-bearing pre-LayerNorm/GELU Transformer.
The modern block is ModernBERT-inspired: bias-free pre-LayerNorm and GeGLU,
embedding LayerNorm, and no duplicated first attention normalization. It uses
LayerNorm, NOT RMSNorm. ``intermediate`` always means channels AFTER the gate
(default 4H standard, 3H/2 modern); modern's input projection has 2*intermediate
outputs. Sinusoidal versus adjacent-pair RoPE is independent of this block choice.

The modern bundle also uses Megatron-style initialization verified against
AnswerDotAI/ModernBERT src/bert_layers/initialization.py at commit
3b77926f7dd1e8f6a46adb9855e88888536ceee0: input/QKV/GeGLU projections and END
use truncated normal std0.02, with actual +/-2*std cutoffs; attention and FFN
residual outputs use std0.02/sqrt(2*layers), truncated at +/-2 of THEIR std.
LayerNorm scales remain one. The composer's zero output residual overrides
ordinary readout initialization; its optional nonzero diagnostic uses std0.001
with +/-2*std truncation. This is a modern-bundle choice, not a RoPE-only effect.
Standard sinusoidal/RoPE initialization is unchanged and matched.

Children have unpadded positions 0..L-1 and END is physically placed at L,
before batch padding. Recursive positions reset at each node; RoPE alone is not
a depth-extrapolation fix. With local attention, zero-indexed layers divisible by
``global_every`` and the final layer are global (e.g. 1,4,6 for six layers).
A local_window of 16 uses symmetric +/-8 semantic positions, including self
(at most 17 positions). This chunk-scale window and extra final-global readout
are declared adaptations, not ModernBERT's 128-text-token setting. Four-way
recursive nodes are shorter than this window and get no local-attention gain.

Attention uses real torch SDPA with dense logical boolean masks: no varlen,
unpadding, FlashAttention-2 window-kernel, or measured speedup claim is made.
Only position phases, never document states, are cached. Phases are computed
and cached in FP32, then cast to Q/K dtype. Dropout is always zero. Native FP32
leaves/counts remain FP32 through pooling, residual accumulation and inherited
unit normalization even when the neural composer is externally BF16-autocast.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from onevector.models import Composer, _weighted_mean


class _RotaryPhases(nn.Module):
    """Nonpersistent FP32 phase cache; rotate adjacent (even, odd) Q/K pairs."""

    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.register_buffer("_cos_cache", torch.empty(0, head_dim // 2), persistent=False)
        self.register_buffer("_sin_cache", torch.empty(0, head_dim // 2), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Module dtype/device changes must not leave rounded BF16/FP16 phases.
        result = super()._apply(fn, recurse=recurse)
        self._cos_cache = torch.empty(0, self.head_dim // 2, device=self._cos_cache.device, dtype=torch.float32)
        self._sin_cache = torch.empty_like(self._cos_cache)
        return result

    def forward(
        self, query: Tensor, key: Tensor, positions: Tensor, cache_length: int
    ) -> tuple[Tensor, Tensor]:
        if self._cos_cache.shape[0] < cache_length or self._cos_cache.device != query.device:
            capacity = max(cache_length, 16, 2 * self._cos_cache.shape[0])
            with torch.autocast(device_type=query.device.type, enabled=False):
                frequency = torch.exp(
                    torch.arange(0, self.head_dim, 2, device=query.device, dtype=torch.float32)
                    * (-math.log(self.theta) / self.head_dim)
                )
                phase = torch.arange(capacity, device=query.device, dtype=torch.float32)[:, None] * frequency
                self._cos_cache = phase.cos()
                self._sin_cache = phase.sin()
        cosine = self._cos_cache[positions].unsqueeze(1).to(dtype=query.dtype)
        sine = self._sin_cache[positions].unsqueeze(1).to(dtype=query.dtype)

        def rotate(value: Tensor) -> Tensor:
            even, odd = value[..., 0::2], value[..., 1::2]
            return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)

        return rotate(query), rotate(key)


class _SelfAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, bias: bool, position: str, theta: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.position = position
        self.qkv_projection = nn.Linear(hidden, 3 * hidden, bias=bias)
        self.output_projection = nn.Linear(hidden, hidden, bias=bias)
        self.rotary = _RotaryPhases(self.head_dim, theta)

    def forward(self, sequence: Tensor, positions: Tensor, allowed: Tensor) -> Tensor:
        batch, length, hidden = sequence.shape
        qkv = self.qkv_projection(sequence).reshape(batch, length, 3, self.heads, self.head_dim)
        query, key, value = (part.transpose(1, 2) for part in qkv.unbind(dim=2))
        if self.position == "rope":
            query, key = self.rotary(query, key, positions, length)
        attended = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed, dropout_p=0.0, is_causal=False)
        return self.output_projection(attended.transpose(1, 2).reshape(batch, length, hidden))


class _FeedForward(nn.Module):
    def __init__(self, hidden: int, intermediate: int, modern: bool) -> None:
        super().__init__()
        self.modern = modern
        self.input_projection = nn.Linear(hidden, intermediate * (2 if modern else 1), bias=not modern)
        self.output_projection = nn.Linear(intermediate, hidden, bias=not modern)

    def forward(self, sequence: Tensor) -> Tensor:
        projected = self.input_projection(sequence)
        if self.modern:
            gate, value = projected.chunk(2, dim=-1)
            activated = F.gelu(gate) * value
        else:
            activated = F.gelu(projected)
        return self.output_projection(activated)


class _Block(nn.Module):
    def __init__(
        self, hidden: int, heads: int, intermediate: int, modern: bool,
        first: bool, is_global: bool, position: str, theta: float,
    ) -> None:
        super().__init__()
        self.is_global = is_global
        self.attention_norm = nn.Identity() if modern and first else nn.LayerNorm(hidden, bias=not modern)
        self.attention = _SelfAttention(hidden, heads, not modern, position, theta)
        self.feed_forward_norm = nn.LayerNorm(hidden, bias=not modern)
        self.feed_forward = _FeedForward(hidden, intermediate, modern)

    def forward(self, sequence: Tensor, positions: Tensor, allowed: Tensor) -> Tensor:
        sequence = sequence + self.attention(self.attention_norm(sequence), positions, allowed)
        return sequence + self.feed_forward(self.feed_forward_norm(sequence))


class ModernComposer(Composer):
    """Configurable flat/recursive Transformer with the original Composer API.

    ``forward(x[B,N,dim], counts[B,N], mask[B,N])`` returns one normalized
    ``[B,dim]`` tensor. Caller controls the seed. The output residual is exactly
    zero by default; internal gradients can consequently be zero until the output
    projection has updated. ``zero_init_output=False`` uses a small (1e-3 std)
    nonzero projection for numerical/gradient diagnosis, not a training fallback.
    """

    def __init__(
        self, dim: int, hidden: int, arity: int, recursive: bool, *,
        layers: int = 6, heads: int = 8, intermediate: int | None = None,
        position: str = "rope", block: str = "modern", local_window: int | None = 16,
        global_every: int = 3, rope_theta: float = 10000.,
        global_rope_theta: float = 160000., gradient_checkpointing: bool = False,
        zero_init_output: bool = True,
    ) -> None:
        super().__init__(dim, arity, recursive)
        if hidden < 1 or heads < 1 or hidden % heads:
            raise ValueError("hidden must be positive and divisible by positive heads")
        if layers < 1:
            raise ValueError("layers must be positive")
        if position not in {"sinusoidal", "rope"} or block not in {"standard", "modern"}:
            raise ValueError("position must be sinusoidal/rope and block must be standard/modern")
        if position == "rope" and (hidden // heads) % 2:
            raise ValueError("RoPE requires an even per-head dimension")
        if intermediate is None:
            intermediate = 3 * hidden // 2 if block == "modern" else 4 * hidden
        if intermediate < 1:
            raise ValueError("post-gate intermediate width must be positive")
        if local_window is not None and local_window < 1:
            raise ValueError("local_window must be positive or None")
        if global_every < 1:
            raise ValueError("global_every must be positive")
        if not math.isfinite(rope_theta) or not math.isfinite(global_rope_theta) or min(rope_theta, global_rope_theta) <= 0:
            raise ValueError("rotary theta values must be finite and positive")
        self.hidden = hidden
        self.heads = heads
        self.intermediate = intermediate
        self.position = position
        self.block = block
        self.local_window = local_window
        self.global_every = global_every
        self.rope_theta = rope_theta
        self.global_rope_theta = global_rope_theta
        self.gradient_checkpointing = gradient_checkpointing
        self.zero_init_output = zero_init_output
        modern = block == "modern"
        self.input_projection = nn.Linear(dim, hidden, bias=not modern)
        self.end = nn.Parameter(torch.empty(hidden))
        nn.init.normal_(self.end, std=0.02)
        self.embedding_norm = nn.LayerNorm(hidden, bias=False) if modern else nn.Identity()
        self.layers = nn.ModuleList(
            _Block(
                hidden, heads, intermediate, modern, index == 0,
                local_window is None or index % global_every == 0 or index == layers - 1,
                position,
                global_rope_theta if local_window is None or index % global_every == 0 or index == layers - 1 else rope_theta,
            )
            for index in range(layers)
        )
        self.output_norm = nn.LayerNorm(hidden, bias=not modern)
        self.output_projection = nn.Linear(hidden, dim, bias=not modern)
        if modern:
            # Official full_megatron in/out-module scaling, with the requested
            # explicit cutoff_factor=2 (not trunc_normal_'s absolute +/-2).
            def truncated(tensor: Tensor, std: float) -> None:
                nn.init.trunc_normal_(tensor, mean=0., std=std, a=-2 * std, b=2 * std)

            truncated(self.input_projection.weight, .02)
            truncated(self.end, .02)
            residual_std = .02 / math.sqrt(2 * layers)
            for layer in self.layers:
                truncated(layer.attention.qkv_projection.weight, .02)
                truncated(layer.feed_forward.input_projection.weight, .02)
                truncated(layer.attention.output_projection.weight, residual_std)
                truncated(layer.feed_forward.output_projection.weight, residual_std)
        if zero_init_output:
            nn.init.zeros_(self.output_projection.weight)
        elif modern:
            truncated(self.output_projection.weight, 1e-3)
        else:
            nn.init.normal_(self.output_projection.weight, std=1e-3)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)
        self.register_buffer("_sinusoidal_cache", torch.empty(0, hidden, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse: bool = True):
        # Like RoPE, regenerate phases after device/dtype conversion rather
        # than retaining BF16/FP16-rounded values when converted back to FP32.
        result = super()._apply(fn, recurse=recurse)
        self._sinusoidal_cache = torch.empty(
            0, self.hidden, device=self._sinusoidal_cache.device, dtype=torch.float32
        )
        return result

    def _positions(self, length: int, sequence: Tensor) -> Tensor:
        cache = self._sinusoidal_cache
        if cache.shape[0] < length or cache.device != sequence.device or cache.dtype != torch.float32:
            capacity = max(length, 16, 2 * cache.shape[0])
            with torch.autocast(device_type=sequence.device.type, enabled=False):
                position = torch.arange(capacity, dtype=torch.float32, device=sequence.device).unsqueeze(-1)
                frequency = torch.exp(
                    torch.arange(0, self.hidden, 2, dtype=torch.float32, device=sequence.device)
                    * (-math.log(10000.0) / self.hidden)
                )
                angles = position * frequency
                self._sinusoidal_cache = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(-2)[..., :self.hidden]
        return self._sinusoidal_cache[:length].to(dtype=sequence.dtype)

    def _sequence(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Place END before padding, preserving the original mask's valid order."""
        batch, length = mask.shape
        children = self.input_projection(x)
        summary = self.end.to(dtype=children.dtype).expand(batch, 1, -1)
        sequence = torch.cat((children, summary), dim=1)
        lengths = mask.sum(dim=1)
        index = torch.arange(length + 1, device=x.device).expand(batch, -1)
        # Inputs were stably compacted by Composer.forward; moving END rather
        # than adding a new leaf mask also works for internal all-padding nodes.
        source = torch.where(index < lengths[:, None], index, index - 1)
        source = torch.where(index == lengths[:, None], length, source)
        sequence = sequence.gather(1, source.unsqueeze(-1).expand(-1, -1, self.hidden))
        source_positions = torch.cat(((mask.cumsum(dim=1) - 1).clamp_min(0), lengths[:, None]), dim=1)
        positions = source_positions.gather(1, source)
        valid = torch.cat((mask, mask.new_ones((batch, 1))), dim=1).gather(1, source)
        if self.position == "sinusoidal":
            sequence = sequence + self._positions(length + 1, sequence)[positions]
        return self.embedding_norm(sequence), positions, valid, lengths

    def _attention_masks(self, positions: Tensor, valid: Tensor) -> tuple[Tensor, Tensor | None]:
        # The public mask remains original Composer True=valid; SDPA's logical
        # mask uses the same True=allowed convention (not MHA True=padding).
        global_allowed = valid[:, None, None, :]
        local_allowed = None
        if any(not layer.is_global for layer in self.layers):
            distance = (positions[:, :, None] - positions[:, None, :]).abs()
            local_allowed = global_allowed & (distance[:, None] <= self.local_window // 2)
        return global_allowed, local_allowed

    def _merge(self, x: Tensor, counts: Tensor, mask: Tensor) -> Tensor:
        sequence, positions, valid, lengths = self._sequence(x, mask)
        global_allowed, local_allowed = self._attention_masks(positions, valid)
        for layer in self.layers:
            allowed = global_allowed if layer.is_global else local_allowed
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                sequence = checkpoint(layer, sequence, positions, allowed, use_reentrant=False, preserve_rng_state=True)
            else:
                sequence = layer(sequence, positions, allowed)
        summary = sequence.gather(1, lengths[:, None, None].expand(-1, 1, self.hidden))[:, 0]
        correction = self.output_projection(self.output_norm(summary))
        # Casting the residual to the input dtype preserves the Composer dtype
        # contract. In native mixed-precision training x/counts remain FP32, so
        # both this accumulation and inherited unit_vector are genuinely FP32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return _weighted_mean(x, counts) + correction.to(dtype=x.dtype)
