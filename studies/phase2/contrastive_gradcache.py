"""Exact-loss gradient caching for the Phase2 single-device retrieval trainer.

Algorithm: Gao et al., https://arxiv.org/abs/2101.06983, section 3.3.
Callbacks must replay the same examples/order and have no mutable forward state
other than PyTorch RNG (no BatchNorm updates, sampling, journals or counters).
They own autocast; loss_fn owns FP32 loss/masks. All trainable representation
parameters, including heads, belong inside the callbacks. Loss parameters must
not introduce a separate trainable path. The caller owns zero_grad, clipping,
one optimizer/scheduler step and checkpointing between complete logical steps.

This bounds retained encoder graphs, not representation or score/mask memory.
The graphless and recompute forwards are both real work and must be counted.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

import torch
from torch import Tensor

Query = TypeVar("Query")
Document = TypeVar("Document")
_RandomState = tuple[Tensor, tuple[Tensor, ...]]


def _collect(
    forward: Callable,
    chunks: Sequence,
    cuda_devices: tuple[int, ...],
) -> tuple[Tensor, list[_RandomState], list[int]]:
    if not chunks:
        raise ValueError("Gradient caching requires nonempty microbatches")
    states: list[_RandomState] = []
    sizes: list[int] = []
    parts: list[Tensor] = []
    with torch.no_grad():
        for chunk in chunks:
            states.append((torch.get_rng_state(), tuple(
                torch.cuda.get_rng_state(device) for device in cuda_devices
            )))
            representation = forward(chunk)
            if representation.ndim != 2 or representation.shape[0] == 0:
                raise ValueError("Expected nonempty [examples, dimension] representations")
            parts.append(representation)
            sizes.append(representation.shape[0])
    return torch.cat(parts, dim=0).detach().requires_grad_(), states, sizes


def _replay(
    forward: Callable,
    chunks: Sequence,
    states: Sequence[_RandomState],
    sizes: Sequence[int],
    gradient: Tensor,
    cuda_devices: tuple[int, ...],
) -> None:
    offset = 0
    for chunk, (cpu_state, gpu_states), size in zip(chunks, states, sizes, strict=True):
        # Fork restores the post-collection RNG stream even on an exception.
        with torch.random.fork_rng(devices=list(cuda_devices)):
            torch.set_rng_state(cpu_state)
            for device, state in zip(cuda_devices, gpu_states, strict=True):
                torch.cuda.set_rng_state(state, device)
            representation = forward(chunk)
            expected = gradient[offset:offset + size]
            if representation.shape != expected.shape:
                raise ValueError("Recomputed representation axes differ from cached axes")
            torch.autograd.backward(representation, expected)
        offset += size


def cached_backward(
    query_forward: Callable[[Query], Tensor],
    query_chunks: Sequence[Query],
    document_forward: Callable[[Document], Tensor],
    document_chunks: Sequence[Document],
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    *,
    cuda_devices: Sequence[int] = (),
) -> Tensor:
    """Accumulate one full-pool gradient; return its detached scalar loss.

    Microbatch boundaries and forward order are query chunks then document
    chunks. Reference comparisons must use that same order, including dropout.
    Explicit CUDA device indices avoid implicitly initializing a GPU in CPU
    proofs; CUDA callers must supply every device used by either callback.
    No stale representation, extra loss normalization or optimizer step is used.
    """
    devices = tuple(cuda_devices)
    if len(set(devices)) != len(devices):
        raise ValueError("CUDA device indices must be unique")
    queries, query_states, query_sizes = _collect(query_forward, query_chunks, devices)
    documents, document_states, document_sizes = _collect(document_forward, document_chunks, devices)
    loss = loss_fn(queries, documents)
    if loss.ndim != 0:
        raise ValueError("Expected one scalar full-pool loss")
    query_gradient, document_gradient = torch.autograd.grad(loss, (queries, documents))
    _replay(query_forward, query_chunks, query_states, query_sizes, query_gradient, devices)
    _replay(document_forward, document_chunks, document_states, document_sizes, document_gradient, devices)
    return loss.detach()
