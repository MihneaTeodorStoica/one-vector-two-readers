"""Root-only objectives in the frozen encoder's native vector space.

Every target is detached inside the loss, regardless of ``requires_grad``.
Neither objective can read a composer's children or change the query encoder.
Normalization uses PyTorch's epsilon 1e-12 convention: exact zero vectors stay
zero; vectors with norm below epsilon are divided by epsilon rather than their
norm. Zero vectors therefore have zero cosine similarity, not an invented
unit direction. These objectives alone do not guarantee noncollapsed features.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


_NORMALIZE_EPS = 1e-12


def _normalized_pair(prediction: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Validate paired [B,D] floats and stop gradients at the target boundary."""
    if prediction.ndim != 2 or target.shape != prediction.shape:
        raise ValueError("prediction and target must have the same [B,D] shape")
    if prediction.shape[0] == 0 or prediction.shape[1] == 0:
        raise ValueError("prediction and target must have nonempty batch and vector dimensions")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("prediction and target must be floating-point tensors")
    if prediction.device != target.device or prediction.dtype != target.dtype:
        raise ValueError("prediction and target must have the same device and dtype")
    frozen_target = target.detach()
    if not torch.isfinite(prediction).all() or not torch.isfinite(frozen_target).all():
        raise ValueError("prediction and target must contain only finite values")
    return (
        F.normalize(prediction, dim=-1, eps=_NORMALIZE_EPS),
        F.normalize(frozen_target, dim=-1, eps=_NORMALIZE_EPS),
    )


def root_alignment(root: Tensor, target: Tensor) -> Tensor:
    """Return mean_i(1 - cos(root_i, stop_gradient(target_i))).

    Both inputs are matching nonempty floating [B,D] tensors, on the same device
    and with the same dtype. Gradients flow through root normalization to the
    root and its entire generating graph; no gradient flows to target. Every row
    receives weight 1/B. A zero root or target contributes loss 1, with the zero
    normalization convention documented above; zero targets give no root signal.
    """
    root_direction, target_direction = _normalized_pair(root, target)
    return (1 - (root_direction * target_direction).sum(dim=-1)).mean()


class PredictionHead(nn.Module):
    """Identical two-layer GELU predictor for every future-prediction control.

    Input: root [B,dim]. Output: normalized predictions [B,dim], using the module
    zero/epsilon convention. The head sees only the root, never hidden children.
    Gradients pass through normalization and both fresh trainable linear layers
    to root; there is no detach here. Freeze targets in the loss, not this head.
    This is a document-side training head, never a learned query encoder.
    """

    def __init__(self, dim: int = 768, hidden: int = 128) -> None:
        super().__init__()
        if dim <= 0 or hidden <= 0:
            raise ValueError("dim and hidden must be positive")
        self.dim = dim
        self.network = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, root: Tensor) -> Tensor:
        if root.ndim != 2 or root.shape[1] != self.dim:
            raise ValueError(f"root must have shape [B,{self.dim}]")
        return F.normalize(self.network(root), dim=-1, eps=_NORMALIZE_EPS)


def contrastive_loss(
    prediction: Tensor,
    target: Tensor,
    group_ids: Tensor,
    temperature: float = 0.07,
) -> Tensor:
    """Root-only in-batch future InfoNCE with frozen candidate targets.

    Inputs prediction/target are matching nonempty floating [B,D] tensors.
    Integer group_ids [B] identifies source documents (it may reside on CPU).
    With p_i=normalize(prediction_i), t_j=normalize(stop_gradient(target_j)),
    C_i={i} union {j: group_ids[j] != group_ids[i]}, the loss is
    mean_i[-p_i.t_i/T + logsumexp_{j in C_i}(p_i.t_j/T)].

    The matching diagonal is always positive, even for repeated document IDs;
    every other same-document target is excluded from the denominator. Each row
    has weight 1/B. Under this candidate rule, either every row has at least one
    negative (at least two document IDs), or none does; the latter is rejected
    with ValueError rather than reporting a vacuous zero loss. T must be finite
    and strictly positive. Gradients flow to predictions and their entire graph,
    including any prediction head, but never to any target/candidate embedding.
    Masks are out-of-place. Zero/collapsed embeddings give finite neutral logits
    under the module convention; equal logits yield log(|C_i|), not a promise
    of useful gradients (in particular all-zero targets give no training signal).
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and strictly positive")
    prediction_direction, target_direction = _normalized_pair(prediction, target)
    batch_size = prediction.shape[0]
    if group_ids.ndim != 1 or group_ids.shape[0] != batch_size:
        raise ValueError("group_ids must have shape [B]")
    if group_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("group_ids must contain integer document IDs")
    different_document = group_ids[:, None] != group_ids[None, :]
    if not different_document.any():
        raise ValueError("contrastive batch must contain at least two document IDs to provide negatives")
    allowed = different_document.to(device=prediction.device) | torch.eye(
        batch_size, dtype=torch.bool, device=prediction.device
    )
    logits = (prediction_direction @ target_direction.T) / temperature
    logits = logits.masked_fill(~allowed, -torch.inf)
    return F.cross_entropy(logits, torch.arange(batch_size, device=prediction.device))
