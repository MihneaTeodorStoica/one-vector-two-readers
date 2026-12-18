"""Within-window assignment of masked predictions, not retrieval or a training loss.

Each document contributes four windows. For each condition the last axis is
(actual cost, expected cost under a uniform permutation including fixed points).
A positive expected-minus-actual difference favors the original assignment.
"""

from math import ceil
from pathlib import Path
import sys

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent / 'src'), str(_HERE.parent / 'studies/phase2')]
try:
    from masked_chunk_model import MaskedChunkModel, _unit_fp32
    from masked_last_decoder import LastVisibleDecoder
    from prediction_audit import direct
finally:
    del sys.path[:3]

CONDITIONS = ('end', 'residual', 'positions', 'trained_last', 'visible_mean', 'nearest')
REPEATS = 4
SEED = 20261217


def windows(length, width, rng):
    """Draw contiguous windows, then mask adjacent pairs up to the exact dose."""
    if (not isinstance(length, (int, np.integer)) or not isinstance(width, (int, np.integer))
            or not 2 <= width <= min(64, length)):
        raise ValueError('expected integer 2 <= width <= min(64, length)')
    positions = np.empty((REPEATS, width), dtype=np.int64)
    masks = np.zeros_like(positions, dtype=bool)
    offsets = np.arange(width)
    for row, mask in zip(positions, masks, strict=True):
        row[:] = int(rng.integers(length - width + 1)) + offsets
        remaining = ceil(.30 * width)
        while remaining:
            first = int(rng.integers(width))
            for i in range(first, min(first + 2, width)):
                if not mask[i]:
                    mask[i] = True
                    remaining -= 1
                    if not remaining:
                        break
    return torch.from_numpy(positions), torch.from_numpy(masks)


def assignment_costs(predictions, targets):
    """Score CPU FP32 directions [windows, conditions, hidden, dim] against
    shared targets [windows, hidden, dim]. Return FP64 [windows, conditions, 2].
    As in the fixed models, an exact zero vector has zero dot product.
    """
    if (predictions.ndim != 4 or targets.ndim != 3 or not all(predictions.shape)
            or predictions.shape[0] != targets.shape[0] or predictions.shape[2:] != targets.shape[1:]):
        raise ValueError('expected matching nonempty window, target and feature axes')
    for values in (predictions, targets):
        if values.device.type != 'cpu' or values.dtype != torch.float32:
            raise ValueError('expected FP32 CPU directions')
        norm = torch.linalg.vector_norm(values, dim=-1, dtype=torch.float64)
        if not bool(((norm == 0) | ((norm - 1).abs() <= 5e-6)).all()):
            raise ValueError('expected finite unit or zero directions')

    p, t = predictions.double(), targets.double()
    actual = 1 - (p * t[:, None]).sum(-1).mean(-1)
    # Each prediction has probability 1 / hidden at each target, within its own window.
    expected = 1 - (p.mean(-2) * t.mean(-2)[:, None]).sum(-1)
    # Different reduction orders must not create spurious signs for identical assignments.
    constant = (p == p[:, :, :1]).all(dim=(-2, -1)) | (t == t[:, :1]).all(dim=(-2, -1))[:, None]
    return torch.stack((actual, torch.where(constant, actual, expected)), dim=-1)


def _validate_models(models, dim):
    if models.keys() != set(CONDITIONS[:4]):
        raise ValueError('expected exactly four learned predictors')
    for name in CONDITIONS[:4]:
        model = models[name]
        if name == 'trained_last':
            matches = isinstance(model, LastVisibleDecoder)
        else:
            readout = 'residual' if name == 'residual' else 'end'
            objective = 'positions' if name == 'positions' else 'root'
            matches = (isinstance(model, MaskedChunkModel) and model.readout == model.composer.readout == readout
                       and model.objective == objective)
        if (not matches or model.training or model.dim != dim
                or any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in model.parameters())):
            raise ValueError(f'expected fixed FP32 CPU {name} predictor matching the leaf dimension')


def _predictions(models, x, counts, mask):
    valid = torch.ones_like(mask)
    values = []
    for name in CONDITIONS[:4]:
        output = models[name](x, counts, valid, mask)
        selected = output['reconstruction_mask']
        if selected.dtype != torch.bool or not torch.equal(selected, mask):
            raise ValueError(f'{name} changed the target set')
        prediction = output['predictions']
        if prediction.shape != x.shape or prediction.dtype != torch.float32 or prediction.device.type != 'cpu':
            raise ValueError(f'invalid {name} prediction layout')
        values.append(prediction[mask])
    mean, _, nearest = direct(x, counts, mask)
    values.extend((mean, nearest))
    # Boolean indexing preserves row-major order; each window has the same dose.
    return torch.stack(values, dim=1).view(REPEATS, -1, len(CONDITIONS), x.shape[-1]).transpose(1, 2)


@torch.inference_mode()
@torch.autocast('cpu', enabled=False)
def document_losses(models, leaves, counts, width, rng, *, check_hidden=False, check_pairs=False):
    """Evaluate one unpadded document; return NumPy FP64 [4, 6, 2] costs."""
    if (leaves.ndim != 2 or not leaves.shape[1] or leaves.dtype != torch.float32
            or leaves.device.type != 'cpu' or not bool(torch.isfinite(leaves).all())
            or counts.shape != leaves.shape[:1] or counts.dtype != torch.int64
            or counts.device.type != 'cpu' or not bool((counts > 0).all())):
        raise ValueError('expected finite FP32 CPU leaves and positive int64 CPU counts')
    _validate_models(models, leaves.shape[1])
    positions, mask = windows(len(leaves), width, rng)
    x, w = leaves[positions], counts[positions]
    hidden = x[mask]
    targets = _unit_fp32(hidden).view(REPEATS, -1, x.shape[-1])
    # Keep scoring targets outside every predictor, including the direct controls.
    x[mask] = 0
    predictions = _predictions(models, x, w, mask)
    if check_hidden:
        x[mask] = torch.where(hidden == 0, 1., -hidden)
        changed = _predictions(models, x, w, mask)
        torch.testing.assert_close(predictions, changed, atol=0, rtol=0)
    costs = assignment_costs(predictions, targets)
    if check_pairs:
        # Without enumerating permutations, each pair has the same marginal
        # inclusion probability. Check the factorization with all H² costs.
        pairs = 1 - predictions.double() @ targets[:, None].double().transpose(-1, -2)
        direct_costs = torch.stack((pairs.diagonal(dim1=-2, dim2=-1).mean(-1),
                                    pairs.mean((-1, -2))), dim=-1)
        torch.testing.assert_close(costs, direct_costs, atol=1e-12, rtol=0)
    return costs.numpy()
