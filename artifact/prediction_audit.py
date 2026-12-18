"""Prediction, not retrieval: fixed END versus five masked-value controls.

Use document_losses on frozen document features in lexical document-ID order.
For statistics alone: python -IB artifact/prediction_audit.py INPUT.npz with
lengths [D], retrieval [D] (masked minus fresh nDCG@10), losses [D,8,6]
in CONDITIONS order. Do not treat masks or individual targets as replicates.
"""

import argparse
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / 'src'), str(_ROOT / 'studies' / 'phase2')]
try:
    from masked_chunk_model import _unit_fp32, _visible_pool
finally:
    del sys.path[:2]

SEED = 20261216
REPEATS = 8
CONDITIONS = ('end', 'zero_root', 'trained_last', 'visible_mean', 'last', 'nearest')


def windows(length, rng):
    """Use the first curriculum width or the entire shorter document."""
    if length < 2:
        raise ValueError('each document needs a target and a visible leaf')
    width = min(16, length)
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


def direct(leaves, counts, masked):
    """Visible-only directions for each hidden target, ties to earlier positions."""
    visible = ~masked
    rows, target = masked.nonzero(as_tuple=True)
    pos = torch.arange(masked.shape[1], device=leaves.device)
    last = pos.expand_as(masked).masked_fill(masked, -1).amax(1)
    distance = (pos - target[:, None]).abs().masked_fill(masked[rows], len(pos))
    nearest = distance.argmin(1)
    mean = _unit_fp32(_visible_pool(leaves, counts, visible))
    return mean[rows], _unit_fp32(leaves[rows, last[rows]]), _unit_fp32(leaves[rows, nearest])


def _predictions(end, last, leaves, counts, mask):
    valid = torch.ones_like(mask)
    actual = end(leaves, counts, valid, mask)
    control = last(leaves, counts, valid, mask)
    if not torch.equal(actual['reconstruction_mask'], mask) or not torch.equal(control['reconstruction_mask'], mask):
        raise ValueError('decoder changed the target set')
    roots = actual['root']
    n, width = mask.shape
    positions = end.composer._positions(width, roots)[None].expand(n, -1, -1)

    def decode(values):
        inputs = torch.cat((values[:, None].expand(-1, width, -1), positions), dim=-1)
        return _unit_fp32(end.decoder(inputs))[mask]

    intact = actual['predictions'][mask]
    torch.testing.assert_close(decode(roots), intact, atol=5e-6, rtol=0)
    return (intact, decode(torch.zeros_like(roots)), control['predictions'][mask],
            *direct(leaves, counts, mask))


@torch.inference_mode()
def document_losses(end, last, leaves, counts, rng):
    """Closed-mask FP32 CPU replay. Return eight equally weighted span scores."""
    if (end.training or last.training or end.readout != 'end' or end.objective != 'root'
            or leaves.ndim != 2 or counts.shape != leaves.shape[:1] or leaves.device.type != 'cpu'
            or counts.device.type != 'cpu' or not leaves.is_floating_point()):
        raise ValueError('expected CPU leaf matrix and counts with fixed END/root and last decoders')
    positions, mask = windows(len(leaves), rng)
    x, w = leaves[positions].float(), counts[positions].float()
    targets = _unit_fp32(x[mask])
    prediction = _predictions(end, last, x, w, mask)
    # Change every hidden input, not the targets used to score the predictions.
    x[mask] = torch.where(x[mask] == 0, 1., -x[mask])
    changed = _predictions(end, last, x, w, mask)
    scores = []
    for original, alternate in zip(prediction, changed, strict=True):
        torch.testing.assert_close(original, alternate, atol=0, rtol=0)
        distances = 1 - (original * targets).sum(-1)
        scores.append(distances.view(REPEATS, -1).double().mean(1))
    result = torch.stack(scores, dim=1).numpy()
    if not np.isfinite(result).all():
        raise ValueError('nonfinite masked prediction distance')
    return result


def _counts(x):
    return [int(np.sum(x > 0)), int(np.sum(x == 0)), int(np.sum(x < 0))]


def _cohort(values, retrieval, draws):
    n = len(values)
    if not n:
        return {'documents': 0}
    gap = values[:, 1:] - values[:, :1]
    sampled = np.empty((draws, gap.shape[1]))
    rng = np.random.Generator(np.random.PCG64(SEED))
    for start in range(0, draws, 256):
        block = sampled[start:start + 256]
        indices = rng.integers(n, size=(len(block), n))
        # All comparisons share the same sampled documents in each draw.
        gap[indices].mean(axis=1, out=block)
    ci = np.quantile(sampled, [.025, .975], axis=0, method='linear', overwrite_input=True)
    controls = {key: {'gain': float(gap[:, j].mean()), 'ci95': ci[:, j].tolist(),
                      'positive_equal_negative': _counts(gap[:, j])}
                for j, key in enumerate(CONDITIONS[1:])}
    prediction = gap[:, CONDITIONS.index('trained_last') - 1]
    joint = [_counts(retrieval[subset]) for subset in (prediction > 0, prediction == 0, prediction < 0)]
    return {'documents': n, 'distance': dict(zip(CONDITIONS, values.mean(0).tolist(), strict=True)),
            'control_minus_end': controls, 'prediction_by_retrieval_positive_equal_negative': joint}


def summarize(losses, lengths, retrieval, *, draws=50_000):
    """Document means first; the sign table relates two different comparisons."""
    n = len(lengths)
    if (not n or lengths.shape != (n,) or lengths.dtype.kind not in 'iu' or (lengths < 2).any()
            or retrieval.shape != (n,) or not np.isfinite(retrieval).all() or (np.abs(retrieval) > 1).any()
            or losses.shape != (n, REPEATS, len(CONDITIONS)) or not np.isfinite(losses).all()
            or losses.min() < -5e-6 or losses.max() > 2 + 5e-6 or draws < 1):
        raise ValueError('invalid document, retrieval or prediction axis')
    values = losses.mean(axis=1, dtype=np.float64)
    short = lengths < 16
    return {'schema': 'masked_prediction/1', 'bootstrap_draws': draws, 'seed': SEED,
            'windows_per_document': REPEATS, 'all': _cohort(values, retrieval, draws),
            'below_16': _cohort(values[short], retrieval[short], draws),
            'at_least_16': _cohort(values[~short], retrieval[~short], draws)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    with np.load(parser.parse_args().input, allow_pickle=False) as data:
        print(json.dumps(summarize(data['losses'], data['lengths'], data['retrieval']),
                         sort_keys=True, indent=2, allow_nan=False))
