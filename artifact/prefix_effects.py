"""Separate shortlist entry from displacement on a nested, one-positive grid.

python -IB artifact/prefix_effects.py results/prefix.json

The interaction compares masked minus fresh under two readers of the same
lists. Its interval is pointwise and does not include selection uncertainty.
"""

import argparse
import json
from math import log2
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_grid import unpack
from reader_replay import CHECKPOINTS, DEPTHS, READERS, replay, same

DISCOUNT = np.array([0., *(1/log2(i+1) for i in range(1, 11)), 0.])


def transition(counts, small, large):
    """Codes: 0 unavailable, 1..10 exact, 11 covered below the cutoff."""
    if np.any(large < small):
        raise ValueError('expansion dropped a positive or improved its previous rank')
    entering = (small == 0) & (large != 0)
    gain = DISCOUNT[large] - DISCOUNT[small]
    if np.any((gain > 0) & ~entering):
        raise ValueError('a better score requires new support')
    n = counts.sum()
    entry = float(counts[entering] @ gain[entering] / n)
    crowding = float(counts[~entering] @ gain[~entering] / n)
    net = float(counts @ gain / n)
    same(net, entry + crowding)
    return {'newly_covered': int(counts[entering].sum()),
            'improved': int(counts[gain > 0].sum()), 'worsened': int(counts[gain < 0].sum()),
            'entry': entry, 'displacement': crowding, 'net': net}


def interactions(counts, scores, *, draws=50_000, seed=20261216):
    """Input scores indexed by joint path, reader, arm (fresh, masked)."""
    if scores.shape != (len(counts), len(READERS), 2) or draws < 1:
        raise ValueError('need aligned joint scores for every arm and reader')
    diff = scores[:, :, 1] - scores[:, :, 0]
    effect = diff[:, 1:] - diff[:, :1]
    n = int(counts.sum())
    estimates = counts @ effect / n
    values = np.empty((draws, effect.shape[1]))
    rng = np.random.Generator(np.random.PCG64(seed))
    step = max(1, min(512, 1_000_000 // len(counts)))
    probabilities = counts / n
    for start in range(0, draws, step):
        block = values[start:start + step]
        # One multiplicity per joint query path, *not* independent draws per reader.
        weights = rng.multinomial(n, probabilities, size=len(block))
        np.einsum('ij,jk->ik', weights, effect, out=block)
    values /= n
    intervals = np.quantile(values, [.025, .975], axis=0, method='linear', overwrite_input=True)
    return {reader: {'interaction': float(estimates[j]), 'ci95': intervals[:, j].tolist()}
            for j, reader in enumerate(READERS[1:])}


def selected(data, analysis):
    """Use the validated grid, retaining cross-depth and cross-reader dependence."""
    depths = list(DEPTHS) * (len(CHECKPOINTS) * len(READERS))
    counts, paths = unpack(data['rows'], depths)
    paths = paths.reshape(len(counts), len(CHECKPOINTS), len(READERS), len(DEPTHS), 2)
    ranks = paths[:, CHECKPOINTS.index('selected')]
    group = analysis['cells']
    delta = interactions(counts, DISCOUNT[ranks[:, :, -1]])
    breakdown = {}
    for reader in READERS[1:]:
        j = READERS.index(reader)
        last = group[f'selected/{reader}/{DEPTHS[-1]}']
        native = group[f'selected/native/{DEPTHS[-1]}']
        same(delta[reader]['interaction'], last['delta']['ndcg10'] - native['delta']['ndcg10'])
        breakdown[reader] = {}
        for i, arm in enumerate(('fresh', 'masked')):
            y = ranks[:, j, :, i]
            key = ('base', 'challenger')[i]
            steps = {}
            for a, b in [*zip(range(len(DEPTHS)-1), range(1, len(DEPTHS))), (0, len(DEPTHS)-1)]:
                start, end = DEPTHS[a], DEPTHS[b]
                row = transition(counts, y[:, a], y[:, b])
                before = group[f'selected/{reader}/{start}'][key]
                after = group[f'selected/{reader}/{end}'][key]
                same(row['net'], after['ndcg10'] - before['ndcg10'])
                same(row['newly_covered'] / data['queries'], after['recall'] - before['recall'])
                steps[f'{start}:{end}'] = row
            *adjacent, total = steps.values()
            same(total['net'], sum(s['net'] for s in adjacent))
            same(total['newly_covered'], sum(s['newly_covered'] for s in adjacent))
            breakdown[reader][arm] = steps
    return {'schema': 'shortlist_effects/1', 'queries': int(counts.sum()), 'depth': DEPTHS[-1],
            'draws': 50_000, 'seed': 20261216, 'reranked_minus_native': delta, 'expansion': breakdown}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    data = json.loads(parser.parse_args().prefix.read_bytes())
    if data['schema'] != 'prefix_grid/1':
        parser.error('expected a prefix_grid/1 count file')
    print(json.dumps(selected(data, replay(data)), allow_nan=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
