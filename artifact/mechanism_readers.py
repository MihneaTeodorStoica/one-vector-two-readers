"""Compare five frozen document roots on one aligned singleton-judgment axis.

python -IB artifact/mechanism_readers.py DIRECTORY --target-source mldr_en

Use evaluate_grid's screened axes.npz and train-ROOT.npy / dev-ROOT.npy
layout, with ROOTS below. Each anonymous row is [frequency, path] in ROOTS
order, then MAPS order within each root. Ranks 1..100 are exact, 101 means
101..1000 and 0 means deeper. A label method:A-B always reports A minus B.
The common 95% half-width applies to all 49 nDCG@10 differences together.
"""

import argparse
from collections import Counter
from itertools import product
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_reader as reader
from evaluate_grid import _matrix, load_axes
from judgment_sensitivity import DISCOUNTS
from prefix_grid import common_band
from reader_replay import MAPS, marginal

ROOTS = ('weighted', 'fresh', 'end', 'residual', 'positions')
PAIRS = (('positions', 'end'), ('residual', 'end'), ('end', 'fresh'),
         ('positions', 'fresh'), ('end', 'weighted'), ('positions', 'weighted'),
         ('residual', 'weighted'))
COLUMNS = {cell: i for i, cell in enumerate(product(ROOTS, MAPS))}


def replay(rows, *, draws=50_000):
    """Recalculate metrics and paired effects without reconstructing query order."""
    groups = Counter()
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise ValueError('expected [frequency, path]')
        count, path = row
        if (type(count) is not int or count < 1 or not isinstance(path, (list, tuple))
                or len(path) != len(COLUMNS)
                or any(type(r) is not int or not 0 <= r <= 101 for r in path)):
            raise ValueError('invalid frequency or rank path')
        groups[tuple(path)] += count
    n = groups.total()
    if not 1 <= n <= np.iinfo(np.int64).max:
        raise ValueError('invalid query count')
    ordered = sorted(groups)
    counts = np.array([groups[p] for p in ordered], dtype=np.int64)
    metrics = {root: {} for root in ROOTS}
    for (root, method), i in COLUMNS.items():
        metrics[root][method] = marginal(((p[i], groups[p]) for p in ordered), n)

    # Keep the common full-path groups and their order when clipping for nDCG.
    pairs = {f'{m}:{a}-{b}': (COLUMNS[b, m], COLUMNS[a, m]) for m in MAPS for a, b in PAIRS}
    paths = np.minimum(np.asarray(ordered, dtype=np.int8), 11)[:, list(pairs.values())]
    discount = np.array([0., *DISCOUNTS, 0.])
    paired = {}
    for label, (base, challenger) in zip(pairs, paths.transpose(1, 2, 0), strict=True):
        effects = discount[challenger] - discount[base]
        wins = int(counts[effects > 0].sum())
        losses = int(counts[effects < 0].sum())
        paired[label] = {'delta_ndcg10': fsum(counts * effects) / n,
                         'wins': wins, 'ties': n - wins - losses, 'losses': losses}
    return {'queries': n, 'metrics': metrics, 'paired': paired,
            'band': common_band(counts, paths, draws=draws, seed=20261217)}


def evaluate(directory, target_source, *, observe=None, draws=50_000):
    """Fit and score each export; optionally inspect its full ranks before binning."""
    directory = Path(directory)
    data = load_axes(directory)
    train = tuple(data[k] for k in ('train_queries', 'positive_indices', 'positive_offsets', 'sources'))
    dev = tuple(data[k] for k in ('document_ids', 'queries', 'targets'))
    t, d, h = len(data['train_document_ids']), len(dev[0]), dev[1].shape[1]
    fits = {}
    paths = np.empty((len(dev[1]), len(COLUMNS)), dtype=np.int8)
    for root in ROOTS:
        maps, fits[root] = reader.fit(_matrix(directory / f'train-{root}.npy', (t, h)),
                                      *train, target_source, seed=20261216)
        docs = _matrix(directory / f'dev-{root}.npy', (d, h))
        for method in MAPS:
            matrix = None if method == 'identity' else maps[method]
            ranks = reader.ranks(docs, *dev, matrix)
            if observe is not None:
                observe(root, method, docs, dev, matrix, ranks)
            paths[:, COLUMNS[root, method]] = np.where(ranks > 1000, 0, np.minimum(ranks, 101))
    groups = Counter(map(tuple, paths.tolist()))
    rows = [[count, list(path)] for path, count in sorted(groups.items())]
    return {'schema': 'mechanism_readers/1', 'candidates': d, 'training': dict(Counter(train[-1].tolist())),
            'training_documents': t, 'training_positives': len(train[1]), 'fits': fits,
            'rows': rows, **replay(rows, draws=draws)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('directory', type=Path)
    p.add_argument('--target-source', required=True)
    args = p.parse_args()
    try:
        print(json.dumps(evaluate(args.directory, args.target_source), allow_nan=False, sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        p.error(str(error))
