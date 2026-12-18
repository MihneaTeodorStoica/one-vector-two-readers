"""Evaluate five fixed document exports on one aligned singleton-judgment axis.

python -IB artifact/evaluate_grid.py DIRECTORY --target-source mldr_en

DIRECTORY/axes.npz has Unicode train_document_ids[T], document_ids[D],
query_ids[Q], sources[N]; float train_queries[N,H], queries[Q,H]; and
integer positive_indices[P], positive_offsets[N+1], targets[Q]. TRAIN links
and targets index the respective document axes, from zero. Each root in
weighted, tree, flat, fresh, masked has two FP32 matrices: train-ROOT.npy
[T,H] and dev-ROOT.npy [D,H]. The order must match the common axes.

Only document-ID disjointness can be checked here. Callers must authenticate
the upstream overlap screen, feature provenance, row order and selections.
The output omits identifiers, fitted maps and raw ranks. It is not a privacy
or redistribution determination.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frozen_reader as reader
from reader_replay import MAPS, ROOTS, contrasts
from shortlist_contrast import analyze

FIELDS = {'train_document_ids', 'train_queries', 'positive_indices', 'positive_offsets', 'sources',
          'document_ids', 'query_ids', 'queries', 'targets'}


def load_axes(directory):
    with np.load(directory / 'axes.npz', allow_pickle=False) as archive:
        if set(archive.files) != FIELDS or len(archive.files) != len(FIELDS):
            raise ValueError('missing, extra or duplicate axis')
        data = {field: archive[field] for field in FIELDS}
    for key in ('train_document_ids', 'document_ids', 'query_ids'):
        ids = data[key]
        if (ids.dtype.kind != 'U' or ids.ndim != 1 or not ids.size or (ids == '').any()
                or len(set(ids)) != len(ids)):
            raise ValueError(f'expected unique nonempty IDs on {key}')
    if not set(data['train_document_ids']).isdisjoint(data['document_ids']):
        raise ValueError('TRAIN and evaluation documents overlap')
    train, dev, target = data['train_queries'], data['queries'], data['targets']
    if (train.ndim != 2 or dev.shape != (len(data['query_ids']), train.shape[1]) or not train.shape[1]
            or target.shape != (len(dev),) or target.dtype.kind not in 'iu' or target.min() < 0
            or target.max() >= len(data['document_ids'])):
        raise ValueError('inconsistent query or target axes')
    return data


def _matrix(path, shape):
    x = np.load(path, mmap_mode='r', allow_pickle=False)
    if x.dtype != np.float32 or x.shape != shape:
        raise ValueError('expected an aligned FP32 document matrix')
    return x


def summarize(ranks, *, draws=50_000):
    """Keep exact metric support while suppressing unneeded rank resolution."""
    marginal, metrics, paired, bins = {}, {}, {}, {}
    for root in ROOTS:
        marginal[root], metrics[root] = {}, {}
        for method in MAPS:
            raw = ranks[root][method]
            metrics[root][method] = reader.metrics(raw)
            # Exact RR to 100 and Recall to 1,000. Zero denotes a deeper rank.
            coded = np.where(raw > 1000, 0, np.minimum(raw, 101))
            marginal[root][method] = sorted([int(r), n] for r, n in Counter(coded).items())
            bins[root, method] = np.minimum(coded, 11)
    for label, base, challenger in contrasts():
        rows = reader.histogram(bins[base], bins[challenger])
        paired[label] = {'rows': rows, 'analysis': analyze(rows, 1000, draws=draws)}
    return {'metrics': metrics, 'marginal': marginal, 'paired': paired}


def evaluate(directory, target_source, *, observe=None):
    """Fit and score without tuning; optionally inspect each system locally."""
    directory = Path(directory)
    data = load_axes(directory)
    train = tuple(data[k] for k in ('train_queries', 'positive_indices', 'positive_offsets', 'sources'))
    dev = tuple(data[k] for k in ('document_ids', 'queries', 'targets'))
    t, d, h = len(data['train_document_ids']), len(dev[0]), dev[1].shape[1]
    fits, ranks = {}, {}
    for root in ROOTS:
        maps, fits[root] = reader.fit(_matrix(directory / f'train-{root}.npy', (t, h)), *train, target_source)
        docs = _matrix(directory / f'dev-{root}.npy', (d, h))
        ranks[root] = {}
        for method in MAPS:
            matrix = None if method == 'identity' else maps[method]
            values = reader.ranks(docs, *dev, matrix)
            if observe is not None:
                observe(root, method, docs, dev, matrix, values)
            ranks[root][method] = values
    return {'schema': 'frozen_readers/1', 'queries': len(dev[1]), 'candidates': d,
            'training': dict(Counter(train[-1].tolist())), 'training_documents': t,
            'training_positives': len(train[1]), 'fits': fits, **summarize(ranks)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('directory', type=Path)
    p.add_argument('--target-source', required=True)
    args = p.parse_args()
    try:
        print(json.dumps(evaluate(args.directory, args.target_source), allow_nan=False, sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        p.error(str(error))
