"""Paired-reader sensitivity to incomplete TRAIN eligibility, not another split.

python -IB artifact/reader_eligibility.py fit DIRECTORY SELECTION.npz
python -IB artifact/reader_eligibility.py check RESULTS.json

DIRECTORY uses mechanism_readers.py's axes and matrices. Also supply the
separately authenticated train_query_ids.npy in the feature matrix order.
SELECTION is the private output of reader_screen.py. See docs/inputs.md.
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
from mechanism_readers import COLUMNS, PAIRS, ROOTS
from reader_replay import marginal, same
from reader_stability import moments

METHODS = ('orthogonal', 'ridge')
SCREENS = ('screened', 'explicit')
CELLS = tuple(product(ROOTS, METHODS))
INDEX = {cell: i for i, cell in enumerate(CELLS)}
SEED = 20261217


def _half_width(values, counts, draws):
    n = counts.sum()
    p = counts / n
    means = p @ values
    rng = np.random.Generator(np.random.PCG64(SEED))
    maximum = np.empty(draws)
    chunk = max(1, min(1024, 1_000_000 // (len(p) + len(means))))
    for i in range(0, draws, chunk):
        block = maximum[i:i+chunk]
        deviations = rng.multinomial(n, p, size=len(block)) @ values / n - means
        np.abs(deviations, out=deviations)
        np.max(deviations, axis=1, out=block)
    return float(np.quantile(maximum, .95, method='linear', overwrite_input=True))


def replay(rows, *, draws=50_000):
    """Retain within-query dependence for differences of paired differences."""
    groups = Counter()
    for count, path in rows:
        if (type(count) is not int or count < 1 or len(path) != 2 * len(CELLS)
                or any(type(r) is not int or not 0 <= r <= 101 for r in path)):
            raise ValueError('invalid joint frequency or rank bin')
        groups[tuple(path)] += count
    n = groups.total()
    if not 0 < n <= np.iinfo(np.int64).max or type(draws) is not int or draws < 1:
        raise ValueError('invalid query count or draw count')
    paths = sorted(groups)
    counts = np.asarray([groups[k] for k in paths], dtype=np.int64)
    metrics = {name: {root: {} for root in ROOTS} for name in SCREENS}
    for offset, name in enumerate(SCREENS):
        for i, (root, method) in enumerate(CELLS, offset * len(CELLS)):
            metrics[name][root][method] = marginal(((k[i], groups[k]) for k in paths), n)
    discounts = np.array([0., *DISCOUNTS, 0.])
    gains = discounts[np.minimum(np.asarray(paths, dtype=np.int8), 11)].reshape(len(paths), 2, len(CELLS))
    columns = {}
    for method in METHODS:
        for a, b in PAIRS:
            key = f'{method}:{a}-{b}'
            gaps = gains[:, :, INDEX[a, method]] - gains[:, :, INDEX[b, method]]
            columns['explicit/' + key] = gaps[:, 1]
            columns['change/' + key] = gaps[:, 1] - gaps[:, 0]
    effects = {}
    for label, x in columns.items():
        wins, losses = int(counts[x > 0].sum()), int(counts[x < 0].sum())
        effects[label] = dict(delta_ndcg10=fsum(x * counts) / n, wins=wins, losses=losses, ties=n-wins-losses)
    width = _half_width(np.column_stack(list(columns.values())), counts, draws)
    return dict(queries=n, metrics=metrics, effects=effects,
                band=dict(contrasts=len(columns), draws=draws, seed=SEED, half_width=width))


def compare_with_original(result, original):
    """Require the entire grouped baseline history, not just similar means."""
    cols = [COLUMNS[root, 'paired/' + method] for root, method in CELLS]
    expected, actual = Counter(), Counter()
    for count, path in original['rows']:
        expected[tuple(path[i] for i in cols)] += count
    for count, path in result['rows']:
        actual[tuple(path[:len(cols)])] += count
    if actual != expected:
        raise ValueError('the common queries do not reproduce the original paired-reader paths')
    for method in METHODS:
        for a, b in PAIRS:
            key = f'{method}:{a}-{b}'
            before = original['paired']['paired/' + key]['delta_ndcg10']
            after = result['effects']['explicit/' + key]['delta_ndcg10']
            same(after - before, result['effects']['change/' + key]['delta_ndcg10'])


def training_subset(data, selection, train_ids):
    """Return all positive links for retained queries, indexed on the original documents."""
    fixed = {'sources', 'train_document_ids', 'positive_indices', 'positive_offsets'}
    if set(selection) != fixed | {'train_query_ids', 'explicit'}:
        raise ValueError('unexpected selection fields')
    if any(not np.array_equal(data[k], selection[k]) for k in fixed):
        raise ValueError('screen differs from document, source or positive axes')
    n = len(data['train_queries'])
    keep = selection['explicit']
    if (train_ids.shape != (n,) or train_ids.dtype.kind != 'U' or len(set(train_ids)) != n
            or not np.array_equal(train_ids, selection['train_query_ids'])):
        raise ValueError('screen differs from TRAIN query order')
    if keep.dtype != np.bool_ or keep.shape != (n,) or int(keep.sum()) < 2:
        raise ValueError('expected an explicit flag per query and at least two eligible queries')
    starts, edges = data['positive_offsets'], data['positive_indices']
    if (starts.shape != (n+1,) or edges.ndim != 1 or starts.dtype.kind not in 'iu' or edges.dtype.kind not in 'iu'
            or starts[0] != 0 or starts[-1] != len(edges) or (starts[1:] <= starts[:-1]).any()):
        raise ValueError('invalid TRAIN links')
    counts = np.diff(starts.astype(np.intp, copy=False))
    indices = edges[np.repeat(keep, counts)]
    offsets = np.r_[0, counts[keep].cumsum()]
    return data['train_queries'][keep], indices, offsets, dict(Counter(data['sources'][keep].tolist()))


def evaluate(directory, selection, train_ids, *, baseline=None, observe=None, draws=50_000):
    """A supplied baseline is an authenticated matrix of original, unbinned ranks."""
    directory = Path(directory)
    data = load_axes(directory)
    q, edges, offsets, sources = training_subset(data, selection, train_ids)
    dev = tuple(data[k] for k in ('document_ids', 'queries', 'targets'))
    n, dim = dev[1].shape
    train_shape = len(data['train_document_ids']), dim
    raw = np.empty((n, 2 * len(CELLS)), dtype=np.int64)
    fits = {}
    if baseline is not None:
        if (baseline.shape != (n, len(CELLS)) or baseline.dtype.kind not in 'iu'
                or baseline.min() < 1 or baseline.max() > len(dev[0])):
            raise ValueError('invalid original ranks')
        raw[:, :len(CELLS)] = baseline
    for root in ROOTS:
        train = _matrix(directory / f'train-{root}.npy', train_shape)
        docs = _matrix(directory / f'dev-{root}.npy', (len(dev[0]), dim))
        for i, label in enumerate(SCREENS):
            if i == 0 and baseline is not None:
                continue
            train_args = ((data['train_queries'], data['positive_indices'], data['positive_offsets'])
                          if i == 0 else (q, edges, offsets))
            gram, cross, _, _ = moments(train, *train_args)
            operators, info = reader.solve(gram, cross)
            if i == 1:
                fits[root] = info
            for method in METHODS:
                matrix = operators[method]
                ranks = reader.ranks(docs, *dev, matrix)
                if observe:
                    observe(label, root, method, docs, dev, matrix, ranks)
                raw[:, i * len(CELLS) + INDEX[root, method]] = ranks
    bins = np.where(raw > 1000, 0, np.minimum(raw, 101))
    groups = Counter(map(tuple, bins.tolist()))
    rows = [[count, list(key)] for key, count in sorted(groups.items())]
    return dict(schema='reader_eligibility/1', candidates=len(dev[0]), training=sources, training_positives=len(edges),
                training_documents=len(np.unique(edges)), fits=fits, rows=rows, **replay(rows, draws=draws))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('fit')
    fit.add_argument('directory', type=Path)
    fit.add_argument('selection', type=Path)
    commands.add_parser('check').add_argument('file', type=Path)
    args = parser.parse_args()
    try:
        if args.command == 'fit':
            ids = np.load(args.directory / 'train_query_ids.npy', allow_pickle=False)
            with np.load(args.selection, allow_pickle=False) as selection:
                if len(selection.files) != len(set(selection.files)):
                    raise ValueError('duplicate selection fields')
                result = evaluate(args.directory, selection, ids)
        else:
            record = json.loads(args.file.read_bytes())
            same(record['schema'], 'reader_eligibility/1')
            result = replay(record['rows'])
            for k, value in result.items():
                same(value, record[k])
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, np.linalg.LinAlgError):
        parser.error('inconsistent reader evidence or invalid aligned inputs')


if __name__ == '__main__':
    main()
