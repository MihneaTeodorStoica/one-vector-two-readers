"""Post hoc challenge to the observed masked/fresh frozen-reader reversal.

python -IB artifact/reader_stability.py fit ROOT_DIRECTORY
python -IB artifact/reader_stability.py check results/stability.json

Use the evaluate_grid axes and the weighted, fresh and masked exports. No map
is selected. Centered cosines change both coordinate origins using TRAIN only.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_grid
import frozen_reader as reader
from reader_replay import same

ROOTS = ('weighted', 'fresh', 'masked')
ORIGINS = ('original', 'centered')
SCALES = (0.1, 1, 10)
MAPS = ('polar', 'flip', *(f'ridge_{s}' for s in SCALES))
SEED = 20261216


def moments(documents, queries, indices, offsets):
    """Unit mass per query, split among its positives. No DEV matrices here."""
    if (documents.dtype.kind != 'f' or queries.dtype.kind != 'f' or documents.ndim != 2
            or queries.ndim != 2 or queries.shape[1] != documents.shape[1] or queries.shape[1] < 2):
        raise ValueError('incompatible training vectors')
    x, y = (reader.directions(a.astype(np.float64, copy=False)) for a in (documents, queries))
    if (indices.dtype.kind not in 'iu' or indices.ndim != 1 or offsets.dtype.kind not in 'iu'
            or offsets.shape != (len(y)+1,) or offsets[0] != 0 or offsets[-1] != indices.size
            or (offsets[1:] <= offsets[:-1]).any() or indices.min() < 0 or indices.max() >= len(x)):
        raise ValueError('invalid positive axis')
    indices, offsets = indices.astype(np.intp, copy=False), offsets.astype(np.intp, copy=False)
    if any(len(set(indices[a:b])) != b-a for a, b in zip(offsets[:-1], offsets[1:], strict=True)):
        raise ValueError('repeated positive link')
    counts = np.diff(offsets)
    mass = 1 / (counts * len(y))
    weights = np.bincount(indices, weights=np.repeat(mass, counts), minlength=len(x))
    totals = np.add.reduceat(x[indices], offsets[:-1], axis=0)
    gram = x.T @ (x * weights[:, None])
    cross = (totals * mass[:, None]).T @ y
    return gram, cross, weights @ x, y.mean(axis=0)


def variants(gram, cross):
    """The parity flip is exactly optimal only when the least singular value is zero."""
    dim = len(gram)
    eye = np.eye(dim)
    u, s, vt = np.linalg.svd(cross, full_matrices=False)
    maps = {'polar': u @ vt}
    u[:, -1] *= -1
    maps['flip'] = u @ vt
    errors = {}
    for key, op in maps.items():
        expected = s.sum() - (2*s[-1] if key == 'flip' else 0)
        errors[key] = float(np.linalg.norm(op.T @ op - eye))
        if abs(np.sum(op * cross) - expected) > 1e-10:
            raise ArithmeticError('orthogonal objective mismatch')
    for scale in SCALES:
        name = f'ridge_{scale}'
        lhs = gram + (scale / dim) * eye
        maps[name] = np.linalg.solve(lhs, cross)
        errors[name] = float(np.linalg.norm(lhs @ maps[name] - cross))
    if not all(np.isfinite(v) and v < 1e-10 for v in errors.values()):
        raise ArithmeticError('orthogonality or normal-equation residual too large')
    return maps, dict(cross_rank=int((s > dim * np.finfo(s.dtype).eps * s[0]).sum()),
                      singular_extremes=s[[0, -2, -1]].tolist(), flip_objective_cost=4*float(s[-1]), residual=errors)


def summarize(rows, n, *, draws=50_000):
    """Resample entire query paths, including both readers in each gap change."""
    width = len(ROOTS) * len(ORIGINS) * len(MAPS)
    cells = Counter()
    for count, path in rows:
        if (type(count) is not int or count < 1 or len(path) != width
                or any(type(r) is not int or not 0 <= r <= 11 for r in path)):
            raise ValueError('bad rank-path frequency or bin')
        cells[tuple(path)] += count
    if type(n) is not int or n < 1 or cells.total() != n:
        raise ValueError('rank paths do not cover the queries')
    order = sorted(cells)
    p = np.array([cells[k] for k in order]) / n
    ranks = np.array(order).reshape(len(p), len(ROOTS), len(ORIGINS), len(MAPS))
    discount = np.r_[0., 1/np.log2(np.arange(2, 12)), 0.]
    gains = discount[ranks]
    scores = {}
    for i, root in enumerate(ROOTS):
        for j, origin in enumerate(ORIGINS):
            for k, method in enumerate(MAPS):
                scores[f'{root}/{origin}/{method}'] = {
                    'ndcg10': float(p @ gains[:, i, j, k]),
                    'recall1000': float(p @ (ranks[:, i, j, k] != 0))}
    gaps = gains[:, 2] - gains[:, 1]
    effects = {f'{origin}/{m}': gaps[:, j, k] for j, origin in enumerate(ORIGINS) for k, m in enumerate(MAPS)}
    for j, origin in enumerate(ORIGINS):
        for k, method in enumerate(MAPS[2:], start=2):
            effects[f'{origin}/{method}-polar'] = gaps[:, j, k] - gaps[:, j, 0]
    values = np.column_stack(list(effects.values()))
    means = p @ values
    samples = np.empty((draws, len(effects)))
    rng = np.random.Generator(np.random.PCG64(SEED))
    for first in range(0, draws, 1024):
        out = samples[first:first+1024]
        out[:] = rng.multinomial(n, p, size=len(out)) @ values / n
    low, high = np.quantile(samples, [.025, .975], axis=0, method='linear')
    width = np.quantile(np.abs(samples-means).max(axis=1), .95, method='linear')
    return dict(scores=scores, contrasts={key: dict(delta=float(means[i]), ci95=[float(low[i]), float(high[i])])
                                        for i, key in enumerate(effects)},
                common_half_width=float(width), draws=draws, seed=SEED)


def evaluate(directory, *, observe=None, draws=50_000):
    directory = Path(directory)
    data = evaluate_grid.load_axes(directory)
    train, queries = data['train_queries'], data['queries']
    ids, targets = data['document_ids'], data['targets']
    t, d, h = len(data['train_document_ids']), len(ids), train.shape[1]
    if queries.dtype.kind != 'f' or not np.allclose(np.linalg.norm(queries, axis=1), 1., atol=2e-5, rtol=0):
        raise ValueError('expected unit DEV queries before centering')
    fitted, bins = {}, []
    for root in ROOTS:
        x = evaluate_grid._matrix(directory / f'train-{root}.npy', (t, h))
        docs = evaluate_grid._matrix(directory / f'dev-{root}.npy', (d, h))
        for first in range(0, d, 8192):
            lengths = np.linalg.norm(docs[first:first+8192], axis=1)
            if not np.allclose(lengths, 1., atol=2e-5, rtol=0):
                raise ValueError('expected unit DEV documents before centering')
        gram, cross, mx, my = moments(x, train, data['positive_indices'], data['positive_offsets'])
        fitted[root] = {k: dict(mean_norm=float(np.linalg.norm(mu)), variance=float(1 - mu @ mu))
                        for k, mu in [('documents', mx), ('queries', my)]}
        for origin in ORIGINS:
            source, q = docs, queries
            if origin == 'centered':
                gram -= np.outer(mx, mx)
                cross -= np.outer(mx, my)
                source, q = docs - mx.astype('f4'), queries - my.astype('f4')
            maps, fitted[root][origin] = variants(gram, cross)
            for method in MAPS:
                op = maps[method]
                ranks = reader.ranks(source, ids, q, targets, op)
                if observe is not None:
                    observe(root, origin, method, source, ids, q, targets, op, ranks)
                bins.append(np.where(ranks > 1000, 0, np.minimum(ranks, 11)))
            del source, maps
    histogram = Counter(map(tuple, np.column_stack(bins).tolist()))
    rows = [[count, list(key)] for key, count in sorted(histogram.items())]
    return dict(schema='reader_stability/1', queries=len(queries), candidates=d, training_queries=len(train),
                training_links=len(data['positive_indices']), dimension=h, fits=fitted, rows=rows,
                analysis=summarize(rows, len(queries), draws=draws))


def replay(report):
    same(report['schema'], 'reader_stability/1')
    result = summarize(report['rows'], report['queries'])
    same(result, report['analysis'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fit', 'check'))
    p.add_argument('path', type=Path)
    args = p.parse_args()
    try:
        result = evaluate(args.path) if args.action == 'fit' else replay(json.loads(args.path.read_bytes()))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
