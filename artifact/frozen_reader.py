"""Fit fixed readers on screened TRAIN links; score one positive per query.

Usage: python -IB artifact/frozen_reader.py train.npz evaluation.npz --target-source mldr_en
The input contract is array-only; this program neither selects checkpoints nor
checks overlap between partitions. Screen families and feature provenance first.
"""

import argparse
from collections import Counter
import json
from math import fsum, log2
from pathlib import Path

import numpy as np


def directions(matrix):
    if matrix.ndim != 2 or not all(matrix.shape) or matrix.dtype.kind != 'f':
        raise ValueError('expected a nonempty floating-point matrix')
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError('a row is nonfinite or has no direction')
    return matrix / lengths


def _index(values, end):
    if (values.ndim != 1 or not values.size or values.dtype.kind not in 'iu'
            or values.min() < 0 or values.max() >= end):
        raise ValueError('invalid document row')


def solve(gram, cross):
    """Minimize weighted mean ||d R - q||² + ||R||²_F / dimension, with or without R'R=I."""
    dim = len(gram)
    u, singular, vt = np.linalg.svd(cross, full_matrices=False)
    orthogonal = u @ vt  # Reflections allowed; the penalty is constant here.
    eye = np.eye(dim)
    lhs = gram + eye / dim
    ridge = np.linalg.solve(lhs, cross)
    err = np.linalg.norm(orthogonal.T @ orthogonal - eye)
    residual = np.linalg.norm(lhs @ ridge - cross)
    if (err > 1e-10 or abs(np.sum(orthogonal * cross) - singular.sum()) > 1e-10
            or not np.isfinite(ridge).all() or residual > 1e-10):
        raise ArithmeticError('reader solve failed its orthogonal or linear optimality check')
    return {'orthogonal': orthogonal, 'ridge': ridge}, {
        'cross_rank': int((singular > dim * np.finfo(singular.dtype).eps * singular[0]).sum()),
        'orthogonality_error': float(err), 'normal_equation_residual': float(residual)}


def fit(documents, queries, positive_indices, positive_offsets, sources, target_source, seed=20261216):
    """Fit six maps without access to evaluation features or judgments."""
    if documents.dtype.kind != 'f' or queries.dtype.kind != 'f':
        raise ValueError('training matrices must be floating point')
    x, y = (directions(a.astype(np.float64, copy=False)) for a in (documents, queries))
    if x.shape[1] != y.shape[1] or sources.shape != (len(y),) or sources.dtype.kind != 'U' or (sources == '').any():
        raise ValueError('training axes disagree or source labels are missing')
    _index(positive_indices, len(x))
    if (positive_offsets.shape != (len(y) + 1,) or positive_offsets.dtype.kind not in 'iu'
            or positive_offsets[0] != 0 or positive_offsets[-1] != len(positive_indices)
            or (positive_offsets[1:] <= positive_offsets[:-1]).any()):
        raise ValueError('one nonempty positive set is required per training query')
    indices = positive_indices.astype(np.intp, copy=False)
    offsets = positive_offsets.astype(np.intp, copy=False)
    positive = []
    for i, j in zip(offsets[:-1], offsets[1:], strict=True):
        docs = set(indices[i:j])
        if len(docs) != j-i:
            raise ValueError('duplicate within-query positive')
        positive.append(docs)
    other = sources != target_source
    if not other.any() or other.all():
        raise ValueError('target and non-target training sources are both required')
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = np.empty(len(y), dtype=np.intp)
    for label in np.unique(sources):
        order = rng.permutation(np.flatnonzero(sources == label))
        if len(order) < 2:
            raise ValueError('within-source shuffle needs at least two queries per source')
        perm[order] = np.roll(order, 1)
    audit = {'training_queries': len(y), 'positive_pairs': len(indices), 'dimension': x.shape[1],
             'excluding_target_queries': int(other.sum()), 'seed': seed,
             'shuffled_shared_positive': sum(not docs.isdisjoint(positive[j])
                                             for docs, j in zip(positive, perm, strict=True))}
    # Each query splits its unit of mass among its positives. Use individual
    # outer products in the Gram matrix, not the outer product of their mean.
    counts = np.diff(offsets)
    totals = np.add.reduceat(x[indices], offsets[:-1], axis=0)
    maps = {}
    for keep, labels in [(np.ones(len(y), bool), ('paired', 'within_source')),
                         (other, ('excluding_target',))]:
        mass = keep / (counts * int(keep.sum()))
        weights = np.bincount(indices, weights=np.repeat(mass, counts), minlength=len(x))
        gram = x.T @ (x * weights[:, None])
        weighted = totals * mass[:, None]
        for label in labels:
            cross = weighted.T @ (y[perm] if label == 'within_source' else y)
            pair, audit[label] = solve(gram, cross)
            maps.update({f'{label}/{kind}': matrix for kind, matrix in pair.items()})
    return maps, audit


def scored_blocks(documents, queries, mapping=None):
    """Yield FP32 scores in document blocks. No quantization or candidate pruning."""
    q = directions(queries.astype(np.float32, copy=False))
    transform = None if mapping is None else mapping.astype(np.float32, copy=False)
    for start in range(0, len(documents), 4096):
        d = documents[start:start + 4096].astype(np.float32, copy=False)
        if transform is not None:
            d = d @ transform
        yield start, q @ directions(d).T


def ranks(documents, document_ids, queries, targets, mapping=None):
    """Exact singleton rank; higher score, then lexicographically larger ID first."""
    if (documents.ndim != 2 or documents.dtype.kind != 'f' or queries.ndim != 2
            or queries.dtype.kind != 'f' or not len(queries) or len(queries) != len(targets)
            or queries.shape[1] != documents.shape[1] or document_ids.shape != (len(documents),)
            or document_ids.dtype.kind != 'U' or (document_ids == '').any()):
        raise ValueError('invalid evaluation axes')
    _index(targets, len(documents))
    order = np.argsort(document_ids)
    if (document_ids[order[:-1]] == document_ids[order[1:]]).any():
        raise ValueError('duplicate candidate ID')
    tie = np.empty_like(order)
    tie[order] = np.arange(len(order))
    result = np.empty(len(targets), dtype=np.int64)
    # Limit the score matrix to about 160 MB on the paper corpus. The gold
    # score comes from the same multiplication as every competitor score.
    block = max(1, 40_000_000 // len(documents))
    for start in range(0, len(queries), block):
        batch = queries[start:start+block]
        scores = np.empty((len(batch), len(documents)), dtype=np.float32)
        for j, values in scored_blocks(documents, batch, mapping):
            scores[:, j:j+values.shape[1]] = values
        for i, row in enumerate(scores, start):
            idx = targets[i]
            result[i] = (1 + np.count_nonzero(row > row[idx])
                         + np.count_nonzero(tie[row == row[idx]] > tie[idx]))
    return result


def metrics(rank):
    return {'nDCG@10': fsum(1/log2(int(r)+1) for r in rank if r <= 10) / len(rank),
            'RR@100': fsum(1/int(r) for r in rank if r <= 100) / len(rank),
            **{f'R@{k}': float((rank <= k).mean()) for k in (10, 100, 1000)}}


def histogram(left, right, depth=1000):
    """Counts only; zero denotes absence from a prefix, never rank zero."""
    counts = Counter((int(a) if a <= depth else 0, int(b) if b <= depth else 0)
                     for a, b in zip(left, right, strict=True))
    return [[count, a, b] for (a, b), count in sorted(counts.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train', type=Path)
    p.add_argument('evaluation', type=Path)
    p.add_argument('--target-source', required=True)
    p.add_argument('--seed', type=int, default=20261216)
    args = p.parse_args()
    try:
        with np.load(args.train, allow_pickle=False) as f:
            maps, audit = fit(f['documents'], f['queries'], f['positive_indices'], f['positive_offsets'],
                              f['sources'], args.target_source, args.seed)
        with np.load(args.evaluation, allow_pickle=False) as f:
            test = tuple(f[k] for k in ('documents', 'document_ids', 'queries', 'targets'))
        rows = {name: ranks(*test, matrix) for name, matrix in {'identity': None, **maps}.items()}
        print(json.dumps({'fit': audit, 'queries': len(test[2]), 'candidates': len(test[0]),
                          'metrics': {k: metrics(v) for k, v in rows.items()},
                          'paired_ranks': {'depth': 1000, 'rows': histogram(
                              rows['paired/orthogonal'], rows['paired/ridge'])}}, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, ArithmeticError, np.linalg.LinAlgError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
