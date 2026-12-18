"""Rescore nested shortlists and summarize one-positive queries without storing IDs.

Ranks are one-based; 0 means the positive was not a candidate. In a compressed
path, 11 means present but below the top ten, not necessarily at rank eleven.
"""

from collections import Counter
from math import log2

import numpy as np


def rerank(documents, scores, target, depths):
    """Return the positive rank and top ten inside each original prefix.

    `documents` is in the first-stage order. Scores must be aligned with it.
    Break exact ties by *descending* ID, never by the first-stage rank.
    """
    if (documents.ndim != 1 or documents.dtype.kind != 'U' or not len(documents)
            or (documents == '').any() or len(set(documents)) != len(documents)
            or scores.shape != documents.shape or scores.dtype.kind != 'f'
            or not np.isfinite(scores).all()):
        raise ValueError('need distinct document IDs with finite floating-point scores')
    # One sort is sufficient: restricting the output of a total order to the
    # original prefix preserves that prefix's standalone order.
    order = np.lexsort((documents, scores))[::-1]
    result = {}
    for depth in depths:
        if type(depth) is not int or not 1 <= depth <= len(order) or depth in result:
            raise ValueError('invalid or duplicate prefix depth')
        inside = order[order < depth]
        at = np.flatnonzero(documents[inside] == target)
        result[depth] = (int(at[0]) + 1 if at.size else 0, inside[:10])
    return result


def compress(columns):
    """Group equal rank paths, retaining dependence across readers and depths.

    Input: iterable of (depth, base_ranks, challenger_ranks) with a single
    common query order. Each output row is [frequency, interleaved path].
    """
    pairs = []
    for depth, base, challenger in columns:
        if type(depth) is not int or depth < 10:
            raise ValueError('depth must be an integer of at least ten')
        for ranks in (base, challenger):
            v = np.asarray(ranks)
            if (v.ndim != 1 or v.dtype.kind not in 'iu' or not len(v)
                    or v.min() < 0 or v.max() > depth):
                raise ValueError('rank outside its prefix')
            pairs.append(np.minimum(v, 11))
    if not pairs:
        raise ValueError('empty grid')
    paths = Counter(map(tuple, np.stack(pairs, axis=1).tolist()))
    return [[count, list(key)] for key, count in sorted(paths.items())]


def unpack(rows, depths):
    """Validate the count table before deriving margins or a simultaneous band."""
    if not depths or any(type(d) is not int or d < 10 for d in depths):
        raise ValueError('invalid depths')
    counts = Counter()
    limits = [min(d, 11) for d in depths for _ in range(2)]
    for count, path in rows:
        if (type(count) is not int or count < 1 or len(path) != len(limits)
                or any(type(r) is not int or not 0 <= r <= m for r, m in zip(path, limits, strict=True))):
            raise ValueError('invalid frequency or path')
        counts[tuple(path)] += count
    if not counts:
        raise ValueError('empty path distribution')
    ordered = sorted(counts)
    return np.array([counts[p] for p in ordered], dtype=np.int64), np.asarray(ordered, dtype=np.int8).reshape(len(ordered), -1, 2)


def common_band(counts, paths, *, draws=50_000, seed=20261216):
    """95th percentile of the maximum absolute centered nDCG@10 difference.

    Use a common vector of query multiplicities for all columns on each draw.
    Aggregating identical paths is distributionally exact. This is conditional
    on the fixed runs, not on independent retraining or reselecting checkpoints.
    """
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError('invalid bootstrap draws or seed')
    discount = np.array([0., *(1 / log2(r + 1) for r in range(1, 11)), 0.])
    effects = discount[paths[:, :, 1]] - discount[paths[:, :, 0]]
    n = int(counts.sum())
    prob = counts / n
    means = prob @ effects
    rng = np.random.Generator(np.random.PCG64(seed))
    maxima = np.empty(draws)
    chunk = max(1, min(1024, 1_000_000 // (len(counts) + len(means))))
    for i in range(0, draws, chunk):
        out = maxima[i:i + chunk]
        samples = rng.multinomial(n, prob, size=len(out)) @ effects
        samples /= n
        samples -= means
        np.abs(samples, out=samples)
        np.max(samples, axis=1, out=out)
    return {'draws': draws, 'seed': seed, 'contrasts': len(means),
            'half_width': float(np.quantile(maxima, .95, method='linear', overwrite_input=True))}
