"""Evaluate fixed retrieval systems on a dated, multi-positive collection.

Usage: python -IB artifact/family_transfer.py INPUT_DIRECTORY
The catalog and queries are JSONL; aligned FP32 matrices are NPY. No training,
network, serialization of case IDs or checkpoint selection is performed here.
"""

import argparse
from datetime import date
import json
from math import fsum, log2
from pathlib import Path

import numpy as np


PROFILES = ('fresh', 'masked', 'k1')
SYSTEMS = (*PROFILES, 'fresh_k1', 'masked_k1')
METRICS = ('nDCG@10', 'RR@100', 'R@10', 'R@100', 'R@1000')
WEIGHTS = tuple(1 / log2(r + 1) for r in range(1, 11))


def _index(rows):
    positions = {}
    for i, row in enumerate(rows):
        key = row['id']
        if not isinstance(key, str) or not key or key in positions:
            raise ValueError('missing or duplicate record ID')
        positions[key] = i
    if not positions:
        raise ValueError('empty record table')
    return positions


def _day(value):
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError('dates must be ISO YYYY-MM-DD')
    return parsed.toordinal()


def eligible(query, positions, days):
    """Strictly earlier documents, excluding the query, its source and bans."""
    allowed = days < _day(query['date'])
    for doc in (query['id'], query['source_document_id'], *query['excluded_ids']):
        if doc in positions:
            allowed[positions[doc]] = False
    labels = query['positive_ids']
    grades = query.get('positive_grades', {})
    if (not labels or len(set(labels)) != len(labels)
            or any(d not in positions or not allowed[positions[d]] for d in labels)
            or any(d not in labels or g != 1 for d, g in grades.items())):
        raise ValueError('all positives must be unique, binary and eligible')
    return np.flatnonzero(allowed), {positions[d] for d in labels}


def _order(indices, scores, tie):
    return indices[np.lexsort((tie[indices], scores[indices]))[::-1][:1000]]


def _metrics(ranking, gold):
    found = [i for i, d in enumerate(ranking, 1) if d in gold]
    ideal = fsum(WEIGHTS[:len(gold)])
    discounted = {d: w / ideal for d, w in zip(ranking, WEIGHTS) if d in gold}
    return (fsum(discounted.values()), 1 / found[0] if found and found[0] <= 100 else 0.,
            *(sum(i <= k for i in found) / len(gold) for k in (10, 100, 1000))), discounted


def decompose(base, challenger, common):
    """Attribute gains to shared or exclusive *documents*, not whole queries."""
    shared = fsum(challenger.get(d, 0.) - base.get(d, 0.) for d in (base.keys() | challenger.keys()) & common)
    lost = -fsum(v for d, v in base.items() if d not in common)
    gained = fsum(v for d, v in challenger.items() if d not in common)
    return shared, lost, gained


def paired_families(delta, groups, *, draws=50_000, seed=20261216):
    """Resample families, retaining the query-macro estimand in every draw."""
    labels, index = np.unique(groups, return_inverse=True)
    if (delta.ndim != 2 or len(index) != len(delta) or len(labels) < 2
            or not np.isfinite(delta).all() or type(draws) is not int or draws < 1):
        raise ValueError('need aligned finite contrasts, at least two families and positive draws')
    sizes = np.bincount(index)
    totals = np.stack([np.bincount(index, weights=col) for col in delta.T], axis=1)
    loo = (totals.sum(axis=0) - totals) / (len(index) - sizes[:, None])
    samples = np.empty((draws, delta.shape[1]))
    rng = np.random.Generator(np.random.PCG64(seed))
    step = max(1, min(512, 1_000_000 // len(labels)))
    for start in range(0, draws, step):
        part = samples[start:start + step]
        idx = rng.integers(len(labels), size=(len(part), len(labels)))
        denominator = sizes[idx].sum(axis=1)
        for j, column in enumerate(totals.T):
            part[:, j] = column[idx].sum(axis=1) / denominator
    intervals = np.quantile(samples, [.025, .975], axis=0, method='linear', overwrite_input=True)
    return [{'delta_ndcg10': float(col.mean()), 'wins': int((col > 0).sum()),
             'losses': int((col < 0).sum()), 'ties': int((col == 0).sum()),
             'family_ci95': ci.tolist(), 'omit_one_family': [float(sub.min()), float(sub.max())]}
            for col, ci, sub in zip(delta.T, intervals.T, loo.T, strict=True)]


def evaluate(catalog, queries, profiles, *, draws=50_000, seed=20261216, observe=None):
    """Use each model's full scores; restrict K1 to each actual first-stage list.

    profiles maps each of fresh, masked, k1 to (documents, queries) arrays.
    Caller must authenticate all axes, feature identities and split before use.
    The optional observer receives the private ranking evidence for local audit.
    """
    positions = _index(catalog)
    _index(queries)
    groups = [q['group'] for q in queries]
    if not all(isinstance(g, str) and g for g in groups):
        raise ValueError('need one family per query')
    days = np.array([_day(d['date']) for d in catalog])
    tie = np.empty(len(catalog), dtype=np.int64)
    tie[np.argsort(list(positions))] = np.arange(len(positions))
    norms = {}
    for key in PROFILES:
        docs, qs = profiles[key]
        if (docs.ndim != 2 or len(docs) != len(positions) or not docs.shape[1]
                or qs.shape != (len(queries), docs.shape[1]) or docs.dtype != np.float32 or qs.dtype != np.float32):
            raise ValueError('mismatched FP32 axes')
        norms[key] = np.linalg.norm(docs, axis=1), np.fromiter(
            (np.linalg.norm(q) for q in qs), dtype=np.float32, count=len(qs))
        if any(not np.isfinite(v).all() or (v <= 0).any() for v in norms[key]):
            raise ValueError('nonfinite or zero vector')
    values = {s: np.empty((len(queries), len(METRICS))) for s in SYSTEMS}
    parts = np.empty((len(queries), 2, 3))
    sizes = np.empty(len(queries), dtype=np.int64)
    positives = 0
    for i, q in enumerate(queries):
        active, gold = eligible(q, positions, days)
        sizes[i] = len(active)
        positives += len(gold)
        scores, ranks, credits = {}, {}, {}
        for key in PROFILES:
            docs, qs = profiles[key]
            # Keep the query's individual FP32 reduction, as in the cached
            # reference scorer. No query-by-corpus score matrix is retained.
            scores[key] = (docs @ (qs[i] / norms[key][1][i])) / norms[key][0]
            ranks[key] = _order(active, scores[key], tie)
        for key in ('fresh', 'masked'):
            ranks[key + '_k1'] = _order(ranks[key], scores['k1'], tie)
        for key in SYSTEMS:
            values[key][i], credits[key] = _metrics(ranks[key], gold)
        common = set(ranks['fresh']) & set(ranks['masked'])
        for j, suffix in enumerate(('', '_k1')):
            parts[i, j] = decompose(credits['fresh' + suffix], credits['masked' + suffix], common)
        if observe is not None:
            observe(i, active, gold, scores, ranks, {key: v[i] for key, v in values.items()})
    delta = np.stack([values['masked' + s][:, 0] - values['fresh' + s][:, 0] for s in ('', '_k1')], axis=1)
    if not np.allclose(parts.sum(axis=2), delta, rtol=0., atol=1e-14):
        raise ArithmeticError('inconsistent nDCG contributions')
    paired = paired_families(delta, groups, draws=draws, seed=seed)
    for row, col in zip(paired, parts.mean(axis=0), strict=True):
        row['contributions'] = dict(zip(('shared', 'fresh_only', 'masked_only'), col.tolist(), strict=True))
    return {'queries': len(queries), 'families': len(set(groups)), 'candidates': len(catalog),
            'eligible_pairs': int(sizes.sum()), 'eligible_range': [int(sizes.min()), int(sizes.max())],
            'positives': positives, 'draws': draws, 'seed': seed,
            'metrics': {k: dict(zip(METRICS, v.mean(axis=0).tolist(), strict=True)) for k, v in values.items()},
            'masked_minus_fresh': dict(zip(('native', 'reranked'), paired, strict=True))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    directory = p.parse_args().directory
    try:
        def records(name):
            with (directory / name).open(encoding='utf-8') as f:
                return [json.loads(line) for line in f]
        profiles = {key: tuple(np.load(directory / f'{key}-{suffix}.npy', allow_pickle=False, mmap_mode='r')
                              for suffix in ('documents', 'queries')) for key in PROFILES}
        result = evaluate(records('documents.jsonl'), records('queries.jsonl'), profiles)
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
