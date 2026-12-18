"""Recalculate descriptive results from anonymous rank counts, not raw runs.

Usage: python -IB artifact/reader_replay.py results/prefix.json
The three input schemas are documented alongside the data. A successful replay
checks arithmetic and consistency, not source rankings or corpus custody.
"""

import argparse
from collections import Counter
from itertools import repeat
import json
from math import fsum, isclose, log2
from pathlib import Path
import sys

import numpy as np

# Permit -I from an arbitrary working directory. Import only adjacent modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from judgment_sensitivity import DISCOUNTS, SUM_TOLERANCE, label_bounds
from prefix_grid import common_band, unpack
from shortlist_contrast import analyze

DEPTHS = (10, 20, 50, 100, 200, 500, 1000)
CHECKPOINTS = ('1', '1000', '5000', '9000', 'selected')
READERS = ('native', 'k1', 'bm25')
ROOTS = ('weighted', 'tree', 'flat', 'fresh', 'masked')
MAPS = ('identity', *(f'{x}/{y}' for x in ('paired', 'within_source', 'excluding_target')
                       for y in ('orthogonal', 'ridge')))
LABEL_PAIRS = ('native', 'k1', 'bm25', 'archived', 'reencoded')


def same(left, right):
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError('inconsistent result keys')
        for k, v in left.items():
            same(v, right[k])
    elif isinstance(left, list):
        for a, b in zip(left, right, strict=True):
            same(a, b)
    elif type(left) is float:
        if type(right) not in (int, float) or not isclose(left, right, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'numeric mismatch: {left} vs {right}')
    elif type(left) is not type(right) or left != right:
        raise ValueError(f'inconsistent values: {left} vs {right}')


def prefix(data, *, draws=50_000):
    """Expand all checkpoint × scorer × depth margins, not just the winners."""
    columns = [(p, r, k) for p in CHECKPOINTS for r in READERS for k in DEPTHS]
    counts, paths = unpack(data['rows'], [k for _, _, k in columns])
    same(int(counts.sum()), data['queries'])
    shaped = paths.reshape(len(counts), len(CHECKPOINTS), len(READERS), len(DEPTHS), 2)
    present = shaped > 0
    if not np.all(present == present[:, :, :1]) or np.any(present[:, :, :, :-1] & ~present[:, :, :, 1:]):
        raise ValueError('reranking changed support or the first-stage lists were not nested')
    # A previously included positive cannot move up when more competitors enter.
    if np.any(np.diff(shaped, axis=3) < 0):
        raise ValueError('rank improved after expanding a fixed prefix')
    native = shaped[:, :, 0]
    first = native[:, :, :1]
    expected = np.where(first > 0, first, np.where(native > 0, 11, 0))
    if not np.array_equal(native, expected):
        raise ValueError('native rank changed with prefix depth')
    if not np.array_equal(shaped[:, -1, :, :, 1], shaped[:, -2, :, :, 1]):
        raise ValueError('selected and matched 9000 must share the same masked arm')
    result = {}
    for i, (pair, reader, k) in enumerate(columns):
        rows = [[int(n), int(a), int(b)] for n, (a, b) in zip(counts, paths[:, i], strict=True)]
        result[f'{pair}/{reader}/{k}'] = analyze(rows, k, draws=draws)
    picked = [i for i, (_, reader, _) in enumerate(columns) if reader != 'native']
    band = common_band(counts, paths[:, picked], draws=draws)
    return {'cells': result, 'simultaneous_reranked': band}


def label_table(queries):
    """Remove IDs, order and text while retaining paired rank effects per query.

    `queries` supplies (gold_id, negative_ids, base_top10, challenger_top10).
    A supplied positive prevails over a conflicting negative. Explicit negatives
    cannot be promoted. A shared document is one label, not two choices.
    """
    hist = Counter()
    for gold, negatives, base, challenger in queries:
        a, b = ({d: r for r, d in enumerate(hits, 1)} for hits in (base, challenger))
        if len(base) != 10 or len(challenger) != 10 or len(a) != 10 or len(b) != 10:
            raise ValueError('need two top tens without duplicate hits')
        eligible = (a.keys() | b.keys()) - {gold} - set(negatives)
        gains = tuple(sorted((a.get(d, 0), b.get(d, 0)) for d in eligible))
        hist[a.get(gold, 0), b.get(gold, 0), gains] += 1
    return [[n, a, b, list(map(list, u))] for (a, b, u), n in sorted(hist.items())]


def frontier(rows, budget):
    """Exact bounds under a pair budget and the stricter one-per-query rule."""
    discounts = (0., *DISCOUNTS)
    links, low, high = [], [], []
    eligible = 0
    for n, a, b, unknown in rows:
        if type(n) is not int or n < 1:
            raise ValueError('invalid label-row frequency')
        seen = (set(), set())
        for i, pair in enumerate([(a, b), *unknown]):
            if i and not any(pair):
                raise ValueError('cannot add a hit outside both top tens')
            for previous, r in zip(seen, pair, strict=True):
                if type(r) is not int or not 0 <= r <= 10 or r in previous:
                    raise ValueError('invalid or repeated top-ten rank')
                if r:
                    previous.add(r)
        known = discounts[b] - discounts[a]
        choices = [discounts[y] - discounts[x] for x, y in unknown]
        links.extend(repeat((1, known, choices), n))
        eligible += n * len(choices)
        delta = [(known + v) / (1 + discounts[2]) - known for v in choices]
        low.extend(repeat(min([0., *delta]), n))
        high.extend(repeat(max([0., *delta]), n))
    global_bounds = label_bounds(links, budget)
    total = fsum(x for _, x, _ in links)
    low.sort()
    high.sort(reverse=True)
    bounds, threshold = [], None
    for k in range(budget + 1):
        lo, hi = fsum([total, *low[:k]]), fsum([total, *high[:k]])
        if threshold is None and lo <= SUM_TOLERANCE and hi >= -SUM_TOLERANCE:
            threshold = k
        bounds.append([lo / len(links), hi / len(links)])
        whole = global_bounds['bounds'][k]
        if whole[0] > bounds[-1][0] + 1e-12 or whole[1] < bounds[-1][1] - 1e-12:
            raise ArithmeticError('larger feasible set gave a narrower interval')
    return {'queries': len(links), 'eligible_pairs': eligible, 'pairs': global_bounds,
            'one_per_query': {'min_labels_to_erase_lead': threshold, 'bounds': bounds}}


def judgments(data):
    if set(data['tables']) != set(LABEL_PAIRS):
        raise ValueError('incomplete set of judgment contrasts')
    results = {k: frontier(v, data['budget']) for k, v in data['tables'].items()}
    for v in results.values():
        same(v['queries'], data['queries'])
    return results


def contrasts():
    for m in MAPS:
        for a, b in [('fresh', 'masked'), ('weighted', 'masked'), ('weighted', 'tree')]:
            yield f'{m}:{b}-{a}', (a, m), (b, m)
    for root in ROOTS:
        for a, b in [('identity', 'paired/orthogonal'), ('identity', 'paired/ridge'),
                     ('paired/orthogonal', 'paired/ridge')]:
            yield f'{root}:{b}-{a}', (root, a), (root, b)


def marginal(rows, n):
    counts = Counter()
    for r, c in rows:
        if type(c) is not int or c < 1 or type(r) is not int or not 0 <= r <= 101:
            raise ValueError('invalid rank bin or frequency')
        counts[r] += c
    same(counts.total(), n)
    return {'nDCG@10': fsum(c / log2(r + 1) for r, c in counts.items() if 1 <= r <= 10) / n,
            'RR@100': fsum(c / r for r, c in counts.items() if 1 <= r <= 100) / n,
            **{f'R@{k}': sum(c for r, c in counts.items() if 1 <= r <= k) / n for k in (10, 100, 1000)}}


def frozen(data):
    n = data['queries']
    metrics = {root: {m: marginal(data['marginal'][root][m], n) for m in MAPS} for root in ROOTS}
    same(metrics, data['metrics'])
    paired = {}
    for name, a, b in contrasts():
        saved = data['paired'][name]
        result = analyze(saved['rows'], 1000)
        same(result, saved['analysis'])
        same(result['n'], n)
        for index, (key, (root, m)) in enumerate([('base', a), ('challenger', b)], 1):
            observed, expected = Counter(), Counter()
            for row in saved['rows']:
                observed[row[index]] += row[0]
            for rank, count in data['marginal'][root][m]:
                expected[min(rank, 11)] += count
            if observed != expected:
                raise ValueError('paired and marginal rank distributions disagree')
            arm = metrics[root][m]
            same(result[key], {'ndcg10': arm['nDCG@10'], 'recall': arm['R@1000']})
        paired[name] = result
    if paired.keys() != data['paired'].keys():
        raise ValueError('unknown paired comparison')
    return {'metrics': metrics, 'paired': paired}


def replay(data):
    fn = {'frozen_readers/1': frozen, 'prefix_grid/1': prefix, 'label_frontier/1': judgments}[data['schema']]
    result = fn(data)
    if 'analysis' in data:
        same(result, data['analysis'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(replay(json.loads(args.file.read_bytes())), allow_nan=False, sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as error:
        p.error(str(error))


if __name__ == '__main__':
    main()
