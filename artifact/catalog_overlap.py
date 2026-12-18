"""Remove TRAIN matches from two fixed shortlists, never their positive.

python -IB artifact/catalog_overlap.py measure LISTS.npz
python -IB artifact/catalog_overlap.py replay RESULTS [--check TABLE | --write TABLE]

LISTS contains unique Unicode document_ids[D], query_ids[Q], zero-based
integer targets[Q], boolean excluded[D], and for each of fresh and masked:
ARM_indices[Q,1000] in first-stage order, ARM_k1 and ARM_bm25 of the same
shape with FP32 scores. Authenticate the inputs and exclusion rule separately.
No documents outside the retained lists are scored or used as replacements.
"""

import argparse
from collections import Counter
import json
from math import comb, fsum
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_effects import DISCOUNT
from prefix_grid import compress, rerank, unpack
from reader_replay import CHECKPOINTS, DEPTHS, READERS, same
from reader_tables import READER_NAMES, delta, number, signs, table

ARMS = ('fresh', 'masked')
HALF, FULL = DEPTHS[-2:]
POLICIES = ('full', 'survivors', 'half', 'refilled')
FIELDS = {'document_ids', 'query_ids', 'targets', 'excluded',
          *(f'{a}_{k}' for a in ARMS for k in ('indices', *READERS[1:]))}


def expected_score(size, rank, removed):
    """Mean nDCG@10 after a uniform fixed-size deletion, protecting the target."""
    if not (0 <= rank <= size and 0 <= removed < size):
        raise ValueError('invalid rank or removal count')
    if not rank or rank > removed + 10:
        return 0.
    # To finish at s, exactly rank-s deletions must come from above the
    # target. The remaining deletions must come from below it.
    total = comb(size - 1, removed)
    return fsum(DISCOUNT[s] * (comb(rank-1, rank-s) * comb(size-rank, removed-rank+s) / total)
                for s in range(max(1, rank-removed), min(10, rank)+1))


def _axis(ids):
    if ids.ndim != 1 or ids.dtype.kind != 'U' or not len(ids) or (ids == '').any() or len(set(ids)) != len(ids):
        raise ValueError('expected distinct nonempty Unicode IDs')
    return len(ids)


def _rows(rows, shape, size):
    if rows.shape != shape or rows.dtype.kind not in 'iu' or rows.min() < 0 or rows.max() >= size:
        raise ValueError('invalid or misaligned document indices')


def _ranks(ids, scores, target, keep):
    """Return ranks in the full and screened lists, then their first 500."""
    def pair(documents, values):
        n = len(documents)
        if values is None:
            index = np.flatnonzero(documents == target)
            rank = int(index[0]) + 1 if index.size else 0
            return rank, rank if rank <= HALF else 0
        positions = rerank(documents, values, target, (HALF, n) if n != HALF else (n,))
        return positions[n][0], positions[HALF][0]

    full, half = pair(ids, scores)
    survivors, refilled = pair(ids[keep], None if scores is None else scores[keep])
    return full, survivors, half, refilled


def measure(arrays):
    """Retain paired ranks per reader; the uniform control needs only margins."""
    if len(arrays) != len(FIELDS) or set(arrays) != FIELDS:
        raise ValueError('unexpected shortlist fields')
    data = {k: arrays[k] for k in FIELDS}
    ids, targets, excluded = (data[k] for k in ('document_ids', 'targets', 'excluded'))
    d, q = _axis(ids), _axis(data['query_ids'])
    _rows(targets, (q,), d)
    if excluded.shape != (d,) or excluded.dtype != np.bool_ or excluded[targets].any():
        raise ValueError('need an aligned exclusion mask that preserves every positive')
    indices = [data[f'{a}_indices'] for a in ARMS]
    for rows in indices:
        _rows(rows, (q, FULL), d)
        if (np.diff(np.sort(rows, axis=1), axis=1) == 0).any():
            raise ValueError('duplicate within a first-stage list')
    values = {r: [data[f'{a}_{r}'] for a in ARMS] for r in READERS[1:]}
    for pair in values.values():
        if any(v.shape != (q, FULL) or v.dtype != np.float32 or not np.isfinite(v).all() for v in pair):
            raise ValueError('expected aligned finite FP32 scores')
    ranks = {r: np.empty((q, 2, 4), dtype=np.int64) for r in READERS}
    margins = {r: [Counter(), Counter()] for r in READERS}
    for i, target in enumerate(targets):
        _, left, right = np.intersect1d(indices[0][i], indices[1][i], assume_unique=True, return_indices=True)
        if any(not np.array_equal(a[i, left], b[i, right]) for a, b in values.values()):
            raise ValueError('reader scores disagree on a shared document')
        for j, matrix in enumerate(indices):
            rows = matrix[i]
            keep = ~excluded[rows]
            removed = FULL - int(keep.sum())
            if FULL-removed < HALF:
                raise ValueError('cannot refill 500 from the saved list')
            documents = ids[rows]
            for reader in READERS:
                scores = None if reader == 'native' else values[reader][j][i]
                path = _ranks(documents, scores, ids[target], keep)
                ranks[reader][i, j] = path
                # Even deleting only higher-ranked items cannot rescue the tail.
                margins[reader][j][removed, min(path[0], removed+11)] += 1
    readers = {}
    for reader, matrix in ranks.items():
        paths = compress((depth, matrix[:, 0, k], matrix[:, 1, k])
                         for k, depth in enumerate((FULL, FULL, HALF, HALF)))
        uniform = {a: [[n, m, r] for (m, r), n in sorted(hist.items())]
                   for a, hist in zip(ARMS, margins[reader], strict=True)}
        readers[reader] = dict(rows=paths, uniform=uniform)
    return dict(schema='catalog_overlap/1', queries=q, candidates=d,
                excluded=int(excluded.sum()), readers=readers)


def _histogram(weights, rows):
    hist = Counter()
    for n, row in zip(weights, rows, strict=True):
        hist[tuple(row.ravel())] += int(n)
    return hist


def _uniform(rows, original, report):
    sizes, ranks, terms = Counter(), Counter(), []
    for n, m, rank in rows:
        if (any(type(x) is not int for x in (n, m, rank)) or n <= 0 or not 0 <= rank <= m+11
                or not max(0, FULL-report['candidates']+report['excluded']) <= m <= min(FULL-HALF, report['excluded'])):
            raise ValueError('invalid thinning margin')
        ranks[min(rank, 11)] += n
        sizes[m] += n
        terms.append(n * expected_score(FULL, rank, m))
    if ranks != original:
        raise ValueError('thinning ranks differ from the original list')
    return sizes, fsum(terms)/report['queries']


def _comparison(weights, pair, n):
    values = DISCOUNT[pair]
    effect = values[:, 1] - values[:, 0]
    return dict(fresh=float(weights @ values[:, 0]/n), masked=float(weights @ values[:, 1]/n),
                gap=float(weights @ effect/n), wins=int(weights[effect > 0].sum()),
                losses=int(weights[effect < 0].sum()), ties=int(weights[effect == 0].sum()))


def analyze(data, prefix=None):
    """Recalculate all comparisons and, if supplied, bind both original depths."""
    n, d, m = (data[k] for k in ('queries', 'candidates', 'excluded'))
    if (data['schema'] != 'catalog_overlap/1' or any(type(x) is not int for x in (n, d, m))
            or n <= 0 or d < FULL or not 0 <= m <= d-HALF or set(data['readers']) != set(READERS)):
        raise ValueError('invalid population or reader set')
    if prefix is not None:
        same([prefix[k] for k in ('schema', 'queries', 'candidates')], ['prefix_grid/1', n, d])
        w, grid = unpack(prefix['rows'], list(DEPTHS)*len(READERS)*len(CHECKPOINTS))
        selected = grid.reshape(len(w), len(CHECKPOINTS), len(READERS), len(DEPTHS), 2)[:, -1]
    sizes, result = {}, {}
    for j, reader in enumerate(READERS):
        counts = data['readers'][reader]
        weights, path = unpack(counts['rows'], (FULL, FULL, HALF, HALF))
        same(sum(map(int, weights)), n)
        full, survivors, half, refilled = path.transpose(1, 0, 2)
        if (np.any((full > 0) != (survivors > 0)) or np.any(survivors > full)
                or np.any(half > full) or np.any(refilled > survivors) or np.any((half > 0) & (refilled == 0))):
            raise ValueError('inconsistent removal, nesting or refill')
        if prefix is not None and _histogram(weights, path[:, [2, 0]]) != _histogram(w, selected[:, j, -2:]):
            raise ValueError('original paired ranks disagree with the saved prefixes')
        support = _histogram(weights, path > 0)
        if reader == 'native':
            membership = support
            if np.any(DISCOUNT[half] != DISCOUNT[full]) or np.any(DISCOUNT[refilled] != DISCOUNT[survivors]):
                raise ValueError('native top ten changed at the smaller depth')
            coverage = {key: dict(zip(ARMS, map(int, weights @ (path[:, k] > 0)), strict=True))
                        for k, key in enumerate(POLICIES)}
        elif support != membership:
            raise ValueError('reader changed positive membership')
        cells = {key: _comparison(weights, path[:, k], n) for k, key in enumerate(POLICIES)}
        uniform = {}
        for i, arm in enumerate(ARMS):
            original = Counter()
            for weight, rank in zip(weights, full[:, i], strict=True):
                original[int(rank)] += int(weight)
            hist, uniform[arm] = _uniform(counts['uniform'][arm], original, data)
            if sizes.setdefault(arm, hist) != hist:
                raise ValueError('removal counts disagree across readers')
        uniform['gap'] = uniform['masked'] - uniform['fresh']
        result[reader] = dict(**cells, uniform=uniform)
    removed = {a: dict(total=sum(k*v for k, v in h.items()), minimum=min(h), maximum=max(h),
                       affected=n-h[0]) for a, h in sizes.items()}
    return dict(queries=n, candidates=d, excluded=m, removed=removed, covered=coverage, readers=result)


def render(report):
    rows = []
    for reader, label in zip(READERS, READER_NAMES, strict=True):
        cells = report['readers'][reader]
        for key, base, name in [('survivors', 'full', 'Survivors'), ('refilled', 'half', 'Refill')]:
            original, after = cells[base], cells[key]
            control = delta(cells['uniform']['gap']) if key == 'survivors' else '---'
            rows.append([label, name, delta(original['gap']), control, number(after['fresh']),
                         number(after['masked']), delta(after['gap']), signs(after, report['queries'])])
    return table('llrrrrrr', ['Reader', 'Policy', 'Original gap', 'Uniform gap', 'Fresh', 'Masked',
                              'Screened gap', '$+/-/=$'], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('measure').add_argument('archive', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('results', type=Path)
    files = replay.add_mutually_exclusive_group()
    files.add_argument('--check', type=Path)
    files.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.mode == 'measure':
            with np.load(args.archive, allow_pickle=False) as arrays:
                data = measure(arrays)
            analyze(data)
            print(json.dumps(data, allow_nan=False, sort_keys=True))
            return
        report = analyze(*(json.loads((args.results / name).read_bytes()) for name in ('overlap.json', 'prefix.json')))
        if args.write or args.check:
            output = render(report).encode()
            if args.write:
                with args.write.open('xb') as f:
                    f.write(output)
            elif args.check.read_bytes() != output:
                raise ValueError('overlap table differs from the count replay')
            print(f"Candidate overlap: {report['queries']} queries, {report['excluded']} candidates excluded")
        else:
            print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
