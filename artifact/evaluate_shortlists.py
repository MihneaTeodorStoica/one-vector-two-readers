"""Build anonymous English MLDR-style rank counts from a trusted aligned NPZ.

Usage: python -IB artifact/evaluate_shortlists.py INPUT.npz

Exact fields (all row indices and offsets are zero-based integers):
  document_ids[D], query_ids[Q]: unique, nonempty Unicode IDs on each axis;
    D >= 1000, Q >= 1. The document IDs, not row numbers, break score ties.
  targets[Q]: one gold document row per query.
  negative_indices[N], negative_offsets[Q+1]: distinct explicit negative rows
    per query, sliced at adjacent offsets from 0 to N. Empty slices are valid.
  For each L in fresh_1, fresh_1000, fresh_5000, fresh_9000, fresh_selected,
  masked_1, masked_1000, masked_5000, masked_9000:
    L_indices[Q,1000]: distinct document rows in original first-stage order.
    L_k1[Q,1000], L_bm25[Q,1000]: finite FP32 scores in that same order.
    Each fixed reader must agree exactly on repeated (query, document) pairs.

Masked selected reuses masked_9000. Pass output['prefix'] to reader_replay.prefix
and each selected output['label_tables'] table to frontier with output['budget']
(20). These top tens use all 1000 candidates. Each positive also supplied as
negative counts once in output['conflicts'] and remains positive. The caller
must authenticate axes, split and score provenance.
"""

import argparse
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_grid import compress, rerank
from reader_replay import CHECKPOINTS, DEPTHS, READERS, label_table


FRESH = tuple(f'fresh_{p}' for p in CHECKPOINTS)
MASKED = tuple(f'masked_{p}' for p in CHECKPOINTS[:-1])
FIELDS = {'document_ids', 'query_ids', 'targets', 'negative_indices', 'negative_offsets',
          *(f'{name}_{key}' for name in FRESH + MASKED for key in ('indices', *READERS[1:]))}


def _axis(ids):
    if (ids.ndim != 1 or ids.dtype.kind != 'U' or not ids.size
            or (ids == '').any() or len(set(ids)) != len(ids)):
        raise ValueError('expected distinct nonempty Unicode IDs')
    return len(ids)


def _check_rows(rows, size):
    if rows.dtype.kind not in 'iu' or (rows.size and (rows.min() < 0 or rows.max() >= size)):
        raise ValueError('invalid document row')


def evaluate(arrays):
    """Build prefix and label tables from a mapping of the arrays above."""
    if len(arrays) != len(FIELDS) or set(arrays) != FIELDS:
        raise ValueError('missing, duplicate or unexpected shortlist fields')
    # NPZ members decompress on every lookup. Load each required array once.
    data = {k: arrays[k] for k in FIELDS}
    if not all(isinstance(v, np.ndarray) for v in data.values()):
        raise ValueError('expected NumPy arrays')
    documents = data['document_ids']
    q, d = _axis(data['query_ids']), _axis(documents)
    targets, negatives, offsets = (data[k] for k in ('targets', 'negative_indices', 'negative_offsets'))
    if (d < DEPTHS[-1] or targets.shape != (q,) or negatives.ndim != 1
            or offsets.shape != (q + 1,) or offsets.dtype.kind not in 'iu'
            or offsets[0] != 0 or offsets[-1] != len(negatives) or (offsets[1:] < offsets[:-1]).any()):
        raise ValueError('invalid candidate count or judgment axes')
    _check_rows(targets, d)
    _check_rows(negatives, d)
    lists = {}
    for name in FRESH + MASKED:
        indices = data[f'{name}_indices']
        scores = {r: data[f'{name}_{r}'] for r in READERS[1:]}
        if indices.shape != (q, DEPTHS[-1]) or any(
                v.shape != indices.shape or v.dtype != np.float32 for v in scores.values()):
            raise ValueError('expected aligned top-1000 lists and FP32 scores')
        _check_rows(indices, d)
        lists[name] = indices, scores

    ranks = {(name, r): np.empty((len(DEPTHS), q), dtype=np.int64) for name in lists for r in READERS}
    labels = {r: [] for r in READERS}
    conflicts = 0
    for i, gold in enumerate(targets):
        excluded = negatives[offsets[i]:offsets[i + 1]]
        if len(set(excluded)) != len(excluded):
            raise ValueError('duplicate within-query negative')
        conflicts += int(gold in excluded)
        seen, top = {}, {}
        for name, (indices, scores) in lists.items():
            rows = indices[i]
            for row, k1, bm25 in zip(rows, scores['k1'][i], scores['bm25'][i], strict=True):
                pair = k1, bm25
                if seen.setdefault(row, pair) != pair:
                    raise ValueError('fixed reader scores disagree across lists')
            at = np.flatnonzero(rows == gold)
            rank = int(at[0]) + 1 if at.size else 0
            ranks[name, 'native'][:, i] = [rank if rank <= depth else 0 for depth in DEPTHS]
            selected = name in (FRESH[-1], MASKED[-1])
            if selected:
                top[name, 'native'] = rows[:10]
            ids = documents[rows]
            for reader, matrix in scores.items():
                cells = rerank(ids, matrix[i], documents[gold], DEPTHS)
                ranks[name, reader][:, i] = [cells[depth][0] for depth in DEPTHS]
                if selected:
                    top[name, reader] = rows[cells[DEPTHS[-1]][1]]
        for reader in READERS:
            labels[reader].append((gold, excluded, top[FRESH[-1], reader], top[MASKED[-1], reader]))

    pairs = zip(FRESH, (*MASKED, MASKED[-1]), strict=True)
    rows = compress((depth, ranks[base, r][j], ranks[challenger, r][j])
                    for base, challenger in pairs for r in READERS for j, depth in enumerate(DEPTHS))
    return {'prefix': {'schema': 'prefix_grid/1', 'queries': q, 'candidates': d, 'rows': rows},
            'label_tables': {r: label_table(labels[r]) for r in READERS},
            'budget': 20, 'conflicts': conflicts}


def evaluate_npz(path):
    """Read an NPZ path or binary stream without pickle deserialization."""
    with np.load(path, allow_pickle=False) as archive:
        return evaluate(archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path)
    args = parser.parse_args()
    try:
        result = evaluate_npz(args.input)
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError, ArithmeticError):
        parser.error('invalid or unreadable shortlist archive; see --help for the input contract')
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == '__main__':
    main()
