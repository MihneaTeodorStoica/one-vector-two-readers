"""Score six fixed retrieval systems and stress-test their differences.

python -IB artifact/run_citations.py --example
python -IB artifact/run_citations.py --directory INPUT_DIRECTORY

The example is constructed, not evidence. Supply the family_transfer inputs
plus k2-documents.npy (one or two FP16 rows per document) and k2-offsets.npy
(int64 boundaries). K1 and K2 use the same projected queries. Authenticate
all row orders, splits and model identities separately. Only aggregates print.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family_transfer as ft
import precedent_impact as impact
from training_exposure import identifiers, records, require


def example():
    """Four invented cases; one first-stage miss cannot be recovered by K1."""
    docs = [dict(id=f'p{i:04}', date='2000-01-01') for i in range(1002)]
    docs.extend(dict(id=name, date=day) for name, day in (
        ('case-0', '1999-01-01'), ('source', '1999-01-02'), ('excluded', '1999-01-03'),
        ('same-day', '2001-02-01'), ('later', '2001-02-02')))
    cases = [('A', ['p0000']), ('A', ['p0001']), ('B', ['p0000', 'p1001']), ('C', ['p1001'])]
    queries = [dict(id=f'case-{i}', date='2001-02-01', group=group, source_document_id='source',
                    excluded_ids=['excluded'] if not i else ['excluded', 'case-0'], positive_ids=targets)
               for i, (group, targets) in enumerate(cases)]
    q = np.tile(np.array([1., 0.], dtype='f4'), (len(queries), 1))
    base = np.tile(np.array([0., 1.], dtype='f4'), (len(docs), 1))
    base[-5:] = (1, 0)  # all would displace admissible documents without screening
    profiles = {key: (base.copy(), q) for key in ft.PROFILES}
    profiles['fresh'][0][1] = (1, 0)
    profiles['masked'][0][0] = (1, 0)
    profiles['k1'][0][0] = (1, 0)
    profiles['k1'][0][1001] = (.6, .8)
    offsets = np.arange(len(docs) + 1, dtype='<i8')
    offsets[2:] += 1
    segments = np.insert(base.astype('<f2'), 2, (60000, 0), axis=0)
    segments[offsets[1001]] = (3, 4)
    return docs, queries, profiles, segments, offsets


def load(directory):
    def matrix(name):
        result = np.load(directory / (name + '.npy'), allow_pickle=False, mmap_mode='r')
        require(isinstance(result, np.ndarray), 'expected a single NPY array')
        return result
    profiles = {key: (matrix(key + '-documents'), matrix(key + '-queries')) for key in ft.PROFILES}
    return (list(records(directory / 'documents.jsonl')), list(records(directory / 'queries.jsonl')),
            profiles, matrix('k2-documents'), matrix('k2-offsets'))


def evaluate(docs, queries, profiles, segments, offsets, *, draws=50_000, observe=None, omit=None):
    """Score one query at a time. Optional audit hooks receive private rows in memory."""
    projected = profiles['k1'][1]
    require(segments.dtype == np.dtype('<f2') and segments.ndim == projected.ndim == 2
            and segments.shape[1] == projected.shape[1] and offsets.dtype == np.dtype('<i8')
            and offsets.shape == (len(docs) + 1,) and offsets[0] == 0 and offsets[-1] == len(segments)
            and np.isin(np.diff(offsets), (1, 2)).all(), 'invalid K2 states or document boundaries')
    for query in queries:
        grades = query.get('positive_grades', {})
        require(identifiers(query['positive_ids']) and isinstance(query['source_document_id'], str)
                and query['source_document_id'] and isinstance(query['excluded_ids'], list)
                and all(isinstance(d, str) and d for d in query['excluded_ids']) and isinstance(grades, dict)
                and all(type(g) in (int, float) and g == 1 for g in grades.values()), 'invalid labels or exclusions')
    vectors = segments.astype(np.float32)
    lengths = np.linalg.norm(vectors, axis=1)
    require(np.isfinite(lengths).all() and (lengths > 0).all(), 'nonfinite or zero K2 state')
    tie = np.empty(len(docs), dtype=np.int64)
    tie[np.argsort([d['id'] for d in docs])] = np.arange(len(docs))
    rows = []
    k2 = np.empty((len(queries), len(ft.METRICS)))

    def score(i, active, gold, scores, ranks, metrics):
        q = projected[i]
        cosine = (vectors @ (q / np.linalg.norm(q))) / lengths
        scores['k2'] = np.maximum.reduceat(cosine, offsets[:-1])
        ranks['k2'] = ft._order(active, scores['k2'], tie)
        k2[i], _ = ft._metrics(ranks['k2'], gold)
        hits = {key: [r for r, d in enumerate(rank[:10], 1) if d in gold] for key, rank in ranks.items()}
        row = {k: queries[i][k] for k in ('id', 'group', 'positive_ids')}
        row['hits'] = hits
        rows.append(row)
        if observe is not None:
            metrics['k2'] = k2[i]
            observe(i, active, gold, scores, ranks, metrics, row)

    transfer = ft.evaluate(docs, queries, profiles, draws=draws, observe=score)
    transfer['schema'] = 'dated_transfer/1'
    data = impact.measure(rows, draws=draws, seed=transfer['seed'], observe=omit)
    effects = impact.analyze(data, transfer)
    metrics = dict(zip(ft.METRICS, k2.mean(axis=0).tolist(), strict=True))
    gap = metrics['nDCG@10'] - transfer['metrics']['k1']['nDCG@10']
    require(abs(gap - effects['storage']['mean']) <= 1e-12, 'inconsistent K2 comparison')
    return dict(transfer=transfer, k2_metrics=metrics, precedents=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--example', action='store_true')
    group.add_argument('--directory', type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(*(example() if args.example else load(args.directory)))
        print(json.dumps(dict(constructed=args.example, **result), allow_nan=False, sort_keys=True, indent=2))
    except (OSError, EOFError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
