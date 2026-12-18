"""Fuse two private search results, or audit four fixed DEV lists per query.

python -IB artifact/rank_fusion.py fuse LEFT.jsonl RIGHT.jsonl NEW.jsonl
python -IB artifact/rank_fusion.py measure PRIVATE_DIRECTORY
python -IB artifact/rank_fusion.py replay COUNTS.json [--check TABLE | --write TABLE]
python -IB artifact/rank_fusion.py example

Fuse needs no labels. Supply search_packed-style hits in rank order, up to
1,000 per query per input. The private output is the ordered union. Scores
are for display only. Authenticate the split, inputs, eligibility and shared
catalog separately. Measure requires complete lists and one DEV positive;
only coarsened path frequencies leave it. Replay cannot authenticate ranks.
"""

import argparse
from collections import Counter
import json
from math import fsum, isfinite, lcm, log2
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_exposure import identifiers, parse, positive, records, require


SCHEMA = 'paired_rank_fusion/1'
SOURCES = ('bm25', 'k2', 'frozen', 'last')
PROFILES = ('bm25', 'k2', 'bm25+k2', 'frozen', 'last', 'bm25+frozen', 'bm25+last')
EFFECTS = ('fusion_minus_bm25', 'dense_gap', 'fused_gap', 'gap_change')
DEPTH, OFFSET = 1000, 60
DENOMINATORS = range(OFFSET + 1, OFFSET + DEPTH + 1)
SCALE = lcm(*DENOMINATORS)
WEIGHTS = tuple(SCALE // d for d in DENOMINATORS)
GAIN = (0., *(1 / log2(r + 1) for r in range(1, 11)), 0.)
DRAWS, SEED = 50_000, 20261218


def _id(x):
    return isinstance(x, str) and x and not re.search(r'[\x00\ud800-\udfff]', x)


def _lists(path):
    for row in records(path):
        require(isinstance(row, dict) and row.keys() == {'id', 'hits'} and _id(row['id'])
                and isinstance(row['hits'], list) and len(row['hits']) <= DEPTH, 'invalid ranking row')
        docs = []
        for hit in row['hits']:
            require(isinstance(hit, list) and len(hit) == 2 and _id(hit[0])
                    and type(hit[1]) in (int, float) and isfinite(hit[1]), 'invalid hit')
            docs.append(hit[0])
        yield row['id'], docs


def _aligned(*streams):
    seen = set()
    for rows in zip(*streams, strict=True):
        q = rows[0][0]
        require(q not in seen and all(key == q for key, _ in rows), 'duplicate or misaligned query')
        for _, docs in rows:
            require(len(docs) == len(set(docs)) <= DEPTH, 'oversized list or duplicate hit')
        seen.add(q)
        yield q, [docs for _, docs in rows]
    require(seen, 'empty query axis')


def _order(left, right):
    """Integer numerators over a common denominator; ties use descending ID."""
    scores = dict(zip(left, WEIGHTS))
    for doc, weight in zip(right, WEIGHTS):
        scores[doc] = scores.get(doc, 0) + weight
    return sorted(((value, doc) for doc, value in scores.items()), reverse=True)


def fuse(left, right, output):
    if os.path.lexists(output):
        raise FileExistsError('result path already exists')
    queries = hits = 0
    with NamedTemporaryFile(dir=output.parent, mode='w', encoding='utf-8') as f:
        for q, (a, b) in _aligned(_lists(left), _lists(right)):
            merged = [(doc, score / SCALE) for score, doc in _order(a, b)]
            print(json.dumps(dict(id=q, hits=merged), allow_nan=False), file=f)
            queries += 1
            hits += len(merged)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, output)
    return dict(queries=queries, hits=hits)


def _catalog(rows):
    docs = set()
    for row in rows:
        require(isinstance(row, dict) and row.keys() == {'id'} and _id(row['id'])
                and row['id'] not in docs, 'invalid or duplicate document')
        docs.add(row['id'])
    require(docs, 'empty catalog')
    return docs


def _query(row, catalog):
    fields = {'id', 'source_document_id', 'excluded_ids', 'positive_ids', 'split'}
    require(isinstance(row, dict) and row.keys() == fields and row['split'] == 'dev' and _id(row['id']),
            'expected a plain DEV query')
    source, bans, gold = row['source_document_id'], row['excluded_ids'], row['positive_ids']
    require((source is None or _id(source)) and (bans == [] or identifiers(bans))
            and identifiers(gold) and len(gold) == 1, 'invalid exclusions or positive')
    excluded = {row['id'], source, *bans} & catalog
    require(gold[0] in catalog and gold[0] not in excluded, 'ineligible positive')
    return gold[0], excluded


def observations(catalog, queries, streams):
    """Yield the seven private positive ranks (0 if absent); do not log these."""
    for row, (q, lists) in zip(queries, _aligned(*streams), strict=True):
        gold, excluded = _query(row, catalog)
        require(q == row['id'], 'judgment axis mismatch')
        depth = min(DEPTH, len(catalog) - len(excluded))
        for docs in lists:
            require(len(docs) == depth and excluded.isdisjoint(docs) and catalog.issuperset(docs),
                    'incomplete or ineligible list')
        lex, k2, frozen, last = lists
        base = [next((r for r, d in enumerate(docs, 1) if d == gold), 0) for docs in lists]
        fused = [next((r for r, (_, d) in enumerate(_order(lex, docs), 1) if d == gold), 0)
                 for docs in (k2, frozen, last)]
        yield base[0], base[1], fused[0], base[2], base[3], fused[1], fused[2]


def compress(documents, ranks):
    counts = Counter(tuple(min(11, r) if r <= DEPTH else 0 for r in row) for row in ranks)
    require(counts, 'empty query axis')
    return dict(schema=SCHEMA, documents=documents, queries=counts.total(), profiles=list(PROFILES),
                counts=[[freq, list(path)] for path, freq in sorted(counts.items())])


def measure(directory):
    catalog = _catalog(records(directory / 'documents.jsonl'))
    streams = [_lists(directory / (s + '.jsonl')) for s in SOURCES]
    ranks = observations(catalog, records(directory / 'queries.jsonl'), streams)
    return compress(len(catalog), ranks)


def _cells(data):
    require(isinstance(data, dict) and data.keys() == {'schema', 'documents', 'queries', 'profiles', 'counts'}
            and data['schema'] == SCHEMA and data['profiles'] == list(PROFILES)
            and positive(data['documents']) and positive(data['queries']) and isinstance(data['counts'], list),
            'invalid count table')
    prior = []
    n, d = data['queries'], data['documents']
    total = 0
    for count, path in data['counts']:
        require(positive(count) and isinstance(path, list) and len(path) == len(PROFILES)
                and all(type(r) is int and int(d <= DEPTH) <= r <= min(11, d) for r in path)
                and path > prior, 'invalid or repeated path')
        for i, j in ((1, 2), (3, 5), (4, 6)):
            a, b, fused = path[0], path[i], path[j]
            require(not fused or a or b, 'hit outside the union')
            # To beat a top-ten hit, a competitor must occur within the first
            # 80 slots of at least one source (even two later votes lose).
            require(fused or not (0 < a <= 10 or 0 < b <= 10), 'lost early hit')
            if not (a and b):
                require(not fused or fused >= max(a, b), 'promoted a single-list hit')
            elif max(a, b) <= 10:
                require(fused <= a + b - 1, 'too many competitors ahead of both votes')
        prior = path
        total += count
        yield count, path
    require(total == n, 'population mismatch')


def _effects(path):
    bm, _, k, f, t, bf, bt = (GAIN[r] for r in path)
    return k - bm, t - f, bt - bf, fsum((bt, -bf, -t, f))


def _band(counts, effects, means):
    """Identical multinomial query weights for all contrasts in each draw."""
    import numpy as np
    n = sum(counts)
    prob = np.array(counts, dtype=np.float64) / n
    values = np.asarray(effects)
    rng = np.random.Generator(np.random.PCG64(SEED))
    maxima = np.empty(DRAWS)
    chunk = max(1, min(1024, 1_000_000 // len(counts)))
    for start in range(0, DRAWS, chunk):
        out = maxima[start:start + chunk]
        batch = rng.multinomial(n, prob, size=len(out)) @ values
        batch /= n
        batch -= means
        np.abs(batch, out=batch)
        np.max(batch, axis=1, out=out)
    return float(np.quantile(maxima, .95, method='linear', overwrite_input=True))


def replay(data):
    cells = list(_cells(data))
    n, d = data['queries'], data['documents']
    metrics = {}
    for i, key in enumerate(PROFILES):
        metrics[key] = {'nDCG@10': fsum(c * GAIN[p[i]] for c, p in cells) / n,
                        'hits10': sum(c for c, p in cells if 0 < p[i] <= 10),
                        'hits1000': sum(c for c, p in cells if p[i])}
    counts = [c for c, _ in cells]
    effects = [_effects(p) for _, p in cells]
    contrasts = {}
    for name, column in zip(EFFECTS, zip(*effects), strict=True):
        pairs = list(zip(counts, column, strict=True))
        contrasts[name] = dict(gap=fsum(c * x for c, x in pairs) / n,
                               wins=sum(c for c, x in pairs if x > 0),
                               losses=sum(c for c, x in pairs if x < 0),
                               ties=sum(c for c, x in pairs if not x))
    width = _band(counts, effects, [a['gap'] for a in contrasts.values()])
    for a in contrasts.values():
        a['band'] = [a['gap'] - width, a['gap'] + width]
    return dict(queries=n, documents=d, metrics=metrics, contrasts=contrasts,
                simultaneous_95_half_width=width, draws=DRAWS, seed=SEED)


def render(summary):
    from reader_tables import delta, interval, number, signs, table
    rows = []
    for key, label in zip(EFFECTS, ('BM25+K2 vs. BM25', 'E5 dense', 'E5 fused', 'Change of gap'), strict=True):
        item = summary['contrasts'][key]
        rows.append([label, delta(item['gap']), interval(item['band']), signs(item, summary['queries'])])
    return table('lrrr', ['Contrast', 'Gap', 'Joint band', '+/--/='], rows)


def example():
    docs = ['a', 'b', 'c']
    queries = [dict(id='q' + d, split='dev', positive_ids=[d], source_document_id=None, excluded_ids=[])
               for d in docs]
    streams = [[(q['id'], list(keys)) for q in queries] for keys in ('abc', 'cba', 'bac', 'bca')]
    return compress(len(docs), observations(set(docs), queries, streams))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest='operation', required=True)
    modes.add_parser('example')
    combine = modes.add_parser('fuse')
    for arg in ('left', 'right', 'output'):
        combine.add_argument(arg, type=Path)
    modes.add_parser('measure').add_argument('directory', type=Path)
    audit = modes.add_parser('replay')
    audit.add_argument('counts', type=Path)
    output = audit.add_mutually_exclusive_group()
    output.add_argument('--check', type=Path)
    output.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'fuse':
            result = fuse(args.left, args.right, args.output)
        elif args.operation == 'measure':
            result = measure(args.directory)
        elif args.operation == 'example':
            result = dict(constructed=True, result=replay(example()))
        else:
            result = replay(parse(args.counts.read_bytes()))
            if args.check:
                require(args.check.read_bytes() == render(result).encode(), 'table differs')
                return
            if args.write:
                content = render(result).encode()
                with args.write.open('xb') as f:
                    f.write(content)
                return
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RecursionError, ImportError):
        parser.error('check the rank files, catalog, DEV query axis, counts and output paths')


if __name__ == '__main__':
    main()
