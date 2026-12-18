"""Evaluate three retrieval rules without fitting query or document heads.

python -IB artifact/unfitted.py example
python -IB artifact/unfitted.py measure {plain,dated} {blocks,text} DIRECTORY
python -IB artifact/unfitted.py replay SUMMARY.json [--check TABLE | --write TABLE]

Supply documents.jsonl and queries.jsonl with binary DEV judgments. Plain
resamples queries by ID; dated resamples whole query groups and admits only
earlier documents. Text uses pinned local GTE with HF_HUB_OFFLINE=1. Blocks requires
{document,query}-{blocks,counts,offsets,ids}.npy: FP32 unit directions,
int64 content lengths, int64 row pointers and Unicode record IDs in the
same order as the corresponding JSONL. Authenticate data, encoder and split
separately. No feature or per-query results are printed.
"""

import argparse
from itertools import chain
import json
from math import isfinite
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode_documents as native
import packed_reader as packed
from packed_reader import fixed, ft
from training_exposure import parse, positive, records, require


SCHEMA = 'unfitted_readers/1'
READERS = ('B', 'P', 'X')
CONTRASTS = (('P', 'B'), ('X', 'P'))


def blocks(values, counts, offsets, n):
    require(values.ndim == 2 and values.dtype == np.dtype('<f4') and min(values.shape) > 0
            and counts.dtype == offsets.dtype == np.dtype('<i8') and counts.shape == (len(values),)
            and np.all((counts > 0) & (counts <= 8190)) and offsets.shape == (n + 1,) and offsets[0] == 0
            and offsets[-1] == len(values) and np.all(offsets[1:] > offsets[:-1]), 'invalid block axis')
    for i in range(0, len(values), 4096):
        lengths = np.linalg.norm(values[i:i + 4096], axis=1)
        require(np.allclose(lengths, 1, atol=1e-5, rtol=0), 'expected unit native features')
    return values, counts, offsets


def pool(axis, n):
    """Use the offline text reader's content-weighted query arithmetic."""
    vectors, weights, cuts = blocks(*axis, n)
    summed = np.add.reduceat(vectors * weights[:, None], cuts[:-1], axis=0)
    lengths = np.linalg.norm(summed, axis=1, keepdims=True)
    require(np.isfinite(lengths).all() and (lengths > 0).all(), 'a query has no direction')
    summed /= lengths
    return summed.astype('<f4')


def compose(axis, n, *, observe=None):
    """Keep every whole leaf. Pack after pooling, never before."""
    import torch
    from state_controls import compose as weighted

    leaves, counts, cuts = blocks(*axis, n)
    require(np.all(counts <= 510), 'document leaf exceeds GTE content limit')
    x, w = torch.from_numpy(leaves), torch.from_numpy(counts)
    docs = [{'leaves': x[a:b], 'counts': w[a:b]} for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    roots, root_offsets = weighted(docs, 1)
    states, offsets = weighted(docs, 2)
    require(np.array_equal(root_offsets, np.arange(n + 1))
            and np.array_equal(np.diff(offsets), np.minimum(2, np.diff(cuts))), 'missing or duplicated segment')
    if observe is not None:
        observe(axis, roots, states, offsets)
    return roots, states.astype('<f2'), offsets


def rows(roots, states, offsets):
    """Return independent FP32 matrices. Do not normalize the mean after packing."""
    packed._geometry(roots, states, offsets)
    baseline = np.empty(roots.shape, dtype='<f4')
    mean = np.empty_like(baseline)
    for i in range(0, len(roots), 2048):
        cut = offsets[i:i + 2049]
        baseline[i:i + 2048] = packed._directions(roots[i:i + 2048])
        mean[i:i + 2048] = packed._means(states[cut[0]:cut[-1]], cut - cut[0])
    return baseline, mean


def measure(panel, docs, queries, roots, projected, states, offsets, *, draws=fixed.DRAWS, observe=None):
    """Use one query direction and one eligible set for all three readers."""
    require(docs and queries and all(q.get('split') == 'dev' for q in queries)
            and all(d.get('split', 'dev') == 'dev' for d in docs), 'need DEV inputs')
    baseline, mean = rows(roots, states, offsets)
    positions, days, groups, tie = packed._axes(panel, docs, queries, roots, projected)
    full = states.astype('<f4')
    lengths = fixed._norms(full)
    scores = {k: np.empty((len(queries), 2)) for k in READERS}
    overlap = {a + '-' + b: dict(ordered10=0, set10=0, common_slots=0) for a, b in CONTRASTS}
    eligible = positives = slots = 0
    for i, query in enumerate(queries):
        active, gold = fixed._admissible(query, positions, days)
        eligible += len(active)
        positives += len(gold)
        slots += min(10, len(active))
        norm = np.linalg.norm(projected[i])
        require(np.isfinite(norm) and norm > 0, 'invalid query direction')
        q = projected[i] / norm
        values, ranks = {}, {}
        for k, matrix in (('B', baseline), ('P', mean)):
            values[k], ranks[k] = packed.search(matrix, q, active, tie)
        values['X'] = np.maximum.reduceat(fixed._cosines(full, lengths, q), offsets[:-1])
        require(np.isfinite(values['X']).all(), 'nonfinite maximum')
        ranks['X'] = ft._order(active, values['X'], tie)
        for k, order in ranks.items():
            metrics, _ = ft._metrics(order, gold)
            scores[k][i] = metrics[0], metrics[-1]
        for a, b in CONTRASTS:
            item = overlap[a + '-' + b]
            left, right = ranks[a][:10], ranks[b][:10]
            shared = len(set(left).intersection(right))
            item['common_slots'] += shared
            item['set10'] += int(shared == len(left))
            item['ordered10'] += int(np.array_equal(left, right))
        if observe is not None:
            observe(i, active, gold, q, values, ranks, {k: s[i] for k, s in scores.items()})
    differences = np.column_stack([scores[a][:, 0] - scores[b][:, 0] for a, b in CONTRASTS])
    for rec, gap in zip(overlap.values(), differences.T, strict=True):
        rec.update(gap=float(gap.mean()), wins=int((gap > 0).sum()), losses=int((gap < 0).sum()),
                   ties=int((gap == 0).sum()))
    readers = {k: dict(zip(('nDCG@10', 'R@1000'), s.mean(axis=0).tolist(), strict=True)) for k, s in scores.items()}
    result = dict(schema=SCHEMA, panel=panel, queries=len(queries), groups=len(set(groups)), positives=positives,
                  documents=len(docs), width=roots.shape[1], states=len(states), singletons=2*len(docs)-len(states),
                  cancellations=int((~mean.any(axis=1)).sum()), eligible_pairs=eligible, top_slots=slots,
                  coordinate_bytes=dict(B=baseline.nbytes, P=mean.nbytes, X=states.nbytes), readers=readers,
                  contrasts=overlap, seed=fixed.SEED, draws=draws, halfwidth=fixed.simultaneous(differences, groups, draws))
    check(result)
    return result


def check(data):
    """Validate the aggregate identities, not the provenance of the underlying rankings."""
    def count(value):
        return type(value) is int and value >= 0

    def number(value):
        return type(value) in (float, int) and isfinite(value)

    axes = ('queries', 'groups', 'documents', 'positives', 'width', 'states', 'eligible_pairs', 'top_slots', 'draws')
    require(set(data) == {*axes, 'schema', 'panel', 'singletons', 'cancellations', 'coordinate_bytes', 'readers',
                          'contrasts', 'seed', 'halfwidth'} and all(positive(data[k]) for k in axes), 'invalid summary')
    n, groups, d, p, w, states, pairs, slots, _ = (data[k] for k in axes)
    single, cancelled = data['singletons'], data['cancellations']
    require(data['schema'] == SCHEMA and data['panel'] in ('plain', 'dated') and data['seed'] == fixed.SEED
            and 2 <= groups <= n and (data['panel'] == 'dated' or groups == n)
            and n <= p <= pairs <= n*d and n <= slots <= min(10*n, pairs) and (d > 10 or slots == pairs)
            and count(single) and count(cancelled) and single + cancelled <= d and states == 2*d - single
            and data['coordinate_bytes'] == dict(B=d*w*4, P=d*w*4, X=states*w*2)
            and all(positive(x) for x in data['coordinate_bytes'].values())
            and number(data['halfwidth']) and 0 <= data['halfwidth'] <= 2, 'inconsistent population or budget')
    readers, effects = data['readers'], data['contrasts']
    require(set(readers) == set(READERS) and set(effects) == {a+'-'+b for a, b in CONTRASTS}, 'missing reader')
    for score in readers.values():
        require(set(score) == {'nDCG@10', 'R@1000'} and all(number(x) and 0 <= x <= 1+1e-12 for x in score.values())
                and (d > 1000 or score['R@1000'] == 1), 'invalid macro scores')
    for a, b in CONTRASTS:
        item = effects[a+'-'+b]
        fields = ('wins', 'losses', 'ties', 'ordered10', 'set10', 'common_slots')
        require(set(item) == {*fields, 'gap'} and all(count(item[k]) for k in fields), 'invalid margins')
        wins, losses, ties, same, matched, common = (item[k] for k in fields)
        gap = item['gap']
        require(wins + losses + ties == n and same <= min(matched, ties) and matched <= n
                and (d > 10 or matched == n) and max(2*slots-pairs, matched, slots-10*(n-matched)) <= common <= slots-(n-matched)
                and number(gap) and -losses/n-1e-12 <= gap <= wins/n+1e-12
                and abs(readers[a]['nDCG@10'] - readers[b]['nDCG@10'] - gap) <= 1e-12, 'inconsistent paired results')
    return effects


def render(summary):
    from reader_tables import delta, interval, number, signs, table
    require(set(summary) == {'plain', 'dated'}, 'expected both cohorts')
    body = []
    for panel, title in [('plain', 'Plain'), ('dated', 'Dated')]:
        data = summary[panel]
        effects = check(data)
        require(data['panel'] == panel and data['draws'] == fixed.DRAWS, 'panel or draw mismatch')
        for k, ref in (('B', None), *CONTRASTS):
            scores = data['readers'][k]
            base = [number(scores['nDCG@10']), number(scores['R@1000'])]
            if ref is None:
                body.append([title, k, *base, *['--']*6])
            else:
                item = effects[k+'-'+ref]
                gap, width = item['gap'], data['halfwidth']
                body.append(['', k+' vs. '+ref, *base, delta(gap), interval((gap-width, gap+width)),
                             signs(item, data['queries']), item['ordered10'], item['set10'], item['common_slots']])
    return table('llrrrrrrrr', ['Panel', 'Reader', 'nDCG', 'R@1k', 'Gap', 'Joint band', '+/--/=', 'Same 10',
                               'Same set', 'Overlap'], body)


def example():
    """Different winners for B, P and X, including a zero mean and a maximum tie."""
    docs = [dict(id=d) for d in 'ABC']
    queries = [dict(id='q'+d, split='dev', positive_ids=[d], source_document_id=None, excluded_ids=[])
               for d in 'ABC']
    leaves = np.array([(1, 0), (-1, 0), (.8, .6), (1, 0), (0, 1)], dtype='<f4')
    roots, states, offsets = compose((leaves, np.array([3, 1, 2, 3, 4], dtype='<i8'),
                                     np.array([0, 2, 3, 5], dtype='<i8')), len(docs))
    projected = pool((np.eye(2, dtype='<f4')[[0, 1, 0, 1]], np.array([2, 5, 3, 4], dtype='<i8'),
                      np.array([0, 1, 2, 4], dtype='<i8')), len(queries))
    return docs, queries, roots, projected, states, offsets


def load(directory, mode):
    import torch
    torch.set_num_threads(1)
    docs, queries = (list(records(directory / f'{key}.jsonl')) for key in ('documents', 'queries'))
    require(docs and queries and all(isinstance(row, dict) for row in chain(docs, queries))
            and all(q.get('split') == 'dev' for q in queries)
            and all(d.get('split', 'dev') == 'dev' for d in docs), 'expected DEV inputs')
    ft._index(docs)
    ft._index(queries)
    if mode == 'text':
        require(all(isinstance(x.get('text'), str) and x['text'].strip()
                    and not re.search(r'[\x00\ud800-\udfff]', x['text']) for x in chain(docs, queries)), 'invalid text')
        encoder, _ = native.native_encoder()
        def axis(rows, name):
            return native.block_axis(rows, native.encode_blocks(encoder, rows, name))
    else:
        require(mode == 'blocks', 'unknown feature source')
        def axis(rows, name):
            def array(field):
                x = np.load(directory / (name+'-'+field+'.npy'), allow_pickle=False)
                require(isinstance(x, np.ndarray), 'expected a single NPY array')
                return x
            ids = array('ids')
            require(ids.dtype.kind == 'U' and ids.shape == (len(rows),)
                    and all(name == row['id'] for name, row in zip(ids, rows, strict=True)), 'block order mismatch')
            return array('blocks'), array('counts'), array('offsets')
    roots, segments, offsets = compose(axis(docs, 'document'), len(docs))
    return docs, queries, roots, pool(axis(queries, 'query'), len(queries)), segments, offsets


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    score = sub.add_parser('measure')
    score.add_argument('panel', choices=('plain', 'dated'))
    score.add_argument('mode', choices=('blocks', 'text'))
    score.add_argument('directory', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('summary', type=Path)
    output = replay.add_mutually_exclusive_group()
    output.add_argument('--check', type=Path)
    output.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'replay':
            summary = parse(args.summary.read_bytes())
            content = render(summary).encode()
            if args.check:
                require(args.check.read_bytes() == content, 'table differs')
            elif args.write:
                with args.write.open('xb') as f:
                    f.write(content)
            else:
                print(json.dumps(summary, indent=2, allow_nan=False))
        elif args.operation == 'example':
            print(json.dumps(dict(constructed=True, result=measure('plain', *example())), indent=2, allow_nan=False))
        else:
            print(json.dumps(measure(args.panel, *load(args.directory, args.mode)), indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, KeyError, TypeError, ArithmeticError, ImportError, RuntimeError):
        parser.error('check the offline model, input axes, eligibility, summary and output paths')


if __name__ == '__main__':
    main()
