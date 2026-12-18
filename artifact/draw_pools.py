"""Regenerate equal-source, zero-hard-negative retrieval draws without training logs.

python -IB artifact/draw_pools.py example
python -IB artifact/draw_pools.py generate INPUTS --seed 17
python -IB artifact/draw_pools.py replay RESULTS [--check TABLE | --write TABLE]

Generation reads only documents.jsonl, queries.jsonl and schedule.json in the
training_exposure format. Preserve the published query order and original
subset order within each document family. Shape checks do not prove lineage.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_exposure as exposure
from training_exposure import positive, require


SCHEMA = 'candidate_origins/1'
STAGES = ('batch', 'cover', 'fill')
FIELDS = ('draws', 'positives', *STAGES, 'without_fill')


def negative(doc, meta, label):
    source, _, _, families, blocked, cutoff = label
    return (meta[0] == source and meta[1] not in families and doc not in blocked
            and (cutoff is None or meta[2] < cutoff))


def cover(patterns, rows, rng):
    """One bit per still-uncovered row, in query order; columns in catalog order."""
    if not rows:
        return []
    # The published sampler permutes eligible columns before deduplicating
    # their patterns. Even columns covering exactly the same rows consume RNG.
    candidates = [i for i, mask in enumerate(patterns) if mask]
    first = {}
    for i in rng.permutation(candidates):
        first.setdefault(patterns[i], int(i))
    # np.unique on little-bit-order packed columns compares byte 0 first.
    size = (rows + 7) // 8
    order = sorted(first, key=lambda x: x.to_bytes(size, 'little'))
    options = {1 << j: [mask for mask in order if mask & (1 << j)] for j in range(rows)}
    require(all(options.values()), 'no admissible negative for a selected query')
    missing = (1 << rows) - 1
    selected = []
    # Capacity is at least one slot per selected query, so no feasible first
    # choice can force the original cover search to backtrack.
    for bit in sorted(options, key=lambda b: len(options[b])):
        if missing & bit:
            best = max(options[bit], key=lambda mask: (mask & missing).bit_count())
            selected.append(first[best])
            missing &= ~best
    return selected


def pool_for(labels, catalog, pool, minimum, rng):
    ids = list(dict.fromkeys(d for label in labels for d in sorted(label[2])))
    batch = len(ids)
    missing = [label for label in labels if not any(negative(d, catalog[d], label) for d in ids)]
    if missing:
        patterns = [sum(1 << j for j, label in enumerate(missing) if negative(d, catalog[d], label)) for d in pool]
        ids.extend(pool[i] for i in cover(patterns, len(missing), rng))
    required = len(ids)
    if required < minimum:
        # Draw the entire nominal width, not just the shortfall. After
        # deduplication at least that many columns remain from the draw alone.
        extra = rng.choice(len(pool), minimum, replace=False)
        ids = list(dict.fromkeys([*ids, *(pool[i] for i in extra)]))[:minimum]
    return ids, batch, required


def generate(documents, queries, *, sources, document_ids, updates, batch_size, minimum_pool, seed, observe=None):
    """Return anonymous counts and final PCG state. Local audit hooks receive private draws."""
    require(all(positive(n) for n in (updates, batch_size, minimum_pool)) and type(seed) is int and 0 <= seed < 2**32,
            'invalid step count, widths or seed')
    catalog, labels, _ = exposure.population(documents, queries, document_ids, sources)
    pool = sorted(document_ids, key=lambda d: hashlib.sha256(catalog[d][1].encode()).digest())
    axis = list(labels)
    freq = Counter(labels[q][0] for q in axis)
    require(len(axis) >= batch_size and len(pool) >= minimum_pool and set(freq) == set(sources),
            'insufficient eligible queries, documents or sources')
    weights = np.array([1. / freq[labels[q][0]] for q in axis])
    weights /= weights.sum()
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = {s: dict.fromkeys(FIELDS, 0) for s in sources}
    columns = dict.fromkeys(STAGES, 0)
    widths = Counter()
    repairs = 0
    for step in range(1, updates + 1):
        qids = [axis[i] for i in rng.choice(len(axis), batch_size, replace=False, p=weights)]
        selected = [labels[q] for q in qids]
        ids, batch, required = pool_for(selected, catalog, pool, minimum_pool, rng)
        width = len(ids)
        widths[width] += 1
        repairs += required > batch
        columns['batch'] += batch
        columns['cover'] += required - batch
        columns['fill'] += width - required
        candidates = defaultdict(list)
        for j, d in enumerate(ids):
            meta = catalog[d]
            candidates[meta[0]].append((d, meta, 1 << (width - 1 - j)))
        pos_mask = allow_mask = 0
        effective = []
        for label in selected:
            source, _, known, *_ = label
            pos = neg = 0
            for doc, meta, bit in candidates[source]:
                if doc in known:
                    pos |= bit
                elif negative(doc, meta, label):
                    neg |= bit
            n = neg.bit_count()
            require(n and pos.bit_count() == len(known), 'incomplete candidate coverage')
            effective.append(n)
            pos_mask = (pos_mask << width) | pos
            allow_mask = (allow_mask << width) | pos | neg
            other = (neg >> (width - batch)).bit_count()
            mandatory = (neg >> (width - required)).bit_count()
            stats = counts[source]
            stats['draws'] += 1
            stats['positives'] += len(known)
            stats['batch'] += other
            stats['cover'] += mandatory - other
            stats['fill'] += n - mandatory
            stats['without_fill'] += mandatory == n
        if observe is not None:
            observe(dict(step=step, query_ids=qids, document_ids=ids, candidate_count=width,
                         positive_mask_sha256=exposure.digest(batch_size, width, pos_mask),
                         allowed_mask_sha256=exposure.digest(batch_size, width, allow_mask),
                         effective_assumed_negatives_per_query=effective), batch, required)
    data = dict(schema=SCHEMA, seed=seed, updates=updates, minimum_pool=minimum_pool, batch_size=batch_size,
                pools=sorted([k, v] for k, v in widths.items()), cover_steps=repairs, columns=columns, sources=counts)
    return data, rng.bit_generator.state


def analyze(data, reference=None):
    """Reconcile position totals against loss cells and optional saved-pool margins."""
    steps, batch, minimum, repairs = (data[k] for k in ('updates', 'batch_size', 'minimum_pool', 'cover_steps'))
    require(data['schema'] == SCHEMA and type(data['seed']) is int and 0 <= data['seed'] < 2**32
            and all(positive(n) for n in (steps, batch, minimum)) and type(repairs) is int and 0 <= repairs <= steps,
            'invalid draw schedule')
    columns, rows, widths = data['columns'], data['sources'], exposure.histogram(data['pools'])
    require(rows and rows.keys() <= exposure.NAMES.keys() and set(columns) == set(STAGES)
            and all(type(n) is int and n >= 0 for n in columns.values()) and sum(widths.values()) == steps
            and min(widths) >= minimum and sum(columns.values()) == sum(k*v for k, v in widths.items())
            and repairs <= columns['cover'] <= batch * repairs and columns['batch'] >= steps,
            'unreconciled pool columns')
    if reference is not None:
        ref = exposure.analyze(reference)
        require(rows.keys() == ref['sources'].keys() and all(data[k] == reference[k] for k in (
            'updates', 'batch_size', 'minimum_pool', 'pools')), 'exposure axes disagree')
    total = Counter()
    for source, row in rows.items():
        require(set(row) == set(FIELDS) and all(type(n) is int and n >= 0 for n in row.values()), 'invalid origin count')
        n, empty = row['draws'], row['without_fill']
        negatives = sum(row[k] for k in STAGES)
        require(0 <= empty <= n <= batch*steps and row['positives'] >= n and 0 <= n-empty <= row['fill']
                and empty <= row['batch'] + row['cover'] and row['fill'] <= (n-empty)*(max(widths)-1)
                and negatives + row['positives'] <= n*max(widths), 'impossible source margin')
        if reference is not None:
            prior = ref['sources'][source]
            cells = prior['cells']
            require(n == prior['presentations'] and negatives == cells['assumed_negative']
                    and row['positives'] == cells['original'] + cells['additional'], 'exposure cells disagree')
        total.update(row)
    require(total['draws'] == steps*batch and columns['batch'] <= total['positives']
            and total['positives'] + total['batch'] <= columns['batch']*batch
            and columns['cover'] <= total['cover'] <= columns['cover']*batch and total['fill'] <= columns['fill']*batch,
            'candidate stages disagree with negative cells')
    return dict(columns=columns, cover_steps=repairs, sources=dict(sorted(rows.items())), overall=dict(total))


def render(report):
    from reader_tables import table
    rows = [[exposure.NAMES.get(source, 'All sources'), *[f'{row[k]:,}' for k in ('draws', *STAGES, 'without_fill')]]
            for source, row in [*report['sources'].items(), ('all', report['overall'])]]
    return table('lrrrrr', ['Source', 'Draws', 'Batch positive', 'Cover', 'Fill', 'No fill'], rows)


def example():
    docs = [dict(id=d, source=s, group='a' if d == 'b' else d, split='train')
            for s, names in [('fiqa', 'abcde'), ('mldr_en', 'xyz')] for d in names]
    queries = [dict(id='q' + d, source=s, split='train', text=d, eligible=True, positive_ids=[d])
               for s, d in [('fiqa', 'a'), ('fiqa', 'c'), ('mldr_en', 'x')]]
    queries[0]['excluded_ids'] = ['d']
    return dict(documents=docs, queries=queries, sources=['fiqa', 'mldr_en'], document_ids=[d['id'] for d in docs],
                updates=12, batch_size=3, minimum_pool=7, seed=17)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    run = sub.add_parser('generate')
    run.add_argument('inputs', type=Path)
    run.add_argument('--seed', type=int, required=True)
    replay = sub.add_parser('replay')
    replay.add_argument('results', type=Path)
    out = replay.add_mutually_exclusive_group()
    out.add_argument('--check', type=Path)
    out.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'replay':
            result = analyze(*(exposure.parse((args.results / name).read_bytes()) for name in ('origins.json', 'exposure.json')))
            if args.check or args.write:
                output = render(result).encode()
                if args.write:
                    with args.write.open('xb') as f:
                        f.write(output)
                else:
                    require(args.check.read_bytes() == output, 'origin display differs from counts')
                print('Checked insertion stages against recorded-pool exposure')
                return
        elif args.operation == 'example':
            result = dict(constructed=True, **analyze(generate(**example())[0]))
        else:
            spec = exposure.parse((args.inputs / 'schedule.json').read_bytes())
            require(set(spec) == {'sources', 'updates', 'batch_size', 'minimum_pool', 'document_ids'}, 'wrong schedule fields')
            result, _ = generate(exposure.records(args.inputs / 'documents.jsonl'), exposure.records(args.inputs / 'queries.jsonl'),
                                 seed=args.seed, **spec)
            analyze(result)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
