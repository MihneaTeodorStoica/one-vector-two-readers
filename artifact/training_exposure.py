"""Audit the two logged retrieval pools against TRAIN labels, not GPU memory.

python -IB artifact/training_exposure.py measure PRIVATE_DIRECTORY
python -IB artifact/training_exposure.py replay RESULTS.json [--check TABLE | --write TABLE]

The private directory contains documents.jsonl, queries.jsonl, masked.jsonl,
fresh.jsonl and schedule.json. Supply the complete admitted TRAIN tables,
ordered optimizer logs, and the explicit document_ids, sources, updates,
batch_size and minimum_pool. Authenticate these inputs separately. The public
replay needs no identifiers and cannot establish the provenance of the logs.
"""

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
from itertools import zip_longest
import json
from math import isfinite
from pathlib import Path
import sys


SCHEMA = 'retrieval_exposure/1'
NAMES = {'fiqa': 'FiQA', 'mldr_en': 'English MLDR', 'msmarco_qa_v2_1': 'MS MARCO',
         'narrativeqa': 'NarrativeQA', 'natural_questions': 'Natural Questions', 'ecthr_pcr': 'ECtHR-PCR'}
CELLS = ('other_source', 'excluded', 'sibling', 'original', 'additional', 'assumed_negative')
FIELDS = ('query_ids', 'document_ids', 'candidate_count', 'effective_assumed_negatives_per_query',
          'effective_assumed_negatives', 'positive_mask_sha256', 'allowed_mask_sha256',
          'next_update_lr', 'document_token_presentations', 'query_token_presentations', 'leaf_presentations')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(x):
    return type(x) is int and x > 0


def identifiers(values):
    return (type(values) is list and values and all(isinstance(s, str) and s for s in values)
            and len(set(values)) == len(values))


def calendar(row):
    if row['source'] != 'ecthr_pcr':
        return None
    value = row.get('date')
    require(isinstance(value, str) and date.fromisoformat(value).isoformat() == value, 'expected an ISO date')
    return value


def population(documents, queries, document_ids, sources):
    """Form the wording union before filtering queries with out-of-pool labels."""
    require(identifiers(sources) and set(sources) <= NAMES.keys(), 'invalid TRAIN sources')
    require(identifiers(document_ids), 'expected explicit unique TRAIN document IDs')
    pool = set(document_ids)
    catalog = {}
    outside = set()
    by_source = {}
    for row in documents:
        source, doc, group = row['source'], row['id'], row['group']
        require(row['split'] == 'train' and source in sources and isinstance(doc, str) and doc
                and isinstance(group, str) and group and doc not in by_source, 'invalid TRAIN document axis')
        by_source[doc] = source
        if doc in pool:
            catalog[doc] = source, group, calendar(row)
        else:
            outside.add(group)
    require(catalog.keys() == pool and not any(g in outside for _, g, _ in catalog.values()),
            'missing document or split content family')
    eligible = {}
    wording = defaultdict(set)
    linked_ids = set()
    seen = set()
    for row in queries:
        qid, source = row['id'], row['source']
        require(row['split'] == 'train' and source in sources and row.get('eligible') is True
                and row.get('fit_admission') is not False and isinstance(qid, str) and qid and qid not in seen,
                'invalid or duplicate TRAIN query')
        seen.add(qid)
        require(identifiers(row['positive_ids']) and isinstance(row['text'], str) and row['text'].strip(),
                'missing wording or original positives')
        original = set(row['positive_ids'])
        require(all(by_source.get(d) == source for d in original),
                'unknown or cross-source original label')
        key = source, ' '.join(row['text'].casefold().split())
        wording[key].update(original & pool)
        linked_ids.update(original)
        if original <= pool:
            excluded = row.get('excluded_ids', [])
            linked = row.get('source_document_id')
            require(isinstance(excluded, list) and all(isinstance(s, str) and s for s in excluded)
                    and (linked is None or isinstance(linked, str)), 'invalid exclusion list')
            eligible[qid] = key, original, {qid, linked, *excluded}, calendar(row)
    labels = {}
    for qid, (key, original, blocked, cutoff) in eligible.items():
        source, _ = key
        positives = {d for d in wording[key] if catalog[d][0] == source and d not in blocked
                     and (cutoff is None or catalog[d][2] < cutoff)}
        require(original <= positives, 'inadmissible original positive')
        labels[qid] = source, original, positives, {catalog[d][1] for d in positives}, blocked, cutoff
    return catalog, labels, pool - linked_ids


def digest(rows, columns, bits):
    # The first document is the most significant bit. Pad only the end of the
    # flattened row-major matrix, never individual rows for an odd pool width.
    size = rows * columns
    packed = (bits << (-size % 8)).to_bytes((size + 7) // 8, 'big')
    return hashlib.sha256(f'[{rows},{columns}]'.encode('ascii') + packed).hexdigest()


def check_pair(left, right, step, batch_size, minimum_pool):
    for row in (left, right):
        require(row is not None and positive(row['step']) and row['step'] == step, 'unpaired or noncontiguous step')
        count = row['candidate_count']
        require(positive(count) and count >= minimum_pool and len(row['query_ids']) == batch_size
                and len(row['document_ids']) == count, 'wrong batch or candidate count')
        negatives = row['effective_assumed_negatives_per_query']
        require(isinstance(negatives, list) and len(negatives) == batch_size and all(positive(n) and n < count for n in negatives)
                and type(row['effective_assumed_negatives']) in (float, int)
                and row['effective_assumed_negatives'] == sum(negatives) / batch_size, 'invalid logged negative counts or mean')
        require(type(row['next_update_lr']) in (float, int) and isfinite(row['next_update_lr']) and row['next_update_lr'] > 0
                and all(positive(row[k]) for k in ('document_token_presentations', 'query_token_presentations', 'leaf_presentations'))
                and row['document_token_presentations'] >= row['leaf_presentations'] >= count
                and row['query_token_presentations'] >= batch_size, 'invalid logged exposure')
    require(all(left[k] == right[k] for k in FIELDS), 'unaligned retrieval exposures')
    require(identifiers(left['query_ids']) and identifiers(left['document_ids']), 'duplicate or invalid batch IDs')


def measure(documents, queries, masked, fresh, *, sources, document_ids, updates, batch_size, minimum_pool,
            observe=None):
    """Optionally inspect each verified pool and its two row-major bit matrices."""
    require(all(positive(x) for x in (updates, batch_size, minimum_pool)), 'invalid schedule')
    catalog, labels, unlinked = population(documents, queries, document_ids, sources)
    eligible = Counter(v[0] for v in labels.values())
    catalog_size = Counter(v[0] for v in catalog.values())
    no_link = Counter(catalog[d][0] for d in unlinked)
    unlinked_cells = Counter()
    seen = {s: set() for s in sources}
    counts = {s: dict.fromkeys(CELLS, 0) for s in sources}
    negatives = {s: Counter() for s in sources}
    pools = Counter()
    for step, pair in enumerate(zip_longest(masked, fresh), 1):
        require(step <= updates, 'more updates than declared')
        row, other = pair
        check_pair(row, other, step, batch_size, minimum_pool)
        ids = row['document_ids']
        width = len(ids)
        pools[width] += 1
        candidates = defaultdict(list)
        unlinked_mask = 0
        present = set(ids)
        require(present <= catalog.keys(), 'unknown document in logged pool')
        for j, doc in enumerate(ids):
            source, group, published = catalog[doc]
            bit = 1 << (width - 1 - j)
            candidates[source].append((doc, group, published, bit))
            if doc in unlinked:
                unlinked_mask |= bit
        pos_mask = allow_mask = 0
        for qid, expected in zip(row['query_ids'], row['effective_assumed_negatives_per_query'], strict=True):
            require(qid in labels, 'ineligible query in log')
            source, original, known, families, blocked, cutoff = labels[qid]
            require(known <= present, 'required positive missing from pool')
            same = candidates[source]
            seen[source].add(qid)
            cells = counts[source]
            cells['other_source'] += width - len(same)
            cells['original'] += len(original)
            cells['additional'] += len(known) - len(original)
            pos = allowed = 0
            for doc, group, published, bit in same:
                if doc in blocked or (cutoff is not None and published >= cutoff):
                    cells['excluded'] += 1
                elif doc in known:
                    pos |= bit
                    allowed |= bit
                elif group in families:
                    cells['sibling'] += 1
                else:
                    allowed |= bit
            n = (allowed & ~pos).bit_count()
            require(n == expected and pos.bit_count() == len(known), 'reconstructed labels disagree with log')
            cells['assumed_negative'] += n
            unlinked_cells[source] += (allowed & ~pos & unlinked_mask).bit_count()
            negatives[source][n] += 1
            pos_mask = (pos_mask << width) | pos
            allow_mask = (allow_mask << width) | allowed
        require(digest(batch_size, width, pos_mask) == row['positive_mask_sha256'] and
                digest(batch_size, width, allow_mask) == row['allowed_mask_sha256'], 'reconstructed mask digest differs')
        if observe is not None:
            observe(step, ids, pos_mask, allow_mask)
    require(sum(pools.values()) == updates, 'incomplete trajectory')
    return dict(schema=SCHEMA, updates=updates, batch_size=batch_size, minimum_pool=minimum_pool,
                pools=sorted([k, v] for k, v in pools.items()),
                sources={s: dict(eligible=eligible[s], seen=len(seen[s]), cells=counts[s],
                                 documents=catalog_size[s], unlinked=no_link[s], unlinked_negative=unlinked_cells[s],
                                 negatives=sorted([k, v] for k, v in negatives[s].items())) for s in sources})


def histogram(rows):
    out = Counter()
    for k, weight in rows:
        require(positive(k) and positive(weight) and k not in out, 'invalid histogram bin')
        out[k] = weight
    return out


def describe(eligible, seen, cells, hist):
    n = sum(hist.values())
    stats = []
    for percentile in (5, 50, 95):
        cumulative = 0
        for count in sorted(hist):
            cumulative += hist[count]
            if 100 * cumulative >= n * percentile:
                stats.append(count)
                break
    return dict(eligible=eligible, seen=seen, presentations=n, cells=dict(cells), total=sum(cells.values()),
                mean=cells['assumed_negative'] / n if n else None, quantiles=stats,
                minimum=min(hist, default=None), maximum=max(hist, default=None))


def analyze(data):
    require(data['schema'] == SCHEMA and data['sources'] and data['sources'].keys() <= NAMES.keys(), 'unknown exposure data')
    steps, batch, minimum = data['updates'], data['batch_size'], data['minimum_pool']
    require(all(positive(x) for x in (steps, batch, minimum)), 'invalid declared schedule')
    pools = histogram(data['pools'])
    require(sum(pools.values()) == steps and min(pools) >= minimum, 'unreconciled pool sizes')
    sizes = min(pools), max(pools)
    rows = {}
    coverage = ('documents', 'unlinked', 'unlinked_negative')
    total = Counter()
    combined = Counter()
    for source, row in sorted(data['sources'].items()):
        cells, hist = row['cells'], histogram(row['negatives'])
        eligible, seen = row['eligible'], row['seen']
        n = sum(hist.values())
        require(positive(eligible) and type(seen) is int and 0 <= seen <= min(n, eligible) and n <= seen * steps,
                'impossible source coverage')
        require(set(cells) == set(CELLS) and all(type(x) is int and x >= 0 for x in cells.values())
                and sizes[0]*n <= sum(cells.values()) <= sizes[1]*n and cells['original'] >= n
                and max(hist, default=0) < min(sizes[1], row['documents']) and cells['assumed_negative'] == sum(k*v for k, v in hist.items()),
                'inconsistent candidate cells or effective negatives')
        docs, unlinked, uses = (row[k] for k in coverage)
        require(all(type(x) is int for x in (docs, unlinked, uses)) and 0 <= unlinked < docs
                and 0 <= uses <= min(unlinked*n, cells['assumed_negative'])
                and cells['assumed_negative'] - uses + cells['original'] + cells['additional'] <= (docs-unlinked)*n
                and sum(cells.values()) - cells['other_source'] <= docs*n, 'inconsistent TRAIN link coverage')
        total.update(cells)
        combined.update(hist)
        rows[source] = describe(eligible, seen, cells, hist) | {k: row[k] for k in coverage}
    require(sum(combined.values()) == batch*steps and sum(total.values()) == batch*sum(k*v for k, v in pools.items()),
            'source counts do not cover the paired batches')
    overall = describe(sum(r['eligible'] for r in rows.values()), sum(r['seen'] for r in rows.values()), total, combined)
    overall.update({k: sum(row[k] for row in rows.values()) for k in coverage})
    require(sizes[1] <= overall['documents'], 'pool exceeds the catalog')
    return dict(updates=steps, pools=dict(pools), sources=rows, overall=overall)


def render(report):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from reader_tables import table
    finally:
        sys.path.pop(0)
    first, second, links = [], [], []
    for key, row in [*report['sources'].items(), ('all', report['overall'])]:
        label = NAMES.get(key, 'All sources')
        summary = [f"{row['mean']:.2f}", *row['quantiles'], f"{row['minimum']}--{row['maximum']}"] if row['presentations'] else ['---']*5
        first.append([label, *[f'{row[k]:,}' for k in ('eligible', 'seen', 'presentations')], *summary])
        second.append([label, *[f"{row['cells'][k]:,}" for k in CELLS], f"{row['total']:,}"])
        links.append([label, *[f'{row[k]:,}' for k in ('documents', 'unlinked', 'unlinked_negative')]])
    return (table('lrrrrrrrr', ['Source', 'Eligible', 'Seen', 'Draws', 'Mean', 'P5', 'P50', 'P95', 'Range'], first)
            + '\n\\par\\medskip\n' + table('lrrrrrrr', ['Source', 'Other', 'Excluded', 'Sibling', 'Original', 'Added', 'Negative', 'Total'], second)
            + '\n\\par\\medskip\n' + table('lrrr', ['Source', 'Documents', 'Never linked', 'Negative cells on never-linked documents'], links))


def unique(items):
    row = dict(items)
    require(len(items) == len(row), 'duplicate JSON key')
    return row


def finite(text):
    value = float(text)
    require(isfinite(value), 'nonfinite JSON value')
    return value


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=finite, parse_float=finite)


def records(path):
    with path.open('rb') as f:
        for line in f:
            require(line.endswith(b'\n'), 'unterminated record')
            yield parse(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('measure').add_argument('inputs', type=Path)
    replay = modes.add_parser('replay')
    replay.add_argument('results', type=Path)
    group = replay.add_mutually_exclusive_group()
    group.add_argument('--check', type=Path)
    group.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.mode == 'measure':
            names = ('documents', 'queries', 'masked', 'fresh')
            data = measure(*(records(args.inputs / (name + '.jsonl')) for name in names),
                           **parse((args.inputs / 'schedule.json').read_bytes()))
            analyze(data)
            print(json.dumps(data, sort_keys=True, allow_nan=False))
            return
        report = analyze(parse(args.results.read_bytes()))
        if not (args.check or args.write):
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        output = render(report).encode()
        if args.write:
            with args.write.open('xb') as f:
                f.write(output)
        else:
            require(args.check.read_bytes() == output, 'exposure table differs from counts')
        print(f"{report['updates']} paired updates, {report['overall']['presentations']} query presentations per arm")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
