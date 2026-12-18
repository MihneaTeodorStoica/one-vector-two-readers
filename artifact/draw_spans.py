"""Regenerate masked pretraining inputs from ordered TRAIN lengths, not training logs.

python -IB artifact/draw_spans.py example
python -IB artifact/draw_spans.py generate INPUTS
python -IB artifact/draw_spans.py replay COUNTS.json [--check TABLE | --write TABLE]

INPUTS contains documents.jsonl (one admitted record per document in feature
cache order) and schedule.json. No token IDs, vectors or judgments are needed.
The unit is an absolute position within a document, not a unique text string.
"""

import argparse
from collections import Counter, defaultdict
import json
from math import ceil
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from training_exposure import parse, positive, records, require


SCHEMA = 'masked_exposure/1'
FIELDS = ('spans', 'windows', 'new_documents', 'new_positions', 'phase_targets',
          'unseen', 'context_first', 'repeat', 'represented_tokens', 'hidden_tokens')


def phases(schedule):
    require(set(schedule) == {'seed', 'batch_size', 'leaf_content_tokens', 'mask_span', 'mask_fraction', 'curriculum'},
            'wrong schedule fields')
    require(type(schedule['seed']) is int and 0 <= schedule['seed'] < 2**32
            and all(positive(schedule[k]) for k in ('batch_size', 'leaf_content_tokens', 'mask_span'))
            and type(schedule['mask_fraction']) is float and 0 < schedule['mask_fraction'] < 1,
            'invalid sampling parameters')
    curriculum = schedule['curriculum']
    require(type(curriculum) is list and curriculum, 'expected at least one phase')
    previous, width = 0, 1
    for item in curriculum:
        end, size = item['until_step'], item['span_leaves']
        require(set(item) == {'until_step', 'span_leaves'} and positive(end) and positive(size)
                and end > previous and size > width, 'expected increasing endpoints and widths of at least two')
        targets = min(size - 1, ceil(size * schedule['mask_fraction']))
        yield previous + 1, end, size, targets
        previous, width = end, size


def population(documents, capacity):
    """Keep encounter order within a family; sorting IDs can change the draws."""
    result = {}
    for row in documents:
        doc, group, source = row['id'], row['group'], row['source']
        require(all(isinstance(x, str) and x.strip() for x in (doc, group, source)) and doc not in result
                and row['split'] == 'train' and row['fit_admission'] is True and row['eligible'] is True,
                'expected unique admitted TRAIN documents')
        counts = row['counts']
        require(type(counts) is list and counts and all(positive(x) and x == capacity for x in counts[:-1])
                and positive(counts[-1]) and counts[-1] <= capacity, 'expected complete consecutive leaf counts')
        result[doc] = source, group, len(counts), capacity - counts[-1]
    require(result, 'empty TRAIN population')
    return result


def mask(rng, width, count, run):
    """Draw starts, not disjoint runs. Stop at the requested number of targets."""
    bits = 0
    while bits.bit_count() < count:
        first = int(rng.integers(width))
        for position in range(first, min(first + run, width)):
            bits |= 1 << position
            if bits.bit_count() == count:
                break
    return bits


def generate(documents, schedule, *, observe=None):
    """Return aggregate counts and terminal PCG state. The callback sees private span records."""
    stages = list(phases(schedule))
    batch, capacity = schedule['batch_size'], schedule['leaf_content_tokens']
    axis = population(documents, capacity)
    rng = np.random.Generator(np.random.PCG64(schedule['seed']))
    represented, targeted = {}, {}
    result = dict(schema=SCHEMA, schedule=schedule, documents=len(axis), phases=[])
    for first, last, width, count in stages:
        groups = defaultdict(lambda: defaultdict(list))
        short = 0
        for doc, (source, group, length, _) in axis.items():
            if length < width:
                short += 1
            else:
                groups[source][group].append(doc)
        families = {s: sorted(g) for s, g in groups.items() if len(g) >= batch}
        sources = sorted(families)
        require(sources, 'no source has enough distinct eligible families')
        totals = {s: dict.fromkeys(FIELDS, 0) for s in sources}
        result['phases'].append(dict(too_short=short, families={s: len(g) for s, g in groups.items()}, sources=totals))
        windows, this_phase = {}, {}
        full = (1 << width) - 1
        for step in range(first, last + 1):
            source = sources[int(rng.integers(len(sources)))]
            row, keys = totals[source], families[source]
            row['spans'] += batch
            spans = [] if observe else None
            for index in rng.choice(len(keys), batch, replace=False):
                group = keys[index]
                members = groups[source][group]
                doc = members[int(rng.integers(len(members)))]
                _, _, length, deficit = axis[doc]
                start = int(rng.integers(length - width + 1))
                end = start + width
                bits = mask(rng, width, count, schedule['mask_span'])
                tail = deficit if end == length else 0
                hidden = count * capacity - (tail if bits >> (width - 1) else 0)
                row['represented_tokens'] += width * capacity - tail
                row['hidden_tokens'] += hidden
                prior = represented.get(doc, 0)
                masked = targeted.get(doc, 0)
                positions, targets = full << start, bits << start
                # One document per family: no earlier draw in this update can change its history.
                row['unseen'] += (targets & ~prior).bit_count()
                row['context_first'] += (targets & prior & ~masked).bit_count()
                row['repeat'] += (targets & masked).bit_count()
                row['new_documents'] += not prior
                row['new_positions'] += (positions & ~prior).bit_count()
                represented[doc] = prior | positions
                targeted[doc] = masked | targets
                windows[doc] = windows.get(doc, 0) | (1 << start)
                this_phase[doc] = this_phase.get(doc, 0) | targets
                if observe:
                    spans.append(dict(document_id=doc, group=group, source=source, start_leaf=start, end_leaf=end,
                                      start_token=start * capacity, end_token=end * capacity - tail,
                                      masked_positions=[i for i in range(width) if bits & (1 << i)], masked_tokens=hidden))
            if observe:
                observe(step, spans)
        for doc, starts in windows.items():
            row = totals[axis[doc][0]]
            row['windows'] += starts.bit_count()
            row['phase_targets'] += this_phase[doc].bit_count()
    return result, rng.bit_generator.state


def analyze(data):
    """Validate disjoint margins. Phase-specific distinct target counts are not additive."""
    require(set(data) == {'schema', 'schedule', 'documents', 'phases'} and data['schema'] == SCHEMA
            and positive(data['documents']), 'wrong exposure schema')
    schedule = data['schedule']
    batch, cap = schedule['batch_size'], schedule['leaf_content_tokens']
    combined, history = Counter(), defaultdict(Counter)
    reports = []
    previous = None
    for (first, last, width, count), stage in zip(phases(schedule), data['phases'], strict=True):
        groups, sources, short = stage['families'], stage['sources'], stage['too_short']
        require(set(stage) == {'families', 'too_short', 'sources'} and type(short) is int and 0 <= short < data['documents']
                and all(isinstance(s, str) and s and positive(n) for s, n in groups.items())
                and sum(groups.values()) <= data['documents'] - short and sources
                and set(sources) == {s for s, n in groups.items() if n >= batch}, 'incorrect family support')
        if previous is not None:
            require(short >= previous['too_short'] and all(n <= previous['families'].get(s, 0) for s, n in groups.items()),
                    'long windows cannot add eligible families')
        previous = stage
        sums = Counter()
        for source, row in sources.items():
            require(set(row) == set(FIELDS) and all(type(n) is int and n >= 0 for n in row.values()), 'invalid exposure count')
            prior = history[source]
            n, windows, docs = row['spans'], row['windows'], row['new_documents']
            new, distinct = row['unseen'] + row['context_first'], row['phase_targets']
            tokens, hidden = row['represented_tokens'], row['hidden_tokens']
            require(n % batch == 0 and docs <= windows <= n and docs * width <= row['new_positions'] <= windows * width
                    and docs * count <= row['unseen'] <= row['new_positions'] and new + row['repeat'] == n * count
                    and new <= distinct <= min(n * count, windows * width, prior['targets'] + new)
                    and (not n or (min(windows, docs + prior['documents']) >= batch and distinct >= batch * count))
                    and prior['targets'] + new <= prior['positions'] + row['new_positions'], 'inconsistent target chronology')
            require(n * ((width - 1) * cap + 1) <= tokens <= n * width * cap
                    and n * ((count - 1) * cap + 1) <= hidden <= n * count * cap
                    and 0 <= tokens - hidden <= n * (width - count) * cap, 'impossible token totals')
            prior.update(documents=docs, positions=row['new_positions'], targets=new)
            sums.update(row)
        require(sums['spans'] == batch * (last - first + 1) and sums['new_documents'] <= data['documents'] - short,
                'incomplete phase or impossible document count')
        reports.append(dict(width=width, **sums))
        del sums['phase_targets']
        combined.update(sums)
    require(combined['new_documents'] <= data['documents'], 'more seen documents than the population')
    combined['distinct_targets'] = combined['unseen'] + combined['context_first']
    combined['predictions'] = combined['distinct_targets'] + combined['repeat']
    combined['context_only'] = combined['new_positions'] - combined['distinct_targets']
    return dict(phases=reports, overall=dict(combined))


def render(report):
    from reader_tables import table
    fields = ('spans', 'windows', 'unseen', 'context_first', 'repeat')
    rows = [[row.get('width', 'All'), *[f'{row[k]:,}' for k in fields]]
            for row in [*report['phases'], report['overall']]]
    return table('lrrrrr', ['Width', 'Draws', 'Windows', 'Unseen', 'Context first', 'Repeat'], rows)


def example():
    schedule = dict(seed=17, batch_size=2, leaf_content_tokens=4, mask_span=2, mask_fraction=.3,
                    curriculum=[dict(until_step=6, span_leaves=4), dict(until_step=10, span_leaves=8)])
    documents = [dict(id=str(j), group=str(group), source=source, split='train', eligible=True, fit_admission=True,
                      counts=[4] * (length - 1) + [2])
                 for j, (source, group, length) in enumerate([('x', 1, 8), ('x', 1, 9), ('x', 2, 8),
                                                            ('y', 3, 5), ('y', 4, 8), ('z', 5, 3)])]
    return dict(documents=documents, schedule=schedule)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    sub.add_parser('generate').add_argument('inputs', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('counts', type=Path)
    out = replay.add_mutually_exclusive_group()
    out.add_argument('--check', type=Path)
    out.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'example':
            result = dict(constructed=True, **analyze(generate(**example())[0]))
        elif args.operation == 'generate':
            schedule = parse((args.inputs / 'schedule.json').read_bytes())
            result, _ = generate(records(args.inputs / 'documents.jsonl'), schedule)
            analyze(result)
        else:
            result = analyze(parse(args.counts.read_bytes()))
            if args.check or args.write:
                display = render(result).encode()
                if args.write:
                    with args.write.open('xb') as f:
                        f.write(display)
                else:
                    require(args.check.read_bytes() == display, 'masked exposure table differs from counts')
                print('Checked masked exposure counts and target reuse')
                return
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
