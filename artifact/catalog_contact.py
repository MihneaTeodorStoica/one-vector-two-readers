"""Which shared catalog documents actually entered the recorded training runs?

python -IB artifact/catalog_contact.py measure PRIVATE_DIRECTORY
python -IB artifact/catalog_contact.py replay RESULTS [--check TABLE | --write TABLE]

Measure uses the paired input files in training_exposure.py plus catalog.json
and spans.jsonl. Supply only completed, authenticated steps. The public replay
uses counts, not private IDs. Membership in a loss is not a relevance judgment.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training_exposure as exposure
from training_exposure import identifiers, parse, positive, records, require


# A column can be positive for one query and negative for a different query.
POOL, POS, NEG = 1, 2, 4
ROLE = {0: 'absent', POOL: 'pool_only', POOL | POS: 'positive',
        POOL | NEG: 'negative', POOL | POS | NEG: 'both'}
BITS = {name: flag for flag, name in ROLE.items()}
SCHEMA = 'catalog_contact/1'


def columns(bits, width):
    """OR the rows of an unpadded row-major matrix, preserving column order."""
    row = (1 << width) - 1
    result = 0
    while bits:
        result |= bits & row
        bits >>= width
    return result


def pretraining(spans, train, updates, size):
    seen = set()
    count = 0
    for count, item in enumerate(spans, 1):
        ids = item['document_ids']
        require(positive(item['step']) and item['step'] == count <= updates and identifiers(ids)
                and len(ids) == size and train.issuperset(ids), 'invalid completed pretraining batch')
        seen.update(ids)
    require(count == updates, 'incomplete pretraining steps')
    return seen


def measure(documents, queries, masked, fresh, spans, schedule, *, candidate_ids, target_ids,
            prefix, pretrain_updates, spans_per_update):
    """Return the joint contact histogram and the original paired exposure counts."""
    updates = schedule['updates']
    require(all(positive(x) for x in (updates, prefix, pretrain_updates, spans_per_update)) and prefix < updates,
            'expected an earlier prefix and a common endpoint')
    require(identifiers(schedule['document_ids']) and identifiers(candidate_ids) and identifiers(target_ids),
            'expected distinct document and target IDs')
    train, candidates = set(schedule['document_ids']), set(candidate_ids)
    shared = train & candidates
    require(candidates.issuperset(target_ids) and shared.isdisjoint(target_ids), 'missing or shared judged target')
    pretrained = pretraining(spans, train, pretrain_updates, spans_per_update)
    linked = set()

    def published_queries():
        for q in queries:
            linked.update(q['positive_ids'])
            yield q

    before, after = {}, dict.fromkeys(shared, 0)

    def observe(step, ids, positive_bits, allowed_bits):
        yes = columns(positive_bits, len(ids))
        # Subtract at the cell level, not after reducing across queries.
        no = columns(allowed_bits & ~positive_bits, len(ids))
        for i, doc in enumerate(reversed(ids)):
            if doc in after:
                bit = 1 << i
                after[doc] |= POOL | (POS if yes & bit else 0) | (NEG if no & bit else 0)
        if step == prefix:
            before.update(after)

    counts = exposure.measure(documents, published_queries(), masked, fresh, observe=observe, **schedule)
    rows = Counter((doc in linked, doc in pretrained, ROLE[before[doc]], ROLE[after[doc]]) for doc in shared)
    return dict(schema=SCHEMA, candidates=len(candidates), targets=len(target_ids), train=len(train),
                matches=len(shared), prefix=prefix, updates=updates, pretrain_updates=pretrain_updates,
                spans_per_update=spans_per_update, pretrained=len(pretrained),
                rows=[[n, *key] for key, n in sorted(rows.items())]), counts


def summarize(rows, column, link):
    count = Counter()
    for row in rows:
        n, linked, pretrained = row[:3]
        if link is not None and link != linked:
            continue
        role = BITS[row[column]]
        count['shared'] += n
        count['pretrained'] += n * pretrained
        count['pooled'] += n * bool(role & POOL)
        count['allowed'] += n * bool(role & (POS | NEG))
        count['positive'] += n * bool(role & POS)
        count['negative'] += n * bool(role & NEG)
        count['both'] += n * (role == POOL | POS | NEG)
        count['pretrained_only'] += n * (pretrained and not role & (POS | NEG))
    count['pooled_only'] = count['pooled'] - count['allowed']
    count['either'] = count['allowed'] + count['pretrained_only']
    count['neither'] = count['shared'] - count['either']
    return {key: count[key] for key in ('shared', 'pretrained', 'pooled', 'pooled_only', 'allowed', 'positive',
                                         'negative', 'both', 'pretrained_only', 'either', 'neither')}


def analyze(data, counts, overlap):
    """Validate disjoint trajectories against both the loss and catalog margins."""
    paired = exposure.analyze(counts)
    pop = paired['overall']
    n, d, train, m, c = (data[key] for key in ('targets', 'candidates', 'train', 'matches', 'pretrained'))
    first, last, steps, batch = (data[key] for key in ('prefix', 'updates', 'pretrain_updates', 'spans_per_update'))
    require(data['schema'] == SCHEMA and all(positive(x) for x in (n, d, train, c, first, last, steps, batch))
            and type(m) is int and 0 <= m <= min(train, d-n) and batch <= c <= min(train, steps*batch)
            and first < last == paired['updates'] and train == pop['documents'], 'invalid population or schedule')
    require(overlap['schema'] == 'catalog_overlap/1' and [overlap[k] for k in ('queries', 'candidates', 'excluded')]
            == [n, d, m], 'disagreement with the catalog screen')
    rows = data['rows']
    seen = set()
    for weight, linked, pre, early, late in rows:
        key = linked, pre, early, late
        require(positive(weight) and type(linked) is bool and type(pre) is bool and key not in seen
                and early in BITS and late in BITS and BITS[early] & ~BITS[late] == 0
                and (linked or not BITS[late] & POS), 'invalid, repeated or nonmonotone document roles')
        seen.add(key)
    tables = {}
    for col, step in [(3, first), (4, last)]:
        section = {key: summarize(rows, col, flag) for key, flag in [('linked', True), ('unlinked', False), ('all', None)]}
        all_docs = section['all']
        require(all_docs['shared'] == m and all_docs['pretrained'] <= c <= train - m + all_docs['pretrained']
                and section['unlinked']['shared'] <= pop['unlinked'] <= train - section['linked']['shared']
                and all_docs['pooled'] <= min(sum(k*v for k, v in paired['pools'].items()), step*max(paired['pools']))
                and all_docs['positive'] <= pop['cells']['original'] + pop['cells']['additional']
                and section['unlinked']['negative'] <= pop['unlinked_negative']
                and section['linked']['negative'] <= pop['cells']['assumed_negative'] - pop['unlinked_negative'],
                'contact counts exceed available documents, pools or loss cells')
        tables[step] = section
    return dict(pretrained=c, matches=m, checkpoints=tables, trajectories=rows)


def render(report):
    """Show disjoint roles. Collapse endpoints only if no document changes role."""
    from reader_tables import table
    cells = report['trajectories']
    names = {'absent': 'Not pooled', 'pool_only': 'Pool only', 'positive': 'Pos. only',
             'negative': 'Neg. only', 'both': 'Both'}
    roles = [role for role in names if any(role in cell[3:] for cell in cells)]
    early, late = report['checkpoints']
    endpoints = [(f'{early:,}', 3), (f'{late:,}', 4)]
    if all(cell[3] == cell[4] for cell in cells):
        endpoints = [(f'{early:,} / {late:,}', 3)]
    rows = []
    for step, column in endpoints:
        totals = Counter()
        for linked in (True, False):
            for pre in (True, False):
                counts = Counter()
                for cell in cells:
                    if cell[1] == linked and cell[2] == pre:
                        counts[cell[column]] += cell[0]
                if not counts:
                    continue
                totals.update(counts)
                rows.append([step, 'Yes' if linked else 'No', 'Yes' if pre else 'No',
                             *[f'{counts[r]:,}' for r in roles], f'{counts.total():,}'])
                step = ''
        rows.append([step, 'All', '--', *[f'{totals[r]:,}' for r in roles], f'{totals.total():,}'])
    return table('lcc' + 'r' * (1 + len(roles)), ['Updates', 'Link', 'C', *[names[r] for r in roles], 'Total'], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('measure').add_argument('inputs', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('results', type=Path)
    out = replay.add_mutually_exclusive_group()
    out.add_argument('--check', type=Path)
    out.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'measure':
            root = args.inputs
            streams = (records(root / (name + '.jsonl')) for name in ('documents', 'queries', 'masked', 'fresh', 'spans'))
            data, counts = measure(*streams, parse((root/'schedule.json').read_bytes()), **parse((root/'catalog.json').read_bytes()))
            exposure.analyze(counts)
            print(json.dumps(data, sort_keys=True, allow_nan=False))
            return
        report = analyze(*(parse((args.results / name).read_bytes()) for name in ('contact.json', 'exposure.json', 'overlap.json')))
        if not (args.check or args.write):
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        output = render(report).encode()
        if args.write:
            with args.write.open('xb') as f:
                f.write(output)
        else:
            require(args.check.read_bytes() == output, 'catalog contact display differs from counts')
        print(f"Verified both prefixes for {report['matches']} shared documents")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
