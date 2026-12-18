"""How much can one cited precedent's neighborhood change a paired mean?

python -IB artifact/precedent_impact.py measure PRIVATE_ROWS.jsonl
python -IB artifact/precedent_impact.py replay RESULTS [--check TABLE | --write TABLE]

Each private row contains an id, group, positive_ids and hits. Hits maps six
systems to the sorted one-based positions of positives in their top ten.
Authenticate eligibility, judgments and the fixed rankings separately. The
aggregate replay checks arithmetic and renders the table; it has no case graph.
"""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import fsum, isfinite
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family_transfer import SYSTEMS, WEIGHTS, paired_families
from training_exposure import identifiers, parse, positive, records, require


SCHEMA = 'precedent_impact/1'
CONTRASTS = ('native', 'reranked', 'change', 'storage')
READERS = (*SYSTEMS, 'k2')


def contrasts(hits, labels):
    require(isinstance(hits, dict) and set(hits) == set(READERS), 'incomplete system set')
    ideal = fsum(WEIGHTS[:labels])
    value = {}
    for key, ranks in hits.items():
        require(isinstance(ranks, list) and len(ranks) <= labels and all(positive(r) and r <= 10 for r in ranks)
                and ranks == sorted(set(ranks)), 'invalid top-ten positive ranks')
        # Preserve the exact differences of the rounded system scores, even at a sign boundary.
        value[key] = Fraction(fsum(WEIGHTS[r-1] for r in ranks) / ideal)
    native = value['masked'] - value['fresh']
    reranked = value['masked_k1'] - value['fresh_k1']
    return native, reranked, reranked - native, value['k2'] - value['k1']


def largest_component(by_target, sizes):
    """Connected families need only a star per target, not a clique."""
    adjacent = defaultdict(set)
    for group in by_target.values():
        root = next(iter(group))
        adjacent[root].update(group)
        for g in group:
            adjacent[g].add(root)
    todo = set(sizes)
    largest = 0
    while todo:
        stack = [todo.pop()]
        count = 0
        while stack:
            g = stack.pop()
            count += sizes[g]
            new = adjacent[g] & todo
            todo.difference_update(new)
            stack.extend(new)
        largest = max(count, largest)
    return largest


def minimum_omissions(totals):
    """For a fixed count, the largest oriented totals remove the most mass."""
    remaining = sum(totals)
    if not remaining:
        return 0
    sign = 1 if remaining > 0 else -1
    for n, value in enumerate(sorted(totals, reverse=sign > 0), 1):
        remaining -= value
        if sign * remaining <= 0:
            return n if n < len(totals) else None
    raise ArithmeticError('family totals did not cancel')


def measure(rows, *, draws=50_000, seed=20261216, observe=None):
    """Count each precedent once. The optional local audit receives no serialized rows."""
    sizes = Counter()
    linked = defaultdict(set)
    ids, groups, values, citations = set(), [], [], []
    scores = defaultdict(Counter)
    edges = 0
    for row in rows:
        qid, g, targets = row['id'], row['group'], row['positive_ids']
        require(isinstance(qid, str) and qid and qid not in ids and isinstance(g, str) and g
                and identifiers(targets), 'invalid ID, group or positive set')
        ids.add(qid)
        groups.append(g)
        sizes[g] += 1
        edges += len(targets)
        citations.append(targets)
        for target in targets:
            linked[target].add(g)
        delta = contrasts(row['hits'], len(targets))
        values.append([float(d) for d in delta[:3]])
        for key, value in zip(CONTRASTS, delta, strict=True):
            scores[key][g] += value
    n = len(ids)
    require(len(sizes) >= 2, 'need two or more families')
    intervals = paired_families(np.array(values), groups, draws=draws, seed=seed)
    # Delete whole families, including members that do not cite the target.
    shared = sum(any(len(linked[t]) > 1 for t in labels) for labels in citations)
    removed = {t: sum(sizes[g] for g in affected) for t, affected in linked.items()}
    result = {}
    for i, key in enumerate(CONTRASTS):
        masses = scores[key]
        total = sum(masses.values())
        low = high = None
        erased = 0
        for target, loss in removed.items():
            kept = n - loss
            if not kept:
                continue
            affected = linked[target]
            value = (total - sum(masses[g] for g in affected)) / kept
            if observe is not None:
                observe(key, target, affected, kept, value)
            if low is None or value < low:
                low = value
            if high is None or value > high:
                high = value
            erased += value * total <= 0
        result[key] = dict(mean=float(total / n), after=None if low is None else [float(low), float(high)],
                           erased=erased if total else None, minimum_families=minimum_omissions(masses.values()))
        if key != 'storage':
            result[key]['family_ci95'] = intervals[i]['family_ci95']
    return dict(schema=SCHEMA, queries=n, families=len(sizes), positives=edges, targets=len(linked),
                incidences=sum(map(len, linked.values())), shared_queries=shared,
                largest_component=largest_component(linked, sizes), largest_omission=max(removed.values()),
                empty=sum(v == n for v in removed.values()), draws=draws, seed=seed, contrasts=result)


def analyze(data, transfer):
    """Check count bounds, signed ranges, and the previous two END estimates."""
    n, families, edges, targets, incidences, largest, loss, empty = (data[key] for key in (
        'queries', 'families', 'positives', 'targets', 'incidences', 'largest_component', 'largest_omission', 'empty'))
    shared = data['shared_queries']
    require(data['schema'] == SCHEMA and transfer['schema'] == 'dated_transfer/1' and
            all(positive(x) for x in (n, families, edges, targets, incidences, largest, loss, data['draws'])) and
            all(data[k] == transfer[k] for k in ('queries', 'families', 'positives', 'draws', 'seed')) and
            2 <= families <= n <= edges and max(families, targets) <= incidences <= min(edges, families * targets)
            and type(shared) is int and (shared == 0 if incidences == targets else 2 <= shared <= n)
            and loss <= largest <= n and type(empty) is int and 0 <= empty <= targets and (loss == n) == bool(empty),
            'invalid population or disagreement with the transfer study')
    effects = data['contrasts']
    require(set(effects) == set(CONTRASTS), 'missing contrast')
    for key, item in effects.items():
        mean, bounds, erased, cut = (item[k] for k in ('mean', 'after', 'erased', 'minimum_families'))
        cap = 2 if key == 'change' else 1
        require(isfinite(mean) and abs(mean) <= cap and
                (cut == 0 if not mean else cut is None or positive(cut) and cut < families), 'invalid deletion threshold')
        if targets == empty:
            require(bounds is None, 'empty populations cannot have a score')
        else:
            low, high = bounds
            require(-cap <= low <= high <= cap, 'invalid remaining range')
        if mean:
            require(type(erased) is int and 0 <= erased <= targets - empty and (not erased or cut is not None),
                    'invalid sign count')
            if bounds:
                x, y = sorted(value * mean for value in bounds)
                require((x <= 0) == bool(erased) and (y <= 0) == (erased == targets - empty), 'signs disagree with range')
        else:
            require(erased is None, 'no original direction')
        if key != 'storage':
            lo, hi = item['family_ci95']
            require(-cap <= lo <= hi <= cap, 'invalid family interval')
        if key in ('native', 'reranked'):
            ref = transfer['masked_minus_fresh'][key]
            require(abs(mean - ref['delta_ndcg10']) <= 1e-12 and
                    all(abs(x-y) <= 1e-12 for x, y in zip(item['family_ci95'], ref['family_ci95'], strict=True)),
                    'fixed END comparison changed')
    require(abs(effects['reranked']['mean'] - effects['native']['mean'] - effects['change']['mean']) <= 1e-12,
            'reader change disagrees with its terms')
    return effects


def render(effects):
    from reader_tables import delta, interval, table
    rows = []
    for key, name in zip(CONTRASTS, ('Native', 'Reranked', 'Change', 'K2 vs. K1'), strict=True):
        item = effects[key]
        rows.append([name, delta(item['mean']), interval(item['family_ci95']) if key != 'storage' else '--',
                     interval(item['after']) if item['after'] else '--',
                     *['--' if item[k] is None else item[k] for k in ('erased', 'minimum_families')]])
    return table('lrrrrr', ['Contrast', 'Full', 'Family interval', 'Omit citing families', 'Erased', 'Min. families'], rows)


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
            print(json.dumps(measure(records(args.inputs)), sort_keys=True, allow_nan=False))
            return
        effects = analyze(*(parse((args.results / name).read_bytes()) for name in ('precedents.json', 'transfer.json')))
        if not (args.check or args.write):
            print(json.dumps(effects, sort_keys=True, indent=2, allow_nan=False))
            return
        output = render(effects).encode()
        if args.write:
            with args.write.open('xb') as f:
                f.write(output)
        else:
            require(args.check.read_bytes() == output, 'precedent impact display differs from aggregates')
        print('Checked the four fixed contrasts against the aggregate table')
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
