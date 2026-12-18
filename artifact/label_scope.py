"""Bound the effect of additional binary judgments on four fixed rankings.

python -IB artifact/label_scope.py example
python -IB artifact/label_scope.py score {plain,dated} DIRECTORY
python -IB artifact/label_scope.py measure {plain,dated} DIRECTORY
python -IB artifact/label_scope.py replay RESULTS.json [--reference RESULTS_DIR] [--check TABLE | --write TABLE]

Use the state_readout documents.jsonl and queries.jsonl with negative_ids
explicit (possibly []). `score` takes the state_readout arrays and emits
both readout and sensitivity summaries. `measure` needs no vectors: supply
rankings.jsonl in query order with id and root, mean, unit and max arrays of
document IDs, best first. Supply exactly the first ten eligible hits or all
eligible hits if fewer. Authenticate the rankings separately. `replay` checks
aggregate constraints, not private rankings or the accuracy of the judgments.
"""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import state_readout as fixed
from judgment_sensitivity import DISCOUNTS, SUM_TOLERANCE, label_bounds
from training_exposure import identifiers, parse, records, require


SCHEMA = 'label_scope/1'
BUDGET = 200
PAIRS = tuple(a + '-' + b for a, b in fixed.PAIRS)
SCOPES = ('union', 'all')
RULES = ('pairs', 'one_per_query')
IDEAL = tuple(fsum(DISCOUNTS[:j]) for j in range(11))


def choices(gains, outside):
    # Off-list positives can change IDCG. At j >= 10 the denominator is
    # constant, and at most ten gains have either strict sign. Keeping the
    # ten smallest and ten largest options therefore preserves both extrema
    # for AT MOST budgets. Never duplicate a pair when the tails overlap.
    values = gains + [0.] * min(10, outside)
    if len(values) <= 20:
        return values
    values.sort()
    return values[:10] + values[-10:]


def one_per_query(rows, budget):
    original, down, up = [], [], []
    for count, known, gains in rows:
        base = known / IDEAL[min(10, count)]
        original.append(base)
        if gains:
            denom = IDEAL[min(10, count + 1)]
            down.append(min(0., (known + min(gains)) / denom - base))
            up.append(max(0., (known + max(gains)) / denom - base))
    down.sort()
    up.sort(reverse=True)
    total, n = fsum(original), len(original)
    bounds, threshold = [], None
    for k in range(budget + 1):
        low, high = fsum([total, *down[:k]]), fsum([total, *up[:k]])
        if threshold is None and low <= SUM_TOLERANCE and high >= -SUM_TOLERANCE:
            threshold = k
        bounds.append([low / n, high / n])
    return dict(budget=budget, bounds=bounds, min_labels_to_erase_lead=threshold)


def compare(rows, budget):
    # Each tuple is (positive count, known DCG gap, union gains, off-list count).
    result = {}
    for scope in SCOPES:
        options = [(p, d, g if scope == 'union' else choices(g, outside)) for p, d, g, outside in rows]
        result[scope] = dict(pairs=label_bounds(options, budget), one_per_query=one_per_query(options, budget))
    return result


def collect(panel, docs, queries, *arrays, observe=None):
    """Use the original scorer and tie rule; retain only the top tens in memory."""
    runs = []

    def capture(i, active, gold, scores, ranks, metrics):
        if observe is not None:
            observe(i, active, gold, scores, ranks, metrics)
        runs.append(dict(id=queries[i]['id'], **{
            k: [docs[d]['id'] for d in ranks[k][:10]] for k in fixed.READERS
        }))

    summary = fixed.measure(panel, docs, queries, *arrays, observe=capture)
    return summary, runs


def measure(panel, docs, queries, rankings, *, budget=BUDGET):
    require(type(budget) is int and 0 <= budget <= BUDGET, 'expected a label budget from 0 to 200')
    positions = fixed.ft._index(docs)
    fixed.ft._index(queries)
    require(panel in ('plain', 'dated'), 'unknown collection type')
    source = docs[0].get('source')
    require(all(d.get('source') == source for d in docs), 'mixed document sources')
    days = None
    if panel == 'dated':
        days = np.array([fixed.ft._day(d['date']) for d in docs])
    else:
        require(all(d.get('date') is None for d in docs), 'dated catalog needs chronology')
    counts = dict(eligible_pairs=0, positives=0, negatives=0, conflicts=0, unjudged=0, slots=0)
    pairs = {k: dict(shared=0, positives=0, negatives=0, unjudged=0) for k in PAIRS}
    rows = {k: [] for k in PAIRS}
    for q, run in zip(queries, rankings, strict=True):
        require(q.get('source') == source and q.get('split', 'dev') == 'dev', 'expected same-source DEV')
        require(set(run) == {'id', *fixed.READERS} and q['id'] == run['id'], 'ranking axes differ')
        active, gold = fixed._admissible(q, positions, days)
        negative = q.get('negative_ids')
        require(negative == [] or identifiers(negative), 'expected explicit, distinct negative IDs')
        require(q.get('judged_relevance') in (None, {}), 'express all judgments as binary positive and negative IDs')
        hits = min(10, len(active))
        for name in fixed.READERS:
            require(identifiers(run[name]) and len(run[name]) == hits, 'incomplete or duplicate hits')
        # active is the sorted index vector after dates and exclusions. Avoid
        # forming a Python set of the entire catalog for each query.
        union = set().union(*(run[k] for k in fixed.READERS))
        lookup = [positions[d] for d in union.union(negative) if d in positions]
        where = np.searchsorted(active, lookup)
        present = {int(i) for i, j in zip(lookup, where, strict=True) if j < len(active) and active[j] == i}
        require(all(positions.get(d) in present for d in union), 'unknown or ineligible hit')
        forbidden = {positions[d] for d in negative if d in positions} & present
        counts['conflicts'] += len(forbidden & gold)
        forbidden -= gold
        available = len(active) - len(gold) - len(forbidden)
        counts['eligible_pairs'] += len(active)
        counts['positives'] += len(gold)
        counts['negatives'] += len(forbidden)
        counts['unjudged'] += available
        counts['slots'] += hits
        weights = {k: {positions[d]: w for d, w in zip(run[k], DISCOUNTS)} for k in fixed.READERS}
        dcg = {k: fsum(w for d, w in v.items() if d in gold) for k, v in weights.items()}
        for a, b in fixed.PAIRS:
            key = a + '-' + b
            x, y = weights[a], weights[b]
            top = x.keys() | y.keys()
            unknown = top - gold - forbidden
            gains = [x.get(d, 0.) - y.get(d, 0.) for d in unknown]
            pairs[key]['shared'] += len(x.keys() & y.keys())
            pairs[key]['positives'] += len(top & gold)
            pairs[key]['negatives'] += len(top & forbidden)
            pairs[key]['unjudged'] += len(unknown)
            rows[key].append((len(gold), dcg[a] - dcg[b], gains, available - len(unknown)))
    for key in PAIRS:
        pairs[key].update(compare(rows.pop(key), budget))
    result = dict(schema=SCHEMA, panel=panel, budget=budget, documents=len(docs), queries=len(queries),
                  **counts, contrasts=pairs)
    check(result)
    return result


def contains(outer, inner):
    return outer[0] <= inner[0] + 1e-12 and outer[1] >= inner[1] - 1e-12


def check_curve(curve, n, budget, limit):
    require(set(curve) == {'bounds', 'budget', 'min_labels_to_erase_lead'} and type(curve['budget']) is int
            and curve['budget'] == budget, 'incorrect curve keys or budget')
    values = curve['bounds']
    require(isinstance(values, list) and len(values) == budget + 1, 'incomplete budget axis')
    threshold = None
    for k, bounds in enumerate(values):
        require(isinstance(bounds, list) and len(bounds) == 2 and all(
            type(x) in (float, int) and isfinite(x) for x in bounds), 'expected two finite endpoints')
        low, high = bounds
        require(-1 - 1e-12 <= low <= high <= 1 + 1e-12, 'invalid nDCG gap interval')
        if k:
            require(contains(bounds, values[k-1]), 'increasing budget narrowed bounds')
            # Removing the last added positive changes one query's difference
            # by at most one: (1 + new_IDCG - old_IDCG) / new_IDCG <= 1.
            left, right = values[k-1]
            require(max(left - low, high - right) <= 1/n + 1e-12, 'excessive change for one judgment')
            require(k <= limit or contains(values[limit], bounds), 'more changes than available additions')
        else:
            require(low == high, 'nonzero uncertainty without additions')
        if threshold is None and low * n <= SUM_TOLERANCE and high * n >= -SUM_TOLERANCE:
            threshold = k
    reported = curve['min_labels_to_erase_lead']
    require(type(reported) is type(threshold) and reported == threshold, 'wrong crossing budget')
    return values


def check(result):
    fields = {'eligible_pairs', 'positives', 'negatives', 'conflicts', 'unjudged', 'slots', 'queries', 'documents', 'budget'}
    require(set(result) == fields | {'schema', 'panel', 'contrasts'} and result['schema'] == SCHEMA
            and result['panel'] in ('plain', 'dated') and set(result['contrasts']) == set(PAIRS), 'wrong panel fields')
    require(all(type(result[k]) is int and result[k] >= 0 for k in fields), 'invalid panel counts')
    n, m, budget = result['queries'], result['documents'], result['budget']
    p, e, slots = result['positives'], result['eligible_pairs'], result['slots']
    require(0 < n <= p <= e <= m*n and n <= slots <= min(e, n*10) and result['conflicts'] <= p
            and (slots == e if m <= 10 else e - slots <= (slots // 10) * (m - 10))
            and p + result['negatives'] + result['unjudged'] == e and budget <= BUDGET, 'inconsistent panel margins')
    gaps = {}
    for key, item in result['contrasts'].items():
        counts = {'shared', 'positives', 'negatives', 'unjudged'}
        require(set(item) == counts | set(SCOPES) and all(type(item[k]) is int and item[k] >= 0 for k in counts)
                and item['shared'] <= slots and sum(item[k] for k in counts) == 2 * slots
                and all(item[k] <= result[k] for k in counts - {'shared'}), 'inconsistent union counts')
        curves = {}
        for scope in SCOPES:
            require(set(item[scope]) == set(RULES), 'missing allocation rule')
            count = (item if scope == 'union' else result)['unjudged']
            for rule in RULES:
                limit = count if rule == 'pairs' else min(n, count)
                curves[scope, rule] = check_curve(item[scope][rule], n, budget, limit)
        gaps[key] = curves['union', 'pairs'][0][0]
        for k in range(budget + 1):
            for scope in SCOPES:
                wide, narrow = (curves[scope, rule][k] for rule in RULES)
                require(contains(wide, narrow) and (k > 1 or contains(narrow, wide)), 'invalid per-query restriction')
            for rule in RULES:
                broad, narrow = (curves[s, rule][k] for s in ('all', 'union'))
                require(contains(broad, narrow) and (item['unjudged'] < result['unjudged'] or contains(narrow, broad)),
                        'invalid corpus restriction')
    require(abs(gaps['max-mean'] - gaps['max-unit'] - gaps['unit-mean']) <= 1e-12
            and abs(gaps['max-root'] - gaps['max-mean'] - gaps['mean-root']) <= 1e-12, 'nonadditive original gaps')


def link_readout(result, summary):
    effects = fixed.check(summary)
    require(all(result[k] == summary[k] for k in ('panel', 'queries', 'documents', 'eligible_pairs', 'positives'))
            and result['slots'] == summary['top_slots'], 'readout population differs')
    for key, row in result['contrasts'].items():
        require(row['shared'] == effects[key]['common_slots']
                and abs(row['union']['pairs']['bounds'][0][0] - effects[key]['gap']) <= 1e-12,
                'readout overlap or original difference disagrees')


def link_references(panels, directory):
    """Connect all ten initial gaps and the published English rank-count frontier."""
    from reader_replay import replay, same
    summaries = parse((directory/'readout.json').read_bytes())
    require(set(panels) == set(summaries), 'different readout panels')
    for panel, result in panels.items():
        link_readout(result, summaries[panel])
    labels = parse((directory/'labels.json').read_bytes())
    old = replay(labels)['archived']
    plain = panels['plain']
    row = plain['contrasts']['max-root']
    require(plain['queries'] == plain['positives'] == old['queries'] and row['unjudged'] == old['eligible_pairs']
            and labels['budget'] == 20, 'different original judgment population')
    for rule in RULES:
        curve = row['union'][rule]
        same(old[rule]['bounds'], curve['bounds'][:labels['budget'] + 1])
        crossing = curve['min_labels_to_erase_lead']
        same(old[rule]['min_labels_to_erase_lead'], crossing if crossing is not None and crossing <= labels['budget'] else None)


def render(panels):
    from reader_tables import delta, interval, table
    require(set(panels) == {'plain', 'dated'}, 'expected both panels')
    rows = []
    for panel, label in [('plain', 'MLDR'), ('dated', 'ECtHR')]:
        result = panels[panel]
        check(result)
        require(result['panel'] == panel and result['budget'] == BUDGET, 'incomplete panel')
        n = result['queries']
        levels = ((n + 99) // 100, (n + 19) // 20)
        require(levels[1] <= BUDGET, 'reporting levels exceed budget')
        for key, name in [('max-mean', 'X--M'), ('mean-root', 'M--R'), ('max-root', 'X--R'),
                          ('max-unit', 'X--U'), ('unit-mean', 'U--M')]:
            item = result['contrasts'][key]
            bounds = item['all']['pairs']['bounds']
            thresholds = [item[s][r]['min_labels_to_erase_lead'] for r in RULES for s in SCOPES]
            rows.append([label, name, delta(bounds[0][0]), f"{item['unjudged']:,}",
                         *(r'\(>200\)' if k is None else k for k in thresholds),
                         *(interval(bounds[k]) for k in levels)])
    return table('llrrrrrrrr', ['Task', 'Gap', 'Original', 'Unjudged', 'Top', 'All', 'Top1', 'All1',
                                r'1\% budget', r'5\% budget'], rows)


def example():
    keys = list('ABCDEFGHIJKL')
    docs = [dict(id=d) for d in keys]
    queries = [dict(id='q', excluded_ids=[], source_document_id=None, positive_ids=['A'], negative_ids=keys[1:10])]
    base, swap = keys[:10], [keys[1], keys[0], *keys[2:10]]
    runs = [dict(id='q', max=base, mean=swap, unit=base, root=swap)]
    return docs, queries, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    for name in ('measure', 'score'):
        score = sub.add_parser(name)
        score.add_argument('panel', choices=('plain', 'dated'))
        score.add_argument('directory', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('summary', type=Path)
    replay.add_argument('--reference', type=Path)
    output = replay.add_mutually_exclusive_group()
    output.add_argument('--check', type=Path)
    output.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'example':
            docs, queries, runs = example()
            data = measure('plain', docs, queries, runs, budget=2)
            # Add the second query in the supplement: only the root retrieves
            # its positive, at rank eight. Every other pair here is negative.
            queries.append(dict(id='other', source_document_id=None, excluded_ids=[],
                                positive_ids=['K'], negative_ids=list('ABCDEFGHIJL')))
            top = list('ABCDEFGHIJ')
            runs.append(dict(id='other', max=top, mean=top, unit=top, root=list('ABCDEFGKHI')))
            reversal = measure('plain', docs, queries, runs, budget=1)['contrasts']['max-root']
            print(json.dumps(dict(constructed=True, results=data, reversal=reversal), allow_nan=False, sort_keys=True))
        elif args.operation == 'score':
            docs, queries, *arrays = fixed.load(args.directory)
            summary, runs = collect(args.panel, docs, queries, *arrays)
            result = measure(args.panel, docs, queries, runs)
            link_readout(result, summary)
            print(json.dumps(dict(readout=summary, sensitivity=result), allow_nan=False, sort_keys=True))
        elif args.operation == 'measure':
            inputs = args.directory
            data = measure(args.panel, list(records(inputs/'documents.jsonl')), list(records(inputs/'queries.jsonl')),
                           records(inputs/'rankings.jsonl'))
            print(json.dumps(data, allow_nan=False, sort_keys=True))
        else:
            panels = parse(args.summary.read_bytes())
            table = render(panels).encode()
            if args.reference:
                link_references(panels, args.reference)
            if args.check:
                require(args.check.read_bytes() == table, 'judgment table differs')
            elif args.write:
                with args.write.open('xb') as f:
                    f.write(table)
            else:
                sys.stdout.buffer.write(table)
                return
            print('Checked aggregate label budgets and table')
    except (OSError, EOFError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
