"""Change the reader, not the two stored states.

python -IB artifact/state_readout.py example
python -IB artifact/state_readout.py measure {plain,dated} DIRECTORY
python -IB artifact/state_readout.py replay SUMMARY.json [--check TABLE | --write TABLE]

The input contract uses the two storage profiles only. Authenticate the
collection, row order, development split and common query head separately.
The CLI emits no document keys, family membership or individual results.
"""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family_transfer as ft
from training_exposure import identifiers, parse, positive, records, require


SCHEMA = 'fixed_state_readout/1'
READERS = ('root', 'mean', 'unit', 'max')
PAIRS = (('mean', 'root'), ('unit', 'mean'), ('max', 'unit'), ('max', 'mean'), ('max', 'root'))
DRAWS, SEED = 50_000, 20261217
BLOCK = 65536


def _norms(values):
    lengths = np.empty(len(values), dtype=np.float32)
    for i in range(0, len(values), BLOCK):
        lengths[i:i + BLOCK] = np.linalg.norm(values[i:i + BLOCK], axis=1)
    require(np.isfinite(lengths).all() and (lengths > 0).all(), 'nonfinite or zero vector')
    return lengths


def unit_means(states, offsets):
    """Average directions, not raw vectors. A cancelling pair gets a zero score."""
    units = np.empty((len(offsets) - 1, states.shape[1]), dtype=np.float64)
    lengths = np.empty(len(units))
    for i in range(0, len(units), 4096):
        rows = units[i:i + 4096]
        idx = offsets[i:i + len(rows) + 1]
        block = states[idx[0]:idx[-1]].astype(np.float64)
        block /= np.linalg.norm(block, axis=1)[:, None]
        np.add.reduceat(block, idx[:-1] - idx[0], axis=0, out=rows)
        rows /= np.diff(idx)[:, None]
        norm = np.linalg.norm(rows, axis=1)
        # Exactly collinear FP16 rows can round differently during normalization.
        for j in np.flatnonzero(norm < 1e-12):
            a, b = states[idx[j]:idx[j + 1]].astype(np.float64)
            k = np.argmax(abs(a))
            if a[k] * b[k] < 0 and np.array_equal(a * b[k], b * a[k]):
                rows[j] = 0
                norm[j] = 0
        lengths[i:i + len(rows)] = norm
        np.divide(rows, norm[:, None], out=rows, where=norm[:, None] != 0)
    return units, lengths


def _cosines(values, lengths, query):
    scores = np.empty(len(values), dtype=np.float32)
    for start in range(0, len(values), BLOCK):
        section = slice(start, start + BLOCK)
        np.matmul(values[section], query, out=scores[section])
    scores /= lengths
    return scores


def _admissible(query, positions, days):
    labels, grades = query['positive_ids'], query.get('positive_grades', {})
    source, bans = query['source_document_id'], query['excluded_ids']
    require(identifiers(labels) and isinstance(grades, dict) and set(grades) <= set(labels)
            and all(type(x) in (int, float) and x == 1 for x in grades.values()), 'expected binary labels')
    require(bans == [] or identifiers(bans), 'invalid explicit exclusions')
    require((source is None and days is None) or (isinstance(source, str) and source), 'invalid source ID')
    if days is not None:
        return ft.eligible(query, positions, days)
    require(query.get('date') is None, 'dated queries need chronological screening')
    allowed = np.ones(len(positions), dtype=bool)
    for doc in (query['id'], source, *bans):
        if doc in positions:
            allowed[positions[doc]] = False
    require(all(d in positions and allowed[positions[d]] for d in labels), 'ineligible positive')
    return np.flatnonzero(allowed), {positions[d] for d in labels}


def simultaneous(differences, groups, draws=DRAWS):
    """One query-weighted mean per column; resample the same groups for all."""
    keys, group = np.unique(groups, return_inverse=True)
    n = len(keys)
    require(n >= 2 and len(differences) == len(group) and positive(draws), 'invalid resampling population')
    sizes = np.bincount(group)
    sums = np.stack([np.bincount(group, weights=col) for col in differences.T], axis=1)
    means = differences.mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    maxima = np.empty(draws)
    step = max(1, min(512, 1_000_000 // n))
    for i in range(0, draws, step):
        batch = maxima[i:i + step]
        picks = rng.integers(n, size=(len(batch), n))
        picks += n * np.arange(len(batch))[:, None]
        counts = np.bincount(picks.ravel(), minlength=picks.size).reshape(picks.shape)
        estimates = (counts @ sums) / (counts @ sizes)[:, None]
        batch[:] = np.max(np.abs(estimates - means), axis=1)
    return float(np.quantile(maxima, .95, method='linear', overwrite_input=True))


def measure(panel, docs, queries, roots, projected, segments, offsets, *, draws=DRAWS, observe=None):
    """Score all eligible items. The optional observer sees a single private row at a time."""
    positions = ft._index(docs)
    ft._index(queries)
    n, m = len(docs), len(queries)
    require(panel in ('plain', 'dated') and all(q.get('split', 'dev') == 'dev' for q in queries), 'expected DEV')
    source = docs[0].get('source')
    require(all(d.get('source') == source for d in docs) and all(q.get('source') == source for q in queries),
            'mixed sources')
    days = None
    if panel == 'dated':
        days = np.array([ft._day(d['date']) for d in docs])
    else:
        require(all(d.get('date') is None for d in docs), 'dated documents need chronological screening')
    groups = [q['group' if days is not None else 'id'] for q in queries]
    require(all(isinstance(g, str) and g for g in groups) and len(set(groups)) >= 2, 'need distinct groups')
    require(roots.ndim == projected.ndim == segments.ndim == 2 and len(roots) == n and roots.shape[1] > 0
            and projected.shape == (m, roots.shape[1]) and segments.shape[1] == roots.shape[1]
            and roots.dtype == projected.dtype == np.dtype('<f4') and segments.dtype == np.dtype('<f2'),
            'expected aligned FP32 root and query matrices and FP16 states')
    require(offsets.shape == (n + 1,) and offsets.dtype == np.dtype('<i8') and offsets[0] == 0
            and offsets[-1] == len(segments) and np.isin(np.diff(offsets), (1, 2)).all(), 'invalid offsets')
    values = segments.astype(np.float32)
    root_norm, state_norm = _norms(roots), _norms(values)
    centers, lengths = unit_means(segments, offsets)
    start, end = offsets[:-1], offsets[1:] - 1
    singles = np.flatnonzero(start == end)
    tie = np.empty(n, dtype=np.int64)
    tie[np.argsort(list(positions))] = np.arange(n)
    totals = {name: np.empty((m, len(ft.METRICS))) for name in READERS}
    common = np.zeros(len(PAIRS), dtype=np.int64)
    parts = np.empty((m, len(PAIRS), 3))
    pairs = positives = slots = 0
    max_error = 0.
    for i, query in enumerate(queries):
        active, gold = _admissible(query, positions, days)
        pairs += len(active)
        positives += len(gold)
        slots += min(10, len(active))
        q = projected[i]
        norm = np.linalg.norm(q)
        require(np.isfinite(norm) and norm > 0, 'nonfinite or zero query')
        q = q / norm
        cos = _cosines(values, state_norm, q)
        left, right = cos[start], cos[end]
        best = np.maximum(left, right)
        mean = np.add(left, right, dtype=np.float64) * .5
        unit = centers @ q.astype(np.float64)
        unit[singles] = mean[singles]
        gap = np.abs(np.subtract(left, right, dtype=np.float64)) * .5
        error = max(np.max(abs(mean + gap - best)), np.max(abs(lengths * unit - mean)))
        require(error <= 2e-6, 'score identities disagree')
        max_error = max(max_error, float(error))
        scores = dict(root=_cosines(roots, root_norm, q), mean=mean, unit=unit, max=best)
        rankings, credits = {}, {}
        for name, scores_for_reader in scores.items():
            ranking = rankings[name] = ft._order(active, scores_for_reader, tie)
            totals[name][i], credits[name] = ft._metrics(ranking, gold)
        for j, (a, b) in enumerate(PAIRS):
            shared = set(rankings[a][:10]) & set(rankings[b][:10])
            common[j] += len(shared)
            parts[i, j] = ft.decompose(credits[b], credits[a], shared)
        if observe is not None:
            observe(i, active, gold, scores, rankings, {k: v[i] for k, v in totals.items()})
    differences = np.stack([totals[a][:, 0] - totals[b][:, 0] for a, b in PAIRS], axis=1)
    require(np.max(abs(parts.sum(axis=2) - differences)) <= 1e-12, 'attribution did not close')
    effects = {}
    for j, (a, b) in enumerate(PAIRS):
        col = differences[:, j]
        shared, lost, gained = parts[:, j].mean(axis=0).tolist()
        effects[a + '-' + b] = dict(gap=float(col.mean()), wins=int((col > 0).sum()), losses=int((col < 0).sum()),
                                    ties=int((col == 0).sum()), shared=shared, lost=lost, gained=gained,
                                    common_slots=int(common[j]))
    return dict(schema=SCHEMA, panel=panel, queries=m, groups=len(set(groups)), positives=positives,
                documents=n, states=len(values), singletons=len(singles), cancellations=int((lengths == 0).sum()),
                eligible_pairs=pairs, top_slots=slots, max_error=max_error, draws=draws, seed=SEED,
                halfwidth=simultaneous(differences, groups, draws), contrasts=effects,
                readers={k: dict(zip(ft.METRICS, v.mean(axis=0).tolist(), strict=True)) for k, v in totals.items()})


def check(data):
    """Audit the released margins and arithmetic, not the underlying lists or intervals."""
    def numeric(x):
        return type(x) in (float, int) and isfinite(x)

    counts = ('queries', 'documents', 'groups', 'positives', 'eligible_pairs', 'top_slots')
    require(set(data) == {*counts, 'schema', 'panel', 'seed', 'draws', 'singletons', 'cancellations', 'states',
                          'max_error', 'halfwidth', 'readers', 'contrasts'}, 'unexpected summary fields')
    n, d, g, p, eligible, slots = (data[k] for k in counts)
    require(data['schema'] == SCHEMA and data['panel'] in ('plain', 'dated') and data['seed'] == SEED
            and all(positive(x) for x in (n, d, g, p, eligible, slots, data['draws'])) and 2 <= g <= n
            and (data['panel'] == 'dated' or g == n) and n <= p <= eligible <= n*d and n <= slots <= min(10*n, eligible)
            and (d > 10 or slots == eligible),
            'invalid population')
    singles, cancel = data['singletons'], data['cancellations']
    require(type(singles) is type(cancel) is int and 0 <= singles <= d and 0 <= cancel <= d-singles
            and positive(data['states']) and data['states'] == 2*d-singles
            and numeric(data['max_error']) and 0 <= data['max_error'] <= 2e-6
            and numeric(data['halfwidth']) and 0 <= data['halfwidth'] <= 2,
            'invalid stored states or sensitivity')
    readers, effects = data['readers'], data['contrasts']
    require(set(readers) == set(READERS) and set(effects) == {a+'-'+b for a, b in PAIRS}, 'incomplete reader panel')
    for rec in readers.values():
        require(set(rec) == set(ft.METRICS) and all(numeric(v) and 0 <= v <= 1 + 1e-12 for v in rec.values())
                and rec['R@10'] <= rec['R@100'] <= rec['R@1000'], 'invalid reader metrics')
    for a, b in PAIRS:
        x = effects[a+'-'+b]
        margins = ('wins', 'losses', 'ties', 'common_slots')
        parts = ('gap', 'gained', 'lost', 'shared')
        require(set(x) == {*margins, *parts} and all(numeric(x[k]) for k in parts), 'invalid contrast fields')
        win, lose, tie, shared = (x[k] for k in margins)
        require(all(type(i) is int and i >= 0 for i in (win, lose, tie, shared)) and win + lose + tie == n
                and 2*slots - eligible <= shared <= slots and -lose/n - 1e-12 <= x['gap'] <= win/n + 1e-12,
                'invalid counts')
        require(abs(readers[a]['nDCG@10'] - readers[b]['nDCG@10'] - x['gap']) <= 1e-12 and
                abs(fsum((x['shared'], x['gained'], x['lost'])) - x['gap']) <= 1e-12 and
                abs(x['shared']) <= min(1, shared/n) + 1e-12 and
                0 <= x['gained'] <= min(1, (slots-shared)/n) + 1e-12 and
                0 <= -x['lost'] <= min(1, (slots-shared)/n) + 1e-12, 'inconsistent paired contributions')
    return effects


def render(summary):
    from reader_tables import delta, interval, number, table
    require(set(summary) == {'plain', 'dated'}, 'expected both cohorts')
    abbreviations = dict(root='R', mean='M', unit='U', max='X')
    rows = []
    for panel, title in [('plain', 'MLDR'), ('dated', 'ECtHR')]:
        data = summary[panel]
        require(data['panel'] == panel and data['draws'] == DRAWS, 'panel or draw mismatch')
        effects = check(data)
        width = data['halfwidth']
        shown = set()
        for a, b in (('root', None), *PAIRS):
            r = data['readers'][a]
            score = ['--', '--'] if a in shown else [number(r['nDCG@10']), number(r['R@1000'])]
            shown.add(a)
            if b is None:
                rows.append([title, 'R', *score, *['--'] * 6])
                continue
            item = effects[a+'-'+b]
            gap = item['gap']
            rows.append(['', abbreviations[a]+' vs. '+abbreviations[b], *score, delta(gap),
                         interval([gap-width, gap+width]), '/'.join(str(item[k]) for k in ('wins', 'losses', 'ties')),
                         delta(item['shared']), delta(item['gained'] + item['lost']), item['common_slots']])
    return table('llrrrrrrrr', ['Task', 'Reader', 'nDCG', 'R@1k', 'Gap', 'Joint band', '+/--/=', 'Shared',
                               'Turnover', 'Overlap'], rows)


def example():
    """A different winner under each of max, mean and direction for the first query."""
    docs = [dict(id=d) for d in 'ABCDE']
    queries = [dict(id='q'+key, source_document_id=None, excluded_ids=[], positive_ids=[key]) for key in 'ABC']
    roots = np.array([(0, 1), (4, 3), (3, -4), (1, 0), (0, -1)], dtype='f4')
    projected = np.array([(1, 0), (0, 1), (1, 1)], dtype='f4')
    segments = np.array([(60000, 0), (-3, 4), (4, 3), (4, 3), (3, 4), (3, -4), (3, 4),
                         (0, 1), (0, -2)], dtype='f2')
    return docs, queries, roots, projected, segments, np.array([0, 2, 4, 6, 7, 9], dtype='i8')


def load(path):
    def matrix(name):
        value = np.load(path / (name + '.npy'), allow_pickle=False, mmap_mode='r')
        require(isinstance(value, np.ndarray), 'expected NPY matrix')
        return value
    return (list(records(path/'documents.jsonl')), list(records(path/'queries.jsonl')), matrix('k1-documents'),
            matrix('k1-queries'), matrix('k2-documents'), matrix('k2-offsets'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    score = sub.add_parser('measure')
    score.add_argument('panel', choices=('plain', 'dated'))
    score.add_argument('directory', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('summary', type=Path)
    output = replay.add_mutually_exclusive_group()
    output.add_argument('--check', type=Path)
    output.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'replay':
            data = parse(args.summary.read_bytes())
            table = render(data).encode()
            if args.check:
                require(args.check.read_bytes() == table, 'readout table differs')
            elif args.write:
                with args.write.open('xb') as f:
                    f.write(table)
            else:
                print(json.dumps(data, indent=2, allow_nan=False))
                return
            print('Checked fixed-state readout aggregates and table')
        else:
            demo = args.operation == 'example'
            data = measure('plain', *example()) if demo else measure(args.panel, *load(args.directory))
            check(data)
            print(json.dumps(dict(constructed=demo, results=data), indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
