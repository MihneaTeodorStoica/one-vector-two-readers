"""Compare resident exact searches; no encoder, routing, disk load or concurrency.

python -IB artifact/resident_cost.py example
python -IB artifact/resident_cost.py measure INPUT {0,1,2,3} NEW_PRIVATE_TRACE
python -IB artifact/resident_cost.py summarize TRACE0 TRACE1 TRACE2 TRACE3
python -IB artifact/resident_cost.py replay SUMMARY [--check TABLE | --write TABLE]

Use the six plain fixed-reader files. Launch each pass in a new process on
one host with the same single-threaded BLAS. Traces are private. Their
hashes detect accidental mismatches, not provenance or permission.
"""

import argparse
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packed_reader as packed
from training_exposure import parse, positive, require


SCHEMA = 'resident_cost/1'
ARMS = 'BPXH'
ROWS = ('BPHX', 'PXBH', 'XHPB', 'HBXP')
RATIOS = ('P/B', 'P/X', 'P/H', 'H/X')
SEED = 2026121700
WARM = 12
PASSES = len(ROWS)


def schedule(n, step):
    require(positive(n) and type(step) is int and 0 <= step < PASSES, 'invalid query count or pass')
    rng = np.random.Generator(np.random.PCG64(SEED + step))
    return [(int(i), ROWS[(int(i) + step) % PASSES]) for i in rng.permutation(n)]


def _identity(docs, queries, *arrays):
    h = hashlib.sha256()
    for records in (docs, queries):
        for row in records:
            h.update(json.dumps(row, sort_keys=True, allow_nan=False, separators=(',', ':')).encode())
            h.update(b'\n')
        h.update(b'\n')
    for a in arrays:
        require(a.flags.c_contiguous, 'expected row-major matrices')
        h.update(packed._header(a.shape, a.dtype.str))
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


class Resident:
    """B/P: single-root and mean rows. X/H: divide after or normalize before the dot."""

    def __init__(self, roots, states, offsets):
        packed._geometry(roots, states, offsets)
        self.offsets = offsets
        self.raw = states.astype('<f4', order='C')
        self.norms = packed.fixed._norms(self.raw)
        self.rows = {k: np.empty(roots.shape, dtype='<f4') for k in 'BP'}
        self.rows['H'] = np.empty_like(self.raw)
        for i in range(0, len(roots), 2048):
            cuts = offsets[i:i + 2049]
            source = slice(cuts[0], cuts[-1])
            self.rows['B'][i:i + 2048] = packed._directions(roots[i:i + 2048])
            self.rows['P'][i:i + 2048] = packed._means(states[source], cuts - cuts[0])
            self.rows['H'][source] = packed._directions(states[source])

    def lookup(self, arm, q, eligible, tie):
        if arm in ('B', 'P'):
            return packed.search(self.rows[arm], q, eligible, tie)
        if arm == 'X':
            raw = packed.fixed._cosines(self.raw, self.norms, q)
        else:
            require(arm == 'H', 'unknown reader')
            raw = self.rows['H'] @ q
        scores = np.maximum.reduceat(raw, self.offsets[:-1])
        require(np.isfinite(scores).all(), 'nonfinite maximum')
        return scores, packed.ft._order(eligible, scores, tie)


def storage(n, width, states):
    one, two, cuts = n * width * 4, states * width * 4, (n + 1) * 8
    return {'B': one, 'P': one, 'X': two + cuts + states * 4, 'H': two + cuts}


def _diff(scores, orders, metrics, active):
    a, b = orders['H'], orders['X']
    return dict(ordered10=int(np.array_equal(a[:10], b[:10])), set10=int(set(a[:10]) == set(b[:10])),
                ordered1000=int(np.array_equal(a, b)), changed=int(metrics['H'][0] != metrics['X'][0]),
                max_score_gap=float(np.max(np.abs(np.subtract(scores['H'][active], scores['X'][active],
                                                              dtype=np.float64)))))


def measure(docs, queries, roots, projected, states, offsets, step, *, observe=None, prepared=None, recorded=None):
    """One counterbalanced pass. Observers operate only outside the timed regions."""
    n, m = len(docs), len(queries)
    plan = schedule(m, step)
    resident = Resident(roots, states, offsets)
    positions, days, _, tie = packed._axes('plain', docs, queries, roots, projected)
    identity = _identity(docs, queries, roots, projected, states, offsets)
    if prepared is not None:
        prepared(resident)
    queries_unit = np.empty_like(projected)
    for i, vector in enumerate(projected):
        length = np.linalg.norm(vector)
        require(np.isfinite(length) and length > 0, 'nonfinite or zero query')
        queries_unit[i] = vector / length
    totals = {k: np.empty((m, len(packed.ft.METRICS))) for k in ARMS}
    times = {k: [0] * m for k in ARMS}
    ranked = {k: [None] * m for k in ARMS}
    changes = dict(ordered10=0, set10=0, ordered1000=0, changed=0, max_score_gap=0.)
    eligible = positives = 0
    for i, order in plan[:WARM]:
        active, _ = packed.fixed._admissible(queries[i], positions, days)
        for arm in order:
            resident.lookup(arm, queries_unit[i], active, tie)
    clock = time.perf_counter_ns
    before = resource.getrusage(resource.RUSAGE_SELF)
    for i, order in plan:
        active, gold = packed.fixed._admissible(queries[i], positions, days)
        eligible += len(active)
        positives += len(gold)
        q = queries_unit[i]
        scores, orders, metrics = {}, {}, {}
        for arm in order:
            start = clock()
            values, indices = resident.lookup(arm, q, active, tie)
            elapsed = clock() - start
            require(elapsed > 0, 'nonpositive clock')
            times[arm][i] = elapsed
            scores[arm], orders[arm] = values, indices
            del values, indices
        if recorded is not None:
            recorded(i, order, tuple(times[k][i] for k in order))
        for arm in ARMS:
            indices = orders[arm]
            metrics[arm], _ = packed.ft._metrics(indices, gold)
            totals[arm][i] = metrics[arm]
            ranked[arm][i] = hashlib.sha256(np.asarray(indices, dtype='<i4').tobytes()).digest()
        for key, value in _diff(scores, orders, metrics, active).items():
            changes[key] = max(changes[key], value) if key == 'max_score_gap' else changes[key] + value
        if observe is not None:
            observe(i, active, gold, scores, orders, metrics)
        del scores, orders, indices
    after = resource.getrusage(resource.RUSAGE_SELF)
    readers = {arm: dict(zip(packed.ft.METRICS, totals[arm].mean(axis=0).tolist(), strict=True)) for arm in ARMS}
    common = dict(documents=n, queries=m, states=len(states), width=roots.shape[1], eligible_pairs=eligible,
                  positives=positives, bytes=storage(n, roots.shape[1], len(states)), readers=readers, H_minus_X=changes)
    return dict(schema=SCHEMA, step=step, identity=identity, common=common, warmups=min(WARM, m),
                ranks={k: hashlib.sha256(b''.join(ranked[k])).hexdigest() for k in ARMS}, ns=times,
                schedule=plan, major_faults=after.ru_majflt-before.ru_majflt, minor_faults=after.ru_minflt-before.ru_minflt)


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _count(x):
    return type(x) is int and x >= 0


def _hash(s):
    return isinstance(s, str) and len(s) == 64 and not set(s) - set('0123456789abcdef')


def _common(data):
    require(set(data) == {'documents', 'queries', 'states', 'width', 'eligible_pairs', 'positives',
                          'bytes', 'readers', 'H_minus_X'}, 'unexpected population fields')
    d, q, w, s = (data[k] for k in ('documents', 'queries', 'width', 'states'))
    require(all(positive(x) for x in (d, q, w, s, data['positives'], data['eligible_pairs'])) and d <= s <= 2*d
            and q <= data['positives'] <= data['eligible_pairs'] <= d*q, 'invalid denominators')
    require(data['bytes'] == storage(d, w, s) and all(positive(b) for b in data['bytes'].values())
            and set(data['readers']) == set(ARMS), 'inconsistent profiles')
    for r in data['readers'].values():
        require(set(r) == set(packed.ft.METRICS) and all(_number(x) and 0 <= x <= 1 + 1e-12 for x in r.values())
                and r['R@10'] <= r['R@100'] <= r['R@1000'], 'inconsistent reader metrics')
    diff = data['H_minus_X']
    require(set(diff) == {'ordered10', 'set10', 'ordered1000', 'changed', 'max_score_gap'}
            and all(_count(diff[k]) for k in ('ordered10', 'set10', 'ordered1000', 'changed'))
            and diff['ordered1000'] <= diff['ordered10'] <= diff['set10'] <= q
            and diff['changed'] <= q - diff['ordered10'] and _number(diff['max_score_gap'])
            and 0 <= diff['max_score_gap'] <= 2.001 and (diff['max_score_gap'] > 0 or diff['ordered1000'] == q),
            'invalid paired order counts')
    require(abs(data['readers']['H']['nDCG@10'] - data['readers']['X']['nDCG@10']) <= diff['changed']/q + 1e-12,
            'inconsistent paired ranking gap')
    return q


def summarize(traces):
    require(len(traces) == PASSES, 'four separate passes required')
    first = traces[0]
    common = first['common']
    n = _common(common)
    require(_hash(first['identity']) and set(first['ranks']) == set(ARMS) and all(map(_hash, first['ranks'].values())),
            'missing input or ranking identity')
    for j, trace in enumerate(traces):
        require(set(trace) == {'schema', 'step', 'identity', 'common', 'warmups', 'ranks', 'ns',
                               'schedule', 'major_faults', 'minor_faults'}, 'unexpected trace fields')
        require(trace['schema'] == SCHEMA and type(trace['step']) is int and trace['step'] == j
                and trace['common'] == common and trace['ranks'] == first['ranks'] and trace['identity'] == first['identity'],
                'passes, inputs or rankings differ')
        require(positive(trace['warmups']) and trace['warmups'] == min(WARM, n) and len(trace['schedule']) == n
                and all(type(i) is int and (i, row) == expected for (i, row), expected in
                        zip(trace['schedule'], schedule(n, j), strict=True)), 'execution order differs')
        require(set(trace['ns']) == set(ARMS) and all(len(x) == n and all(positive(t) and t < 2**53 for t in x)
                for x in trace['ns'].values()), 'invalid clock series')
        require(all(_count(trace[x]) for x in ('minor_faults', 'major_faults')), 'invalid fault count')
    ns = {arm: np.array([t['ns'][arm] for t in traces], dtype='f8') for arm in ARMS}
    centers = {arm: np.median(a, axis=0) for arm, a in ns.items()}
    latency = {}
    for arm, a in ns.items():
        p50, p95 = np.quantile(a, [.50, .95], axis=1, method='linear')/1e6
        latency[arm] = dict(p50_ms=p50.tolist(), p95_ms=p95.tolist(), query_median_ms=float(np.median(centers[arm])/1e6))
    paired = {}
    for label in RATIOS:
        a, b = label.split('/')
        paired[label] = dict(passes=np.median(ns[a]/ns[b], axis=1).tolist(),
                             query_median=float(np.median(centers[a]/centers[b])))
    return dict(schema=SCHEMA, common=common, passes=PASSES, timed=n*PASSES, warmups=min(WARM, n)*PASSES,
                latency=latency, ratios=paired, major_faults=[t['major_faults'] for t in traces],
                minor_faults=[t['minor_faults'] for t in traces])


def check(data):
    require(set(data) == {'schema', 'common', 'passes', 'timed', 'warmups', 'latency', 'ratios',
                          'major_faults', 'minor_faults'}, 'unexpected timing fields')
    n = _common(data['common'])
    require(all(positive(data[k]) for k in ('passes', 'timed', 'warmups'))
            and data['schema'] == SCHEMA and data['passes'] == PASSES and data['timed'] == n*PASSES
            and data['warmups'] == min(WARM, n)*PASSES and set(data['latency']) == set(ARMS)
            and set(data['ratios']) == set(RATIOS), 'incomplete timing panel')
    for name in ('major_faults', 'minor_faults'):
        require(len(data[name]) == PASSES and all(_count(x) for x in data[name]), 'invalid page faults')
    for key, fields, center in [('latency', ('p50_ms', 'p95_ms'), 'query_median_ms'), ('ratios', ('passes',), 'query_median')]:
        for r in data[key].values():
            require(set(r) == {center, *fields} and _number(r[center]) and r[center] > 0
                    and all(len(r[f]) == PASSES and all(_number(v) and v > 0 for v in r[f]) for f in fields),
                    'invalid timing values')
            if key == 'latency':
                require(all(x <= y for x, y in zip(r['p50_ms'], r['p95_ms'], strict=True)), 'reversed percentiles')


def render(summary):
    from reader_tables import table
    check(summary)
    rows = []
    for k in ARMS:
        r = summary['latency'][k]
        p50, p95 = r['p50_ms'], r['p95_ms']
        quality = summary['common']['readers'][k]
        rows.append([k, f"{quality['nDCG@10']:.6f}", f"{quality['R@1000']:.6f}",
                     f"{summary['common']['bytes'][k]:,}", f"{r['query_median_ms']:.2f}",
                     f'{min(p50):.2f}--{max(p50):.2f}', f'{min(p95):.2f}--{max(p95):.2f}'])
    rows.append([r'\midrule First', 'Second', 'Ratio', 'Pass 1', 'Pass 2', 'Pass 3', 'Pass 4'])
    for label in RATIOS:
        r = summary['ratios'][label]
        first, second = label.split('/')
        rows.append([(r'\midrule ' if label == RATIOS[0] else '') + first, second,
                     f"{r['query_median']:.4f}", *(f'{x:.4f}' for x in r['passes'])])
    return table('lrrrrrr', ['Rule', 'nDCG', 'R@1k', 'Array bytes', 'Median', 'Pass p50', 'Pass p95'], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    trial = sub.add_parser('measure')
    trial.add_argument('source', type=Path)
    trial.add_argument('step', type=int, choices=range(PASSES))
    trial.add_argument('trace', type=Path)
    sub.add_parser('summarize').add_argument('traces', type=Path, nargs=PASSES)
    replay = sub.add_parser('replay')
    replay.add_argument('summary', type=Path)
    out = replay.add_mutually_exclusive_group()
    out.add_argument('--check', type=Path)
    out.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'measure':
            require(not os.path.lexists(args.trace), 'trace already exists')
            result = measure(*packed.fixed.load(args.source), args.step)
            payload = (json.dumps(result, allow_nan=False) + '\n').encode()
            with os.fdopen(os.open(args.trace, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), 'wb') as f:
                f.write(payload)
            print('Saved private pass', args.step)
            return
        if args.operation == 'replay':
            summary = parse(args.summary.read_bytes())
            text = render(summary).encode()
            if args.check:
                require(args.check.read_bytes() == text, 'resident timing table differs')
            elif args.write:
                with args.write.open('xb') as f:
                    f.write(text)
            else:
                print(json.dumps(summary, indent=2, allow_nan=False))
                return
            print('Checked resident timing aggregates and table')
            return
        if args.operation == 'example':
            inputs = packed.fixed.example()
            result = summarize([measure(*inputs, j) for j in range(PASSES)])
            check(result)
            print(json.dumps(dict(constructed=True, one_process=True, results=result), indent=2, allow_nan=False))
        else:
            result = summarize([parse(p.read_bytes()) for p in args.traces])
            check(result)
            print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, TypeError, KeyError, ArithmeticError, IndexError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
