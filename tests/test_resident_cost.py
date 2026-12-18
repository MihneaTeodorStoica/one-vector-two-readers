"""Constructed readers and clocks only. No timing threshold or study inputs."""

from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'resident_cost.py'
api = runpy.run_path(str(SCRIPT))
example = api['packed'].fixed.example


def constructed():
    traces = [api['measure'](*example(), j) for j in range(4)]
    for j, t in enumerate(traces):
        t['ns']['B'] = [1_000_000, 10_000_000, 100_000_000]
        t['ns']['P'] = [x*1_000_000 for x in ([5, 20, 1], [1, 25, 2], [4, 17, 3], [2, 31, 4])[j]]
        t['ns']['H'] = [9, 15, 21]
        t['ns']['X'] = [2, 3, 5]
    return traces


class ResidentCost(unittest.TestCase):
    def test_positions_predecessors_and_fresh_permutations(self):
        plans = [api['schedule'](200, j) for j in range(4)]
        for j, plan in enumerate(plans):
            self.assertEqual([i for i, _ in plan], np.random.default_rng(2026121700 + j).permutation(200).tolist())
            self.assertEqual(Counter(row for _, row in plan), dict.fromkeys(('BPHX', 'PXBH', 'XHPB', 'HBXP'), 50))
        for rows in zip(*[sorted(plan) for plan in plans], strict=True):
            order = [row for i, row in rows]
            for position in zip(*order, strict=True):
                self.assertEqual(set(position), set('BPXH'))
            pairs = Counter(pair for row in order for pair in zip(row, row[1:]))
            self.assertEqual(pairs, dict.fromkeys(permutations('BPXH', 2), 1))

    def test_all_warmups_outside_single_call_clock_pairs(self):
        docs, qs, roots, q, states, offsets = example()
        many = [dict(qs[i % 3], id=f'q{i}') for i in range(17)]
        matrix = np.array([(1, i) for i in range(17)], dtype='f4')
        events, marked = [], []
        cls = api['Resident']
        original = cls.lookup
        def observe(self, arm, unit, active, ties):
            events.append((round(float(unit[1]/unit[0])), arm))
            return original(self, arm, unit, active, ties)
        def clock():
            marked.append(len(events))
            return len(marked) * 100
        with patch.object(cls, 'lookup', observe), patch.object(api['time'], 'perf_counter_ns', clock):
            trace = api['measure'](docs, many, roots, matrix, states, offsets, 3)
        plan = api['schedule'](17, 3)
        self.assertEqual(events, [(i, k) for i, row in plan[:12] + plan for k in row])
        self.assertEqual(marked, [index for i in range(48, 48+68) for index in (i, i+1)])
        self.assertEqual(trace['ns'], {k: [100]*17 for k in 'BPXH'})

    def test_score_rules_extremes_cancellation_and_singleton(self):
        def inspect(i, active, gold, scores, ranks, metrics):
            if i == 0:
                self.assertEqual([ranks[k][0] for k in 'BPXH'], [3, 1, 0, 0])
                self.assertEqual(scores['P'][4], 0.)
                self.assertEqual(scores['X'][0], 1.)
                self.assertAlmostEqual(scores['P'][0], .2, places=6)
            self.assertEqual(scores['P'][3], scores['H'][3])
        trace = api['measure'](*example(), 0, observe=inspect)
        self.assertEqual(trace['common']['bytes'], {'B': 40, 'P': 40, 'X': 156, 'H': 120})

    def test_exclude_query_source_and_bans_before_ranking(self):
        docs, qs, *arrays = example()
        qs[0].update(id='E', source_document_id='D', excluded_ids=['B'], positive_ids=['A', 'C'])
        def inspect(i, active, gold, scores, ranks, metrics):
            if i == 0:
                for order in ranks.values():
                    self.assertEqual(set(order), {0, 2})
                self.assertEqual(gold, {0, 2})
        t = api['measure'](docs, qs, *arrays, 1, observe=inspect)
        self.assertEqual((t['common']['eligible_pairs'], t['common']['positives']), (12, 4))

    def test_rounded_cosine_tie_at_1000_can_change_recall(self):
        # sqrt(float32(1+y*y)) rounds to 1; directly rounded 1/sqrt(1+y*y) is below 1.
        docs = [dict(id='A'), *(dict(id=f'z{i:04}') for i in range(1000))]
        qs = [dict(id=q, source_document_id=None, excluded_ids=[], positive_ids=['A']) for q in ('q1', 'q2')]
        states = np.array([(1, 0)] + [(1, 9/32768)]*1000, dtype='f2')
        projected = np.array([(1, 0)]*2, dtype='f4')
        def inspect(i, active, gold, scores, ranks, metrics):
            np.testing.assert_array_equal(ranks['X'], np.arange(1000, 0, -1))
            np.testing.assert_array_equal(ranks['H'], np.r_[0, np.arange(1000, 1, -1)])
            self.assertEqual([metrics[k][-1] for k in 'XH'], [0., 1.])
        t = api['measure'](docs, qs, states.astype('f4'), projected, states, np.arange(1002), 2, observe=inspect)
        self.assertEqual(t['common']['H_minus_X'], dict(ordered10=0, set10=0, ordered1000=0, changed=2,
                                                         max_score_gap=2**-24))

    def test_reject_ineligible_labels_duplicate_axes_and_malformed_matrices(self):
        for change in (lambda x: x[0][0].update(id='B'), lambda x: x[1][0].update(id='qB'),
                       lambda x: x[1][0].update(split='test'), lambda x: x[1][1].update(excluded_ids=['B']),
                       lambda x: x[1][1].update(positive_ids=['B', 'B']), lambda x: x[5].__setitem__(1, 0),
                       lambda x: x[2].__setitem__(0, 0.), lambda x: x[3].__setitem__(1, np.nan),
                       lambda x: x[4].__setitem__(1, 0.), lambda x: x[4].__setitem__(1, np.inf)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                inputs = example()
                change(inputs)
                api['measure'](*inputs, 2)

    def test_medians_are_paired_by_query_not_pooled(self):
        data = api['summarize'](constructed())
        self.assertEqual((data['timed'], data['warmups']), (12, 12))
        self.assertEqual(data['latency']['P']['query_median_ms'], 3.)
        self.assertEqual(data['latency']['P']['p50_ms'], [5., 2., 4., 4.])
        np.testing.assert_allclose(data['latency']['P']['p95_ms'], [18.5, 22.7, 15.7, 28.3])
        paired = data['ratios']['P/B']
        self.assertEqual(paired['passes'], [2., 1., 1.7, 2.])
        self.assertEqual(paired['query_median'], 2.25)
        self.assertAlmostEqual(data['ratios']['H/X']['query_median'], 4.5)
        self.assertIn('P & B & 2.2500 & 2.0000 & 1.0000 & 1.7000 & 2.0000', api['render'](data))

    def test_no_replacing_different_passes_inputs_or_results(self):
        traces = constructed()
        for corrupt in (lambda a: a.pop(), lambda a: a.reverse(), lambda a: a[3].update(step=1),
                        lambda a: a[0].update(warmups=2), lambda a: a[0]['schedule'].reverse(),
                        lambda a: a[1]['ranks'].update(X='f'*64), lambda a: a[2].update(identity='f'*64),
                        lambda a: a[1]['ns']['B'].pop(), lambda a: a[0]['ns']['P'].__setitem__(1, 0),
                        lambda a: a[2]['ns']['H'].__setitem__(2, True), lambda a: a[1].update(major_faults=-1),
                        lambda a: a[0]['common']['readers']['P'].update(**{'R@10': -1.})):
            case = deepcopy(traces)
            corrupt(case)
            with self.assertRaises(ValueError):
                api['summarize'](case)

    def test_replay_rejects_bad_totals_and_unexpected_private_fields(self):
        data = api['summarize'](constructed())
        for mutate in (lambda d: d.update(timed=11), lambda d: d.update(ns=[]),
                       lambda d: d['common'].update(ids=[]), lambda d: d['common']['bytes'].update(X=72),
                       lambda d: d['latency']['B']['p95_ms'].__setitem__(0, .1),
                       lambda d: d['latency']['B'].update(query_median_ms=float('inf')),
                       lambda d: d['ratios']['H/X']['passes'].pop(), lambda d: d['minor_faults'].append(1),
                       lambda d: d['common']['H_minus_X'].update(changed=4)):
            case = deepcopy(data)
            mutate(case)
            with self.assertRaises(ValueError):
                api['render'](case)

    def test_four_process_command_and_private_trace_boundaries(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            docs, qs, *matrices = example()
            docs[0]['id'] = qs[0]['positive_ids'][0] = 'private_Doc_01'
            for stem, rows in [('documents', docs), ('queries', qs)]:
                (root/(stem+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rows))
            for stem, a in zip(('k1-documents', 'k1-queries', 'k2-documents', 'k2-offsets'), matrices, strict=True):
                np.save(root/(stem+'.npy'), a, allow_pickle=False)
            def invoke(*args, expected=0):
                result = subprocess.run([sys.executable, '-IB', str(SCRIPT), *args], capture_output=True, timeout=20)
                self.assertEqual(result.returncode, expected, result.stderr)
                self.assertNotIn(b'private_Doc_01', result.stdout)
                return result.stdout
            traces = [root/f'trace{i}' for i in range(4)]
            for j, path in enumerate(traces):
                invoke('measure', root, str(j), path)
                self.assertEqual(path.stat().st_mode & 0o077, 0)
            original = traces[0].read_bytes()
            invoke('measure', root, '0', traces[0], expected=2)
            self.assertEqual(traces[0].read_bytes(), original)
            data = invoke('summarize', *traces)
            self.assertFalse({'schedule', 'identity', 'ns', 'ranks'} & set(json.loads(data)))
            summary, table = root/'summary', root/'table'
            summary.write_bytes(data)
            invoke('replay', summary, '--write', table)
            invoke('replay', summary, '--check', table)
            table.write_bytes(table.read_bytes() + b' ')
            invoke('replay', summary, '--check', table, expected=2)


if __name__ == '__main__':
    unittest.main()
