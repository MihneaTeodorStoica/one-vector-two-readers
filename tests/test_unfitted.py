"""Independent tiny rankings and eligibility checks. No study data or encoder needed."""

from copy import deepcopy
import json
from math import log2
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'unfitted.py'
api = runpy.run_path(str(SCRIPT))
measure = api['measure']


def dated():
    docs, queries, root, q, states, offsets = api['example']()
    for doc in docs:
        doc['date'] = '2000-02-29'
    for row, group in zip(queries, ('z', 'a', 'z'), strict=True):
        row.update(group=group, date='2000-03-01', source_document_id='origin')
    return docs, queries, root, q, states, offsets


class Unfitted(unittest.TestCase):
    def test_three_distinct_winners_one_dot_product_and_cancellation(self):
        inputs = api['example']()
        _, _, root, q, states, cuts = inputs
        before = states.copy()
        b, p = api['rows'](root, states, cuts)
        np.testing.assert_array_equal(p[0], [0, 0])
        np.testing.assert_array_equal(p[2], [.5, .5])
        np.testing.assert_allclose(b, [[1, 0], [.8, .6], [.6, .8]], atol=1e-7)
        np.testing.assert_allclose(q[2], [.6, .8], atol=1e-7)
        seen = []
        def observe(i, active, gold, query, values, ranks, scores):
            if i == 0:
                self.assertEqual(gold, {0})
                self.assertEqual({k: r.tolist() for k, r in ranks.items()},
                                 {'B': [0, 1, 2], 'P': [1, 2, 0], 'X': [2, 0, 1]})
                self.assertEqual(values['P'][2], .5)
                self.assertEqual(values['X'][2], 1.)
                self.assertEqual(scores['P'][0], .5)
                self.assertAlmostEqual(scores['X'][0], 1/log2(3), places=14)
            seen.append(i)
        result = measure('plain', *inputs, observe=observe, draws=15)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(result['cancellations'], 1)
        self.assertEqual(result['coordinate_bytes'], dict(B=24, P=24, X=20))
        np.testing.assert_array_equal(before, states)

    def test_whole_leaf_tie_split_and_post_rounding_normalization(self):
        x, y = np.eye(2, dtype='<f4')
        axis = (np.array([x, y, x, x, y, y, -x]), np.array([3, 3, 3, 1, 2, 4, 1], dtype='<i8'),
                np.array([0, 3, 6, 7], dtype='<i8'))
        roots, states, cuts = api['compose'](axis, 3)
        self.assertEqual(cuts.tolist(), [0, 2, 4, 5])
        self.assertEqual(states.dtype, np.dtype('<f2'))
        expected = np.array([x, (x+y)/np.sqrt(2), (x+2*y)/np.sqrt(5), y, -x], dtype='<f2')
        np.testing.assert_array_equal(states, expected)
        b, p = api['rows'](roots, states, cuts)
        np.testing.assert_allclose(b[1], [1/np.sqrt(37), 6/np.sqrt(37)], atol=1e-7)
        second = expected[2].astype(float)
        np.testing.assert_allclose(p[1], (second/np.linalg.norm(second) + y)/2, rtol=0, atol=4e-8)
        np.testing.assert_array_equal(p[2], -x)

    def test_earlier_only_self_source_bans_and_multiple_positives(self):
        keys = ['same-day', 'self', 'origin', 'excluded', 'later', 'a', 'z', 'm']
        docs = [dict(id=d, date='2020-05-03' if i == 4 else '2020-05-02' if i == 0 else '2020-05-01')
                for i, d in enumerate(keys)]
        common = dict(date='2020-05-02', split='dev', source_document_id='origin', positive_ids=['a', 'z'])
        queries = [dict(common, id='self', group='j', excluded_ids=['excluded']),
                   dict(common, id='excluded', group='k', excluded_ids=['self'])]
        roots = np.eye(2, dtype='<f4')[[0]*5 + [1]*3]
        q = np.eye(2, dtype='<f4')[[0, 0]]
        def observe(i, active, gold, query, values, orders, scores):
            self.assertEqual(active.tolist(), [5, 6, 7])
            self.assertEqual(gold, {5, 6})
            for k, order in orders.items():
                self.assertEqual(order.tolist(), [6, 7, 5])
                self.assertAlmostEqual(scores[k][0], 1.5/(1+1/log2(3)), places=14)
        result = measure('dated', docs, queries, roots, q, roots.astype('<f2'), np.arange(9, dtype='<i8'),
                         observe=observe, draws=15)
        self.assertEqual(result['positives'], 4)
        self.assertEqual(result['eligible_pairs'], 6)
        self.assertEqual(result['contrasts']['P-B']['common_slots'], 6)
        self.assertEqual(result['halfwidth'], 0.)

    def test_recall_includes_rank_1000_not_1001_and_all_positive_denominators(self):
        docs = [dict(id=f'{i:04}') for i in range(1001)]
        queries = [dict(id='q'+k, split='dev', source_document_id=None, excluded_ids=[], positive_ids=labels)
                   for k, labels in [('a', ['0001', '0000']), ('b', ['1000'])]]
        root = np.ones((1001, 1), dtype='<f4')
        result = measure('plain', docs, queries, root, root[:2], root.astype('<f2'), np.arange(1002, dtype='<i8'), draws=11)
        self.assertEqual(result['top_slots'], 20)
        self.assertEqual(result['readers'], {k: {'nDCG@10': .5, 'R@1000': .75} for k in 'BPX'})

    def test_joint_band_resamples_whole_families_then_divides_by_cases(self):
        # Family z contains two different queries. Resampling its average instead
        # of its two members changes the central estimate and the distribution.
        inputs = dated()
        effects = []
        def collect(i, active, gold, query, values, orders, scores):
            b, p, x = [scores[k][0] for k in 'BPX']
            effects.append((p-b, x-p))
        draws = 519
        result = measure('dated', *inputs, draws=draws, observe=collect)
        self.assertEqual(result['groups'], 2)
        effects = np.array(effects)
        rng = np.random.Generator(np.random.PCG64(20261217))
        cases = ([0, 2], [1])
        errors = []
        for left, right in rng.integers(2, size=(draws, 2)):
            sample = cases[left] + cases[right]
            errors.append(max(abs(effects[sample].mean(axis=0) - effects.mean(axis=0))))
        self.assertGreater(max(errors), 0.)
        self.assertAlmostEqual(result['halfwidth'], np.quantile(errors, .95, method='linear'), places=14)
        for name, values in zip(('P-B', 'X-P'), effects.T, strict=True):
            item = result['contrasts'][name]
            self.assertAlmostEqual(item['gap'], values.mean(), places=14)
            self.assertEqual([item['wins'], item['losses'], item['ties']],
                             [sum(values > 0), sum(values < 0), sum(values == 0)])

    def test_missing_ineligible_duplicate_and_nonbinary_assessments(self):
        inputs = dated()
        for change in (dict(positive_ids=[]), dict(positive_ids=['A']*2), dict(positive_ids=['unknown']),
                       dict(positive_grades={'A': 2}), dict(positive_grades={'A': True}), dict(positive_grades={'B': 1}),
                       dict(excluded_ids=['A']), dict(excluded_ids=['B', 'B']), dict(source_document_id='A'),
                       dict(split='train'), dict(id='qB'), dict(date='2000-02-29'), dict(date='2000-02-30'),
                       dict(group=''), dict(source='different')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                altered = deepcopy(inputs)
                altered[1][0].update(change)
                measure('dated', *altered, draws=10)
        for axis, key, value in ((0, 'id', 'B'), (0, 'split', 'train'), (1, 'id', 'A')):
            with self.subTest(axis=axis, key=key), self.assertRaises(ValueError):
                altered = deepcopy(inputs)
                altered[axis][0][key] = value
                measure('dated', *altered, draws=10)
        with self.assertRaises(ValueError):
            measure('plain', *inputs, draws=10)
        inputs[1][1]['group'] = 'z'
        with self.assertRaises(ValueError):
            measure('dated', *inputs, draws=10)

    def test_block_coverage_precision_and_zero_directions(self):
        x, y = np.eye(2, dtype='<f4')
        unit = np.array([x, y])
        counts = np.array([1, 2], dtype='<i8')
        cuts = np.array([0, 2], dtype='<i8')
        for bad in ((unit.astype(float), counts, cuts), (unit, counts.astype(float), cuts),
                    (unit, counts, cuts.astype('i4')), (unit, counts, np.array([0, 1])),
                    (unit, counts, np.array([1, 2])), (unit, counts, np.array([0, 1, 2])),
                    (unit, np.array([2, 0]), cuts), (unit, np.array([2, 8191]), cuts), (unit, counts[:1], cuts),
                    (unit*2, counts, cuts), (unit*np.nan, counts, cuts), (np.array([x, -x]), counts*0+1, cuts)):
            with self.subTest(shapes=[a.shape for a in bad]), self.assertRaises(ValueError):
                api['pool'](bad, 1)
        with self.assertRaises(ValueError):
            api['compose']((unit, np.array([510, 511]), cuts), 1)
        for i, value in ((2, 0.), (3, 0.), (4, 0.), (2, np.inf), (3, np.nan), (4, np.inf)):
            inputs = dated()
            inputs[i][0] = value
            with self.assertRaises(ValueError):
                measure('dated', *inputs, draws=10)
        _, _, root, _, states, offsets = dated()
        for args in ((root.astype('f2'), states, offsets), (root, states.astype('f4'), offsets),
                     (root, states, np.array([0, 1, 2, 5])), (root, states, np.array([0, 2, 2, 5]))):
            with self.assertRaises(ValueError):
                api['rows'](*args)

    def test_aggregate_replay_refuses_incoherent_margins_and_axes(self):
        plain = measure('plain', *api['example']())
        other = measure('dated', *dated())
        table = api['render']({'plain': plain, 'dated': other})
        self.assertIn('Plain', table)
        self.assertIn('Dated', table)
        self.assertNotIn('MLDR', table)
        self.assertNotIn('ECtHR', table)
        self.assertIn('P vs. B', table)
        self.assertIn('X vs. P', table)
        self.assertIn(f"{plain['readers']['P']['nDCG@10']:.6f}", table)
        for path, value in [(('queries',), 4), (('draws',), 1), (('halfwidth',), float('nan')),
                            (('seed',), 7), (('states',), 6), (('eligible_pairs',), 8), (('coordinate_bytes', 'X'), 24),
                            (('readers', 'B', 'R@1000'), .99), (('contrasts', 'X-P', 'common_slots'), 1),
                            (('contrasts', 'P-B', 'wins'), True), (('contrasts', 'P-B', 'gap'), .12345)]:
            changed = deepcopy(plain)
            node = changed
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.subTest(field=path), self.assertRaises(ValueError):
                api['render'](dict(plain=changed, dated=other))

    def test_cached_input_cli_identity_privacy_and_offline_refusal(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            for axis, filename, keys in [('document', 'documents.jsonl', ['private-a', 'private-b']),
                                         ('query', 'queries.jsonl', ['private-x', 'private-y'])]:
                rows = [dict(id=k, text='private wording') for k in keys]
                if axis == 'query':
                    for row, target in zip(rows, ['private-a', 'private-b'], strict=True):
                        row.update(split='dev', positive_ids=[target], excluded_ids=[], source_document_id=None)
                (root/filename).write_text(''.join(json.dumps(r)+'\n' for r in rows))
                for key, array in [('ids', keys), ('blocks', np.eye(2, dtype='<f4')), ('counts', np.array([3, 1])),
                                   ('offsets', np.arange(3))]:
                    np.save(root/(axis+'-'+key+'.npy'), array, allow_pickle=False)
            def run(mode):
                result = subprocess.run([sys.executable, '-IB', SCRIPT, 'measure', 'plain', mode, root],
                                        env={**os.environ, 'HF_HUB_OFFLINE': '0'}, capture_output=True, timeout=30)
                for secret in (b'private-', b'private wording', os.fsencode(root)):
                    self.assertNotIn(secret, result.stdout+result.stderr)
                return result
            valid = run('blocks')
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertEqual(json.loads(valid.stdout)['readers'], {k: {'nDCG@10': 1., 'R@1000': 1.} for k in 'BPX'})
            np.save(root/'query-ids.npy', ['private-y', 'private-x'], allow_pickle=False)
            for mode in ('blocks', 'text'):
                failed = run(mode)
                self.assertEqual(failed.returncode, 2)
                self.assertEqual(failed.stdout, b'')


if __name__ == '__main__':
    unittest.main()
