"""Synthetic legal-style rankings only; no case data or identifying examples."""

from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
from math import log2
from pathlib import Path
import runpy
import unittest


api = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'precedent_impact.py'))


def row(q, group, targets, *wins):
    return dict(id=q, group=group, positive_ids=list(targets),
                hits={k: [1] if k in wins else [] for k in api['READERS']})


class PrecedentImpact(unittest.TestCase):
    def test_entire_family_and_repeated_citations(self):
        rows = [row('1', 'A', 'x', 'fresh', 'masked_k1', 'k2'),
                row('2', 'A', 'y', 'fresh', 'masked_k1'), row('3', 'A', 'x'),
                row('4', 'B', 'x', 'masked'), row('5', 'C', 'z', 'fresh', 'k2')]
        omissions = {}
        def observe(key, target, families, kept, value):
            omissions[key, target] = families, kept, value
        result = api['measure'](rows, draws=15, observe=observe)
        self.assertEqual([result[k] for k in ('incidences', 'targets', 'shared_queries', 'largest_component', 'largest_omission')],
                         [4, 3, 3, 4, 4])
        self.assertEqual(omissions['native', 'x'], ({'A', 'B'}, 1, -1))
        self.assertEqual(omissions['change', 'y'], ({'A'}, 2, 0))
        # Dropping x also removes case 2; dropping y removes the whole of A.
        for key, mean, bounds, erased, cut in [('native', -.4, [-1., 0.], 1, 1),
                                                ('reranked', .4, [0., .5], 2, 1),
                                                ('change', .8, [0., 1.], 1, 1),
                                                ('storage', .4, [.25, 1.], 0, 2)]:
            with self.subTest(key=key):
                effect = result['contrasts'][key]
                self.assertEqual([effect[k] for k in ('mean', 'after', 'erased', 'minimum_families')],
                                 [mean, bounds, erased, cut])

    def test_exhaustive_directional_bound(self):
        for values in product([Fraction(x, 3) for x in (-2, -1, 0, 1, 2)], repeat=4):
            total = sum(values)
            exact = next((k for k in range(4) if any(total * (total - sum(sub)) <= 0
                         for sub in combinations(values, k))), None)
            self.assertEqual(api['minimum_omissions'](values), exact)
        # The two large masses cancel exactly even when their sum loses a unit in binary64.
        self.assertEqual(api['minimum_omissions']([Fraction(1), Fraction(2)**-60, Fraction(-1)]), 1)

    def test_empty_neighborhoods_are_not_zero_scores(self):
        rows = [row(q, q, 'x', 'masked', 'masked_k1') for q in 'ab']
        result = api['measure'](rows, draws=20)
        self.assertEqual(result['empty'], 1)
        native = result['contrasts']['native']
        self.assertEqual(native['mean'], 1.)
        self.assertIsNone(native['after'])
        self.assertIsNone(native['minimum_families'])
        change = result['contrasts']['change']
        self.assertEqual(change['minimum_families'], 0)
        self.assertIsNone(change['erased'])

    def test_shift_pairs_the_same_queries_before_sampling(self):
        rows = [row('1', 'a', 'x', 'masked', 'masked_k1'), row('2', 'b', 'y', 'fresh', 'fresh_k1')]
        effects = api['measure'](rows, draws=40, seed=2)['contrasts']
        self.assertEqual(effects['native']['family_ci95'], [-1., 1.])
        self.assertEqual(effects['change']['family_ci95'], [0., 0.])
        self.assertEqual(effects['native']['mean'], 0.)
        self.assertIsNone(effects['native']['erased'])

    def test_full_ideal_dcg_including_missed_positives(self):
        item = row('1', 'a', 'xy', 'masked', 'fresh_k1')
        item['hits']['k2'] = [1, 2]
        n, r, change, storage = api['contrasts'](item['hits'], 2)
        self.assertAlmostEqual(float(n), 1/(1+1/log2(3)))
        self.assertEqual((r, change, storage), (-n, -2*n, 1))

    def test_different_targets_with_the_same_families_are_separate_omissions(self):
        rows = [row('1', 'a', 'xy', 'masked'), row('2', 'b', 'xy', 'masked'), row('3', 'c', 'z')]
        result = api['measure'](rows, draws=10)
        self.assertEqual((result['shared_queries'], result['contrasts']['native']['erased']), (2, 2))
        self.assertEqual(result['contrasts']['native']['minimum_families'], 2)
        for query in rows:
            query['hits'] = {k: list(range(1, len(query['positive_ids']) + 1)) for k in api['READERS']}
        result = api['measure'](rows, draws=10)
        for item in result['contrasts'].values():
            self.assertEqual((item['mean'], item['after'], item['minimum_families']), (0., [0., 0.], 0))

    def test_invalid_queries_and_inconsistent_hit_counts(self):
        a, b = row('a', 'A', 'p'), row('b', 'B', 'xy')
        for bad in [dict(b, id='a'), dict(b, group=''), dict(b, positive_ids=['x', 'x']), dict(b, positive_ids=[]),
                    dict(b, hits={'k1': []}), *(dict(b, hits=dict(b['hits'], k1=ranks))
                    for ranks in ([0], [11], [True], [1, 1], [1, 2, 3], [3, 2]))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                api['measure']([a, bad], draws=4)

    def test_detects_misreported_signs_thresholds_and_anchor(self):
        rows = [row(q, q, q, 'masked', 'fresh_k1') for q in 'abc']
        data = api['measure'](rows, draws=15, seed=2)
        ref = dict(schema='dated_transfer/1', queries=3, families=3, positives=3, draws=15, seed=2,
                   masked_minus_fresh={k: dict(delta_ndcg10=d, family_ci95=[d, d])
                                        for k, d in [('native', 1.), ('reranked', -1.)]})
        rendered = api['render'](api['analyze'](data, ref))
        self.assertIn(r'Change & \(-2.000000\)', rendered)
        for key, patch in [('native', {'erased': 1}), ('native', {'minimum_families': 3}),
                           ('reranked', {'family_ci95': [-1., 0.]}), ('change', {'mean': -1.})]:
            altered = deepcopy(data)
            altered['contrasts'][key].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                api['analyze'](altered, ref)


if __name__ == '__main__':
    unittest.main()
