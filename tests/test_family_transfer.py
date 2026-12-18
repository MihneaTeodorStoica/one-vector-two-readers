"""Synthetic cases; nothing from the legal corpus is required."""

from math import log2
from pathlib import Path
import runpy
import unittest

import numpy as np


transfer = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'family_transfer.py'))


def cases():
    docs = [{'id': f'd{i:04}', 'date': '2020-01-01'} for i in range(1001)]
    docs.extend({'id': name, 'date': day} for name, day in [
        ('later', '2020-02-02'), ('today', '2020-02-01'),
        ('parent', '2018-03-04'), ('ban', '2018-04-04')])
    queries = [dict(id=f'q{i}', group=str(i), source_document_id='parent', excluded_ids=['ban'],
                    date='2020-02-01', positive_ids=['d0000', 'd1000']) for i in range(2)]
    raw = np.tile(np.array([0., 1.], dtype='f4'), (len(docs), 1))
    raw[-4:] = (1, 0)  # all four would displace admissible documents
    boosted = raw.copy()
    boosted[0] = (1., 0.)
    q = np.tile(np.array([1., 0.], dtype='f4'), (2, 1))
    return docs, queries, dict(fresh=(raw, q), masked=(boosted, q), k1=(boosted, q))


class FamilyTransferTest(unittest.TestCase):
    def test_strict_dates_ties_and_censored_reranking(self):
        result = transfer['evaluate'](*cases(), draws=31)
        self.assertEqual(result['eligible_pairs'], 2002)
        self.assertEqual(result['positives'], 4)
        self.assertEqual(result['metrics']['masked']['R@1000'], 1.)
        self.assertEqual(result['metrics']['fresh']['R@1000'], .5)
        # Full K1 puts d0000 first; it cannot reintroduce it into fresh.
        self.assertEqual(result['metrics']['k1']['nDCG@10'], 1.)
        self.assertEqual(result['metrics']['fresh_k1']['R@1000'], .5)
        expected = 1 / (1 + 1/log2(3))
        self.assertAlmostEqual(result['metrics']['fresh_k1']['nDCG@10'], expected)
        info = result['masked_minus_fresh']['reranked']
        self.assertAlmostEqual(info['contributions']['masked_only'], expected)
        self.assertAlmostEqual(info['contributions']['shared'], 1 - 2*expected)
        self.assertAlmostEqual(info['delta_ndcg10'], 1 - expected)
        self.assertEqual(info['wins'], 2)

    def test_family_bootstrap_uses_queries_not_equal_family_means(self):
        values = np.array([[1., -1.], [1., -1.], [-1., 1.]])
        result = transfer['paired_families'](values, ['a', 'a', 'b'], draws=1000, seed=3)
        self.assertAlmostEqual(result[0]['delta_ndcg10'], 1/3)
        self.assertEqual(result[1]['family_ci95'], [-1., 1.])
        self.assertEqual(result[0]['omit_one_family'], [-1., 1.])
        with self.assertRaises(ValueError):
            transfer['paired_families'](values, ['same'] * 3, draws=1)

    def test_no_silent_removal_of_ineligible_or_nonbinary_gold(self):
        for change in (dict(positive_ids=['today']), dict(positive_ids=['parent']),
                       dict(positive_ids=['d0000', 'd0000']), dict(positive_ids=['unknown']),
                       dict(positive_grades={'d0000': 2}), dict(date='20200201')):
            docs, queries, profiles = cases()
            queries[0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                transfer['evaluate'](docs, queries, profiles, draws=3)

    def test_zero_vector_and_missing_axis_rejected(self):
        docs, queries, profiles = cases()
        profiles['fresh'][0][0] = 0
        with self.assertRaises(ValueError):
            transfer['evaluate'](docs, queries, profiles, draws=3)
        docs, queries, profiles = cases()
        with self.assertRaises(ValueError):
            transfer['evaluate'](docs[:-1], queries, profiles, draws=3)


if __name__ == '__main__':
    unittest.main()
