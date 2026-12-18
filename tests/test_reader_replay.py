"""Synthetic ranks only. No retrieval data or model needed."""

from math import log2
from pathlib import Path
import runpy
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'artifact'
replay = runpy.run_path(str(ROOT / 'reader_replay.py'))
from prefix_grid import common_band, compress, rerank, unpack


class PrefixTest(unittest.TestCase):
    def test_strong_outsider_cannot_enter_and_tied_ids_descend(self):
        ids = np.array(['b', 'a', 'd', 'c', 'e'])
        scores = np.array([3, 3, 3, 1, 4], dtype=np.float32)
        cells = rerank(ids, scores, 'b', (2, 3, 5))
        self.assertEqual([x[0] for x in cells.values()], [1, 2, 3])
        self.assertEqual(ids[cells[3][1]].tolist(), ['d', 'b', 'a'])
        self.assertEqual(rerank(ids, scores, 'e', [3])[3][0], 0)
        with self.assertRaises(ValueError):
            rerank(ids, scores, 'a', [6])
        with self.assertRaises(ValueError):
            rerank(np.array(['z', 'z']), scores[:2], 'z', [2])

    def test_path_compression_preserves_absence_vs_below_cutoff(self):
        rows = compress([(20, [0, 0, 15, 11], [10, 10, 0, 0])])
        self.assertEqual(rows, [[2, [0, 10]], [2, [11, 0]]])
        for malformed in ([[1, [1, 11]]], [[-1, [2, 1]]], [[1, [1]]]):
            with self.assertRaises(ValueError):
                unpack(malformed, [10])

    def test_common_draws_not_independent_intervals(self):
        rows = [[1, [0, 1, 1, 0]], [2, [1, 0, 0, 1]], [3, [0, 0, 0, 0]]]
        counts, paths = unpack(rows, [10, 10])
        result = common_band(counts, paths, draws=997, seed=3)
        weights = np.random.default_rng(3).multinomial(6, [3/6, 1/6, 2/6], size=997)
        # The two effects are negatives of each other for every query.
        expected = np.quantile(abs((weights[:, 1] - weights[:, 2] + 1) / 6), .95)
        self.assertAlmostEqual(result['half_width'], expected)
        self.assertGreater(result['half_width'], 0.)

    def test_unstable_support_or_ranks_rejected(self):
        def path(r):
            return [r, r] * (len(replay['DEPTHS']) * len(replay['READERS']) * len(replay['CHECKPOINTS']))
        for index, value in [(14, 0), (15, 0), (16, 1), (2, 3), (-1, 3)]:
            bad = path(2)
            bad[index] = value
            with self.subTest(index=index), self.assertRaises(ValueError):
                replay['prefix']({'queries': 1, 'rows': [[1, bad]]}, draws=3)


class LabelTest(unittest.TestCase):
    def test_conflict_retains_positive_shared_and_forbidden_are_not_double_counted(self):
        left = list('abcdefghij')
        right = list('bgcdefhija')
        rows = replay['label_table']([('a', {'a', 'b'}, left, right)])
        self.assertEqual(rows[0][:3], [1, 1, 10])
        self.assertEqual(len(rows[0][-1]), 8)
        self.assertIn([7, 2], rows[0][-1])
        report = replay['frontier'](rows, 3)
        self.assertAlmostEqual(report['pairs']['bounds'][0][0], 1/log2(11) - 1)

    def test_two_changes_on_one_query_can_erase_a_lead(self):
        # One adverse label cannot erase a rank-1 lead; the two together can.
        report = replay['frontier']([[1, 0, 1, [[2, 0], [3, 0]]]], 2)
        self.assertEqual(report['pairs']['min_labels_to_erase_lead'], 2)
        self.assertIsNone(report['one_per_query']['min_labels_to_erase_lead'])
        lower, upper = report['pairs']['bounds'][2]
        self.assertAlmostEqual(lower, (1 - 1/log2(3) - .5) / (1 + 1/log2(3) + .5))
        self.assertEqual(upper, 1.)

    def test_unrealizable_top_ten_rejected(self):
        for unknown in ([[1, 0]], [[0, 0]], [[2, 3], [4, 3]], [[0, 11]]):
            with self.assertRaises(ValueError):
                replay['frontier']([[1, 1, 2, unknown]], 2)

    def test_recall_bins_are_not_reciprocal_ranks(self):
        result = replay['marginal']([[0, 1], [1, 2], [100, 1], [101, 2]], 6)
        self.assertEqual(result['R@1000'], 5/6)
        self.assertEqual(result['R@100'], .5)
        self.assertEqual(result['nDCG@10'], 1/3)
        self.assertAlmostEqual(result['RR@100'], 2.01/6)


if __name__ == '__main__':
    unittest.main()
