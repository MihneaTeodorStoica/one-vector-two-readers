from math import log2
from pathlib import Path
import runpy
import unittest

import numpy as np


module = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'prefix_effects.py'))


class PrefixEffectsTest(unittest.TestCase):
    def test_expansion_counts_coverage_separately_from_gain(self):
        counts = np.array([2, 1, 3, 5, 7, 1])
        small = np.array([0, 0, 1, 11, 0, 10])
        large = np.array([3, 11, 2, 11, 0, 11])
        result = module['transition'](counts, small, large)
        self.assertEqual((result['newly_covered'], result['improved'], result['worsened']), (3, 2, 4))
        self.assertAlmostEqual(result['entry'], 1/19)
        self.assertAlmostEqual(result['displacement'], (3/log2(3) - 3 - 1/log2(11)) / 19)
        self.assertLess(result['net'], 0.)

    def test_fixed_reader_cannot_promote_old_candidates_on_expansion(self):
        for before, after in [(1, 0), (11, 10), (6, 2)]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                module['transition'](np.ones(1, dtype=int), np.array([before]), np.array([after]))

    def test_paired_interaction_is_not_a_difference_of_independent_margins(self):
        # One variable base effect is shared exactly with K1. BM25 reverses it.
        scores = np.array([[[0., 1.], [0., 1.], [1., 0.]],
                           [[1., 0.], [1., 0.], [0., 1.]]])
        result = module['interactions'](np.array([3, 1]), scores, draws=5000, seed=5)
        self.assertEqual(result['k1'], {'interaction': 0., 'ci95': [0., 0.]})
        self.assertEqual(result['bm25']['interaction'], -1.)
        self.assertEqual(result['bm25']['ci95'], [-2., 1.])
