"""Independent, small numeric checks, with no corpus or selected checkpoint."""

from math import log2
from pathlib import Path
import runpy
import unittest

import numpy as np
import torch

states = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'state_controls.py'))


def document(leaves, counts):
    return {'leaves': torch.tensor(leaves, dtype=torch.float32), 'counts': torch.tensor(counts)}


X = [1., 0., 0., 0.]
Y = [0., 1., 0., 0.]
NEG = [-1., 0., 0., 0.]


class StateControlsTest(unittest.TestCase):
    def test_mass_cut_early_tie_and_no_singleton_padding(self):
        rows = [document([X, Y, Y], [1, 1, 1]), document([Y], [9]),
                document([X, Y, Y, Y], [6, 1, 1, 1])]
        vectors, offsets = states['compose'](rows, 2)
        # The first document ties at either cut. In the last, halving by
        # leaf count would mix the first two vectors in the first segment.
        np.testing.assert_array_equal(offsets, [0, 2, 3, 5])
        np.testing.assert_array_equal(vectors, [X, Y, Y, X, Y])

    def test_stored_length_can_reverse_the_raw_half_precision_dot_order(self):
        v = np.array([[1, 1], [1.009, 1]], dtype='f4')
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        q = v[:1]
        rounded = v.astype('f2')
        raw = rounded.astype('f4') @ q[0]
        self.assertGreater(raw[1], raw[0])
        ranks, _ = states['search'](rounded, np.arange(3), np.array(['a', 'z']), q, [0])
        self.assertEqual(ranks.tolist(), [1])

    def test_zero_and_negative_maxima_with_descending_id_ties(self):
        rows = [document([X, NEG], [1, 1]), document([Y], [2]), document([NEG], [5])]
        v, offsets = states['compose'](rows, 1)
        ranks, order = states['search'](v, offsets, np.array(['b', 'c', 'z']),
                                        np.array([X, NEG], dtype='f4'), [0, 2])
        self.assertEqual(order.tolist(), [[1, 0, 2], [2, 1, 0]])
        self.assertEqual(ranks.tolist(), [2, 1])

    def test_budget_counts_actual_vectors_and_preserves_paired_order(self):
        dev = dict(rows=[document([X, NEG], [1, 2]), document([Y], [1])],
                   queries=torch.tensor([X, NEG]), targets=torch.tensor([0, 0]), ids=np.array(['a', 'z']))
        result = states['compare'](dev)
        base = result['profiles']['k1_fp32']
        alt = result['profiles']['k2_fp16']
        self.assertEqual((base['coordinate_bytes'], alt['coordinate_bytes'], alt['offset_bytes']), (32, 24, 24))
        self.assertEqual(alt['metrics']['nDCG@10'], 1.)
        gap = result['differences']['k2_fp16-k1_fp32']
        self.assertEqual(gap['positive_rank_counts'], [[1, 1, 1], [1, 2, 1]])
        self.assertEqual(gap['delta_coordinate_bytes'], -8)
        self.assertAlmostEqual(gap['delta_ndcg10'], (1 - 1/log2(3))/2)

    def test_order_changes_even_when_the_judged_rank_does_not(self):
        dev = dict(rows=[document([Y] * 9, [1]*9), document([X, NEG], [1, 2]), document([X], [1])],
                   queries=torch.tensor([X]), targets=torch.tensor([2]), ids=np.array(['b', 'a', 'z']))
        result = states['compare'](dev)
        gap = result['differences']['k2_fp16-k1_fp32']
        self.assertEqual((gap['changed_top10_orders'], gap['delta_ndcg10']), (1, 0.))
        self.assertEqual(result['profiles']['k8_fp32']['vectors'], 11)
        self.assertEqual(result['profiles']['chunkmax_fp32']['vectors'], 12)
