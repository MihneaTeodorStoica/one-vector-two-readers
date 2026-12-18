"""Synthetic pair decisions, anonymous replay and an actual two-decoder CPU pass."""

from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import torch

ORDER = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/pair_order.py'))


class Decisions(unittest.TestCase):
    def test_gain_can_be_positive_with_more_swaps_than_correct_pairs(self):
        # Four margins +.95 outweigh six margins -.10; the pair vote still loses.
        targets = torch.eye(6)[:5]
        pred = targets * -.05
        pred[0] = targets[0]
        pred[1:, -1] = (1 - .05**2)**.5
        choices, gains = ORDER['decisions'](pred[None, None], targets[None])
        np.testing.assert_array_equal(choices, [[4, 0]])
        self.assertAlmostEqual(gains[0], (4*.95 - 6*.1)/25)

    def test_ties_directions_and_small_positive_margins(self):
        t = torch.tensor([[1., 0.], [-1., 0.]])
        small = torch.tensor([[1e-9, 1.], [-1e-9, 1.]])
        preds = torch.stack((t, t.flip(0), small, t[:1].expand_as(t), torch.zeros_like(t)))
        choices, gains = ORDER['decisions'](preds[None], t[None])
        np.testing.assert_array_equal(choices, [[1, 0], [0, 0], [1, 0], [0, 1], [0, 1]])
        np.testing.assert_allclose(gains, [1., -1., 1e-9, 0., 0.], atol=1e-15)
        duplicate, _ = ORDER['decisions'](preds[None], t[None, :1].expand(1, 2, 2))
        np.testing.assert_array_equal(duplicate, [[0, 1]] * 5)
        with self.assertRaisesRegex(ValueError, 'two targets'):
            ORDER['decisions'](preds[None, :, :1], t[None, :1])

    def test_nontrivial_copies_tie_even_across_matrix_block_boundaries(self):
        rng = torch.Generator().manual_seed(815)
        p = torch.nn.functional.normalize(torch.randn(4, 4, 20, 6, generator=rng), dim=-1)
        t = torch.nn.functional.normalize(torch.randn(4, 20, 6, generator=rng), dim=-1)
        for predictions, targets in ((p[:, :, :1].expand_as(p), t), (p, t[:, :1].expand_as(t))):
            choices, gains = ORDER['decisions'](predictions.contiguous(), targets.contiguous())
            np.testing.assert_array_equal(choices, [[0, 760]] * 4)
            np.testing.assert_array_equal(gains, np.zeros(4))

    def test_pair_counts_do_not_cross_windows(self):
        t = torch.eye(3)
        preds = torch.stack((t, -t, t[[1, 0, 2]]))[:, None]
        choices, gains = ORDER['decisions'](preds, t.expand(3, -1, -1))
        # One transposition loses a single pair. The other two stay correct.
        np.testing.assert_array_equal(choices, [[5, 0]])
        self.assertAlmostEqual(gains[0], 0.)


class Histogram(unittest.TestCase):
    def setUp(self):
        self.a = [0, 0, 40, 0, 0, 40, -1, 0, 0, 380, 0, 0, 760, 1]
        self.b = [40, 0, 0, 0, 0, 40, 1, 760, 0, 0, 0, 0, 760, -1]
        self.hist = [[2, self.a], [1, self.b]]

    def test_paired_width_change_counts_ties_and_joint_band(self):
        report = ORDER['summarize'](self.hist, 3)
        self.assertEqual(report['rates']['64:N'], dict(correct=0, swapped=0, tied=2280, accuracy=.5))
        self.assertEqual(report['rates']['16:P'], dict(correct=80, swapped=40, tied=0, accuracy=2/3))
        self.assertEqual(report['gain_by_order']['16'], [[0, 0, 1], [0, 0, 0], [2, 0, 0]])
        self.assertEqual(report['effects']['64:P-E'], dict(mean=0., positive=2, negative=1, equal=0))
        self.assertEqual(report['effects']['change:P-E'], dict(mean=-1/3, positive=0, negative=2, equal=1))
        # The largest displacement is on P-E at width 16; the all-b draw
        # has probability 1/27, leaving the 95th percentile at 2/3.
        self.assertAlmostEqual(report['halfwidth'], 2/3)
        report['rates']['64:P']['swapped'] += 1
        with self.assertRaises(ValueError):
            ORDER['replay'](dict(schema='pair_order/1', seed=20261218, documents=3,
                                 histogram=self.hist, summary=report))

    def test_bad_counts_order_or_gain_sign_cannot_enter_replay(self):
        for key, value in [(0, -1), (2, 41), (3, 1), (6, 2), (7, True), (11, 1), (13, -2)]:
            row = self.a.copy()
            row[key] = value
            with self.assertRaises(ValueError):
                ORDER['summarize']([[3, row]], 3, draws=15)
        for rows in (self.hist[::-1], [[1, self.a], [2, self.a]], [[2, self.a]], [[0, self.a], [3, self.b]]):
            with self.assertRaises(ValueError):
                ORDER['summarize'](rows, 3, draws=15)


class Catalog(unittest.TestCase):
    def test_repeated_leaf_catalog_and_invalid_offsets(self):
        from target_assignment import MaskedChunkModel
        arch = dict(hidden=16, heads=2, intermediate=24, layers=1, block='modern', position='rope', local_window=None)
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            torch.default_generator.manual_seed(101)
            spec = dict(dimension=4, architecture=arch, decoder_hidden=8)
            (root/'model.json').write_text(json.dumps(spec))
            for name, objective in [('end', 'root'), ('positions', 'positions')]:
                model = MaskedChunkModel(4, arch, readout='end', objective=objective, decoder_hidden=8)
                np.savez(root/(name+'.npz'), **{k: v.numpy() for k, v in model.state_dict().items()})
            meta = {}
            for split, names in [('train', ['first']), ('dev', ['short', 'medium', 'last', 'other'])]:
                meta[split+'_id'] = meta[split+'_group'] = np.array(names)
                meta[split+'_text_sha256'] = np.array([sha256(i.encode()).hexdigest() for i in names])
            np.save(root/'leaves.npy', np.tile(np.eye(4, dtype='f4')[0], (150, 1)))
            meta.update(offsets=np.array([0, 2, 18, 82, 150]), counts=np.ones(150, dtype=np.int64))
            np.savez(root/'catalog.npz', **meta)
            result = ORDER['evaluate'](root)
            self.assertEqual(result['histogram'], [[2, [0, 40]*3 + [0] + [0, 760]*3 + [0]]])
            replay = ORDER['replay'](json.loads(json.dumps(result)))
            self.assertEqual(replay['halfwidth'], 0.)
            self.assertEqual(replay['effects']['change:P-E']['equal'], 2)
            meta['offsets'][-1] -= 1
            np.savez(root/'catalog.npz', **meta)
            with self.assertRaisesRegex(ValueError, 'offsets'):
                ORDER['evaluate'](root)


if __name__ == '__main__':
    unittest.main()
