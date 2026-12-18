"""Small synthetic documents; no campaign weights, source text or labels."""

from pathlib import Path
import runpy
import sys
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
audit = runpy.run_path(str(ROOT / 'artifact/prediction_audit.py'))


class PredictionAuditTest(unittest.TestCase):
    def test_windows_have_exact_dose_and_contiguous_source(self):
        rng = np.random.default_rng(16)
        for n, hidden in ((2, 1), (10, 3), (15, 5), (16, 5), (77, 5)):
            index, mask = audit['windows'](n, rng)
            self.assertEqual(index.shape, (8, min(16, n)))
            self.assertTrue(bool((mask.sum(1) == hidden).all()))
            self.assertTrue(bool((index.diff() == 1).all()))
            self.assertTrue(0 <= index.min() <= index.max() < n)
        with self.assertRaises(ValueError):
            audit['windows'](1, rng)

    def test_direct_controls_use_counts_not_targets_and_break_ties_early(self):
        x = torch.tensor([[[1., 0.], [8., 7.], [0., 1.], [6., 5.]],
                          [[1., 0.], [0., 1.], [-1., 0.], [3., 1.]]])
        mask = torch.tensor([[False, True, False, True]] * 2)
        counts = torch.tensor([[3, 900, 4, 800], [1, 200, 1, 1]])
        mean, last, nearest = audit['direct'](x, counts, mask)
        torch.testing.assert_close(mean, torch.tensor([[.6, .8]] * 2 + [[0., 0.]] * 2))
        torch.testing.assert_close(last, torch.tensor([[0., 1.]] * 2 + [[-1., 0.]] * 2))
        torch.testing.assert_close(nearest, x[:, [0, 2]].reshape(4, 2))

    def test_real_decoders_hidden_value_invariance_and_repeated_targets(self):
        sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'studies/phase2')]
        try:
            from masked_chunk_model import MaskedChunkModel
            from masked_last_decoder import LastVisibleDecoder
        finally:
            del sys.path[:2]
        arch = dict(hidden=16, layers=1, heads=2, intermediate=24, block='modern',
                    position='rope', local_window=None)
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(101)
            end = MaskedChunkModel(4, arch, decoder_hidden=8).eval()
            last = LastVisibleDecoder(4, 16, 8).eval()
        x = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
        scores = audit['document_losses'](end, last, x, torch.ones(2), np.random.default_rng(7))
        # One visible leaf orthogonal to the target, whichever was hidden.
        np.testing.assert_array_equal(scores[:, 3:], np.ones((8, 3)))
        self.assertTrue(np.all(scores[:, 0] != scores[:, 1]))
        with self.assertRaises(ValueError):
            audit['document_losses'](end.train(), last, x, torch.ones(2), np.random.default_rng(7))

    def test_signs_pair_documents_not_individual_masks(self):
        losses = np.ones((3, 8, 6))
        losses[0, :7, 2] = .9375
        losses[0, 7, 2] = 2.0  # one net gain even though seven windows lost
        losses[2, :, 2] = .5
        result = audit['summarize'](losses, np.array([3, 16, 20]), np.array([-.1, 0., .4]), draws=1000)
        full = result['all']
        self.assertEqual(full['prediction_by_retrieval_positive_equal_negative'], [[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        self.assertEqual(result['below_16']['documents'], 1)
        self.assertEqual(result['at_least_16']['documents'], 2)
        effect = full['control_minus_end']['trained_last']
        self.assertAlmostEqual(effect['gain'], (.5625 / 8 - .5) / 3)
        self.assertEqual(effect['ci95'], [-.5, .5625 / 8])
        self.assertEqual(full['control_minus_end']['zero_root']['ci95'], [0., 0.])

    def test_invalid_or_empty_cells_cannot_be_confused_with_zero_effect(self):
        x = np.zeros((2, 8, 6))
        result = audit['summarize'](x, np.array([2, 9]), np.zeros(2), draws=1)
        self.assertEqual(result['at_least_16'], {'documents': 0})
        for values in (x[:, :7], x + np.nan, x + 2.5):
            with self.assertRaises(ValueError):
                audit['summarize'](values, np.array([3, 9]), np.zeros(2), draws=2)


if __name__ == '__main__':
    unittest.main()
