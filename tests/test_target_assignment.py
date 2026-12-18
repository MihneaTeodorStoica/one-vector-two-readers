"""Synthetic CPU documents only; no campaign weights, labels or source text."""

from itertools import permutations
from pathlib import Path
import runpy
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
audit = runpy.run_path(str(ROOT / 'artifact/target_assignment.py'))
windows = audit['windows']
assignment_costs = audit['assignment_costs']
document_losses = audit['document_losses']


class AssignmentCostTest(unittest.TestCase):
    def test_exact_expectation_matches_all_permutations_with_fixed_points(self):
        rng = np.random.default_rng(832)
        p = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(2, 3, 4, 5)), dtype=torch.float32), dim=-1)
        t = torch.nn.functional.normalize(torch.tensor(rng.normal(size=(2, 4, 5)), dtype=torch.float32), dim=-1)
        scores = assignment_costs(p, t)
        # Enumerate independently within each window, without FP32 products or sums.
        all_costs = []
        p64, t64 = p.double().numpy(), t.double().numpy()
        for order in permutations(range(4)):
            dot = np.einsum('wchd,whd->wch', p64[:, :, order], t64)
            all_costs.append((1 - dot).mean(axis=-1))
        self.assertEqual(scores.dtype, torch.float64)
        np.testing.assert_allclose(scores[..., 0], all_costs[0], atol=1e-14, rtol=0)
        np.testing.assert_allclose(scores[..., 1], np.mean(all_costs, axis=0), atol=1e-14, rtol=0)

    def test_reversed_assignment_changes_sign_not_permutation_cost(self):
        targets = torch.eye(2)[None]
        pred = torch.stack((targets, targets.flip(1)), dim=1)
        np.testing.assert_array_equal(assignment_costs(pred, targets), [[[0., .5], [1., .5]]])

    def test_no_roundoff_effect_for_constant_or_singleton_predictions(self):
        generator = torch.Generator().manual_seed(717)
        targets = torch.nn.functional.normalize(torch.randn(4, 7, 9, generator=generator), dim=-1)
        pred = targets[:, None, :1].expand(-1, 1, 7, -1)
        for p, t in ((pred, targets), (pred[:, :, :1], targets[:, :1])):
            scores = assignment_costs(p, t)
            self.assertTrue(torch.equal(scores[..., 0], scores[..., 1]))

    def test_reject_invalid_directions_or_target_axes(self):
        t = torch.eye(3)[None]
        p = t[:, None]
        for bad in (p.double(), p[:, :, :2], p[:, :0], p * np.inf, p * 2):
            with self.assertRaises(ValueError):
                assignment_costs(bad, t)


class DocumentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        arch = dict(hidden=16, layers=1, heads=2, intermediate=24, block='modern',
                    position='rope', local_window=None)
        chunk = audit['MaskedChunkModel']
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(101)
            cls.models = {
                'end': chunk(4, arch, decoder_hidden=8).eval(),
                'residual': chunk(4, arch, readout='residual', decoder_hidden=8).eval(),
                'positions': chunk(4, arch, objective='positions', decoder_hidden=8).eval(),
                'trained_last': audit['LastVisibleDecoder'](4, 16, 8).eval(),
            }

    def test_mask_dose_boundaries_and_original_sampling_stream(self):
        rng = np.random.default_rng(83)
        for n, width, dose in ((2, 2, 1), (12, 10, 3), (77, 16, 5), (64, 64, 20), (93, 64, 20)):
            index, mask = windows(n, width, rng)
            self.assertEqual(index.dtype, torch.int64)
            self.assertEqual(mask.dtype, torch.bool)
            self.assertEqual(index.shape, (4, width))
            self.assertTrue(bool((mask.sum(1) == dose).all()))
            self.assertTrue(bool((index.diff() == 1).all()))
            self.assertTrue(0 <= index.min() <= index.max() < n)
        reference = runpy.run_path(str(ROOT / 'artifact/prediction_audit.py'))['windows']
        for n in (3, 14, 16, 71):
            expected = reference(n, np.random.default_rng(93))
            actual = windows(n, min(n, 16), np.random.default_rng(93))
            for values, original in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(values, original[:4]))
        for n, width in ((2, 1), (4, 5), (90, 65), (8, 3.5), (3.5, 2)):
            with self.assertRaises(ValueError):
                windows(n, width, rng)

    def test_singleton_target_has_no_assignment_effect_for_any_model(self):
        x = torch.eye(4)[:2]
        scores = document_losses(self.models, x, torch.tensor([2, 1]), 2, np.random.default_rng(7))
        self.assertEqual(scores.shape, (4, 6, 2))
        self.assertEqual(scores.dtype, np.float64)
        np.testing.assert_array_equal(scores[..., 0], scores[..., 1])
        np.testing.assert_array_equal(scores[:, 4:], np.ones((4, 2, 2)))

    def test_real_models_hidden_invariance_and_visible_only_controls(self):
        x = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.], [1., 0., 0., 0.],
                          [0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., 0.]])
        counts = torch.tensor([1, 13, 3, 8, 2, 5])
        original = x.clone()
        scores = document_losses(self.models, x, counts, 6, np.random.default_rng(17), check_hidden=True)
        self.assertTrue(torch.equal(x, original))
        _, masks = windows(6, 6, np.random.default_rng(17))
        for row, mask in enumerate(masks.numpy()):
            visible, hidden = np.flatnonzero(~mask), np.flatnonzero(mask)
            y = x.numpy().astype(np.float64)
            pooled = counts.numpy()[visible] @ y[visible]
            pooled /= np.linalg.norm(pooled)
            expected = 1 - y[hidden].mean(0) @ pooled
            np.testing.assert_allclose(scores[row, 4], expected, atol=1e-6, rtol=0)
            self.assertEqual(scores[row, 4, 0], scores[row, 4, 1])
            nearest = [visible[np.argmin(abs(visible - i))] for i in hidden]
            correct = 1 - (y[hidden] * y[nearest]).sum(1).mean()
            shuffled = 1 - y[hidden].mean(0) @ y[nearest].mean(0)
            np.testing.assert_array_equal(scores[row, 5], [correct, shuffled])

    def test_hidden_check_detects_a_leaking_predictor(self):
        def leak(model, inputs, output):
            output['predictions'] = inputs[0]

        hook = self.models['trained_last'].register_forward_hook(leak)
        try:
            with self.assertRaises(AssertionError):
                document_losses(self.models, torch.eye(4), torch.arange(1, 5), 4,
                                np.random.default_rng(5), check_hidden=True)
        finally:
            hook.remove()

    def test_changed_reconstruction_mask_is_not_scored(self):
        def change_mask(model, inputs, output):
            output['reconstruction_mask'] = ~inputs[3]

        hook = self.models['end'].register_forward_hook(change_mask)
        try:
            with self.assertRaisesRegex(ValueError, 'changed the target set'):
                document_losses(self.models, torch.eye(4), torch.arange(1, 5), 4, np.random.default_rng(3))
        finally:
            hook.remove()

    def test_reject_wrong_conditions_and_invalid_documents(self):
        x, w = torch.eye(4), torch.arange(1, 5)
        for leaves, counts in ((x.double(), w), (x * np.nan, w), (x[:, :3], w), (x, w.float()),
                               (x, w - 1), (x, w[:-1]), (x, w[:, None])):
            with self.assertRaises(ValueError):
                document_losses(self.models, leaves, counts, 4, np.random.default_rng(2))
        for name, wrong in [('end', 'positions'), ('residual', 'end'), ('trained_last', 'residual')]:
            with self.assertRaises(ValueError):
                document_losses({**self.models, name: self.models[wrong]}, x, w, 4, np.random.default_rng(2))
        self.models['positions'].train()
        try:
            with self.assertRaises(ValueError):
                document_losses(self.models, x, w, 4, np.random.default_rng(2))
        finally:
            self.models['positions'].eval()


if __name__ == '__main__':
    unittest.main()
