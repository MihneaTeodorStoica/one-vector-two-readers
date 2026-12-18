"""Tiny constructed TRAIN pools; no campaign data, checkpoints or inference service."""

import json
from pathlib import Path
import runpy
import unittest

import torch
from torch.nn import functional as F


pair = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'end_pair.py'))


def pool():
    basis = torch.eye(5)
    rows = [dict(leaves=basis[indices], counts=torch.arange(1, len(indices) + 1))
            for indices in ([0, 1, 2], [3], [4, 1])]
    return rows, basis[[3, 0, 4, 1]], torch.tensor([1, 0, 2, 0])


class EndPairTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_only_composer_transfers_and_heads_are_fresh(self):
        rows, _, _ = pool()
        batch = pair['collate']([rows[0], rows[2]], 'cpu')
        with torch.random.fork_rng(devices=[]):
            models, _, _ = pair['_initialize_pair'](batch, 5, seed=7, steps=2)
            torch.default_generator.manual_seed(7)
            initial = pair['MaskedChunkModel'](5, pair['_ARCH'], decoder_hidden=32)
            torch.default_generator.manual_seed(8)
            query, document = (pair['Projection'](5, 32) for _ in range(2))
        fresh, masked = models['fresh'], models['masked']
        for arm in (fresh, masked):
            self.assertEqual(arm[0].state_dict().keys(), initial.composer.state_dict().keys())
            for actual, expected in zip(arm[1:], (document, query), strict=True):
                for name, value in expected.state_dict().items():
                    self.assertTrue(torch.equal(actual.state_dict()[name], value))
        for name, value in initial.composer.state_dict().items():
            self.assertTrue(torch.equal(fresh[0].state_dict()[name], value))
        self.assertFalse(torch.equal(fresh[0](*batch), masked[0](*batch)))
        for a, b in zip(fresh, masked, strict=True):
            for p, q in zip(a.parameters(), b.parameters(), strict=True):
                self.assertNotEqual(p.data_ptr(), q.data_ptr())

    def test_fresh_fit_independent_of_mask_dose_and_uses_whole_catalog(self):
        rows, queries, targets = pool()
        before = torch.get_rng_state()
        first, report = pair['fit_pair'](rows, queries, targets, seed=11,
                                         pretrain_steps=1, retrieval_steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(91)
            second, other = pair['fit_pair'](rows, queries, targets, seed=11,
                                             pretrain_steps=3, retrieval_steps=2)
        self.assertEqual(report['pretraining']['cosine_distance'],
                         other['pretraining']['cosine_distance'][:1])
        json.dumps(report, allow_nan=False)
        for a, b in zip(first['fresh'], second['fresh'], strict=True):
            for name, value in a.state_dict().items():
                self.assertTrue(torch.equal(value, b.state_dict()[name]))
        losses = report['retrieval']['relevance_loss']
        self.assertEqual(losses['fresh'], other['retrieval']['relevance_loss']['fresh'])
        self.assertNotEqual(losses['masked'], other['retrieval']['relevance_loss']['masked'])
        self.assertEqual(report['pretraining']['masked_leaf_exposures'], 2)
        self.assertEqual(report['retrieval']['negative_pairs_per_arm'], 16)
        catalog = pair['collate'](rows, 'cpu')
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.default_generator.manual_seed(11)
            initial = pair['MaskedChunkModel'](5, pair['_ARCH'], decoder_hidden=32)
            # Both residual projections start at identity. The singleton is a
            # positive once, a negative three times; duplicate targets are valid.
            logits = queries @ F.normalize(initial.compose(*catalog), dim=-1).T
            expected = F.cross_entropy(logits / report['retrieval']['temperature'], targets)
            self.assertAlmostEqual(losses['fresh'][0], expected.item(), places=5)
            for composer, document, query in first.values():
                self.assertFalse(any(m.training for m in (composer, document, query)))
                scores = query(queries) @ document(composer(*catalog)).T
                self.assertEqual(scores.shape, (4, 3))
                self.assertTrue(torch.isfinite(scores).all())
                self.assertFalse(torch.equal(scores, logits))

    def test_hidden_leaf_is_a_detached_target_not_an_input(self):
        rows, _, _ = pool()
        batch = pair['collate']([rows[0], rows[2]], 'cpu')
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            model = pair['MaskedChunkModel'](5, pair['_ARCH'], decoder_hidden=32)
        hidden = torch.tensor([[False, True, False], [True, False, False]])
        with torch.no_grad():
            directions = model(*batch, hidden)['predictions'][hidden]
        for sign in (-1, 1):
            leaves = batch[0].clone()
            leaves[hidden] = sign * directions
            with torch.no_grad():
                loss = pair['_masked_loss'](model, (leaves, *batch[1:]), hidden)
            self.assertAlmostEqual(loss.item(), 1 - sign, places=5)
        # Aligned/antipodal targets above are stationary even without detach.
        # Check gradients at the independent, nonstationary original targets.
        leaves = batch[0].requires_grad_()
        loss = pair['_masked_loss'](model, batch, hidden)
        gradient, = torch.autograd.grad(loss, leaves)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertEqual(gradient[hidden].count_nonzero().item(), 0)
        self.assertGreater(gradient[batch[2] & ~hidden].count_nonzero().item(), 0)

    def test_nonfinite_loss_fails_and_restores_cpu_rng(self):
        rows, queries, targets = pool()
        queries[0, 0] = torch.nan
        before = torch.get_rng_state()
        with self.assertRaises(FloatingPointError):
            pair['fit_pair'](rows, queries, targets, seed=31, pretrain_steps=1, retrieval_steps=1)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
