"""Synthetic CPU decoder states and private-free, ragged positive documents."""

import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
runner = runpy.run_path(str(ROOT / 'artifact/evaluate_prediction.py'))


def _state(model):
    return {key: value.numpy() for key, value in model.state_dict().items()}


class EvaluatePredictionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        arch = dict(hidden=8, layers=1, heads=2, intermediate=12, block='modern',
                    position='rope', local_window=None)
        self.config = dict(dimension=4, architecture=arch, decoder_hidden=6)
        self.config_path = self.directory / 'model.json'
        self.config_path.write_text(json.dumps(self.config), encoding='utf-8')
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(29)
            self.end = runner['MaskedChunkModel'](4, arch, decoder_hidden=6).eval()
            self.last = runner['LastVisibleDecoder'](4, 8, 6).eval()
        np.savez(self.directory / 'end.npz', **_state(self.end))
        np.savez(self.directory / 'last.npz', **_state(self.last))

        # One match on each individual criterion and one matching all three.
        # Only zeta and alpha survive; discarded singletons must consume no draws.
        offsets = np.cumsum([0, 3, 1, 18, 1, 1, 1], dtype=np.int64)
        x = np.random.default_rng(42).standard_normal((offsets[-1], 4)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        self.data = dict(
            train_id=np.array(['fit0', 'fit1']), train_group=np.array(['g0', 'g1']),
            train_text_sha256=np.array(['0' * 64, '1' * 64]),
            dev_id=np.array(['zeta', 'fit0', 'alpha', 'by-g', 'by-h', 'fit1']),
            dev_group=np.array(['a', 'b', 'z', 'g0', 'c', 'g1']),
            dev_text_sha256=np.array([s * 64 for s in '234501']),
            leaves=x, counts=np.arange(1, len(x) + 1, dtype=np.int64), offsets=offsets,
            retrieval=np.array([-.375, .1, .25, -.2, .9, 0.]))

    def evaluate(self, **changes):
        np.savez(self.directory / 'documents.npz', **(self.data | changes))
        return runner['evaluate'](self.directory)

    def test_exact_screen_and_lexical_stream_keep_ragged_rows_and_margins_paired(self):
        rng = np.random.Generator(np.random.PCG64(20261216))
        scores = []
        for sl in (slice(4, 22), slice(0, 3)):  # alpha, zeta
            scores.append(runner['document_losses'](
                self.end, self.last, torch.from_numpy(self.data['leaves'][sl]),
                torch.from_numpy(self.data['counts'][sl]), rng))
        expected = runner['summarize'](np.stack(scores), np.array([18, 3]), np.array([.25, -.375]))
        expected.update(screen=dict(train_documents=2, dev_positives=6, id=2, group=2,
                                    text_sha256=2, union=4, retained=2), windows=16, hidden_targets=48)
        self.assertEqual(self.evaluate(), expected)

        order = np.array([4, 2, 1, 5, 0, 3])
        offsets = self.data['offsets']
        rows = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in order])
        shuffled = {k: self.data[k][order] for k in ('dev_id', 'dev_group', 'dev_text_sha256', 'retrieval')}
        shuffled.update(leaves=self.data['leaves'][rows], counts=self.data['counts'][rows],
                        offsets=np.cumsum(np.r_[0, np.diff(offsets)[order]]))
        self.assertEqual(self.evaluate(**shuffled), expected)

    def test_bad_rows_cannot_be_dropped_or_counted_as_independent(self):
        for name, i, replacement in (
                ('train_group', 0, ''), ('dev_text_sha256', 1, 'bad'), ('dev_id', 0, 'alpha'),
                ('dev_group', 2, 'a'), ('offsets', 1, 1), ('offsets', 2, 0),
                ('counts', 1, 0), ('retrieval', 0, np.nan), ('retrieval', 1, 1.1)):
            with self.subTest(field=name, index=i), self.assertRaises(ValueError):
                changed = self.data[name].copy()
                changed[i] = replacement
                self.evaluate(**{name: changed})
        with self.assertRaises(ValueError):
            self.evaluate(dev_group=np.full(6, 'g0'))
        with self.assertRaises(ValueError):
            self.evaluate(query_text=np.full(6, 'unexpected'))

    def test_both_states_require_exact_names_shapes_and_finite_fp32_values(self):
        for name, model in (('end', self.end), ('last', self.last)):
            path = self.directory / (name + '.npz')
            state = _state(model)
            key = 'decoder.0.weight'
            weight = state[key]
            for problem, patch in (('shape', {key: weight[:, :-1]}),
                                   ('dtype', {key: weight.astype(np.float64)}),
                                   ('nonfinite', {key: np.full_like(weight, np.inf)}),
                                   ('renamed', {'unknown': weight})):
                broken = state.copy()
                del broken[key]
                np.savez(path, **(broken | patch))
                with self.subTest(model=name, problem=problem), self.assertRaises(ValueError):
                    self.evaluate()
            np.savez(path, **state)

    def test_configuration_cannot_switch_the_arm_or_position_rule(self):
        for change in ({'readout': 'residual'},
                       {'architecture': self.config['architecture'] | {'position': 'sinusoidal'}}):
            self.config_path.write_text(json.dumps(self.config | change), encoding='utf-8')
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.evaluate()


if __name__ == '__main__':
    unittest.main()
