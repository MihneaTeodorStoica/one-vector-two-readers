"""The small example must keep evaluation labels out of both training and masking."""

import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import torch

controls = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/run_controls.py'))


class ControlExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays, cls.meta, cls.target = controls['example']()

    def test_judgments_do_not_reach_prediction_or_training(self):
        other = dict(self.arrays, dev_targets=np.roll(self.arrays['dev_targets'], 1))
        rng = torch.get_rng_state()
        left, right = (controls['experiment'](a, self.meta, self.target, draws=15) for a in (self.arrays, other))
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(left['training'], right['training'])
        self.assertEqual(left['assignment'], right['assignment'])
        self.assertNotEqual(left['readers']['metrics']['weighted']['identity'],
                            right['readers']['metrics']['weighted']['identity'])
        self.assertEqual(left['training']['hidden_presentations_per_fit'], 6 * 4 * 5 + 2 * 4 * 20)
        stats = left['assignment']['statistics']
        self.assertEqual(stats['long16']['documents'], stats['long64_minus_long16']['documents'])
        self.assertNotIn('dev-d0', json.dumps(left, allow_nan=False))

    def test_cross_split_match_invalidates_both_tasks(self):
        meta = {k: v.copy() for k, v in self.meta.items()}
        meta['dev_text_sha256'][3] = meta['train_text_sha256'][0]
        with self.assertRaisesRegex(ValueError, 'cross-split'):
            controls['experiment'](self.arrays, meta, self.target, draws=2)
        with self.assertRaisesRegex(ValueError, 'document order'):
            controls['experiment'](self.arrays, dict(self.meta, dev_id=self.meta['dev_id'][::-1]), self.target)
        with self.assertRaisesRegex(ValueError, 'other sources'):
            controls['experiment'](self.arrays, self.meta, 'not-present')

    def test_authorized_frozen_weights_reproduce_both_readers(self):
        train, _ = controls['run_pair'].collection(self.arrays)
        dim = train['queries'].shape[1]
        with tempfile.TemporaryDirectory() as work:
            d = Path(work)
            features, screen = d/'features.npz', d/'screen.npz'
            np.savez(features, **self.arrays)
            np.savez(screen, **self.meta, features_sha256=hashlib.sha256(features.read_bytes()).hexdigest())
            arrays, metadata, _ = controls['supplied'](features, screen)
            models, fresh, _ = controls['fit'](train['rows'], dim)
            spec = dict(dimension=dim, architecture=models['end'].architecture,
                        decoder_hidden=models['end'].decoder_hidden)
            (d/'model.json').write_text(json.dumps(spec))
            for k, model in dict(models, fresh=fresh).items():
                file = 'last' if k == 'trained_last' else k
                np.savez(d/f'{file}.npz', **{n: v.numpy() for n, v in model.state_dict().items()})
            new = controls['experiment'](arrays, metadata, self.target, draws=17)
            replay = controls['experiment'](arrays, metadata, self.target, weights=d, draws=17)
            self.assertNotIn('training_loss', replay['training'])
            self.assertEqual(new['assignment'], replay['assignment'])
            self.assertEqual(new['readers'], replay['readers'])
            np.savez(features, **dict(self.arrays, dev_targets=np.roll(self.arrays['dev_targets'], 1)))
            with self.assertRaisesRegex(ValueError, 'this feature archive'):
                controls['supplied'](features, screen)


if __name__ == '__main__':
    unittest.main()
