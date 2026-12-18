from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/evaluate_grid.py'))


class FrozenGridTest(unittest.TestCase):
    def test_tail_codes_preserve_reciprocal_rank_and_support(self):
        fresh = np.array([1, 10, 11, 100, 101, 1000, 1001])
        masked = np.array([1, 11, 10, 101, 100, 1001, 1002])
        roots = {r: {k: masked if r == 'masked' else fresh for k in mod['MAPS']} for r in mod['ROOTS']}
        result = mod['summarize'](roots, draws=32)
        self.assertEqual(result['marginal']['fresh']['identity'],
                         [[0, 1], [1, 1], [10, 1], [11, 1], [100, 1], [101, 2]])
        pair = result['paired']['identity:masked-fresh']['analysis']
        self.assertEqual(pair['ndcg10_outcomes'], dict(wins=1, losses=1, ties=5))
        self.assertAlmostEqual(pair['delta']['recall'], -1/7)
        self.assertAlmostEqual(result['metrics']['masked']['identity']['RR@100'], (1+1/11+1/10+1/100)/7)

    def test_fitting_and_screening_are_separate(self):
        x = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], dtype='f4')
        y = x[:, ::-1]
        axes = dict(train_document_ids=np.array(list('abcd')), document_ids=np.array(list('efgh')),
                    query_ids=np.array(list('ijkl')), sources=np.array(list('aabb')),
                    train_queries=y, queries=y, positive_indices=np.arange(4), positive_offsets=np.arange(5),
                    targets=np.arange(4))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            np.savez(base/'axes.npz', **axes)
            for root in mod['ROOTS']:
                for split in ('train', 'dev'):
                    np.save(base/f'{split}-{root}.npy', y if root == 'masked' else x)
            report = mod['evaluate'](base, 'a')
            self.assertEqual(report['fits']['fresh']['excluding_target_queries'], 2)
            self.assertEqual(report['paired']['identity:masked-fresh']['analysis']['ndcg10_outcomes']['wins'], 4)
            self.assertEqual(report['paired']['paired/ridge:masked-fresh']['analysis']['ndcg10_outcomes']['ties'], 4)
            self.assertEqual(report['metrics']['fresh']['excluding_target/orthogonal']['nDCG@10'], 1.)
            axes['document_ids'][2] = 'a'
            np.savez(base/'axes.npz', **axes)
            with self.assertRaisesRegex(ValueError, 'overlap'):
                mod['evaluate'](base, 'a')


if __name__ == '__main__':
    unittest.main()
