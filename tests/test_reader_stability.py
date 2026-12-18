from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/reader_stability.py'))


class StabilityTest(unittest.TestCase):
    def test_equal_query_weight_not_equal_link_weight(self):
        x = np.eye(2)
        gram, cross, mx, my = mod['moments'](x, x, np.array([0, 0, 1]), np.array([0, 1, 3]))
        np.testing.assert_allclose(gram, np.diag([.75, .25]))
        np.testing.assert_allclose(cross, [[.5, .25], [0, .25]])
        np.testing.assert_allclose(mx, [.75, .25])
        np.testing.assert_allclose(my, [.5, .5])
        with self.assertRaisesRegex(ValueError, 'repeated positive'):
            mod['moments'](x, x, np.array([0, 0, 0]), np.array([0, 1, 3]))

    def test_flip_distinguishes_weak_from_exactly_null(self):
        for last in (0., 1e-8):
            with self.subTest(last=last):
                maps, info = mod['variants'](np.diag([.8, .2]), np.diag([.6, last]))
                np.testing.assert_allclose(maps['flip'], np.diag([1., -1.]))
                np.testing.assert_allclose(maps['ridge_1'], np.diag([.6/1.3, last/.7]))
                self.assertEqual(info['cross_rank'], 1 if not last else 2)
                self.assertAlmostEqual(info['flip_objective_cost'], 4*last, places=14)

    def test_interaction_uses_the_same_query_in_every_condition(self):
        a, b = [0]*30, [0]*30
        # Query A contributes +1 to both gaps; B contributes -1 to both.
        for k in (0, 3):
            a[20+k] = b[10+k] = 1
        a[0], b[0] = 11, 0
        result = mod['summarize']([[1, a], [1, b]], 2, draws=128)
        self.assertEqual(result['contrasts']['original/ridge_1-polar']['ci95'], [0., 0.])
        self.assertEqual(result['contrasts']['original/polar']['ci95'], [-1., 1.])
        self.assertEqual(result['scores']['weighted/original/polar'], dict(ndcg10=0., recall1000=.5))
        with self.assertRaisesRegex(ValueError, 'cover'):
            mod['summarize']([[1, a]], 2, draws=2)
        with self.assertRaisesRegex(ValueError, 'rank-path'):
            mod['summarize']([[1, [12]+a[1:]]], 1, draws=2)

    def test_centering_uses_train_not_dev_and_preserves_a_known_hit(self):
        x = np.array([[1., 0.], [0., 1.], [0., -1.]], dtype='f4')
        dev = np.array([[0., -1.], [-1., 0.]], dtype='f4')
        axes = dict(train_document_ids=np.array(list('abc')), document_ids=np.array(list('de')),
                    query_ids=np.array(['q']), sources=np.array(list('abc')), train_queries=x,
                    queries=dev[:1], positive_indices=np.arange(3), positive_offsets=np.arange(4),
                    targets=np.array([0]))
        def observe(root, origin, method, docs, ids, queries, targets, op, ranks):
            if origin == 'centered' and method == 'polar':
                np.testing.assert_allclose(queries[0], [-1/3, -1])
                np.testing.assert_allclose(docs[1], [-4/3, 0])
                self.assertEqual(ranks.tolist(), [1])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            np.savez(base/'axes.npz', **axes)
            for k in mod['ROOTS']:
                np.save(base/f'train-{k}.npy', x)
                np.save(base/f'dev-{k}.npy', dev)
            summary = mod['evaluate'](base, observe=observe, draws=16)
        self.assertAlmostEqual(summary['fits']['masked']['documents']['variance'], 8/9)
        self.assertEqual(summary['analysis']['scores']['fresh/centered/polar']['ndcg10'], 1.)
        self.assertEqual(summary['analysis']['common_half_width'], 0.)


if __name__ == '__main__':
    unittest.main()
