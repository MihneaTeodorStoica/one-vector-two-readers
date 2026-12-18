"""Exercise the complete-record comparison through the actual FP32 ranking path."""

from itertools import product
from math import log2
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/reader_eligibility.py'))


class EligibilityTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.array(['q0', 'q1', 'q2', 'q3', 'q4', 'q5'])
        self.base = dict(train_document_ids=np.array(['a', 'b']), sources=np.array(list('aabbbb')),
                         positive_indices=np.tile([0, 1], 3), positive_offsets=np.arange(7))
        self.selection = dict(self.base, explicit=np.array([True, True] + [False] * 4), train_query_ids=self.ids)
        x = np.eye(2, dtype='f4')
        self.data = dict(self.base, train_queries=np.vstack((x, -x, -x)), queries=x, targets=np.array([0, 2]),
                         query_ids=np.array(['u', 'v']), document_ids=np.array(list('wxyz')))

    def test_retained_query_takes_all_positives_even_if_documents_recur(self):
        extra = dict(positive_indices=np.array([0, 1, 0, 0, 1, 0, 1]), positive_offsets=np.r_[0, 2:8])
        q, edges, offsets, sources = mod['training_subset'](dict(self.data, **extra),
                                                          dict(self.selection, **extra), self.ids)
        np.testing.assert_array_equal(q, np.eye(2))
        self.assertEqual((edges.tolist(), offsets.tolist(), sources), ([0, 1, 0], [0, 2, 3], {'a': 2}))

    def test_mask_must_identify_the_exact_training_axis(self):
        for change in (dict(train_query_ids=self.ids[::-1]), dict(positive_indices=np.tile([1, 0], 3)),
                       dict(sources=self.base['sources'][::-1]), dict(explicit=np.ones(6, dtype='i8')),
                       dict(explicit=np.zeros(6, dtype=bool))):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                mod['training_subset'](self.data, dict(self.selection, **change), self.ids)

    def test_dropping_four_reversed_queries_reverses_the_gap(self):
        docs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype='f4')
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            np.savez(path / 'axes.npz', **self.data)
            for k in mod['ROOTS']:
                np.save(path / f'train-{k}.npy', self.data['queries'])
                np.save(path / f'dev-{k}.npy', -docs if k == 'positions' else docs)
            before = {}

            def keep(label, root, method, _docs, _dev, _map, ranks):
                if label == 'screened':
                    before[root, method] = ranks

            a = mod['evaluate'](path, self.selection, self.ids, draws=20, observe=keep)
            raw = np.column_stack([before[cell] for cell in mod['CELLS']])
            b = mod['evaluate'](path, self.selection, self.ids, draws=20, baseline=raw)
        self.assertEqual(a, b)
        for method in mod['METHODS']:
            gap = a['effects'][f'explicit/{method}:positions-end']
            self.assertAlmostEqual(gap['delta_ndcg10'], 1/log2(5) - 1)
            self.assertEqual(gap['losses'], 2)
            self.assertAlmostEqual(a['effects'][f'change/{method}:positions-end']['delta_ndcg10'],
                                   2 * gap['delta_ndcg10'])
        self.assertEqual(a['band']['half_width'], 0.)

    def test_change_band_resamples_the_two_screens_together(self):
        # Equal marginal counts in each screen; the paired change switches
        # between +2 and -2. Independent resampling would shrink this band.
        paths = [[0] * 20 for _ in range(2)]
        for i, j in product(range(2), range(2)):
            root = 'end' if i == j else 'positions'
            paths[i][10 * j + mod['INDEX'][root, 'ridge']] = 1
        report = mod['replay']([[1, x] for x in paths], draws=500)
        self.assertEqual(report['effects']['change/ridge:positions-end'],
                         dict(delta_ndcg10=0., wins=1, losses=1, ties=0))
        self.assertEqual(report['band']['half_width'], 2.)
        # The earlier grid must share whole query paths, not just totals.
        with self.assertRaisesRegex(ValueError, 'original paired-reader paths'):
            mod['compare_with_original'](dict(rows=[[1, x] for x in paths]), {'rows': [[2, [0] * 35]]})


if __name__ == '__main__':
    unittest.main()
