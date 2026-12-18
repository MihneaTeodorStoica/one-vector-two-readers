"""Synthetic first-stage orders and fixed readers, without campaign data."""

from io import BytesIO
import json
from math import log2
from pathlib import Path
import runpy
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / 'artifact'
builder = runpy.run_path(str(ROOT / 'evaluate_shortlists.py'))
from reader_replay import frontier, prefix


def example():
    data = {'document_ids': np.array(['private-z', *(f'private-{i}' for i in range(1, 1001))]),
            'query_ids': np.array(['private-q1', 'private-q2']), 'targets': np.array([0, 1000]),
            'negative_indices': np.array([0, 1]), 'negative_offsets': np.array([0, 2, 2])}
    for arm in ('fresh', 'masked'):
        for step in ('1', '1000', '5000', '9000', 'selected'):
            if arm == 'masked' and step == 'selected':
                continue
            name = f'{arm}_{step}'
            rows = np.tile(np.arange(1000), (2, 1))
            if name == 'fresh_selected':
                rows[0, :2] = [1, 0]
            if name == 'masked_9000':
                rows[1, -1] = 1000
            # Gold 0 wins the lexical tie against 1 but loses to the 11th candidate.
            k1 = np.zeros(rows.shape, dtype=np.float32)
            k1[0, rows[0] < 2] = 5
            k1[0, rows[0] == 10] = 6
            k1[1, rows[1] == 1000] = 7
            data[name + '_indices'] = rows
            data[name + '_k1'] = k1
            data[name + '_bm25'] = -rows.astype(np.float32)
    return data


class ShortlistTest(unittest.TestCase):
    def test_selected_support_competition_and_label_frontiers(self):
        archive = BytesIO()
        np.savez(archive, **example())
        archive.seek(0)
        result = builder['evaluate_npz'](archive)
        self.assertNotIn('private-', json.dumps(result))
        self.assertEqual(result['conflicts'], 1)
        cells = prefix(result['prefix'], draws=7)['cells']
        self.assertEqual(cells['selected/k1/10']['base']['ndcg10'], .5)
        self.assertAlmostEqual(cells['selected/k1/20']['base']['ndcg10'], .5 / log2(3))
        self.assertEqual(cells['selected/k1/500']['delta']['recall'], 0.)
        self.assertEqual(cells['selected/k1/1000']['strata']['challenger_only'],
                         {'n': 1, 'ndcg10_contribution': .5, 'recall_contribution': .5})
        self.assertEqual(cells['selected/bm25/1000']['delta'], {'ndcg10': 0., 'recall': .5})
        self.assertEqual(cells['5000/k1/1000']['challenger']['recall'], .5)
        self.assertEqual(cells['9000/native/1000']['delta']['ndcg10'], 0.)
        tables = result['label_tables']
        # Gold 0 still contributes at ranks 2 and 1; negative 1 is not promotable.
        self.assertIn([1, 2, 1, [[i, i] for i in range(3, 11)]], tables['native'])
        for reader in ('native', 'k1', 'bm25'):
            bounds = frontier(tables[reader], result['budget'])['pairs']['bounds']
            self.assertEqual(len(bounds), 21)
            self.assertAlmostEqual(bounds[0][0], cells[f'selected/{reader}/1000']['delta']['ndcg10'])

    def test_one_ulp_disagreement_on_a_shared_candidate(self):
        for reader in ('k1', 'bm25'):
            data = example()
            scores = data['fresh_selected_' + reader]
            scores[0, 10] = np.nextafter(scores[0, 10], np.float32(np.inf))
            with self.subTest(reader=reader), self.assertRaisesRegex(ValueError, 'disagree'):
                builder['evaluate'](data)

    def test_malformed_axes_lists_and_scores_are_rejected(self):
        data = example()
        duplicate = data['fresh_1_indices'].copy()
        duplicate[0, -1] = 998
        nonfinite = data['masked_9000_k1'].copy()
        nonfinite[1, -1] = np.nan  # A non-repeated candidate at the very end.
        for key, value in [('query_ids', np.array(['q', 'q'])),
                           ('document_ids', np.repeat('x', 1001)),
                           ('targets', np.array([0, 1001])),
                           ('negative_offsets', np.array([0, 3, 2])),
                           ('negative_indices', np.array([1, 1])),
                           ('fresh_1_indices', duplicate), ('masked_9000_k1', nonfinite),
                           ('masked_1_k1', data['masked_1_k1'][:, :-1]),
                           ('fresh_5000_bm25', data['fresh_5000_bm25'].astype(np.float64))]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                builder['evaluate'](data | {key: value})
        del data['masked_1000_indices']
        with self.assertRaises(ValueError):
            builder['evaluate'](data)


if __name__ == '__main__':
    unittest.main()
