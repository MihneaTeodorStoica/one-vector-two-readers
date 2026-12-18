from itertools import combinations
from math import fsum, log2
from pathlib import Path
import runpy
import unittest

import numpy as np


module = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'catalog_overlap.py'))
measure = module['measure']
analyze = module['analyze']
expected_score = module['expected_score']


def lists():
    rows = np.arange(1000, dtype=np.int32)
    # The first positive is outside the initial 500, but deleting row 0
    # frees a place for it. The second positive is absent from both lists.
    data = dict(query_ids=np.array(['q', 'r']), targets=np.array([500, 1000]),
                document_ids=np.array([f'p{i:04}' for i in range(1001)]),
                excluded=np.arange(1001) == 0)
    for arm in ('fresh', 'masked'):
        order = rows.copy()
        if arm == 'masked':
            order[[500, 1]] = order[[1, 500]]
        data[arm + '_indices'] = np.stack([order, order])
        # Row 0 outranks 500. The tie at 499 must favor the larger ID.
        scores = np.zeros(1000, dtype=np.float32)
        scores[[0, 499, 500]] = [2, 1, 1]
        data[arm + '_k1'] = np.stack([scores[order], scores[order]])
        data[arm + '_bm25'] = np.zeros((2, 1000), dtype=np.float32)
    return data


class CatalogOverlapTest(unittest.TestCase):
    def test_uniform_expectation_agrees_with_every_deletion_subset(self):
        for size in (1, 6, 12):
            for rank in range(1, size+1):
                others = [i for i in range(1, size+1) if i != rank]
                for m in range(size):
                    final = [rank-sum(i < rank for i in subset) for subset in combinations(others, m)]
                    exact = fsum(1/log2(i+1) for i in final if i <= 10)/len(final)
                    self.assertAlmostEqual(expected_score(size, rank, m), exact, places=14)
        self.assertEqual(expected_score(1000, 0, 77), 0)
        self.assertAlmostEqual(expected_score(1000, 11, 1), 10/(999*log2(11)))

    def test_control_filters_before_refilling_and_respects_ties(self):
        out = analyze(measure(lists()))
        self.assertEqual(out['removed']['fresh'], dict(total=2, minimum=1, maximum=1, affected=2))
        self.assertEqual(out['covered']['half'], dict(fresh=0, masked=1))
        self.assertEqual(out['covered']['refilled'], dict(fresh=1, masked=1))
        native, k1, bm25 = (out['readers'][k] for k in ('native', 'k1', 'bm25'))
        self.assertAlmostEqual(native['full']['gap'], .5/log2(3))
        self.assertEqual(native['survivors']['gap'], .5)
        self.assertAlmostEqual(k1['half']['gap'], .5/log2(3))
        self.assertEqual(k1['survivors']['fresh'], .5)
        self.assertEqual(k1['refilled']['gap'], 0.)
        self.assertEqual(k1['refilled']['ties'], 2)
        self.assertAlmostEqual(k1['uniform']['fresh'], (.5 + 499/log2(3))/999)
        self.assertEqual(bm25['refilled']['fresh'], .5)
        self.assertEqual(bm25['survivors']['fresh'], 0.)

    def test_no_removals_and_repeated_queries(self):
        data = lists()
        data['excluded'][:] = False
        data['targets'][1] = 500
        counts = measure(data)
        self.assertEqual(counts['readers']['k1']['rows'][0][0], 2)
        for row in analyze(counts)['readers'].values():
            self.assertEqual(row['full'], row['survivors'])
            self.assertEqual(row['half'], row['refilled'])
            self.assertAlmostEqual(row['full']['gap'], row['uniform']['gap'])

    def test_no_tail_invention_and_protected_positives(self):
        data = lists()
        data['excluded'][:500] = True
        self.assertEqual(analyze(measure(data))['readers']['native']['refilled']['fresh'], .5)
        data['excluded'][501] = True
        with self.assertRaisesRegex(ValueError, 'refill'):
            measure(data)
        data['excluded'][500] = True
        with self.assertRaisesRegex(ValueError, 'positive'):
            measure(data)

    def test_changed_support_rejected(self):
        for key, idx, changed in [('fresh_k1', (0, 0), .25), ('masked_bm25', (1, 9), np.nan),
                                  ('fresh_indices', (0, 0), 2), ('masked_indices', (1, 0), -1),
                                  ('query_ids', 0, 'r'), ('document_ids', 1, 'p0000')]:
            data = lists()
            data[key][idx] = changed
            with self.subTest(key=key), self.assertRaises(ValueError):
                measure(data)

    def test_replay_rejects_mismatched_margins_and_impossible_nesting(self):
        for key in ('frequency', 'thinning', 'support', 'rank', 'population'):
            data = measure(lists())
            reader = data['readers']['k1']
            if key == 'frequency':
                reader['rows'][0][0] += 1
            elif key == 'thinning':
                reader['uniform']['fresh'][-1][-1] = 1
            elif key == 'support':
                reader['rows'][-1][1][2] = 0
            elif key == 'rank':
                reader['rows'][-1][1][3] = 3
            else:
                data['excluded'] = 0
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze(data)

    def test_same_means_do_not_excuse_changed_pairing(self):
        data = measure(lists())
        prefix = dict(schema='prefix_grid/1', queries=2, candidates=1001)
        paths = [[0]*210 for _ in range(2)]
        for j, reader in enumerate(('native', 'k1', 'bm25')):
            row = data['readers'][reader]['rows'][-1][1]
            start = (4*3 + j)*14 + 10  # Last two depths of the selected pair.
            paths[1][start:start+4] = row[4:6] + row[:2]
        prefix['rows'] = [[1, path] for path in paths]
        self.assertEqual(analyze(data, prefix)['readers']['k1']['full']['ties'], 2)
        for idx in (193, 195):  # Masked K1 ranks at both depths.
            paths[0][idx], paths[1][idx] = paths[1][idx], paths[0][idx]
        with self.assertRaisesRegex(ValueError, 'paired ranks'):
            analyze(data, prefix)
