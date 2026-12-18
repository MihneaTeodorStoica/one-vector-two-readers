"""Synthetic frozen exports and anonymous joint paths only."""

import json
from math import log2
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/mechanism_readers.py'))


class MechanismReadersTest(unittest.TestCase):
    def test_tied_scores_and_tail_bins_survive_replay(self):
        # All end scores tie. IDs descend, so index 0 is last. Moving the
        # largest ID below the tie improves every other target by one place.
        ranks = np.array([1, 10, 10, 100, 101, 1000, 1001, 1002])
        train = np.array([[1.], [-1.], [1.], [-1.]], dtype='f4')
        docs = np.ones((1002, 1), dtype='f4')
        seen = {}

        def observe(root, method, documents, dev, matrix, values):
            seen[root, method] = values.tolist()

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            np.savez(base/'axes.npz', train_document_ids=np.array(list('abcd')),
                     document_ids=np.array([f'd{i:04}' for i in range(len(docs))]),
                     query_ids=np.array(list('abcdefgh')), sources=np.array(list('aabb')),
                     train_queries=train, queries=np.ones((len(ranks), 1), dtype='f4'),
                     positive_indices=np.arange(4), positive_offsets=np.arange(5), targets=len(docs)-ranks)
            for root in mod['ROOTS']:
                docs[-1] = -1 if root == 'positions' else 1
                np.save(base/f'train-{root}.npy', train)
                np.save(base/f'dev-{root}.npy', docs)
            result = mod['evaluate'](base, 'a', observe=observe, draws=64)

        self.assertEqual(seen['end', 'identity'], ranks.tolist())
        self.assertEqual(seen['positions', 'identity'], [1002, 9, 9, 99, 100, 999, 1000, 1001])
        self.assertEqual(seen['positions', 'within_source/ridge'][0], 1)
        end = result['metrics']['end']['identity']
        self.assertAlmostEqual(end['RR@100'], (1 + 2/10 + 1/100)/8)
        self.assertEqual([end[f'R@{k}'] for k in (10, 100, 1000)], [3/8, 4/8, 6/8])
        # The rank-1001 target enters at 1000, but the rank-1 target drops to 1002.
        self.assertEqual(result['metrics']['positions']['identity']['R@1000'], 6/8)
        self.assertAlmostEqual(result['metrics']['positions']['identity']['RR@100'],
                               (2/9 + 1/99 + 1/100)/8)
        pair = result['paired']['identity:positions-end']
        self.assertEqual([pair[k] for k in ('wins', 'ties', 'losses')], [2, 5, 1])
        self.assertAlmostEqual(pair['delta_ndcg10'], (2*(1/log2(10) - 1/log2(11)) - 1)/8)
        rows = json.loads(json.dumps(result, allow_nan=False))['rows']
        self.assertEqual([path[0] for _, path in rows], [0, 0, 1, 10, 100, 101, 101])
        for key, value in mod['replay'](rows, draws=64).items():
            self.assertEqual(value, result[key])

    def test_each_method_compares_the_named_roots_in_signed_order(self):
        path = [rank for rank in range(1, 6) for _ in range(7)]
        report = mod['replay']([[3, path]], draws=8)
        changes = {'positions-end': (5, 3), 'residual-end': (4, 3), 'end-fresh': (3, 2),
                   'positions-fresh': (5, 2), 'end-weighted': (3, 1), 'positions-weighted': (5, 1),
                   'residual-weighted': (4, 1)}
        for method in mod['MAPS']:
            for name, (left, right) in changes.items():
                pair = report['paired'][f'{method}:{name}']
                self.assertAlmostEqual(pair['delta_ndcg10'], 1/log2(left+1) - 1/log2(right+1))
                self.assertEqual(pair['losses'], 3)
        self.assertAlmostEqual(report['band']['half_width'], 0.)

    def test_shared_band_across_methods_and_full_path_groups(self):
        # Only residual/identity and positions/paired-ridge have any top-ten
        # hits, on disjoint queries. The last two paths coincide after clipping.
        rows = []
        for count, residual, positions in [(4, 0, 2), (3, 1, 0), (7, 11, 11), (2, 100, 11)]:
            path = [11] * 35
            path[21], path[30] = residual, positions
            rows.append([count, path])
        report = mod['replay'](rows[::-1], draws=257)
        weights = np.random.Generator(np.random.PCG64(20261217)).multinomial(
            16, np.array([4, 3, 7, 2])/16, size=257)
        maxima = np.maximum(abs(weights[:, 0]-4)/log2(3), abs(weights[:, 1]-3))/16
        self.assertEqual(report['band']['contrasts'], 49)
        self.assertAlmostEqual(report['band']['half_width'], np.quantile(maxima, .95))
        self.assertAlmostEqual(report['paired']['paired/ridge:positions-end']['delta_ndcg10'], 1/log2(3)/4)
        self.assertEqual(report['paired']['identity:residual-weighted']['wins'], 3)

    def test_invalid_frequencies_and_paths(self):
        path = [0] * 35
        bad = [[], [[1]], [[1, None]], [[1, path[:-1]]], [[1, path + [0]]],
               [[2**63 - 1, path], [1, path]]]
        bad.extend([[count, path]] for count in (True, 1., 0, -1))
        bad.extend([[1, [rank, *path[1:]]]] for rank in (False, 1., -1, 102))
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                mod['replay'](rows, draws=8)


if __name__ == '__main__':
    unittest.main()
