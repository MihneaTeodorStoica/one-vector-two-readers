import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact/frozen_reader.py'
spec = importlib.util.spec_from_file_location('frozen_reader', SCRIPT)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


class FrozenReaderTest(unittest.TestCase):
    def setUp(self):
        self.docs = np.array([[1., 0.], [0., 1.], [0., -1.], [-1., 0.]])
        self.m = np.array([[0., -1.], [-1., 0.]])
        self.q = self.docs @ self.m
        self.ids = np.array(['b', 'a', 'd', 'c'])
        self.sources = np.array(['a', 'a', 'b', 'b'])
        self.axis = np.arange(4)

    def fit(self, idx, ptr):
        return reader.fit(self.docs, self.q, np.asarray(idx), np.asarray(ptr), self.sources, 'b')

    def test_reflection_and_held_source(self):
        maps, audit = self.fit(self.axis, np.arange(5))
        for variant in ('paired', 'excluding_target'):
            np.testing.assert_allclose(maps[variant+'/orthogonal'], self.m, atol=1e-14)
            np.testing.assert_allclose(maps[variant+'/ridge'], self.m / 2, atol=1e-14)
        self.assertEqual(audit['shuffled_shared_positive'], 0)
        self.assertEqual(audit['excluding_target_queries'], 2)
        original = maps['excluding_target/ridge']
        self.q[2:] *= -1
        altered, _ = self.fit(self.axis, np.arange(5))
        np.testing.assert_array_equal(altered['excluding_target/ridge'], original)
        self.assertFalse(np.allclose(altered['paired/ridge'], maps['paired/ridge']))

    def test_weight_is_per_query_not_per_edge_or_normalized_mean(self):
        groups = [[0, 1, 2], [1], [1, 3], [0, 3]]
        maps, _ = self.fit(sum(groups, []), np.cumsum([0]+list(map(len, groups))))
        x, y = [], []
        for q, group in zip(self.q, groups, strict=True):
            for i in group:
                x.append(self.docs[i] / np.sqrt(4*len(group)))
                y.append(q / np.sqrt(4*len(group)))
        expected = np.linalg.lstsq(np.vstack([x, np.eye(2)/np.sqrt(2)]),
                                   np.vstack([y, np.zeros((2, 2))]), rcond=None)[0]
        np.testing.assert_allclose(maps['paired/ridge'], expected, atol=1e-14)

    def test_score_normalization_and_ties_across_blocks(self):
        d = np.tile([[1., 0.]], (4097, 1))
        d[0] = [2., 0.2]
        ids = np.array([f'{i:05d}' for i in range(len(d))])
        q = np.tile([[1., 0.]], (3, 1))
        np.testing.assert_array_equal(reader.ranks(d, ids, q, np.array([0, 1, 4096])), [4097, 4096, 1])
        got = reader.ranks(self.docs, self.ids, self.q, self.axis, self.m)
        np.testing.assert_array_equal(got, [1, 1, 1, 1])
        self.assertEqual(reader.histogram([1, 3, 4], [4, 1, 1], 2), [[2, 0, 1], [1, 1, 0]])

    def test_invalid_links_and_undefined_vectors(self):
        for i, p in [([0, 0, 1, 2, 3], [0, 2, 3, 4, 5]), ([0, 1, 2, 3], [0, 1, 1, 2, 4]),
                     ([0, 1, 2, -1], [0, 1, 2, 3, 4])]:
            with self.assertRaises(ValueError):
                self.fit(i, p)
        for value in (0., np.nan, np.inf):
            with self.assertRaises(ValueError):
                reader.directions(np.array([[value, 0.]]))
        with self.assertRaises(ValueError):
            reader.ranks(self.docs, np.array(['a', 'b', 'c', 'a']), self.q, self.axis)

    def test_array_only_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, test = (Path(tmp)/name for name in ('train.npz', 'test.npz'))
            np.savez(train, documents=self.docs, queries=self.q, positive_indices=self.axis,
                     positive_offsets=np.arange(5), sources=self.sources)
            np.savez(test, documents=self.docs, document_ids=self.ids, queries=self.q, targets=self.axis)
            report = json.loads(subprocess.check_output([sys.executable, '-IB', SCRIPT, train, test,
                                                          '--target-source', 'b']))
            self.assertEqual(report['metrics']['paired/ridge']['nDCG@10'], 1.)
            self.assertLess(report['metrics']['identity']['nDCG@10'], 1.)
            self.assertEqual(report['paired_ranks']['rows'], [[4, 1, 1]])
