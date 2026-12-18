"""Constructed fixed vectors only. No corpus, weights or case texts."""

import json
from math import log2
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'run_citations.py'
api = runpy.run_path(str(SCRIPT))
example, evaluate = api['example'], api['evaluate']


class DatedScoring(unittest.TestCase):
    def test_dates_exclusions_ties_and_segment_maximum(self):
        seen = []
        def observe(i, active, gold, scores, ranks, metrics, row):
            np.testing.assert_array_equal(active, np.arange(1002))
            self.assertEqual(list(ranks['k2'][:4]), [1, 1001, 1000, 999])
            self.assertEqual(scores['k2'][1], 1.)  # second state would overflow an FP16 norm
            self.assertAlmostEqual(scores['k2'][1001], .6)
            self.assertEqual(len(set(ranks['k2'])), 1000)
            self.assertNotIn(0, ranks['fresh_k1'])
            self.assertEqual(ranks['k1'][0], 0)
            seen.append(row['hits']['k2'])
        result = evaluate(*example(), draws=31, observe=observe)
        self.assertEqual(seen, [[], [1], [2], [2]])
        self.assertEqual(result['transfer']['eligible_pairs'], 4008)
        self.assertEqual(result['k2_metrics']['R@1000'], .625)
        self.assertEqual(result['k2_metrics']['RR@100'], .5)

    def test_unequal_families_joint_change_and_non_citing_sibling(self):
        points = {}
        def omit(key, target, groups, kept, value):
            points[key, target] = groups, kept, value
        result = evaluate(*example(), draws=47, omit=omit)['precedents']
        self.assertEqual((result['families'], result['targets'], result['shared_queries']), (3, 3, 3))
        self.assertEqual(points['native', 'p0000'], ({'A', 'B'}, 1, 0))
        self.assertEqual(points['storage', 'p1001'], ({'B', 'C'}, 2, 0))
        weight = 1 / log2(3)
        native = 1 / (1 + weight) / 4
        reranked = (1 - 1 / (1 + weight) + weight) / 4
        for key, expected in [('native', native), ('reranked', reranked), ('change', reranked - native), ('storage', -native)]:
            self.assertAlmostEqual(result['contrasts'][key]['mean'], expected)
        self.assertNotIn('family_ci95', result['contrasts']['storage'])

    def test_all_families_cite_the_same_target(self):
        inputs = example()
        for query in inputs[1]:
            query.update(positive_ids=['p0000'], positive_grades={'p0000': 1})
        data = evaluate(*inputs, draws=10)['precedents']
        self.assertEqual(data['empty'], 1)
        self.assertIsNone(data['contrasts']['native']['after'])
        self.assertIsNone(data['contrasts']['native']['minimum_families'])
        self.assertEqual(data['contrasts']['storage']['mean'], -1.)
        for q in inputs[1]:
            q['group'] = 'one'
        with self.assertRaises(ValueError):
            evaluate(*inputs, draws=5)

    def test_all_positives_must_be_scored_and_binary(self):
        for patch in [dict(positive_ids=[bad]) for bad in ('case-0', 'source', 'excluded', 'same-day', 'later', 'absent')] + [
                dict(positive_ids='p0000'), dict(positive_ids=[]), dict(positive_ids=['p0000', 'p0000']),
                dict(excluded_ids='excluded'), dict(source_document_id=''), dict(positive_grades=None),
                dict(positive_grades={'p0000': True}), dict(positive_grades={'p0000': 2}), dict(positive_grades={'p0001': 1})]:
            inputs = example()
            inputs[1][0].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                evaluate(*inputs, draws=3)

    def test_invalid_states_offsets_and_projections(self):
        docs, queries, profiles, states, offsets = example()
        for bad in [offsets[1:], offsets.astype('i4'), offsets[:, None], offsets + 1, offsets - 1,
                    np.arange(len(offsets), dtype='i8'), np.r_[0, 0, offsets[2:]], np.r_[0, 3, offsets[2:]]]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                evaluate(docs, queries, profiles, states, bad, draws=3)
        for bad in [states[:-1], states[:, :1], states.astype('f4'), states.ravel()]:
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                evaluate(docs, queries, profiles, bad, offsets, draws=3)
        for value in (0, np.inf, np.nan):
            bad = states.copy()
            bad[2] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate(docs, queries, profiles, bad, offsets, draws=3)
        profiles['k1'] = profiles['k1'][0], np.zeros_like(profiles['k1'][1])
        with self.assertRaises(ValueError):
            evaluate(docs, queries, profiles, states, offsets, draws=3)

    def test_normalize_each_segment_and_preserve_negative_maxima(self):
        inputs = example()
        states = inputs[3]
        states[1:3] = [(-3, 4), (-2, 0)]
        scores = []
        def see(i, active, gold, values, *rest):
            scores.append(values['k2'][1])
        result = evaluate(*inputs, draws=31, observe=see)
        np.testing.assert_allclose(scores, [-.6] * 4)
        self.assertEqual(result['k2_metrics']['R@1000'], .375)

    def test_example_and_array_cli_agree_without_identifiers(self):
        def run(*args):
            out = subprocess.check_output([sys.executable, '-IB', str(SCRIPT), *args], timeout=20)
            for private in (b'case-0', b'p0001', b'p1001', b'2001-02', b'positive_ids'):
                self.assertNotIn(private, out)
            return json.loads(out)
        sample = run('--example')
        with TemporaryDirectory() as name:
            root = Path(name)
            docs, queries, profiles, states, offsets = example()
            for role, rows in [('documents', docs), ('queries', queries)]:
                (root / f'{role}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            for key, (d, q) in profiles.items():
                np.save(root / f'{key}-documents.npy', d)
                np.save(root / f'{key}-queries.npy', q)
            np.save(root / 'k2-documents.npy', states)
            np.save(root / 'k2-offsets.npy', offsets)
            supplied = run('--directory', name)
        self.assertTrue(sample.pop('constructed'))
        self.assertFalse(supplied.pop('constructed'))
        self.assertEqual(supplied, sample)
        self.assertEqual(sample['precedents']['draws'], 50_000)
        self.assertAlmostEqual(sample['precedents']['contrasts']['storage']['mean'], -1 / (1 + 1/log2(3)) / 4)


if __name__ == '__main__':
    unittest.main()
