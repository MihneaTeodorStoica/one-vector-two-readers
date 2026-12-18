import itertools
import json
from math import log2
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest


TOOL = Path(__file__).resolve().parents[1] / 'artifact/judgment_sensitivity.py'
label_bounds = runpy.run_path(TOOL)['label_bounds']


def run(q, order):
    return {'query_id': q, 'ranked': [[d, 10 - i] for i, d in enumerate(order)]}


class JudgmentSensitivityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.qrels = [{'id': q, 'positive_ids': ['p'], 'negative_ids': ['n']} for q in 'xy']
        self.left = [run('x', 'anpbcdefgh'), run('y', 'napbcdefgh')]
        self.right = [run('y', 'npabcdefgh'), run('x', 'pnbcdefgha')]

    def invoke(self, left, right, *flags):
        for name, rows in zip(('q', 'a', 'b'), (self.qrels, left, right), strict=True):
            (self.root / name).write_text(''.join(json.dumps(row) + '\n' for row in rows))
        return subprocess.run([sys.executable, '-IB', TOOL, 'q', 'a', 'b', '--review', 'queue', *flags],
                              cwd=self.root, capture_output=True, text=True, timeout=5)

    def test_bounds_match_exhaustive_joint_relabeling(self):
        result = self.invoke(self.left, self.right)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)

        def ndcg(row, extra):
            relevant = {'p'} if extra is None else {'p', extra}
            dcg = sum(1 / log2(i + 2) for i, (doc, _) in enumerate(row['ranked']) if doc in relevant)
            return dcg / sum(1 / log2(i + 2) for i in range(len(relevant)))

        trials = []
        for labels in itertools.product([None, *'abcdefgh'], repeat=2):
            diff = sum(ndcg(b, d) - ndcg(a, d) for a, b, d in
                       zip(self.left, reversed(self.right), labels, strict=True)) / 2
            trials.append((sum(x is not None for x in labels), diff))
        for budget in (1, 2):
            possible = [d for k, d in trials if k <= budget]
            lo, hi = report['bounds'][str(budget)]
            self.assertAlmostEqual(lo, min(possible))
            self.assertAlmostEqual(hi, max(possible))
        self.assertEqual(report['min_queries_to_erase_lead'], min(k for k, d in trials if d <= 0))
        self.assertEqual(report['eligible_pairs'], 16)
        queue = [json.loads(line) for line in (self.root / 'queue').read_text().splitlines()]
        self.assertEqual(queue[0]['query_id'], 'x')
        self.assertEqual(queue[0]['document_id'], 'a')
        self.assertFalse(any(row['document_id'] in {'n', 'p'} for row in queue))

    def test_global_label_budget_matches_all_joint_relabelings(self):
        # Nine known positives on x cross IDCG saturation on the first edit.
        # The two most adverse edits are both on x. Shared a and unique z
        # are eligible once on each query, not once per list or once globally.
        self.qrels[0]['positive_ids'] += [f'off{i}' for i in range(8)]
        self.qrels[0]['negative_ids'] = list('ncdefgh')
        self.qrels[1]['negative_ids'] = list('nbcdefgh')
        left = [run('x', 'abnpcdefgh'), run('y', 'ncapbdefgh')]
        right = [run('y', 'ncpazdefgh'), run('x', 'pncdefghaz')]
        legacy = self.invoke(left, right)
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        queue = self.root / 'queue'
        before = queue.read_bytes()
        queue.unlink()
        result = self.invoke(left, right, '--label-budget', '6')
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        envelope = report.pop('label_sensitivity')
        self.assertEqual(report, json.loads(legacy.stdout))
        self.assertEqual(queue.read_bytes(), before)
        self.assertEqual(set(envelope), {'budget', 'bounds', 'min_labels_to_erase_lead'})
        self.assertEqual(envelope['budget'], 6)
        self.assertEqual(envelope['min_labels_to_erase_lead'], 2)

        discounts = [1 / log2(r + 1) for r in range(1, 11)]

        def ndcg(row, relevant):
            dcg = sum(discounts[i] for i, (doc, _) in enumerate(row['ranked']) if doc in relevant)
            return dcg / sum(discounts[:len(relevant)])

        pairs = [('x', 'a'), ('x', 'b'), ('x', 'z'), ('y', 'a'), ('y', 'z')]
        feasible = []
        for k, (lo, hi) in zip(range(7), envelope['bounds'], strict=True):
            for subset in itertools.combinations(pairs, k):
                diff = 0.
                for row, a, b in zip(self.qrels, left, reversed(right), strict=True):
                    labels = set(row['positive_ids']) | {d for q, d in subset if q == row['id']}
                    diff += ndcg(b, labels) - ndcg(a, labels)
                feasible.append(diff / len(self.qrels))
            self.assertAlmostEqual(lo, min(feasible))
            self.assertAlmostEqual(hi, max(feasible))

    def test_label_bounds_negative_lead_ties_and_unused_budget(self):
        gains = (1 / log2(3), 0.5)
        self.assertIsNone(label_bounds([(1, -1., gains)], 1)['min_labels_to_erase_lead'])
        result = label_bounds(iter([(1, -1., iter(gains))]), 3)
        self.assertEqual(result['min_labels_to_erase_lead'], 2)
        self.assertEqual(result['bounds'][2], result['bounds'][3])
        self.assertEqual(result['bounds'][2][0], -1.)
        self.assertAlmostEqual(result['bounds'][2][1], (sum(gains) - 1) / (1 + sum(gains)))
        self.assertEqual(label_bounds([(1, 0., [])], 0),
                         {'budget': 0, 'bounds': [[0., 0.]], 'min_labels_to_erase_lead': 0})
        # Tolerance is on the signed sum, not on the macro average.
        self.assertEqual(label_bounds([(1, -1e-12, [])], 0)['min_labels_to_erase_lead'], 0)
        self.assertIsNone(label_bounds([(1, 6e-13, [])] * 2, 0)['min_labels_to_erase_lead'])

    def test_rejects_invalid_label_budgets_and_rows(self):
        for budget in (-1, 1001, 1.5, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                label_bounds([(1, 0, [])], budget)
        for rows in ([], [(0, 0, [])], [(1, float('nan'), [])],
                     [(1, 0, [float('inf')])], [(1, 0, [0] * 21)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                label_bounds(rows, 1)
        result = self.invoke(self.left, self.right, '--label-budget', '-1')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / 'queue').exists())

    def test_positive_takes_precedence_over_negative_passage_with_explicit_sensitivity(self):
        self.qrels[0]['negative_ids'].append('p')
        result = self.invoke(self.left, self.right)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['positive_negative_overlap_queries'], 1)
        self.assertAlmostEqual(report['delta_ndcg10'], 0.5 / log2(3))
        self.assertAlmostEqual(report['delta_excluding_overlap_queries'], 1 / log2(3) - 0.5)

    def test_no_missing_judgments_cannot_reverse_baseline_lead(self):
        for row in self.qrels:
            row['negative_ids'] = list('nabcdefgh')
        result = self.invoke(self.right, self.left)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertLess(report['delta_ndcg10'], 0)
        self.assertIsNone(report['min_queries_to_erase_lead'])
        self.assertEqual(report['bounds']['2'], [report['delta_ndcg10']] * 2)

    def test_rank_ten_union_includes_unique_hits_and_tied_queries(self):
        self.qrels = self.qrels[:1]
        result = self.invoke([run('x', 'pnbcdefgha')], [run('x', 'pnbcdefghz')])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['min_queries_to_erase_lead'], 0)
        self.assertEqual(report['shared_top10_pairs'], 9)
        self.assertAlmostEqual(report['bounds']['1'][1], 1 / log2(11) / (1 + 1 / log2(3)))

    def test_rejects_misaligned_axes_duplicates_and_nonbinary_grades(self):
        for bad in [self.right[:1], self.right * 2, [self.right[0], run('x', 'ppabcdefgh')]]:
            self.assertNotEqual(self.invoke(self.left, bad).returncode, 0)
        self.qrels[0]['positive_grades'] = {'p': 2}
        self.assertNotEqual(self.invoke(self.left, self.right).returncode, 0)
        self.assertFalse((self.root / 'queue').exists())
