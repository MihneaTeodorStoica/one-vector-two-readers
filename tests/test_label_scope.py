"""Tiny constructed rankings only. Exhaustive comparison is independent of the allocator."""

from copy import deepcopy
from itertools import combinations
import json
from math import fsum, log2
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'label_scope.py'
api = runpy.run_path(str(SCRIPT))
measure = api['measure']


def fixture():
    keys = list('ABCDEFGHIJKLM')
    docs = [dict(id=d) for d in keys]
    queries = [dict(id='case1', source_document_id=None, excluded_ids=[], positive_ids=['A', 'K', 'M'],
                    negative_ids=list('ABCFGHJ')),
               dict(id='case2', source_document_id=None, excluded_ids=[], positive_ids=['B'],
                    negative_ids=list('CDEFGHIJM'))]
    runs = [dict(id='case1', root=list('DAEIBCFGHJ'), mean=list('KAEDBCFGHJ'),
                 unit=list('ALIDBCFGHJ'), max=list('AKLIBCFGHJ')),
            dict(id='case2', root=list('ABCDEFGHIJ'), mean=list('BKACDEFGHI'),
                 unit=list('LKABCDEGHI'), max=list('KABCDEGHIJ'))]
    return docs, queries, runs


def enumerate_bounds(docs, qs, runs, pair, scope, rule, budget):
    a, b = pair.split('-')
    options = []
    for i, (q, run) in enumerate(zip(qs, runs, strict=True)):
        pool = {doc['id'] for doc in docs} if scope == 'all' else set(run[a] + run[b])
        options.extend((i, d) for d in sorted(pool) if d not in q['positive_ids'] and d not in q['negative_ids'])
    def gap(chosen):
        values = []
        for i, (q, run) in enumerate(zip(qs, runs, strict=True)):
            labels = set(q['positive_ids']) | {d for j, d in chosen if j == i}
            ideal = fsum(1/log2(r+1) for r in range(1, min(10, len(labels))+1))
            def score(k):
                return fsum(1/log2(r+1) for r, d in enumerate(run[k], 1) if d in labels) / ideal
            values.append(score(a) - score(b))
        return fsum(values) / len(qs)
    results = []
    low = high = gap([])
    for k in range(budget+1):
        for changes in combinations(options, k):
            if rule == 'one_per_query' and len({i for i, d in changes}) != k:
                continue
            value = gap(changes)
            low, high = min(low, value), max(high, value)
        results.append((low, high))
    return results


class LabelScope(unittest.TestCase):
    def test_exact_five_contrasts_and_both_feasible_sets(self):
        data = fixture()
        report = measure('plain', *data, budget=8)
        self.assertEqual((report['positives'], report['negatives'], report['conflicts'], report['unjudged']), (4, 15, 1, 7))
        for pair, row in report['contrasts'].items():
            for scope in ('union', 'all'):
                for rule in ('pairs', 'one_per_query'):
                    expected = enumerate_bounds(*data, pair, scope, rule, 8)
                    actual = row[scope][rule]
                    for observed, correct in zip(actual['bounds'], expected, strict=True):
                        for x, y in zip(observed, correct, strict=True):
                            self.assertAlmostEqual(x, y, places=14)
                    crossing = next((k for k, (l, h) in enumerate(expected) if l <= 5e-13 and h >= -5e-13), None)
                    self.assertEqual(actual['min_labels_to_erase_lead'], crossing)

    def test_off_list_changes_only_ideal_gain(self):
        report = measure('plain', *api['example'](), budget=4)
        row = report['contrasts']['max-root']
        self.assertEqual(row['unjudged'], 0)
        known = 1 - 1/log2(3)
        self.assertEqual(row['union']['pairs']['bounds'], [[known, known]]*5)
        for k, (low, high) in enumerate(row['all']['pairs']['bounds']):
            self.assertAlmostEqual(low, known / (1 + (k >= 1)/log2(3) + (k >= 2)/2))
            self.assertEqual(high, known)
        self.assertEqual(row['all']['one_per_query']['bounds'][4], row['all']['pairs']['bounds'][1])
        self.assertIsNone(row['all']['pairs']['min_labels_to_erase_lead'])
        self.assertEqual(report['contrasts']['max-unit']['all']['pairs']['min_labels_to_erase_lead'], 0)

    def test_shared_hit_is_one_choice_and_changes_both_scores(self):
        docs, qs, runs = api['example']()
        qs[0]['negative_ids'] = list('CDEFGHIJKL')
        row = measure('plain', docs, qs, runs, budget=2)['contrasts']['max-root']
        self.assertEqual(row['unjudged'], 1)
        self.assertEqual(row['all']['pairs']['min_labels_to_erase_lead'], 1)
        self.assertEqual(row['union']['pairs']['bounds'][1][0], 0.)

    def test_tenth_hit_and_many_neutral_options_do_not_displace_extremes(self):
        docs = [dict(id=str(j)) for j in range(80)]
        q = dict(id='q', excluded_ids=[], source_document_id=None, positive_ids=['79'], negative_ids=[])
        left = [str(i) for i in range(10)]
        right = [str(i) for i in range(10, 20)]
        run = dict(id='q', max=left, mean=right, unit=left, root=right)
        result = measure('plain', docs, [q], [run], budget=25)['contrasts']['max-mean']
        self.assertEqual(result['unjudged'], 20)
        self.assertEqual(result['all'], result['union'])
        self.assertEqual(result['all']['pairs']['bounds'][10:], [[-1., 1.]]*16)
        self.assertLess(result['all']['pairs']['bounds'][9][1], 1.)
        self.assertAlmostEqual(result['all']['one_per_query']['bounds'][25][1], 1/(1+1/log2(3)))

    def test_many_known_positives_saturate_idcg(self):
        docs, qs, runs = api['example']()
        qs[0].update(positive_ids=list('ACDEFGHIJK'), negative_ids=['B'])
        row = measure('plain', docs, qs, runs, budget=3)['contrasts']['max-root']
        self.assertEqual(row['all']['pairs']['bounds'], [row['union']['pairs']['bounds'][0]]*4)

    def test_dated_ineligible_pairs_and_conflicts(self):
        docs = [dict(id=k, date='2001-01-02' if k in 'FG' else '2001-01-01') for k in 'ABCDEFG']
        q = dict(id='A', source_document_id='B', excluded_ids=['C'], date='2001-01-02',
                 positive_ids=['D'], negative_ids=['A', 'B', 'C', 'D', 'F', 'other'])
        run = dict(id='A', root=['D', 'E'], mean=['E', 'D'], unit=['D', 'E'], max=['E', 'D'])
        report = measure('dated', docs, [q], [run], budget=2)
        self.assertEqual([report[k] for k in ('eligible_pairs', 'negatives', 'conflicts', 'unjudged')], [2, 0, 1, 1])
        self.assertEqual(report['contrasts']['mean-root']['all']['pairs']['min_labels_to_erase_lead'], 1)
        for key in ('A', 'B', 'C', 'F', 'G', 'missing'):
            with self.assertRaises(ValueError):
                measure('dated', docs, [q], [dict(run, root=[key, 'E'])])
        with self.assertRaises(ValueError):
            measure('dated', docs, [dict(q, positive_ids=['F'])], [run])
        with self.assertRaises(ValueError):
            measure('plain', docs, [q], [run])

    def test_invalid_records_and_budget(self):
        docs, queries, runs = fixture()
        for bad in (['A', 'A'], [1, 'B'], [''], 'ABC', None):
            with self.assertRaises(ValueError):
                measure('plain', docs, [dict(queries[0], negative_ids=bad), queries[1]], runs)
        for bad in (['A']*10, ['A'], [1, *list('BCDEFGHIJ')], list('ABCDEFGHI!')):
            with self.assertRaises(ValueError):
                measure('plain', docs, queries, [dict(runs[0], max=bad), runs[1]])
        for bad in ([], runs[:1], runs[::-1], runs + runs):
            with self.assertRaises(ValueError):
                measure('plain', docs, queries, bad)
        with self.assertRaises(ValueError):
            measure('plain', docs + docs[:1], queries, runs)
        with self.assertRaises(ValueError):
            measure('plain', docs, queries*2, runs*2)
        with self.assertRaises(ValueError):
            measure('plain', docs, [dict(queries[0], positive_grades={'A': 2}), queries[1]], runs)
        with self.assertRaises(ValueError):
            measure('plain', docs, [dict(queries[0], judged_relevance={'D': 0}), queries[1]], runs)
        for value in (True, -1, 201, 1.25):
            with self.assertRaises(ValueError):
                measure('plain', docs, queries, runs, budget=value)
        item = measure('plain', docs, queries, runs, budget=0)['contrasts']['max-root']['union']['pairs']
        self.assertEqual(len(item['bounds']), 1)
        self.assertAlmostEqual(item['bounds'][0][0], enumerate_bounds(docs, queries, runs, 'max-root', 'union', 'pairs', 0)[0][0])

    def test_replay_rejects_bad_envelopes_counts_and_thresholds(self):
        base = measure('plain', *api['example'](), budget=4)
        for field, value in (('positives', True), ('unjudged', 0), ('queries', 0), ('budget', 200), ('extra', [])):
            with self.assertRaises(ValueError):
                api['check'](base | {field: value})
        for bad in ('nonfinite', 'width', 'shrink', 'count', 'threshold', 'restriction', 'incomplete', 'sign', 'plateau'):
            item = deepcopy(base)
            row = item['contrasts']['max-root']
            c = row['all']['pairs']
            if bad == 'nonfinite': c['bounds'][1][1] = float('nan')
            if bad == 'width': c['bounds'][1].reverse()
            if bad == 'shrink': c['bounds'][2] = c['bounds'][0]
            if bad == 'count': row['negatives'] -= 1
            if bad == 'threshold': c['min_labels_to_erase_lead'] = False
            if bad == 'restriction':
                for limits in row['all']['one_per_query']['bounds'][1:]:
                    limits[0] = .15
            if bad == 'incomplete': c['bounds'].pop()
            if bad == 'sign': c['bounds'][0] = [-.1, -.1]
            if bad == 'plateau': c['bounds'][4][1] = .9
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                api['check'](item)

    def test_vectors_to_both_panels_and_prior_rank_counts(self):
        import reader_replay
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = [dict(id=d) for d in 'AB']
            qs = [dict(id='case'+d, positive_ids=[d], excluded_ids=[], negative_ids=[], source_document_id=None)
                  for d in 'AB']
            for name, array in [('k1-documents', np.eye(2, dtype='<f4')[::-1]), ('k1-queries', np.eye(2, dtype='<f4')),
                                ('k2-documents', np.eye(2, dtype='<f2')), ('k2-offsets', np.arange(3, dtype='<i8'))]:
                np.save(root/(name+'.npy'), array, allow_pickle=False)
            reports, readouts = {}, {}
            for panel in ('plain', 'dated'):
                if panel == 'dated':
                    docs = [dict(d, date='2000-01-01') for d in docs]
                    qs = [dict(q, date='2000-01-02', source_document_id='source', group=q['id']) for q in qs]
                for name, rows in (('queries', qs), ('documents', docs)):
                    (root/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
                data = subprocess.check_output([sys.executable, '-IB', str(SCRIPT), 'score', panel, str(root)], timeout=15)
                self.assertNotIn(b'caseA', data)
                item = json.loads(data)
                readouts[panel] = item['readout']
                reports[panel] = item['sensitivity']
                curve = reports[panel]['contrasts']['max-root']['all']['pairs']
                self.assertEqual(curve['min_labels_to_erase_lead'], 2)
                for k, (low, high) in enumerate(curve['bounds']):
                    self.assertAlmostEqual(high, 1 - 1/log2(3))
                    self.assertAlmostEqual(low, high * max(0, 1 - k/2))
                self.assertEqual(reports[panel]['contrasts']['max-unit']['all']['pairs']['bounds'][0], [0., 0.])
            # Use two ten-document rankings for the archived comparison. All
            # remaining positions are explicit negatives and cannot contribute.
            tags = list('CDEFGHIJ')
            rows = reader_replay.label_table([(d, tags, [other, d, *tags], [d, other, *tags])
                                               for d, other in [('A', 'B'), ('B', 'A')]])
            labels = dict(schema='label_frontier/1', budget=20, queries=2,
                          tables=dict.fromkeys(reader_replay.LABEL_PAIRS, rows))
            for name, data in [('readout', readouts), ('labels', labels)]:
                (root/(name+'.json')).write_text(json.dumps(data))
            api['link_references'](reports, root)
            changed = deepcopy(reports)
            changed['plain']['contrasts']['max-root']['union']['pairs']['bounds'][1][0] = 0.
            with self.assertRaises(ValueError):
                api['link_references'](changed, root)
            changed = deepcopy(reports)
            changed['dated']['contrasts']['mean-root']['shared'] -= 1
            with self.assertRaises(ValueError):
                api['link_references'](changed, root)
            impossible = deepcopy(reports['plain'])
            for k in ('union', 'all'):
                for curve in impossible['contrasts']['max-root'][k].values():
                    curve['min_labels_to_erase_lead'] = 1
                    for bounds in curve['bounds'][1:]:
                        bounds[0] = -.5
            with self.assertRaisesRegex(ValueError, 'one judgment'):
                api['check'](impossible)

    def test_cli_measure_private_headers_and_check_table(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def call(*args, expected=0):
                run = subprocess.run([sys.executable, '-IB', str(SCRIPT), *args], cwd=root,
                                     capture_output=True, text=True, timeout=30)
                self.assertEqual(run.returncode, expected, run.stderr)
                return run.stdout
            docs, qs, runs = fixture()
            batch = {}
            for panel in ('plain', 'dated'):
                if panel == 'dated':
                    docs = [dict(d, date='1999-12-31') for d in docs]
                    qs = [dict(q, date='2000-01-01', source_document_id='source') for q in qs]
                for name, rows in zip(('documents', 'queries', 'rankings'), (docs, qs, runs), strict=True):
                    (root/(name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in rows))
                value = call('measure', panel, str(root))
                self.assertNotIn('case1', value)
                batch[panel] = json.loads(value)
                self.assertEqual(batch[panel]['unjudged'], 7)
            self.assertEqual(batch['plain']['contrasts'], batch['dated']['contrasts'])
            (root/'results.json').write_text(json.dumps(batch))
            call('replay', 'results.json', '--write', 'table.tex')
            self.assertIn('X--M', (root/'table.tex').read_text())
            call('replay', 'results.json', '--check', 'table.tex')
            (root/'table.tex').write_text('altered')
            call('replay', 'results.json', '--check', 'table.tex', expected=2)
            call('replay', 'results.json', '--write', 'table.tex', expected=2)
            self.assertEqual((root/'table.tex').read_text(), 'altered')
            example = json.loads(call('example'))
            self.assertTrue(example['constructed'])
            # Every top-ten hit is judged. Only the first query can be rescaled.
            contrast = example['reversal']
            initial = (1 - 1/log2(3) - 1/log2(9))/2
            after = ((1 - 1/log2(3))/(1 + 1/log2(3)) - 1/log2(9))/2
            self.assertEqual(contrast['unjudged'], 0)
            for rule in ('pairs', 'one_per_query'):
                self.assertIsNone(contrast['union'][rule]['min_labels_to_erase_lead'])
                self.assertAlmostEqual(contrast['union'][rule]['bounds'][1][0], initial)
                low, high = contrast['all'][rule]['bounds'][1]
                self.assertLess(low, 0)
                self.assertGreater(high, 0)
                self.assertAlmostEqual(low, after)
                self.assertAlmostEqual(high, initial)
                self.assertEqual(contrast['all'][rule]['min_labels_to_erase_lead'], 1)


if __name__ == '__main__':
    unittest.main()
