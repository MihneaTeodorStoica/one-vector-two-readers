"""Constructed states and query metadata only. No private inputs or downloaded models."""

from copy import deepcopy
import json
from math import log2
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'state_readout.py'
api = runpy.run_path(str(SCRIPT))
example, measure = api['example'], api['measure']


def dated():
    docs, qs, roots, projected, states, offsets = example()
    for doc in docs:
        doc['date'] = '1999-12-31'
    for key in ('qA', 'source', 'ban', 'same', 'future'):
        day = {'same': '2000-01-01', 'future': '2001-01-01'}.get(key, '1999-12-01')
        docs.append(dict(id=key, date=day))
    for i, query in enumerate(qs):
        query.update(date='2000-01-01', group='large' if i < 2 else 'small',
                     source_document_id='source', excluded_ids=['ban', 'qA'] if i else ['ban'])
    qs[0]['positive_ids'].append('B')
    other = np.tile(np.array([[1., 0.]], dtype='f4'), (5, 1))
    return (docs, qs, np.vstack((roots, other)), projected, np.vstack((states, other.astype('f2'))),
            np.r_[offsets, offsets[-1] + np.arange(1, 6)])


class Readout(unittest.TestCase):
    def test_three_distinct_winners_and_singleton_identity(self):
        def audit(i, active, gold, scores, ranks, metrics):
            self.assertEqual(len({scores[k][3] for k in ('mean', 'unit', 'max')}), 1)
            self.assertEqual(scores['unit'][4], 0.)
            if i == 0:
                self.assertEqual([ranks[k][0] for k in ('root', 'mean', 'unit', 'max')], [3, 1, 2, 0])
                self.assertEqual(list(ranks['max']), [0, 1, 3, 2, 4])  # D before C on an exact tie
                self.assertEqual(scores['max'][0], 1.)  # 60000 must not be squared in FP16
                self.assertAlmostEqual(scores['mean'][0], .2)
                self.assertAlmostEqual(scores['unit'][0], 1 / np.sqrt(5))
                self.assertEqual(scores['unit'][2], 1.)
                self.assertEqual(metrics['max'][0], 1.)
                self.assertAlmostEqual(metrics['mean'][0], 1 / log2(5))
        result = measure('plain', *example(), observe=audit, draws=40)
        self.assertEqual((result['singletons'], result['cancellations']), (1, 1))
        self.assertEqual(result['contrasts']['max-mean']['common_slots'], 15)
        self.assertEqual(result['contrasts']['max-mean']['gained'], 0.)

    def test_pair_order_and_absolute_scale_do_not_choose_a_segment(self):
        docs, qs, roots, projected, states, offsets = example()
        original = measure('plain', docs, qs, roots, projected, states, offsets, draws=101)
        for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
            states[start:stop] = states[start:stop][::-1]
        states[::2] *= .5
        other = measure('plain', docs, qs, roots, projected * 2, states, offsets, draws=101)
        self.assertEqual(original['readers'], other['readers'])
        self.assertEqual(original['contrasts'], other['contrasts'])

    def test_all_singletons_reduce_to_one_reader(self):
        docs, qs, roots, projected, *_ = example()
        result = measure('plain', docs, qs, roots, projected, roots.astype('f2'), np.arange(6), draws=71)
        self.assertEqual(result['halfwidth'], 0.)
        self.assertTrue(all(x['gap'] == 0. and x['ties'] == 3 for x in result['contrasts'].values()))

    def test_only_earlier_eligible_documents_enter_the_ideal_and_ranking(self):
        seen = []
        def audit(i, active, gold, scores, ranks, metrics):
            np.testing.assert_array_equal(active, np.arange(5))
            self.assertTrue(all(len(r) == 5 and set(r) == set(active) for r in ranks.values()))
            if i == 0:
                self.assertEqual(gold, {0, 1})
                self.assertAlmostEqual(metrics['max'][0], 1.)
                self.assertAlmostEqual(metrics['unit'][0], (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3)))
            seen.append(i)
        result = measure('dated', *dated(), draws=71, observe=audit)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual((result['eligible_pairs'], result['groups'], result['positives']), (15, 2, 4))

    def test_turnover_counts_a_new_hit_but_not_the_missing_other_positives(self):
        docs, qs, roots, projected, states, offsets = example()
        extra = 1001
        docs.extend(dict(id=f'z{i:04}') for i in range(extra))
        rows = np.tile(np.array([[4., 3.]], dtype='f4'), (extra, 1))
        qs[0]['positive_ids'].append('B')
        qs[1]['positive_ids'] = qs[2]['positive_ids'] = ['D']
        projected[:] = (1, 0)
        result = measure('plain', docs, qs, np.vstack((roots, rows)), projected,
                         np.vstack((states, rows.astype('f2'))), np.r_[offsets, offsets[-1]+np.arange(1, extra+1)], draws=23)
        change = result['contrasts']['max-mean']
        self.assertAlmostEqual(change['gained'], 1 / (1 + 1/log2(3)) / 3)
        self.assertEqual((change['shared'], change['lost'], change['common_slots']), (0., 0., 27))
        self.assertAlmostEqual(result['readers']['max']['R@1000'], 1/6)
        self.assertEqual(result['readers']['mean']['R@1000'], 0.)

    def test_whole_families_joint_band_uses_query_denominators(self):
        # Sorted group key a has two observations; z has one. Enumerate the
        # query means for each whole-family sample without using count matrices.
        values = np.array([[1., 0.], [1., -1.], [0., 1.]])
        groups = ['a', 'z', 'a']
        draws = 1237
        picks = np.random.default_rng(20261217).integers(2, size=(draws, 2))
        by_group = ((0, 2), (1,))
        maxima = [max(abs(values[list(by_group[a] + by_group[b])].mean(axis=0) - values.mean(axis=0)))
                  for a, b in picks]
        width = api['simultaneous'](values, groups, draws)
        self.assertAlmostEqual(width, float(np.quantile(maxima, .95)))
        self.assertAlmostEqual(width, 1.)

    def test_reject_broken_judgments_dates_and_groups(self):
        for edit in (dict(positive_ids=['A', 'A']), dict(positive_ids=['qA']), dict(positive_ids=['source']),
                     dict(positive_ids=['ban']), dict(positive_ids=['same']), dict(positive_ids=['future']),
                     dict(positive_ids=['absent']), dict(positive_grades={'A': 2}), dict(positive_grades={'C': 1}),
                     dict(positive_grades={'A': True}), dict(date='2000-02-31'), dict(split='train'),
                     dict(source_document_id=None), dict(group=''), dict(excluded_ids='A')):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                inputs = dated()
                inputs[1][0].update(edit)
                measure('dated', *inputs, draws=3)
        with self.assertRaises(ValueError):
            measure('plain', *dated(), draws=3)
        inputs = dated()
        inputs[1][2]['group'] = 'large'
        with self.assertRaises(ValueError):
            measure('dated', *inputs, draws=3)

    def test_reject_invalid_geometry_or_row_identity(self):
        changes = [(0, lambda v: [v[1], *v[1:]]), (1, lambda v: v[:-1]), (2, lambda v: v.astype('f2')),
                   (2, np.zeros_like), (3, lambda v: np.full_like(v, np.nan)), (3, np.zeros_like),
                   (4, lambda v: v.astype('f4')), (4, lambda v: v[:, :1]), (4, lambda v: np.full_like(v, np.inf)),
                   (4, np.zeros_like), (5, lambda v: v.astype('i4')), (5, lambda v: np.array([0, 1, 1, 6, 7, 9])),
                   (5, lambda v: v + 1)]
        for index, change in changes:
            with self.subTest(index=index, change=change), self.assertRaises(ValueError):
                inputs = list(example())
                inputs[index] = change(inputs[index])
                measure('plain', *inputs, draws=3)

    def test_reject_inconsistent_aggregate_margins(self):
        source = measure('plain', *example(), draws=19)
        for key, value in [('shared', 1.5), ('common_slots', 14.5), ('lost', .1), ('wins', 8), ('gap', .9)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = deepcopy(source)
                data['contrasts']['max-mean'][key] = value
                api['check'](data)
        for changes in (dict(query_ids=['qA']), dict(halfwidth=True), dict(max_error=float('nan')),
                        dict(states=9.0), dict(top_slots=14)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                api['check'](source | changes)
        for key, value in [('common_slots', 14), ('gained', False), ('ranks', [1])]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = deepcopy(source)
                data['contrasts']['max-mean'][key] = value
                api['check'](data)
        source['readers']['unit']['R@100'] = -1.
        with self.assertRaises(ValueError):
            api['check'](source)

    def test_cli_measures_both_panels_and_rejects_replaced_table(self):
        def run(*args, expected=0):
            done = subprocess.run([sys.executable, '-IB', str(SCRIPT), *args], capture_output=True, text=True)
            self.assertEqual(done.returncode, expected, done.stderr)
            return done.stdout
        with TemporaryDirectory() as scratch:
            path = Path(scratch)
            summary = {}
            for panel, source in [('plain', example), ('dated', dated)]:
                docs, qs, *arrays = source()
                for name, rows in [('documents', docs), ('queries', qs)]:
                    (path / (name + '.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in rows))
                for name, arr in zip(('k1-documents', 'k1-queries', 'k2-documents', 'k2-offsets'), arrays, strict=True):
                    np.save(path / name, arr)
                report = json.loads(run('measure', panel, path))
                self.assertNotIn('qA', json.dumps(report))
                self.assertFalse(report['constructed'])
                summary[panel] = report['results']
            demo = json.loads(run('example'))
            self.assertTrue(demo['constructed'])
            self.assertEqual(demo['results'], summary['plain'])
            summary_path, output = path/'summary.json', path/'table.tex'
            summary_path.write_text(json.dumps(summary))
            run('replay', summary_path, '--write', output)
            self.assertIn('X vs. M', output.read_text())
            run('replay', summary_path, '--check', output)
            output.write_text('earlier version')
            run('replay', summary_path, '--check', output, expected=2)
            run('replay', summary_path, '--write', output, expected=2)
            self.assertEqual(output.read_text(), 'earlier version')


if __name__ == '__main__':
    unittest.main()
