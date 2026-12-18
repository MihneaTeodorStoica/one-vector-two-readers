"""One-row tests use only constructed vectors, mixed segment counts and binary labels."""

from copy import deepcopy
import hashlib
import json
from math import log2
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'packed_reader.py'
api = runpy.run_path(str(SCRIPT))
example = api['fixed'].example


def dated():
    docs, queries, roots, projected, states, offsets = example()
    for doc in docs:
        doc['date'] = '1999-12-31'
    for key in ('qA', 'source', 'ban', 'same', 'future'):
        day = {'same': '2000-01-01', 'future': '2001-01-01'}.get(key, '1999-12-01')
        docs.append(dict(id=key, date=day))
    for i, query in enumerate(queries):
        query.update(date='2000-01-01', group='z' if i < 2 else 'a', source_document_id='source',
                     excluded_ids=['ban', 'qA'] if i else ['ban'])
    queries[0]['positive_ids'].append('B')
    other = np.tile(np.array([[1., 0.]], dtype='f4'), (5, 1))
    return (docs, queries, np.vstack((roots, other)), projected, np.vstack((states, other.astype('f2'))),
            np.r_[offsets, offsets[-1] + np.arange(1, 6)])


class PackedReader(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)

    def compare(self, *inputs, panel='plain', **kwargs):
        return api['measure'](panel, *inputs, directory=self.path/'rows', draws=89, **kwargs)

    def test_reload_one_file_without_source_states_or_length_correction(self):
        docs, _, roots, _, states, offsets = example()
        hashes, sizes, cancelled = api['pack'](self.path/'index', roots, states, offsets)
        self.assertEqual(cancelled, 1)
        # The first average is (0.2,0.4), not its unit vector or the raw mean.
        expected = np.array([(.2, .4), (.8, .6), (.6, 0), (.6, .8), (0, 0)])
        roots.fill(0)
        states.fill(0)
        offsets.fill(0)
        for k, dtype in [('P16', '<f2'), ('P32', '<f4')]:
            f = self.path / 'index' / (k+'.npy')
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), hashes[k])
            self.assertEqual(sizes[k]['file_bytes'], f.stat().st_size)
            self.assertEqual(sizes[k]['raw_bytes'], 10*np.dtype(dtype).itemsize)
            rows = api['load_rows'](f, (len(docs), 2), hashes[k])
            self.assertEqual(rows.dtype, np.dtype('<f4'))
            self.assertEqual(rows.nbytes, sizes[k]['resident_bytes'])
            np.testing.assert_array_equal(rows, expected.astype(dtype).astype('f4'))
            scores, rank = api['search'](rows, np.array([1., 0.], dtype='f4'), np.arange(5), np.arange(5))
            np.testing.assert_array_equal(rank, [1, 3, 2, 0, 4])
            np.testing.assert_array_equal(scores, rows[:, 0])

    def test_exact_opposites_and_real_underflow_are_different(self):
        tiny = np.nextafter(np.float16(0), np.float16(1))
        states = np.array([(1, 2), (-3, -6), (60000, 0), (-60000, tiny), (60000, 0)], dtype='f2')
        root = np.ones((3, 2), dtype='f4')
        _, counts, cancelled = api['pack'](self.path/'index', root, states, np.array([0, 2, 4, 5], dtype='i8'))
        p = np.load(self.path/'index/P32.npy', allow_pickle=False)
        self.assertEqual(cancelled, 1)
        np.testing.assert_array_equal(p[0], [0, 0])
        self.assertGreater(p[1, 1], 0.)
        self.assertLess(p[1, 1], 1e-12)
        np.testing.assert_array_equal(p[2], [1, 0])
        self.assertEqual((counts['P16']['rounded_zero_rows'], counts['P16']['zero_rows']), (1, 2))
        self.assertEqual((counts['P32']['rounded_zero_rows'], counts['P32']['zero_rows']), (0, 1))

    def test_direct_rounding_avoids_an_intermediate_fp32_tie(self):
        # Place the first coordinate of each direction very near a half-precision midpoint.
        x = .5 + (np.arange(32)*2 + 1) / 4096
        roots = np.column_stack((x, np.sqrt(1 - x*x))).astype('f4')
        unit = roots.astype('f8') / np.sqrt((roots.astype('f8')**2).sum(1))[:, None]
        expected = unit.astype('f2')
        self.assertTrue(np.any(expected != unit.astype('f4').astype('f2')))
        api['pack'](self.path/'index', roots, roots.astype('f2'), np.arange(len(roots)+1, dtype='i8'))
        np.testing.assert_array_equal(np.load(self.path/'index/B16.npy', allow_pickle=False), expected)

    def test_precision_ties_can_drop_a_positive_at_the_boundary(self):
        docs = [dict(id='A'), *(dict(id=f'z{i:04}') for i in range(1000))]
        qs = [dict(id=q, source_document_id=None, excluded_ids=[], positive_ids=['A']) for q in ('q1', 'q2')]
        states = np.array([(1., .01)] + [(1., .02)]*1000, dtype='f2')
        projected = np.array([[1., 0.], [1., 0.]], dtype='f4')
        def audit(i, active, gold, scores, ranks, metrics):
            self.assertEqual(ranks['P32'][0], 0)
            np.testing.assert_array_equal(ranks['P16'], np.arange(1000, 0, -1))
            self.assertEqual(metrics['P16'][-1], 0.)
            self.assertEqual(metrics['P32'][-1], 1.)
        out = self.compare(docs, qs, states.astype('f4'), projected, states, np.arange(1002), observe=audit)
        effect = out['contrasts']['P16-P32']
        self.assertEqual((effect['gap'], effect['losses'], effect['positives_moved']), (-1., 2, 2))
        self.assertEqual((effect['set10'], effect['set1000'], effect['common_slots']), (0, 0, 18))
        self.assertEqual(out['halfwidth'], 0.)

    def test_multi_positive_chronology_and_query_weighted_whole_families(self):
        observed = []
        def audit(i, active, gold, scores, ranks, metrics):
            np.testing.assert_array_equal(active, np.arange(5))
            if i == 0:
                self.assertEqual(gold, {0, 1})
                self.assertAlmostEqual(metrics['P32'][0], (1 + 1/log2(5))/(1 + 1/log2(3)))
            observed.append([metrics[a][0] - metrics[b][0] for a, b in api['PAIRS']])
        result = self.compare(*dated(), panel='dated', observe=audit)
        self.assertEqual((result['eligible_pairs'], result['groups'], result['positives']), (15, 2, 4))
        # Group z, not the alphabetically first group, supplies both rows 0 and 1.
        values = np.asarray(observed)
        groups = [[0, 1], [2]]
        picks = np.random.default_rng(20261217).integers(2, size=(89, 2))
        extremes = [max(abs(values[groups[a]+groups[b]].mean(0)-values.mean(0))) for a, b in picks]
        self.assertAlmostEqual(result['halfwidth'], float(np.quantile(extremes, .95)))
        self.assertGreater(result['halfwidth'], 0.)

    def test_reject_invalid_geometry_rows_and_labels(self):
        changes = [(0, lambda v: [v[1], *v[1:]]), (1, lambda v: [v[1], *v[1:]]),
                   (2, lambda v: v.astype('f2')), (2, np.zeros_like), (2, lambda v: v[:, :1]),
                   (3, lambda v: v[1:]), (3, lambda v: np.full_like(v, np.nan)), (3, np.zeros_like),
                   (4, lambda v: v.astype('f4')), (4, np.zeros_like), (4, lambda v: np.full_like(v, np.inf)),
                   (5, lambda v: v.astype('i4')), (5, lambda v: np.array([0, 1, 1, 6, 7, 9])),
                   (5, lambda v: np.array([0, 3, 5, 7, 8, 9])), (5, lambda v: v + 1)]
        for j, (index, change) in enumerate(changes):
            with self.subTest(case=j), self.assertRaises(ValueError):
                inputs = list(example())
                inputs[index] = change(inputs[index])
                api['measure']('plain', *inputs, directory=self.path/str(j), draws=3)
        for j, bad in enumerate(('qA', 'ban', 'source', 'same', 'future', 'missing')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                inputs = dated()
                inputs[1][0]['positive_ids'] = [bad]
                api['measure']('dated', *inputs, directory=self.path/('bad'+str(j)), draws=3)

    def test_modified_packed_file_and_wrong_axis_are_rejected(self):
        _, _, roots, _, states, offsets = example()
        pins, *_ = api['pack'](self.path/'index', roots, states, offsets)
        path = self.path/'index/P32.npy'
        with self.assertRaises(ValueError):
            api['load_rows'](path, (2, 5), pins['P32'])
        with path.open('ab') as out:
            out.write(b'X')
        for digest in (pins['P32'], hashlib.sha256(path.read_bytes()).hexdigest()):
            with self.assertRaises(ValueError):
                api['load_rows'](path, (5, 2), digest)
        with self.assertRaises(FileExistsError):
            api['pack'](self.path/'index', roots, states, offsets)
        self.assertEqual(path.read_bytes()[-1:], b'X')

    def test_replay_rejects_impossible_margins_and_accidental_record_fields(self):
        base = self.compare(*example())
        for path, replacement in [(('contrasts', 'P32-M', 'gap'), 1.), (('contrasts', 'P32-M', 'max_score_gap'), .1),
                                  (('contrasts', 'P16-P32', 'ordered10'), 4), (('storage', 'B32', 'file_bytes'), 40),
                                  (('storage', 'P16', 'resident_bytes'), 20), (('readers', 'B32', 'R@1000'), -.1),
                                  (('storage', 'P32', 'zero_rows'), 0), (('halfwidth',), True), (('qids',), ['A'])]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                changed = deepcopy(base)
                rec = changed
                for key in path[:-1]:
                    rec = rec[key]
                rec[path[-1]] = replacement
                api['check'](changed)

    def test_command_round_trip_for_both_panels_without_document_ids(self):
        def run(*args, expected=0):
            done = subprocess.run([sys.executable, '-IB', str(SCRIPT), *args], capture_output=True, text=True)
            self.assertEqual(done.returncode, expected, done.stderr)
            return done.stdout
        summary = {}
        for panel, source in [('plain', example), ('dated', dated)]:
            docs, queries, *arrays = source()
            for name, metadata in [('documents', docs), ('queries', queries)]:
                (self.path/(name+'.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in metadata))
            for name, arr in zip(('k1-documents', 'k1-queries', 'k2-documents', 'k2-offsets'), arrays, strict=True):
                np.save(self.path/name, arr)
            report = json.loads(run('measure', panel, self.path, self.path/panel))
            self.assertFalse(report['constructed'])
            self.assertNotIn('qA', json.dumps(report))
            summary[panel] = report['results']
        demo = json.loads(run('example'))
        self.assertTrue(demo['constructed'])
        self.assertEqual(demo['results'], summary['plain'])
        saved, table = self.path/'results.json', self.path/'packed.tex'
        saved.write_text(json.dumps(summary))
        run('replay', saved, '--write', table)
        self.assertIn('P16 vs. B16', table.read_text())
        run('replay', saved, '--check', table)
        table.write_text('substituted')
        run('replay', saved, '--check', table, expected=2)
        run('replay', saved, '--write', table, expected=2)
        self.assertEqual(table.read_text(), 'substituted')


if __name__ == '__main__':
    unittest.main()
