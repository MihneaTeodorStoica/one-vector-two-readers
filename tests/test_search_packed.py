"""Private search on constructed, unlabelled inputs, including a new-process reopen."""

import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'search_packed.py'
api = runpy.run_path(str(SCRIPT))


def lines(path, values):
    path.write_text(''.join(json.dumps(v) + '\n' for v in values), encoding='utf-8')


def catalog(path, docs, states, offsets):
    lines(path / 'documents.jsonl', docs)
    np.save(path / 'k2-documents.npy', np.array(states, dtype='<f2'))
    np.save(path / 'k2-offsets.npy', np.array(offsets, dtype='<i8'))


def projections(path, qs, vectors):
    lines(path / 'queries.jsonl', qs)
    np.save(path / 'k1-queries.npy', np.array(vectors, dtype='<f4'))


def query(key='question'):
    return dict(id=key, source_document_id=None, excluded_ids=[])


def result(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


class SearchPacked(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.index = self.path / 'index'
        self.out = self.path / 'answers.jsonl'

    def cli(self, *args):
        return subprocess.run([sys.executable, '-IB', SCRIPT, *args], cwd=self.path, capture_output=True,
                              check=True, text=True, timeout=20).stdout.strip()

    def test_build_then_search_without_the_source_in_another_process(self):
        names = ['private-a', 'private-b', 'private-c', 'private-d', 'private-e']
        states = [(10, 0), (0, 1), (3, 4), (0, 1), (0, -3), (-1, 0), (6, 8)]
        with TemporaryDirectory(dir=self.path) as source:
            catalog(Path(source), [dict(id=s) for s in names], states, [0, 2, 3, 5, 6, 7])
            seals = {p: self.cli('build', 'plain', source, self.path / p, '--precision', p) for p in ('P32', 'P16')}
        self.assertFalse(Path(source).exists())
        projections(self.path, [query('private-q'), dict(query('private-b'), source_document_id='private-e',
                    excluded_ids=['private-a'])], [(3, 0), (1, 0)])
        for p, seal in seals.items():
            folder = self.path / p
            self.assertEqual({x.name for x in folder.iterdir()}, {p+'.npy', 'manifest.json'})
            self.assertEqual(seal, hashlib.sha256((folder / 'manifest.json').read_bytes()).hexdigest())
            dest = self.path / (p+'.jsonl')
            stdout = self.cli('search', folder, seal, self.path, dest, '--depth', '5')
            self.assertNotIn('private-', stdout)
            self.assertEqual(dest.stat().st_mode & 0o077, 0)
            first, second = result(dest)
            self.assertEqual(first['id'], 'private-q')
            self.assertEqual([x[0] for x in first['hits']], [names[i] for i in [4, 1, 0, 2, 3]])
            lead = float(np.float16(.6) if p == 'P16' else np.float32(.6))
            self.assertEqual([x[1] for x in first['hits']], [lead, lead, .5, 0., -1.])
            self.assertEqual(second['hits'], [['private-c', 0.], ['private-d', -1.]])

    def test_chronology_and_exclusions_precede_cutoff_and_empty_is_allowed(self):
        keys = ['same', 'future', 'question', 'author', 'banned', '9', '80']
        days = ['2020-01-02', '2020-01-03'] + ['2020-01-01']*5
        docs = [dict(id=k, source='cases', date=d) for k, d in zip(keys, days)]
        catalog(self.path, docs, [(1, 0)]*5+[(0, 1)]*2, range(8))
        seal = api['build']('dated', self.path, self.index)
        q = dict(query(), source='cases', date='2020-01-02', source_document_id='author', excluded_ids=['banned'])
        projections(self.path, [q, dict(q, id='early', date='1999-12-31')], [(1, 0)]*2)
        counts = api['search'](self.index, seal, self.path, self.out, depth=1)
        self.assertEqual(counts['empty'], 1)
        self.assertEqual(result(self.out), [dict(id='question', hits=[['9', 0.]]), dict(id='early', hits=[])])

    def test_deployment_and_measurement_writers_agree_across_block_boundary(self):
        n = 2050
        docs = [dict(id=str(j)) for j in range(n)]
        lengths = np.tile([2, 1], n//2)
        offsets = np.r_[0, lengths.cumsum()]
        rng = np.random.default_rng(814)
        states = rng.normal(size=(offsets[-1], 11)).astype('<f2')
        states[-3] = -states[-2]
        catalog(self.path, docs, states, offsets)
        original = self.path / 'paired'
        api['packed'].pack(original, np.ones((n, 11), dtype='<f4'), states, offsets)
        for key in ('P16', 'P32'):
            out = self.path / key
            api['build']('plain', self.path, out, key)
            self.assertEqual((out / (key+'.npy')).read_bytes(), (original / (key+'.npy')).read_bytes())

    def test_wrong_digest_swapped_ids_and_altered_matrix_never_publish_hits(self):
        catalog(self.path, [dict(id='X'), dict(id='Y')], [(1, 0), (0, 1)], [0, 1, 2])
        seal = api['build']('plain', self.path, self.index)
        projections(self.path, [query()], [(1, 0)])
        manifest = self.index / 'manifest.json'
        before = manifest.read_bytes()
        data = json.loads(before)
        data['documents'].reverse()
        for digest, content in [('f'*64, before), (seal, json.dumps(data).encode())]:
            manifest.write_bytes(content)
            with self.assertRaisesRegex(ValueError, 'manifest digest'):
                api['search'](self.index, digest, self.path, self.out)
            self.assertFalse(self.out.exists())
        manifest.write_bytes(before)
        np.save(self.index / 'P32.npy', np.eye(2, dtype='<f4')[::-1])
        with self.assertRaisesRegex(ValueError, 'packed file digest'):
            api['search'](self.index, seal, self.path, self.out)
        self.assertFalse(self.out.exists())

    def test_late_query_errors_publish_no_prefix_and_never_overwrite(self):
        catalog(self.path, [dict(id='one')], [(1, 0)], [0, 1])
        seal = api['build']('plain', self.path, self.index)
        with self.assertRaises(FileExistsError):
            api['build']('plain', self.path, self.index)
        q = query('different')
        for other in (query(), dict(q, source='mixed'), dict(q, date='2000-01-01'), dict(q, excluded_ids='one'),
                      dict(q, excluded_ids=['one', 'one']), dict(q, positive_ids=['one'])):
            projections(self.path, [query(), other], [(1, 0)]*2)
            with self.assertRaises(ValueError):
                api['search'](self.index, seal, self.path, self.out)
            self.assertFalse(self.out.exists())
        for vectors in ([(1, 0)], [(1, 0)]*3, [(1, 0), (0, 0)], [(1, 0), (np.nan, 0)], [(1,)]*2):
            projections(self.path, [query(), q], vectors)
            with self.assertRaises(ValueError):
                api['search'](self.index, seal, self.path, self.out)
            self.assertFalse(self.out.exists())
        self.out.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            api['search'](self.index, seal, self.path, self.out)
        self.assertEqual(self.out.read_bytes(), b'keep')

    def test_malformed_catalog_and_offsets_cannot_create_a_usable_index(self):
        docs = [dict(id='one'), dict(id='two')]
        for i, (table, cuts, states) in enumerate([
                (docs[:1]*2, [0, 1, 2], [(1, 1)]*2), (docs, [0, 2, 2], [(1, 1)]*2),
                (docs, [0, 3, 4], [(1, 1)]*4), (docs, [0, 1, 3], [(1, 1)]*2),
                (docs, [0, 1, 2], [(1, 1), (0, 0)]), (docs, [0, 1, 2], [(1, 1), (np.inf, 1)]),
                ([dict(id='a', source='x'), dict(id='b', source='y')], [0, 1, 2], [(1, 1)]*2)]):
            catalog(self.path, table, states, cuts)
            dest = self.path / str(i)
            with self.assertRaises(ValueError):
                api['build']('plain', self.path, dest)
            self.assertFalse((dest / 'manifest.json').exists())

    def test_example_orders_and_depth_limits(self):
        report = json.loads(self.cli('example'))
        self.assertTrue(report['constructed'])
        self.assertEqual([[k for k, score in q['hits']] for q in report['results'][:2]],
                         [['B', 'D', 'C'], ['D', 'B', 'A']])
        for depth in (0, 1001, True):
            with self.assertRaisesRegex(ValueError, 'depth'):
                api['search'](self.index, '', self.path, self.out, depth)


if __name__ == '__main__':
    unittest.main()
