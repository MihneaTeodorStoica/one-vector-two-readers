"""Check the file and block contracts without an encoder download or model stand-in."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'search_text.py'
api = runpy.run_path(str(SCRIPT))
packed = api['packed']


class TextSearch(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.table = self.root / 'input.jsonl'
        self.index = self.root / 'index'
        self.out = self.root / 'hits.jsonl'

    def read(self, rows, panel='plain', **kwargs):
        self.table.write_bytes(b'\r\n'.join(json.dumps(row, ensure_ascii=False).encode() for row in rows))
        return api['_read'](self.table, panel, **kwargs)

    def test_text_never_enters_headers_and_repeated_wording_keeps_distinct_ids(self):
        docs = [dict(id=d, text='Private café notes\nPage two', source='books') for d in ('Z', 'a')]
        meta, bodies = self.read(docs)
        self.assertEqual(meta, [dict(id=d, source='books') for d in ('Z', 'a')])
        self.assertEqual(bodies, [dict(text=docs[0]['text'])]*2)
        meta, _ = self.read([dict(id='new', text='café')], queries=True)
        self.assertEqual(meta, [dict(id='new', source_document_id=None, excluded_ids=[])])

    def test_reject_ambiguous_axes_text_and_accidental_supervision(self):
        row = dict(id='b', text='notes')
        for change in (dict(id='Ｂ'), dict(id=' b'), dict(id=''), dict(id=1), dict(text=None),
                       dict(text=' \t'), dict(text='x\x00y'), dict(source='x'), dict(positive_id='d'),
                       dict(positive_ids=['d']), dict(negative_ids=[]), dict(split='train'), dict(date='2000-01-01')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read([row, dict(row, **({'id': 'second'} | change))])
        for raw in (b'', b'[]', b'{"id":"a","id":"b","text":"x"}', b'{"id":"a","text":"\\ud800"}', b'\xff'):
            self.table.write_bytes(raw)
            with self.assertRaises(ValueError):
                api['_read'](self.table, 'plain')
        for change in (dict(excluded_ids='a'), dict(excluded_ids=['a']*2), dict(source_document_id=' '),
                       dict(positive_ids=[]), dict(source='other')):
            with self.assertRaises(ValueError):
                self.read([dict(row, **change)], queries=True)

    def test_nearest_whole_leaf_boundary_and_norm_after_rounding(self):
        # Equal masses put the cut after the first leaf on a tie. Unequal
        # masses in the second document move the cut to the second boundary.
        docs = [dict(id=d) for d in ('first', 'second', 'one', 'cancel')]
        x, y = np.eye(2, dtype='<f4')
        blocks = np.array([x, y, x, x, y, y, -x, x, -x])
        sizes = [[2, 2, 2], [1, 2, 4], [1], [1, 1]]
        with TemporaryDirectory(dir=self.root) as scratch:
            where = Path(scratch)
            stats = api['_documents'](where, docs, (blocks, sizes))
            self.assertEqual(stats, dict(documents=4, blocks=9, tokens=16, segments=7))
            np.testing.assert_array_equal(np.load(where / 'k2-offsets.npy'), [0, 2, 4, 5, 7])
            seal = packed.build('plain', where, self.index)
        self.assertFalse(Path(scratch).exists())
        rows = np.load(self.index / 'P32.npy')
        direction = np.array([1., 2.]) / np.sqrt(5)
        rounded = direction.astype('<f2').astype('f8')
        expected = [(x + np.sqrt(.5)*(x+y))/2, (rounded / np.linalg.norm(rounded) + y)/2, -x, x*0]
        np.testing.assert_allclose(rows, expected, rtol=0, atol=6e-8)
        self.assertLess(np.linalg.norm(rows[0]), 1.)
        self.assertEqual(seal, hashlib.sha256((self.index / 'manifest.json').read_bytes()).hexdigest())

    def test_multiblock_query_and_new_query_search_use_all_content(self):
        docs = [dict(id=d) for d in ('A', 'B', 'C')]
        x, y = np.eye(2, dtype='<f4')
        with TemporaryDirectory(dir=self.root) as scratch:
            where = Path(scratch)
            api['_documents'](where, docs, (np.array([x, x, y, y]), [[1], [1, 1], [2]]))
            digest = packed.build('plain', where, self.index, 'P16')
        queries, _ = self.read([dict(id='A', text='private'), dict(id='new', text='private two')], queries=True)
        with TemporaryDirectory(dir=self.root) as scratch:
            where = Path(scratch)
            counts = api['_queries'](where, queries, (np.array([x, y, x]), [[3, 4], [7]]))
            self.assertEqual(counts, dict(tokens=14, blocks=3))
            self.assertNotIn(b'private', (where / 'queries.jsonl').read_bytes())
            result = packed.search(self.index, digest, where, self.out, depth=2)
        self.assertEqual(result['empty'], 0)
        first, second = map(json.loads, self.out.read_text().splitlines())
        self.assertEqual([k for k, _ in first['hits']], ['C', 'B'])
        np.testing.assert_allclose([v for _, v in first['hits']], [.8, .7], atol=1e-7)
        self.assertEqual(second['hits'], [['A', 1.], ['B', .5]])
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)

    def test_date_source_self_and_exclusions_are_applied_before_top_k(self):
        docs = [dict(id=d, source='s', date='2001-03-02' if d == 'today' else '2001-03-01', text='word')
                for d in ('today', 'self', 'origin', 'excluded', 't', 'z')]
        meta, _ = self.read(docs, 'dated')
        info = dict(id='self', text='private', source='s', source_document_id='origin',
                    excluded_ids=['excluded'], date='2001-03-02')
        for change in (dict(source_document_id=None), dict(source='other'), dict(date='yesterday')):
            with self.assertRaises(ValueError):
                self.read([dict(info, **change)], 'dated', source='s', queries=True)
        queries, _ = self.read([info, dict(info, id='old', date='1999-01-01')], 'dated', source='s', queries=True)
        x, y = np.eye(2, dtype='<f4')
        api['_documents'](self.root, meta, (np.array([x]*4 + [y]*2), [[1]]*6))
        manifest = packed.build('dated', self.root, self.index)
        api['_queries'](self.root, queries, (np.array([x, x]), [[1], [2]]))
        counts = packed.search(self.index, manifest, self.root, self.out, 1)
        self.assertEqual(counts['empty'], 1)
        self.assertEqual([json.loads(r)['hits'] for r in self.out.read_text().splitlines()], [[['z', 0.]], []])

    def test_reject_undefined_query_and_inconsistent_block_counts(self):
        q = [dict(id='a')]
        x, y = np.eye(2, dtype='<f4')
        for data in ((np.array([x, -x]), [[2, 2]]), (np.array([x]), [[0]]), (np.array([x, y]), [[1]]),
                     (np.array([x*0]), [[1]]), (np.array([x]), [[1], [1]])):
            with self.assertRaises(ValueError):
                api['_queries'](self.root, q, data)
            self.assertFalse((self.root / 'k1-queries.npy').exists())

    def test_changed_text_recipe_and_unknown_schema_are_rejected_before_encoding(self):
        self.index.mkdir()
        record = dict(schema=api['SCHEMA'], panel='plain', source=None, encoder={'revision': 'one'},
                      counts=dict(documents=2), manifest='0'*64)
        seal = api['_seal'](self.index, record)
        self.assertEqual(api['_receipt'](self.index, seal), record)
        path = self.index / 'text.json'
        for changes in (dict(encoder={'revision': 'two'}), dict(manifest='1'*64), dict(schema='other')):
            path.write_text(json.dumps(record | changes))
            with self.assertRaisesRegex(ValueError, 'digest'):
                api['search'](self.index, seal, self.table, self.out)
            self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, 'recipe'):
            api['_receipt'](self.index, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_offline_gate_privacy_and_existing_destinations(self):
        self.read([dict(id='private-name', text='private wording')])
        for invalid in (False, True):
            if invalid:
                self.table.write_text('{"id":"private-name","text":"private wording","positive_id":"x"}')
            failed = subprocess.run([sys.executable, '-IB', SCRIPT, 'build', 'plain', self.table, self.index],
                                    env={**os.environ, 'HF_HUB_OFFLINE': '0'}, capture_output=True, timeout=20)
            self.assertEqual(failed.returncode, 2)
            self.assertEqual(failed.stdout, b'')
            self.assertNotIn(b'private-name', failed.stderr)
            self.assertNotIn(b'private wording', failed.stderr)
            self.assertNotIn(os.fsencode(self.root), failed.stderr)
            if not invalid:
                self.assertIn(b'HF_HUB_OFFLINE=1', failed.stderr)
            self.assertFalse(self.index.exists())
        self.index.mkdir()
        self.out.write_bytes(b'preserve')
        with self.assertRaisesRegex(ValueError, 'new index'):
            api['build']('plain', self.table, self.index)
        with self.assertRaisesRegex(ValueError, 'new result'):
            api['search'](self.index, '', self.table, self.out)
        self.assertEqual(self.out.read_bytes(), b'preserve')
        self.out.unlink()
        for depth in (False, 0, 1001):
            with self.assertRaisesRegex(ValueError, 'depth'):
                api['search'](self.index, '', self.table, self.out, depth)


if __name__ == '__main__':
    unittest.main()
