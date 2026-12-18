"""Exercise JSONL ingestion and native-block arithmetic without loading a model."""

import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'encode_documents.py'
encode = runpy.run_path(str(SCRIPT))


def collection():
    return {'train.documents.jsonl': [{'id': 'z', 'text': 'First document'},
                                     {'id': 'a', 'text': 'Second document'}],
            'train.queries.jsonl': [{'id': 'q9', 'text': 'What is second?', 'positive_id': 'a'},
                                   {'id': 'q1', 'text': 'Who is first?', 'positive_id': 'z'}],
            'dev.documents.jsonl': [{'id': 'c', 'text': 'Café notes'}, {'id': 'b', 'text': 'Book index'},
                                   {'id': 'd', 'text': 'Last page'}],
            'dev.queries.jsonl': [{'id': 'q6', 'text': 'Where are the notes?', 'positive_id': 'c'},
                                 {'id': 'q3', 'text': 'Which page?', 'positive_id': 'd'}]}


class EncodeDocumentsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.write_rows(collection())

    def write_rows(self, tables):
        for name, rows in tables.items():
            raw = ''.join(json.dumps(row, ensure_ascii=False) + '\r\n' for row in rows)
            (self.directory / name).write_bytes(raw.encode())

    def test_exact_input_binding_and_unsorted_label_axes(self):
        splits, hashes = encode['load_inputs'](self.directory)
        self.assertEqual(hashes, {name: hashlib.sha256((self.directory / name).read_bytes()).hexdigest()
                                  for name in collection()})
        np.testing.assert_array_equal(splits['dev']['targets'], [0, 2])
        leaves = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
        blocks = np.array([[0, -1], [1, 0], [0, 1]], dtype=np.float32)
        arrays, stats = encode['pack_split'](splits['train'], (leaves, [[7, 2], [6]]),
                                             (blocks, [[3], [4, 3]]))
        np.testing.assert_array_equal(arrays['document_ids'], ['z', 'a'])
        np.testing.assert_array_equal(arrays['query_ids'], ['q9', 'q1'])
        np.testing.assert_array_equal(arrays['targets'], [1, 0])
        np.testing.assert_array_equal(arrays['leaves'], leaves)
        np.testing.assert_array_equal(arrays['counts'], [7, 2, 6])
        np.testing.assert_array_equal(arrays['offsets'], [0, 2, 3])
        np.testing.assert_allclose(arrays['queries'], [[0, -1], [.8, .6]])
        self.assertEqual(arrays['queries'].dtype, np.float32)
        for name in ('targets', 'offsets', 'counts'):
            self.assertEqual(arrays[name].dtype, np.int64)
        self.assertEqual(stats['query_content_tokens'], 10)
        self.assertEqual(stats['document_content_tokens'], 15)
        self.assertEqual(stats['multi_leaf_documents'], 1)
        self.assertEqual(stats['multi_block_queries'], 1)

    def test_reject_ambiguous_rows_before_encoding(self):
        for role, changes in [('documents', {'id': ' b'}), ('documents', {'id': 'b\x00'}),
                              ('documents', {'id': 'z'}), ('documents', {'id': 'Ｂ'}),
                              ('queries', {'id': 'q9'}), ('queries', {'id': 'q3'}),
                              ('documents', {'text': ' \t'}), ('queries', {'text': None}),
                              ('documents', {'text': 'FIRST,  document!'}),
                              ('documents', {'text': 'Ｂｏｏｋ index'}),
                              ('queries', {'text': 'Which PAGE'}), ('queries', {'text': 'Who is FIRST'}),
                              ('queries', {'positive_id': 'a'}), ('queries', {'positive_id': 'C'}),
                              ('queries', {'positive_id': ['c']}), ('documents', {'positive_id': 'c'})]:
            with self.subTest(role=role, changes=changes):
                tables = collection()
                tables[f'dev.{role}.jsonl'][0].update(changes)
                self.write_rows(tables)
                with self.assertRaises(encode['InputError']):
                    encode['load_inputs'](self.directory)

    def test_duplicate_keys_cannot_replace_a_label(self):
        path = self.directory / 'dev.queries.jsonl'
        path.write_bytes(path.read_bytes().replace(b'"positive_id": "c"',
                                                   b'"positive_id": "b", "positive_id": "c"'))
        with self.assertRaisesRegex(encode['InputError'], 'duplicate JSON key'):
            encode['load_inputs'](self.directory)

    def test_refuse_lost_blocks_or_undefined_query_direction(self):
        data = encode['load_inputs'](self.directory)[0]['train']
        docs = np.eye(2, dtype=np.float32), [[2], [3]]
        blocks = np.array([[1, 0], [-1, 0], [0, 1]], dtype=np.float32)
        for sizes in ([[1, 1], [2]], [[1, 2], []], [[3], [2]], [[1, 0], [1]]):
            with self.subTest(sizes=sizes), self.assertRaises(encode['InputError']):
                encode['pack_split'](data, docs, (blocks, sizes))

    def test_offline_gate_and_no_clobber_do_not_disclose_inputs(self):
        output = self.directory / 'private.npz'
        result = subprocess.run([sys.executable, '-IB', str(SCRIPT), str(self.directory), str(output)],
                                env={**os.environ, 'HF_HUB_OFFLINE': '0'}, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')
        self.assertIn('HF_HUB_OFFLINE=1', result.stderr)
        for value in (str(self.directory), 'First document', 'q9'):
            self.assertNotIn(value, result.stderr)
        self.assertFalse(output.exists())
        output.write_bytes(b'preserve')
        with self.assertRaisesRegex(encode['InputError'], 'new .npz'):
            encode['run'](self.directory, output)
        self.assertEqual(output.read_bytes(), b'preserve')
