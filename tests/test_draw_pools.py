"""Synthetic TRAIN populations, with no access to the observed histories."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'draw_pools.py'
api = runpy.run_path(str(SCRIPT))
generate, analyze, cover, example = (api[k] for k in ('generate', 'analyze', 'cover', 'example'))


def recorded(args):
    rows = []
    result, state = generate(**args, observe=lambda *r: rows.append(r))
    return rows, result, state


def matrix(rows, columns):
    values = np.array([[d in row for d in columns] for row in rows])
    shape = json.dumps(list(values.shape), separators=(',', ':')).encode()
    return hashlib.sha256(shape + np.packbits(values).tobytes()).hexdigest()


class CandidateDraws(unittest.TestCase):
    def test_exact_origins_and_row_major_digests(self):
        rows, result, _ = recorded(dict(example(), minimum_pool=8))
        for row, batch, required in rows:
            docs, qs = row['document_ids'], row['query_ids']
            self.assertEqual((batch, required), (3, 4))
            self.assertEqual(docs[:3], [q[1] for q in qs])
            self.assertIn(docs[3], 'yz')
            self.assertEqual(set(docs), set('abcdexyz'))
            self.assertEqual(row['positive_mask_sha256'], matrix([q[1] for q in qs], docs))
            allowed = {'qa': 'ace', 'qc': 'abcde', 'qx': 'xyz'}
            self.assertEqual(row['allowed_mask_sha256'], matrix([allowed[q] for q in qs], docs))
        self.assertEqual(result['columns'], dict(batch=36, cover=12, fill=48))
        self.assertEqual(result['sources']['fiqa'], dict(draws=24, positives=24, batch=24, cover=0, fill=48, without_fill=0))
        self.assertEqual(result['sources']['mldr_en'], dict(draws=12, positives=12, batch=0, cover=12, fill=12, without_fill=0))
        self.assertEqual(analyze(result)['overall']['fill'], 60)
        # Do not pad at the end of each row for a seven-column pool.
        short, _, _ = recorded(example())
        for row, *_ in short:
            labels = [allowed[q] for q in row['query_ids']]
            self.assertEqual(row['allowed_mask_sha256'], matrix(labels, row['document_ids']))

    def test_weighted_queries_and_cover_share_the_generator(self):
        args = dict(example(), batch_size=1, minimum_pool=2, updates=30)
        rows, counts, state = recorded(args)
        rng = np.random.default_rng(17)
        order = sorted(args['documents'], key=lambda d: hashlib.sha256(d['group'].encode()).digest())
        draws = []
        for row, batch, end in rows:
            q = ['qa', 'qc', 'qx'][rng.choice(3, size=1, replace=False, p=[.25, .25, .5])[0]]
            eligible = {'qa': 'ce', 'qc': 'abde', 'qx': 'yz'}[q]
            indices = [i for i, d in enumerate(order) if d['id'] in eligible]
            pick = order[rng.permutation(indices)[0]]['id']
            self.assertEqual((row['query_ids'], row['document_ids'], batch, end), ([q], [q[1], pick], 1, 2))
            draws.append(q)
        self.assertEqual(state, rng.bit_generator.state)
        self.assertEqual(set(draws), {'qa', 'qc', 'qx'})
        self.assertEqual(counts['cover_steps'], 30)
        self.assertEqual(analyze(counts)['overall']['without_fill'], 30)
        self.assertEqual(analyze(counts)['overall']['fill'], 0)

    def test_full_size_padding_draw_and_preserved_within_family_order(self):
        args = example()
        args.update(queries=args['queries'][:2], documents=args['documents'][:5], sources=['fiqa'],
                    document_ids=list('bacde'), minimum_pool=4, batch_size=2)
        rows, counts, state = recorded(args)
        pool = sorted(args['document_ids'], key=lambda d: hashlib.sha256(('a' if d == 'b' else d).encode()).digest())
        rng = np.random.default_rng(17)
        for row, batch, end in rows:
            selected = ['ac'[j] for j in rng.choice(2, 2, replace=False, p=[.5, .5])]
            draw = [pool[j] for j in rng.choice(5, 4, replace=False)]
            self.assertEqual(row['document_ids'], list(dict.fromkeys(selected + draw))[:4])
            self.assertEqual((batch, end), (2, 2))
        self.assertEqual(counts['cover_steps'], 0)
        self.assertEqual(state, rng.bit_generator.state)
        changed = recorded(dict(args, document_ids=list('abcde')))[0]
        self.assertNotEqual([r['document_ids'] for r, *_ in rows], [r['document_ids'] for r, *_ in changed])

    def test_wording_union_precedes_subset_and_mandatory_overflow(self):
        args = example()
        args['queries'][0]['text'] = 'Straße two'
        args['queries'].append(dict(args['queries'][0], id='omitted', text='  STRASSE\tTWO', positive_ids=['e', 'outside']))
        args['documents'].append(dict(args['documents'][0], id='outside', group='other'))
        rows, counts, _ = recorded(dict(args, minimum_pool=2))
        for row, batch, end in rows:
            self.assertEqual((batch, end, len(row['document_ids'])), (4, 5, 5))
            self.assertNotIn('omitted', row['query_ids'])
            self.assertEqual(set(row['document_ids'][:4]), set('aecx'))
            self.assertEqual(row['document_ids'].index('e'), row['document_ids'].index('a') + 1)
        self.assertEqual(analyze(counts)['overall']['without_fill'], 36)
        self.assertEqual(counts['pools'], [[5, 12]])

    def test_lexicographic_bytes_and_random_representative(self):
        rng = np.random.default_rng(11)
        # Equal flexibility and coverage. For row zero [1,1] precedes [3,0].
        cycle = [(1 << j) | (1 << ((j + 1) % 9)) for j in range(9)]
        chosen = cover(cycle, 9, rng)
        self.assertEqual(chosen[0], 8)
        self.assertEqual(int(np.bitwise_or.reduce([cycle[i] for i in chosen])), 511)
        expected = np.random.default_rng(3).permutation([1, 2, 4])[0]
        self.assertEqual(cover([0, 3, 3, 0, 3], 2, np.random.default_rng(3)), [expected])
        with self.assertRaises(ValueError):
            cover([1, 2, 3], 3, rng)

    def test_impossible_negative_is_not_replaced_or_dropped(self):
        args = example()
        args['queries'][0]['excluded_ids'] = list('cde')  # b is a sibling, xyz are out of source
        with self.assertRaisesRegex(ValueError, 'no admissible negative'):
            generate(**args)

    def test_dates_source_self_and_exclusions_before_cover(self):
        docs = [dict(id=d, source='ecthr_pcr', group=d, date='2001-01-02' if d == 'z' else '2001-01-01',
                     split='train') for d in 'apqnxz']
        query = dict(id='q', source='ecthr_pcr', split='train', text='text', eligible=True, date='2001-01-02',
                     positive_ids=['a'], excluded_ids=['x'], source_document_id='p')
        args = dict(documents=docs, queries=[query], document_ids=list('apqnxz'), sources=['ecthr_pcr'],
                    updates=4, batch_size=1, minimum_pool=2, seed=4)
        rows, _, _ = recorded(args)
        self.assertEqual([r['document_ids'] for r, *_ in rows], [['a', 'n']] * 4)
        query['positive_ids'] = ['z']
        with self.assertRaises(ValueError):
            generate(**args)

    def test_invalid_schedules_and_misreported_origins(self):
        for change in (dict(seed=-1), dict(updates=True), dict(minimum_pool=9), dict(batch_size=4),
                       dict(minimum_pool=0), dict(seed=2**32), dict(queries=example()['queries'][:2])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                generate(**dict(example(), **change))
        data = generate(**example())[0]
        for path, key, value in [((), 'cover_steps', 0), (('columns',), 'fill', 999),
                                 (('sources', 'fiqa'), 'without_fill', 25), (('sources', 'mldr_en'), 'cover', -1)]:
            altered = deepcopy(data)
            item = altered
            for name in path:
                item = item[name]
            item[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                analyze(altered)

    def test_replay_checks_saved_pool_counts(self):
        args = example()
        rows, data, _ = recorded(args)
        logs = []
        for row, _, _ in rows:
            counts = row['effective_assumed_negatives_per_query']
            logs.append(dict(row, effective_assumed_negatives=sum(counts)/len(counts), next_update_lr=.01,
                             query_token_presentations=40, document_token_presentations=200, leaf_presentations=20))
        del args['seed']
        ref = api['exposure'].measure(**args, masked=logs, fresh=logs)
        report = analyze(data, ref)
        self.assertIn('All sources', api['render'](report))
        altered = deepcopy(data)
        altered['sources']['fiqa']['batch'] -= 1
        with self.assertRaisesRegex(ValueError, 'exposure cells disagree'):
            analyze(altered, ref)

    def test_user_input_cli_needs_no_logs_and_leaks_no_labels(self):
        args = example()
        args['queries'][0]['text'] = 'unique-private-wording'
        with TemporaryDirectory() as name:
            root = Path(name)
            for k in ('documents', 'queries'):
                (root / f'{k}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in args.pop(k)))
            seed = args.pop('seed')
            (root / 'schedule.json').write_text(json.dumps(args))
            out = subprocess.check_output([sys.executable, '-IB', str(SCRIPT), 'generate', name, '--seed', str(seed)], timeout=15)
        self.assertNotIn(b'private-wording', out)
        self.assertNotIn(b'query_ids', out)
        self.assertNotIn(b'document_ids', out)
        self.assertEqual(json.loads(out)['columns'], dict(batch=36, cover=12, fill=36))


if __name__ == '__main__':
    unittest.main()
