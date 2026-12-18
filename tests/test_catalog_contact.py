from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'catalog_contact.py'
api = runpy.run_path(str(SCRIPT))
measure = api['measure']
analyze = api['analyze']


def update(step, ids):
    def matrix(first, second):
        return np.array([[i in group for i in ids] for group in (first, second)])

    def digest(x):
        shape = json.dumps(list(x.shape), separators=(',', ':')).encode()
        return hashlib.sha256(shape + np.packbits(x).tobytes()).hexdigest()

    # A and T each play both roles in a single batch. B is a wording-union
    # positive for one query and explicitly excluded for the other.
    positive = matrix('AB', 'T')
    allowed = matrix('ABDTL', 'TADL')
    n = (allowed & ~positive).sum(1)
    return dict(step=step, query_ids=['a', 't'], document_ids=list(ids), candidate_count=len(ids),
                effective_assumed_negatives_per_query=n.tolist(), effective_assumed_negatives=float(n.mean()),
                document_token_presentations=30, query_token_presentations=7, leaf_presentations=12,
                positive_mask_sha256=digest(positive), allowed_mask_sha256=digest(allowed), next_update_lr=0.01)


def inputs():
    ids = list('ABSEDTLNUC')
    docs = [dict(id=d, group='A' if d == 'S' else d, source='mldr_en', split='train') for d in ids]
    q = dict(split='train', source='mldr_en', eligible=True)
    queries = [dict(q, id='a', text='Thing', positive_ids=['A'], excluded_ids=['E']),
               dict(q, id='b', text='  THING', positive_ids=['B']),
               dict(q, id='t', text='other', positive_ids=['T'], excluded_ids=['E', 'B', 'S'])]
    rows = [update(1, 'ABSEDT'), update(2, 'TLBADS')]
    schedule = dict(document_ids=ids, sources=['mldr_en'], updates=2, batch_size=2, minimum_pool=6)
    return dict(documents=docs, queries=queries, masked=rows, fresh=deepcopy(rows), schedule=schedule,
                spans=[dict(step=1, document_ids=['N', 'A']), dict(step=2, document_ids=['N', 'C'])],
                pretrain_updates=2, spans_per_update=2, prefix=1, candidate_ids=ids[:-1]+['gold'], target_ids=['gold'])


def screen(n=9):
    return dict(schema='catalog_overlap/1', queries=1, candidates=n+1, excluded=n)


class CatalogContactTests(unittest.TestCase):
    def test_pool_is_not_loss_and_negative_is_not_complement_of_any_positive(self):
        contact, counts = measure(**inputs())
        report = analyze(contact, counts, screen())
        self.assertEqual(report['pretrained'], 3)
        early, late = report['checkpoints'].values()
        self.assertEqual(early['all'], dict(shared=9, pretrained=2, pooled=6, pooled_only=2, allowed=4,
                         positive=3, negative=3, both=2, pretrained_only=1, either=5, neither=4))
        self.assertEqual(late['all'], dict(shared=9, pretrained=2, pooled=7, pooled_only=2, allowed=5,
                         positive=3, negative=4, both=2, pretrained_only=1, either=6, neither=3))
        self.assertEqual(late['linked']['both'], 2)
        self.assertEqual(late['unlinked']['negative'], 2)
        self.assertIn([1, False, False, 'absent', 'negative'], contact['rows'])
        self.assertIn([1, True, False, 'positive', 'positive'], contact['rows'])
        self.assertIn([2, False, False, 'pool_only', 'pool_only'], contact['rows'])
        self.assertIn(' & All & -- & 2 & 2 & 1 & 2 & 2 & 9', api['render'](report))
        repeated = inputs()
        for arm in ('masked', 'fresh'):
            repeated[arm][1] = update(2, 'ABSEDT')
        unchanged, counts = measure(**repeated)
        compact = api['render'](analyze(unchanged, counts, screen()))
        self.assertIn('1 / 2', compact)
        self.assertEqual(compact.count(' & All &'), 1)

    def test_no_intersection_keeps_both_windows_and_zero_strata(self):
        args = inputs()
        args['candidate_ids'] = ['gold']
        data, counts = measure(**args)
        report = analyze(data, counts, screen(0))
        self.assertEqual(data['rows'], [])
        self.assertEqual(list(report['checkpoints']), [1, 2])
        self.assertTrue(all(v == 0 for groups in report['checkpoints'].values()
                            for row in groups.values() for v in row.values()))

    def test_stops_on_unproved_trajectory_or_axis(self):
        for case in ('gold', 'unknown', 'duplicate', 'short', 'gap', 'repeat', 'outside', 'prefix', 'pair', 'mask'):
            args = inputs()
            if case == 'gold':
                args['target_ids'] = ['A']
            elif case == 'unknown':
                args['target_ids'] = ['missing']
            elif case == 'duplicate':
                args['candidate_ids'].append('A')
            elif case == 'short':
                args['spans'].pop()
            elif case == 'gap':
                args['spans'][1]['step'] = 3
            elif case == 'repeat':
                args['spans'][0]['document_ids'] = ['N', 'N']
            elif case == 'outside':
                args['spans'][0]['document_ids'][1] = 'gold'
            elif case == 'prefix':
                args['prefix'] = 2
            elif case == 'pair':
                args['fresh'].pop()
            else:
                for name in ('fresh', 'masked'):
                    args[name][1]['allowed_mask_sha256'] = '0'*64
            with self.subTest(case=case), self.assertRaises(ValueError):
                measure(**args)

    def test_rejects_impossible_joint_rows_and_inconsistent_margins(self):
        for case in ('late', 'positive', 'unknown', 'weights', 'duplicate', 'catalog', 'coverage', 'pretrain', 'steps'):
            data, counts = measure(**inputs())
            overlap = screen()
            row = next(r for r in data['rows'] if r[3] == 'both')
            if case == 'late':
                row[-1] = 'positive'
            elif case == 'positive':
                row[1] = False
            elif case == 'unknown':
                row[-1] = 'pending'
            elif case == 'weights':
                row[0] = True
            elif case == 'duplicate':
                pooled = next(r for r in data['rows'] if r[3] == 'pool_only')
                pooled[0] = 1
                data['rows'].append(pooled)
            elif case == 'catalog':
                overlap['excluded'] += 1
            elif case == 'coverage':
                row[0] += 1
            elif case == 'pretrain':
                data['pretrained'] = 4
            else:
                data['updates'] += 1
            with self.subTest(case=case), self.assertRaises(ValueError):
                analyze(data, counts, overlap)

    def test_cli_measures_and_replays_aggregates_without_identifiers(self):
        args = inputs()
        data, counts = measure(**args)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            for k in ('documents', 'queries', 'masked', 'fresh', 'spans'):
                (path/(k+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in args.pop(k)))
            for k, obj in [('schedule', args.pop('schedule')), ('catalog', args), ('overlap', screen()), ('exposure', counts)]:
                (path/(k+'.json')).write_text(json.dumps(obj))
            cmd = [sys.executable, '-IB', str(SCRIPT)]
            raw = subprocess.check_output([*cmd, 'measure', path])
            self.assertEqual(json.loads(raw), data)
            self.assertNotIn(b'gold', raw)
            (path/'contact.json').write_bytes(raw)
            replay = [*cmd, 'replay', path]
            self.assertEqual(json.loads(subprocess.check_output(replay))['checkpoints']['2']['all']['either'], 6)
            table = path/'contact.tex'
            subprocess.check_output([*replay, '--write', table])
            self.assertEqual(table.read_text().count(' & All &'), 2)
            self.assertIn(' & All & -- & 2 & 2 & 1 & 2 & 2 & 9', table.read_text())
            subprocess.check_output([*replay, '--check', table])
            table.write_text('stale')
            for flag in ('--check', '--write'):
                p = subprocess.run([*replay, flag, table], capture_output=True)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(table.read_text(), 'stale')
