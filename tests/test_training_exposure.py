from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import unittest

import numpy as np


api = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'training_exposure.py'))
measure = api['measure']
analyze = api['analyze']


def matrix_digest(matrix):
    shape = json.dumps(list(matrix.shape), separators=(',', ':')).encode()
    return hashlib.sha256(shape + np.packbits(matrix).tobytes()).hexdigest()


def update(qids, ids, positives, allowed, step=1):
    def mask(rows):
        return np.array([[d in row for d in ids] for row in rows])
    pos, ok = mask(positives), mask(allowed)
    n = (ok & ~pos).sum(1)
    return dict(step=step, query_ids=qids, document_ids=ids, candidate_count=len(ids),
                effective_assumed_negatives_per_query=n.tolist(), effective_assumed_negatives=float(n.mean()),
                positive_mask_sha256=matrix_digest(pos), allowed_mask_sha256=matrix_digest(ok),
                document_token_presentations=100, query_token_presentations=20, leaf_presentations=30, next_update_lr=.01)


def fixture():
    ids = ['a', 'b', 'sibling', 'q', 'link', 'omit', 'n', 'j', 'm', 'z', 'y']
    docs = [dict(id=d, group='a' if d == 'sibling' else d, split='train',
                 source='mldr_en' if d in ('m', 'z', 'y') else 'fiqa') for d in ids + ['outside']]
    query = dict(source='fiqa', split='train', eligible=True, text='Straße  two')
    queries = [dict(query, id='q', positive_ids=['a'], source_document_id='link', excluded_ids=['omit']),
               # Not eligible for sampling but contributes a within-pool label.
               dict(query, id='partial', text='  STRASSE\tTWO', positive_ids=['b', 'outside']),
               dict(query, id='other', text='unrelated', positive_ids=['j']),
               dict(query, id='r', source='mldr_en', positive_ids=['m'])]
    row = update(['q', 'r'], ids, [['a', 'b'], ['m']], [['a', 'b', 'n', 'j'], ['m', 'z', 'y']])
    return dict(documents=docs, queries=queries, document_ids=ids, sources=['fiqa', 'mldr_en'], updates=1,
                batch_size=2, minimum_pool=10, masked=[deepcopy(row)], fresh=[deepcopy(row)])


class ExposureTest(unittest.TestCase):
    def test_population_before_subset_and_source_specific_counts(self):
        data = measure(**fixture())
        self.assertNotIn('Straße', json.dumps(data, ensure_ascii=False))
        self.assertNotIn('partial', json.dumps(data))
        report = analyze(data)
        q = report['sources']['fiqa']
        self.assertEqual((q['eligible'], q['seen'], q['presentations']), (2, 1, 1))
        self.assertEqual(q['cells'], dict(other_source=3, excluded=3, sibling=1, original=1, additional=1, assumed_negative=2))
        self.assertEqual(report['sources']['mldr_en']['cells']['additional'], 0)
        all_rows = report['overall']
        self.assertEqual((all_rows['presentations'], all_rows['total'], all_rows['documents']), (2, 22, 11))
        self.assertEqual((all_rows['unlinked'], all_rows['unlinked_negative']), (7, 3))
        self.assertEqual(all_rows['cells']['assumed_negative'], 4)

    def test_distinct_coverage_and_nearest_rank_on_variable_batches(self):
        args = fixture()
        more = update(['other', 'r'], args['document_ids'][:-1], [['j'], ['m']],
                      [args['document_ids'][:8], ['m', 'z']], 2)
        args['updates'] = 2
        for key in ('masked', 'fresh'):
            args[key].append(more)
        report = analyze(measure(**args))
        self.assertEqual(report['pools'], {10: 1, 11: 1})
        self.assertEqual(report['overall']['quantiles'], [1, 2, 7])
        self.assertEqual(report['overall']['mean'], 3)
        self.assertEqual(report['overall']['total'], 42)
        self.assertEqual(report['sources']['mldr_en']['seen'], 1)
        self.assertEqual(report['sources']['mldr_en']['presentations'], 2)
        self.assertIn('1--7', api['render'](report))

    def test_iso_cutoff_is_strict_and_original_never_silently_removed(self):
        ids = ['before', 'other', 'same', 'after']
        docs = [dict(id=d, group=d, source='ecthr_pcr', split='train', date=f'2010-01-0{i}')
                for i, d in enumerate(ids, 1)]
        q = dict(id='q', source='ecthr_pcr', split='train', eligible=True, text='case',
                 date='2010-01-03', positive_ids=['before'])
        log = update(['q'], ids, [['before']], [['before', 'other']])
        args = dict(documents=docs, document_ids=ids, sources=['ecthr_pcr'], queries=[q],
                    masked=[log], fresh=[log], batch_size=1, updates=1, minimum_pool=4)
        counts = analyze(measure(**args))['overall']['cells']
        self.assertEqual((counts['excluded'], counts['assumed_negative']), (2, 1))
        q['positive_ids'] = ['same']
        with self.assertRaisesRegex(ValueError, 'inadmissible'):
            measure(**args)
        q['positive_ids'] = ['before']
        del docs[1]['date']
        with self.assertRaisesRegex(ValueError, 'date'):
            measure(**args)

    def test_augmented_positive_cannot_override_an_exclusion(self):
        args = fixture()
        args['queries'][0]['excluded_ids'].extend(['b', 'sibling'])
        row = update(['q', 'r'], args['document_ids'], [['a'], ['m']], [['a', 'n', 'j'], ['m', 'z', 'y']])
        args.update(masked=[row], fresh=[row])
        counts = analyze(measure(**args))['sources']['fiqa']['cells']
        self.assertEqual((counts['excluded'], counts['sibling'], counts['additional']), (5, 0, 0))

    def test_identical_corruptions_fail_even_when_the_arms_match(self):
        for change in ({'positive_mask_sha256': '0'*64}, {'allowed_mask_sha256': '0'*64},
                       {'effective_assumed_negatives_per_query': [1, 3]}, {'effective_assumed_negatives': 2.5},
                       {'query_ids': ['r', 'q']}, {'query_ids': ['q', 'q']}, {'query_ids': ['q', 'partial']},
                       {'next_update_lr': float('nan')}, {'candidate_count': True}, {'step': 2}):
            args = fixture()
            for k in ('masked', 'fresh'):
                args[k][0].update(change)
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                measure(**args)

    def test_rejects_missing_positives_duplicate_ids_and_wrong_bit_order(self):
        for which in ('missing', 'duplicate', 'swapped', 'unbound'):
            args = fixture()
            for key in ('masked', 'fresh'):
                row = args[key][0]
                docs = row['document_ids']
                if which == 'missing':
                    docs.remove('b')
                    row['candidate_count'] -= 1
                elif which == 'duplicate':
                    docs[-1] = docs[0]
                elif which == 'swapped':
                    docs[0], docs[-1] = docs[-1], docs[0]
                else:
                    docs[-1] = 'outside'
            with self.subTest(which=which), self.assertRaises(ValueError):
                measure(**args)

    def test_requires_full_paired_contiguous_trajectories(self):
        for which in ('truncated', 'missing', 'extra', 'duplicate', 'order', 'rate', 'digest'):
            args = fixture()
            if which == 'truncated':
                args['updates'] = 2
            elif which == 'missing':
                args['masked'] = []
            elif which in ('extra', 'duplicate'):
                args['updates'] = 1 if which == 'extra' else 2
                for key in ('masked', 'fresh'):
                    args[key] *= 2
            elif which == 'order':
                args['fresh'][0]['document_ids'].reverse()
            elif which == 'rate':
                args['fresh'][0]['next_update_lr'] = .02
            else:
                args['fresh'][0]['allowed_mask_sha256'] = 'a'*64
            with self.subTest(which=which), self.assertRaises(ValueError):
                measure(**args)

    def test_no_ineligible_families_or_cross_source_positives(self):
        for which in ('family', 'self', 'permission', 'split', 'cross', 'duplicate'):
            args = fixture()
            if which == 'family':
                args['documents'][-1]['group'] = 'a'
            elif which == 'self':
                args['queries'][0]['positive_ids'] = ['q']
            elif which == 'permission':
                args['queries'][1]['fit_admission'] = False
            elif which == 'split':
                args['queries'][1]['split'] = 'dev'
            elif which == 'cross':
                args['queries'][1]['positive_ids'] = ['m', 'outside']
            else:
                args['queries'].append(args['queries'][0])
            with self.subTest(which=which), self.assertRaises(ValueError):
                measure(**args)

    def test_unused_source_retains_zero_exposures_and_no_quantiles(self):
        args = fixture()
        args['sources'].append('narrativeqa')
        args['documents'].append(dict(id='story', group='book', split='train', source='narrativeqa'))
        args['document_ids'].append('story')
        args['queries'].append(dict(id='ask', text='book', positive_ids=['story'], split='train',
                                    source='narrativeqa', eligible=True))
        report = analyze(measure(**args))['sources']['narrativeqa']
        self.assertEqual((report['eligible'], report['seen'], report['total']), (1, 0, 0))
        self.assertEqual((report['mean'], report['quantiles']), (None, []))

    def test_rejects_ambiguous_or_nonfinite_records(self):
        for raw in ('{"step":1,"step":2}', '{"step":1e309}', '{"step":NaN}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                api['parse'](raw)

    def test_public_replay_rejects_inconsistent_denominators(self):
        for which in ('unlinked', 'hist', 'pooled', 'cells', 'covered', 'duplicate'):
            data = measure(**fixture())
            source = data['sources']['fiqa']
            if which == 'unlinked':
                source['unlinked_negative'] = 3
            elif which == 'hist':
                source['negatives'] = [[3, 1]]
            elif which == 'pooled':
                data['pools'] = [[11, 2]]
            elif which == 'cells':
                source['cells']['other_source'] += 1
            elif which == 'covered':
                source['seen'] = 2
            else:
                source['negatives'] *= 2
            with self.subTest(which=which), self.assertRaises(ValueError):
                analyze(data)
