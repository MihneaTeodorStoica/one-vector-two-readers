"""Small CPU training and selection controls. No study data or saved checkpoints."""

import hashlib
import json
from math import fsum, log2
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import torch


api = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'run_sampled.py'))


def first_pool():
    arrays, screen, docs, queries = api['example']()
    train, _, _, labels, _ = api['inputs'](arrays, screen, docs, queries)
    catalog = {d['id']: d for d in docs}
    questions = {q['id']: q for q in queries}
    positions = np.argsort(train['targets'].numpy())
    qids = train['qids'][positions[[0, 2]]].tolist()
    ids = train['ids'][[2, 4, 1, 12, 3, 0, 5]].tolist()
    # Odd-width rows test packing across a byte boundary. Target 0 shares
    # wording with target 1 and excludes 4; 3 is the sibling of target 2.
    digest = api['exposure'].digest
    row = dict(query_ids=qids, document_ids=ids, effective_assumed_negatives_per_query=[3, 4],
               positive_mask_sha256=digest(2, 7, int('0010010' '1000000', 2)),
               allowed_mask_sha256=digest(2, 7, int('1010111' '1110011', 2)))
    return row, catalog, questions, labels


class SampledTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_allowed_denominator_and_multi_positive_gradient(self):
        positive, allowed = api['masks'](*first_pool())
        logits = torch.tensor([[2., 90., 3., 80., 1., 0., -1.], [1., -1., 2., 80., 90., 0., 3.]],
                              dtype=torch.float64, requires_grad=True)
        actual = api['loss_for_pool'](torch.eye(2, dtype=logits.dtype), logits.T, positive, allowed, 1.)
        expected = (logits[0, [0, 2, 4, 5, 6]].logsumexp(0) - logits[0, [2, 5]].logsumexp(0)
                    + logits[1, [0, 1, 2, 5, 6]].logsumexp(0) - logits[1, 0]) / 2
        torch.testing.assert_close(actual, expected)
        gradient, = torch.autograd.grad(actual, logits)
        reference, = torch.autograd.grad(expected, logits)
        torch.testing.assert_close(gradient, reference)
        self.assertTrue((gradient[positive] < 0).all())
        self.assertEqual(gradient[~allowed].count_nonzero().item(), 0)

    def test_refuse_reordered_or_miscounted_sample(self):
        row, *axes = first_pool()
        for change in (dict(document_ids=row['document_ids'][::-1]), dict(allowed_mask_sha256='0' * 64),
                       dict(effective_assumed_negatives_per_query=[4, 3])):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'mask differs|negative counts differ'):
                api['masks'](row | change, *axes)

    def test_disagreeing_question_document_and_eligibility(self):
        for change in ('query order', 'document order', 'source', 'group', 'positive', 'admission', 'counts'):
            arrays, screen, docs, queries = api['example']()
            if change == 'query order':
                queries.reverse()
            elif change == 'document order':
                docs.reverse()
            elif change == 'source':
                screen['sources'][1] = 'other'
            elif change == 'group':
                docs[1]['group'] = 'another'
            elif change == 'positive':
                queries[0]['positive_ids'] = queries[1]['positive_ids']
            elif change == 'admission':
                queries[0]['fit_admission'] = False
            else:
                docs[0]['counts'] = [1]
            with self.subTest(change=change), self.assertRaises(ValueError):
                api['inputs'](arrays, screen, docs, queries)

    def test_no_family_or_text_leakage_across_splits(self):
        for field in ('group', 'text_sha256'):
            arrays, screen, docs, queries = api['example']()
            screen['train_' + field][2] = screen['dev_' + field][2]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'identity overlap'):
                api['inputs'](arrays, screen, docs, queries)

    def test_no_shortened_internal_chunks_or_synthetic_windows(self):
        data = api['example']()
        data[0]['train_counts'][0] = 100
        with self.assertRaisesRegex(ValueError, 'complete consecutive leaf counts'):
            api['experiment'](*data)
        arrays, screen, docs, queries = api['example']()
        for i, d in enumerate(docs):
            d['group'] = screen['train_group'][i] = d['source']
        with self.assertRaisesRegex(ValueError, 'distinct eligible families'):
            api['experiment'](arrays, screen, docs, queries)

    def test_feature_replacement_invalidates_screen(self):
        arrays, screen, docs, queries = api['example']()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / 'features.npz'
            np.savez(path, **arrays)
            np.savez(directory / 'screen.npz', **screen, features_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for name, rows in [('documents', docs), ('queries', queries)]:
                (directory / (name + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in rows))
            data, _ = api['supplied'](directory)
            train, _, _, labels, _ = api['inputs'](*data)
            self.assertEqual(len(labels), len(train['qids']))
            arrays['train_queries'][0] *= -1
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, 'screen does not identify'):
                api['supplied'](directory)

    def test_score_ties_prefer_descending_ids_not_catalog_order(self):
        leaves = torch.eye(4)
        dev = dict(ids=np.array(['a', 'z', 'b', 'k']), queries=leaves[[0, 0, 1]], targets=torch.tensor([0, 1, 3]),
                   rows=[dict(leaves=leaves[[i]], counts=torch.ones(1)) for i in [0, 0, 0, 1]])
        identity = torch.nn.Identity()
        mean = api['run_pair'].build_model('weighted', dim=4)
        np.testing.assert_array_equal(api['ranks'](dev, mean, identity, identity), [3, 1, 1])

    def test_zero_excluded_earliest_tie_and_independent_choices(self):
        fresh = {step: np.array([3, 11]) for step in range(40, 0, -4)}
        fresh.update({0: np.array([1, 1]), 1: np.array([1, 11]), 8: np.array([11, 1])})
        masked = fresh.copy()
        masked[12] = np.array([1, 3])
        masked[40] = np.array([11, 11])
        result = api['compare']({'fresh': fresh, 'masked': masked}, 11)
        self.assertEqual(result['selected_steps'], {'fresh': 1, 'masked': 12})
        self.assertEqual(result['selected']['masked_minus_fresh'], .25)
        self.assertEqual(result['final']['masked_minus_fresh'], -.25)
        self.assertEqual(result['selected']['paired_counts'], [[1, 1, 1], [1, 11, 3]])

    def test_dev_targets_do_not_feed_back_into_either_fit(self):
        data = api['example']()
        state = torch.get_rng_state()
        a = api['experiment'](*data, seed=2**32-1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        data[0]['dev_targets'] = np.roll(data[0]['dev_targets'], 1)
        b = api['experiment'](*data, seed=2**32-1)
        self.assertEqual(a['pretraining'], b['pretraining'])
        self.assertEqual(a['retrieval'], b['retrieval'])
        self.assertNotEqual(a['ndcg10'], b['ndcg10'])
        self.assertEqual(a['pretraining']['overall']['predictions'], 4 * (30 * 5 + 10 * 20))
        self.assertEqual(a['retrieval']['overall']['draws'], 160)
        self.assertGreater(a['retrieval']['overall']['positives'], 160)
        self.assertEqual(a['head_seed'], 0)
        for view in ('selected', 'final'):
            cells = a[view]['paired_counts']
            self.assertEqual(sum(row[0] for row in cells), a['dev_queries'])
            for index, key in [(1, 'fresh'), (2, 'masked')]:
                value = fsum(row[0] / log2(1 + row[index]) for row in cells if row[index] <= 10)
                self.assertAlmostEqual(value / a['dev_queries'], a[view][key])
        output = json.dumps(a, allow_nan=False)
        self.assertNotIn('train-d', output)
        self.assertNotIn('dev-q', output)


if __name__ == '__main__':
    unittest.main()
