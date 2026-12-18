"""Small CPU-only collection checks; no paper data or model downloads."""

from math import log2
from pathlib import Path
import runpy
import unittest

import numpy as np

runner = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'run_pair.py'))


class RunPairTest(unittest.TestCase):
    def test_exact_ties_and_restricted_membership(self):
        ids = np.array(['a', 'b', 'c', 'd'])
        scores = {k: np.array(v, dtype='f4') for k, v in {
            'fresh': [[0, 0, 0, 0], [1, 2, 0, 0], [0, 0, 2, 1]],
            'masked': [[2, 1, 0, 0], [0, -1, 0, 0], [1, 0, 2, 0]],
            'pool': [[3, 0, 1, 2], [0, 3, 2, 1], [1, 0, 2, 2]],
        }.items()}
        comparison = runner['compare'](ids, np.arange(3), scores, 2, draws=15)
        top = comparison['masked_minus_fresh']['pooled_rerank']
        # On the two exclusive hits the pooled reader ranks the target first
        # but cannot add it to the other list. In the shared case d beats c
        # on an exact tie only when d actually made the shortlist.
        self.assertEqual(top['paired_counts'], [[1, 0, 1], [1, 1, 0], [1, 2, 1]])
        self.assertAlmostEqual(top['delta']['ndcg10'], (1 - 1/log2(3)) / 3)
        self.assertEqual(top['ndcg10_outcomes'], dict(wins=2, ties=0, losses=1))
        self.assertEqual(comparison['masked_minus_fresh']['first_stage']['delta']['ndcg10'], 0.)

    def test_full_depth_recovers_pool_and_judgments_do_not_fit_models(self):
        train, dev = runner['collection'](runner['example']())
        args = dict(depth=len(dev['rows']), seed=41, pretrain_steps=2, retrieval_steps=2, draws=30)
        a = runner['experiment'](train, dev, **args)
        dev['targets'] = dev['targets'].roll(1)
        b = runner['experiment'](train, dev, **args)
        self.assertEqual(a['training'], b['training'])
        self.assertNotEqual(a['full_catalog']['pool'], b['full_catalog']['pool'])
        for result in (a, b):
            pair = result['masked_minus_fresh']['pooled_rerank']
            self.assertEqual(pair['ndcg10_outcomes']['ties'], len(dev['queries']))
            for key in ('base', 'challenger'):
                self.assertAlmostEqual(pair[key]['ndcg10'], result['full_catalog']['pool']['nDCG@10'])

    def test_incomplete_or_leaking_collections_are_rejected(self):
        data = runner['example']()
        for key, index, value in [
            ('train_document_ids', 0, data['dev_document_ids'][0]),
            ('dev_query_ids', 0, data['dev_query_ids'][1]),
            ('train_offsets', 1, 0), ('train_offsets', -1, 1), ('train_counts', 0, 0),
            ('dev_targets', 0, len(data['dev_document_ids'])), ('train_targets', 0, -1),
            ('dev_leaves', 0, 0.), ('train_queries', 1, np.nan),
        ]:
            with self.subTest(key=key, index=index), self.assertRaises(ValueError):
                bad = data[key].copy()
                bad[index] = value
                runner['collection']({**data, key: bad})

    def test_single_leaf_docs_can_be_ranked_but_not_masked(self):
        data = runner['example']()
        for split in ('dev', 'train'):
            n = len(data[split+'_document_ids'])
            data[split+'_offsets'] = np.arange(n+1)
            for key in ('leaves', 'counts'):
                data[split+'_'+key] = data[split+'_'+key][:n]
            if split == 'dev':
                _, dev = runner['collection'](data)
                self.assertTrue(all(r['leaves'].shape[0] == 1 for r in dev['rows']))
            else:
                with self.assertRaisesRegex(ValueError, 'at least two leaves'):
                    runner['collection'](data)
