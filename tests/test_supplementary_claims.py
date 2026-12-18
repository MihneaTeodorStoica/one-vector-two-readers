"""Edge cases for the two historical timing reductions and receipt custody."""

import hashlib
from pathlib import Path
import runpy
import tempfile
import unittest

check = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'supplementary_claims.py'))


class HistoricalClaimsTest(unittest.TestCase):
    def test_group_order_not_visit_order_controls_pairing(self):
        trials = [[g, j, {mode: [100*g+10+j, 5, 5] for mode in check['MODES']}]
                  for j in (1, 0) for g in reversed(range(8))]
        groups = check['lexical_groups'](trials)
        self.assertEqual(groups['stock'][3], [310, 311])
        with self.assertRaisesRegex(ValueError, 'lexical trial'):
            check['lexical_groups'](trials[:-1] + [trials[3]])
        trials[0][2]['stock'][2] = 4
        with self.assertRaisesRegex(ValueError, 'lexical trial'):
            check['lexical_groups'](trials)

    def test_no_replacement_of_a_complete_process_by_an_interruption_or_duplicate(self):
        records = [dict(profile=p, repeat=i, warmup_queries=10, timed_queries=190,
                        search_ms_p50=10+i, search_ms_p95=20+i) for p in check['PROFILES'] for i in (2, 3, 1)]
        source = dict(complete_pairs=[1, 2, 3], predecessor_sha256='e'*64,
                      interrupted={'result_present': False}, records=records)
        self.assertEqual(check['dense_trials'](source)['k2_fp16'][0], [10, 190, 11, 21])
        with self.assertRaisesRegex(ValueError, 'interruption'):
            check['dense_trials']({**source, 'interrupted': {'result_present': True}})
        records[-1]['repeat'] = 3
        with self.assertRaisesRegex(ValueError, 'repeat identities'):
            check['dense_trials'](source)

    def test_cross_run_difference_is_reported_but_display_agreement_alone_is_insufficient(self):
        old = {'E5.1.nDCG@10': 0.5659878691075904, 'E5.2.nDCG@10': 0.5621737646006529}
        scores = [0.5659878691075902, 0.5621737646006529]
        compare = check['dense_differences']
        self.assertEqual(compare({'dense': scores}, old), [-2**-53, 0.0])
        with self.assertRaisesRegex(ValueError, 'E5.2 dense baseline'):
            compare({'dense': [scores[0], scores[1] + 1e-10]}, old)
        with self.assertRaisesRegex(ValueError, 'E5.1 dense baseline'):
            compare({'dense': [0.500000500000001, scores[1]]}, {**old, 'E5.1.nDCG@10': 0.500000499999999})

    def test_substituted_receipt_is_not_accepted_under_a_digest_name(self):
        with tempfile.TemporaryDirectory() as d:
            digest = hashlib.sha256(b'{"timed":190}').hexdigest()
            p = Path(d) / digest
            p.write_bytes(b'{"timed":191}')
            with self.assertRaisesRegex(ValueError, digest):
                check['pinned'](p, digest)
