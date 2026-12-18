"""Check that aggregate evidence cannot silently change units in the tables."""
from pathlib import Path
import runpy
import unittest

import numpy as np

ART = Path(__file__).resolve().parents[1] / 'artifact'
plots = runpy.run_path(str(ART / 'reader_tables.py'))
summary = runpy.run_path(str(ART / 'prediction_audit.py'))['summarize']


def observations():
    # The small stratum is much harder; averaging the two means is wrong.
    x = np.ones((200, 8, 6))
    x[:-1, :, 0] = .25
    x[-1, :, 0] = 1.25
    lengths = np.array([16]*199 + [5])
    margin = np.array([.5]*26 + [0.]*133 + [-.5]*41)
    result = summary(x, lengths, margin)
    result.update(training_seed=17, windows=1600, hidden_targets=(5*199+2)*8,
                  screen=dict(retained=200, candidates=200000, positives=200, excluded_union=0,
                              unique_retained_families=200, positives_below_16=1))
    return result


class ReaderTablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.observed = observations()

    def test_loss_sign_and_link_columns(self):
        rows = plots['prediction'](self.observed)
        self.assertIn('END & 0.2550', rows['prediction'])
        self.assertIn('Trained last & 1.0000 & \\(+0.7450\\)', rows['prediction'])
        self.assertIn('All & Lower & 26 & 40 & 133', rows['link'])
        self.assertIn('All & Higher & 0 & 1 & 0', rows['link'])

    def test_counts_with_valid_margins_but_inconsistent_length_strata(self):
        data = self.observed
        key = 'prediction_by_retrieval_positive_equal_negative'
        changed = [[25, 133, 41], [0, 0, 0], [1, 0, 0]]
        with self.assertRaises(ValueError):
            plots['prediction']({**data, 'all': {**data['all'], key: changed}})

    def test_incomplete_windows_are_not_a_full_result(self):
        with self.assertRaises(ValueError):
            plots['prediction']({**self.observed, 'windows': 1599})


if __name__ == '__main__':
    unittest.main()
