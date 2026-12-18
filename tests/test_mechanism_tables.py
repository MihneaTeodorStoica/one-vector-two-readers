"""Check signs, exposure and coupled comparisons in the report tables."""

from pathlib import Path
import runpy
import unittest

import numpy as np

report = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/mechanism_tables.py'))
summary, readers = report['assignment'], report['readers']


def prediction():
    n = 3
    costs, exposure = {}, {}
    for key in summary.COHORTS:
        x = np.full((n, 4, 6, 2), .5)
        x[:, :, 0] = [.4, .425]
        x[:, :, 2] = [.25, .375] if key == 'long64' else [.3, .375]
        costs[key] = x
        exposure[key] = dict(documents=n, windows=4*n, hidden_targets=n*(80 if key == 'long64' else 20),
                             single_target_windows=0, hidden_checks=n)
    frames = dict(short=n, medium=n, long=n)
    return dict(statistics=summary.summarize(costs, draws=11), exposure=exposure,
                screen=dict(eligible=frames, sampled=frames, candidates=20, excluded=11))


class ReportTest(unittest.TestCase):
    def test_loss_gap_is_not_the_assignment_component(self):
        rows = report['assignment_rows'](prediction())
        effects = rows['effects'].splitlines()
        by_method = {line.split(' & ')[0]: line for line in effects}
        self.assertIn(r'\(+0.150000\) & \(+0.050000\)', by_method[r'\(L_E-L_P\)'])
        self.assertIn(r'\(+0.100000\) & \(+0.050000\)', by_method[r'\(G_P-G_E\)'])
        self.assertIn(r'\(+0.050000\) & \(+0.000000\)', by_method[r'\(U_E-U_P\)'])
        self.assertIn('Long 64 & 3 & 3 & 12 & 240 & 0', rows['exposure'])

    def test_inconsistent_pairs_and_placement_are_not_printed(self):
        for path, replacement in [
            (('statistics', 'long64_minus_long16', 'documents'), 2),
            (('statistics', 'long16', 'conditions', 'positions', 'G'), -.075),
            (('statistics', 'short', 'contrasts', 'L_E-L_P', 'simultaneous_ci95'), [.1, .2]),
            (('exposure', 'short', 'single_target_windows'), 4),
            (('exposure', 'long64', 'hidden_targets'), 60),
        ]:
            data = target = prediction()
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                report['assignment_rows'](data)

    def test_full_rank_replay_keeps_position_minus_end_orientation(self):
        ranks = [0] * len(readers.COLUMNS)
        ranks[readers.COLUMNS['positions', 'identity']] = 1
        rows = [[200, ranks]]
        sources = {'mldr_en': 7254, 'others': 31360}
        fit = dict(training_queries=38614, positive_pairs=47832, excluding_target_queries=31360,
                   dimension=768, seed=20261216, shuffled_shared_positive=0)
        screen = dict(remaining=sources, retained=38614, retained_links=47832, documents=32825,
                      queries_by_source=sources, removed={}, population=38614)
        data = dict(schema='mechanism_readers/1', training_seed=17, training=sources, training_documents=32825,
                    training_positives=47832, screen=screen, candidates=200000, rows=rows,
                    fits=dict.fromkeys(readers.ROOTS, fit), **readers.replay(rows))
        prior = dict(marginal={root: {'identity': [[0, 200]]} for root in ('weighted', 'fresh', 'masked')})
        displayed = report['reader_rows'](data, prior)
        self.assertIn(r'Direct & \(+1.000000\)', displayed['reader-gaps'])
        self.assertIn('P & Direct & 1.000000 & 1.000000', displayed['readers'])
        prior['marginal']['masked']['identity'] = [[0, 199], [101, 1]]
        with self.assertRaises(ValueError):
            report['reader_rows'](data, prior)


if __name__ == '__main__':
    unittest.main()
