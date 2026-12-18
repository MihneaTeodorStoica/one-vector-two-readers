from pathlib import Path
import runpy
import unittest

import numpy as np


module = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact' / 'checkpoint_choice.py'))
choose = module['choose']
analyze = module['analyze']


def example():
    # Fresh 10k wins by half a point in total. Omitting either query
    # where it gains half a point makes 9k win the exact tie.
    curve = []
    for step in (1, *range(1000, 10001, 1000)):
        f = {9000: .5, 10000: .5025}.get(step, 0.)
        m = .5 if step == 9000 else 0.
        curve.append({'step': step, 'fresh': f, 'masked': m, 'masked_minus_fresh': m-f})
    rows = []
    for n, rank in [(197, 3), (2, 1), (1, 0)]:
        path = [0] * (3 * 3 * 7 * 2)
        # Matched 9k and selected (fresh 10k, masked 9k); fixed rerankers.
        for a, b in [(3, 3), (1, 3), (3, 1), (rank, 3), (3 if rank else 0, 3), (1 if rank else 0, 1)]:
            path += [a, b] * 7
        rows.append([n, path])
    meta = dict(training_seed=17, queries=200, candidates=200000)
    return (dict(meta, schema='report_figures/1', trajectory=curve),
            dict(meta, schema='prefix_grid/1', rows=rows))


class CheckpointChoiceTest(unittest.TestCase):
    def test_native_selection_then_score_omitted_query_with_every_reader(self):
        report = analyze(*example())
        self.assertEqual(report['selection']['fresh']['choices'], {'9000': 2, '10000': 198})
        self.assertEqual(report['selection']['masked']['choices'], {'9000': 200})
        native, k1, bm25 = (report['readers'][k] for k in ('native', 'k1', 'bm25'))
        self.assertAlmostEqual(native['full']['gap'], -.0025)
        self.assertAlmostEqual(native['omitted']['gap'], .0025)
        self.assertAlmostEqual(k1['full']['gap'], .0025)
        self.assertAlmostEqual(k1['omitted']['gap'], -.0025)
        self.assertEqual([k1['omitted'][k] for k in ['wins', 'losses', 'ties']], [1, 2, 197])
        self.assertEqual(bm25['omitted']['wins'], 3)
        self.assertAlmostEqual(bm25['change'], .005)
        self.assertIn(r'\(+0.005000\)', module['render'](report))

    def test_one_contribution_not_whole_duplicate_group(self):
        picks, result = choose(np.array([2, 1]), {1: 4/9, 2: 2/3},
                               {1: np.array([3, 7]), 2: np.array([1, 0])})
        self.assertEqual(picks.tolist(), [2, 2])
        self.assertEqual(result['choices'], {'1': 0, '2': 3})

    def test_exact_tie_different_histograms_earliest_step(self):
        # One rank-one hit equals two rank-three hits. 11 and 0 both score zero.
        picks, result = choose(np.ones(3, dtype=int), {2: 1/3, 1: 1/3},
                               {1: np.array([1, 11, 0]), 2: np.array([3, 3, 11])})
        self.assertEqual(result['winner'], 1)
        self.assertEqual(picks.tolist(), [2, 1, 1])

    def test_unavailable_step_one_point_or_less_from_winner(self):
        for mean in [.25, .25 + 1e-3, .25 - 1e-12]:
            with self.subTest(mean=mean), self.assertRaisesRegex(ValueError, 'possible winner'):
                choose(np.array([4]), {1: mean, 2: .5}, {2: np.array([3])})
        _, audit = choose(np.array([4]), {1: .249, 2: .5}, {2: np.array([3])})
        self.assertAlmostEqual(audit['min_excluded_gap'], 1.004)
        self.assertEqual(audit['choices'], {'2': 4})

    def test_missing_rival_not_filtered_to_the_retained_grid(self):
        figures, grid = example()
        figures['trajectory'][8].update(fresh=.5, masked_minus_fresh=-.5)
        with self.assertRaisesRegex(ValueError, 'possible winner'):
            analyze(figures, grid)

    def test_wrong_seed_schedule_native_score_or_axis_rejected(self):
        for problem in ['seed', 'step', 'mean', 'count', 'support', 'nesting', 'repeated', 'winner']:
            figures, grid = example()
            row = grid['rows'][0][1]
            if problem == 'seed':
                grid['training_seed'] = 1
            elif problem == 'step':
                figures['trajectory'][4]['step'] = 5000
            elif problem == 'mean':
                figures['trajectory'][5].update(fresh=.001, masked_minus_fresh=-.001)
            elif problem == 'count':
                grid['rows'][0][0] -= 1
            elif problem == 'support':
                row[-14::2] = [0]*7
            elif problem == 'nesting':
                row[-4] = 4
            elif problem == 'repeated':
                row[-1] = 2
            else:
                grid['rows'][1][1][-42:-28:2] = [3]*7
                figures['trajectory'][-1].update(fresh=.4975, masked_minus_fresh=-.4975)
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                analyze(figures, grid)


if __name__ == '__main__':
    unittest.main()
