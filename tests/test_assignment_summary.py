"""Synthetic window costs only; no model, documents or relevance labels."""

import json
from pathlib import Path
import runpy
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
summarize = runpy.run_path(str(ROOT / 'artifact/assignment_summary.py'))['summarize']


def _costs():
    rng = np.random.default_rng(42)
    # Deliberately not in the order of the bootstrap stream.
    costs = {}
    for name, n in [('long64', 7), ('short', 3), ('long16', 7), ('medium', 5)]:
        x = rng.integers(0, 129, (n, 4, 6, 2)) / 64
        x[:, :, 4, 1] = x[:, :, 4, 0]
        costs[name] = x
    return costs


def _contrasts(x):
    # Form each difference per window before averaging over the four windows.
    def window(row):
        (e, u), (r, _), (p, v), _, (m, _), _ = row
        return [e - p, u - v, (v - p) - (u - e), u - e, v - p, e - m, p - m, r - e]

    return np.array([np.mean([window(row) for row in doc], axis=0) for doc in x])


class AssignmentSummaryTest(unittest.TestCase):
    def test_joint_band_and_all_signed_means(self):
        costs = _costs()
        draws = 519
        result = summarize(costs, draws=draws)
        json.dumps(result, allow_nan=False)
        names = ['short', 'medium', 'long16', 'long64']
        columns = [_contrasts(costs[name]) for name in names]
        columns.append(columns[3] - columns[2])
        observed = np.concatenate([x.mean(axis=0) for x in columns])
        rng = np.random.Generator(np.random.PCG64(20261217))
        short, medium, long = [rng.integers(0, n, (draws, n)) for n in (3, 5, 7)]
        sampled = np.column_stack([x[ids].mean(axis=1) for x, ids in
                                   zip(columns, [short, medium, long, long, long], strict=True)])
        deviations = np.max(np.abs(sampled - observed), axis=1)
        width = np.percentile(deviations, 95, method='linear')
        self.assertAlmostEqual(result['simultaneous_halfwidth95'], width)
        order = ['L_E-L_P', 'U_E-U_P', 'G_P-G_E', 'G_E', 'G_P', 'L_E-L_M', 'L_P-L_M', 'L_R-L_E']
        self.assertEqual(result['contrast_order'], order)
        for name, x in zip(names + ['long64_minus_long16'], columns, strict=True):
            self.assertEqual(result[name]['documents'], len(x))
            for key, col in zip(order, x.T, strict=True):
                stat = result[name]['contrasts'][key]
                self.assertAlmostEqual(stat['mean'], col.mean())
                np.testing.assert_allclose(stat['simultaneous_ci95'], col.mean() + np.array([-width, width]))
                self.assertEqual(stat['positive_equal_negative'], [(col > 0).sum(), (col == 0).sum(), (col < 0).sum()])
        for name in names:
            for i, model in enumerate(('end', 'residual', 'positions', 'trained_last', 'visible_mean', 'nearest')):
                loss, uniform = costs[name][:, :, i].reshape(-1, 2).mean(axis=0)
                summary = result[name]['conditions'][model]
                np.testing.assert_allclose([summary[k] for k in ('L', 'U', 'G')], [loss, uniform, uniform - loss])

    def test_opposing_long_effects_set_the_joint_halfwidth(self):
        costs = _costs()
        for x in costs.values():
            x.fill(1.)
        delta = np.array([-.75, -.5, -.25, 0., .25, .5, .75])
        costs['long16'][:, :, 1, 0] += delta[:, None]
        costs['long64'][:, :, 1, 0] -= delta[:, None]
        draws = 273
        rng = np.random.Generator(np.random.PCG64(20261217))
        rng.integers(0, 3, (draws, 3))
        rng.integers(0, 5, (draws, 5))
        ids = rng.integers(0, 7, (draws, 7))
        expected = 2 * np.percentile(np.abs(delta[ids].mean(axis=1)), 95, method='linear')
        result = summarize(costs, draws=draws)
        self.assertAlmostEqual(result['simultaneous_halfwidth95'], expected)

    def test_matched_documents_cancel_and_signs_are_not_window_counts(self):
        costs = _costs()
        short = costs['short']
        short.fill(1.)
        short[0, :, 0, 0] = [.875, .875, .875, 2.]
        short[2, :, 0, 0] = .5
        costs['long64'] = costs['long16'].copy()
        result = summarize(costs, draws=17)
        effect = result['short']['contrasts']['L_E-L_P']
        self.assertEqual(effect['positive_equal_negative'], [1, 1, 1])
        self.assertEqual(effect['mean'], (.625 / 4 - .5) / 3)
        for item in result['long64_minus_long16']['contrasts'].values():
            self.assertEqual(item['positive_equal_negative'], [0, 7, 0])
            self.assertEqual(item['mean'], 0.)

    def test_reject_bad_cohorts_axes_and_costs(self):
        costs = _costs()
        x = costs['short']
        for invalid in (x[:0], x[:, :-1], x[:, :, :-1], x[..., :1], x.swapaxes(1, 2), x.astype(np.float32),
                        x.tolist(), x + np.nan, x + np.inf, x - 3, x + 3):
            with self.assertRaises(ValueError):
                summarize(dict(costs, short=invalid), draws=1)
        for invalid in (dict(costs, extra=x), dict(costs, long64=x), {k: v for k, v in costs.items() if k != 'short'}):
            with self.assertRaises(ValueError):
                summarize(invalid, draws=1)
        for draws in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                summarize(costs, draws=draws)
        x[0, :2, 0, 0] = [-1e-6, 2 + 1e-6]
        x[0, :2, 4] = [[1., 1. + 2**-50], [1., 1. - 2**-50]]
        with self.assertRaises(ValueError):
            summarize(costs, draws=1)
        x[0, :2, 4] = 1.
        result = summarize(costs, draws=1)
        self.assertEqual(result['short']['conditions']['visible_mean']['G'], 0.)


if __name__ == '__main__':
    unittest.main()
