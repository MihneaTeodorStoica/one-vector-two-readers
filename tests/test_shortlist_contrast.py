"""Constructed one-positive rank histograms only; run with python -IB."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from math import log2
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "artifact" / "shortlist_contrast.py"
analyze = runpy.run_path(str(SCRIPT))["analyze"]


class ShortlistContrastTest(unittest.TestCase):
    def test_inclusion_and_ranking_effects_compete(self):
        rows = [
            [3, 1, 3], [2, 11, 12], [1, 10, 10], [1, 3, 0],
            [1, 11, 0], [1, 0, 1], [2, 0, 12], [1, 0, 0],
        ]
        result = analyze(rows, 12, draws=17)
        self.assertEqual(result["n"], 12)
        self.assertAlmostEqual(result["base"]["ndcg10"], (3.5 + 1 / log2(11)) / 12)
        self.assertAlmostEqual(result["challenger"]["ndcg10"], (2.5 + 1 / log2(11)) / 12)
        self.assertEqual(result["base"]["recall"], 8 / 12)
        self.assertEqual(result["challenger"]["recall"], 9 / 12)
        self.assertEqual(result["delta"], {"ndcg10": -1 / 12, "recall": 1 / 12})
        self.assertEqual(result["ndcg10_outcomes"], {"wins": 1, "losses": 4, "ties": 7})
        self.assertEqual(result["ndcg10_loo"], [-2 / 11, -0.5 / 11])
        for name, count, ndcg, recall in [
            ("both", 6, -1.5, 0), ("base_only", 2, -0.5, -2),
            ("challenger_only", 3, 1, 3), ("neither", 1, 0, 0),
        ]:
            self.assertEqual(result["strata"][name], {
                "n": count,
                "ndcg10_contribution": ndcg / 12,
                "recall_contribution": recall / 12,
            })

    def test_split_permutation_preserves_intervals(self):
        split = iter([[1, 2, 0], [1, 3, 4], [3, 0, 2], [2, 2, 0], [1, 0, 2]])
        folded = [[4, 0, 2], [3, 2, 0], [1, 3, 4]]
        self.assertEqual(analyze(split, 4, draws=1031), analyze(folded, 4, draws=1031))

    def test_swapping_arms_reverses_paired_effects(self):
        rows = [[3, 0, 1], [1, 3, 0], [1, 2, 1]]
        forward = analyze(rows, 3, draws=7)
        reverse = analyze([[k, c, b] for k, b, c in rows], 3, draws=7)
        self.assertEqual(forward["base"], reverse["challenger"])
        self.assertEqual(forward["challenger"], reverse["base"])
        for metric in ("ndcg10", "recall"):
            self.assertEqual(forward["delta"][metric], -reverse["delta"][metric])
        self.assertEqual(reverse["ndcg10_outcomes"], {"wins": 1, "losses": 4, "ties": 0})
        self.assertEqual(reverse["ndcg10_loo"], [-x for x in reversed(forward["ndcg10_loo"])])

    def test_all_ties_including_distinct_below_cutoff_ranks(self):
        result = analyze([[2, 0, 0], [2, 1, 1], [3, 12, 11]], 12, draws=23)
        self.assertEqual(result["ndcg10_outcomes"], {"wins": 0, "losses": 0, "ties": 7})
        self.assertEqual(result["strata"]["both"]["n"], 5)
        self.assertEqual(result["bootstrap"]["ndcg10_ci95"], [0, 0])
        self.assertEqual(result["bootstrap"]["recall_ci95"], [0, 0])
        self.assertEqual(result["ndcg10_loo"], [0, 0])

    def test_single_query_at_depth_one(self):
        result = analyze([[1, 0, 1]], 1, draws=1, seed=0)
        self.assertEqual(result["delta"], {"ndcg10": 1, "recall": 1})
        self.assertEqual(result["bootstrap"]["ndcg10_ci95"], [1, 1])
        self.assertEqual(result["bootstrap"]["recall_ci95"], [1, 1])
        self.assertIsNone(result["ndcg10_loo"])

    def test_invalid_rows(self):
        cases = [None, [], [[1, 0]], [[1, 0, 0, 1]], [None]]
        cases.extend([[k, 0, 0]] for k in (0, -1, True, 1.0, "1"))
        for rank in (-1, 4, 1.0, False, None):
            cases.extend(([[1, rank, 1]], [[1, 1, rank]]))
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze(rows, 3, draws=1)

    def test_invalid_axes(self):
        for key in ("depth", "draws", "seed"):
            for value in (True, 1.0, -1, "1", None, 0):
                if key == "seed" and value == 0:
                    continue
                options = {"depth": 2, "draws": 1, key: value}
                with self.subTest(**options), self.assertRaisesRegex(ValueError, key):
                    analyze([[1, 1, 0]], **options)

    def test_cli_shared_multinomial_draws_and_linear_percentiles(self):
        import numpy as np

        # Sorted cells: (0,1), (1,0), (1,3), (3,3). Hand-compute paired
        # resample means and interpolate the two endpoints among 11 draws.
        draws = np.random.Generator(np.random.PCG64(23)).multinomial(5, [0.2, 0.2, 0.4, 0.2], 11)
        ndcg = sorted((a - b - c / 2) / 5 for a, b, c, _ in draws)
        recall = sorted((a - b) / 5 for a, b, _, _ in draws)
        data = {"depth": 3, "rows": [[1, 3, 3], [2, 1, 3], [1, 0, 1], [1, 1, 0]]}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "histogram.json"
            source.write_text(json.dumps(data), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-IB", str(SCRIPT), str(source), "--draws", "11", "--seed", "23"],
                capture_output=True, text=True, check=True,
            )
        result = json.loads(proc.stdout)
        self.assertEqual(result["delta"], {"ndcg10": -0.2, "recall": 0})
        for key, values in (("ndcg10_ci95", ndcg), ("recall_ci95", recall)):
            low, high = result["bootstrap"][key]
            self.assertAlmostEqual(low, 0.75 * values[0] + 0.25 * values[1])
            self.assertAlmostEqual(high, 0.25 * values[9] + 0.75 * values[10])


if __name__ == "__main__":
    unittest.main()
