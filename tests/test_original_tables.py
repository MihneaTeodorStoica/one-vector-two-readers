from pathlib import Path
import runpy
import unittest

mod = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'artifact/original_tables.py'))


class HistoricalTablesTest(unittest.TestCase):
    def test_select_independently_at_the_earliest_tied_best(self):
        curve = []
        for step in (1, *range(1000, 10001, 1000)):
            masked = .5 if step in (1, 2000) else .25
            fresh = .75 if step == 10000 else .25
            curve.append(dict(step=step, masked=masked, fresh=fresh, masked_minus_fresh=masked-fresh))
        values = {'MASK.STEP.masked': 1, 'MASK.STEP.fresh': 10000, 'MASK.TRANSFER.masked': .5,
                  'MASK.TRANSFER.fresh': .75, 'MASK.TRANSFER.masked_minus_fresh': -.25,
                  'MASK.SAME_STEP.masked_higher': 2, 'MASK.SAME_STEP.masked_lower': 1, 'MASK.SAME_STEP.tied': 8}
        tex = mod['schedule'](values, curve)
        self.assertIn(r'1 & \textbf{0.500000} & 0.250000 & \(+0.250000\)', tex)
        self.assertIn(r'10,000 & 0.250000 & \textbf{0.750000} & \(-0.500000\)', tex)
        with self.assertRaises(ValueError):
            mod['schedule']({**values, 'MASK.STEP.masked': 2000}, curve)
        with self.assertRaises(ValueError):
            mod['schedule']({**values, 'MASK.TRANSFER.masked_minus_fresh': -.50}, curve)

    def test_equal_or_better_substitute_is_not_a_strict_gain(self):
        for substitute in (.19, .20):
            with self.subTest(substitute=substitute), self.assertRaises(ValueError):
                mod['display']('ROOT.CELL.1', dict(correct=.20, zero=.3, shuffled=substitute, unrelated=.4))


if __name__ == '__main__':
    unittest.main()
