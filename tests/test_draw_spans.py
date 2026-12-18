"""Small masks and document histories; no scientific inputs or GPU."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'artifact' / 'draw_spans.py'
api = runpy.run_path(str(SCRIPT))
generate, analyze, example = (api[k] for k in ('generate', 'analyze', 'example'))


def recorded(args):
    draws = []
    result, state = generate(**args, observe=lambda step, rows: draws.append((step, rows)))
    return draws, result, state


class MaskedDraws(unittest.TestCase):
    def test_before_step_roles_across_overlapping_windows(self):
        args = example()
        draws, data, _ = recorded(args)
        seen, hidden = set(), set()
        for phase, (lo, hi) in zip(analyze(data)['phases'], ((0, 6), (6, 10)), strict=True):
            targets, windows = set(), set()
            counts = Counter()
            for i, (step, rows) in enumerate(draws[lo:hi], lo + 1):
                self.assertEqual(step, i)
                self.assertEqual(len({r['group'] for r in rows}), 2)
                self.assertEqual(len({r['source'] for r in rows}), 1)
                for r in rows:
                    doc, start, end = r['document_id'], r['start_leaf'], r['end_leaf']
                    windows.add((doc, start, end))
                    for j in range(start, end):
                        key = doc, j
                        if j - start in r['masked_positions']:
                            counts['repeat' if key in hidden else 'context_first' if key in seen else 'unseen'] += 1
                            hidden.add(key)
                            targets.add(key)
                        seen.add(key)
            self.assertEqual([phase[k] for k in ('unseen', 'context_first', 'repeat')],
                             [counts[k] for k in ('unseen', 'context_first', 'repeat')])
            self.assertEqual((phase['phase_targets'], phase['windows']), (len(targets), len(windows)))
        summary = analyze(data)['overall']
        self.assertEqual((summary['predictions'], summary['distinct_targets'], summary['context_only']),
                         (48, len(hidden), len(seen - hidden)))
        self.assertLess(len(hidden), sum(r['phase_targets'] for r in analyze(data)['phases']))
        self.assertGreater(summary['context_first'], 0)

    def test_only_real_successors_and_exact_number_of_masks(self):
        # Repeated starts and the last position must not wrap or count twice.
        rng = np.random.default_rng(99)
        mirror = np.random.default_rng(99)
        for width, n, length in [(2, 1, 4), (7, 5, 2), (16, 5, 2), (64, 20, 2)] * 15:
            order = []
            while len(order) < n:
                i = int(mirror.integers(width))
                for j in range(i, min(width, i + length)):
                    if j not in order:
                        order.append(j)
                    if len(order) == n:
                        break
            self.assertEqual(api['mask'](rng, width, n, length), sum(2**j for j in order))
        self.assertEqual(rng.bit_generator.state, mirror.bit_generator.state)

    def test_repeated_full_document_preserves_short_last_leaf(self):
        args = example()
        args['documents'] = args['documents'][:1]
        args['schedule'].update(batch_size=1, curriculum=[dict(until_step=24, span_leaves=8)])
        draws, data, _ = recorded(args)
        phase = analyze(data)['phases'][0]
        self.assertEqual((phase['spans'], phase['windows'], phase['new_documents'], phase['new_positions']), (24, 1, 1, 8))
        self.assertEqual((phase['unseen'], phase['context_first'] + phase['repeat']), (3, 69))
        sizes = set()
        for _, (r,) in draws:
            self.assertEqual((r['start_token'], r['end_token']), (0, 30))
            self.assertEqual(r['masked_tokens'], 10 if 7 in r['masked_positions'] else 12)
            sizes.add(r['masked_tokens'])
        self.assertEqual(sizes, {10, 12})

    def test_source_support_is_by_family_not_records(self):
        args = example()
        draws, data, _ = recorded(args)
        short, long = data['phases']
        self.assertEqual(short['families'], {'x': 2, 'y': 2})
        self.assertEqual(long['families'], {'x': 2, 'y': 1})
        self.assertEqual((short['too_short'], long['too_short']), (1, 2))
        self.assertEqual({r['source'] for _, rows in draws[6:] for r in rows}, {'x'})
        args['documents'][2]['group'] = '1'
        with self.assertRaisesRegex(ValueError, 'distinct eligible families'):
            generate(**args)

    def test_member_order_is_cache_order_not_lexical(self):
        args = example()
        left = args['documents'][0]
        right = dict(left, id='Z')
        args['documents'] = [right, left]
        args['schedule']['batch_size'] = 1
        original, _, state = recorded(args)
        args['documents'].reverse()
        reverse, _, other = recorded(args)
        self.assertEqual(state, other)
        for (_, (a,)), (_, (b,)) in zip(original, reverse, strict=True):
            self.assertEqual({a['document_id'], b['document_id']}, {'0', 'Z'})
            self.assertEqual(a['masked_positions'], b['masked_positions'])

    def test_one_visible_position_remains_even_when_rounded_up(self):
        args = example()
        args['schedule']['mask_fraction'] = .999
        draws, data, _ = recorded(args)
        self.assertEqual(analyze(data)['overall']['predictions'], 92)
        for _, rows in draws:
            for r in rows:
                self.assertEqual(len(set(r['masked_positions'])), r['end_leaf'] - r['start_leaf'] - 1)

    def test_ineligible_duplicate_and_partial_counts_are_refused(self):
        for edit in [dict(split='dev'), dict(id='1'), dict(fit_admission=False), dict(eligible=None),
                     dict(counts=[]), dict(counts=[1, 4]), dict(counts=[4, 5]), dict(counts=[4, True])]:
            args = example()
            args['documents'][0].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                generate(**args)

    def test_invalid_mask_and_schedule_bounds_fail_before_drawing(self):
        for edit in [dict(batch_size=0), dict(seed=True), dict(mask_fraction=0.), dict(mask_fraction=float('nan')),
                     dict(mask_span=0), dict(curriculum=[]), dict(curriculum=[dict(until_step=1, span_leaves=1)]),
                     dict(curriculum=[dict(until_step=3, span_leaves=n) for n in (4, 8)])]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                args = example()
                args['schedule'].update(edit)
                generate(**args)

    def test_replay_rejects_mixed_phases_and_invalid_margins(self):
        data = generate(**example())[0]
        for edit in [dict(unseen=25), dict(spans=1), dict(windows=0), dict(phase_targets=1), dict(new_documents=True),
                     dict(new_positions=3), dict(repeat=-1), dict(represented_tokens=1), dict(hidden_tokens=0)]:
            broken = deepcopy(data)
            broken['phases'][1]['sources']['x'].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                analyze(broken)
        for rows in (data['phases'][:1], data['phases'] * 2, data['phases'][::-1]):
            with self.assertRaises(ValueError):
                analyze(dict(data, phases=rows))

    def test_portable_chain_and_overwrite_refusal(self):
        args = example()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'schedule.json').write_text(json.dumps(args['schedule']))
            (root / 'documents.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in args['documents']))
            cmd = [sys.executable, '-IB', str(SCRIPT)]
            raw = subprocess.check_output([*cmd, 'generate', tmp])
            path, table = root / 'counts.json', root / 'rows.tex'
            path.write_bytes(raw)
            replay = [*cmd, 'replay', str(path)]
            self.assertEqual(json.loads(subprocess.check_output(replay))['overall']['predictions'], 48)
            subprocess.check_output([*replay, '--write', str(table)])
            self.assertIn('8 & 8 &', table.read_text())
            table.write_text('other result')
            for action in ('--check', '--write'):
                proc = subprocess.run([*replay, action, str(table)], capture_output=True)
                self.assertEqual(proc.returncode, 2)
                self.assertEqual(table.read_text(), 'other result')


if __name__ == '__main__':
    unittest.main()
