"""Choose each arm's checkpoint on the other queries, then score the omission.

python -IB artifact/checkpoint_choice.py RESULTS [--check TABLE | --write TABLE]

This measures sensitivity to checkpoint choice on already observed DEV data.
The folds overlap. The original weights, rankings and selections do not change.
"""

import argparse
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_effects import DISCOUNT
from prefix_grid import unpack
from reader_replay import CHECKPOINTS, DEPTHS, READERS, same
from reader_tables import READER_NAMES, counts, delta, number, table

STEPS = (1, *range(1000, 10001, 1000))
SELECTED = {'fresh': 10000, 'masked': 9000}
TOTAL_GUARD = 1e-10


def _tie_key(histogram, omitted):
    # 1/log2(rank+1) shares a factor at ranks 1,3,7 and at 2,8.
    # Clear those denominators exactly. Ranks 0 and 11 both score zero.
    h = histogram.copy()
    h[omitted] -= 1
    return (6*h[1] + 3*h[3] + 2*h[7], 2*h[2] + h[8], h[4], h[5], h[6], h[9], h[10])


def choose(frequencies, means, native):
    """Return one choice per distinct path and an audit of the full schedule."""
    n = int(frequencies.sum())
    if n < 2 or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in means.values()):
        raise ValueError('need at least two queries and bounded native means')
    winner = max(sorted(means), key=means.get)
    gaps = {s: n * (means[winner] - v) for s, v in means.items()}
    # Removing a single observation can shrink a lead in totals by at most one.
    possible = sorted(s for s, gap in gaps.items() if gap <= 1 + TOTAL_GUARD)
    if not set(possible) <= native.keys():
        raise ValueError('missing ranks for a possible winner; cannot restrict selection to saved steps')
    totals, histograms = {}, {}
    for step, ranks in native.items():
        hist = np.zeros(len(DISCOUNT), dtype=np.int64)
        np.add.at(hist, ranks, frequencies)
        total = fsum(float(a*b) for a, b in zip(DISCOUNT, hist, strict=True))
        same(total/n, means[step])
        totals[step], histograms[step] = total, hist
    picks = np.empty(len(frequencies), dtype=np.int64)
    for i in range(len(frequencies)):
        # Even a repeated path loses exactly ONE contribution, not its frequency.
        scores = {s: totals[s] - DISCOUNT[native[s][i]] for s in possible}
        best = max(scores.values())
        near = [s for s in possible if best - scores[s] <= TOTAL_GUARD]
        if len(near) > 1 and len({_tie_key(histograms[s], native[s][i]) for s in near}) != 1:
            raise ArithmeticError('uncertified near tie in checkpoint choice')
        picks[i] = near[0]
    return picks, {'winner': winner, 'possible': possible,
                   'min_excluded_gap': min((gap for gap in gaps.values() if gap > 1 + TOTAL_GUARD), default=None),
                   'choices': {str(s): int(frequencies[picks == s].sum()) for s in possible},
                   'switches': int(frequencies[picks != winner].sum())}


def _compare(freq, fresh, masked):
    n = int(freq.sum())
    d = masked - fresh
    return {'fresh': float(freq @ fresh / n), 'masked': float(freq @ masked / n),
            'gap': float(freq @ d / n), 'wins': int(freq[d > 0].sum()),
            'losses': int(freq[d < 0].sum()), 'ties': int(freq[d == 0].sum())}


def analyze(figures, grid):
    for source, schema in [(figures, 'report_figures/1'), (grid, 'prefix_grid/1')]:
        same([source[k] for k in ('schema', 'training_seed', 'queries', 'candidates')], [schema, 17, 200, 200000])
    curve = figures['trajectory']
    same([r['step'] for r in curve], list(STEPS))
    for r in curve:
        same(float(r['masked'] - r['fresh']), r['masked_minus_fresh'])
    freq, paths = unpack(grid['rows'], list(DEPTHS) * (len(CHECKPOINTS) * len(READERS)))
    same(sum(map(int, freq)), grid['queries'])
    paths = paths.reshape(len(freq), len(CHECKPOINTS), len(READERS), len(DEPTHS), 2)
    if np.any(np.diff(paths, axis=3) < 0) or not np.all((paths > 0) == (paths[:, :, :1] > 0)):
        raise ValueError('inconsistent shortlist nesting or reader support')
    if not np.array_equal(paths[:, CHECKPOINTS.index('9000'), :, :, 1], paths[:, -1, :, :, 1]):
        raise ValueError('masked rankings disagree at the repeated 9000 step')
    selection, fixed, omitted = {}, [], []
    for j, (arm, selected) in enumerate(SELECTED.items()):
        means = {r['step']: r[arm] for r in curve}
        # The selected pair combines fresh at 10k with masked at 9k.
        rows = {int(tag) if tag != 'selected' else selected: paths[:, k, :, -1, j]
                for k, tag in enumerate(CHECKPOINTS)}
        picks, audit = choose(freq, means, {s: ranks[:, 0] for s, ranks in rows.items()})
        if audit['winner'] != selected:
            raise ValueError('recorded full-query selection does not match the trajectory')
        selection[arm] = audit
        fixed.append(DISCOUNT[rows[selected]])
        scores = np.empty_like(fixed[-1])
        for step in audit['possible']:
            use = picks == step
            scores[use] = DISCOUNT[rows[step][use]]
        omitted.append(scores)
    results = {}
    for k, reader in enumerate(READERS):
        before = _compare(freq, fixed[0][:, k], fixed[1][:, k])
        after = _compare(freq, omitted[0][:, k], omitted[1][:, k])
        results[reader] = {'full': before, 'omitted': after, 'change': after['gap'] - before['gap']}
    return {'schema': 'checkpoint_choice/1', 'queries': grid['queries'], 'depth': DEPTHS[-1],
            'steps': list(STEPS), 'selection': selection, 'readers': results}


def render(report):
    def signs(x):
        return counts(x['wins'], x['losses'], x['ties'], report['queries'])
    rows = []
    for reader, label in zip(READERS, READER_NAMES, strict=True):
        result = report['readers'][reader]
        a, b = result['full'], result['omitted']
        rows.append([label, delta(a['gap']), signs(a), number(b['fresh']), number(b['masked']),
                     delta(b['gap']), signs(b), delta(result['change'])])
    header = ['Reader', 'Full gap', '$+/-/=$', 'Fresh', 'Masked', 'Omitted gap', '$+/-/=$', 'Change']
    return table('lrrrrrrr', header, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    files = parser.add_mutually_exclusive_group()
    files.add_argument('--check', type=Path)
    files.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        report = analyze(*(json.loads((args.results / name).read_bytes()) for name in ('figures.json', 'prefix.json')))
        if args.check or args.write:
            output = render(report).encode()
            if args.write:
                with args.write.open('xb') as f:
                    f.write(output)
            elif args.check.read_bytes() != output:
                raise ValueError('checkpoint table differs from the trajectory and ranks')
            print(f"Checkpoint choice: {report['queries']} omissions, {len(report['steps'])} steps per arm")
        else:
            print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
