"""Reproduce three DEV nDCG@10 comparisons from bundled counts and means.

python -IB artifact/reproduce.py
"""

import argparse
from math import fsum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from judgment_sensitivity import DISCOUNTS
from training_exposure import parse, positive, require

RESULTS = ROOT.parent / 'results'
SCORES = (0., *DISCOUNTS)  # In labels.json, zero means outside the top ten.
SIGNS = ('wins', 'losses', 'ties')


def load(name, schema):
    data = parse((RESULTS / name).read_bytes())
    require(data['schema'] == schema, f'{name}: unexpected schema')
    return data


def match(value, saved, label):
    require(type(saved) in (int, float) and abs(value - saved) <= 1e-12, f'{label}: {value} vs {saved}')


def comparison(label, n, first, second, counts, saved_gap):
    require(all(type(x) in (int, float) and 0 <= x <= 1 for x in (first, second)), f'{label}: invalid score')
    wins, losses, ties = (counts[k] for k in SIGNS)
    gap = first - second
    require(all(type(x) is int and x >= 0 for x in (wins, losses, ties)) and wins + losses + ties == n
            and -losses / n - 1e-12 <= gap <= wins / n + 1e-12, f'{label}: inconsistent outcome counts')
    match(gap, saved_gap, label)
    return gap, f'{first:.6f} vs {second:.6f}   gap {gap:+.6f}   {wins}/{losses}/{ties}'


def english(labels, prefix, reader, selected):
    """Use the known positive in each label row, not hypothetical additions or saved scores."""
    rows = labels['tables'][reader]
    label = f'MLDR {reader}'
    n = labels['queries']
    wins = losses = 0
    for count, fresh, masked, _ in rows:
        require(positive(count) and all(type(r) is int and 0 <= r <= 10 for r in (fresh, masked)),
                f'{label}: invalid rank count')
        if SCORES[masked] > SCORES[fresh]:
            wins += count
        elif SCORES[masked] < SCORES[fresh]:
            losses += count
    require(sum(row[0] for row in rows) == n, f'{label}: rank counts do not cover the queries')
    fresh, masked = (fsum(row[0] * SCORES[row[i]] for row in rows) / n for i in (1, 2))
    counts = dict(wins=wins, losses=losses, ties=n-wins-losses)
    audit = labels['audit'][reader]
    cell = prefix['analysis']['cells'][f'selected/{reader}/1000']
    require(cell['n'] == n and cell['depth'] == 1000 and counts == cell['ndcg10_outcomes']
            and all(counts[k] == audit[k] for k in SIGNS), f'{label}: archived counts disagree')
    match(fresh, cell['base']['ndcg10'], label)
    match(masked, cell['challenger']['ndcg10'], label)
    match(masked - fresh, audit['delta_ndcg10'], label)
    if reader == 'native':
        match(fresh, selected['fresh'], label)
        match(masked, selected['masked'], label)
    return comparison(label, n, masked, fresh, counts, cell['delta']['ndcg10'])


def legal(data, reader, suffix):
    label = f'ECtHR-PCR {reader}'
    masked, fresh = (data['metrics'][arm + suffix]['nDCG@10'] for arm in ('masked', 'fresh'))
    item = data['masked_minus_fresh'][reader]
    parts = item['contributions']
    require(parts['masked_only'] >= 0 >= parts['fresh_only'], f'{label}: invalid exclusive contributions')
    match(fsum(parts[k] for k in ('shared', 'masked_only', 'fresh_only')), item['delta_ndcg10'], label)
    return comparison(label, data['queries'], masked, fresh, item, item['delta_ndcg10'])


def segments(data, panel, reference):
    label = f'{panel} max-mean'
    require(data['schema'] == 'fixed_state_readout/1' and data['panel'] == panel
            and data['queries'] == reference['queries'] and data['documents'] == reference['candidates']
            and data['groups'] == reference.get('families', reference['queries']), f'{label}: panel mismatch')
    maximum, mean = (data['readers'][k]['nDCG@10'] for k in ('max', 'mean'))
    item = data['contrasts']['max-mean']
    require(item['gained'] >= 0 >= item['lost'], f'{label}: invalid turnover contributions')
    match(fsum(item[k] for k in ('shared', 'gained', 'lost')), item['gap'], label)
    return comparison(label, data['queries'], maximum, mean, item, item['gap'])[1]


def report():
    figures = load('figures.json', 'report_figures/1')
    labels = load('labels.json', 'label_frontier/1')
    prefix = load('prefix.json', 'prefix_grid/1')
    transfer = load('transfer.json', 'dated_transfer/1')
    readout = parse((RESULTS / 'readout.json').read_bytes())
    require(figures['training_seed'] == prefix['training_seed'] == transfer['training_seed'] == 17
            and figures['queries'] == labels['queries'] == prefix['queries'] == 200
            and figures['candidates'] == prefix['candidates'] == 200_000
            and transfer['queries'] == 1960 and transfer['families'] == 1865, 'study populations or seeds differ')
    curve = figures['trajectory']
    require([r['step'] for r in curve] == [1, *range(1000, 10001, 1000)], 'incomplete checkpoint schedule')
    for row in curve:
        match(row['masked'] - row['fresh'], row['masked_minus_fresh'], f"MLDR step {row['step']}")
    steps = transfer['selected_updates']
    selected = {}
    for arm in ('masked', 'fresh'):
        best = max(curve, key=lambda row: row[arm])
        require(best['step'] == steps[arm], f'{arm}: checkpoint mismatch')
        selected[arm] = best[arm]
    native = [english(labels, prefix, 'native', selected), legal(transfer, 'native', '')]
    reranked = [english(labels, prefix, 'k1', selected), legal(transfer, 'reranked', '_k1')]
    tasks = ('MLDR', 'ECtHR-PCR')
    lines = [f"Exploratory DEV nDCG@10: {prefix['queries']} English MLDR queries; {transfer['queries']:,} ECtHR-PCR cases "
             f"in {transfer['families']:,} families.",
             'Gap = first minus second. Counts = higher/lower/tied for the first system.',
             f"END seed {prefix['training_seed']}; selected on MLDR: masked step {steps['masked']:,}, "
             f"fresh step {steps['fresh']:,}.",
             'Q1 and Q2: MLDR from paired ranks; ECtHR-PCR from archived means and counts.',
             '', 'Q1. Native retrieval: masked vs fresh END']
    for task, (_, text) in zip(tasks, native, strict=True):
        lines.append(f'  {task:10} {text}')
    lines.extend(['', 'Q2. K1 reranking of each top 1,000: masked vs fresh END'])
    for task, (before, _), (after, text) in zip(tasks, native, reranked, strict=True):
        reversal = 'reversal' if before * after < 0 else 'no reversal'
        lines.append(f'  {task:10} {text}   gap change {after-before:+.6f} ({reversal})')
    lines.extend(['', 'Q3. Fixed segment scores: maximum vs mean (archived means and counts)',
                  f"  MLDR       {segments(readout['plain'], 'plain', prefix)}",
                  f"  ECtHR-PCR  {segments(readout['dated'], 'dated', transfer)}",
                  '', 'Point estimates only. No training, ranking, or resampling.'])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(report())
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
