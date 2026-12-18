"""Rebuild the historical report tabulars from saved aggregate values.

python -IB artifact/original_tables.py RESULTS OUTPUT [--check]

This reconciles the supplied crosswalk, trajectories and original paired
summaries. It does not open the cited receipts or rerun training or search.
"""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader_tables import counts, delta, interval, number, same, table

ND = 'nDCG@10'
E5_GAPS = [('LAST', 2, 1, 'Last layer minus frozen'), ('released_minus_frozen', 3, 1, 'Released minus frozen'),
           ('released_minus_last', 3, 2, 'Released minus last layer'), ('FULL', 5, 4, 'Full flat minus full weighted')]


def display(key, x):
    if key.startswith('ROOT.CELL.'):
        if not all(x['correct'] < x[other] for other in ('zero', 'shuffled', 'unrelated')):
            raise ValueError('root intervention direction changed')
        return 'correct lower than all three interventions'
    if key == 'ROOT.DESIGN':
        same(x, [16]*5)
        return f'{len(x)} cells x {x[0]} = {sum(x)}'
    if key == 'LEGAL.AXIS':
        return f'3 seeds; {x} eligible checks; same legal chronology and candidate axis'
    if key == 'MASK.MATCH':
        return f'{x} per arm; matching recorded fields and 395008 initial head values; not total compute'
    if key.startswith('E5.CI.'):
        d, lo, hi = x
        adjustment = '97.5% Bonferroni-tail' if key.startswith('E5.CI.released') else '95% pointwise'
        return f'{d:+.6f} [{lo:+.6f}, {hi:+.6f}]; {adjustment}'
    if key.startswith('LEGAL.') and isinstance(x, list):
        return f'{x[0]:.6f} ± {x[1]:.6f}'
    if key.startswith('MASK.CLOCK.'):
        return f'{x:.2f}'
    if key == 'STATE.BYTEDELTA':
        return f'{x:+d}'
    return number(x, signed=(key == 'STATE.DELTA')) if type(x) is float else str(x)


def claims(path):
    values, hashes = {}, {}
    with path.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            key = row['claim_id']
            if key in hashes or not re.fullmatch('[a-f0-9]{64}', row['sha256']) or not row['field']:
                raise ValueError(f'duplicate or unbound claim {key}')
            hashes[key] = row['sha256']
            x = json.loads(row['value'])
            if row['status'] == 'outside six displays; not rendered':
                same(x, None)
                same(row['calculated_display'], '')
                continue
            same(row['status'], 'match')
            shown = display(key, x)
            if row['calculated_display'] != shown or not (row['claim_display'] == shown or
                                                          row['claim_display'].startswith(shown+';')):
                raise ValueError(f'inconsistent archived display: {key}')
            values[key] = x
    same([len(hashes), len(values)], [219, 180])
    return values, hashes


def state(v):
    same([v['STATE.QUERIES'], v['STATE.CANDIDATES']], [200, 200000])
    for i in (0, 5):
        same(v[f'STATE.{i}.coordinate_bytes'], v['STATE.CAP'] * v['STATE.CANDIDATES'])
    same(v['STATE.BYTEDELTA'], v['STATE.5.total_index_bytes'] - v['STATE.0.total_index_bytes'])
    same(v['STATE.DELTA'], v['STATE.5.'+ND] - v['STATE.0.'+ND])
    names = ('K1 FP32', 'K2 FP32', 'K4 FP32', 'K8 FP32', 'K1 FP16', 'K2 FP16', 'Chunk-max FP32', 'BM25')
    rows = []
    for i, label in enumerate(names):
        prefix = 'BM25.' if label == 'BM25' else f'STATE.{i}.'
        scores = [number(v[prefix+k]) for k in (ND, 'RR@100', 'R@10', 'R@100', 'R@1000')]
        if label == 'BM25':
            coords, total = '---', v['BM25.INDEX']
        else:
            coords, total = f'{v[prefix+"coordinate_bytes"]:,}', v[prefix+'total_index_bytes']
        rows.append([label, *scores, coords, f'{total:,}'])
    return table('lrrrrrrr', ['Profile', ND, 'RR@100', 'R@10', 'R@100', 'R@1k', 'Coord. bytes', 'Total bytes'], rows)


def schedule(v, curve):
    same([r['step'] for r in curve], [1, *range(1000, 10001, 1000)])
    selected = {}
    for name in ('masked', 'fresh'):
        best = max(curve, key=lambda x: x[name])
        same(best['step'], v['MASK.STEP.'+name])
        same(best[name], v['MASK.TRANSFER.'+name])
        selected[name] = best['step']
    same(v['MASK.TRANSFER.masked_minus_fresh'], v['MASK.TRANSFER.masked'] - v['MASK.TRANSFER.fresh'])
    gaps, rows = [], []
    for r in curve:
        gap = r['masked'] - r['fresh']
        same(gap, r['masked_minus_fresh'])
        gaps.append(gap)
        step = r['step']
        pair = [r'\textbf{' + number(r[k]) + '}' if step == selected[k] else number(r[k]) for k in ('masked', 'fresh')]
        rows.append([f'{step:,}', *pair, delta(gap) if gap else number(gap)])
    same([v['MASK.SAME_STEP.'+k] for k in ('masked_higher', 'masked_lower', 'tied')],
         [sum(x > 0 for x in gaps), sum(x < 0 for x in gaps), gaps.count(0)])
    return table('rrrr', ['Update', 'Masked END', 'Fresh END', 'Difference'], rows)


def trials(v, hashes, fig):
    roots = []
    labels = {'natural_questions': 'Natural Questions', 'mldr_en': 'MLDR', 'narrativeqa': 'NarrativeQA'}
    same(len(fig['anchor_strata']), len(v['ROOT.DESIGN']))
    for i, (src, width, digest) in enumerate(fig['anchor_strata']):
        key = f'ROOT.CELL.{i}'
        same(hashes[key], digest)
        roots.append([labels[src], width, v['ROOT.DESIGN'][i],
                      *(number(v[key][name]) for name in ('correct', 'zero', 'shuffled', 'unrelated'))])
    same(v['MASK.CLOCK.ALL'], v['MASK.CLOCK.PRETRAIN'] + v['MASK.CLOCK.TRANSFER'])
    retr = [[label, v['MASK.STEP.'+name], number(v['MASK.TRANSFER.'+name]), number(v['MASK.CLOCK.'+clock], places=2)]
            for label, name, clock in [('Masked END/root followed by retrieval', 'masked', 'ALL'),
                                       ('Fresh END, retrieval only', 'fresh', 'FRESH')]]
    return {'train': table('lrrrrrr', ['Source', 'Leaves', 'Anchors', 'Correct', 'Zero', 'Shuffled', 'Unrelated'], roots),
            'schedule': schedule(v, fig['trajectory']),
            'clock': table('lrrr', ['Condition', 'Selected step', ND, 'External seconds'], retr)}


def frozen(v, fig):
    capacity = []
    names = ('Pooled', 'Standard sin. 128x2 flat', 'Standard RoPE 128x2 flat', 'Modern RoPE 128x2 flat',
             'Modern RoPE 512x6 flat', 'Modern RoPE 512x6 tree', 'Modern RoPE 768x12 flat', 'Modern RoPE 768x12 tree')
    for i, (label, row) in enumerate(zip(names, fig['capacity'], strict=True)):
        prefix = f'COHORT.{i}.'
        same(v[prefix+'step'], row['step'])
        stages = ('initial', 'selected', 'endpoint')
        same([v[prefix+s+'.'+ND] for s in stages], [row[s] for s in stages])
        capacity.append([label, f'{row["step"]:,}', *(number(v[prefix+s+'.'+k]) for k in (ND, 'R@1000') for s in stages)])
    future, alignment = [], []
    archive = fig['historical_alignment']
    for head, kind in [('root', 'root'), ('prediction_head', 'prediction')]:
        for name, label in [('weighted', 'Pooled'), ('flat', 'Flat'), ('tree', 'Tree')]:
            values = archive[f'{name}/{head}']
            alignment.append([label+' '+kind, *(number(values[k]) for k in ('identity', 'paired', 'shuffled'))])
    for i, label in enumerate(('Flat root', 'Flat prediction-head export', 'Recursive root', 'Recursive prediction-head export')):
        val = v[f'FUTURE.{i}']
        name = ('flat', 'tree')[i//2] + '/' + ('root', 'prediction_head')[i%2]
        same(archive[name]['identity'], val)
        future.append([label, number(val)])
    probes = []
    names = [('weighted_root_Q', 'Weighted root'), ('future_tree_root_Q', 'Tree root'),
             ('future_tree_root_D', 'Tree root'), ('future_weighted_head_Q', 'Weighted prediction'),
             ('future_tree_head_Q', 'Tree prediction'), ('future_flat_root_Q', 'Flat root'),
             ('weighted_root_D_new_CPU_control', 'Weighted root')]
    for key, label in names:
        init = fig['probe_initial'][key]
        curve = fig['probes'][key]
        same([x[0] for x in curve], [1, *range(200, 10001, 200)])
        at, best = max(curve, key=lambda x: x[1])
        side = {'query': 'Q', 'document': 'D'}[init['side']]
        probes.append([label, side, number(init['ndcg']), f'{at:,}', number(best), number(curve[-1][1])])
    return {'capacity': table('lrrrrrrr', ['Condition', 'Step', 'nDCG init', 'Selected', 'End', 'R@1k init', 'Selected', 'End'], capacity),
            'future': table('lr', ['Future diagnostic export', ND], future),
            'alignment': table('lrrr', ['Export', 'Identity', 'Paired', 'Shuffled'], alignment),
            'adapters': table('llrrrr', ['Fixed export', 'Side', 'Initial', 'Selected step', 'Selected', 'Step 10,000'], probes)}


def other(v):
    e5, paired = [], []
    for i, label in [(3, 'Released, weighted pooling, no heads'), (1, 'Frozen'), (2, 'Last layer adapted'),
                     (4, 'Full encoder, weighted pooling'), (5, 'Full encoder, flat Transformer')]:
        prefix = f'E5.{i}.'
        e5.append([label, '---' if i == 3 else v[prefix+'STEP'], *(number(v[prefix+k]) for k in (ND, 'RR@100', 'R@1000'))])
    for key, a, b, label in E5_GAPS:
        estimate, lo, hi = v['E5.CI.'+key]
        same(estimate, v[f'E5.{a}.'+ND] - v[f'E5.{b}.'+ND])
        paired.append([label, delta(estimate), interval((lo, hi))])
    seeds = (17, 29, 43)
    for which, summary in [('selection', 'selected_metrics_across_seeds.'+ND), ('end', 'endpoint_nDCG@10_across_seeds')]:
        x = [v[f'LEGAL.{seed}.{which}'] for seed in seeds]
        same(v['LEGAL.'+summary], [mean(x), stdev(x)])
    legal = [[str(i)+(' (architecture pilot)' if i == 17 else ''), v[f'LEGAL.{i}.step'],
              number(v[f'LEGAL.{i}.selection']), number(v[f'LEGAL.{i}.end'])] for i in seeds]
    return {'e5': table('lrrrr', ['Encoder regime', 'Selected step', ND, 'RR@100', 'R@1k'], e5),
            'e5-gaps': table('lrr', ['Fixed native DEV endpoints', 'nDCG@10 difference', 'Percentile interval'], paired),
            'legal-seeds': table('lrrr', ['Seed', 'Selected step', 'Selected nDCG@10', 'Endpoint nDCG@10'], legal)}


def render(directory):
    v, hashes = claims(directory/'original-claims.tsv')
    fig = json.loads((directory/'figures.json').read_bytes())
    same([fig['training_seed'], fig['queries'], fig['candidates']], [17, 200, 200000])
    sensitivity = json.loads((directory/'paired-sensitivity.json').read_bytes())
    same([sensitivity['seed'], sensitivity['replicates']], [20261215, 50000])
    rows = []
    comparisons = [('masked', 'scratch', 'Masked minus fresh END'), ('double', 'single', 'K2 minus K1, archived'),
                   ('regenerated_double', 'single', 'K2 minus K1, re-encoded')]
    for (a, b, label), item in zip(comparisons, sensitivity['results'], strict=True):
        same([item['first'], item['second'], item['queries']], [a, b, 200])
        counts(item['higher'], item['lower'], item['ties'], 200)
        lo, hi = item['delete_one_range']
        if not lo <= item['mean'] <= hi:
            raise ValueError('leave-one-out estimates must bracket their mean')
        rows.append([label, delta(lo), delta(hi)])
    same(sensitivity['results'][0]['mean'], v['MASK.TRANSFER.masked_minus_fresh'])
    same(sensitivity['results'][1]['mean'], v['STATE.DELTA'])
    return {'state': state(v), 'delete': table('lrr', ['Contrast', 'Minimum', 'Maximum'], rows),
            **trials(v, hashes, fig), **frozen(v, fig), **other(v)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    tables = render(args.results)
    if args.check:
        same(sorted(p.name for p in args.output.iterdir()), sorted(k+'.tex' for k in tables))
    else:
        args.output.mkdir()
    for name, data in tables.items():
        path = args.output/(name+'.tex')
        if args.check:
            same(path.read_bytes(), data.encode())
        else:
            with path.open('xb') as f:
                f.write(data.encode())
    print(f'{len(tables)} historical tables {"matched" if args.check else "written"}; '
          '180 archived displays reconciled, 39 other claim locators not rendered')


if __name__ == '__main__':
    main()
