"""Regenerate the new report tables from results, not from transcribed numbers.

python -IB artifact/reader_tables.py RESULTS NEW_DIRECTORY
python -IB artifact/reader_tables.py RESULTS EXISTING_DIRECTORY --check

Grid, prefix and label statistics are recomputed from counts. Prediction and
legal rows are checked for consistency, not reconstructed from private records.
"""

import argparse
import json
from math import fsum, isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefix_effects
import reader_stability
from reader_replay import CHECKPOINTS, DEPTHS, LABEL_PAIRS, MAPS, READERS, ROOTS, replay, same

ROOT_NAMES = ('Weighted mean', 'Future tree', 'Future flat', 'Fresh END', 'Masked END')
READER_NAMES = ('Native', 'K1', 'BM25')
PREDICTORS = {'zero_root': 'Zero root', 'trained_last': 'Trained last', 'visible_mean': 'Visible mean',
              'last': 'Last leaf', 'nearest': 'Nearest leaf'}


def number(x, *, signed=False, places=6):
    if not isfinite(x):
        raise ValueError('nonfinite report value')
    return format(x, f'{"+" if signed else ""}z.{places}f')


def delta(x, places=6):
    return r'\(' + number(x, signed=True, places=places) + r'\)'


def interval(bounds, places=6):
    first, last = bounds
    if first > last:
        raise ValueError('reversed interval')
    return r'\([' + ','.join(number(x, signed=True, places=places) for x in bounds) + r']\)'


def table(layout, header, rows, *, first=''):
    def line(cells):
        if len(cells) != len(layout):
            raise ValueError('wrong table width')
        return ' & '.join(str(v) for v in cells) + r' \\'
    body = [r'\begin{tabular}{@{}' + layout + r'@{}}', r'\toprule']
    if first:
        body.append(first)
    body.extend([line(header), r'\midrule', *(line(v) for v in rows), r'\bottomrule', r'\end{tabular}'])
    return '\n'.join(body) + '\n'


def counts(positive, negative, tied, n):
    values = positive, negative, tied
    if any(type(x) is not int or x < 0 for x in values) or sum(values) != n:
        raise ValueError('comparison counts do not cover the population')
    return '/'.join(map(str, values))


def signs(row, n):
    return counts(row['wins'], row['losses'], row['ties'], n)


def prediction(data):
    same([data[k] for k in ('training_seed', 'windows_per_document', 'bootstrap_draws', 'seed')],
         [17, 8, 50_000, 20261216])
    screen = data['screen']
    n = screen['retained']
    same([screen['candidates'], screen['positives'], n + screen['excluded_union'],
          screen['unique_retained_families'], data['windows']], [200_000, 200, 200, n, 8*n])
    small = data['below_16']['documents']
    same(small, screen['positives_below_16'])
    same(small + data['at_least_16']['documents'], n)
    same(data['all']['documents'], n)
    if not 0 < n <= 200 or not 8*n <= data['hidden_targets'] <= 40*n:
        raise ValueError('invalid prediction coverage')
    summary, split, cells = [], [], []
    for key, label in [('all', 'All'), ('below_16', r'\(<16\)'), ('at_least_16', r'\(\geq16\)')]:
        group = data[key]
        m = group['documents']
        if not m:
            continue
        loss = group['distance']
        if key == 'all':
            summary.append(['END', number(loss['end'], places=4), '---', '---'])
        for name, predictor in PREDICTORS.items():
            item = group['control_minus_end'][name]
            same(float(item['gain']), loss[name] - loss['end'])
            pos, tied, neg = item['positive_equal_negative']
            row = [predictor, number(loss[name], places=4), delta(item['gain'], 4), interval(item['ci95'], 4)]
            if key == 'all':
                summary.append(row)
            split.append([label, m, number(loss['end'], places=4), *row, counts(pos, neg, tied, m)])
        joint = group['prediction_by_retrieval_positive_equal_negative']
        same([sum(row) for row in joint], group['control_minus_end']['trained_last']['positive_equal_negative'])
        for name, row in zip(('Lower', 'Equal', 'Higher'), joint, strict=True):
            higher, tied, lower = row
            cells.append([label, name, higher, lower, tied])
    parts = [data[k] for k in ('below_16', 'at_least_16') if data[k]['documents']]
    for name in ('end', *PREDICTORS):
        same(data['all']['distance'][name], fsum(g['distance'][name]*g['documents'] for g in parts) / n)
    for name in PREDICTORS:
        def frequency(g):
            return g['control_minus_end'][name]['positive_equal_negative']
        same(frequency(data['all']), [sum(x) for x in zip(*(frequency(g) for g in parts), strict=True)])
    joint_key = 'prediction_by_retrieval_positive_equal_negative'
    joint = data['all'][joint_key]
    same(joint, [[sum(g[joint_key][i][j] for g in parts) for j in range(3)] for i in range(3)])
    if n == 200:
        same([sum(col) for col in zip(*joint, strict=True)], [26, 133, 41])
    return {
        'prediction': table('lrrr', ['Predictor', 'Loss', 'Gain', '95\\% interval'], summary),
        'length': table('lrrlrrrr', ['Leaves', 'Docs', 'END', 'Control', 'Loss', 'Gain', '95\\% interval', '+/--/tie'], split),
        'link': table('llrrr', ['Leaves', 'END loss', 'Higher', 'Lower', 'Tied'], cells),
    }


def paired_row(data):
    return [delta(data['delta']['ndcg10']), interval(data['bootstrap']['ndcg10_ci95']),
            signs(data['ndcg10_outcomes'], data['n']), delta(data['delta']['recall'])]


def readers(grid):
    metrics, paired = grid['metrics'], grid['paired']
    methods = ('identity', 'paired/orthogonal', 'paired/ridge', 'excluding_target/orthogonal',
               'excluding_target/ridge', 'within_source/orthogonal', 'within_source/ridge')
    rows = [[label, *(number(metrics[key][m]['nDCG@10']) for m in methods)]
            for key, label in zip(ROOTS, ROOT_NAMES, strict=True)]
    labels = ('Identity', 'Orthogonal', 'Ridge', 'Shuffled orthogonal', 'Shuffled ridge',
              'Other-source orthogonal', 'Other-source ridge')
    relative = [['Masked vs. fresh', label, *paired_row(paired[f'{m}:masked-fresh'])]
                for label, m in zip(labels, MAPS, strict=True)]
    relative.extend(['Ridge vs. orthogonal', label, *paired_row(paired[f'{root}:paired/ridge-paired/orthogonal'])]
                    for root, label in zip(ROOTS, ROOT_NAMES, strict=True))
    return {
        'readers': table('lrrrrrrr', ['Frozen export', 'Direct', 'Orth.', 'Ridge', 'Orth.', 'Ridge', 'Orth.', 'Ridge'], rows,
            first=r'& & \multicolumn{2}{c}{Paired} & \multicolumn{2}{c}{Without MLDR} & \multicolumn{2}{c}{Shuffled} \\'
                  '\n' r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}'),
        'reader-gaps': table('llrrrr', ['Difference', 'Condition', r'\(\Delta\) nDCG', '95\\% interval', '+/--/tie',
                                        r'\(\Delta\) R@1,000'], relative),
    }


def lists(analysis, effects):
    selected, transitions, paths = [], [], []
    cells = analysis['cells']
    same(analysis['simultaneous_reranked']['contrasts'], 70)
    for key, label in zip(READERS, READER_NAMES, strict=True):
        d = cells[f'selected/{key}/1000']
        diff = effects['reranked_minus_native'].get(key)
        changed = ['---', '---'] if diff is None else [delta(diff['interaction']), interval(diff['ci95'])]
        selected.append([label, number(d['base']['ndcg10']), number(d['challenger']['ndcg10']), *paired_row(d)[:3], *changed])
        if key == 'native':
            continue
        for arm in ('fresh', 'masked'):
            row = effects['expansion'][key][arm]['10:1000']
            transitions.append([label, arm.capitalize(), row['newly_covered'], row['improved'], row['worsened'],
                                *(delta(row[k]) for k in ('entry', 'displacement', 'net'))])
    for step in CHECKPOINTS:
        native = cells[f'{step}/native/1000']['delta']['ndcg10']
        for key, label in zip(READERS[1:], READER_NAMES[1:], strict=True):
            paths.append([step.capitalize(), delta(native, 4), label,
                          *(delta(cells[f'{step}/{key}/{k}']['delta']['ndcg10'], 4) for k in DEPTHS)])
    return {
        'lists': table('lrrrrrrr', ['Reader', 'Fresh', 'Masked', 'Gap', '95\\% interval', '+/--/tie', 'Change', '95\\% interval'], selected),
        'paths': table('lrlrrrrrrr', ['Step', 'Native', 'Reader', *DEPTHS], paths),
        'expansion': table('llrrrrrr', ['Reader', 'List', 'Entered', 'Better', 'Worse', 'Entry', 'Displacement', 'Net'], transitions),
    }


def judgments(data, results, prefixes):
    rows = []
    for key, label in zip(LABEL_PAIRS, ('Native', 'K1', 'BM25', 'K2 archived', 'K2 re-encoded'), strict=True):
        r = results[key]
        row = data['audit'][key]
        same(row['positive_negative_overlap_queries'], 1)
        same(row['eligible_pairs'], r['eligible_pairs'])
        same(r['pairs']['bounds'][0], [row['delta_ndcg10']]*2)
        if key in READERS:
            same(row['delta_ndcg10'], prefixes['cells'][f'selected/{key}/1000']['delta']['ndcg10'])
        thresholds = [r[rule]['min_labels_to_erase_lead'] for rule in ('pairs', 'one_per_query')]
        rows.append([label, delta(row['delta_ndcg10']), delta(row['delta_excluding_overlap_queries']),
                     *[r'\(>20\)' if k is None else k for k in thresholds],
                     *[interval(r['pairs']['bounds'][k]) for k in (5, 20)]])
    return table('lrrrrrr', ['Contrast', 'Original', 'Omit conflict', 'Pairs', 'Distinct', 'Up to 5 pairs', 'Up to 20 pairs'], rows)


def legal(data):
    same([data[k] for k in ('queries', 'families', 'candidates', 'eligible_pairs', 'positives', 'draws', 'seed')],
         [1960, 1865, 15729, 22191359, 27050, 50_000, 20261216])
    same(data['selected_updates'], {'masked': 9000, 'fresh': 10000})
    scores = data['metrics']
    keys = ('nDCG@10', 'RR@100', 'R@10', 'R@100', 'R@1000')
    names = ('Fresh', 'Masked', 'Fresh then K1', 'Masked then K1', 'K1 alone')
    rows = [[name, *(number(scores[k][m]) for m in keys)] for k, name in
            zip(('fresh', 'masked', 'fresh_k1', 'masked_k1', 'k1'), names, strict=True)]
    paired = []
    for label, key, suffix in [('Native', 'native', ''), ('K1', 'reranked', '_k1')]:
        effect = data['masked_minus_fresh'][key]
        value = effect['delta_ndcg10']
        same(value, scores['masked' + suffix]['nDCG@10'] - scores['fresh' + suffix]['nDCG@10'])
        parts = [effect['contributions'][k] for k in ('shared', 'masked_only', 'fresh_only')]
        same(value, fsum(parts))
        if parts[1] < 0 or parts[2] > 0:
            raise ValueError('exclusive contributions have impossible signs')
        paired.append([label, *(delta(x) for x in parts), delta(value), interval(effect['family_ci95']),
                       signs(effect, data['queries']), interval(effect['omit_one_family'])])
    for key in ('masked', 'fresh'):
        same(scores[key]['R@1000'], scores[key + '_k1']['R@1000'])
    return {'legal': table('lrrrrr', ['System', *keys], rows),
            'legal-pair': table('lrrrrrrr', ['Reader', 'Shared', 'M only', 'F only', 'Gap', '95\\% interval', '+/--/tie', 'Omit one'], paired)}


def stability(data, grid):
    same([data[k] for k in ('queries', 'candidates', 'training_queries', 'training_links', 'dimension')],
         [200, 200_000, 38_033, 46_539, 768])
    result = reader_stability.replay(data)
    scores, gaps = result['scores'], result['contrasts']
    sensitivity, geometry = [], []
    names = ('Polar', 'Flip', 'Ridge 0.1', 'Ridge 1', 'Ridge 10')
    for origin in reader_stability.ORIGINS:
        for root, label in zip(reader_stability.ROOTS, ('Mean', 'Fresh', 'Masked'), strict=True):
            info = data['fits'][root]
            fit = info[origin]
            if origin == 'original':
                same(fit['cross_rank'], grid['fits'][root]['paired']['cross_rank'])
                for method, baseline in [('polar', 'orthogonal'), ('ridge_1', 'ridge')]:
                    prior = grid['metrics'][root]['paired/' + baseline]
                    same(scores[f'{root}/{origin}/{method}'], dict(ndcg10=prior['nDCG@10'], recall1000=prior['R@1000']))
            singular = fit['singular_extremes']
            same(fit['flip_objective_cost'], 4 * singular[-1])
            geometry.append([origin.capitalize(), label, number(info['documents']['mean_norm']),
                             number(info['queries']['mean_norm']), fit['cross_rank'],
                             *(f'{x:.2e}' for x in singular)])
        for method, label in zip(reader_stability.MAPS, names, strict=True):
            key = f'{origin}/{method}'
            effect = gaps[key]
            change = gaps.get(key + '-polar')
            sensitivity.append([origin.capitalize(), label,
                                *(number(scores[f'{root}/{key}']['ndcg10'], places=4) for root in reader_stability.ROOTS),
                                delta(effect['delta'], 4), interval(effect['ci95'], 4),
                                delta(change['delta'], 4) if change else '---',
                                interval(change['ci95'], 4) if change else '---'])
    return {
        'stability': table('llrrrrrrr', ['Origin', 'Reader', 'Mean', 'Fresh', 'Masked', 'Gap',
                                         '95\\% interval', 'Change', '95\\% interval'], sensitivity),
        'geometry': table('llrrrrrr', ['Origin', 'Root', r'$\|\mu_d\|$', r'$\|\mu_q\|$', 'Rank',
                                       r'$s_1$', r'$s_{767}$', r'$s_{768}$'], geometry),
    }


def render(directory):
    def load(stem, schema):
        data = json.loads((directory / (stem + '.json')).read_bytes())
        same(data['schema'], schema)
        return data

    grid = load('grid', 'frozen_readers/1')
    prefix = load('prefix', 'prefix_grid/1')
    labels = load('labels', 'label_frontier/1')
    for d in (grid, prefix):
        same([d[k] for k in ('training_seed', 'queries', 'candidates')], [17, 200, 200_000])
    same([labels['queries'], labels['budget']], [200, 20])
    prefix_stats = replay(prefix)
    effects = prefix_effects.selected(prefix, prefix_stats)
    return {**readers(replay(grid)), **stability(load('stability', 'reader_stability/1'), grid),
            **lists(prefix_stats, effects),
            'labels': judgments(labels, replay(labels), prefix_stats),
            **legal(load('transfer', 'dated_transfer/1')), **prediction(load('prediction', 'masked_prediction/1'))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    tables = render(args.results)
    if args.check:
        if {f.name for f in args.output.iterdir()} != {f'{name}.tex' for name in tables}:
            p.error('unexpected table inventory')
    else:
        args.output.mkdir()
    for name, source in tables.items():
        path = args.output / f'{name}.tex'
        if args.check:
            if path.read_bytes() != source.encode():
                p.error(f'table differs: {name}')
        else:
            with path.open('xb') as f:
                f.write(source.encode())
    print(f'{len(tables)} tables {"matched" if args.check else "written"}; prediction and legal inputs are aggregates')


if __name__ == '__main__':
    main()
