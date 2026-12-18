"""Rebuild the assignment and five-source reader tables for the report.

python -IB artifact/mechanism_tables.py RESULTS OUTPUT [--check]
The reader bootstrap can be replayed from grouped ranks. Assignment inputs
are aggregate summaries; consistency checks do not recreate private windows.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assignment_summary as assignment
import mechanism_readers as readers
import reader_eligibility as eligibility
from reader_replay import marginal, same
from reader_tables import counts, delta, number, table

COHORT_LABELS = ('Short', 'Medium', 'Long 16', 'Long 64')
CONDITIONS = ('END/root', 'Residual/root', 'END/positions', 'Trained last', 'Visible mean', 'Nearest')
EFFECTS = ('L_E-L_P', 'U_E-U_P', 'G_P-G_E', 'G_E', 'G_P', 'L_E-L_M', 'L_P-L_M', 'L_R-L_E')
ROOT_LABELS = ('Mean', 'Fresh', 'E', 'R', 'P')
METHODS = ('Direct', 'Paired O', 'Paired R', 'Shuffled O', 'Shuffled R', 'Other O', 'Other R')
METRICS = ('nDCG@10', 'RR@100', 'R@10', 'R@100', 'R@1000')


def prediction_effects(summary):
    """Derive contrasts from reported marginal losses, not the saved differences."""
    means = summary['conditions']
    for key in assignment.CONDITIONS:
        row = means[key]
        if not all(-.000011 <= row[k] <= 2.000011 for k in ('L', 'U')):
            raise ValueError('invalid cosine loss')
        same(row['U'] - row['L'], row['G'])
    same(0., means['visible_mean']['G'])
    e, r, p, m = (means[k] for k in ('end', 'residual', 'positions', 'visible_mean'))
    return (e['L'] - p['L'], e['U'] - p['U'], p['G'] - e['G'], e['G'], p['G'],
            e['L'] - m['L'], p['L'] - m['L'], r['L'] - e['L'])


def assignment_rows(data):
    stats, screen, exposure = (data[k] for k in ('statistics', 'screen', 'exposure'))
    same(stats['contrast_order'], list(EFFECTS))
    same([stats['schema'], stats['seed'], stats['windows_per_document']],
         ['masked_assignment/1', 20261217, 4])
    same(screen['excluded'] + sum(screen['eligible'].values()), screen['candidates'])
    width = stats['simultaneous_halfwidth95']
    if not isfinite(width) or width < 0:
        raise ValueError('invalid common half-width')
    blocks, samples, effects = [], [], []
    for i, key in enumerate(assignment.COHORTS):
        group, x = stats[key], exposure[key]
        stratum = ('short', 'medium', 'long', 'long')[i]
        n, frame = screen['sampled'][stratum], screen['eligible'][stratum]
        same([n, x['documents'], x['windows'], x['hidden_checks']],
             [min(384, frame), n, n * 4, min(8, n)])
        targets, single = x['hidden_targets'], x['single_target_windows']
        if key == 'short':
            if (not 0 <= single <= 4*n or single % 4 or targets % 4
                    or not 8*n - single <= targets <= 20*n - 4*single):
                raise ValueError('incompatible short-window exposure')
        else:
            same([targets, single], [(80 if key == 'long64' else 20) * n, 0])
        samples.append([COHORT_LABELS[i], frame, n, x['windows'], targets, single])
        blocks.append(group['conditions'])
        effects.append(prediction_effects(group))
    effects.append(tuple(x-y for x, y in zip(effects[3], effects[2], strict=True)))
    columns = []
    for key, values in zip((*assignment.COHORTS, 'long64_minus_long16'), effects, strict=True):
        group = stats[key]
        n = screen['sampled']['long' if key.startswith('long') else key]
        same(group['documents'], n)
        column = []
        for name, value in zip(EFFECTS, values, strict=True):
            item = group['contrasts'][name]
            same(value, item['mean'])
            same([value-width, value+width], item['simultaneous_ci95'])
            positive, tied, negative = item['positive_equal_negative']
            column.append((delta(item['mean']), counts(positive, negative, tied, n)))
        columns.append(column)
    contrasts = []
    for name, row in zip(EFFECTS, zip(*columns, strict=True), strict=True):
        contrasts.append([rf'\({name}\)', *(v for v, _ in row)])
        contrasts.append(['', *(c for _, c in row)])
    losses = []
    for key, label in zip(assignment.CONDITIONS, CONDITIONS, strict=True):
        for field in ('L', 'U', 'G'):
            fmt = delta if field == 'G' else number
            losses.append([label if field == 'L' else '', field, *(fmt(x[key][field]) for x in blocks)])
    return {
        'exposure': table('lrrrrr', ['Cohort', 'Frame', 'Docs', 'Windows', 'Targets', 'Single'], samples),
        'prediction': table('llrrrr', ['Predictor', '', *COHORT_LABELS], losses),
        'effects': table('lrrrrr', ['Effect', *COHORT_LABELS, '64 minus 16'], contrasts),
        'prediction-band': number(width) + '\n',
    }


def reader_rows(data, prior):
    same([data['schema'], data['training_seed'], data['queries'], data['candidates']],
         ['mechanism_readers/1', 17, 200, 200_000])
    screen = data['screen']
    same(screen['remaining'], data['training'])
    same([sum(data['training'].values()), screen['retained'], data['training_positives'],
          data['training_documents'], screen['retained_links'], screen['documents']],
         [38_614, 38_614, 47_832, 32_825, 47_832, 32_825])
    same(sum(screen['queries_by_source'].values()), screen['population'])
    for name, total in screen['queries_by_source'].items():
        same(total - screen['removed'].get(name, 0), data['training'][name])
    result = readers.replay(data['rows'])
    for field, value in result.items():
        same(value, data[field])
    for root, old in [('weighted', 'weighted'), ('fresh', 'fresh'), ('end', 'masked')]:
        same(result['metrics'][root]['identity'], marginal(prior['marginal'][old]['identity'], 200))
    rows = []
    shuffles = set()
    for key, name in zip(readers.ROOTS, ROOT_LABELS, strict=True):
        fit = data['fits'][key]
        same([fit[k] for k in ('training_queries', 'positive_pairs', 'excluding_target_queries', 'dimension', 'seed')],
             [38_614, 47_832, 31_360, 768, 20261216])
        shuffles.add(fit['shuffled_shared_positive'])
        for method, label in zip(readers.MAPS, METHODS, strict=True):
            values = result['metrics'][key][method]
            rows.append([name if method == 'identity' else '', label,
                         *(number(values[k], places=6 if i < 2 else 3) for i, k in enumerate(METRICS))])
    if len(shuffles) != 1:
        raise ValueError('inconsistent shuffle across document exports')
    paired = []
    for method, label in zip(readers.MAPS, METHODS, strict=True):
        cells = [result['paired'][f'{method}:{a}-{b}'] for a, b in readers.PAIRS]
        paired.append([label, *(delta(c['delta_ndcg10']) for c in cells)])
        paired.append(['', *(counts(c['wins'], c['losses'], c['ties'], 200) for c in cells)])
    names = dict(zip(readers.ROOTS, ('M', 'F', 'E', 'R', 'P'), strict=True))
    pairs = [rf'\({names[a]}-{names[b]}\)' for a, b in readers.PAIRS]
    return {
        'readers': table('llrrrrr', ['Root', 'Reader', *METRICS], rows),
        'reader-gaps': table('lrrrrrrr', ['Reader', *pairs], paired),
        'reader-band': number(result['band']['half_width']) + '\n',
    }


def eligibility_rows(data, original):
    same([data['schema'], data['training_seed'], data['queries'], data['candidates']],
         ['reader_eligibility/1', 17, 200, 200_000])
    screen = data['screen']
    for key in ('population', 'retained', 'remaining', 'spectrum', 'documents', 'retained_links'):
        same(screen[key], original['screen'][key])
    subset = screen['explicit']
    same([subset['retained'] + subset['excluded'], sum(subset['remaining'].values()),
          subset['documents'], subset['retained_links']],
         [screen['retained'], subset['retained'], data['training_documents'], data['training_positives']])
    same(subset['remaining'], data['training'])
    same([subset['retained'], subset['documents'], subset['retained_links']], [28_194, 21_724, 36_699])
    result = eligibility.replay(data['rows'])
    for key, value in result.items():
        same(value, data[key])
    eligibility.compare_with_original(data, original)
    scores, effects = [], []
    names = dict(zip(readers.ROOTS, ('M', 'F', 'E', 'R', 'P'), strict=True))
    for root, method in eligibility.CELLS:
        before, after = (result['metrics'][s][root][method] for s in eligibility.SCREENS)
        scores.append([names[root], method.capitalize(), number(before['nDCG@10']),
                       *(number(after[k], places=6 if i < 2 else 3) for i, k in enumerate(METRICS))])
    for a, b in readers.PAIRS:
        row = [rf'\({names[a]}-{names[b]}\)']
        for method in eligibility.METHODS:
            for tag in ('explicit', 'change'):
                value = result['effects'][f'{tag}/{method}:{a}-{b}']
                row.extend([delta(value['delta_ndcg10']),
                            counts(value['wins'], value['losses'], value['ties'], 200)])
        effects.append(row)
    return {
        'explicit': table('llrrrrrr', ['Root', 'Fit', 'Prior nDCG', *METRICS], scores),
        'changes': table('lrrrrrrrr', ['Pair', *['Gap', '+/--/tie', 'Change', '+/--/tie']*2], effects,
                         first=r'& \multicolumn{4}{c}{Orthogonal} & \multicolumn{4}{c}{Ridge} \\'
                               '\n' r'\cmidrule(lr){2-5}\cmidrule(l){6-9}'),
        'change-band': number(result['band']['half_width']) + '\n',
    }


def render(directory):
    def load(stem):
        return json.loads((directory / (stem + '.json')).read_bytes())
    data = load('assignment')
    same([data['statistics']['bootstrap_draws'], data['screen']['train'], data['screen']['candidates'],
          data['screen']['sampled']], [50_000, 49_147, 200_000, dict(short=384, medium=384, long=350)])
    grid = load('mechanism')
    return {**assignment_rows(data), **reader_rows(grid, load('grid')),
            **eligibility_rows(load('completeness'), grid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    bodies = render(args.results)
    if args.check:
        if {p.name for p in args.output.iterdir()} != {f'{name}.tex' for name in bodies}:
            parser.error('unexpected comparison table inventory')
    else:
        args.output.mkdir()
    for name, body in bodies.items():
        p = args.output / f'{name}.tex'
        if args.check:
            if p.read_bytes() != body.encode():
                parser.error(f'table differs: {name}')
        else:
            with p.open('xb') as f:
                f.write(body.encode())
    print('7 tables and 3 band widths ' + ('matched' if args.check else 'written') +
          '; reader ranks replayed, prediction aggregates checked')


if __name__ == '__main__':
    main()
