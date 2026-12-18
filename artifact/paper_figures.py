"""Draw report figures without the training archives or access to query text.

python -IB artifact/paper_figures.py RESULTS NEW_DIRECTORY

The trajectory panels draw observed checks only. The prefix panel replays the
anonymous joint counts, including the 70-contrast simultaneous sensitivity band.
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('pdf')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader_replay import DEPTHS, replay, same

# Lay out the artwork in points at the journal's final column width.
WIDTH = 119 * 72 / 25.4
NAVY, BLUE, ORANGE, TEAL, GRAY = '#183550', '#165890', '#a74010', '#046861', '#455465'
ARMS = (('fresh', 'Fresh END', TEAL, '-', 'o'), ('masked', 'Masked transfer', ORANGE, '--', 's'))


def diagram():
    fig = plt.figure(figsize=(WIDTH/72, 114/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, 114))
    ax.set_axis_off()

    def box(x, y, width, label, edge=NAVY, fill='white'):
        ax.add_patch(FancyBboxPatch((x, y-13), width, 26, boxstyle='round,pad=0,rounding_size=3',
                                    lw=.9, ec=edge, fc=fill))
        ax.text(x+width/2, y, label, ha='center', va='center', color=edge, linespacing=1.15)

    def arrow(x, y, right, top, style='-'):
        ax.add_patch(FancyArrowPatch((x, y), (right, top), shrinkA=0, shrinkB=1,
                                    mutation_scale=9, arrowstyle='-|>', linestyle=style, lw=.85, color=GRAY))

    stages = [(86, BLUE, '#edf5fc', 'Visible leaves\n+ mask vectors',
               'Decoder\n+ target position', 'Predict the\nhidden leaf'),
              (29, TEAL, '#ecf7f3', 'All leaves\nin document',
               'Document head\n+ query head', 'Rank by\nsimilarity')]
    for y, edge, fill, start, reader, end in stages:
        box(2, y, 73, start)
        box(89, y, 73, 'END composer\nunit root', edge, fill)
        box(176, y, 79, reader, edge, fill)
        box(269, y, 66, end)
        for left, right in [(75, 89), (162, 176), (255, 269)]:
            arrow(left+1, y, right-1, y)
    ax.text(2, 104, 'a   Masked prediction on TRAIN', weight='bold', color=BLUE)
    ax.text(2, 59, 'b   Retrieval', weight='bold', color=TEAL)
    ax.text(13, 48, 'Supervised fit, then index', color=TEAL)
    arrow(125.5, 72, 125.5, 43, '--')
    ax.text(132, 57, 'Transfer only the composer weights', va='center', color=GRAY)
    ax.text(2, 4, 'Control: Fresh composer weights, matched retrieval heads and exposure.', color=NAVY)
    return fig


def panels(height, *, bottom=31, gap=43, right=12):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH/72, height/72))
    left = 35
    panel_width = (WIDTH-left-gap-right)/2
    fig.subplots_adjust(left=left/WIDTH, right=1-right/WIDTH, top=1-15/height,
                        bottom=bottom/height, wspace=gap/panel_width)
    for ax in axes:
        ax.grid(axis='y', color='#d9e0e5', lw=.55)
    return fig, axes


def probes(curves):
    series = [[('future_tree_root_D', 'Tree · document', TEAL, '-'),
               ('future_tree_root_Q', 'Tree · query', ORANGE, '--'),
               ('weighted_root_D_new_CPU_control', 'Pool · document', NAVY, ':')],
              [('future_flat_root_Q', 'Flat root', TEAL, '-'), ('future_weighted_head_Q', 'Pool prediction', NAVY, ':'),
               ('future_tree_head_Q', 'Tree prediction', ORANGE, '--'), ('weighted_root_Q', 'Pool root', GRAY, '-.')]]
    same(sorted(curves), sorted(key for group in series for key, *_ in group))
    fig, axes = panels(154, gap=14, right=7)
    for i, (ax, group) in enumerate(zip(axes, series, strict=True)):
        for key, label, color, style in group:
            x, y = zip(*curves[key], strict=True)
            same(list(x), [1, *range(200, 10001, 200)])
            best = int(np.argmax(y))
            ax.plot(np.array(x)/1000, y, ls=style, lw=1.1, color=color, label=label)
            ax.plot(x[best]/1000, y[best], 'o', ms=4, mec=color, mfc='white', mew=1, zorder=3)
        ax.set(title=['a   Document vs. query', 'b   Other query projections'][i],
               xlim=(-.25, 10.15), ylim=(-.02, .57), xticks=range(0, 11, 2),
               yticks=np.arange(0, .6, .1))
        ax.legend(loc='lower right', handlelength=2.4, borderaxespad=.35, frameon=True)
    axes[1].tick_params(labelleft=False)
    axes[0].set_ylabel('DEV nDCG@10')
    fig.supxlabel('Retrieval updates (thousands)', y=.025)
    return fig


def capacity(rows):
    same(len(rows), 8)
    fig, ax = plt.subplots(figsize=(WIDTH/72, 166/72))
    fig.subplots_adjust(left=138/WIDTH, bottom=31/166, right=1-11/WIDTH, top=1-20/166)
    y = np.arange(len(rows))
    for i, row in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i-.48, i+.48, color='#f1f5f7', lw=0, zorder=0)
        ax.plot([row['endpoint'], row['initial']], [i, i], color='#a8b5bd', lw=1, zorder=1)
    for key, shape, color, label in [('initial', 'o', NAVY, 'Initialization'),
                                     ('selected', 'D', BLUE, 'Selected checkpoint'),
                                     ('endpoint', 's', ORANGE, 'Endpoint (50k)')]:
        ax.scatter([row[key] for row in rows], y, marker=shape, s=24, facecolors='white' if key == 'initial' else color,
                   edgecolors=color, linewidths=1., label=label, zorder=3)
    ax.set_yticks(y, [row['label'] for row in rows])
    ax.tick_params(axis='y', length=0, pad=6)
    ax.spines['left'].set_visible(False)
    ax.set(ylim=(len(rows)-.5, -.5), xlim=(.39, .54), xticks=np.arange(.40, .541, .02), xlabel='DEV nDCG@10')
    ax.grid(axis='x', color='#d9e0e5', lw=.6)
    fig.legend(loc='upper center', ncol=3, handletextpad=.35, columnspacing=1.8)
    return fig


def trajectory(data):
    fig, (a, b) = panels(144)
    curve = data['trajectory']
    same([r['step'] for r in curve], [1, *range(1000, 10001, 1000)])
    x = np.arange(1, 1001)
    for key, label, color, style, symbol in ARMS:
        a.plot([r['step']/1000 for r in curve], [r[key] for r in curve], ls=style, marker=symbol,
               color=color, ms=3, lw=1.3, label=label)
        best = max(curve, key=lambda r: r[key])
        a.plot(best['step']/1000, best[key], marker=symbol, ms=6, mfc='white', mec=color, mew=1.3)
        hits = np.asarray(data['original_hits'][key])
        if (hits.shape != x.shape or hits.dtype.kind not in 'iu' or (hits[1:] < hits[:-1]).any()
                or hits[0] < 0 or hits[-1] > data['queries']):
            raise ValueError('inconsistent cumulative recall counts')
        recall = hits / data['queries']
        b.step(x, recall, where='post', color=color, ls=style, lw=1.3, label=label,
               marker=symbol, markevery=[9, 99, 999], ms=3)
    a.set(title='a   Equal retrieval exposure', xlim=(-.3, 10.4), ylim=(-.015, .35), xticks=range(0, 11, 2),
          xlabel='Retrieval updates (thousands)', ylabel='DEV nDCG@10')
    b.set(title='b   Selected candidate lists', xscale='log', xlim=(1, 1250), ylim=(0, .88),
          xlabel='Rank cutoff (log scale)', ylabel='Recall')
    b.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1,000'])
    b.minorticks_off()
    for ax in (a, b):
        ax.legend(loc='lower right', frameon=True)
    return fig


def shortlist(data, prefix):
    for key in ('training_seed', 'queries', 'candidates'):
        same(data[key], prefix[key])
    same(prefix['schema'], 'prefix_grid/1')
    stats = replay(prefix)
    cells = stats['cells']
    native = cells['selected/native/1000']
    band = stats['simultaneous_reranked']
    same(band['contrasts'], 70)
    fig, (a, b) = panels(174, bottom=58, gap=53)
    for key, field in [('fresh', 'base'), ('masked', 'challenger')]:
        same(max(row[key] for row in data['trajectory']), native[field]['ndcg10'])
        for d in DEPTHS:
            same(data['original_hits'][key][d-1]/data['queries'], cells[f'selected/native/{d}'][field]['recall'])
    b.axhline(0, lw=.85, color=NAVY)
    gap = b.axhline(native['delta']['ndcg10'], ls=':', lw=1.3, color=GRAY, label='Native gap')
    comparisons = []
    x = np.array(DEPTHS)
    for r, label, color, mark, sign in [('k1', 'K1', TEAL, 'o', -1), ('bm25', 'BM25', ORANGE, 's', 1)]:
        values = [cells[f'selected/{r}/{d}'] for d in DEPTHS]
        for arm, name, style in [('base', 'fresh', '-'), ('challenger', 'masked', '--')]:
            a.plot(x, [v[arm]['ndcg10'] for v in values], marker=mark, ls=style, ms=3.5, lw=1.1,
                   mfc='white' if arm == 'base' else color, color=color, label=f'{label} {name}')
        comparison = b.errorbar(x*(1.1**sign), [v['delta']['ndcg10'] for v in values], yerr=band['half_width'],
                                marker=mark, ls='-' if r == 'k1' else '--', color=color, ms=3, capsize=1.6,
                                elinewidth=.8, lw=1.1, label=label)
        comparisons.append(comparison)
    for ax, title, ylabel in [(a, 'a   Reranked lists', 'DEV nDCG@10'),
                              (b, 'b   Masked minus fresh', 'Difference in nDCG@10')]:
        ax.set(xscale='log', xlim=(8., 1270.), title=title, ylabel=ylabel)
        ax.set_xticks([10, 100, 1000], ['10', '100', '1,000'])
        ax.set_xticks([20, 50, 200, 500], minor=True)
    key = dict(loc='upper center', bbox_to_anchor=(.5, -.32), ncol=2,
               columnspacing=.8, handlelength=1.7, borderaxespad=0)
    a.legend(**key)
    b.legend(handles=[*comparisons, gap], **key)
    fig.supxlabel('Candidates reranked (log scale)', y=.167)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    data = json.loads((args.results / 'figures.json').read_bytes())
    prefix = json.loads((args.results / 'prefix.json').read_bytes())
    same([data[k] for k in ('schema', 'training_seed', 'queries', 'candidates')], ['report_figures/1', 17, 200, 200000])
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
                         'axes.linewidth': .6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                         'axes.titlesize': 8.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'axes.titlepad': 4, 'figure.labelsize': 8, 'legend.frameon': False,
                         'legend.edgecolor': 'none', 'legend.framealpha': 1,
                         'legend.handletextpad': .45, 'legend.labelspacing': .35})
    figures = {'readers': diagram(), 'probes': probes(data['probes']), 'native_capacity': capacity(data['capacity']),
               'depth': trajectory(data), 'shortlist': shortlist(data, prefix)}
    args.output.mkdir()
    for name, fig in figures.items():
        fig.savefig(args.output / (name+'.pdf'), metadata={'CreationDate': None, 'Creator': 'Matplotlib'})
        plt.close(fig)
    print(f'{len(figures)} figures written; no model, text or individual ranking inputs')


if __name__ == '__main__':
    main()
