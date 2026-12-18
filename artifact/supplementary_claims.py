"""Check the 39 historical statements outside the initial six displays.

python -IB artifact/supplementary_claims.py results [--receipts DIR]

With separate authorization, mount each of the 21 additional source files
read-only under its SHA-256 name. No paths or identifiers from those files
are needed for the ordinary aggregate check. The original chart's direction
comes from the eight archived numeric triples, not from digitizing its PDF.
"""

import argparse
import csv
import hashlib
import io
from itertools import combinations
import json
from math import isclose
from pathlib import Path
from statistics import median

CROSSWALK = '0225bb2edaf6e2c45cc130772ebd56ca009c0176f3cd5b75d392d02ddf6f2524'
ND = 'nDCG@10'
MODES = ('stock', 'ordered', 'membership')
PROFILES = ('k1_fp32', 'k2_fp16')
CROSSES = {'precision_at_K1': (0, 4), 'precision_at_K2': (1, 5),
           'segmentation_at_fp16': (4, 5), 'segmentation_at_fp32': (0, 1)}


def require(ok, label):
    if not ok:
        raise ValueError(f'inconsistent archived evidence: {label}')


def pinned(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, digest)
    return raw


def registry(directory):
    raw = pinned(directory / 'original-claims.tsv', CROSSWALK)
    old, anchors = {}, {}
    for row in csv.DictReader(io.StringIO(raw.decode()), delimiter='\t'):
        key = row['claim_id']
        if row['status'] == 'outside six displays; not rendered':
            anchors[key] = (row['sha256'], row['claim_display'])
        else:
            old[key] = json.loads(row['value'])
    require(len(old) == 180 and len(anchors) == 39, 'registry coverage')
    return old, anchors


def lexical_groups(rows):
    """Keep both wall times (ns) per group; exclude the warm group and module subtimes."""
    times = {key: [[None, None] for _ in range(8)] for key in MODES}
    for group, visit, results in rows:
        require(group in range(8) and visit in range(2), 'lexical group or visit')
        for name in MODES:
            wall_ns, source_ns, n = results[name]
            pair = times[name][group]
            require(pair[visit] is None and 0 <= source_ns <= wall_ns and n == 5, 'lexical trial')
            pair[visit] = wall_ns
    require(len(rows) == 16, 'missing lexical visit')
    return times


def dense_trials(record):
    require(record['complete_pairs'] == [1, 2, 3] and record['predecessor_sha256']
            and record['interrupted']['result_present'] is False, 'dense interruption')
    rows = sorted(record['records'], key=lambda x: (x['profile'], x['repeat']))
    require([(r['profile'], r['repeat']) for r in rows] == [(p, i) for p in PROFILES for i in (1, 2, 3)],
            'dense repeat identities')
    return {p: [[r['warmup_queries'], r['timed_queries'], r['search_ms_p50'], r['search_ms_p95']]
                for r in rows if r['profile'] == p] for p in PROFILES}


def extract(receipts, anchors):
    """Read only the digest-addressed sources for the outstanding entries."""
    by_digest = {}
    for key, (digest, _) in anchors.items():
        if digest in by_digest:
            continue
        raw = pinned(receipts / digest, digest)
        if key == 'COHORT.FIG':
            require(raw.startswith(b'%PDF-'), 'historical capacity figure')
            by_digest[digest] = None
        else:
            by_digest[digest] = json.loads(raw)
    require(len(by_digest) == 21, 'source count')

    def get(key):
        return by_digest[anchors[key][0]]

    cohort = get('COHORT.PROTOCOL')
    ids = {x['run_id'] for x in cohort['rows']}
    pairs = cohort['pairwise_observed_controls']
    require(cohort['complete_eight_arm_cohort'] and len(ids) == len(cohort['rows']) == 8
            and {frozenset((p['left'], p['right'])) for p in pairs} == set(map(frozenset, combinations(ids, 2)))
            and all(p['same_actual_ordered_learning_fields'] for p in pairs), 'eight-arm comparisons')
    out = {'checks': [[r['eligible_selection_opportunities'], r['updates']] for r in cohort['rows']],
           'comparisons': len(pairs)}
    policy = get('PROTOCOL.TIES')
    require((policy['source'], policy['split'], policy['query_count'], policy['candidate_count']) ==
            ('mldr_en', 'dev', 200, 200000) and 'BEFORE exact top-1000' in policy['candidate_mask'], 'DEV axes')
    out['ties'] = policy['tie_policy']
    exposure = get('MASK.EXPOSURE.observed_documents')
    require(exposure['schedule_completed'] and exposure['step'] == 10000, 'exposure endpoint')
    out['exposure'] = {k: exposure[k] for k in ('observed_documents', 'unique_represented_source_tokens')}
    out['encoder'] = {}
    for name in ('weighted', 'flat'):
        arm = get('E5.EXPOSURE.UPDATES')['arms'][name]
        steps = arm['all_retained_diagnostic_opportunities'][-1]['step']
        require(steps == arm['canonical_updates'], 'encoder endpoint')
        totals = arm['canonical_count_totals']
        out['encoder'][name] = [steps, totals['query_presentations'], totals['document_presentations'],
                                totals['native_input_tokens'], arm['selected_diagnostic_step']]
    out['windows'] = {}
    for key in ('train_only_fit', 'train_only_decoder_access_fit'):
        r = get('MASK.NEW_FIT.' + key)
        last = r['training_only_loss_windows'][-1]
        require(r['all_recorded_inputs_masks_work_and_learning_rates_equal'] and
                (last['first_step'], last['last_step'], last['updates']) == (9901, 10000, 100), 'masked window')
        out['windows'][key] = [last['baseline_mean_cosine_distance'], last['candidate_mean_cosine_distance']]
    out['training'] = {}
    for name in ('RES', 'POS', 'POOL'):
        r = get('MASK.STATUS.' + name)
        s = r['scientific_result']
        wall = r['summed_external_training_invocation_seconds']
        require(isclose(sum(r['external_invocations_seconds']), wall, abs_tol=1e-8, rel_tol=0), 'external clocks')
        require(s['schedule_completed'] is (name != 'POOL'), 'completion status')
        if name == 'POOL':
            require(not r['full_10000_complete'] and r['step'] == s['step'] and not r.get('selection'), 'partial pooled run')
        else:
            require(s['step'] == 10000 and r['selection'], 'completed control')
        out['training'][name] = [s['step'], wall, s['schedule_completed']]
    wall = get('MASK.WALL.scope')
    out['wall_control'] = [wall['wall_retrieval_control_invoked'], wall['historical_forecast_retargeted']]
    pool = get('POOL.RES')
    out['pooled'] = [pool['selected_step'], pool['paired_mean_ndcg10'], *pool['bootstrap']['interval_95_percentile']]
    out['cross'] = {}
    for name in CROSSES:
        r = get('CROSS.' + name)['contrasts'][name]
        out['cross'][name] = [r['ndcg10_higher'], r['ndcg10_lower'], r['ndcg10_equal'],
                              r['top10_order_changed_queries'], r['mean_ndcg10_after_minus_before']]
    raw = get('NOHEAD.DELTA')
    scores = [raw['profiles'][p]['query_macro'][ND] for p in ('k1-fp32', 'k2-fp16')]
    require(isclose(scores[1] - scores[0], raw['k2_minus_k1_ndcg10'], abs_tol=1e-14), 'no-head gap')
    out['headless'] = scores
    out['rank_check'] = {name: [r['matching_metric_query_rows'], r['cutoffs']['1000']['ordered_queries_changed']]
                         for name, r in get('NOHEAD.RANK')['profiles'].items()}
    lengths = get('LENGTH.SUPPORT')['rows']
    require([r['natural_gte_leaves'] for r in lengths] == ['2–4', '5–8', '9+'], 'leaf bins')
    out['support'] = [[r['corpus_documents'], r['positive_queries']] for r in lengths]
    fusion = get('FUSION.BM25.'+ND)['query_macro']
    out['fusion'] = {k: [fusion[k][ND], fusion[k]['R@1000']] for k in ('BM25', 'RRF')}
    timing = get('SERVE.REPEATS')
    out['times'] = dense_trials(timing)
    out['interrupted'] = int(timing['interrupted']['result_present'] is False)
    scope = get('BM25.SEARCH.SCOPE')
    require(scope['trace_sha256'] == anchors['BM25.SEARCH.stock'][0], 'lexical trace identity')
    out['lexical'] = lexical_groups(get('BM25.SEARCH.stock')['groups'])
    out['lexical_scope'] = [scope['queries'], scope['timed_queries'], scope['fusion_orders']]
    e5 = get('E5.FUSION.BM25')
    out['e5'] = {}
    for mode in ('dense', 'fused'):
        a, b = [e5['metrics'][mode][k][ND] for k in ('frozen', 'last')]
        require(isclose(b-a, e5['contrasts'][mode][ND], rel_tol=0, abs_tol=1e-14), 'E5 '+mode)
        out['e5'][mode] = [a, b]
    out['e5']['bm25'] = e5['metrics']['bm25'][ND]
    return out


def dense_differences(e5, old):
    """Compare two saved reductions, not two copies of the same receipt."""
    frozen, last = e5['dense']
    differences = []
    for i, score in enumerate((frozen, last), 1):
        previous = old[f'E5.{i}.{ND}']
        require(isclose(score, previous, rel_tol=0, abs_tol=1e-14)
                and f'{score:.6f}' == f'{previous:.6f}', f'E5.{i} dense baseline')
        differences.append(score - previous)
    return differences


def displays(data, old):
    """Convert the additional aggregate values to the original display precision."""
    rows = data['checks']
    require(len(rows) == 8 and all(row == rows[0] for row in rows), 'common schedule')
    n = len(rows)
    ordered = sum(old[f'COHORT.{i}.initial.{ND}'] > old[f'COHORT.{i}.selected.{ND}'] >
                  old[f'COHORT.{i}.endpoint.{ND}'] for i in range(n))
    out = {'COHORT.FIG': f'{ordered}/{n} initialization > trained selection > endpoint; nDCG@10, no interval',
           'COHORT.PROTOCOL': f'{n} arms; {rows[0][0]} eligible positive-step checks; {rows[0][1]} updates; '
                              f'{data["comparisons"]} pairwise recorded stream comparisons'}
    require(data['ties'] == 'exact descending document ID, no near-tie tolerance', 'tie rule')
    out['PROTOCOL.TIES'] = 'descending document ID on exact ties; no near-tie tolerance'
    for key, value in data['exposure'].items():
        out['MASK.EXPOSURE.'+key] = str(value)
    pool, flat = data['encoder']['weighted'], data['encoder']['flat']
    require(pool[:-1] == flat[:-1] and [pool[-1], flat[-1]] == [old['E5.4.STEP'], old['E5.5.STEP']], 'E5 arms')
    for tag, v in zip(('UPDATES', 'QUERY', 'DOC', 'TOK'), pool[:-1], strict=True):
        out['E5.EXPOSURE.'+tag] = str(v)
    for key, (before, after) in data['windows'].items():
        require(before == old['MASK.FIT.end_mean_cosine_distance'], 'masked baseline')
        out['MASK.NEW_FIT.'+key] = f'{after:.6f}'
    for name, (step, seconds, complete) in data['training'].items():
        require(complete is (step == 10000) and complete is (name != 'POOL') and seconds > 0, 'training status')
        out['MASK.STATUS.'+name] = f'{step}; {seconds:,.2f} seconds' if complete else f'{step}; partial, no selection'
    require(data['wall_control'] == [False, False], 'clock control')
    out['MASK.WALL.scope'] = 'not matched for newer stacks'
    step, gap, low, high = data['pooled']
    out['POOL.RES'] = f'step {step}; {gap:+.6f} [{low:+.6f},{high:+.6f}]'
    for key, (a, b) in CROSSES.items():
        up, down, same, changed, gap = data['cross'][key]
        require(up + down + same == old['STATE.QUERIES'] and isclose(gap, old[f'STATE.{b}.{ND}'] -
                old[f'STATE.{a}.{ND}'], rel_tol=0, abs_tol=1e-14), 'crossed comparison '+key)
        out['CROSS.'+key] = f'nDCG higher/lower/equal {up}/{down}/{same}; top10 order changes {changed}; delta {gap:+.6f}'
    a, b = data['headless']
    out['NOHEAD.DELTA'] = f'{b-a:+.6f}; fixed pooling without heads'
    counts = data['rank_check']
    require(set(counts) == {'k1-fp32', 'k2-fp16'} and all(n == 200 and 0 < changed <= n for n, changed in counts.values()),
            'headless metric and ordering agreement')
    out['NOHEAD.RANK'] = 'same five per-query metric values; not rank parity'
    sizes, positives = zip(*data['support'], strict=True)
    require(sum(sizes) == old['STATE.CANDIDATES'] and sum(positives) == old['STATE.QUERIES'], 'length denominators')
    out['LENGTH.SUPPORT'] = ' / '.join(map(str, positives)) + ' across 2–4 / 5–8 / >=9 natural leaves; not answer position'
    require(data['fusion']['BM25'] == [old['BM25.'+ND], old['BM25.R@1000']], 'BM25 baseline')
    for name, (ndcg, recall) in data['fusion'].items():
        out[f'FUSION.{name}.{ND}'] = f'{ndcg:.6f}'
        out[f'FUSION.{name}.R@1000'] = f'{recall:.3f}'
    for name in PROFILES:
        trials = data['times'][name]
        require(len(trials) == 3 and all((warm, timed) == (10, 190) and 0 < p50 <= p95
                                        for warm, timed, p50, p95 in trials), 'timing denominators')
        for j, key in enumerate(('p50', 'p95'), 2):
            times = [r[j] for r in trials]
            out[f'SERVE.{name}.search_ms_{key}'] = f'{min(times):.0f}--{max(times):.0f}'
    out['SERVE.REPEATS'] = f'3 complete/profile; 190 timed after 10 warmups each; {data["interrupted"]} excluded interruption'
    for mode in MODES:
        groups = data['lexical'][mode]
        require(len(groups) == 8 and all(len(g) == 2 and min(g) > 0 for g in groups), 'lexical groups')
        out['BM25.SEARCH.'+mode] = f'{median(sum(g) / 10_000_000 for g in groups):.3f}'
    population, timed, orders = data['lexical_scope']
    out['BM25.SEARCH.SCOPE'] = f'{population} rows, {timed} timed / 8 groups, {orders} archived-dense parity checks'
    e5 = data['e5']
    require(e5['bm25'] == old['BM25.'+ND] and max(e5['fused']) < e5['bm25'], 'fusion baseline')
    for key, tag in [('dense', 'DENSE'), ('fused', 'RRF60')]:
        a, b = e5[key]
        out['E5.FUSION.'+tag] = f'{b-a:+.6f}'
    a, b = e5['fused']
    out['E5.FUSION.BM25'] = f'{a:.6f} and {b:.6f} below {e5["bm25"]:.6f}'
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--receipts', type=Path)
    args = parser.parse_args()
    try:
        old, anchors = registry(args.results)
        data = json.loads((args.results / 'supplementary.json').read_bytes())
        if args.receipts:
            require(extract(args.receipts, anchors) == data, 'new extraction differs')
        differences = dense_differences(data['e5'], old)
        actual = displays(data, old)
        require(actual.keys() == anchors.keys(), 'statement coverage')
        for key, (_, expected) in anchors.items():
            require(actual[key] == expected, key + ': ' + actual[key] + ' vs ' + expected)
        print('E5 dense nDCG@10, fusion input minus original (frozen, last):', *differences)
        print('39 additional historical statements matched; ' +
              ('21 source files authenticated' if args.receipts else 'saved aggregates only'))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
