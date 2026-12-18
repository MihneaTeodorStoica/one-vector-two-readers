"""Join completed legal pooled DEV seeds without model loading or new selection.

The architecture was chosen after seed17; only seeds29/43 were prospective
replications. Standard deviations describe retraining on the SAME observed DEV,
not uncertainty over fresh query groups or independent domains.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

from studies.phase2.analyze_legal_negative_pool import Inputs, require


def summary(values):
    require(len(values) >= 2 and all(math.isfinite(x) for x in values), 'Invalid seed series')
    return {'n': len(values), 'mean': statistics.fmean(values),
            'sample_standard_deviation_ddof1': statistics.stdev(values),
            'minimum': min(values), 'maximum': max(values)}


def bound_json(inputs, item):
    return inputs.json(item.get('path', item.get('file')), item['sha256'])


def curve_rows(rows, score_key):
    curve = [{'step': row['step'], 'nDCG@10': row[score_key]} for row in rows if row['step'] > 0]
    require([row['step'] for row in curve] == [1, *range(200, 10001, 200)], 'DEV schedule differs')
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--parent-verification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite a completed synthesis')
    started = time.perf_counter()
    inputs = Inputs()
    inputs.bind(__file__)
    inputs.bind(Path(__file__).with_name('analyze_legal_negative_pool.py'))
    plan = inputs.json(args.plan)
    parent = inputs.json(args.parent_verification)
    baseline = inputs.json(args.baseline)
    original = baseline['conditions512']['weighted_B']
    new = {29: bound_json(inputs, parent['seed29_analysis']),
           43: bound_json(inputs, parent['seed43_analysis'])}
    inputs.bind(parent['seed43_exact_executed_analysis_source']['file'],
                parent['seed43_exact_executed_analysis_source']['sha256'])
    require([row['seed'] for row in plan['seeds']] == [29, 43], 'Prospective seed plan changed')
    require(original['actual_updates'] == original['fixed_schedule_updates'] == 10000,
            'Original seed17 is incomplete')
    require(baseline['measured_resources']['children']['weighted_B']['exit_status'] == 0,
            'Original native child did not succeed')
    configs = {17: original['config']}
    for declared in plan['seeds']:
        seed = declared['seed']
        report = new[seed]
        cfg = bound_json(inputs, declared['config'])
        require(report['seed'] == cfg['seed'] == seed and report['actual_cli_exit_code'] == 0,
                'Seed identity or actual exit mismatch')
        differences = {key for key in cfg.keys() | configs[17].keys()
                       if cfg.get(key) != configs[17].get(key)}
        require(differences == {'seed', 'run_id'}, 'Non-seed recipe change')
        require(cfg['run_id'] == report['run_id'] == declared['run_id'], 'Run identity mismatch')
        configs[seed] = cfg
    costs = {
        17: {'whole_child_wall_seconds': baseline['measured_resources']['children']['weighted_B']['wall_seconds'],
             'whole_child_cpu_seconds': baseline['measured_resources']['children']['weighted_B']['total_CPU_seconds'],
             'boundary': 'Original complete native child, external GNU time; concurrent workloads unresolved'},
        29: {'whole_child_wall_seconds': new[29]['whole_child_cost']['whole_child_wall_seconds'],
             'whole_child_cpu_seconds': new[29]['whole_child_cost']['cpu_seconds'],
             'boundary': new[29]['whole_child_cost']['scope']},
        43: {'whole_child_wall_seconds': new[43]['whole_native_child_cost']['wall_seconds'],
             'whole_child_cpu_seconds': new[43]['whole_native_child_cost']['cpu_user_seconds']
                 + new[43]['whole_native_child_cost']['cpu_system_seconds'],
             'boundary': 'External wait4 whole native child; excludes observer/analysis'}}
    starts = [new[29]['whole_child_cost']['started_unix_seconds'],
              new[43]['whole_native_child_cost']['started_unix_seconds']]
    ends = [new[29]['whole_child_cost']['ended_unix_seconds'],
            new[43]['whole_native_child_cost']['ended_unix_seconds']]
    require(plan['declared_unix_seconds'] < min(starts), 'Plan did not precede new training')
    require(max(starts) < min(ends), 'New child intervals no longer overlap')
    curves = {17: curve_rows(original['development_curve_including_initial'], 'nDCG@10'),
              29: curve_rows(new[29]['curve'], 'development_ndcg10'),
              43: curve_rows(new[43]['development_curve'], 'nDCG@10')}
    initial = {17: original['initial_step0_descriptive_not_selection_eligible']['query_macro'],
               29: new[29]['initial_query_macro'],
               43: new[43]['initial_step0_not_selection_eligible']}
    controls = {'BM25': baseline['controls_same1960_query_axis']['BM25']['query_macro_recomputed_from_stored_ranks'],
                'initial_dense_pool': initial[17]}
    population = {key: baseline['population'][key]
                  for key in ['training_queries', 'training_documents', 'selection_queries', 'native_candidates']}
    require(population == new[43]['population'], 'Seed43 population differs')
    require(new[29]['selected']['rank_artifacts']['queries'] == population['selection_queries']
            and new[29]['selected']['rank_artifacts']['candidates'] == population['native_candidates'],
            'Seed29 selected rank population differs')
    rows = []
    for seed in [17, 29, 43]:
        selected = original['selected'] if seed == 17 else new[seed]['selected']
        best = max(curves[seed], key=lambda row: row['nDCG@10'])
        require(best['step'] == selected['step']
                and best['nDCG@10'] == selected['query_macro']['nDCG@10'], 'Selection does not replay')
        require(initial[seed] == initial[17], 'Initial pooled metric controls differ')
        endpoint = curves[seed][-1]['nDCG@10']
        rows.append({'seed': seed, 'run_id': configs[seed]['run_id'],
                     'selected_step': selected['step'], 'selected_query_macro': selected['query_macro'],
                     'endpoint_step': 10000, 'endpoint_nDCG@10': endpoint,
                     'endpoint_minus_selected_nDCG@10': endpoint - best['nDCG@10'],
                     'selected_minus_controls': {name: {metric: value - metrics[metric]
                         for metric, value in selected['query_macro'].items()} for name, metrics in controls.items()},
                     'complete_native_child_cost': costs[seed],
                     'positive_step_DEV_curve': curves[seed]})
    aggregate = {metric: summary([row['selected_query_macro'][metric] for row in rows])
                 for metric in rows[0]['selected_query_macro']}
    fixed_step_curve = [{'step': curves[17][index]['step'],
                         'nDCG@10_across_seeds': summary([curves[seed][index]['nDCG@10'] for seed in [17, 29, 43]])}
                        for index in range(51)]
    report = {'schema': 'phase2_legal_seed_DEV_variability/1', 'population': population,
              'seeds': rows, 'selected_metrics_across_seeds': aggregate,
              'endpoint_nDCG@10_across_seeds': summary([row['endpoint_nDCG@10'] for row in rows]),
              'fixed_step_DEV_curve_no_new_checkpoint_selection': fixed_step_curve,
              'fixed_controls_same_observed_query_axis': controls,
              'recipe_comparison': 'Only seed/run_id differ; data order and negative pools are NOT stream-matched',
              'selection': {'eligible_steps_per_seed': [1, *range(200, 10001, 200)],
                            'rule': 'Earliest strict improvement, initial step0 excluded; existing per-seed selection replayed'},
              'cost_accounting': {
                  'complete_native_child_cpu_seconds_sum_all3': sum(row['whole_child_cpu_seconds'] for row in costs.values()),
                  'complete_native_child_wall_work_seconds_sum_not_elapsed': sum(row['whole_child_wall_seconds'] for row in costs.values()),
                  'new_two_children_observed_elapsed_union_seconds': max(ends) - min(starts),
                  'new_two_children_observed_overlap_seconds': min(ends) - max(starts),
                  'observer_and_analysis_cpu_not_included': True,
                  'failed_seed29_post_exit_analysis_cpu_seconds': None,
                  'boundary': 'Contained producer timers are not added; no wall*threads CPU estimate. Not complete campaign cost or isolated throughput.'},
              'planning_only_five_retrains_at_mean_of_two_new_children': {
                  'serialized_whole_child_wall_work_seconds': 5 * statistics.fmean([costs[s]['whole_child_wall_seconds'] for s in [29, 43]]),
                  'whole_child_cpu_seconds': 5 * statistics.fmean([costs[s]['whole_child_cpu_seconds'] for s in [29, 43]]),
                  'boundary': 'Extrapolation only, not a final seed plan, observed new cost, or promised concurrent elapsed time; adapted/other candidates need their own pilot variability.'},
              'interpretation': [
                  'Conditional retraining variability on observed DEV only; no fresh query access, new training, inference, or checkpoint choice.',
                  'Seed17 chose the architecture/hyperparameters; only29/43 were prospective replications. Three selected scores are not an unbiased final-test estimate.',
                  'Sample SD across3 seeds is descriptive, not an example-sampling interval or significance/equivalence result.',
                  'All three endpoints are below their existing selected DEV checkpoint; longer training alone does not monotonically improve this pooled recipe.',
                  'Parameterless weighted composer; learned query/document heads require learned-space query inference and index rebuilding.',
                  'This is not a ModernBERT component attribution, encoder-adaptation result, complete strong-baseline comparison, independent reproduction, or candidate/statistical freeze.',
                  'Seed29 native CLI exited0; its observer subsequently failed a false composer-tensor assertion. Original failure retained; metadata/tensor-only recovery did not retrain.'],
              'input_bindings': list(inputs.files.values()),
              'analysis_wall_seconds': time.perf_counter() - started}
    require(all(row['endpoint_minus_selected_nDCG@10'] < 0 for row in rows), 'Endpoint interpretation invalid')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'output': str(args.output), 'selected_nDCG@10': aggregate['nDCG@10'],
                      'endpoints': report['endpoint_nDCG@10_across_seeds'],
                      'analysis_wall_seconds': report['analysis_wall_seconds']}))


if __name__ == '__main__':
    main()
