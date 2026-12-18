"""CPU1 comparison of explicitly supplied completed modern DEV curve reports.

Hash actual ordered streams, masks and learning rates; do not infer matching from
exposure totals. Inspect initialized head tensors, never run a model or encoder.
A partial cohort is explicitly named and is not a completed eight-arm campaign.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource
import sys
import time

sys.dont_write_bytecode = True
from analyze_modern_curve import Inputs, THREADS, require, value_sha

BASE = Path(__file__).resolve().parent
LEARNING = ('step', 'query_ids', 'document_ids', 'candidate_count',
            'effective_assumed_negatives_per_query', 'effective_assumed_negatives',
            'document_token_presentations', 'leaf_presentations', 'next_update_lr')
AUDIT = ('step', 'document_ids', 'candidate_count', 'assumed_negatives_per_query',
         'positives_per_query', 'positive_mask', 'allowed_mask', 'actual_update_lr')


def add(hasher, value):
    hasher.update(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n')


def log_digest(inputs, path, fields, updates):
    digest = hashlib.sha256()
    count = 0
    for line, row in inputs.rows(path):
        count += 1
        require(line == count == row['step'] and count <= updates, 'Unique ordered unreplayed log required')
        add(digest, {key: row[key] for key in fields})
    require(count == updates, 'Incomplete trajectory')
    return {'sha256': digest.hexdigest(), 'updates': count, 'fields': list(fields)}


def heads(inputs, initial):
    import torch
    torch.set_num_threads(1)
    inputs.reference(initial['artifact'])
    state = torch.load(initial['artifact']['file'], map_location='cpu', weights_only=False)
    require(state['step'] == 0, 'Initial weights only')
    result = {}
    for prefix in ('query.', 'document.'):
        keys = sorted(key for key in initial['parameter_shapes_dtypes'] if key.startswith(prefix))
        require(keys, 'Missing initialized head')
        digest = hashlib.sha256()
        for key in keys:
            tensor = state['model'][key].detach().cpu().contiguous()
            add(digest, [key, list(tensor.shape), str(tensor.dtype)])
            digest.update(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        result[prefix[:-1]] = digest.hexdigest()
    return result


def summarize(inputs, path):
    report = inputs.json(path)
    require(report['analysis_status'] == 'complete' and report['actual_updates'] > 0, 'Completed curve required')
    inputs.reference(report['implementation'])
    run = Path(report['run_directory']).resolve(strict=True)
    pins = {str(Path(row['file']).resolve()): row for row in report['authenticated_or_observed_input_bindings']}
    for name in ('resolved.json', 'learning.jsonl', 'modern_updates.jsonl'):
        target = (run / name).resolve(strict=True)
        require(str(target) in pins, 'Raw log not authenticated by curve')
        inputs.reference(pins[str(target)])
    cfg = report['resolved_config']
    require(inputs.json(run / 'resolved.json')['config'] == cfg, 'Resolved config differs')
    require(report['exposure']['learning_rows'] == report['actual_updates']
            == report['exposure']['optimizer_audit_rows'], 'Replay requires a different canonicalization; not silently discarded')
    initial = report['authentication']['checkpoints']['initial0']
    head_hashes = heads(inputs, initial)
    learning = log_digest(inputs, run / 'learning.jsonl', LEARNING, report['actual_updates'])
    audit = log_digest(inputs, run / 'modern_updates.jsonl', AUDIT, report['actual_updates'])
    normalized_cfg = json.loads(json.dumps(cfg))
    del normalized_cfg['run_id']
    normalized_cfg['modern'].pop('architecture')
    resources = report['cost']['raw_resource_rows']
    last = report['training_windows_every1000_updates'][-1]
    return {'curve': inputs.bind(path), 'run_id': report['run_id'], 'run_directory': str(run),
            'updates': report['actual_updates'], 'unchanged_full_schedule_updates': report['unchanged_full_schedule_updates'],
            'architecture': cfg['modern']['architecture'], 'config_excluding_run_id_and_architecture_sha256': value_sha(normalized_cfg),
            'initial_head_tensor_sha256': head_hashes, 'learning_stream': learning, 'optimizer_audit_stream': audit,
            'parameter_index_contract': report['parameter_index_contract'],
            'initial0_query_macro': report['initial0_native_metrics'],
            'selected_step': report['selection']['selected_step'], 'selected_query_macro': report['selection']['selected_query_macro'],
            'endpoint_query_macro': report['endpoint_native_metrics']['query_macro'],
            'eligible_selection_opportunities': report['selection']['eligible_canonical_opportunities'],
            'last_training_window': {key: last[key] for key in ('first_step', 'last_step', 'updates', 'loss', 'gradient_norm_before_clipping', 'clipped_updates')},
            'canonical_exposure': report['exposure']['canonical_checkpoint_trajectory'],
            'peak_gpu_allocated_bytes': max(row['peak_gpu_allocated_bytes'] for row in resources),
            'peak_rss_kib': max(row['maxrss_kib'] for row in resources),
            'retired_checkpoint_payloads': len(report['authentication']['retention_history']['explicitly_retired_payloads']),
            'retired_payload_bytes': sum(row['bytes'] for row in report['authentication']['retention_history']['explicitly_retired_payloads'].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--curve', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tool-sha256', required=True)
    parser.add_argument('--science-plan', type=Path, required=True)
    parser.add_argument('--science-plan-sha256', required=True)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and all(os.environ.get(k) == '1' for k in THREADS), 'CPU1 with CUDA hidden required')
    paths = [path.resolve(strict=True) for path in args.curve]
    output = args.output.resolve()
    require(len(paths) >= 2 and len(set(paths)) == len(paths) and all(p.is_relative_to(BASE) for p in paths), 'At least two distinct Phase2 reports required')
    require(output.is_relative_to(BASE) and output.parent.is_dir() and not output.exists(), 'Fresh Phase2 JSON output required')
    started = time.perf_counter()
    inputs = Inputs()
    source = inputs.bind(__file__, args.tool_sha256)
    inputs.bind(BASE / 'analyze_modern_curve.py')
    code = 0
    try:
        science = inputs.json(args.science_plan, args.science_plan_sha256)
        expected = {str(Path(row['run_directory']).resolve()): row for row in science['runs']}
        require(len(expected) == len(science['runs']) == 8, 'Original eight distinct scientific runs required')
        rows = [summarize(inputs, path) for path in paths]
        require(len({row['run_id'] for row in rows}) == len(rows), 'Duplicate training lineage')
        require(len({row['updates'] for row in rows}) == 1, 'Matched actual phase boundaries required')
        for row in rows:
            require(row['run_directory'] in expected, 'Condition is outside original scientific plan')
            declared = expected[row['run_directory']]
            inputs.reference(declared['config'])
            row['condition'] = declared['condition']
        pairs = []
        for left, right in itertools.combinations(rows, 2):
            pairs.append({'left': left['run_id'], 'right': right['run_id'],
                          'same_config_except_run_id_architecture': left['config_excluding_run_id_and_architecture_sha256'] == right['config_excluding_run_id_and_architecture_sha256'],
                          'same_actual_ordered_learning_fields': left['learning_stream'] == right['learning_stream'],
                          'same_actual_ordered_masks_negatives_LR': left['optimizer_audit_stream'] == right['optimizer_audit_stream'],
                          'identical_initial_head_tensors': {head: left['initial_head_tensor_sha256'][head] == right['initial_head_tensor_sha256'][head] for head in ('query', 'document')},
                          'same_canonical_exposure_totals_and_ID_histograms': left['canonical_exposure'] == right['canonical_exposure']})
        inputs.stable()
        result = {'schema': 'phase2_modern_cohort_analysis/1', 'status': 'complete', 'source': source,
                  'science_plan': inputs.bind(args.science_plan),
                  'explicit_completed_conditions': len(rows),
                  'missing_conditions': [row['condition'] for directory, row in expected.items() if directory not in {r['run_directory'] for r in rows}],
                  'complete_eight_arm_cohort': {r['run_directory'] for r in rows} == set(expected),
                  'rows': rows, 'pairwise_observed_controls': pairs,
                  'operations': {'device': 'cpu', 'threads': 1, 'model_or_encoder_constructed': False, 'training_or_inference': False, 'new_predictions': False, 'CUDA_API_called': False, 'final_queries_opened': False, 'input_mutations': False},
                  'limits': ['Observed DEV only; all explicitly supplied conditions reported, no new selection or confirmation.',
                             'Learning/audit digests compare exact ordered logged fields, not merely total exposure. Source-policy correctness belongs to each bound curve analysis.',
                             'Initial query/document tensor hashes test head initialization identity, not equal trained mappings or pure architecture attribution.',
                             'Width, depth, block/init policy and head constructor RNG can differ together. Matched exposure is not matched compute or evidence of statistical superiority.',
                             'A partial cohort does not certify any omitted or still-running condition. Full50k schedules remain unchanged.',
                             'Retired bytes are logical authenticated payload bytes, not measured physical filesystem space returned. Historical retired tensors are not recoverable.']}
    except Exception as exc:
        code = 1
        result = {'schema': 'phase2_modern_cohort_analysis/1', 'status': 'failed', 'error': {'type': type(exc).__name__, 'message': str(exc)}, 'source': source}
    result['input_bindings'] = list(inputs.files.values())
    result['analysis_resources_before_serialization'] = {'wall_seconds': time.perf_counter() - started,
        'cpu_user_seconds': resource.getrusage(resource.RUSAGE_SELF).ru_utime,
        'cpu_system_seconds': resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    with output.open('x') as handle:
        handle.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': result['status'], 'output': inputs.bind(output)}), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
