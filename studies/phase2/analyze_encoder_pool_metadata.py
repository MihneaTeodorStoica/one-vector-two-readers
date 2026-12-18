"""CPU-only, source-bound pool/coverage accounting for a completed encoder run.

Reads retained JSON metadata only: no model, tokenizer, vectors, resampling,
mask reconstruction, new scoring, active-run payloads or final outcomes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
import time

sys.dont_write_bytecode = True
from analyze_modern_curve import Inputs, require, stats
import encoder_scientific

SCHEMA = 'phase2_encoder_closed_pool_metadata/1'
GENERATION = re.compile(r'step_(\d{8})_([0-9a-f]{32})_[0-9a-f]{8}')


def generation_identity(relative):
    parts = Path(relative).parts
    require(len(parts) == 3 and parts[0] == 'generations'
            and parts[2] == 'recovery.pt', 'Unexpected recovery pointer')
    match = GENERATION.fullmatch(parts[1])
    require(match is not None, 'Malformed recovery generation')
    return int(match[1]), match[2]


def committed_intervals(attempts, latest):
    """Follow explicit recovery parents, not attempt order or maximum step."""
    starts = {}
    for row in attempts:
        if row['event'] == 'start':
            require(row['attempt_id'] not in starts, 'Duplicate attempt start')
            starts[row['attempt_id']] = row
    step, owner = generation_identity(latest['checkpoint'])
    require(step == latest['step'] and owner == latest['attempt_id'],
            'Latest pointer and generation disagree')
    intervals, visited = {}, set()
    upper = step
    while True:
        require(owner in starts and owner not in visited, 'Missing/cyclic recovery ancestry')
        visited.add(owner)
        start = starts[owner]
        lower = start['restored_step']
        require(type(lower) is int and 0 <= lower <= upper <= start['endpoint'],
                'Recovery boundaries are inconsistent')
        intervals[owner] = (lower, upper)
        if start['restored_checkpoint'] is None:
            require(lower == 0 and start['restored_checkpoint_sha256'] is None,
                    'Pristine attempt has a nonzero boundary or hidden recovery hash')
            break
        parent_step, parent = generation_identity(start['restored_checkpoint'])
        require(parent_step == lower and start['restored_checkpoint_sha256'],
                'Restored parent boundary/hash missing')
        owner, upper = parent, lower
    return intervals


def canonical_records(records, intervals, endpoint):
    committed, rolled_back = {}, []
    for row in records:
        interval = intervals.get(row['attempt_id'])
        if interval is not None and interval[0] < row['step'] <= interval[1]:
            require(row['step'] not in committed, 'Duplicate canonical update')
            committed[row['step']] = row
        else:
            rolled_back.append(row)
    require(set(committed) == set(range(1, endpoint + 1)), 'Missing canonical updates')
    return [committed[step] for step in range(1, endpoint + 1)], rolled_back


def distribution(values):
    values = list(values)
    return {**stats(values), 'histogram': dict(sorted(Counter(values).items()))}


def analyze(declaration_pin):
    started = time.perf_counter()
    inputs = Inputs()

    def read(pin):
        identity = inputs.bind(pin['path'], pin['sha256'])
        require(identity['bytes'] == pin['bytes'], 'Input byte length differs')
        return inputs.json(pin['path'])

    declaration = read(declaration_pin)
    require(declaration['schema'] == SCHEMA
            and declaration['neural_or_new_scoring_authorized'] is False,
            'Explicit closed metadata declaration required')
    require(Path(declaration['driver']['path']) == Path(__file__).resolve(), 'Different driver')
    read_driver = inputs.bind(__file__, declaration['driver']['sha256'])
    require(read_driver['bytes'] == declaration['driver']['bytes'], 'Driver byte length differs')
    resource.setrlimit(resource.RLIMIT_AS, (declaration['maximum_address_space_bytes'],) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (declaration['maximum_cpu_seconds'],) * 2)
    deadline = started + declaration['maximum_wall_seconds']
    wrapper = encoder_scientific._cache(declaration['storage_reservation']['path'])
    inputs.bind(declaration['storage_reservation']['path'], declaration['storage_reservation']['sha256'])
    budget = wrapper.OutputBudget(declaration['storage_limits'])
    output = budget.path(declaration['output_namespace'])
    require(output.is_relative_to(Path(declaration['science_root']) / 'outputs' / 'analysis'),
            'Output is not the secondary analysis namespace')
    output_bytes = 0

    def emit(name, payload):
        nonlocal output_bytes
        if not isinstance(payload, bytes):
            payload = (json.dumps(payload, sort_keys=True, allow_nan=False) + '\n').encode()
        output_bytes += len(payload)
        require(output_bytes <= declaration['maximum_namespace_bytes']
                and time.perf_counter() < deadline, 'Output/wall allocation exceeded')
        with budget.open(output / name, 'xb') as handle:
            handle.write(payload)

    whole = read(declaration['completion'])
    require(whole['schema'] == 'phase2_full_large_weighted_science1000_completed/1'
            and whole['actual_clock']['gnu_exit_status_field'] == 0
            and whole['compact_execution_evidence']['event'] == 'completed'
            and whole['compact_execution_evidence']['result_status'] == 'completed',
            'Not the authenticated completed weighted run')
    latest = read(whole['latest'])
    require(latest == whole['latest_state'], 'Completed latest pointer changed')
    directory = Path(whole['latest']['path']).parent
    require(directory == Path(declaration['closed_run_directory']), 'Closed run differs')
    resolved = read(declaration['resolved'])
    result = read(declaration['result'])
    population = read(declaration['population'])
    cfg = resolved['config']
    require(declaration['resolved']['sha256'] == latest['resolved_sha256']
            and declaration['population']['sha256'] == resolved['population_file_sha256']
            and result['status'] == 'completed' and result['step'] == latest['step'] == cfg['steps']
            and result['run_id'] == cfg['run_id'] == declaration['expected_run_id']
            and result['latest_checkpoint_sha256'] == latest['checkpoint_sha256']
            and result['resolved_sha256'] == latest['resolved_sha256'], 'Completed run identities differ')
    for name in ('resolved', 'result', 'population', 'learning'):
        expected_name = name + ('.jsonl' if name == 'learning' else '.json')
        require(Path(declaration[name]['path']) == directory / expected_name,
                'Only explicit closed-run metadata is admitted')
    attempts = [row for _, row in inputs.rows(whole['attempts']['path'])]
    read_attempts = inputs.bind(whole['attempts']['path'], whole['attempts']['sha256'])
    require(read_attempts['bytes'] == whole['attempts']['bytes']
            and attempts == whole['attempt_ledger'], 'Closed attempt ledger differs')
    intervals = committed_intervals(attempts, latest)
    require(all(row.get('resolved_sha256', latest['resolved_sha256']) == latest['resolved_sha256']
                for row in attempts), 'Attempt configuration differs')
    require(any(row['event'] == 'end' and row['attempt_id'] == latest['attempt_id']
                and row['committed_step'] == latest['step']
                and row['checkpoint_sha256'] == latest['checkpoint_sha256'] for row in attempts),
            'Latest attempt has not ended at the authenticated endpoint')
    inputs.bind(declaration['learning']['path'], declaration['learning']['sha256'])
    records = [row for _, row in inputs.rows(declaration['learning']['path'])]
    require(inputs.files[str(Path(declaration['learning']['path']).resolve())]['bytes']
            == declaration['learning']['bytes'], 'Learning byte length differs')
    canonical, rolled_back = canonical_records(records, intervals, latest['step'])
    require(all(row['attempt_id'] in {attempt['attempt_id'] for attempt in attempts}
                for row in records), 'Unknown logged attempt')
    documents = {row['id']: row for row in population['train_documents']}
    queries = {row['id']: row for row in population['train_queries']}
    require(len(documents) == len(population['train_documents'])
            and len(queries) == len(population['train_queries']), 'Duplicate admitted IDs')
    require(all(row['split'] == 'train' and row.get('fit_admission') is not False
                and row['source'] in cfg['train_sources'] for row in [*documents.values(), *queries.values()]),
            'Nonfitting or undeclared-source metadata')
    require(all(row['positive_ids'] and set(row['positive_ids']) <= documents.keys()
                for row in queries.values()), 'Admitted query lacks its fitting positives')
    qpresent, dpresent = Counter(), Counter()
    counts = defaultdict(lambda: defaultdict(list))
    pool_sizes, loss, gradient, clipped, curve = [], [], [], [], []
    totals = Counter()
    for row in canonical:
        require(time.perf_counter() < deadline, 'Metadata analysis deadline exceeded')
        require(row['actual_query_batch_size'] == cfg['query_batch_size']
                and row['gradient_accumulation_steps'] == cfg['gradient_accumulation_steps']
                and len(row['batches']) == cfg['gradient_accumulation_steps'], 'Accumulation contract differs')
        for index, batch in enumerate(row['batches']):
            qids, dids = batch['query_ids'], batch['document_ids']
            candidates, positives, negatives = (batch[key] for key in (
                'effective_candidate_counts', 'effective_positive_counts', 'effective_negative_counts'))
            require(batch['step'] == row['step'] and batch['accumulation_index'] == index
                    and len(qids) == len(set(qids)) == cfg['query_batch_size']
                    and set(qids) <= queries.keys() and set(dids) <= documents.keys()
                    and len(dids) == len(set(dids)) == batch['candidate_count_before_per_query_masks']
                    and len(dids) >= cfg['candidate_count']
                    and len(candidates) == len(positives) == len(negatives) == len(qids),
                    'Logged logical pool axes differ')
            require(all(type(c) is int and type(p) is int and type(n) is int
                        and 1 <= p <= c <= len(dids) and n >= 0 and c == p + n
                        for c, p, n in zip(candidates, positives, negatives, strict=True)),
                    'Logged positive/negative denominator is inconsistent')
            qpresent.update(qids)
            dpresent.update(dids)
            pool_sizes.append(len(dids))
            totals.update(query_presentations=len(qids), document_presentations=len(dids),
                          positive_edge_presentations=sum(positives), allowed_negative_pairs=sum(negatives),
                          candidate_masked_pairs=len(qids) * len(dids) - sum(candidates))
            for qid, c, p, n in zip(qids, candidates, positives, negatives, strict=True):
                target = counts[queries[qid]['source']]
                for key, value in (('allowed_candidates', c), ('effective_positives', p), ('allowed_assumed_negatives', n)):
                    target[key].append(value)
        loss.append(row['loss'])
        gradient.append(row['gradient_norm_before_clip'])
        clipped.append(row['clipped'])
        if 'development_ndcg10' in row:
            require(math.isfinite(row['development_ndcg10']), 'Nonfinite saved DEV value')
            curve.append({'step': row['step'], 'attempt_id': row['attempt_id'],
                          'diagnostic_query_macro_nDCG@10': row['development_ndcg10'],
                          'producer_elapsed_before_current_DEV_and_commit_seconds': row['elapsed']})
    require([row['step'] for row in curve] == cfg['eval_steps'], 'Selection opportunities differ')
    for key in ('query_presentations', 'document_presentations', 'positive_edge_presentations', 'candidate_masked_pairs'):
        require(totals[key] == result['canonical_exposures'][key], 'Canonical exposure differs: ' + key)
    require(canonical[-1]['canonical_exposures'] == result['canonical_exposures']
            and canonical[-1]['unique_exposures'] == result['unique_exposures'], 'Endpoint counters differ')
    observed = {'queries': len(qpresent), 'documents': len(dpresent),
                'groups': len({documents[key]['group'] for key in dpresent}),
                'document_texts': len({documents[key]['normalized_text_sha256'] for key in dpresent}),
                'query_wordings': len({queries[key]['normalized_text_sha256'] for key in qpresent})}
    require(all(value == result['unique_exposures'][key] for key, value in observed.items()),
            'Observed unique exposure differs')
    selection = read(whole['selection'])
    best = max(curve, key=lambda row: row['diagnostic_query_macro_nDCG@10'])
    require(selection == whole['selection_metadata'] and selection['step'] == best['step'] == result['selected_step']
            and selection['value'] == best['diagnostic_query_macro_nDCG@10'] == result['best_development_ndcg10'],
            'Saved DEV selection differs')
    by_source = {}
    for source in sorted(cfg['train_sources']):
        qs = [key for key, value in queries.items() if value['source'] == source]
        ds = [key for key, value in documents.items() if value['source'] == source]
        by_source[source] = {
            'eligible_queries': len(qs), 'observed_query_ids': sum(key in qpresent for key in qs),
            'query_presentations': sum(qpresent[key] for key in qs),
            'presentations_per_eligible_query_including_zeros': distribution(qpresent[key] for key in qs),
            'eligible_documents': len(ds), 'observed_document_ids': sum(key in dpresent for key in ds),
            'document_presentations': sum(dpresent[key] for key in ds),
            'presentations_per_eligible_document_including_zeros': distribution(dpresent[key] for key in ds),
            'annotated_positive_ids_per_eligible_query': distribution(len(queries[key]['positive_ids']) for key in qs),
            **{key + '_per_query_presentation': distribution(values) for key, values in counts[source].items()}}
    windows = []
    for low in range(0, len(canonical), 200):
        high = min(low + 200, len(canonical))
        windows.append({'first_step': low + 1, 'last_step': high,
                        'loss': stats(loss[low:high]), 'gradient_norm_before_clip': stats(gradient[low:high]),
                        'clipped_updates': sum(clipped[low:high])})
    inputs.stable()
    require('torch' not in sys.modules and 'transformers' not in sys.modules, 'Neural import occurred')
    report = {'schema': SCHEMA, 'declaration': declaration_pin, 'run_id': cfg['run_id'],
              'status': 'complete', 'canonical_updates': len(canonical),
              'committed_attempt_intervals': intervals, 'logged_optimizer_updates': len(records),
              'rolled_back_logged_optimizer_updates': len(rolled_back),
              'rolled_back_logged_query_presentations': sum(len(b['query_ids']) for row in rolled_back for b in row['batches']),
              'canonical_count_totals': dict(totals), 'rederived_unique_exposures': observed,
              'producer_canonical_exposures': result['canonical_exposures'],
              'producer_unique_exposures': result['unique_exposures'], 'by_source': by_source,
              'candidate_pool_size_per_logical_batch': distribution(pool_sizes),
              'diagnostic_selection_curve': curve, 'selected_diagnostic_step': selection['step'],
              'optimization_windows': windows,
              'paid_work': {key: whole[key] for key in (
                  'initial_attempt_wall_seconds', 'continuation_wall_seconds',
                  'paid_first_and_successful_continuation_wall_seconds',
                  'pre_model_failed_resume_wall_seconds_separate')},
              'producer_nonadditive_elapsed_seconds': result['elapsed'],
              'producer_attempted_work_lower_bound': result['completed_attempted_work_lower_bound'],
              'neural_imported': False, 'input_bindings': list(inputs.files.values()),
              'analysis_seconds_through_assembly': time.perf_counter() - started,
              'process_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'limits': ['Counts describe recorded presentations, not independent observations or semantic diversity.',
                         'Allowed negatives are assumed negatives, not verified irrelevant documents.',
                         'The pool minimum is not the per-query negative denominator; accumulation does not enlarge a logical pool.',
                         'Saved DEV values are diagnostic, selected repeatedly, and are not full-native retrieval results.',
                         'No model execution, resampling, mask/rank reconstruction, causal test, final outcomes or active-run inspection.',
                         'Source is not a randomized intervention; distributions do not identify causes of degradation.',
                         'Producer exposure counters are retained as defined, not converted into measured total FLOPs.']}
    budget.mkdir(output, exist_ok=False)
    emit('source.py', Path(__file__).read_bytes())
    emit('declaration.json', Path(declaration_pin['path']).read_bytes())
    emit('receipt.json', report)
    print(json.dumps({'output': str(output / 'receipt.json'), 'canonical_updates': len(canonical),
                      'rolled_back_updates': len(rolled_back), 'analysis_seconds': report['analysis_seconds_through_assembly'],
                      'neural_imported': False}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration-pin', required=True)
    args = parser.parse_args()
    analyze(json.loads(args.declaration_pin))
