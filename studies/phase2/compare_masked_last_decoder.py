"""Compare closed END/root and last-visible TRAIN journals without model execution."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import resource
import statistics
import time

from analyze_modern_curve import Inputs, require

SCHEMA = 'phase2_masked_last_decoder_pair/1'
CONFIG_KEYS = ('seed', 'steps', 'batch_size', 'microbatch', 'dimension', 'decoder_hidden',
               'precision', 'lr', 'weight_decay', 'warmup', 'min_lr_ratio', 'clip',
               'curriculum', 'mask_fraction', 'mask_span', 'checkpoint_every')
DOSE_KEYS = ('optimizer_updates', 'document_span_presentations', 'chunk_presentations',
             'masked_chunk_predictions', 'visible_chunk_presentations',
             'represented_content_tokens', 'hidden_content_tokens', 'new_encoder_forward_calls')
WINDOWS = ((1, 100), (7401, 7500), (7501, 7600), (9901, 10000))


def compare(declaration_pin):
    started = time.perf_counter()
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    inputs = Inputs()

    def read(item):
        actual = inputs.bind(item['path'], item['sha256'])
        require(actual['bytes'] == item['bytes'], 'Declared input size differs')
        return inputs.json(item['path'])

    declaration = read(declaration_pin)
    require(declaration['schema'] == SCHEMA and declaration['GPU_authorized'] is False,
            'Read-only CPU declaration required')
    require(Path(declaration['analysis_driver']['path']).resolve() == Path(__file__).resolve(), 'Wrong analysis source')
    read_source = inputs.bind(__file__, declaration['analysis_driver']['sha256'])
    require(read_source['bytes'] == declaration['analysis_driver']['bytes'], 'Analysis source size differs')
    whole = {name: read(item) for name, item in declaration['whole_completions'].items()}
    require(set(whole) == {'end', 'last'}, 'Exactly END and last-visible completions required')
    require(whole['end']['job'] == 'bg_268' and whole['end']['external_time']['actual_cli_exit_code'] == 0,
            'Original END whole completion required')
    require(whole['last']['job'] == 'bg_297' and whole['last']['actual_cli_exit_code'] == 0
            and whole['last']['observed_status'] == 'actual_whole_background_tool_completion_delivered',
            'Actual last-visible whole completion required')
    resolved, results = {}, {}
    for name, item in whole.items():
        results[name] = read(item['result'])
        require(results[name] == item['actual_result'] and results[name]['step'] == 10000
                and results[name]['schedule_completed'] is True, 'Fixed completed endpoint required')
        resolved[name] = read(item['resolved'])
        require(read(item['config']) == resolved[name]['config'], 'Resolved configuration differs')
    a, b = resolved['end'], resolved['last']
    require(all(a['config'][key] == b['config'][key] for key in CONFIG_KEYS), 'Common optimization or sampler differs')
    require(a['population'] == b['population'] and a['interface'] == b['interface']
            and a['availability'] == b['availability'], 'Population or frozen feature interface differs')
    require(b['config']['reference_config'] == whole['end']['config']
            and b['initialization']['resolved'] == whole['end']['resolved']
            and b['initialization']['native_common_initialization_proven'] is True
            and b['initialization']['decoder_sha256'] == whole['last']['common_initial_decoder_sha256'],
            'Recorded common initial decoder extraction differs')
    require(declaration['initialization_manifest'] == b['initialization']['manifest'], 'Wrong initial manifest')
    initialization = read(declaration['initialization_manifest'])
    require(initialization['step'] == 0 and initialization['resolved_sha256'] == whole['end']['resolved']['sha256']
            and initialization['artifacts']['checkpoint.pt'] == b['initialization']['checkpoint']
            and b['config']['position_hidden'] == a['config']['dimension'], 'Untrained decoder donor differs')
    for name, item in whole.items():
        for key in ('work', 'learning'):
            actual = inputs.bind(item[key]['path'], item[key]['sha256'])
            require(actual['bytes'] == item[key]['bytes'] and Path(item[key]['path']).parent == Path(item['result']['path']).parent,
                    'Wrong closed journal binding')
    totals, sources = Counter(), Counter()
    differences = {}
    baseline_max_abs_difference = 0.
    losses = {window: {'end': [], 'last': [], 'last_minus_end': []} for window in WINDOWS}
    streams = [inputs.rows(whole[name][kind]['path']) for kind in ('work', 'learning') for name in ('end', 'last')]
    updates = 0
    for step, rows in enumerate(zip_longest(*streams), 1):
        require(all(row is not None for row in rows), 'Different journal lengths')
        ew, lw, el, ll = [row[1] for row in rows]
        require(all(row['step'] == step for row in (ew, lw, el, ll)), 'Noncontiguous or duplicate step')
        require(ew['event'] == lw['event'] == 'intent', 'Unexpected work event')
        if ew['spans'] != lw['spans']:
            differences.setdefault('ordered_spans_including_exact_masks', step)
        require(len(ew['spans']) == a['config']['batch_size'], 'Wrong span batch')
        for span in ew['spans']:
            length = span['end_leaf'] - span['start_leaf']
            mask = span['masked_positions']
            require(0 < len(mask) < length and len(set(mask)) == len(mask)
                    and all(type(index) is int and 0 <= index < length for index in mask), 'Invalid recorded mask')
            sources[span['source']] += 1
        for key in DOSE_KEYS:
            values = [ew['scheduled_work_not_completed'][key], lw['scheduled_work_not_completed'][key],
                      el['completed_work'][key], ll['completed_work'][key]]
            if len(set(values)) != 1:
                differences.setdefault(key, step)
            totals[key] += values[0]
        require(el['learning_rate'] == ll['learning_rate'], 'Learning-rate schedule differs')
        for row in (el, ll):
            require(math.isfinite(row['cosine_distance']), 'Nonfinite training loss')
        baseline_max_abs_difference = max(baseline_max_abs_difference,
            abs(el['visible_pool_target_distance'] - ll['visible_pool_target_distance']))
        for window, values in losses.items():
            if window[0] <= step <= window[1]:
                values['end'].append(el['cosine_distance'])
                values['last'].append(ll['cosine_distance'])
                values['last_minus_end'].append(ll['cosine_distance'] - el['cosine_distance'])
        updates += 1
    require(updates == 10000, 'Both complete 10000-update journals required')
    for name in whole:
        require(all(results[name]['work'][key] == totals[key] for key in DOSE_KEYS), 'Endpoint and journal dose differs')
    windows = []
    for (first, last), values in losses.items():
        require(all(len(value) == last - first + 1 for value in values.values()), 'Incomplete loss window')
        windows.append({'first_step': first, 'last_step': last, 'updates': last - first + 1,
                        **{key + '_mean_cosine_distance': statistics.fmean(value) for key, value in values.items()}})
    inputs.stable()
    output = Path(declaration['output_namespace'])
    space = os.statvfs(output.parent)
    require(space.f_bavail * space.f_frsize - (32 << 30) - (64 << 20)
            - declaration['maximum_namespace_bytes'] >= 39752942592, 'Protected future storage reservation unavailable')
    output.mkdir(exist_ok=False)
    receipt = {'schema': SCHEMA, 'updates_compared': updates, 'all_recorded_inputs_and_masks_equal': not differences,
               'first_difference_steps': differences, 'matched_dose': dict(totals), 'spans_by_source': dict(sources),
               'training_only_loss_windows': windows,
               'visible_pool_diagnostic_max_absolute_difference': baseline_max_abs_difference,
               'recorded_common_initial_decoder_sha256': b['initialization']['decoder_sha256'],
               'whole_external_seconds': {'end': whole['end']['external_time']['wall_seconds'],
                                          'last': whole['last']['external_process_clock']['wall_seconds']},
               'input_bindings': list(inputs.files.values()), 'analysis_seconds_through_assembly': time.perf_counter() - started,
               'process_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               'limits': ['Training fit, not held-out reconstruction or retrieval quality; no significance claim.',
                          'Exact recorded ordered spans and masked positions, not a sampler or mask-tensor replay.',
                          'Common decoder initialization uses recorded authenticated extraction; no checkpoint tensor reread.',
                          'Different root capacity and compute; no parameter- or cost-matching claim.',
                          'No model, encoder, tokenizer, feature tensors, final queries or new scoring.']}
    payload = (json.dumps(receipt, indent=2, allow_nan=False) + '\n').encode()
    require(len(payload) <= declaration['maximum_namespace_bytes'] <= 2 << 20, 'Analysis namespace cap exceeded')
    with (output / 'receipt.json').open('xb') as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    print(json.dumps({'receipt': str(output / 'receipt.json'), 'all_recorded_inputs_and_masks_equal': not differences,
                      'updates_compared': updates, 'training_only_loss_windows': windows}), flush=True)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration-pin', required=True)
    compare(json.loads(parser.parse_args().declaration_pin))
