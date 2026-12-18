"""Read-only paired10k stream and small initial-head tensor comparison.

No trained-model execution, sampling, mask/rank reconstruction or fresh scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import resource
import time

from analyze_modern_curve import Inputs, require
from analyze_legal_negative_pool import MATCH_KEYS


def compare(declaration_pin):
    started = time.perf_counter()
    inputs = Inputs()
    def read(item):
        actual = inputs.bind(item['path'], item['sha256'])
        require(actual['bytes'] == item['bytes'], 'Declared input size changed')
        return inputs.json(item['path'])
    declaration = read(declaration_pin)
    require(declaration['schema'] == 'phase2_masked_fresh_end_pair/1'
            and declaration['GPU_authorized'] is False, 'Not the closed paired analysis declaration')
    require(Path(declaration['analysis_driver']['path']).resolve() == Path(__file__).resolve(), 'Wrong declared analysis source')
    inputs.bind(__file__, declaration['analysis_driver']['sha256'])
    resource.setrlimit(resource.RLIMIT_AS, (24 << 30, 24 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    output = Path(declaration['output_namespace'])
    output.mkdir(exist_ok=False)
    def emit(name, value):
        payload = value if isinstance(value, bytes) else (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()
        size = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
        require(size + len(payload) <= declaration['maximum_namespace_bytes'], 'Paired analysis output cap exceeded')
        with (output / name).open('xb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    emit('source.py', Path(__file__).read_bytes())
    emit('declaration.json', Path(declaration_pin['path']).read_bytes())
    whole = {name: read(item) for name, item in declaration['whole_completions'].items()}
    require(set(whole) == {'masked', 'fresh'}, 'Expected one masked and one fresh END run')
    for item in whole.values():
        require(item['observed_status'] == 'actual_whole_background_tool_completion_delivered'
                and item['actual_cli_exit_code'] == 0 and item['scientific_result']['step'] == 10000
                and item['scientific_result']['status'] == 'completed', 'Actual completed whole invocation required')
    resolved = {name: read(item['resolved']) for name, item in whole.items()}
    results = {name: read(item['result']) for name, item in whole.items()}
    cfg = {name: value['config'] for name, value in resolved.items()}
    config_keys = ('seed', 'batch_size', 'candidate_count', 'lr', 'weight_decay', 'warmup', 'steps',
                   'clip', 'temperature', 'eval_every', 'source_query_weights', 'train_sources',
                   'document_microbatch', 'eval_microbatch', 'head_hidden', 'query_projection', 'document_projection')
    require(all(cfg['masked'][key] == cfg['fresh'][key] for key in config_keys), 'Matched optimization/data configuration differs')
    require(cfg['masked']['joint']['architecture'] == cfg['fresh']['joint']['architecture']
            and cfg['masked']['joint']['precision'] == cfg['fresh']['joint']['precision'] == 'bf16', 'Architecture/precision differs')
    require(all(resolved['masked'][key] == resolved['fresh'][key] for key in
                ('feature_manifests', 'query_tables', 'metadata_tables', 'training_documents',
                 'eligible_query_counts_by_source', 'known_positive_policy')), 'Population/mask-source bindings differ')
    logs = declaration['learning']
    for name, item in logs.items():
        require(Path(item['path']) == Path(whole[name]['result']['path']).parent / 'learning.jsonl', 'Wrong closed learning path')
        inputs.bind(item['path'], item['sha256'])
    counts = Counter()
    first_difference = {}
    iterations = 0
    for index, pair in enumerate(zip_longest(inputs.rows(logs['masked']['path']), inputs.rows(logs['fresh']['path'])), 1):
        require(all(item is not None for item in pair), 'Different update row counts')
        a, b = pair[0][1], pair[1][1]
        require(a['step'] == b['step'] == index, 'Noncontiguous/duplicate update step')
        iterations += 1
        for key in MATCH_KEYS:
            if a[key] == b[key]:
                counts[key] += 1
            elif key not in first_difference:
                first_difference[key] = {'step': index, 'masked': a[key], 'fresh': b[key]}
    require(iterations == 10000, 'Not both full10k trajectories')
    stream_result = {'updates_compared': iterations, 'equal_ordered_rows_by_field': dict(counts),
                     'first_difference': first_difference, 'all_recorded_stream_fields_equal': not first_difference,
                     'mask_reconstruction_performed': False,
                     'limit': 'Exact logged IDs/counts/LR/exposure equality plus identical deterministic source/data mask bindings; actual mask tensors were not retained/read/reconstructed'}
    emit('stream_comparison.json', stream_result)

    import torch
    torch.set_num_threads(1)
    require(not torch.cuda.is_initialized(), 'CPU tensor extraction must not initialize CUDA')
    heads = {}
    for name, item in declaration['initial_checkpoints'].items():
        require(Path(item['path']) == Path(whole[name]['result']['path']).parent / 'initial.pt', 'Only common initial checkpoints permitted')
        inputs.bind(item['path'], item['sha256'])
        state = torch.load(item['path'], mmap=True, map_location='cpu', weights_only=False)
        require(state['step'] == 0, 'Not an initial untrained-head snapshot')
        model = state['model']
        selected = {key: tensor for key, tensor in model.items() if key.startswith(('query.', 'document.'))}
        require(sum(tensor.numel() for tensor in selected.values()) == 395008, 'Wrong native query/document head parameter axis')
        heads[name] = {key: {'dtype': str(tensor.dtype), 'shape': list(tensor.shape),
                             'sha256': hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest(),
                             'elements': tensor.numel()} for key, tensor in sorted(selected.items())}
        del selected, model, state
    require(heads['masked'] == heads['fresh'], 'Independent seed18 initial heads differ')
    head_result = {'status': 'bit_identical_initial_seed18_query_and_document_heads', 'tensor_records': heads['fresh'],
                   'elements': 395008, 'source_initial_checkpoints': declaration['initial_checkpoints'],
                   'no_composer_tensor_values_materialized': True, 'model_or_encoder_constructed': False}
    emit('common_initial_head_hashes.json', head_result)
    inputs.stable()
    selected_masked = results['masked']['best_development']
    selected_fresh = results['fresh']['best_development']
    result = {'schema': declaration['schema'], 'stream_comparison': stream_result, 'initial_heads': head_result,
              'selected_native_observed_DEV_nDCG10': {'masked': selected_masked, 'fresh': selected_fresh,
                                                    'masked_minus_fresh': selected_masked - selected_fresh},
              'selected_steps': {name: value['selected_step'] for name, value in results.items()},
              'whole_process_costs': {name: item['external_process_clock'] for name, item in whole.items()},
              'pretraining_paid_separately_seconds': declaration['pretraining_whole_seconds'],
              'analysis_seconds_through_assembly': time.perf_counter() - started,
              'process_peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'input_bindings': list(inputs.files.values()), 'GPU_context_created': torch.cuda.is_initialized(),
              'limits': ['Exploratory single seed, observed DEV-selected; no significance/final or universal claim',
                         'This comparison isolates pretrained versus fresh END under its declared setup, not END versus residual/pooled',
                         'No trained-model construction, encoder/tokenizer/forward, new sampling/scoring, rank/mask reconstruction or old neural proof replay',
                         'Only common395008initial head tensor coordinates are inspected; other checkpoint storage remains mmap-only',
                         'Total-paid-wall baseline is still pending; source/cache and overlappingCPU/I/O costs remain separate']}
    emit('receipt.json', result)
    print(json.dumps({'receipt_path': str(output / 'receipt.json'), 'all_stream_fields_equal': not first_difference,
                      'initial_heads_equal': True, 'masked_minus_fresh_nDCG10': selected_masked - selected_fresh,
                      'wall_seconds': result['analysis_seconds_through_assembly']}, allow_nan=False), flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration-pin', required=True)
    args = parser.parse_args()
    compare(json.loads(args.declaration_pin))
