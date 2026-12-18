"""Authenticated current-weight E5 evaluation on complete native DEV populations.

No training, frozen leaf cache, confirmation permit, query subset, or text limit
exists here. run(config) builds an atomic resumable document-root index, then
scores every official DEV query against the full candidate axis. Incomplete
indexing returns costs/status only, NEVER an effectiveness report. Documents are
encoded once, independently of queries, using the checkpoint producer's actual
NativeEncoder/AdaptRanker and all-token _load_records implementation.

CLI: --config FILE executes; --config DATASET --bind-run RUN --endpoint-kind
selected --write-config NEW captures external publication/checkpoint pins after
selection exists. endpoint_only explicitly captures a recovery endpoint, not a
selected model. Publication files must remain at their captured generation;
rebind only into a NEW output namespace if the producer advances. CPU fp32 is an
explicit evaluation precision override, recorded separately from training bf16.
The constructed_operational scope is restricted to six constructed documents and
two queries and can never produce a complete-native evidence claim.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import sys
import tempfile
import time
import uuid

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
from encoding import NativeEncoder, SPECS, digest, save_json
from native import NativeRanker, native_metrics

# External authority: the released native declarations already used by Phase2.
# No confirmation payload or digest is present in this registry.
NATIVE = {
    'mldr_en': {
        'manifest': 'local/native/mldr_en/manifest.json',
        'manifest_sha256': '45b48f7badc16405ce89d1221a47a24d60a75f44e170da3f2373a673061432b4',
        'dataset': 'Shitao/MLDR', 'revision': 'd67138e705d963e346253a80e59676ddb418810a',
        'documents': 200000, 'queries': 200,
        'corpus_sha256': 'f3a15baf391c3448a6b87eb68b3827628fdaef5b55dcf82e1b240218774cbea1',
        'queries_sha256': '981a2d15cafffa9e145fe41a8c4aed1c3736d67cbf20bdad0023654a99871940',
    },
    'ecthr_pcr': {
        'manifest': 'local/native/ecthr_pcr_v2/manifest.json',
        'manifest_sha256': 'f549937347640521e58c4429d0b3c89cbd4d1e52e58b279b60478f6d4f70f455',
        'dataset': 'RashidHaddad/ECTHR-PCR', 'revision': '8062cc93b20c50cd3fa17e6dd7cf2e81baa187e7',
        'documents': 15729, 'queries': 2186,
        'corpus_sha256': 'f746191283231982d818798501f13ca2fb1216882a102a4576f52fce3715319f',
        'queries_sha256': '1aa17a2d5b5cdab99f51ac59358c231ccdbcf5e1faf7cd805932a726f4e5ce8c',
    },
}
DATASET_KEYS = {'population_role', 'scope', 'source', 'source_manifest', 'source_manifest_sha256',
                'corpus', 'corpus_sha256', 'queries', 'queries_sha256', 'output'}
ENDPOINT_KEYS = {'endpoint_kind', 'run_directory', 'publication_sha256', 'resolved_sha256',
                 'population_sha256', 'checkpoint_sha256', 'selection_sha256'}
DEFAULTS = {'device': 'cuda', 'precision': 'bf16', 'threads': 2, 'shard_documents': 128,
            'document_batch_size': 8, 'leaf_microbatch_size': 32, 'query_microbatch_size': 32,
            'stop_after_shards': 0}
DEPENDENCIES = {'encoding', 'native', 'retrieval', 'onevector.models', 'onevector.artifacts',
                'onevector.evaluate', 'adapt_encoder'}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _pin(value):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('A full lowercase external SHA256 pin is required')
    return value


def _path(value, *, exists=True):
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError('An explicit Phase2 path is required')
    path = Path(value).expanduser().resolve(strict=exists)
    if BASE not in path.parents:
        raise ValueError('Every input/output must remain under studies/phase2')
    return path


def _config(config, *, bound=True):
    # Fail before even resolving a payload path.
    if not isinstance(config, dict) or config.get('population_role') != 'dev':
        raise ValueError('population_role must explicitly be dev; final roles are forbidden')
    required = DATASET_KEYS | (ENDPOINT_KEYS if bound else set())
    if required - set(config) or set(config) - required - set(DEFAULTS):
        raise ValueError(f'Missing/unknown configuration fields: {sorted(required - set(config))}; '
                         f'{sorted(set(config) - required - set(DEFAULTS))}')
    cfg = DEFAULTS | config
    if cfg['scope'] not in {'complete_native_development', 'constructed_operational'}:
        raise ValueError('Unknown DEV scope')
    if cfg['source'] not in NATIVE:
        raise ValueError('Only declared native MLDR/legal sources are supported')
    if Path(cfg['queries']).name != 'dev.queries.jsonl':
        raise ValueError('Only the manifest-declared dev.queries.jsonl is admitted')
    for key in ('source_manifest',):
        if Path(cfg[key]).name != 'manifest.json':
            raise ValueError('A source declaration must be named manifest.json, never a query payload')
    for key in ('threads', 'shard_documents', 'document_batch_size', 'leaf_microbatch_size', 'query_microbatch_size'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(cfg['stop_after_shards']) is not int or cfg['stop_after_shards'] < 0:
        raise ValueError('stop_after_shards must be nonnegative')
    if not isinstance(cfg['device'], str) or re.fullmatch('cpu|cuda(?::[0-9]+)?', cfg['device']) is None:
        raise ValueError('Explicit cpu/cuda device required; no fallback')
    if cfg['precision'] not in {'fp32', 'bf16'} or cfg['device'] == 'cpu' and cfg['precision'] != 'fp32':
        raise ValueError('CPU evaluation requires explicitly declared fp32 precision')
    for key in ('source_manifest_sha256', 'corpus_sha256', 'queries_sha256'):
        _pin(cfg[key])
    if bound:
        if cfg['endpoint_kind'] not in {'selected', 'endpoint_only'}:
            raise ValueError('endpoint_kind must explicitly distinguish selected from endpoint_only')
        for key in ENDPOINT_KEYS - {'endpoint_kind', 'run_directory', 'selection_sha256'}:
            _pin(cfg[key])
        if cfg['endpoint_kind'] == 'selected':
            _pin(cfg['selection_sha256'])
        elif cfg['selection_sha256'] is not None:
            raise ValueError('endpoint_only cannot assert selected-checkpoint status')
    return cfg


def _same(path, other):
    return path.exists() and other.exists() and path.samefile(other)


def _forbid_payload_alias(path, forbidden):
    if any(_same(path, other) for other in forbidden):
        raise ValueError('An artifact aliases a forbidden final query payload')
    if '.queries.' in path.name and path.name not in {'train.queries.jsonl', 'dev.queries.jsonl'}:
        raise ValueError('Non-DEV/non-training query artifacts are forbidden')


class Files:
    def __init__(self, forbidden=()):
        self.forbidden = list(forbidden)
        self.seconds = 0.
        self.bytes = 0
        self.bindings = {}

    def check(self, path, expected, *, implementation=False):
        path = Path(path).resolve(strict=True) if implementation else _path(path)
        _forbid_payload_alias(path, self.forbidden)
        _pin(expected)
        start = time.perf_counter()
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f'Pinned artifact changed: {path}')
        self.seconds += time.perf_counter() - start
        self.bytes += path.stat().st_size
        binding = {'path': str(path), 'sha256': expected, 'bytes': path.stat().st_size}
        self.bindings[str(path)] = binding
        return binding

    def json(self, path, expected):
        self.check(path, expected)
        start = time.perf_counter()
        value = json.loads(Path(path).read_text())
        self.seconds += time.perf_counter() - start
        return value


def development_binding(config, *, bound=True):
    """Authenticate source METADATA only; never hash/read any query payload."""
    cfg = _config(config, bound=bound)
    authority = NATIVE[cfg['source']]
    manifest_path = _path(cfg['source_manifest'])
    if cfg['scope'] == 'complete_native_development':
        if (not _same(manifest_path, BASE / authority['manifest'])
                or cfg['source_manifest_sha256'] != authority['manifest_sha256']):
            raise ValueError('Source manifest is not the externally pinned official declaration')
    files = Files()
    source = files.json(manifest_path, cfg['source_manifest_sha256'])
    if (source.get('role') != 'complete_native_scoring_only' or source.get('fit_admission') is not False
            or source.get('audit_filtered') is not False or source.get('ready_for_native_scoring') is not True
            or source.get('source') != cfg['source']):
        raise ValueError('Source is not the complete, unfiltered native scoring-only declaration')
    declarations = []
    for name, key, count in [('corpus.documents.jsonl', 'corpus_sha256', 'candidate_corpus_documents'),
                             ('dev.queries.jsonl', 'queries_sha256', None)]:
        entries = [entry for entry in source.get('artifacts', []) if Path(entry.get('path', '')).name == name]
        if len(entries) != 1:
            raise ValueError(f'Source must declare exactly one {name}')
        entry = entries[0]
        expected_count = source.get(count) if count else source.get('official_query_counts', {}).get('dev')
        if (entry.get('sha256') != cfg[key] or type(entry.get('rows')) is not int
                or entry['rows'] < 1 or entry['rows'] != expected_count
                or type(entry.get('bytes')) is not int or entry['bytes'] < 1):
            raise ValueError('External payload pin/denominator differs from the source declaration')
        declarations.append(dict(entry))
    corpus, queries = declarations
    if cfg['scope'] == 'complete_native_development':
        if (source.get('dataset') != authority['dataset'] or source.get('revision') != authority['revision']
                or corpus['rows'] != authority['documents'] or queries['rows'] != authority['queries']
                or corpus['sha256'] != authority['corpus_sha256'] or queries['sha256'] != authority['queries_sha256']):
            raise ValueError('Complete-native identity/denominator differs from the released authority')
    elif (source.get('dataset') != 'constructed_six_document_operational' or corpus['rows'] != 6
          or queries['rows'] != 2 or cfg['source'] != 'mldr_en'):
        raise ValueError('Constructed scope is ONLY the explicit six-document/two-query operational exercise')
    # Gather paths only, never final digests or contents. Even hardlink aliases fail
    # before Files.check can touch the query, corpus, or checkpoint payload.
    forbidden = [_path(entry['path'], exists=False) for entry in source.get('artifacts', [])
                 if '.queries.' in Path(entry.get('path', '')).name
                 and Path(entry['path']).name not in {'train.queries.jsonl', 'dev.queries.jsonl'}]
    for key, declaration in [('corpus', corpus), ('queries', queries)]:
        path = _path(cfg[key])
        _forbid_payload_alias(path, forbidden)
        if not _same(path, _path(declaration['path'])):
            raise ValueError(f'{key} must be the official declared file or its filesystem alias')
        if path.stat().st_size != declaration['bytes']:
            raise ValueError('Declared payload size changed (no payload read)')
        cfg[key] = str(path)
    cfg['source_manifest'] = str(manifest_path)
    output = _path(cfg['output'], exists=False)
    for path in [manifest_path, _path(cfg['corpus']), _path(cfg['queries']), *forbidden]:
        if output == path or output in path.parents or path in output.parents:
            raise ValueError('Output must not overlap source artifacts')
    cfg['output'] = str(output)
    if bound:
        cfg['run_directory'] = str(_path(cfg['run_directory']))
        run = Path(cfg['run_directory'])
        if output == run or run in output.parents or output in run.parents:
            raise ValueError('Evaluator output must not overlap producer artifacts')
    files.forbidden = forbidden
    binding = {'population_role': 'dev', 'scope': cfg['scope'], 'source': cfg['source'],
               'dataset': source.get('dataset'), 'revision': source.get('revision'),
               'source_manifest': files.bindings[str(manifest_path)],
               'corpus_declaration': corpus, 'query_declaration': queries, 'query_payload_opened': False}
    return cfg, binding, files


def _producer(resolved, files):
    declared = resolved.get('implementation_sha256', {})
    if set(declared) != DEPENDENCIES:
        raise ValueError('Checkpoint must authenticate every native/model/selection implementation')
    for name in sorted(DEPENDENCIES - {'adapt_encoder'}):
        module = importlib.import_module(name)
        files.check(Path(module.__file__), declared[name], implementation=True)
    current = BASE / 'adapt_encoder.py'
    source = current if digest(current) == declared['adapt_encoder'] else (
        BASE / 'implementation_snapshots' / f'adapt_encoder_{_pin(declared["adapt_encoder"])}.py')
    files.check(source, declared['adapt_encoder'])
    name = '_adapted_native_producer_' + declared['adapt_encoder']
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def checkpoint_binding(cfg, files):
    """Authenticate published selection/recovery, population, inputs and code."""
    run = Path(cfg['run_directory'])
    for name in ('latest.json', 'resolved.json', 'population.json'):
        _forbid_payload_alias(_path(run / name), files.forbidden)
    latest = files.json(run / 'latest.json', cfg['publication_sha256'])
    resolved = files.json(run / 'resolved.json', cfg['resolved_sha256'])
    if latest.get('resolved_sha256') != cfg['resolved_sha256']:
        raise ValueError('Published recovery and externally pinned resolved identity differ')
    producer = _producer(resolved, files)
    population = files.json(run / 'population.json', cfg['population_sha256'])
    if (resolved.get('population_file_sha256') != cfg['population_sha256']
            or producer._json_hash(population) != resolved.get('population_content_sha256')):
        raise ValueError('Published population identity/content changed')
    original = resolved.get('config', {})
    # Guard original fitting/diagnostic paths BEFORE resolve_config or hashing.
    for entry in resolved.get('inputs', {}).values():
        _forbid_payload_alias(_path(entry['path']), files.forbidden)
    effective, resume, endpoint = producer.resolve_config(original)
    if effective != original or resume or endpoint != original['steps']:
        raise ValueError('Producer configuration does not reconstruct canonically')
    if (original['encoder'] != 'e5' or original['query_length_policy'] != 'full_native_blocks'
            or resolved.get('scope', {}).get('final_comparative_outcomes_opened') is not False):
        raise ValueError('Only all-token, DEV-only native E5 producers are admitted')
    if set(resolved.get('inputs', {})) != {'train_documents', 'train_queries', 'dev_documents', 'dev_queries'}:
        raise ValueError('Producer input roles are incomplete')
    if set(resolved.get('source_manifests', {})) != set(original['source_manifests']) | (
            {original['dev_native_manifest']} if original['dev_native_manifest'] else set()):
        raise ValueError('Producer source-manifest bindings are incomplete')
    manifests = {path: files.json(path, sha) for path, sha in resolved['source_manifests'].items()}
    for manifest in manifests.values():
        files.forbidden.extend(_path(entry['path'], exists=False) for entry in manifest.get('artifacts', [])
                               if '.queries.' in Path(entry.get('path', '')).name
                               and Path(entry['path']).name not in {'train.queries.jsonl', 'dev.queries.jsonl'})
    for role, entry in resolved['inputs'].items():
        if entry.get('path') != original[role]:
            raise ValueError('Producer config/input path identity differs')
        files.check(entry['path'], entry['sha256'])
    reservation = manifests.get(original['population_reservation'], {})
    if (not {resolved['inputs'][key]['sha256'] for key in ('train_documents', 'train_queries')}
            <= set(reservation.get('permitted_training_input_sha256', []))
            or not set(original['train_sources']) <= set(reservation.get('permitted_training_sources', []))):
        raise ValueError('Producer training inputs/sources are not prospectively admitted')
    generated = producer._json_hash({'inputs': resolved['inputs'], 'source_manifests': resolved['source_manifests'],
                                     'population': resolved['population_content_sha256'],
                                     'native_policy': resolved['native_policy']})
    if generated != resolved.get('input_generation_sha256'):
        raise ValueError('Producer input-generation identity is invalid')
    selection = None
    if cfg['endpoint_kind'] == 'selected':
        if not latest.get('selection_manifest') or latest.get('selection_sha256') != cfg['selection_sha256']:
            raise ValueError('No externally pinned selected generation is published')
        selection_path = producer._safe_artifact(run, latest['selection_manifest'])
        selected = files.json(selection_path, cfg['selection_sha256'])
        for filename in selected.get('artifacts', {}):
            _forbid_payload_alias(producer._safe_artifact(run, filename), files.forbidden)
        selection = producer._selection(run, latest['selection_manifest'], cfg['selection_sha256'])
        policy = resolved.get('selection_policy', {})
        if (selection.get('step') not in original['eval_steps'] or selection['step'] < 1
                or selection['step'] > latest.get('step', -1) or selection.get('metric') != 'query_macro/nDCG@10'
                or policy.get('steps') != original['eval_steps'] or policy.get('metric') != selection['metric']
                or policy.get('initial_is_selectable') is not False or policy.get('off_grid_stop_is_selectable') is not False
                or policy.get('strict_improvement') is not True):
            raise ValueError('Selected endpoint violates the published predetermined DEV selection policy')
        candidates = [name for name in selection['artifacts'] if Path(name).name == 'checkpoint.pt']
        if len(candidates) != 1 or selection['artifacts'][candidates[0]] != cfg['checkpoint_sha256']:
            raise ValueError('Selected checkpoint identity differs from the external pin')
        checkpoint = producer._safe_artifact(run, candidates[0])
        step = selection['step']
    else:
        if latest.get('checkpoint_sha256') != cfg['checkpoint_sha256']:
            raise ValueError('Recovery endpoint checkpoint differs from the external pin')
        checkpoint = producer._safe_artifact(run, latest['checkpoint'])
        step = latest['step']
    if type(step) is not int or not 0 <= step <= original['steps']:
        raise ValueError('Published checkpoint step lies outside the declared schedule')
    checkpoint_file = files.check(checkpoint, cfg['checkpoint_sha256'])
    binding = {'endpoint_kind': cfg['endpoint_kind'], 'optimizer_step': step,
               'publication': files.bindings[str(run / 'latest.json')],
               'resolved': files.bindings[str(run / 'resolved.json')],
               'population': files.bindings[str(run / 'population.json')],
               'checkpoint': checkpoint_file, 'selection_sha256': cfg['selection_sha256'],
               'selection_manifest': latest.get('selection_manifest') if selection is not None else None,
               'input_generation_sha256': generated, 'implementation_sha256': resolved['implementation_sha256'],
               'training_precision': original['precision'], 'training_development_population': original['dev_population'],
               'input_files': {key: files.bindings[entry['path']] for key, entry in resolved['inputs'].items()},
               'source_manifests': resolved['source_manifests']}
    return producer, resolved, latest, selection, binding


def model_state_sha256(model_or_state):
    state = model_or_state.state_dict() if isinstance(model_or_state, torch.nn.Module) else model_or_state
    value = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor):
            raise ValueError('Model state must consist entirely of tensors')
        value.update(name.encode() + b'\0' + str(tensor.dtype).encode() + str(tuple(tensor.shape)).encode())
        value.update(memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).cast('B'))
    return value.hexdigest()


def _sync(model):
    if model.encoder.device.type == 'cuda':
        torch.cuda.synchronize(model.encoder.device)


def reconstruct(cfg, producer, resolved, latest, selection, binding):
    """Strictly load EVERY current weight; no init-state or frozen-cache fallback."""
    costs = {}
    started = time.perf_counter()
    checkpoint = torch.load(binding['checkpoint']['path'], map_location='cpu', mmap=True, weights_only=False)
    costs['checkpoint_deserialization_seconds'] = time.perf_counter() - started
    if (checkpoint.get('schema') != 1 or checkpoint.get('step') != binding['optimizer_step']
            or checkpoint.get('resolved_sha256') != cfg['resolved_sha256']
            or checkpoint.get('input_generation_sha256') != resolved['input_generation_sha256']):
        raise ValueError('Checkpoint internal step/input/resolved identity differs from its publication')
    if selection is not None:
        if (checkpoint.get('selection_manifest') != latest['selection_manifest']
                or checkpoint.get('best_step') != selection['step'] or checkpoint.get('best') != selection['value']
                or checkpoint.get('attempt_id') != selection.get('attempt_id')):
            raise ValueError('Selected checkpoint does not identify its actual selection generation')
    elif (checkpoint.get('attempt_id') != latest.get('attempt_id')
          or checkpoint.get('selection_manifest') != latest.get('selection_manifest')):
        raise ValueError('Recovery checkpoint does not belong to its committed publication')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(resolved['config']['deterministic'])
    device = torch.device('cuda:0' if cfg['device'] == 'cuda' else cfg['device'])
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device unavailable; no CPU fallback')
        torch.cuda.set_device(device)
        if cfg['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requested bfloat16 unavailable')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    encoder = producer.NativeEncoder('e5', device=str(device), precision=cfg['precision'], trainable=False)
    costs['native_model_and_tokenizer_load_seconds'] = time.perf_counter() - started
    policy = resolved['native_policy']
    expected = {'spec': asdict(SPECS['e5']), 'loaded_model_commit': SPECS['e5'].revision,
                'dimension': encoder.dimension, 'leaf_content': encoder.leaf_content,
                'prefix_ids': encoder.prefix_ids, 'query_length_policy': 'full_native_blocks',
                'query_content_budget': encoder.spec.max_total - 2 - len(encoder.prefix_ids['query'])}
    if (encoder.model.config._commit_hash != SPECS['e5'].revision
            or any(policy.get(key) != value for key, value in expected.items())):
        raise ValueError('Native revision/pooling/prompts/dimension/all-token interface differs')
    parameter_policy = producer._select_encoder(encoder, resolved['config']['mode'])
    if parameter_policy != policy.get('parameter_policy'):
        raise ValueError('Native selected-parameter reconstruction differs from the producer')
    effective = resolved['config'] | {'device': str(device), 'precision': cfg['precision'],
                                     'leaf_microbatch_size': cfg['leaf_microbatch_size'],
                                     'query_microbatch_size': cfg['query_microbatch_size'],
                                     'query_length_policy': 'full_native_blocks', 'max_train_document_tokens': 0}
    model = producer.AdaptRanker(encoder, effective)
    started = time.perf_counter()
    expected_state = model.state_dict()
    state = checkpoint['model']
    if set(state) != set(expected_state) or any(state[key].shape != expected_state[key].shape
            or state[key].dtype != expected_state[key].dtype for key in expected_state):
        raise ValueError('Checkpoint tensor names/shapes/dtypes differ from exact reconstruction')
    for tensor in state.values():
        if not torch.isfinite(tensor).all():
            raise ValueError('Nonfinite checkpoint weight')
    state_hash = model_state_sha256(state)
    model.load_state_dict(state, strict=True)
    if model_state_sha256(model) != state_hash:
        raise ValueError('Actual live weights differ from the authenticated checkpoint tensors')
    frozen = [(name, parameter) for name, parameter in model.named_parameters() if not parameter.requires_grad]
    if producer._weights_hash(frozen) != resolved['initial_frozen_sha256']:
        raise ValueError('Checkpoint changed producer-declared frozen native parameters')
    model.requires_grad_(False)
    model.eval()
    _sync(model)
    costs['strict_reconstruction_and_weight_authentication_seconds'] = time.perf_counter() - started
    model_bytes = sum(t.numel() * t.element_size() for t in state.values())
    del checkpoint, expected_state, state
    return model, effective, state_hash, model_bytes, costs


class _TokenTimer:
    def __init__(self, encoder):
        self.encoder, self.seconds = encoder, 0.

    def __getattr__(self, name):
        return getattr(self.encoder, name)

    def content_ids(self, text):
        started = time.perf_counter()
        value = self.encoder.content_ids(text)
        self.seconds += time.perf_counter() - started
        return value

    def sequences(self, ids, role, query_length_policy):
        started = time.perf_counter()
        value = self.encoder.sequences(ids, role, query_length_policy)
        self.seconds += time.perf_counter() - started
        return value


def _records(producer, path, encoder, role, cfg, effective, costs):
    timer = _TokenTimer(encoder)
    started = time.perf_counter()
    rows, excluded = producer._load_records(path, timer, role, [cfg['source']], ['train', 'dev'] if role == 'document' else ['dev'], effective)
    seconds = time.perf_counter() - started
    costs['tokenization_seconds'] = costs.get('tokenization_seconds', 0.) + timer.seconds
    costs['record_validation_and_io_seconds'] = costs.get('record_validation_and_io_seconds', 0.) + seconds - timer.seconds
    if excluded or any(row.truncated_tokens or sum(map(len, row.sequences)) != row.source_tokens for row in rows):
        raise ValueError('DEV text was excluded/truncated; no quality report is legal')
    expected_role = 'native_candidate_only' if role == 'document' else 'native_official_query_only'
    if any(row.data.get('fit_admission') is not False or row.data.get('role') != expected_role for row in rows):
        raise ValueError('Every native DEV row must be explicitly read-only and correctly role-declared')
    return rows


def _dump_lines(path, rows):
    with path.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + '\n')


def _index_identity(cfg, source, endpoint, state_hash, dimension):
    return {'schema': 1, 'population_role': 'dev', 'scope': cfg['scope'],
            'source': source, 'endpoint': endpoint, 'state_sha256': state_hash,
            'dimension': dimension, 'dtype': 'float32', 'document_policy': 'all_tokens_independent_nonoverlapping_native_leaves',
            'query_independent': True, 'evaluator_sha256': digest(Path(__file__)),
            'execution': {key: cfg[key] for key in ('device', 'precision', 'threads', 'shard_documents',
                         'document_batch_size', 'leaf_microbatch_size', 'query_microbatch_size')},
            'runtime': {'torch': torch.__version__, 'numpy': np.__version__,
                        'transformers': importlib.import_module('transformers').__version__}}


def _read_shards(directory, manifest):
    metadata, entries, seen, offset = [], [], set(), 0
    for shard in manifest['shards']:
        folder = directory / shard['directory']
        if folder.parent != directory or not folder.name.startswith('shard_'):
            raise ValueError('Index shard path escapes its namespace')
        for key in ('vectors.npy', 'axis.jsonl'):
            if digest(folder / key) != shard['sha256'][key]:
                raise ValueError('Committed document-index shard changed')
        vectors = np.load(folder / 'vectors.npy', mmap_mode='r', allow_pickle=False)
        rows = [json.loads(line) for line in (folder / 'axis.jsonl').read_text().splitlines()]
        if (vectors.dtype != np.float32 or vectors.shape != (len(rows), manifest['identity']['dimension'])
                or len(rows) != shard['documents'] or shard['start'] != len(metadata)
                or shard['source_end_offset'] <= offset or not np.isfinite(vectors).all()):
            raise ValueError('Index shard vector/metadata/full-axis geometry changed')
        for row in rows:
            if row['id'] in seen:
                raise ValueError('Duplicate candidate in committed document index')
            seen.add(row['id'])
        offset = shard['source_end_offset']
        metadata.extend(rows)
        entries.append(vectors)
    return metadata, entries


@torch.inference_mode()
def document_index(model, producer, effective, cfg, source, endpoint, state_hash):
    """Atomically append authenticated root shards; resume never reencodes them."""
    if model_state_sha256(model) != state_hash:
        raise ValueError('Live weights changed before indexing; stale indices are forbidden')
    output = Path(cfg['output'])
    output.mkdir(parents=True, exist_ok=True)
    directory = output / 'index'
    directory.mkdir(exist_ok=True)
    identity = _index_identity(cfg, source, endpoint, state_hash, model.encoder.dimension)
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('identity') != identity:
            raise ValueError('Index resume input/checkpoint/state/interface/execution identity changed')
    else:
        if any(directory.iterdir()):
            raise ValueError('Unbound existing index directory cannot be adopted')
        manifest = {'identity': identity, 'shards': [], 'segments': [], 'complete': False}
        save_json(manifest_path, manifest)
    metadata, vectors = _read_shards(directory, manifest)
    expected = source['corpus_declaration']['rows']
    if len(metadata) > expected or manifest['complete'] and len(metadata) != expected:
        raise ValueError('Index completeness/official candidate denominator differs')
    if manifest['complete']:
        return manifest, metadata, vectors, {'new_documents': 0, 'reused_documents': len(metadata)}
    costs = {'source_shard_io_seconds': 0., 'index_encoding_seconds': 0., 'index_artifact_io_seconds': 0.,
             'tokenization_seconds': 0., 'record_validation_and_io_seconds': 0., 'temporary_disk_peak_bytes': 0,
             'peak_root_batch_bytes': 0, 'new_documents': 0, 'reused_documents': len(metadata)}
    added, observed = 0, len(metadata)
    with Path(cfg['corpus']).open('rb') as handle:
        handle.seek(manifest['shards'][-1]['source_end_offset'] if manifest['shards'] else 0)
        while observed < expected:
            temporary = Path(tempfile.mkdtemp(prefix='.uncommitted_', dir=directory))
            try:
                slice_path = temporary / 'input.documents.jsonl'
                started = time.perf_counter()
                count = 0
                with slice_path.open('wb') as part:
                    for _ in range(min(cfg['shard_documents'], expected - observed)):
                        line = handle.readline()
                        if not line:
                            raise ValueError('Official candidate corpus ended before its declared denominator')
                        part.write(line)
                        count += 1
                costs['source_shard_io_seconds'] += time.perf_counter() - started
                rows = _records(producer, slice_path, model.encoder, 'document', cfg, effective, costs)
                if len(rows) != count:
                    raise ValueError('Native document loader changed the full candidate axis')
                roots = np.empty((count, model.encoder.dimension), dtype=np.float32)
                for start in range(0, count, cfg['document_batch_size']):
                    batch = rows[start:start + cfg['document_batch_size']]
                    _sync(model)
                    started = time.perf_counter()
                    current = model.documents(batch).float().cpu().numpy()
                    _sync(model)
                    costs['index_encoding_seconds'] += time.perf_counter() - started
                    if not np.isfinite(current).all():
                        raise ValueError('Nonfinite current-weight document root')
                    roots[start:start + len(batch)] = current
                    costs['peak_root_batch_bytes'] = max(costs['peak_root_batch_bytes'], current.nbytes)
                axis = [row.metadata() for row in rows]
                started = time.perf_counter()
                np.save(temporary / 'vectors.npy', roots, allow_pickle=False)
                _dump_lines(temporary / 'axis.jsonl', axis)
                costs['temporary_disk_peak_bytes'] = max(costs['temporary_disk_peak_bytes'],
                                                         sum(p.stat().st_size for p in temporary.iterdir()))
                slice_path.unlink()
                filename = f'shard_{len(manifest["shards"]):06d}_{uuid.uuid4().hex}'
                entry = {'directory': filename, 'start': observed, 'documents': count,
                         'source_end_offset': handle.tell(), 'source_tokens': sum(r.source_tokens for r in rows),
                         'encoded_tokens': sum(sum(map(len, r.sequences)) for r in rows),
                         'leaves': sum(len(r.sequences) for r in rows),
                         'sha256': {key: digest(temporary / key) for key in ('vectors.npy', 'axis.jsonl')}}
                temporary.replace(directory / filename)
                manifest['shards'].append(entry)
                observed += count
                added += 1
                costs['new_documents'] += count
                costs['index_artifact_io_seconds'] += time.perf_counter() - started
                if observed == expected:
                    if handle.read(1):
                        raise ValueError('Official candidate corpus exceeds its declared denominator')
                    manifest['complete'] = True
                save_json(manifest_path, manifest)
                if cfg['stop_after_shards'] and added >= cfg['stop_after_shards']:
                    break
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
    manifest['segments'].append(costs)
    save_json(manifest_path, manifest)
    metadata, vectors = _read_shards(directory, manifest)
    return manifest, metadata, vectors, costs


@torch.inference_mode()
def score_complete_index(model, producer, effective, cfg, source, endpoint, manifest, metadata, vectors,
                         state_hash, model_bytes, costs):
    if (not manifest['complete'] or len(metadata) != source['corpus_declaration']['rows']
            or model_state_sha256(model) != state_hash):
        raise ValueError('Only the complete same-current-weight candidate index can be scored')
    query_cost = {'tokenization_seconds': 0., 'record_validation_and_io_seconds': 0.}
    queries = _records(producer, cfg['queries'], model.encoder, 'query', cfg, effective, query_cost)
    corpus = producer.Corpus([producer.Record(row, [], row['source_tokens']) for row in metadata])
    queries, excluded = producer._prepare_queries(queries, corpus, 'error', False)
    if excluded or len(queries) != source['query_declaration']['rows']:
        raise ValueError('Official DEV denominator/qrels changed; no partial quality report')
    output = Path(cfg['output']) / 'evaluations' / uuid.uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    query_vectors = np.empty((len(queries), model.encoder.dimension), dtype=np.float32)
    query_seconds = 0.
    for position in range(0, len(queries), cfg['query_microbatch_size']):
        rows = queries[position:position + cfg['query_microbatch_size']]
        _sync(model)
        started = time.perf_counter()
        query_vectors[position:position + len(rows)] = model.queries(rows).float().cpu().numpy()
        _sync(model)
        query_seconds += time.perf_counter() - started
    if not np.isfinite(query_vectors).all():
        raise ValueError('Nonfinite current-weight query root')
    scores = np.lib.format.open_memmap(output / 'scores.npy', mode='w+', dtype=np.float32,
                                       shape=(len(queries), len(metadata)))
    ranker = NativeRanker([row['id'] for row in metadata])
    runs, counts = {}, {}
    search_seconds, score_io_seconds = 0., 0.
    for position, query in enumerate(queries):
        started = time.perf_counter()
        # One complete score row; no shortlist or reduced candidate set.
        score = np.concatenate([matrix @ query_vectors[position] for matrix in vectors])
        allowed = corpus.mask(query)
        if not all(allowed[corpus.position[pid]] for pid in query.data['positive_ids']):
            raise ValueError('An original official positive is absent/inadmissible')
        runs[query.id] = ranker.top(score, allowed, cutoff=1000)
        counts[query.id] = int(allowed.sum())
        search_seconds += time.perf_counter() - started
        started = time.perf_counter()
        scores[position] = score
        score_io_seconds += time.perf_counter() - started
    started = time.perf_counter()
    metrics = native_metrics([row.data for row in queries], runs)
    metric_seconds = time.perf_counter() - started
    started = time.perf_counter()
    scores.flush()
    del scores
    np.save(output / 'queries.npy', query_vectors, allow_pickle=False)
    _dump_lines(output / 'query_axis.jsonl', [row.metadata() for row in queries])
    _dump_lines(output / 'candidate_axis.jsonl', metadata)
    _dump_lines(output / 'top1000.jsonl', [{'query_id': row.id, 'ranking': runs[row.id]} for row in queries])
    artifact_io_seconds = score_io_seconds + time.perf_counter() - started
    costs.update({'query_encoding_seconds': query_seconds, 'exact_search_seconds': search_seconds,
                  'metric_seconds': metric_seconds, 'score_and_evaluation_artifact_io_seconds': artifact_io_seconds,
                  'query_tokenization_seconds': query_cost['tokenization_seconds'],
                  'query_record_validation_and_io_seconds': query_cost['record_validation_and_io_seconds']})
    summary = {'schema': 1, 'status': 'complete', 'population_role': 'dev', 'scope': cfg['scope'],
               'endpoint_kind': cfg['endpoint_kind'], 'source': source, 'endpoint': endpoint,
               'state_sha256': state_hash, 'native_encoder': asdict(SPECS['e5']),
               'training_precision': endpoint['training_precision'], 'evaluation_precision': cfg['precision'],
               'evaluation_device': cfg['device'], 'metrics': metrics, 'document_count': len(metadata),
               'query_count': len(queries), 'full_candidate_axis': True, 'all_original_qrels_retained': True,
               'admissible_candidate_counts': counts, 'query_independent_index': True,
               'document_content_tokens': sum(row['source_tokens'] for row in metadata),
               'document_encoded_tokens': sum(row['encoded_tokens'] for row in metadata),
               'query_source_tokens': sum(row.source_tokens for row in queries),
               'query_encoded_tokens': sum(sum(map(len, row.sequences)) for row in queries),
               'query_truncated_tokens': sum(row.truncated_tokens for row in queries),
               'costs': costs, 'index_segments': manifest['segments'],
               'bytes': {'document_root_coordinates': len(metadata) * model.encoder.dimension * 4,
                         'query_root_coordinates': query_vectors.nbytes,
                         'full_score_coordinates': len(metadata) * len(queries) * 4,
                         'model_state': model_bytes, 'checkpoint_file': endpoint['checkpoint']['bytes'],
                         'index_disk': sum(p.stat().st_size for p in (Path(cfg['output']) / 'index').rglob('*') if p.is_file()),
                         'peak_cpu_rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                         'temporary_disk_peak': max((segment.get('temporary_disk_peak_bytes', 0) for segment in manifest['segments']), default=0),
                         'peak_gpu_allocated': torch.cuda.max_memory_allocated(model.encoder.device) if model.encoder.device.type == 'cuda' else None,
                         'peak_gpu_reserved': torch.cuda.max_memory_reserved(model.encoder.device) if model.encoder.device.type == 'cuda' else None},
               'cost_boundary': 'Wall-clock synchronized encoding includes device-to-host roots; tokenization, source/temp/artifact I/O, checkpoint deserialization, native model loading, reconstruction, exact search and metrics are separate. CPU RSS is whole-process high-water, not isolated encoder allocation. Temporary disk counts observed own shard files, not framework allocator internals.',
               'index_manifest': {'path': str(Path(cfg['output']) / 'index/manifest.json'),
                                  'sha256': digest(Path(cfg['output']) / 'index/manifest.json')},
               'final_query_payloads_opened': False, 'training_executed': False}
    save_json(output / 'summary.json', summary)
    artifacts = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                 for path in output.iterdir() if path.is_file()}
    save_json(output / 'manifest.json', {'schema': 1, 'complete': True, 'state_sha256': state_hash,
                                       'evaluator_sha256': digest(Path(__file__)), 'artifacts': artifacts})
    return {'status': 'complete', 'scope': cfg['scope'], 'endpoint_kind': cfg['endpoint_kind'],
            'summary': str(output / 'summary.json'), 'manifest': str(output / 'manifest.json'),
            'document_count': len(metadata), 'query_count': len(queries)}


def run(config):
    cfg, source, files = development_binding(config)
    producer, resolved, latest, selection, endpoint = checkpoint_binding(cfg, files)
    files.check(cfg['corpus'], cfg['corpus_sha256'])
    model, effective, state_hash, model_bytes, costs = reconstruct(cfg, producer, resolved, latest, selection, endpoint)
    manifest, metadata, vectors, index_cost = document_index(model, producer, effective, cfg, source, endpoint, state_hash)
    costs['index_invocation'] = index_cost
    costs['authentication_io_seconds'] = files.seconds
    costs['authentication_bytes_read'] = files.bytes
    if not manifest['complete']:
        return {'status': 'index_incomplete', 'scope': cfg['scope'], 'endpoint_kind': cfg['endpoint_kind'],
                'indexed_documents': len(metadata), 'required_documents': source['corpus_declaration']['rows'],
                'state_sha256': state_hash, 'costs': costs, 'query_payload_opened': False,
                'index_manifest': str(Path(cfg['output']) / 'index/manifest.json')}
    files.check(cfg['queries'], cfg['queries_sha256'])
    costs['authentication_io_seconds'] = files.seconds
    costs['authentication_bytes_read'] = files.bytes
    return score_complete_index(model, producer, effective, cfg, source, endpoint, manifest, metadata,
                                vectors, state_hash, model_bytes, costs)


def bind_checkpoint(dataset_config, run_directory, endpoint_kind):
    """Capture external pins from an actual published endpoint, without model execution."""
    cfg, source, files = development_binding(dataset_config, bound=False)
    if endpoint_kind not in {'selected', 'endpoint_only'}:
        raise ValueError('Explicit selected/endpoint_only kind required')
    run = _path(run_directory)
    latest_path = _path(run / 'latest.json')
    _forbid_payload_alias(latest_path, files.forbidden)
    latest = json.loads(latest_path.read_text())
    resolved = _path(run / 'resolved.json')
    population = _path(run / 'population.json')
    for path in (resolved, population):
        _forbid_payload_alias(path, files.forbidden)
    selection_sha = None
    if endpoint_kind == 'selected':
        if not latest.get('selection_manifest') or not latest.get('selection_sha256'):
            raise ValueError('A selected endpoint does not exist; endpoint_only is a distinct operational role')
        selection_path = (run / latest['selection_manifest']).resolve(strict=True)
        if not selection_path.is_relative_to(run):
            raise ValueError('Published selection escapes the run')
        _forbid_payload_alias(selection_path, files.forbidden)
        selection = files.json(selection_path, latest['selection_sha256'])
        checkpoints = [sha for name, sha in selection['artifacts'].items() if Path(name).name == 'checkpoint.pt']
        if len(checkpoints) != 1:
            raise ValueError('Selected manifest does not identify exactly one checkpoint')
        checkpoint_sha = checkpoints[0]
        selection_sha = latest['selection_sha256']
    else:
        checkpoint_sha = latest['checkpoint_sha256']
    bound = cfg | {'endpoint_kind': endpoint_kind, 'run_directory': str(run),
                   'publication_sha256': digest(latest_path), 'resolved_sha256': digest(resolved),
                   'population_sha256': digest(population), 'checkpoint_sha256': checkpoint_sha,
                   'selection_sha256': selection_sha}
    # Authenticate all actual source/input/checkpoint identities before publishing
    # a runnable binding, but never deserialize weights or touch evaluation queries.
    configured, _, auth = development_binding(bound)
    checkpoint_binding(configured, auth)
    return configured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--bind-run', type=Path)
    parser.add_argument('--endpoint-kind', choices=['selected', 'endpoint_only'])
    parser.add_argument('--write-config', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.bind_run is not None:
        if args.write_config is None or args.endpoint_kind is None:
            parser.error('--bind-run requires --endpoint-kind and --write-config')
        path = _path(args.write_config, exists=False)
        if path.exists():
            raise FileExistsError('A bound configuration is immutable; use a new path')
        result = bind_checkpoint(config, args.bind_run, args.endpoint_kind)
        save_json(path, result)
        print(json.dumps({'bound_config': str(path), 'sha256': digest(path), 'endpoint_kind': args.endpoint_kind}))
    else:
        if args.endpoint_kind is not None or args.write_config is not None:
            parser.error('Binding controls require --bind-run')
        print(json.dumps(run(config), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
