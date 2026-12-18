"""Pinned initial E5 weighted-pooling reference on the complete native DEV axis.

This is the released NativeEncoder, NOT an AdaptRanker, trained retrieval head,
selected checkpoint, or recovery endpoint. All source-text tokens become native
leaves/blocks. Only count-weighted unit roots survive indexing; search never
loads leaf vectors. The authenticated native declarations authorize DEV before
any corpus/query payload is read. Constructed scope is ONLY the existing six
constructed documents and two queries, never complete-native quality evidence.

Bind cached model/source/dependency pins without model construction or query
payload reads: --config DATASET.json --bind-initial --write-config NEW.json.
Execute: --config NEW.json [--stop-after-shards 1]. Resume the same configuration
without the stopping control. Outputs must be under local/untrained_native_dev/.
The released model snapshot must already be cached. Set HF_HUB_OFFLINE=1 and
TRANSFORMERS_OFFLINE=1 before importing/running this module; no downloads exist.
CPU smoke should also set OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=2,
MKL_NUM_THREADS=2, and TOKENIZERS_PARALLELISM=false before import.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
import adapted_native_dev as dev
import adapt_encoder as records
from encoding import NativeEncoder, SPECS, digest, save_json
from onevector.models import build_model

REFERENCE_KIND = 'initial_untrained_native_e5_weighted_pool'
OUTPUT_ROOT = BASE / 'local/untrained_native_dev'
# Independent declaration: changing encoding.SPECS cannot silently redefine this
# baseline, even when a new configuration is bound.
NATIVE_E5 = {'name': 'e5', 'model_id': 'intfloat/e5-base-v2',
             'revision': 'f52bf8ec8c7124536f0efb74aca902b2995e5bcd', 'pooling': 'mean',
             'max_total': 512, 'document_prefix': 'passage: ', 'query_prefix': 'query: ',
             'leaf_total': 512}
POLICY = {'document_length_policy': 'all_tokens_independent_nonoverlapping_native_leaves',
          'query_length_policy': 'full_native_blocks',
          'document_pooling': 'onevector.models/weighted_flat_count_weighted_unit_root',
          'query_pooling': 'normalize_content_count_weighted_sum_of_unit_native_blocks',
          'query_independent_index': True, 'learned_retrieval_heads': False,
          'phase2_optimizer_steps': 0}
DEPENDENCIES = {'adapted_native_dev', *dev.DEPENDENCIES, 'ir_measures',
                'transformers.configuration_utils', 'transformers.modeling_utils',
                'transformers.tokenization_utils_base', 'transformers.tokenization_utils_fast',
                'transformers.models.auto.modeling_auto', 'transformers.models.auto.tokenization_auto',
                'transformers.models.bert.configuration_bert',
                'transformers.models.bert.modeling_bert',
                'transformers.models.bert.tokenization_bert_fast'}
EXECUTION_KEYS = ('device', 'precision', 'threads', 'shard_documents', 'document_batch_size',
                  'leaf_microbatch_size', 'query_microbatch_size')


def _development(config, *, bound):
    # Keep the role check ahead of even reference-pin/path inspection.
    if not isinstance(config, dict) or config.get('population_role') != 'dev':
        raise ValueError('population_role must explicitly be dev; final roles are forbidden')
    if bound != ('reference' in config):
        raise ValueError('Execution requires separately bound initial reference pins; binding takes dataset config only')
    dataset = {key: value for key, value in config.items() if key != 'reference'}
    cfg, source, files = dev.development_binding(dataset, bound=False)
    if OUTPUT_ROOT.resolve() not in Path(cfg['output']).parents:
        raise ValueError('Initial-reference outputs require their own local/untrained_native_dev/<run> namespace')
    if asdict(SPECS['e5']) != NATIVE_E5:
        raise ValueError('NativeEncoder E5 source declaration changed from the independent initial-reference pin')
    return cfg, source, files


def _runtime():
    versions = {name: str(importlib.import_module(name).__version__)
                for name in ('torch', 'numpy', 'transformers', 'tokenizers', 'huggingface_hub', 'safetensors', 'ir_measures')}
    return {'python': platform.python_version(), 'machine': platform.machine(),
            'system': platform.system(), 'versions': versions, 'cuda_build': torch.version.cuda,
            'torch_build_sha256': hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
            'thread_environment': {key: os.environ.get(key) for key in
                                   ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                                    'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM')}}


def _file_pin(path, files, expected=None):
    """Capture or verify one dependency/model file, with the same alias guard as DEV."""
    path = Path(path).resolve(strict=True)
    dev._forbid_payload_alias(path, files.forbidden)
    if expected is not None:
        dev._pin(expected['sha256'])
    started = time.perf_counter()
    size = path.stat().st_size
    value = digest(path)
    if expected is not None and (value != expected['sha256'] or size != expected['bytes']):
        raise ValueError(f'Pinned initial-reference source/dependency changed: {path}')
    files.seconds += time.perf_counter() - started
    files.bytes += size
    files.bindings[str(path)] = {'path': str(path), 'sha256': value, 'bytes': size}
    return {'sha256': value, 'bytes': size}


def _reference_pins(files, expected=None):
    """Use only local released-model files and source metadata, never query payloads."""
    header = {'schema': 1, 'kind': REFERENCE_KIND, 'native_encoder': dict(NATIVE_E5), 'policy': dict(POLICY)}
    if expected is not None:
        if (not isinstance(expected, dict) or set(expected) != set(header) | {
                'runtime', 'implementation', 'model_snapshot'}
                or any(expected.get(key) != value for key, value in header.items())):
            raise ValueError('Not the separately pinned initial native E5 weighted-pooling reference')
    runtime = _runtime()
    if expected is not None and expected['runtime'] != runtime:
        raise ValueError('Initial-reference runtime changed; use a newly bound namespace')
    paths = {'untrained_native_dev': Path(__file__).resolve(),
             **{name: Path(importlib.import_module(name).__file__).resolve() for name in sorted(DEPENDENCIES)}}
    old_code = expected['implementation'] if expected is not None else None
    if old_code is not None and set(old_code) != set(paths):
        raise ValueError('Initial-reference dependency pin set changed')
    implementations = {name: _file_pin(path, files, old_code[name] if old_code is not None else None)
                       for name, path in paths.items()}
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(NATIVE_E5['model_id'], revision=NATIVE_E5['revision'],
                                      local_files_only=True)).resolve(strict=True)
    if snapshot.name != NATIVE_E5['revision']:
        raise ValueError('Cached model source is not the explicitly released revision')
    paths = {path.relative_to(snapshot).as_posix(): path for path in sorted(snapshot.rglob('*')) if path.is_file()}
    if (not {'config.json', 'tokenizer_config.json'} <= set(paths)
            or not {'tokenizer.json', 'vocab.txt'} & set(paths)
            or not {'model.safetensors', 'pytorch_model.bin', 'model.safetensors.index.json',
                    'pytorch_model.bin.index.json'} & set(paths)):
        raise ValueError('Complete released tokenizer/config/weights must already be cached; no downloads')
    old_snapshot = expected['model_snapshot'] if expected is not None else None
    if old_snapshot is not None and (set(old_snapshot) != {'path', 'files'}
            or old_snapshot['path'] != str(snapshot) or set(old_snapshot['files']) != set(paths)):
        raise ValueError('Cached initial-model source/path/file set changed')
    model_files = {name: _file_pin(path, files, old_snapshot['files'][name] if old_snapshot is not None else None)
                   for name, path in paths.items()}
    model_config = json.loads(paths['config.json'].read_text())
    if (model_config.get('model_type') != 'bert' or model_config.get('hidden_size') != 768
            or model_config.get('max_position_embeddings') != 512):
        raise ValueError('Cached source is not the declared released native E5 BERT interface')
    return header | {'runtime': runtime, 'implementation': implementations,
                     'model_snapshot': {'path': str(snapshot), 'files': model_files}}


def bind_reference(dataset_config):
    """Authenticate the real source declaration and capture offline initialization pins.

    Neither corpus nor DEV/final query payloads are opened or hashed. This does
    not construct a model, execute a forward, train, or claim a selected endpoint.
    """
    cfg, _, files = _development(dataset_config, bound=False)
    return cfg | {'reference': _reference_pins(files)}


class InitialNativeReference(nn.Module):
    """Parameter-free weighted composition; the only weights belong to NativeEncoder."""
    def __init__(self, encoder, cfg):
        super().__init__()
        self.encoder, self.cfg = encoder, cfg
        self.composer = build_model('weighted', dim=encoder.dimension, recursive=False)
        if next(self.composer.parameters(), None) is not None:
            raise ValueError('The initial reference must have no learned composer/head')
        self.requires_grad_(False)
        self.eval()

    def _native(self, sequences, role, size):
        return torch.cat([self.encoder(sequences[start:start + size], role)
                          for start in range(0, len(sequences), size)])

    def documents(self, rows):
        # Match adapt_encoder's leaf execution order and exact weighted composer;
        # never construct its projections or AdaptRanker (including random heads).
        sequences = [leaf for row in rows for leaf in row.sequences]
        order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]), reverse=True)
        encoded = self._native([sequences[index] for index in order], 'document', self.cfg['leaf_microbatch_size'])
        encoded = encoded.index_select(0, torch.as_tensor(np.argsort(order), device=encoded.device))
        sizes = [len(row.sequences) for row in rows]
        leaves = pad_sequence(encoded.split(sizes), batch_first=True)
        counts = pad_sequence([encoded.new_tensor(list(map(len, row.sequences))) for row in rows], batch_first=True)
        mask = torch.arange(leaves.shape[1], device=encoded.device)[None, :] < torch.tensor(sizes, device=encoded.device)[:, None]
        return self.composer(leaves, counts, mask)

    def queries(self, rows):
        sequences = [block for row in rows for block in row.sequences]
        encoded = self._native(sequences, 'query', self.cfg['query_microbatch_size'])
        roots = []
        for row, blocks in zip(rows, encoded.split([len(row.sequences) for row in rows]), strict=True):
            counts = blocks.new_tensor(list(map(len, row.sequences)))
            roots.append(F.normalize((blocks * counts[:, None]).sum(0), dim=-1))
        return torch.stack(roots)


def reconstruct(cfg, pins):
    """Load only the pinned released NativeEncoder, with no Phase2 checkpoint/head."""
    from huggingface_hub import constants as hub_constants
    from transformers.utils import is_offline_mode
    if not hub_constants.HF_HUB_OFFLINE or not is_offline_mode():
        raise RuntimeError('Set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1 before import; external access is forbidden')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda:0' if cfg['device'] == 'cuda' else cfg['device'])
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA device unavailable; no CPU fallback')
        torch.cuda.set_device(device)
        if cfg['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Requested bfloat16 unavailable')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    encoder = NativeEncoder('e5', device=str(device), precision=cfg['precision'], trainable=False)
    costs = {'native_model_and_tokenizer_load_seconds': time.perf_counter() - started}
    if (asdict(encoder.spec) != NATIVE_E5 or encoder.model.config._commit_hash != NATIVE_E5['revision']
            or encoder.dimension != 768 or encoder.leaf_content != 508
            or encoder.spec.max_total - 2 - len(encoder.prefix_ids['query']) != 508):
        raise ValueError('Loaded initial NativeEncoder differs from the declared all-token E5 interface')
    model = InitialNativeReference(encoder, cfg)
    dev._sync(model)
    started = time.perf_counter()
    state_hash = dev.model_state_sha256(model)
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError('The initial reference has trainable parameters')
    model_bytes = sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())
    costs['live_initial_weight_authentication_seconds'] = time.perf_counter() - started
    actual_runtime = {'device': str(encoder.device), 'torch_threads': torch.get_num_threads(),
                      'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                      'float32_matmul_precision': torch.get_float32_matmul_precision(),
                      'cpu_capability': torch.backends.cpu.get_cpu_capability()}
    if device.type == 'cuda':
        actual_runtime.update({'gpu_name': torch.cuda.get_device_name(device),
                               'gpu_capability': list(torch.cuda.get_device_capability(device)),
                               'cudnn_version': torch.backends.cudnn.version(),
                               'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                               'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32})
    binding = {'kind': REFERENCE_KIND, 'initial_native_weights': True,
               'checkpoint_selection': 'not_applicable_no_phase2_checkpoint',
               'learned_retrieval_heads': False, 'phase2_optimizer_steps': 0,
               'pins': pins, 'state_sha256': state_hash, 'execution_runtime': actual_runtime,
               'native_interface': {'dimension': encoder.dimension, 'leaf_content': encoder.leaf_content,
                                    'prefix_ids': encoder.prefix_ids, 'query_content_budget': 508,
                                    'tokenizer_backend_sha256': dev._json_hash(json.loads(encoder.tokenizer.backend_tokenizer.to_str())),
                                    'tokenizer_class': f'{type(encoder.tokenizer).__module__}.{type(encoder.tokenizer).__qualname__}',
                                    'special_tokens_map': encoder.tokenizer.special_tokens_map,
                                    'padding_side': encoder.tokenizer.padding_side}}
    return model, binding, state_hash, model_bytes, costs


def _storage(cfg, model, model_bytes, pins, manifest):
    return {'document_root_coordinates': sum(shard['documents'] for shard in manifest['shards']) * model.encoder.dimension * 4,
            'model_state': model_bytes,
            'released_model_source_files': sum(entry['bytes'] for entry in pins['model_snapshot']['files'].values()),
            'index_disk': sum(path.stat().st_size for path in (Path(cfg['output']) / 'index').rglob('*') if path.is_file()),
            'peak_cpu_rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            'temporary_disk_peak': max((segment.get('temporary_disk_peak_bytes', 0) for segment in manifest['segments']), default=0),
            'peak_gpu_allocated': torch.cuda.max_memory_allocated(model.encoder.device) if model.encoder.device.type == 'cuda' else None,
            'peak_gpu_reserved': torch.cuda.max_memory_reserved(model.encoder.device) if model.encoder.device.type == 'cuda' else None}


@torch.inference_mode()
def score_complete_index(model, effective, cfg, source, reference, manifest, metadata, vectors,
                         state_hash, model_bytes, costs):
    if (not manifest['complete'] or len(metadata) != source['corpus_declaration']['rows']
            or dev.model_state_sha256(model) != state_hash):
        raise ValueError('Only the complete same-initial-weight candidate index can be scored')
    if sum(matrix.shape[0] for matrix in vectors) != len(metadata):
        raise ValueError('All document roots must be present on the full candidate axis')
    query_cost = {'tokenization_seconds': 0., 'record_validation_and_io_seconds': 0.}
    queries = dev._records(records, cfg['queries'], model.encoder, 'query', cfg, effective, query_cost)
    corpus = records.Corpus([records.Record(row, [], row['source_tokens']) for row in metadata])
    queries, excluded = records._prepare_queries(queries, corpus, 'error', False)
    if excluded or len(queries) != source['query_declaration']['rows']:
        raise ValueError('Official DEV denominator/qrels changed; no partial quality report')
    output = Path(cfg['output']) / 'evaluations' / uuid.uuid4().hex
    output.mkdir(parents=True, exist_ok=False)
    query_vectors = np.empty((len(queries), model.encoder.dimension), dtype=np.float32)
    query_seconds = 0.
    for position in range(0, len(queries), cfg['query_microbatch_size']):
        rows = queries[position:position + cfg['query_microbatch_size']]
        dev._sync(model)
        started = time.perf_counter()
        query_vectors[position:position + len(rows)] = model.queries(rows).float().cpu().numpy()
        dev._sync(model)
        query_seconds += time.perf_counter() - started
    if not np.isfinite(query_vectors).all():
        raise ValueError('Nonfinite initial-native query root')
    scores = np.lib.format.open_memmap(output / 'scores.npy', mode='w+', dtype=np.float32,
                                       shape=(len(queries), len(metadata)))
    ranker = dev.NativeRanker([row['id'] for row in metadata])
    runs, counts = {}, {}
    search_seconds, score_io_seconds = 0., 0.
    for position, query in enumerate(queries):
        started = time.perf_counter()
        # Every candidate root is scored. Official masks affect admissibility,
        # not the score/candidate axis. No token/leaf arrays reach this search.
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
    metrics = dev.native_metrics([row.data for row in queries], runs)
    costs['metric_seconds'] = time.perf_counter() - started
    started = time.perf_counter()
    scores.flush()
    del scores
    np.save(output / 'queries.npy', query_vectors, allow_pickle=False)
    dev._dump_lines(output / 'query_axis.jsonl', [row.metadata() for row in queries])
    dev._dump_lines(output / 'candidate_axis.jsonl', metadata)
    dev._dump_lines(output / 'top1000.jsonl', [{'query_id': row.id, 'ranking': runs[row.id]} for row in queries])
    costs.update({'query_encoding_seconds': query_seconds, 'exact_search_seconds': search_seconds,
                  'score_and_evaluation_artifact_io_seconds': score_io_seconds + time.perf_counter() - started,
                  'query_tokenization_seconds': query_cost['tokenization_seconds'],
                  'query_record_validation_and_io_seconds': query_cost['record_validation_and_io_seconds']})
    sizes = _storage(cfg, model, model_bytes, reference['pins'], manifest)
    sizes.update({'query_root_coordinates': query_vectors.nbytes,
                  'full_score_coordinates': len(metadata) * len(queries) * 4,
                  'evaluation_payload_disk': sum(path.stat().st_size for path in output.iterdir() if path.is_file())})
    summary = {'schema': 1, 'status': 'complete', 'population_role': 'dev', 'scope': cfg['scope'],
               'complete_native_evidence': cfg['scope'] == 'complete_native_development',
               'reference_kind': REFERENCE_KIND, 'source': source, 'model_identity': reference,
               'state_sha256': state_hash, 'native_encoder': NATIVE_E5, 'policy': POLICY,
               'evaluation_precision': cfg['precision'], 'evaluation_device': cfg['device'],
               'metrics': metrics, 'document_count': len(metadata), 'query_count': len(queries),
               'full_candidate_axis': True, 'all_original_qrels_retained': True,
               'admissible_candidate_counts': counts, 'query_independent_index': True,
               'document_content_tokens': sum(row['source_tokens'] for row in metadata),
               'document_encoded_tokens': sum(row['encoded_tokens'] for row in metadata),
               'document_truncated_tokens': sum(row['truncated_tokens'] for row in metadata),
               'query_source_tokens': sum(row.source_tokens for row in queries),
               'query_encoded_tokens': sum(sum(map(len, row.sequences)) for row in queries),
               'query_truncated_tokens': sum(row.truncated_tokens for row in queries),
               'costs': costs, 'index_segments': manifest['segments'], 'bytes': sizes,
               'cost_boundary': 'Synchronized encoding includes device-to-host roots. Source/model/code authentication, native loading, tokenization, validation, source/temp/artifact I/O, exact full-axis search, and metrics are reported. Pin-validation and index-invocation wall times are enclosing phases, NOT additive to their contained authentication/encoding/I/O counters. Index segments retain cumulative committed build work across resumes; invocation costs identify new/reused roots for this call. CPU RSS is process high-water, not isolated model allocation. Evaluation payload disk excludes summary/manifest. No isolated-throughput or GPU-equivalent claim.',
               'index_manifest': {'path': str(Path(cfg['output']) / 'index/manifest.json'),
                                  'sha256': digest(Path(cfg['output']) / 'index/manifest.json')},
               'dev_query_payload_opened': True, 'final_query_payloads_opened': False,
               'training_executed': False, 'phase2_optimizer_steps': 0, 'learned_retrieval_heads': False}
    save_json(output / 'summary.json', summary)
    artifacts = {path.name: {'sha256': digest(path), 'bytes': path.stat().st_size}
                 for path in output.iterdir() if path.is_file()}
    save_json(output / 'manifest.json', {'schema': 1, 'complete': True, 'reference_kind': REFERENCE_KIND,
                                       'state_sha256': state_hash, 'evaluator_sha256': digest(Path(__file__)),
                                       'artifacts': artifacts})
    return {'status': 'complete', 'scope': cfg['scope'], 'reference_kind': REFERENCE_KIND,
            'complete_native_evidence': summary['complete_native_evidence'],
            'summary': str(output / 'summary.json'), 'manifest': str(output / 'manifest.json'),
            'document_count': len(metadata), 'query_count': len(queries)}


def run(config):
    cfg, source, files = _development(config, bound=True)
    started = time.perf_counter()
    pins = _reference_pins(files, expected=config['reference'])
    pin_seconds = time.perf_counter() - started
    files.check(cfg['corpus'], cfg['corpus_sha256'])
    model, reference, state_hash, model_bytes, costs = reconstruct(cfg, pins)
    costs['initial_source_and_dependency_pin_validation_wall_seconds'] = pin_seconds
    effective = {'query_length_policy': 'full_native_blocks', 'max_train_document_tokens': 0}
    # The helper's generic `endpoint` identity slot holds this honest initial
    # reference binding; no selected/endpoint_only fields are fabricated.
    started = time.perf_counter()
    manifest, metadata, vectors, index_cost = dev.document_index(
        model, records, effective, cfg, source, reference, state_hash)
    costs['index_invocation_wall_seconds'] = time.perf_counter() - started
    costs['index_invocation'] = index_cost
    costs['authentication_io_seconds'] = files.seconds
    costs['authentication_bytes_read'] = files.bytes
    if not manifest['complete']:
        result = {'status': 'index_incomplete', 'scope': cfg['scope'], 'reference_kind': REFERENCE_KIND,
                  'complete_native_evidence': False, 'indexed_documents': len(metadata),
                  'required_documents': source['corpus_declaration']['rows'],
                  'required_queries': source['query_declaration']['rows'], 'state_sha256': state_hash,
                  'model_identity': reference, 'costs': costs, 'index_segments': manifest['segments'],
                  'bytes': _storage(cfg, model, model_bytes, pins, manifest),
                  'query_payload_opened': False, 'final_query_payloads_opened': False,
                  'training_executed': False, 'index_manifest': str(Path(cfg['output']) / 'index/manifest.json')}
        invocation = Path(cfg['output']) / 'invocations' / (uuid.uuid4().hex + '.json')
        save_json(invocation, result)
        return result | {'invocation': str(invocation)}
    files.check(cfg['queries'], cfg['queries_sha256'])
    costs['authentication_io_seconds'] = files.seconds
    costs['authentication_bytes_read'] = files.bytes
    return score_complete_index(model, effective, cfg, source, reference, manifest, metadata,
                                vectors, state_hash, model_bytes, costs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--bind-initial', action='store_true')
    parser.add_argument('--write-config', type=Path)
    parser.add_argument('--stop-after-shards', type=int)
    args = parser.parse_args()
    config_path = dev._path(args.config)
    if config_path.suffix != '.json':
        parser.error('Only a JSON configuration file, never a query payload, is admitted')
    config = json.loads(config_path.read_text())
    if args.bind_initial:
        if args.write_config is None or args.stop_after_shards is not None:
            parser.error('--bind-initial requires --write-config and forbids execution controls')
        path = dev._path(args.write_config, exists=False)
        if path.exists():
            raise FileExistsError('A bound initial-reference configuration is immutable; use a new path')
        result = bind_reference(config)
        if path.suffix != '.json' or any(path == Path(result[key]) for key in ('source_manifest', 'corpus', 'queries')):
            raise ValueError('Bound configuration must be a new JSON file separate from source artifacts')
        save_json(path, result)
        print(json.dumps({'bound_config': str(path), 'sha256': digest(path), 'reference_kind': REFERENCE_KIND,
                          'query_payload_opened': False, 'model_constructed': False}), flush=True)
    else:
        if args.write_config is not None:
            parser.error('--write-config requires --bind-initial')
        if args.stop_after_shards is not None:
            config = config | {'stop_after_shards': args.stop_after_shards}
        print(json.dumps(run(config), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
