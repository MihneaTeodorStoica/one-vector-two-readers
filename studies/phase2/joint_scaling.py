"""Explicit new data/capacity lineage over the immutable native retrieval trainer.

seal authenticates an explicit config, admitted population, whole-family subset,
feature manifests and implementation. train never prepares or admits new data.
No old ModernComposer50k guard is changed: this consumer has its own namespace,
schedule, provenance and inference loader. Operational runs are capped at eight
updates. Scientific runs require a separately bound resource decision.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch import nn

import train_native as native_train
from encoding import BASE, digest
from modern_train import ARCH_KEYS, FP32Projection, build_composer
from retrieval import save, validate_selection

MODULE = Path(__file__).resolve()
sys.modules.setdefault('joint_scaling', sys.modules[__name__])
SCHEMA = 'phase2_joint_data_capacity/1'
MODULES = ('train_native', 'modern_train', 'modern_composer', 'encoding', 'native',
           'retrieval', 'teacher_spans', 'onevector.models', 'onevector.evaluate')
FEATURES = ('train_documents', 'train_query_features', 'dev_documents', 'dev_query_features')
TABLES = ('train_queries', 'dev_queries', 'train_metadata', 'dev_metadata',
          'population_reservation', 'train_document_ids')
JOINT_KEYS = {'schema', 'role', 'architecture', 'precision', 'threads', 'dimension',
              'resource_decision', 'pins', 'backend'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def binding(path):
    path = Path(path).resolve(strict=True)
    return {'file': str(path), 'sha256': digest(path)}


def read_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def implementations():
    return {'joint_scaling': binding(MODULE),
            **{name: binding(importlib.import_module(name).__file__) for name in MODULES}}


def _backend(resume_state=None):
    """Exact statement substitutions, isolated globals, unchanged native loss."""
    changes = [
        ('torch.set_num_threads(8)', "torch.set_num_threads(cfg['joint']['threads'])"),
        ("consumed = ['encoding', 'native', 'retrieval', 'onevector.models', 'onevector.evaluate']",
         "consumed = ['encoding', 'native', 'retrieval', 'onevector.models', 'onevector.evaluate', 'joint_scaling', 'modern_train', 'modern_composer']"),
        ("for query in queries:\n    by_wording.setdefault((query['source'], normalized(query['text'])), set()).update(query['positive_ids'])",
         "for query in read_queries(cfg['train_queries'], cfg['train_sources'], 'train'):\n    by_wording.setdefault((query['source'], normalized(query['text'])), set()).update(identifier for identifier in query['positive_ids'] if identifier in pool_set)"),
        ("append_record(out / 'learning.jsonl', record)",
         "record['positive_mask_sha256'] = joint_mask_sha(positive)\nrecord['allowed_mask_sha256'] = joint_mask_sha(allowed)\nrecord['query_token_presentations'] = sum(train_q.by_id[query['id']]['tokens'] for query in selected)\nappend_record(out / 'learning.jsonl', record)"),
        ("state = torch.load(out / 'latest.pt', weights_only=False, map_location=cfg['device'])",
         "state = joint_resume_state"),
    ]
    patterns = {ast.dump(ast.parse(before).body[0], include_attributes=False): (i, after)
                for i, (before, after) in enumerate(changes)}
    counts = [0] * len(changes)
    tree = ast.parse(inspect.getsource(native_train.run))
    original_sha = hashlib.sha256(ast.dump(tree).encode()).hexdigest()

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            matched = patterns.get(ast.dump(node, include_attributes=False))
            if matched:
                index, after = matched
                counts[index] += 1
                return [ast.copy_location(item, node) for item in ast.parse(after).body]
            return super().visit(node)

    tree = ast.fix_missing_locations(Adapter().visit(tree))
    require(counts == [1] * len(changes), 'Immutable native AST no longer matches exact joint adapter')
    namespace = vars(native_train).copy()
    namespace.update(NativeRetriever=JointRetriever, joint_mask_sha=mask_sha,
                     joint_resume_state=resume_state)
    exec(compile(tree, str(native_train.__file__) + ':joint_scaling', 'exec'), namespace)
    identity = {'base': binding(native_train.__file__), 'original_ast_sha256': original_sha,
                'executed_ast_sha256': hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
                'exact_statement_changes': [{'before': before, 'after': after} for before, after in changes],
                'constructor': 'joint_scaling.JointRetriever',
                'unchanged': ['native multi-positive loss', 'sampler and mandatory positives',
                              'family/source/self/date masks', 'AdamW', 'cosine schedule',
                              'FP32 native evaluator and tie rule', 'optimizer/scheduler/RNG recovery']}
    return namespace['run'], identity


def mask_sha(mask):
    return hashlib.sha256(canonical(list(mask.shape)) + np.packbits(mask).tobytes()).hexdigest()


def _signature(cfg):
    spec = cfg['joint']
    value = hashlib.sha256(canonical({'architecture': spec['architecture'],
                                     'dimension': spec['dimension'], 'schema': SCHEMA})).digest()
    return torch.tensor(list(value), dtype=torch.uint8)


def _authenticate_checkpoint(state, cfg):
    require(state.get('config') == cfg, 'Joint checkpoint configuration differs')
    signature = state.get('model', {}).get('_joint_signature')
    require(isinstance(signature, torch.Tensor) and signature.dtype == torch.uint8
            and torch.equal(signature.cpu(), _signature(cfg)), 'Joint checkpoint architecture signature differs')
    require(type(state.get('step')) is int and 0 <= state['step'] <= cfg['steps'],
            'Joint checkpoint step outside declared schedule')


def _lease_completion(decision):
    receipt_binding = decision.get('lease_completion_receipt')
    require(isinstance(receipt_binding, dict) and binding(receipt_binding['file']) == receipt_binding,
            'Actual previous GPU completion receipt required')
    receipt = read_json(receipt_binding['file'])
    require(receipt.get('schema') == 'phase2_observed_modern_phase_controller_completion/1'
            and receipt.get('job') == 'bg_212'
            and receipt.get('observed_status') == 'actual_whole_background_tool_completion_delivered'
            and type(receipt.get('actual_numeric_controller_exit_code')) is int
            and receipt['actual_numeric_controller_exit_code'] == 0,
            'Previous exclusive GPU owner has no observed successful whole completion')
    expected = {'modern_rope512x6_flat', 'modern_rope768x12_flat', 'modern_rope768x12_tree',
                'modern_rope512x6_tree', 'pooled', 'standard_sinusoidal128x2_flat',
                'standard_rope128x2_flat', 'modern_rope128x2_flat'}
    rows = receipt.get('conditions', [])
    require(len(rows) == len(expected)
            and all(isinstance(row, list) and len(row) == 3
                    and type(row[1]) is int and row[1] == 0
                    and type(row[2]) is int and row[2] == 50000 for row in rows)
            and {row[0] for row in rows} == expected,
            'All eight original 50000-step GPU conditions must have exited successfully')
    published = receipt.get('published_completed_phase')
    expected_path = BASE / 'local/modern_composer_v3/retention_external_exit_v1/scientific_phase50000_v1/returned.json'
    require(isinstance(published, dict) and Path(published['file']).resolve() == expected_path.resolve()
            and binding(published['file']) == published, 'Wrong original GPU controller completion binding')
    result = read_json(published['file'])
    completed = result.get('completed', [])
    require(result.get('status') == 'completed' and result.get('error') is None
            and result.get('phase') == 50000 and len(completed) == len(expected)
            and {row.get('condition') for row in completed} == expected
            and all(type(row.get('observer_cli_exit_code')) is int
                    and row['observer_cli_exit_code'] == 0 and row.get('step') == 50000
                    for row in completed), 'Original GPU controller did not complete all eight conditions')


def _committed_result(out, cfg):
    receipts = sorted(out.glob('joint_invocation_*.json'))
    require(bool(receipts), 'No committed joint invocation')
    receipt = read_json(receipts[-1])
    require(receipt.get('schema') == SCHEMA and receipt.get('role') == cfg['joint']['role']
            and receipt.get('config_sha256') == hashlib.sha256(canonical(cfg)).hexdigest()
            and receipt.get('result') == binding(out / 'result.json'), 'Committed joint result identity differs')
    result = read_json(out / 'result.json')
    require(result.get('run_id') == cfg['run_id']
            and result.get('resolved_sha256') == digest(out / 'resolved.json'),
            'Committed joint run/resolution differs')
    return result


class JointRetriever(nn.Module):
    def __init__(self, cfg, dimension):
        super().__init__()
        spec = cfg['joint']
        require(dimension == spec['dimension'], 'Declared output coordinate dimension differs')
        self.composer = build_composer(spec['architecture'], dimension)
        self.query = FP32Projection(dimension, cfg['head_hidden'])
        self.document = FP32Projection(dimension, cfg['head_hidden'])
        self.precision = spec['precision']
        self.register_buffer('_joint_signature', _signature(cfg))

    def forward(self, leaves, counts, mask):
        require(not leaves.requires_grad and not counts.requires_grad,
                'Joint cached-feature lineage cannot adapt a text encoder')
        with torch.autocast(leaves.device.type, dtype=torch.bfloat16,
                            enabled=self.training and self.precision == 'bf16'):
            root = self.composer(leaves, counts, mask)
        require(root.dtype == torch.float32, 'Root normalization must remain FP32')
        return self.document(root)


def input_bindings(cfg):
    result = {key: binding(Path(cfg[key]) / 'manifest.json') for key in FEATURES}
    result.update({key: binding(cfg[key]) for key in TABLES})
    if cfg['joint']['resource_decision'] is not None:
        result['resource_decision'] = binding(cfg['joint']['resource_decision'])
    return result


def validate_shape(config):
    required = {*FEATURES, *TABLES, 'run_id', 'train_sources', 'dev_sources', 'training_regime', 'joint'}
    require(isinstance(config, dict) and required <= config.keys(), 'Missing explicit joint configuration fields')
    require(not set(config) - set(native_train.DEFAULTS) - required, 'Unknown joint configuration fields')
    cfg = copy.deepcopy(native_train.DEFAULTS | config)
    spec = cfg['joint']
    require(isinstance(spec, dict) and set(spec) == JOINT_KEYS and spec['schema'] == SCHEMA,
            'Unknown joint schema or fields')
    require(isinstance(cfg['run_id'], str) and re.fullmatch(r'joint_[A-Za-z0-9_.-]+', cfg['run_id']),
            'Joint runs require a fresh nontraversing joint_ namespace')
    require(spec['role'] in ('operational', 'scientific'), 'Declare operational or scientific role')
    require(spec['precision'] in ('fp32', 'bf16'), 'Explicit FP32 or BF16 composer precision required')
    require(type(spec['threads']) is int and 1 <= spec['threads'] <= 4, 'CPU thread budget is 1..4')
    require(type(spec['dimension']) is int and spec['dimension'] > 0, 'Positive coordinate dimension required')
    require(cfg['device'] in ('cpu', 'cuda'), 'Only explicit CPU or exclusive CUDA supported')
    require(cfg['query_projection'] is True and cfg['document_projection'] is True,
            'Both capacity-matched query/document heads are required')
    require(cfg['initial_composer_checkpoint'] is None and cfg['train_document_limit'] == 0,
            'Fresh composers and whole-family explicit subsets only')
    for key in ('steps', 'eval_every', 'batch_size', 'candidate_count', 'document_microbatch', 'eval_microbatch', 'head_hidden'):
        require(type(cfg[key]) is int and cfg[key] > 0, f'Invalid positive integer:{key}')
    require(cfg['batch_size'] >= 2 and cfg['candidate_count'] >= 2, 'Nontrivial retrieval pool required')
    require(type(cfg['warmup']) is int and 0 <= cfg['warmup'] <= cfg['steps'], 'Invalid warmup')
    for key in ('lr', 'temperature', 'clip'):
        require(type(cfg[key]) in (int, float) and math.isfinite(cfg[key]) and cfg[key] > 0, f'Invalid:{key}')
    require(type(cfg['weight_decay']) in (int, float) and math.isfinite(cfg['weight_decay'])
            and cfg['weight_decay'] >= 0, 'Invalid weight decay')
    for key in ('train_sources', 'dev_sources'):
        require(isinstance(cfg[key], list) and cfg[key] and all(isinstance(x, str) and x for x in cfg[key])
                and len(cfg[key]) == len(set(cfg[key])), f'Explicit unique sources required:{key}')
    arch = spec['architecture']
    require(arch is None or isinstance(arch, dict) and set(arch) == ARCH_KEYS, 'Full architecture required')
    require(cfg['kind'] == ('joint_pooled_v1' if arch is None else 'joint_modern_v1'), 'Wrong constructor lineage')
    if arch is not None:
        require(all(cfg[key] == arch[key] for key in ('hidden', 'arity', 'recursive')), 'Outer/nested architecture differs')
    else:
        require(cfg['recursive'] is False, 'Pooled control is flat')
    if spec['role'] == 'operational':
        require(cfg['device'] == 'cpu' and spec['precision'] == 'fp32' and cfg['steps'] <= 8,
                'Operational proof is CPU FP32 and at most eight updates')
    else:
        require(cfg['device'] == 'cuda' and spec['resource_decision'] is not None,
                'Scientific job requires explicit exclusive-GPU resource decision')
    return cfg


def preflight(config, sealing=False):
    cfg = validate_shape(config)
    spec = cfg['joint']
    _, backend = _backend()
    pins = {'implementations': implementations(), 'inputs': input_bindings(cfg),
            'runtime': {'torch': str(torch.__version__), 'numpy': np.__version__}}
    if sealing:
        require(spec['pins'] is None and spec['backend'] is None, 'seal requires an unsealed declaration')
        spec['pins'], spec['backend'] = pins, backend
    else:
        require(spec['pins'] == pins and spec['backend'] == backend, 'Joint source/input/runtime/backend identity changed')
    manifests = {key: read_json(Path(cfg[key]) / 'manifest.json') for key in FEATURES}
    reference = manifests['train_documents']['identity']
    for key, manifest in manifests.items():
        identity = manifest['identity']
        require(manifest.get('complete') is True and manifest['dimension'] == spec['dimension'],
                f'Incomplete/dimension-incompatible feature population:{key}')
        require(identity['role'] == ('query' if 'query_features' in key else 'document'), 'Wrong feature role')
        require(identity['encoder'] == reference['encoder'] and identity['precision'] == reference['precision'],
                'Encoder/native precision differs across data axes')
    reservation = read_json(cfg['population_reservation'])
    admitted = set(reservation['permitted_training_input_sha256'])
    require(all(value in admitted for value in (reference['input_sha256'],
            manifests['train_query_features']['identity']['input_sha256'], digest(Path(cfg['train_queries'])))),
            'Training input is not prospectively admitted; quarantined supply cannot be sealed')
    require(manifests['train_query_features']['identity']['input_sha256'] == digest(Path(cfg['train_queries']))
            and manifests['dev_query_features']['identity']['input_sha256'] == digest(Path(cfg['dev_queries'])),
            'Query text/qrels and query feature identity differ')
    subset = read_json(cfg['train_document_ids'])
    identifiers = subset.get('document_ids')
    require(isinstance(identifiers, list) and identifiers and len(identifiers) == len(set(identifiers)),
            'Explicit unique whole-family subset required; native loader verifies full membership')
    if spec['role'] == 'scientific':
        decision = read_json(spec['resource_decision'])
        require(decision.get('schema') == 'phase2_joint_resource_decision/1'
                and decision.get('gpu_lease_released') is True
                and decision.get('authorized_run_ids') and cfg['run_id'] in decision['authorized_run_ids'],
                'Scientific run is not authorized by explicit post-lease decision')
        _lease_completion(decision)
        require(decision.get('confirmation_compute_fraction', 0) >= .25
                and decision.get('forecast_free_bytes_after_all_committed_work', -1) >= decision.get('storage_floor_bytes', math.inf),
                'Explicit confirmation/storage reserve is not met')
    return cfg


def seal(config_path, output):
    path = Path(output).resolve()
    require(path.is_relative_to((BASE / 'local').resolve()), 'New configs stay inside Phase2 local')
    require(not path.exists(), 'Never overwrite a sealed configuration')
    cfg = preflight(read_json(config_path), sealing=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(json.dumps(cfg, indent=2, allow_nan=False) + '\n')
    return binding(path)


def run(config, resume=False, stop_after=None):
    cfg = preflight(config)
    if cfg['device'] == 'cpu':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA for CPU operational execution')
    resume_state = None
    if resume:
        out = BASE / 'local/runs' / cfg['run_id']
        require(read_json(out / 'resolved.json')['config'] == cfg, 'Joint resume resolution differs')
        resume_state = torch.load(out / 'latest.pt', weights_only=False, map_location='cpu')
        _authenticate_checkpoint(resume_state, cfg)
    backend, _ = _backend(resume_state)
    started = time.perf_counter()
    result = backend(cfg, resume=resume, stop_after=stop_after)
    out = BASE / 'local/runs' / cfg['run_id']
    # A same-endpoint recovery remains the original read-only no-op.
    if result is not None:
        save(out / f'joint_invocation_{time.time_ns()}.json',
             {'schema': SCHEMA, 'role': cfg['joint']['role'], 'wall_seconds': time.perf_counter() - started,
              'config_sha256': hashlib.sha256(canonical(cfg)).hexdigest(), 'resume': resume,
              'stop_after': stop_after, 'result': binding(out / 'result.json')})
    return result


def load_inference(run_directory, device='cpu'):
    out = Path(run_directory).resolve(strict=True)
    require(out.is_relative_to((BASE / 'local/runs').resolve()), 'Run outside Phase2 namespace')
    resolved = read_json(out / 'resolved.json')
    cfg = preflight(resolved['config'])
    committed = _committed_result(out, cfg)
    selection_sha256 = validate_selection(out)
    selected = read_json(out / 'selection.json')
    require(committed.get('selection_sha256') == selection_sha256
            and committed.get('selected_step') == selected['step'],
            'Selected checkpoint differs from committed joint selection')
    names = [name for name in selected['artifacts'] if name.endswith('/checkpoint.pt')]
    require(len(names) == 1, 'Exactly one selected checkpoint required')
    path = (out / names[0]).resolve(strict=True)
    require(path.is_relative_to(out), 'Checkpoint escapes run')
    state = torch.load(path, weights_only=False, map_location='cpu')
    _authenticate_checkpoint(state, cfg)
    require(state['config'] == cfg and state['step'] == selected['step'], 'Selected config/dose mismatch')
    with torch.random.fork_rng(devices=[]):
        model = JointRetriever(cfg, cfg['joint']['dimension'])
    signature = model._joint_signature.clone()
    model.load_state_dict(state['model'], strict=True)
    require(torch.equal(signature, model._joint_signature), 'Selected architecture signature differs')
    return model.eval().to(device), cfg, {'checkpoint': binding(path), 'step': state['step'],
                                        'role': cfg['joint']['role'], 'coordinates': cfg['joint']['dimension'],
                                        'coordinate_bytes_FP32': 4 * cfg['joint']['dimension']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('seal')
    prepare.add_argument('--config', required=True)
    prepare.add_argument('--output', required=True)
    train = sub.add_parser('train')
    train.add_argument('--config', required=True)
    train.add_argument('--resume', action='store_true')
    train.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    if args.command == 'seal':
        result = seal(args.config, args.output)
    else:
        result = run(read_json(args.config), args.resume, args.stop_after)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
