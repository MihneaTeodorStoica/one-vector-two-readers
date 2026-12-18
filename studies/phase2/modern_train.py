"""Source-bound native retrieval for the ModernComposer architecture arm.

No original producer is edited.  An audited AST clone retains NativeTrainer's
population admission, RNG/sampler, mandatory positives, negative-family/source/
self/date masks, native loss, FP32 evaluator and actual tie policy.  The explicit
changes are constructor, AdamW options, WSD_sqrt schedule, precision, common
1000-update scientific selection, immutable durable checkpoint generations,
optional pre-selection results and resource/audit records. Operational8 selects
only at8, so stop3 is a genuine no-selection interruption. This is a cached-chunk
composer, not token-MLM or an entire text model trained from scratch.

prepare writes fixed-50000-update configs; accept executes bounded CPU recovery
only after the scheduler grants a slot.  train never shortens the fixed schedule:
--stop-after is an interruption endpoint.  benchmark is real cached-data CUDA
forward/backward/optimizer measurement, never launched by prepare or accept.
Own load_inference reconstructs every nested architecture field; generic native
loaders intentionally reject the modern-only kind and state signature.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import copy
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import resource
import subprocess
import shutil
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook

MODULE = Path(__file__).resolve()
if str(MODULE.parent) not in sys.path:
    sys.path.insert(0, str(MODULE.parent))
sys.modules.setdefault('modern_train', sys.modules[__name__])

from encoding import BASE, digest
from native import FeatureStore, NativeRanker, native_metrics, read_queries
from retrieval import Projection, append_record, save, save_checkpoint, validate_selection
import train_native
from onevector.evaluate import collate
from onevector.models import build_model

SCHEMA = 'phase2_modern_composer/1'
CONFIG_ROOT = BASE / 'local/campaign_configs/modern_composer_v3'
SCRATCH = BASE / 'local/modern_composer_v3'
PLAN = CONFIG_ROOT / 'plan.json'
ACCEPTANCE = BASE / 'modern_training_acceptance_v3.json'
DURABLE_SCHEMA = 'phase2_modern_durable/1'
CORE = ('train_native', 'encoding', 'native', 'retrieval', 'onevector.models', 'onevector.evaluate', 'modern_composer')
FEATURES = ('train_documents', 'train_query_features', 'dev_documents', 'dev_query_features')
TABLES = ('train_queries', 'dev_queries', 'train_metadata', 'dev_metadata', 'population_reservation')
NATIVE_REQUIRED = {'run_id', *FEATURES, *TABLES, 'train_sources', 'dev_sources', 'training_regime'}
ARCH_KEYS = {'hidden', 'arity', 'recursive', 'layers', 'heads', 'intermediate', 'position', 'block',
             'local_window', 'global_every', 'rope_theta', 'global_rope_theta', 'gradient_checkpointing', 'zero_init_output'}
SCHEDULE = {'name': 'WSD_sqrt', 'updates': 50000, 'warmup_updates': 1000,
            'stable_through_update': 45000, 'decay_updates': 5000, 'final_multiplier': 0.0,
            'indexing': 'update u=1..50000 uses multiplier(u); LambdaLR index k is next update u=k+1; terminal k>=50000 is zero'}
OPTIMIZER = {'name': 'AdamW', 'betas': [0.9, 0.999], 'eps': 1e-8, 'amsgrad': False,
             'foreach': False, 'fused': False, 'maximize': False, 'capturable': False, 'differentiable': False}
PRECISION = {'master_parameters': 'float32', 'composer_training': 'bfloat16', 'retrieval_heads': 'float32',
             'root_normalization': 'float32', 'loss': 'float32', 'development': 'float32',
             'grad_scaler': None, 'policy': 'autocast only composer during training; BF16 has no GradScaler; full evaluation autocast disabled'}
RAW_STEPS = (1000, 2000, 10000, 20000, 50000)
_ACTIVE = False


def _json(path):
    return json.loads(Path(path).read_text())


def _file(path):
    path = Path(path).resolve(strict=True)
    return {'file': str(path), 'sha256': digest(path)}


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _ast_sha(tree):
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _source_object(obj):
    obj = inspect.unwrap(obj)
    return {'file': _file(inspect.getsourcefile(obj)),
            'object': obj.__module__ + '.' + obj.__qualname__,
            'object_source_sha256': hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()}


def _sources():
    return {'modern_train': _file(MODULE),
            **{name: _file(importlib.import_module(name).__file__) for name in CORE},
            'torch.AdamW': _source_object(torch.optim.AdamW),
            'torch.LambdaLR': _source_object(torch.optim.lr_scheduler.LambdaLR),
            'torch.autocast': _source_object(torch.autocast),
            'torch.activation_checkpoint': _source_object(importlib.import_module('torch.utils.checkpoint').checkpoint)}


def wsd_multiplier(update):
    """Actual one-based optimizer update; update1000=1,45000=1,50000=0."""
    if update < 1:
        raise ValueError('WSD update indices start at1')
    if update <= 1000:
        return update / 1000.0
    if update <= 45000:
        return 1.0
    return max(0.0, 1.0 - math.sqrt(min(1.0, (update - 45000) / 5000.0)))


def make_schedule(cfg):
    if cfg['modern']['schedule'] != SCHEDULE:
        raise ValueError('The fixed source-bound WSD schedule changed')
    return lambda completed_updates: wsd_multiplier(completed_updates + 1)


def make_optimizer(parameters, cfg):
    if cfg['modern']['optimizer'] != OPTIMIZER:
        raise ValueError('Only the explicitly named actual AdamW is implemented')
    options = {key: value for key, value in OPTIMIZER.items() if key != 'name'}
    options['betas'] = tuple(options['betas'])
    return torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg['weight_decay'], **options)


def _evaluate_at(step, cfg):
    # Operational8 has one opportunity at8; scientific selection stays at1000
    # multiples. Initial0 is descriptive and never a selected checkpoint.
    return step == 8 if cfg['modern']['role'] == 'operational8' else step % cfg['eval_every'] == 0


def archive_checkpoint(out, step, state, summary, archive, cfg, selection=None):
    if step in RAW_STEPS:
        generation = _checkpoint_generation(out, f'raw_step_{step:08d}', state, selection, (summary, archive))
        _atomic_link(out / f'raw_step_{step:08d}', generation)


def _native_backend():
    """Enumerate exact AST replacements; no text rewriting or global monkeypatch."""
    tree = ast.parse(inspect.getsource(train_native.run))
    original = _ast_sha(tree)
    replacements = {
        "torch.set_num_threads(8)": "torch.set_num_threads(cfg['modern']['execution']['threads'])",
        "optimizer = torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg['weight_decay'])":
            'optimizer = make_optimizer(parameters, cfg)',
    }
    expected_schedule = '''def schedule(step):
    if step < cfg['warmup']: return (step + 1) / max(1, cfg['warmup'])
    progress = (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])
    return .1 + .9 * (1 + np.cos(np.pi * min(1, progress))) / 2'''
    replacements[expected_schedule] = 'schedule = make_schedule(cfg)'
    replacements["state = torch.load(out / 'latest.pt', weights_only=False, map_location=cfg['device'])"] = (
        'state = _load_resume_checkpoint(out, cfg)')
    replacements["append_record(out / 'learning.jsonl', record)"] = (
        "append_record(out / 'learning.jsonl', record)\n"
        "if _evaluate_at(step, cfg):\n"
        "    save_checkpoint(out / 'latest.pt', checkpoint(step))")
    expected_gate = "step == 1 or step % cfg['eval_every'] == 0 or step == cfg['steps']"
    changes = []

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            for before, after in replacements.items():
                if ast.dump(node, include_attributes=False) == ast.dump(ast.parse(before).body[0], include_attributes=False):
                    changes.append({'from': before, 'to': after})
                    statements = ast.parse(after).body
                    return [ast.copy_location(item, node) for item in statements] if len(statements) > 1 else ast.copy_location(statements[0], node)
            return super().visit(node)

        def visit_Assign(self, node):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name == 'consumed':
                    if not isinstance(node.value, ast.List) or [n.value for n in node.value.elts] != [
                            'encoding', 'native', 'retrieval', 'onevector.models', 'onevector.evaluate']:
                        raise RuntimeError('Original native consumed-source axes changed')
                    node.value.elts.extend([ast.Constant('modern_train'), ast.Constant('modern_composer')])
                    changes.append({'target': 'consumed', 'addition': ['modern_train', 'modern_composer']})
                elif name == 'bindings':
                    if not isinstance(node.value, ast.Dict):
                        raise RuntimeError('Original native bindings structure changed')
                    node.value.keys.append(ast.Constant('modern_backend'))
                    node.value.values.append(ast.parse("cfg['modern']['backend']", mode='eval').body)
                    changes.append({'target': 'bindings', 'addition': 'modern_backend'})
                elif name == 'result':
                    if not isinstance(node.value, ast.Dict):
                        raise RuntimeError('Original native result structure changed')
                    for index, key in enumerate(node.value.keys):
                        if isinstance(key, ast.Constant) and key.value in {'selected_step', 'best_development'}:
                            old = node.value.values[index]
                            expected = 'best_step' if key.value == 'selected_step' else 'best'
                            if not isinstance(old, ast.Name) or old.id != expected:
                                raise RuntimeError('Original native selection result changed')
                            node.value.values[index] = ast.parse(f'{expected} if best_step else None', mode='eval').body
                            changes.append({'target': 'result.' + key.value, 'to': f'{expected} if best_step else None'})
            return self.generic_visit(node)

        def visit_If(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(ast.parse('if end == step0: return').body[0], include_attributes=False):
                changes.append({'from': 'if end == step0: return',
                                'to': 'restore and publish the endpoint without another update or selection'})
                return None
            if ast.dump(node.test, include_attributes=False) == ast.dump(ast.parse(expected_gate, mode='eval').body, include_attributes=False):
                node.test = ast.parse('_evaluate_at(step, cfg)', mode='eval').body
                changes.append({'from': expected_gate, 'to': '_evaluate_at(step, cfg)'})
                target = ast.parse("save_checkpoint(out / 'latest.pt', checkpoint(step))").body[0]
                matches = [i for i, item in enumerate(node.body) if ast.dump(item, include_attributes=False) == ast.dump(target, include_attributes=False)]
                if len(matches) != 1:
                    raise RuntimeError('Native evaluation checkpoint location changed')
                node.body[matches[0]] = ast.parse('archive_checkpoint(out, step, checkpoint(step), summary, archive, cfg)').body[0]
                changes.append({'from': 'evaluated latest before learning append',
                                'to': 'raw archive here; durable latest only after actual learning append'})
            return self.generic_visit(node)

    tree = Adapter().visit(tree)
    if len(changes) != 12:
        raise RuntimeError(f'Native AST adaptation expected12 declared changes, found{len(changes)}')
    ast.fix_missing_locations(tree)
    executed = _ast_sha(tree)
    namespace = dict(vars(train_native))
    namespace.update(make_optimizer=make_optimizer, make_schedule=make_schedule, _load_resume_checkpoint=_load_resume_checkpoint,
                     _evaluate_at=_evaluate_at, archive_checkpoint=archive_checkpoint)
    exec(compile(tree, str(Path(train_native.__file__).resolve()) + '#explicit_modern_backend', 'exec'), namespace)
    identity = {'base_source': _file(train_native.__file__), 'original_run_ast_sha256': original,
                'executed_run_ast_sha256': executed, 'changes': changes,
                'execution_label': 'explicit ModernComposer backend; never original NativeTrainer source alone',
                'durability': {'schema': DURABLE_SCHEMA, 'publication': 'immutable generation then atomic latest symlink; prior generations retained',
                               'runtime_bindings': ['save', 'save_checkpoint', 'validate_selection', 'archive_checkpoint'],
                               'audit_logs': 'append-only attempted-work evidence; mutable suffixes never gate checkpoint recovery'},
                'unchanged': ['population reservation and feature admission', 'query/candidate sampler and all known positives',
                              'source/self/date/duplicate-family masks', 'native loss', 'native evaluator/ranker/ir_measures',
                              'serialized RNG/optimizer/scheduler/sampler/exposure state axes', 'one query-independent root per document']}
    return namespace, identity


def build_composer(architecture, dim):
    """Clean factory for later real integrations; only direct retrieval here."""
    if architecture is None:
        return build_model('weighted', dim=dim, hidden=128, arity=4, recursive=False)
    if set(architecture) != ARCH_KEYS:
        raise ValueError('Every nested ModernComposer constructor field must be explicit')
    from modern_composer import ModernComposer
    return ModernComposer(dim=dim, **architecture)


class FP32Projection(Projection):
    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return super().forward(x.float())


class ModernRetriever(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.precision = cfg['modern']['precision']
        self.composer = build_composer(cfg['modern']['architecture'], dim)
        self.query = FP32Projection(dim, cfg['head_hidden'])
        self.document = FP32Projection(dim, cfg['head_hidden'])
        signature = _json_sha({'schema': SCHEMA, 'architecture': cfg['modern']['architecture'], 'dimension': dim})
        self.register_buffer('_modern_architecture_signature', torch.tensor(list(bytes.fromhex(signature)), dtype=torch.uint8))
        self.register_buffer('_modern_completed_updates', torch.zeros((), dtype=torch.int64))
        self._last_composer_dtype = None
        self._last_neural_dtype = None
        if cfg['modern']['architecture'] is not None:
            self.composer.input_projection.register_forward_hook(self._observe_neural_dtype)

    def _observe_neural_dtype(self, module, inputs, output):
        self._last_neural_dtype = str(output.dtype)

    def forward(self, x, counts, mask):
        if x.requires_grad or counts.requires_grad:
            raise ValueError('Original frozen document-cache inputs must not require gradients')
        enabled = self.training and self.precision['composer_training'] == 'bfloat16'
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=enabled):
            root = self.composer(x, counts, mask)
        self._last_composer_dtype = str(root.dtype)
        if root.dtype != torch.float32:
            raise RuntimeError('Composer must explicitly return FP32 root normalization under BF16 autocast')
        return self.document(root)


def _input_paths(cfg):
    paths = {key: Path(cfg[key]) / 'manifest.json' for key in FEATURES}
    paths.update({key: cfg[key] for key in TABLES})
    paths['data_authority_plan'] = cfg['modern']['authority_plan']['file']
    paths['data_authority_config'] = cfg['modern']['authority_config']['file']
    if cfg['modern']['role'] == 'operational8':
        paths['operational_derivation'] = cfg['modern']['operational_derivation']['file']
    return paths


def _execution(device, threads):
    return {'device': device, 'threads': threads, 'torch_version': str(torch.__version__),
            'numpy_version': np.__version__, 'cpu_capability': torch.backends.cpu.get_cpu_capability(),
            'tf32': False, 'compile': False, 'attention': 'torch SDPA; logical masks, no FlashAttention2 window-kernel claim'}


def _validate(config):
    if not isinstance(config, dict):
        raise ValueError('Explicit modern configuration must be an object')
    unknown = set(config) - set(train_native.DEFAULTS) - NATIVE_REQUIRED - {'modern'}
    if unknown or NATIVE_REQUIRED - set(config) or 'modern' not in config:
        raise ValueError(f'Explicit modern entrypoint/config required; unknown fields:{sorted(unknown)}')
    cfg = train_native.DEFAULTS | config
    spec = cfg['modern']
    required = {'schema', 'entrypoint', 'role', 'architecture', 'optimizer', 'schedule', 'precision', 'execution',
                'backend', 'authority_plan', 'authority_config', 'operational_derivation', 'pins'}
    if not isinstance(spec, dict) or set(spec) != required or spec['schema'] != SCHEMA:
        raise ValueError('Unknown modern schema/fields')
    if spec['entrypoint'] != str(MODULE) or spec['backend'] != BACKEND_IDENTITY:
        raise ValueError('Explicit executed-backend source/AST identity differs')
    if spec['optimizer'] != OPTIMIZER or spec['schedule'] != SCHEDULE or spec['precision'] != PRECISION:
        raise ValueError('Optimizer/schedule/precision policy differs')
    if cfg['steps'] != 50000 or cfg['warmup'] != 1000 or cfg['eval_every'] != 1000:
        raise ValueError('Scientific AND operational configs retain the fixed50k/warmup1k/eval1k schedule')
    if spec['role'] not in {'scientific50000', 'operational8'}:
        raise ValueError('Only actual direct retrieval and bounded operational proof are implemented')
    if cfg['initial_composer_checkpoint'] is not None or cfg['train_document_ids'] is not None or cfg['train_document_limit']:
        raise ValueError('This architecture/capacity wave uses fresh composers and the complete original admitted mixed data')
    if not cfg['query_projection'] or not cfg['document_projection'] or cfg['head_hidden'] != 128:
        raise ValueError('Both matched197504-parameter native heads are required')
    if cfg['batch_size'] != 32 or cfg['candidate_count'] != 128:
        raise ValueError('Native batch32/min128 candidate axes remain matched')
    if spec['execution'] != _execution(cfg['device'], spec['execution']['threads']):
        raise ValueError('Pinned execution environment changed')
    if spec['execution']['threads'] != (2 if spec['role'] == 'operational8' else 4):
        raise ValueError('Use the declared CPU2 operational or GPU-feeding CPU4 schedule')
    if spec['role'] == 'operational8' and cfg['device'] != 'cpu':
        raise ValueError('Operational recovery is CPU-only; no implicit GPU launch')
    if spec['role'] == 'scientific50000' and cfg['device'] != 'cuda':
        raise ValueError('Scientific modern arms are queued CUDA schedules, never long CPU runs')
    arch = spec['architecture']
    expected_kind = 'modern_pooled_v1' if arch is None else 'modern_composer_v1'
    if cfg['kind'] != expected_kind:
        raise ValueError('Modern kinds must remain unknown to old generic constructors')
    if arch is not None:
        if not isinstance(arch, dict) or set(arch) != ARCH_KEYS:
            raise ValueError('Full nested architecture is mandatory; no constructor-default fallback')
        if any(cfg[key] != arch[key] for key in ('hidden', 'arity', 'recursive')):
            raise ValueError('Outer native and complete nested modern architecture disagree')
    elif cfg['recursive']:
        raise ValueError('Fresh pooled control is flat weighted pooling')
    return cfg


def preflight(config):
    cfg = _validate(config)
    spec = cfg['modern']
    if spec['pins']['implementations'] != _sources():
        raise ValueError('Modern architecture/optimizer/schedule/precision implementation pins changed')
    paths = _input_paths(cfg)
    if set(spec['pins']['inputs']) != set(paths):
        raise ValueError('Explicit input pin axes differ')
    for key, path in paths.items():
        if spec['pins']['inputs'][key] != _file(path):
            raise ValueError(f'Modern input pin changed:{key}')
    if _file(spec['authority_plan']['file']) != spec['authority_plan'] or _file(spec['authority_config']['file']) != spec['authority_config']:
        raise ValueError('Original mixed data authority changed')
    plan = _json(spec['authority_plan']['file'])
    authority = _json(spec['authority_config']['file'])
    declarations = [item['config'] for item in plan['invocations'] if item['condition'] == 'mixed_weighted_B']
    if not declarations or any(Path(row['path']).resolve() != Path(spec['authority_config']['file']) or
                               row['sha256'] != spec['authority_config']['sha256'] for row in declarations):
        raise ValueError('Authority config is not the original native_total_compute_plan pooled mixed config')
    unchanged = ['train_documents', 'train_query_features', 'train_queries', 'train_metadata', 'train_sources',
                 'population_reservation', 'source_query_weights', 'seed', 'head_hidden', 'query_projection',
                 'document_projection', 'batch_size', 'candidate_count', 'hard_negatives_per_query', 'temperature', 'clip', 'lr', 'weight_decay']
    if spec['role'] == 'scientific50000':
        unchanged += ['dev_documents', 'dev_query_features', 'dev_queries', 'dev_metadata', 'dev_sources']
    for key in unchanged:
        if cfg[key] != authority[key]:
            raise ValueError(f'Original mixed training/head/pool authority differs:{key}')
    manifests = {key: _json(Path(cfg[key]) / 'manifest.json') for key in FEATURES}
    if any(row['dimension'] != 768 for row in manifests.values()):
        raise ValueError('Native one-vector interface must stay768D')
    if sum(row['records'] for row in manifests['train_documents']['shards']) != 37841 or sum(row['records'] for row in manifests['train_query_features']['shards']) != 40706:
        raise ValueError('Complete original37841-document/40706-query training population is required')
    if spec['role'] == 'scientific50000':
        if sum(row['records'] for row in manifests['dev_documents']['shards']) != 200000 or sum(row['records'] for row in manifests['dev_query_features']['shards']) != 200:
            raise ValueError('Scientific selection requires complete original native200/200000 DEV')
    else:
        derivative = spec['operational_derivation']
        if derivative != _file(derivative['file']):
            raise ValueError('Operational cached-data derivation changed')
        derivation = _json(derivative['file'])
        for key, source in [('document_parent', 'dev_documents'), ('query_parent', 'dev_query_features')]:
            if derivation[key] != _file(Path(authority[source]) / 'manifest.json'):
                raise ValueError('Operational cache is not derived from the original authenticated DEV population')
    return cfg


class UpdateAudit:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = BASE / 'local/runs' / cfg['run_id']
        self.model = None
        self.pending = None
        self.before_parameters = None
        self.query_hook = None
        self.completed_in_attempt = 0
        self.selection = None

    def save(self, path, value):
        path = Path(path)
        if path == self.out / 'selection.json':
            candidates = [name for name in value['artifacts'] if name.endswith('/checkpoint.pt')]
            if len(candidates) != 1:
                raise ValueError('Selected generation must contain exactly one checkpoint')
            generation = _inside(self.out, candidates[0]).parent
            for name, expected in value['artifacts'].items():
                artifact = _inside(self.out, name)
                if artifact.parent != generation or digest(artifact) != expected:
                    raise ValueError(f'Selected generation artifact differs:{name}')
                _sync_file(artifact)
            manifest = generation / 'selection.json'
            _atomic_json(manifest, value)
            _sync_directory(self.out)
            self.selection = {'step': value['step'], 'manifest': str(manifest.relative_to(self.out)),
                              'sha256': digest(manifest)}
        else:
            _atomic_json(path, value)

    def save_checkpoint(self, path, state):
        path = Path(path)
        if path.parent == self.out and path.name in {'initial.pt', 'latest.pt', 'final.pt'}:
            generation = _checkpoint_generation(self.out, path.name, state, self.selection)
            # One atomic pointer is the commit record. Never overwrite checkpoint
            # bytes while an old receipt still names them; retain every generation.
            _atomic_link(self.out / 'latest.pt', generation / 'checkpoint.pt')
            if path.name != 'latest.pt':
                _atomic_link(path, generation / 'checkpoint.pt')
            if self.selection is not None:
                _atomic_link(self.out / 'selection.json', self.out / self.selection['manifest'])
        else:
            _atomic_checkpoint(path, state)

    def archive_checkpoint(self, out, step, state, summary, archive, cfg):
        archive_checkpoint(out, step, state, summary, archive, cfg, self.selection)

    def validate_selection(self, out):
        receipt, _ = _durable_receipt(out, 'latest.pt')
        selected = receipt['selected']
        return selected['sha256'] if selected is not None else None

    def constructor(self, cfg, dim):
        if self.model is not None or cfg != self.cfg:
            raise RuntimeError('Unexpected modern native constructor request')
        self.model = ModernRetriever(cfg, dim)
        def query_inputs(module, args):
            if args[0].requires_grad or args[0].grad is not None:
                raise RuntimeError('Frozen native query features acquired gradients')
        self.query_hook = self.model.query.register_forward_pre_hook(query_inputs)
        return self.model

    def roots(self, model, store, identifiers, device, microbatch):
        if model is not self.model or not model.training or self.pending is not None:
            raise RuntimeError('Modern audit requires one original root pool per native update')
        for identifier in identifiers:
            row = store.by_id[identifier]
            if row['leaves'].requires_grad or row['leaves'].grad is not None or row['counts'].requires_grad or row['counts'].grad is not None:
                raise RuntimeError('Frozen document-cache leaves/counts acquired gradients')
        roots = train_native.roots_for_pool(model, store, identifiers, device, microbatch)
        if roots.dtype != torch.float32:
            raise RuntimeError('Retrieval roots must be FP32')
        update = int(model._modern_completed_updates) + 1
        self.pending = {'step': update, 'document_ids': list(identifiers), 'candidate_count': len(identifiers),
            'root_norm_minmax': [float(roots.detach().norm(dim=1).min()), float(roots.detach().norm(dim=1).max())],
            'root_dtype': str(roots.dtype), 'composer_return_dtype': model._last_composer_dtype,
            'composer_linear_output_dtype': model._last_neural_dtype,
            'fp32_master_parameters': all(p.dtype == torch.float32 for p in model.parameters()),
            'bf16_autocast_composer_training': True, 'grad_scaler': None,
            'document_token_presentations': sum(store.by_id[value]['tokens'] for value in identifiers),
            'leaf_presentations': sum(len(store.by_id[value]['leaves']) for value in identifiers),
            'content_token_presentations': sum(int(store.by_id[value]['counts'].sum()) for value in identifiers),
            'frozen_document_and_query_cache_gradients': 0, 'text_reencoding_tokens': 0,
            'threads': torch.get_num_threads(), 'actual_update_lr': None}
        return roots

    def loss(self, query, roots, positives, allowed, temperature):
        if self.pending is None or query.dtype != torch.float32 or roots.dtype != torch.float32:
            raise RuntimeError('Native loss requires original FP32 query/root axes')
        if positives.shape != allowed.shape or positives.shape != (len(query), len(roots)):
            raise ValueError('Original candidate/query/mask axes differ')
        self.pending.update(positive_mask=positives.detach().cpu().tolist(), allowed_mask=allowed.detach().cpu().tolist(),
                            positives_per_query=(positives & allowed).sum(1).tolist(),
                            assumed_negatives_per_query=(allowed & ~positives).sum(1).tolist())
        with torch.autocast(query.device.type, enabled=False):
            return train_native.loss_for_pool(query, roots, positives, allowed, temperature)

    def before(self, optimizer, args, kwargs):
        if self.pending is None:
            raise RuntimeError('Optimizer ran without an audited original loss')
        named = dict(self.model.named_parameters())
        expected = {id(value) for value in named.values() if value.requires_grad}
        if {id(value) for group in optimizer.param_groups for value in group['params']} != expected:
            raise RuntimeError('Optimizer parameter axes differ')
        self.pending['actual_update_lr'] = optimizer.param_groups[0]['lr']
        self.pending['optimizer_class'] = type(optimizer).__module__ + '.' + type(optimizer).__qualname__
        diagnostics = self.cfg['modern']['role'] == 'operational8' or self.pending['step'] <= 8 or self.pending['step'] % 1000 == 0
        if diagnostics:
            self.pending['parameter_gradient_norms_after_native_clip'] = {
                name: float(value.grad.detach().norm()) if value.grad is not None else 0. for name, value in named.items()}
        if self.cfg['modern']['role'] == 'operational8':
            self.before_parameters = {name: value.detach().clone() for name, value in named.items()}
        if not self.pending['fp32_master_parameters']:
            raise RuntimeError('BF16 training silently converted master parameters')

    def after(self, optimizer, args, kwargs):
        self.model._modern_completed_updates.add_(1)
        if self.before_parameters is not None:
            self.pending['parameter_max_abs_changes_this_update'] = {
                name: float((value.detach() - self.before_parameters[name]).abs().max()) for name, value in self.model.named_parameters()}
            self.before_parameters = None
        if 'parameter_gradient_norms_after_native_clip' in self.pending:
            self.pending['parameter_norms_after_update'] = {name: float(value.detach().norm()) for name, value in self.model.named_parameters()}
        append_record(self.out / 'modern_updates.jsonl', self.pending)
        self.pending = None
        self.completed_in_attempt += 1

    def evaluate(self, model, documents, queries, query_features, catalog, cfg):
        # Never autocast scoring or .numpy; the original evaluator/ranker handles
        # exact float32 ties, original qrels and original ir_measures unchanged.
        with torch.autocast(torch.device(cfg['device']).type, enabled=False):
            return train_native.evaluate(model, documents, queries, query_features, catalog, cfg)

    def append(self, path, record):
        path = Path(path)
        if path == BASE / 'events.jsonl':
            path = self.out / 'modern_native_events.jsonl'
        append_record(path, record)
        if path == self.out / 'learning.jsonl':
            usage = resource.getrusage(resource.RUSAGE_SELF)
            append_record(self.out / 'modern_resources.jsonl', {'step': record['step'],
                'cpu_user_seconds': usage.ru_utime, 'cpu_system_seconds': usage.ru_stime,
                'maxrss_kib': usage.ru_maxrss, 'includes_development': 'development_ndcg10' in record,
                'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if self.cfg['device'].startswith('cuda') else None,
                'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved() if self.cfg['device'].startswith('cuda') else None,
                'threads': torch.get_num_threads()})


@contextmanager
def backend_context(engine):
    global _ACTIVE
    if _ACTIVE:
        raise RuntimeError('Concurrent/nested modern backend contexts are forbidden')
    originals = {name: getattr(train_native, name) for name in (
        'NativeRetriever', 'roots_for_pool', 'loss_for_pool', 'evaluate', 'append_record',
        'save', 'save_checkpoint', 'validate_selection')}
    originals['archive_checkpoint'] = archive_checkpoint
    previous = {name: NativeTrainer[name] for name in originals}
    if any(previous[name] is not value for name, value in originals.items()):
        raise RuntimeError('Foreign override in the isolated modern namespace')
    _ACTIVE = True
    NativeTrainer.update(NativeRetriever=engine.constructor, roots_for_pool=engine.roots, loss_for_pool=engine.loss,
                         evaluate=engine.evaluate, append_record=engine.append, save=engine.save,
                         save_checkpoint=engine.save_checkpoint, validate_selection=engine.validate_selection,
                         archive_checkpoint=engine.archive_checkpoint)
    try:
        yield
    finally:
        NativeTrainer.update(previous)
        _ACTIVE = False
        if engine.query_hook is not None:
            engine.query_hook.remove()


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_file(path):
    with Path(path).open('rb') as handle:
        os.fsync(handle.fileno())


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.pending')
    with temporary.open('x') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _atomic_checkpoint(path, state):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.pending')
    with temporary.open('xb') as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _atomic_link(path, target):
    path, target = Path(path), Path(target)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.pending')
    temporary.symlink_to(os.path.relpath(target, path.parent))
    os.replace(temporary, path)
    _sync_directory(path.parent)


def _inside(out, name):
    path = (out / name).resolve(strict=True)
    if not path.is_relative_to(out.resolve()) or not path.is_file():
        raise ValueError(f'Checkpoint artifact escapes its run directory:{name}')
    return path


def _selection_manifest(out, selected):
    if selected is None:
        return None
    if set(selected) != {'step', 'manifest', 'sha256'} or selected['step'] < 1:
        raise ValueError('Invalid immutable selection identity')
    path = _inside(out, selected['manifest'])
    if path.name != 'selection.json' or digest(path) != selected['sha256']:
        raise ValueError('Committed immutable selection metadata changed')
    selection = _json(path)
    if selection['step'] != selected['step'] or selection['resolved_sha256'] != digest(out / 'resolved.json'):
        raise ValueError('Committed selection step/resolved identity changed')
    if {Path(name).name for name in selection['artifacts']} != {'checkpoint.pt', 'development.json', 'development.npz'}:
        raise ValueError('Selected generation must authenticate checkpoint and both development artifacts')
    for name, expected in selection['artifacts'].items():
        artifact = _inside(out, name)
        if artifact.parent != path.parent or digest(artifact) != expected:
            raise ValueError(f'Committed selected artifact changed:{name}')
    return selection


def _checkpoint_generation(out, kind, state, selection, development=None):
    out = Path(out)
    resolved = _json(out / 'resolved.json')
    if state['config'] != resolved['config'] or int(state['model']['_modern_completed_updates']) != state['step']:
        raise ValueError('Durable checkpoint config or completed-update dose differs')
    if (selection['step'] if selection is not None else 0) != state['best_step']:
        raise ValueError('Durable checkpoint and immutable selected generation disagree')
    _selection_manifest(out, selection)
    sources = _sources()
    if sources != state['config']['modern']['pins']['implementations'] or state['config']['modern']['backend'] != BACKEND_IDENTITY:
        raise ValueError('Source/config/backend identity changed before durable publication')
    root = out / 'durable_states'
    root.mkdir(exist_ok=True)
    _sync_directory(out)
    _sync_directory(out.parent)
    nonce = uuid.uuid4().hex
    pending = root / f'.pending_{nonce}'
    pending.mkdir()
    _atomic_checkpoint(pending / 'checkpoint.pt', state)
    if development is not None:
        summary, archive = development
        _atomic_json(pending / 'development.json', summary)
        np.savez_compressed(pending / 'development.npz', **archive)
        _sync_file(pending / 'development.npz')
    artifacts = {path.name: digest(path) for path in sorted(pending.iterdir()) if path.is_file()}
    receipt = {'schema': DURABLE_SCHEMA, 'kind': kind, 'step': state['step'],
               'sources': sources, 'backend': BACKEND_IDENTITY,
               'config_sha256': _json_sha(state['config']), 'resolved_sha256': digest(out / 'resolved.json'),
               'selected': selection, 'artifacts': artifacts}
    # Flush the existing audit prefix, but never make recovery depend on its
    # mutable suffix. Failed/replayed updates remain visible and count as work.
    for name in ('attempts.jsonl', 'learning.jsonl', 'modern_updates.jsonl', 'modern_resources.jsonl'):
        if (out / name).exists():
            _sync_file(out / name)
    _atomic_json(pending / 'receipt.json', receipt)
    generation = root / f'{kind.removesuffix(".pt")}_{state["step"]:08d}_{nonce}_{_json_sha(receipt)}'
    os.rename(pending, generation)
    _sync_directory(root)
    return generation


def _durable_receipt(out, checkpoint):
    out = Path(out).resolve(strict=True)
    alias = out / checkpoint
    pointer = alias.parent if checkpoint.endswith('/checkpoint.pt') else alias
    if not pointer.is_symlink():
        raise ValueError(f'No atomically committed modern durable checkpoint:{checkpoint}')
    path = _inside(out, checkpoint)
    generation = path.parent
    if generation.parent != out / 'durable_states':
        raise ValueError('Modern checkpoint does not name an immutable durable generation')
    receipt = _json(generation / 'receipt.json')
    required = {'schema', 'kind', 'step', 'sources', 'backend', 'config_sha256', 'resolved_sha256', 'selected', 'artifacts'}
    if set(receipt) != required or receipt['schema'] != DURABLE_SCHEMA or generation.name.rsplit('_', 1)[-1] != _json_sha(receipt):
        raise ValueError('Modern durable receipt identity changed')
    expected_kinds = {'initial.pt', 'latest.pt', 'final.pt'} if checkpoint == 'latest.pt' else {checkpoint.split('/')[0]}
    if receipt['kind'] not in expected_kinds:
        raise ValueError('Modern durable checkpoint kind differs')
    if receipt['sources'] != _sources() or receipt['backend'] != BACKEND_IDENTITY:
        raise ValueError('Modern checkpoint architecture/backend/source identity changed')
    if receipt['resolved_sha256'] != digest(out / 'resolved.json'):
        raise ValueError('Modern checkpoint resolved identity changed')
    if receipt['config_sha256'] != _json_sha(_json(out / 'resolved.json')['config']):
        raise ValueError('Modern checkpoint config identity changed')
    expected_artifacts = {'checkpoint.pt'} if not receipt['kind'].startswith('raw_step_') else {'checkpoint.pt', 'development.json', 'development.npz'}
    if set(receipt['artifacts']) != expected_artifacts or path.name != 'checkpoint.pt':
        raise ValueError('Modern durable generation artifact axes differ')
    for name, expected in receipt['artifacts'].items():
        artifact = _inside(out, str((generation / name).relative_to(out)))
        if artifact.parent != generation or digest(artifact) != expected:
            raise ValueError(f'Modern durable checkpoint artifact changed:{name}')
    _selection_manifest(out, receipt['selected'])
    return receipt, generation


def _checked_checkpoint(out, checkpoint):
    out = Path(out).resolve(strict=True)
    allowed = {'latest.pt', 'final.pt', 'initial.pt', *(f'raw_step_{step:08d}/checkpoint.pt' for step in RAW_STEPS)}
    if checkpoint != 'selected' and checkpoint not in allowed:
        raise ValueError('Use selected/latest.pt/final.pt/initial.pt or a declared raw checkpoint')
    try:
        receipt, generation = _durable_receipt(out, 'latest.pt' if checkpoint == 'selected' else checkpoint)
        if checkpoint == 'selected':
            if receipt['selected'] is None:
                raise ValueError('No selected checkpoint exists in the latest durable state; use initial.pt or latest.pt')
            selection = _selection_manifest(out, receipt['selected'])
            candidates = [name for name in selection['artifacts'] if name.endswith('/checkpoint.pt')]
            if len(candidates) != 1:
                raise ValueError('Selected generation must contain exactly one checkpoint')
            return _inside(out, candidates[0])
        return generation / 'checkpoint.pt'
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError(f'Modern durable checkpoint authentication failed:{checkpoint}: {exc}') from exc


def _load_resume_checkpoint(out, cfg):
    path = _checked_checkpoint(out, 'latest.pt')
    receipt = _json(path.parent / 'receipt.json')
    state = torch.load(path, weights_only=False, map_location=cfg['device'])
    if state['config'] != cfg or state['step'] != receipt['step'] or int(state['model']['_modern_completed_updates']) != state['step']:
        raise ValueError('Authenticated modern resume state config/step/dose differs')
    if state['best_step'] != (receipt['selected']['step'] if receipt['selected'] is not None else 0):
        raise ValueError('Authenticated modern resume selection differs')
    return state


def _manifest(out):
    """Completed-invocation evidence snapshot, not a gate on future recovery."""
    receipt, generation = _durable_receipt(out, 'latest.pt')
    names = ['resolved.json', 'initial.pt', 'initial_development.json', 'learning.jsonl', 'result.json',
             'attempts.jsonl', 'modern_updates.jsonl', 'modern_resources.jsonl', 'modern_native_events.jsonl']
    names.extend(name for name in ('latest.pt', 'final.pt') if (out / name).exists())
    if receipt['selected'] is not None:
        names.append(receipt['selected']['manifest'])
        names.extend(_selection_manifest(out, receipt['selected'])['artifacts'])
    names.extend(str(path.relative_to(out)) for path in sorted(out.glob('raw_step_*/*')) if path.is_file())
    names.append(str((generation / 'receipt.json').relative_to(out)))
    return {'schema': SCHEMA, 'publication_schema': 'phase2_modern_completed_attempt/2',
            'sources': _sources(), 'backend': BACKEND_IDENTITY, 'durable_schema': DURABLE_SCHEMA,
            'latest_durable_receipt': str((generation / 'receipt.json').relative_to(out)),
            'selected': receipt['selected'],
            'audit_scope': 'successful invocation snapshot; later attempted-work suffixes do not invalidate durable state',
            'artifacts': {name: digest(out / name) for name in dict.fromkeys(names) if (out / name).exists()}}


NativeTrainer, BACKEND_IDENTITY = _native_backend()


def run(config, resume=False, stop_after=None):
    cfg = preflight(config)
    end = cfg['steps'] if stop_after is None else stop_after
    if cfg['modern']['role'] == 'operational8' and end > 8:
        raise ValueError('Operational configs require explicit --stop-after<=8; fixed50k schedule remains unchanged')
    out = BASE / 'local/runs' / cfg['run_id']
    selection = None
    if resume:
        restored = _checked_checkpoint(out, 'latest.pt')
        selection = _json(restored.parent / 'receipt.json')['selected']
    launch = SCRATCH / 'launches' / f'{cfg["run_id"]}_{time.time_ns()}.json'
    save(launch, {'schema': SCHEMA, 'config_sha256': _json_sha(cfg), 'sources': _sources(), 'backend': BACKEND_IDENTITY,
                 'resume': resume, 'stop_after': stop_after, 'pid': os.getpid(), 'started_unix': time.time(),
                 'cpu_affinity': sorted(os.sched_getaffinity(0)),
                 'environment': {key: os.environ.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}})
    engine = UpdateAudit(cfg)
    engine.selection = selection
    before = register_optimizer_step_pre_hook(engine.before)
    after = register_optimizer_step_post_hook(engine.after)
    started = time.perf_counter()
    error, result = None, None
    try:
        with backend_context(engine):
            result = NativeTrainer['run'](cfg, resume=resume, stop_after=stop_after)
    except BaseException as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        before.remove(); after.remove()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        save(launch.with_name(launch.stem + '_returned.json'), {'status': 'failed' if error else 'returned',
            'error': error, 'launch': _file(launch), 'wall_seconds': time.perf_counter() - started,
            'cpu_user_seconds': usage.ru_utime, 'cpu_system_seconds': usage.ru_stime,
            'maxrss_kib': usage.ru_maxrss, 'optimizer_updates_this_attempt': engine.completed_in_attempt,
            'pending_update_if_failed': engine.pending})
    if result is not None:
        save(out / 'modern_checkpoint_manifest.json', _manifest(out))
    return {'native_result': result, 'run_directory': str(out), 'launch': _file(launch)}


def load_inference(run_directory, checkpoint='selected', device='cpu'):
    """Strictly authenticate NEW sources, FULL nested constructor, state and dose."""
    out = Path(run_directory).resolve(strict=True)
    path = _checked_checkpoint(out, checkpoint)
    resolved = _json(out / 'resolved.json')
    cfg = preflight(resolved['config'])
    torch.set_num_threads(cfg['modern']['execution']['threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if resolved['source_sha256'] != BACKEND_IDENTITY['base_source']['sha256'] or resolved['modern_backend'] != BACKEND_IDENTITY:
        raise ValueError('Original base and actually executed backend are distinct mandatory identities')
    for name, expected in resolved['consumed_sources'].items():
        if digest(Path(importlib.import_module(name).__file__)) != expected:
            raise ValueError(f'Consumed modern/backend source changed:{name}')
    if resolved['consumed_sources'].get('modern_train') != digest(MODULE) or 'modern_composer' not in resolved['consumed_sources']:
        raise ValueError('Explicit custom constructor/schedule/optimizer/precision source bindings required')
    state = torch.load(path, weights_only=False, map_location='cpu')
    receipt_path = (out / 'latest.pt').resolve().parent / 'receipt.json' if checkpoint == 'selected' else path.parent / 'receipt.json'
    receipt = _json(receipt_path)
    expected_step = receipt['selected']['step'] if checkpoint == 'selected' else receipt['step']
    if state['config'] != cfg or state['step'] != expected_step:
        raise ValueError('Checkpoint/full nested architecture config or authenticated step differs')
    with torch.random.fork_rng(devices=[]):
        model = ModernRetriever(cfg, 768)
    signature = model._modern_architecture_signature.clone()
    model.load_state_dict(state['model'], strict=True)
    if not torch.equal(signature, model._modern_architecture_signature) or int(model._modern_completed_updates) != state['step']:
        raise ValueError('Checkpoint architecture signature or actual update dose differs')
    model.eval().to(device)
    return model, cfg, {'checkpoint': _file(path), 'step': state['step'], 'resolved': _file(out / 'resolved.json'),
                        'architecture': cfg['modern']['architecture'], 'inference_precision': 'float32', 'device': device}


def evaluate_selected(run_directory, output, checkpoint='selected', device='cpu'):
    """Real native DEV indexing/evaluation, saving the one-vector FP32 index."""
    output = Path(output).resolve()
    if not output.is_relative_to(BASE.resolve()) or output.exists():
        raise ValueError('Use a new output directory beneath studies/phase2')
    model, cfg, identity = load_inference(run_directory, checkpoint, device)
    torch.set_num_threads(cfg['modern']['execution']['threads'])
    documents, features = FeatureStore(cfg['dev_documents']), FeatureStore(cfg['dev_query_features'])
    queries = read_queries(cfg['dev_queries'], cfg['dev_sources'], 'dev')
    catalog = train_native.metadata(cfg['dev_metadata'], documents)
    inference_cfg = cfg | {'device': device}
    with torch.autocast(torch.device(device).type, enabled=False):
        summary, archive = train_native.evaluate(model, documents, queries, features, catalog, inference_cfg)
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'development.json', summary)
    np.savez_compressed(output / 'development.npz', **archive)
    identifiers = archive['document_ids'].tolist()
    vectors = torch.empty((len(identifiers), 768), dtype=torch.float32, device='cpu')
    order = sorted(range(len(identifiers)), key=lambda i: len(documents.by_id[identifiers[i]]['leaves']))
    with torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
        for start in range(0, len(order), cfg['eval_microbatch']):
            indices = order[start:start + cfg['eval_microbatch']]
            batch = collate([documents.by_id[identifiers[index]] for index in indices], device)
            vectors[indices] = model(*batch).cpu()
    if vectors.dtype != torch.float32 or vectors.shape != (len(documents.rows), 768):
        raise RuntimeError('Expected one768D FP32 vector per native document')
    save_checkpoint(output / 'index.pt', {'document_ids': archive['document_ids'].tolist(), 'vectors': vectors,
                                         'query_projection': model.query.state_dict(), 'query_head_hidden': cfg['head_hidden']})
    save(output / 'manifest.json', {'schema': SCHEMA, 'model': identity, 'sources': _sources(),
        'documents': _file(Path(cfg['dev_documents']) / 'manifest.json'), 'queries': _file(cfg['dev_queries']),
        'dimension': 768, 'coordinate_bytes': vectors.numel() * vectors.element_size(),
        'bytes_per_document': 3072, 'query_independent_document_index': True,
        'artifacts': {name: digest(output / name) for name in ('development.json', 'development.npz', 'index.pt')}})
    return {'evaluation': _file(output / 'manifest.json'), 'summary': summary['query_macro']}


def _architecture(hidden=128, layers=2, heads=4, recursive=False, block='modern', position='rope', local_window=None):
    return {'hidden': hidden, 'arity': 4, 'recursive': recursive, 'layers': layers, 'heads': heads,
            'intermediate': 4 * hidden if block == 'standard' else 3 * hidden // 2,
            'position': position, 'block': block, 'local_window': local_window, 'global_every': 3,
            'rope_theta': 10000.0, 'global_rope_theta': 10000.0 if hidden == 128 else 160000.0,
            'gradient_checkpointing': True, 'zero_init_output': True}


def prepare():
    if PLAN.exists():
        raise FileExistsError('Preparation never overwrites source-bound configs/plan')
    existing = set(path.name for path in CONFIG_ROOT.iterdir()) if CONFIG_ROOT.exists() else set()
    if existing - {'stable_adamw_cpu_component.json', 'priority_queue_changes.json'}:
        raise FileExistsError('Unexpected preexisting modern config assets; preserve them')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Hide CUDA for preparation; no GPU job is authorized')
    torch.set_num_threads(1)
    authority_plan = BASE / 'native_total_compute_plan.json'
    plan = _json(authority_plan)
    authority_path = Path(next(item['config']['path'] for item in plan['invocations'] if item['condition'] == 'mixed_weighted_B'))
    base = _json(authority_path)
    subset = BASE / 'local/paired_augmentation_v1/observed_dev_subset'
    derivation = _file(subset / 'derivation.json')
    configurations = {
        'pooled': None,
        'standard_sinusoidal128x2_flat': _architecture(block='standard', position='sinusoidal'),
        'standard_rope128x2_flat': _architecture(block='standard'),
        'modern_rope128x2_flat': _architecture(),
        'modern_rope512x6_flat': _architecture(512, 6, 8, local_window=16),
        'modern_rope512x6_tree': _architecture(512, 6, 8, recursive=True, local_window=16),
        'modern_rope768x12_flat': _architecture(768, 12, 12, local_window=16),
        'modern_rope768x12_tree': _architecture(768, 12, 12, recursive=True, local_window=16),
    }
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    scientific, operational, counts = [], [], {}
    implementations = _sources()
    for condition, architecture in configurations.items():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            composer = build_composer(architecture, 768)
            count = sum(value.numel() for value in composer.parameters())
        counts[condition] = {'composer_parameters': count, 'query_head_parameters': 197504,
                             'document_head_parameters': 197504, 'total_parameters': count + 395008}
        del composer
        specs = [('scientific50000', 'full50k', architecture)]
        if condition in {'pooled', 'modern_rope128x2_flat'}:
            specs += [('operational8', suffix, architecture) for suffix in ('uninterrupted8', 'resume8')]
        if condition == 'modern_rope128x2_flat':
            specs += [('operational8', suffix, architecture | {'recursive': True}) for suffix in ('tree_uninterrupted8', 'tree_resume8')]
        for role, suffix, arch in specs:
            cfg = copy.deepcopy(base)
            cfg.update(kind='modern_pooled_v1' if arch is None else 'modern_composer_v1',
                       run_id=f'modern_composer_v3_{condition}_s17_{suffix}',
                       steps=50000, warmup=1000, eval_every=1000, device='cpu' if role == 'operational8' else 'cuda',
                       document_microbatch=8 if arch is None or arch['hidden'] == 128 else 2,
                       eval_microbatch=16 if arch is None or arch['hidden'] == 128 else 4,
                       hidden=128 if arch is None else arch['hidden'], arity=4, recursive=False if arch is None else arch['recursive'],
                       training_regime='modern direct retrieval; same mixed37841d/40706q and matched heads/pools; fixed50k WSD; exploratory seed17; no final access')
            if role == 'operational8':
                cfg.update(dev_documents=str(subset / 'documents'), dev_query_features=str(subset / 'queries'),
                           dev_queries=str(subset / 'dev.queries.jsonl'), dev_metadata=str(subset / 'dev.documents.jsonl'))
            cfg['modern'] = {'schema': SCHEMA, 'entrypoint': str(MODULE), 'role': role, 'architecture': copy.deepcopy(arch),
                'optimizer': copy.deepcopy(OPTIMIZER), 'schedule': copy.deepcopy(SCHEDULE), 'precision': copy.deepcopy(PRECISION),
                'execution': _execution(cfg['device'], 2 if role == 'operational8' else 4), 'backend': BACKEND_IDENTITY,
                'authority_plan': _file(authority_plan), 'authority_config': _file(authority_path),
                'operational_derivation': derivation if role == 'operational8' else None}
            cfg['modern']['pins'] = {'implementations': implementations,
                                    'inputs': {key: _file(path) for key, path in _input_paths(cfg).items()}}
            preflight(cfg)
            path = CONFIG_ROOT / f'{condition}_{suffix}.json'
            save(path, cfg)
            prefix = 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ' if role == 'operational8' else 'OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 '
            command = prefix + f'{sys.executable} {MODULE} train --config {path}'
            entry = {'condition': condition + ('_tree' if suffix.startswith('tree_') else ''), 'suffix': suffix,
                     'config': _file(path), 'run_id': cfg['run_id'], 'command': command}
            (operational if role == 'operational8' else scientific).append(entry)
    result = {'schema': SCHEMA, 'sources': implementations, 'backend': BACKEND_IDENTITY,
        'scientific_conditions': scientific, 'operational_conditions': operational, 'measured_parameter_counts': counts,
        'schedule': SCHEDULE, 'actual_update_lr_multipliers': {str(u): wsd_multiplier(u) for u in (1, 2, 1000, 1001, 45000, 45001, 49999, 50000)},
        'scientific_selection_updates': list(range(1000, 50001, 1000)), 'raw_checkpoints': list(RAW_STEPS),
        'operational_selection_updates': [8], 'durable_schema': DURABLE_SCHEMA,
        'durability': 'immutable source/config/resolved/checkpoint/step/optional-selection receipts; atomic latest pointer; previous generations and all attempted-work logs retained',
        'selection': 'full original native DEV200queries/200000documents; original ir_measures and exact score ties;50 equal opportunities',
        'data': {'training_documents': 37841, 'training_queries': 40706, 'unique_source_tokens': 179828600,
                 'unique_GTE_leaf_vectors': 373663, 'new_unique_data_from_repeated_updates': False},
        'precision': PRECISION, 'optimizer': OPTIMIZER,
        'comparisons': {'rope_only': 'standard_sinusoidal128x2_flat vs standard_rope128x2_flat; identical all-global blocks/shapes/masks theta10000',
                        'modern_bundle': 'modern_rope128x2_flat vs standard_rope128x2_flat; bias-free GeGLU/LN adaptation, not RoPE-only',
                        'capacity': '512x6/768x12 each flat/tree; fixed768D root and matched197504+197504 heads',
                        'local_attention': 'window16CHUNKS, global first/everythird/final; dense SDPA masks, no specialized window-kernel speed claim; short4way tree nodes effectively global'},
        'resource_policy': 'NO automatic GPU or long CPU launch; CPU2 accept only after PairedRobustnessTraining releases slot AND parent grants; GPU owned by healthy bg128 then wholebg137',
        'acceptance_command': f'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 {sys.executable} {MODULE} accept',
        'launch_status': 'HELD_NOT_LAUNCHED',
        'heavy_stage_commands': [{'condition': row['condition'], 'early10000': row['command'] + ' --stop-after 10000',
                                  'continue20000': row['command'] + ' --resume --stop-after 20000',
                                  'complete50000': row['command'] + ' --resume'} for row in scientific],
        'gpu_benchmark_commands': [f"OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 {sys.executable} {MODULE} benchmark --config {row['config']['file']} --updates 3 --output {SCRATCH / ('gpu_benchmark_' + row['condition'] + '.json')}" for row in scientific if row['condition'] != 'pooled'],
        'boundaries': ['cached frozen GTE features and native frozen query encodings; no query encoder training',
                       'one query-independent normalized768D root/document;3072FP32 coordinate bytes',
                       'not ordinary tokenLM or full text model trained from scratch',
                       'no future/teacher/tokenMLM modes or StableAdamW alias implemented',
                       'operational observedDEV subset is not full-population scientific evidence',
                       'all old producer modules/configs/results remain immutable; old generic loader must reject new kinds']}
    save(PLAN, result)
    return {'plan': _file(PLAN), 'counts': counts, 'launch_status': 'HELD_NOT_LAUNCHED'}


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def _canonical_rows(path, end):
    """Last actual row per update, requiring a complete canonical1..end stream."""
    last = {}
    for row in _rows(path):
        step = row['step']
        if type(step) is not int or not 1 <= step <= end:
            raise AssertionError(f'{path}: actual row has an out-of-range update:{step}')
        last[step] = row
    if set(last) != set(range(1, end + 1)):
        raise AssertionError(f'{path}: incomplete canonical update stream; observed{sorted(last)}, expected1..{end}')
    return [last[step] for step in range(1, end + 1)]


def _compare(left, right, prefix='state'):
    maxima = []
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.dtype != right.dtype or left.shape != right.shape:
            raise AssertionError(f'{prefix}: tensor interface differs')
        delta = float((left.double() - right.double()).abs().max()) if left.numel() else 0.0
        if not torch.equal(left, right):
            raise AssertionError(f'{prefix}: tensor differs max_abs={delta}')
        maxima.append(delta)
    elif isinstance(left, np.ndarray):
        if not isinstance(right, np.ndarray) or left.dtype != right.dtype or left.shape != right.shape or not np.array_equal(left, right):
            raise AssertionError(f'{prefix}: array differs')
        maxima.append(0.0)
    elif isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise AssertionError(f'{prefix}: dictionary axes differ')
        for key in left:
            maxima.extend(_compare(left[key], right[key], f'{prefix}/{key}'))
    elif isinstance(left, (list, tuple)):
        if type(left) is not type(right) or len(left) != len(right):
            raise AssertionError(f'{prefix}: sequence interface differs')
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            maxima.extend(_compare(a, b, f'{prefix}/{index}'))
    elif left != right:
        raise AssertionError(f'{prefix}: value differs')
    return maxima


def _cli(path, suffix, extra):
    logs = SCRATCH / 'acceptance_cli' / _json(path)['run_id']
    logs.mkdir(parents=True, exist_ok=True)
    logfile = logs / f'{Path(path).stem}_{suffix}.log'
    timing = logs / f'{Path(path).stem}_{suffix}.time.txt'
    argv = ['/usr/bin/time', '-v', '-o', str(timing), sys.executable, str(MODULE), 'train', '--config', str(path), *extra]
    save(logs / f'{Path(path).stem}_{suffix}_launch.json', {'argv': argv, 'config': _file(path), 'sources': _sources(),
        'cpu_affinity': sorted(os.sched_getaffinity(0)), 'started_unix': time.time(), 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES')})
    with logfile.open('x') as handle:
        result = subprocess.run(argv, stdout=handle, stderr=subprocess.STDOUT, check=False, env=os.environ.copy())
    evidence = {'argv': argv, 'returncode': result.returncode, 'log': _file(logfile), 'resources': _file(timing)}
    save(logs / f'{Path(path).stem}_{suffix}_return.json', evidence)
    if result.returncode:
        raise RuntimeError(f'Actual CLI returned{result.returncode}; retained{logfile}')
    return evidence


def _reconstruction_evidence(out):
    torch.set_num_threads(2)
    model, cfg, identity = load_inference(out)
    state = torch.load(identity['checkpoint']['file'], weights_only=False, map_location='cpu')
    with torch.random.fork_rng(devices=[]):
        direct = ModernRetriever(cfg, 768)
    direct.load_state_dict(state['model'], strict=True)
    direct.eval()
    store, query_store = FeatureStore(cfg['dev_documents']), FeatureStore(cfg['dev_query_features'])
    queries = read_queries(cfg['dev_queries'], cfg['dev_sources'], 'dev')
    catalog = train_native.metadata(cfg['dev_metadata'], store)
    with torch.no_grad():
        batch = collate(store.rows[:8], 'cpu')
        own_roots, direct_roots = model(*batch), direct(*batch)
    _compare(own_roots, direct_roots, 'selected_reconstructed_roots')
    summary, archive = train_native.evaluate(model, store, queries, query_store, catalog, cfg)
    generation = Path(identity['checkpoint']['file']).parent
    recorded = _json(generation / 'development.json')
    _compare(summary['query_macro'], recorded['query_macro'], 'selected_reconstructed_native_metrics')
    saved_archive = np.load(generation / 'development.npz', allow_pickle=False)
    for key in archive:
        _compare(archive[key], saved_archive[key], 'selected_reconstructed_native_' + key)
    exact_tie_pairs = 0
    for start, end in zip(archive['rank_offsets'][:-1], archive['rank_offsets'][1:], strict=True):
        scores = archive['rank_scores'][start:end]
        ids = archive['document_ids'][archive['rank_indices'][start:end]]
        for index in np.flatnonzero(scores[:-1] == scores[1:]):
            if ids[index] < ids[index + 1]:
                raise AssertionError('An actual exact float32 tie violated native descending-document-ID order')
            exact_tie_pairs += 1
    rejections = {}
    damaged = SCRATCH / 'failure_boundaries' / out.name
    shutil.copytree(out, damaged, symlinks=True)
    relative_checkpoint = Path(identity['checkpoint']['file']).relative_to(out)
    with (damaged / relative_checkpoint).open('ab') as handle:
        handle.write(b'actual-corrupted-checkpoint-boundary')
    try:
        load_inference(damaged)
    except ValueError as exc:
        rejections['actual_corrupted_checkpoint'] = {'type': type(exc).__name__, 'message': str(exc),
                                                    'retained_copy': str(damaged)}
    else:
        raise AssertionError('Own loader silently accepted actual changed checkpoint bytes')
    try:
        train_native.NativeRetriever(cfg, 768)
    except (ValueError, KeyError, RuntimeError) as exc:
        rejections['ordinary_native_constructor'] = {'type': type(exc).__name__, 'message': str(exc)}
    else:
        raise AssertionError('Old native constructor silently accepted modern kind')
    wrong = copy.deepcopy(cfg)
    wrong['kind'] = 'transformer' if cfg['modern']['architecture'] is not None else 'weighted'
    try:
        train_native.NativeRetriever(wrong, 768).load_state_dict(state['model'], strict=True)
    except RuntimeError as exc:
        rejections['old_two_layer_or_pooled_forced_constructor'] = {'type': type(exc).__name__, 'message': str(exc)}
    else:
        raise AssertionError('Old forced constructor silently accepted modern state')
    altered = copy.deepcopy(cfg)
    if altered['modern']['architecture'] is None:
        altered['modern']['precision']['composer_training'] = 'float32'
    else:
        altered['modern']['architecture']['layers'] += 1
    try:
        preflight(altered)
    except ValueError as exc:
        rejections['altered_nested_architecture_or_precision'] = {'type': type(exc).__name__, 'message': str(exc)}
    else:
        # A structurally valid architecture still MUST fail strict state load.
        try:
            ModernRetriever(altered, 768).load_state_dict(state['model'], strict=True)
        except RuntimeError as exc:
            rejections['altered_nested_architecture_or_precision'] = {'type': type(exc).__name__, 'message': str(exc)}
        else:
            raise AssertionError('Changed nested architecture silently reconstructed')
    return {'identity': identity, 'selected_root_max_abs_difference': 0.0,
            'selected_native_ids_scores_ranks_metrics_exact': True, 'evaluation_dtype': 'float32',
            'actual_adjacent_exact_score_tie_pairs': exact_tie_pairs, 'tie_policy': summary['tie_policy'],
            'one_vector_coordinate_bytes_per_document': 3072, 'strict_failure_boundaries': rejections}


def accept():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU2 recovery requires CUDA hidden')
    if ACCEPTANCE.exists():
        raise FileExistsError('Acceptance never overwrites retained proof')
    torch.set_num_threads(2)
    plan = _json(PLAN)
    groups = {}
    for item in plan['operational_conditions']:
        groups.setdefault(item['condition'], {})['resume' if item['suffix'].endswith('resume8') and not item['suffix'].endswith('uninterrupted8') else 'uninterrupted'] = item
    report = {'schema': SCHEMA, 'status': 'running', 'sources': _sources(), 'backend': BACKEND_IDENTITY,
        'plan': _file(PLAN), 'conditions': {}, 'cli': [],
        'scope': 'REAL full admitted mixed37841d/40706q train batch32/min128, authenticated observedDEV subset; CPU2 BF16 composer, FP32 masters/heads/root/loss/eval',
        'fixed_schedule_unchanged': SCHEDULE, 'tolerance': 'EXACT zero relaxation',
        'audit_row_policy': 'last actual row per step; exact complete1..8 required; raw duplicate/failed rows remain attempted work',
        'durable_schema': DURABLE_SCHEMA, 'operational_selection_updates': [8],
        'gpu_evidence': 'NOT_RUN; exclusive lease remains bg128 then wholebg137',
        'scientific_launch_status': 'HELD_NOT_LAUNCHED'}
    try:
        baseline_stream = None
        for condition, items in groups.items():
            full, resumed = Path(items['uninterrupted']['config']['file']), Path(items['resume']['config']['file'])
            report['cli'].append(_cli(full, 'u8', ['--stop-after', '8']))
            report['cli'].append(_cli(resumed, 'stop3', ['--stop-after', '3']))
            report['cli'].append(_cli(resumed, 'resume8', ['--resume', '--stop-after', '8']))
            outs = {name: BASE / 'local/runs' / _json(item['config']['file'])['run_id'] for name, item in items.items()}
            states = {name: torch.load(_checked_checkpoint(out, 'latest.pt'), weights_only=False, map_location='cpu') for name, out in outs.items()}
            left, right = states['uninterrupted'], states['resume']
            axes = ('model', 'optimizer', 'scheduler', 'torch_rng', 'cuda_rng', 'python_rng', 'numpy_rng', 'sampler',
                    'seen_documents', 'seen_queries', 'seen_edges', 'best', 'best_step', 'step')
            maxima = {key: max(_compare(left[key], right[key], key), default=0.0) for key in axes}
            ignored = {'attempt_id', 'attempt_seconds', 'elapsed'}
            learn = {name: [{k: v for k, v in row.items() if k not in ignored} for row in _canonical_rows(out / 'learning.jsonl', 8)] for name, out in outs.items()}
            _compare(learn['uninterrupted'], learn['resume'], 'actual_learning_ids_losses_clip_and_dose')
            audits = {name: _canonical_rows(out / 'modern_updates.jsonl', 8) for name, out in outs.items()}
            _compare(audits['uninterrupted'], audits['resume'], 'actual_masks_gradients_parameters_precision_dose')
            stream = [{key: row[key] for key in ('query_ids', 'document_ids', 'effective_assumed_negatives_per_query',
                        'document_token_presentations', 'leaf_presentations')} | {
                        'positive_mask': audit['positive_mask'], 'allowed_mask': audit['allowed_mask']} for row, audit in zip(learn['uninterrupted'], audits['uninterrupted'], strict=True)]
            if baseline_stream is None:
                baseline_stream = stream
            else:
                _compare(baseline_stream, stream, 'matched_architecture_candidate_query_masks_stream')
            gradients = {name: max(row['parameter_gradient_norms_after_native_clip'][name] for row in audits['uninterrupted'][1:])
                         for name in audits['uninterrupted'][0]['parameter_gradient_norms_after_native_clip']}
            changes = {name: max(row['parameter_max_abs_changes_this_update'][name] for row in audits['uninterrupted'][1:]) for name in gradients}
            if any(not math.isfinite(value) or value <= 0 for value in (*gradients.values(), *changes.values())):
                raise AssertionError('Every intended parameter tensor must become active after zero-residual warmup')
            cfg = _json(full)
            if cfg['modern']['architecture'] is not None and any(row['composer_linear_output_dtype'] != 'torch.bfloat16' for row in audits['uninterrupted']):
                raise AssertionError('Actual neural projection did not execute in BF16')
            actual_lrs = [row['actual_update_lr'] for row in audits['uninterrupted']]
            expected_lrs = [cfg['lr'] * wsd_multiplier(u) for u in range(1, 9)]
            _compare(actual_lrs, expected_lrs, 'real_one_based_warmup_LR')
            if int(left['model']['_modern_completed_updates']) != 8 or left['scheduler']['last_epoch'] != 8:
                raise AssertionError('Actual update dose and scheduler endpoint must equal8 while full schedule remains50k')
            report['conditions'][condition] = {'status': 'passed', 'checkpoint_max_abs_by_axis': maxima,
                'all_model_optimizer_scheduler_RNG_sampler_exposure_axes_exact': True,
                'actual_query_candidate_masks_ids_and_dose_exact': True,
                'all_architecture_arms_match_pooled_query_candidate_mask_stream': True,
                'per_tensor_max_gradient_norm_after_zero_residual_warmup': gradients,
                'per_tensor_max_parameter_change_after_zero_residual_warmup': changes,
                'all_intended_parameter_tensors_active': True, 'frozen_cache_gradients': 0,
                'actual_update_lrs_1_to_8': actual_lrs, 'full_schedule_updates': 50000,
                'optimizer_class': audits['uninterrupted'][0]['optimizer_class'], 'grad_scaler': None,
                'document_presentations': sum(len(row['document_ids']) for row in learn['uninterrupted']),
                'leaf_presentations': sum(row['leaf_presentations'] for row in learn['uninterrupted']),
                'source_token_presentations': sum(row['document_token_presentations'] for row in learn['uninterrupted']),
                'observed_unique_documents': len(left['seen_documents']), 'observed_unique_queries': len(left['seen_queries']),
                'endpoints': {name: _file(out / 'latest.pt') for name, out in outs.items()},
                'reconstruction': _reconstruction_evidence(outs['uninterrupted'])}
        report['status'] = 'passed'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
        save(ACCEPTANCE, report)
        raise
    save(ACCEPTANCE, report)
    return {'acceptance': _file(ACCEPTANCE), 'status': report['status'], 'gpu_and_long_training': 'NOT_LAUNCHED'}


def benchmark(config, output, updates=3):
    """Actual CUDA timings on the authenticated CPU-proof query/candidate masks.

    This is not a new training condition or DEV result.  It intentionally reuses
    the measured first real native sampled pool so all capacities see the same
    genuine cached documents, qrels, IDs and original masks.
    """
    cfg = preflight(config)
    if cfg['modern']['role'] != 'scientific50000' or cfg['device'] != 'cuda' or not 1 <= updates <= 8:
        raise ValueError('Benchmark needs a queued scientific CUDA config and1..8 actual updates')
    output = Path(output).resolve()
    if not output.is_relative_to(SCRATCH.resolve()) or output.exists():
        raise ValueError('Use a new benchmark output beneath modern operational scratch')
    proof = _json(ACCEPTANCE)
    if proof['status'] != 'passed' or proof['sources'] != _sources():
        raise ValueError('Actual authenticated CPU recovery is a prerequisite to CUDA timing')
    baseline = next(row for row in _json(PLAN)['operational_conditions'] if row['condition'] == 'pooled' and row['suffix'] == 'uninterrupted8')
    proof_out = BASE / 'local/runs' / baseline['run_id']
    _checked_checkpoint(proof_out, 'latest.pt')
    learning = _rows(proof_out / 'learning.jsonl')[0]
    audit = _rows(proof_out / 'modern_updates.jsonl')[0]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Actual CUDA BF16 hardware is required; no CPU or FP32 fallback')
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    train, queries = FeatureStore(cfg['train_documents']), FeatureStore(cfg['train_query_features'])
    identifiers, query_ids = learning['document_ids'], learning['query_ids']
    native_queries = torch.stack([queries.query(identifier) for identifier in query_ids]).to('cuda')
    positive = torch.tensor(audit['positive_mask'], dtype=torch.bool, device='cuda')
    allowed = torch.tensor(audit['allowed_mask'], dtype=torch.bool, device='cuda')
    model = ModernRetriever(cfg, 768).to('cuda').train()
    parameters = list(model.parameters())
    optimizer = make_optimizer(parameters, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_schedule(cfg))
    torch.cuda.reset_peak_memory_stats()
    records = []
    for step in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); start = time.perf_counter()
        roots = train_native.roots_for_pool(model, train, identifiers, 'cuda', cfg['document_microbatch'])
        projected = model.query(native_queries)
        loss = train_native.loss_for_pool(projected, roots, positive, allowed, cfg['temperature'])
        torch.cuda.synchronize(); forward_end = time.perf_counter()
        loss.backward()
        norm = float(nn.utils.clip_grad_norm_(parameters, cfg['clip'], error_if_nonfinite=True))
        torch.cuda.synchronize(); backward_end = time.perf_counter()
        optimizer.step(); scheduler.step()
        torch.cuda.synchronize(); finish = time.perf_counter()
        records.append({'step': step, 'loss': float(loss.detach()), 'gradient_norm': norm,
            'forward_loss_seconds': forward_end - start, 'backward_clip_seconds': backward_end - forward_end,
            'optimizer_scheduler_seconds': finish - backward_end, 'total_update_seconds': finish - start,
            'root_dtype': str(roots.dtype), 'root_norm_minmax': [float(roots.norm(dim=1).min()), float(roots.norm(dim=1).max())],
            'composer_linear_output_dtype': model._last_neural_dtype,
            'all_masterweights_fp32': all(p.dtype == torch.float32 for p in parameters),
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_gpu_reserved_bytes': torch.cuda.max_memory_reserved()})
    evidence = {'schema': SCHEMA, 'kind': 'actual CUDA BF16 native-retrieval microbenchmark; NOT scientific training or DEV quality',
        'sources': _sources(), 'config_sha256': _json_sha(cfg), 'architecture': cfg['modern']['architecture'],
        'optimizer': OPTIMIZER, 'precision': PRECISION, 'schedule': SCHEDULE, 'grad_scaler': None,
        'cpu_recovery_proof': _file(ACCEPTANCE), 'sample_learning': _file(proof_out / 'learning.jsonl'),
        'sample_masks': _file(proof_out / 'modern_updates.jsonl'), 'document_ids': identifiers, 'query_ids': query_ids,
        'positive_mask': audit['positive_mask'], 'allowed_mask': audit['allowed_mask'],
        'query_independent_roots': True, 'candidate_count': len(identifiers), 'query_count': len(query_ids),
        'composer_parameters': sum(p.numel() for p in model.composer.parameters()),
        'total_parameters': sum(p.numel() for p in parameters), 'device_name': torch.cuda.get_device_name(),
        'runtime': {'torch': str(torch.__version__), 'cuda': torch.version.cuda}, 'updates': records,
        'claim_boundaries': 'first update includes lazy allocator/optimizer setup; report separately; no FA2 window-kernel, FLOP, long-run throughput or GPU recovery claim'}
    save(output, evidence)
    return {'benchmark': _file(output), 'updates': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    sub.add_parser('accept')
    train = sub.add_parser('train')
    train.add_argument('--config', required=True)
    train.add_argument('--resume', action='store_true')
    train.add_argument('--stop-after', type=int)
    reconstruct = sub.add_parser('reconstruct')
    reconstruct.add_argument('--run', required=True)
    reconstruct.add_argument('--checkpoint', default='selected')
    evaluation = sub.add_parser('evaluate')
    evaluation.add_argument('--run', required=True)
    evaluation.add_argument('--output', required=True)
    evaluation.add_argument('--checkpoint', default='selected')
    evaluation.add_argument('--device', default='cpu')
    bench = sub.add_parser('benchmark')
    bench.add_argument('--config', required=True)
    bench.add_argument('--output', required=True)
    bench.add_argument('--updates', type=int, default=3)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare()
    elif args.command == 'accept':
        result = accept()
    elif args.command == 'train':
        result = run(_json(args.config), args.resume, args.stop_after)
    elif args.command == 'reconstruct':
        _, cfg, identity = load_inference(args.run, args.checkpoint)
        result = {'identity': identity, 'architecture': cfg['modern']['architecture']}
    elif args.command == 'evaluate':
        result = evaluate_selected(args.run, args.output, args.checkpoint, args.device)
    else:
        result = benchmark(_json(args.config), args.output, args.updates)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
