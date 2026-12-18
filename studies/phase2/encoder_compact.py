"""Explicit lossless compact-checkpoint lineage for unchanged base/large science.

bind_config only prepares a source/input/artifact-pinned declaration. train needs
an independent execution grant. Original producers and their completed outputs
remain immutable. Counted AST substitutions change ONLY checkpoint publication,
source extension, bounded output IO and the fresh output namespace. Loss,
selection grid, sampler/admission, model axes, precision, optimizer and all RNG
recovery remain the original implementation. Native consumers are implemented
in encoder_compact_native; they expand complete exact model states before the
original strict validators. No full-state-format compatibility path exists.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
ROOT = BASE.parent.parent
CONFIG_ROOT = BASE / 'local/campaign_configs/encoder_checkpoint_storage_v1'
OUTPUT_ROOT = BASE / 'local/encoder_compact_v1'
FORMAT = 'phase2-encoder-compact-lineage-v1'
BASE_PINS = {
    'adapt_encoder': '3446e704be2fbffd8f07182e1af35cc088fc83ea1b035bfb55e0d5a7975383d6',
    'encoding': '291dd01c5668bfcef28ea080ea46e683b2eb4789d0ca794d793cab6551d47a72',
    'adapted_native_dev': '28bc134e4c15af51e064a99d37d47e49f7e891a137004bee27afed95f5d798d2',
}
SOURCE_PATHS = {
    **{name: BASE / f'{name}.py' for name in (*BASE_PINS, 'large_encoder', 'native', 'retrieval')},
    **{f'onevector.{name}': ROOT / 'src/onevector' / f'{name}.py'
       for name in ('models', 'artifacts', 'evaluate')},
    'encoder_compact': MODULE,
    'encoder_checkpoint_storage': BASE / 'encoder_checkpoint_storage.py',
    'encoder_compact_native': BASE / 'encoder_compact_native.py',
}
REQUIRED_ASSETS = ('config.json', 'model.safetensors', 'special_tokens_map.json',
                   'tokenizer.json', 'tokenizer_config.json', 'vocab.txt')
RETENTION_POLICY = {
    'schema': 'compact-owned-committed-retention-v2',
    'keep': ['latest_compact_recovery', 'current_selected_compact_inference'],
    'publication_order': 'durable generation files/ancestry -> durable latest -> durable convenience selection -> durable ownership commit -> retire',
    'retirement': 'only exact-pinned previously owned committed neural files; durable intent -> unlink -> directory fsync -> durable done',
    'durability': 'file fsync before atomic replace; directory/ancestry fsync before predecessor retirement',
    'uncommitted_orphans': 'preserve; never infer ownership or delete arbitrary files',
    'scientific_metadata_predictions_and_history': 'preserve all; retired tensor artifacts remain identified by receipts',
}
_DECLARATION_KEYS = {'format', 'role', 'backend', 'authority', 'effective_config',
                     'implementation_sha256', 'pretrained', 'retention_policy', 'training_backend',
                     'execution_shape_overrides'}
_EXECUTION_SHAPES = frozenset({'leaf_microbatch_size', 'query_microbatch_size',
                               'dev_document_batch_size', 'threads'})
_PARENT_CPU_SHA = '0167ee166161b4c35b886ba4aeb64342fc2d0e0a527fd080184cd23f9a069137'


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def pin(path):
    path = Path(path).resolve(strict=True)
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _read_pin(binding):
    if type(binding) is not dict or set(binding) != {'path', 'sha256', 'bytes'}:
        raise ValueError('An exact path/SHA-256/byte pin is required')
    _guard_paths((binding['path'],))
    if pin(binding['path']) != binding:
        raise ValueError('Pinned metadata changed')
    return json.loads(Path(binding['path']).read_text())


def _original_module(name):
    for directory in (ROOT / 'src', BASE):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    module = importlib.import_module(name)
    if name in SOURCE_PATHS and Path(module.__file__).resolve() != SOURCE_PATHS[name]:
        raise ValueError(f'Imported dependency is not the exact bound source: {name}')
    return module


def _guard_paths(paths, *, forbidden=()):
    # The existing guard performs name/inode inventory before reading manifests.
    _original_module('large_encoder')._guard_paths(paths, forbidden=forbidden)


def _artifact_paths(config):
    paths = _original_module('large_encoder')._artifact_paths(config)
    if isinstance(config, dict):
        for key in ('authority',):
            entry = config.get(key)
            if isinstance(entry, dict) and 'path' in entry:
                paths.append(entry['path'])
        effective = config.get('effective_config')
        if isinstance(effective, dict):
            paths.extend(_original_module('large_encoder')._artifact_paths(effective))
    return paths


def _implementation_pins():
    for name, expected in BASE_PINS.items():
        if sha(SOURCE_PATHS[name]) != expected:
            raise ValueError(f'Immutable producer source changed: {name}')
    return {name: sha(path) for name, path in SOURCE_PATHS.items()}


def _base_resolve(config):
    source = ast.parse(SOURCE_PATHS['adapt_encoder'].read_text())
    namespace = {'json': json, 'math': math, 're': re, 'Path': Path}
    for node in source.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {'DEFAULTS', 'SOURCES', 'REQUIRED', 'CONTROLS'}:
                value = node.value
                namespace[node.targets[0].id] = frozenset(ast.literal_eval(value.args[0])) if isinstance(value, ast.Call) else ast.literal_eval(value)
    nodes = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'resolve_config']
    if len(nodes) != 1:
        raise ValueError('Original configuration validator shape changed')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE_PATHS['adapt_encoder']), 'exec'), namespace)
    return namespace['resolve_config'](config)


def _science_resolve(config, backend, *, metadata_only=False):
    if backend == 'base':
        return _base_resolve(config)
    large = _original_module('large_encoder')
    if not metadata_only:
        return large.resolve_config(config)
    extension = config.get('large_encoder')
    if not isinstance(extension, dict):
        raise ValueError('Explicit pinned large declaration required for inference')
    expected_keys = {'schema', 'entrypoint', 'role', 'interface', 'model_cache', 'model_metadata',
                     'backend', 'implementation_sha256', 'authority', 'inputs', 'source_manifests'}
    if (set(extension) != expected_keys or extension['schema'] != large.SCHEMA
            or extension['entrypoint'] != str(large.MODULE)
            or extension['role'] not in {'scientific', 'constructed_operational'}
            or extension['interface'] != large.INTERFACE
            or extension['model_metadata'] != large._pin(large.SOURCE_MANIFEST)
            or extension['backend'] != large.backend_identity()
            or extension['implementation_sha256'] != large._implementation_pins()
            or extension['authority'] != large._pin(extension['authority']['path'])
            or extension['model_cache'] != str(large._path(extension['model_cache'], exists=False))):
        raise ValueError('Large inference source/interface/authority metadata changed')
    cfg, resume, endpoint = large._raw_resolve({key: value for key, value in config.items() if key != 'large_encoder'})
    if (cfg['kind'] not in {'weighted', 'transformer'} or cfg['query_length_policy'] != 'full_native_blocks'
            or (extension['role'] == 'constructed_operational' and (cfg['device'] != 'cpu' or cfg['precision'] != 'fp32'))
            or set(extension['inputs']) != set(large.INPUTS)
            or any(extension['inputs'][key].get('path') != cfg[key] for key in large.INPUTS)
            or set(extension['source_manifests']) != set(cfg['source_manifests']) | (
                {cfg['dev_native_manifest']} if cfg['dev_native_manifest'] else set())):
        raise ValueError('Large published inference configuration/input metadata differs')
    # Payload pins were authenticated at production and are inside externally
    # pinned resolved.json. Text inference intentionally does not open raw data.
    cfg['large_encoder'] = copy.deepcopy(extension)
    return cfg, resume, endpoint


def _authority(binding, *, metadata_only=False):
    raw = _read_pin(binding)
    raw = raw.get('config', raw)
    backend = 'large' if isinstance(raw, dict) and 'large_encoder' in raw else 'base'
    _guard_paths(_artifact_paths(raw))
    cfg, resume, endpoint = _science_resolve(raw, backend, metadata_only=metadata_only)
    if resume or endpoint != cfg['steps']:
        raise ValueError('Bind a complete immutable schedule; interruption is an invocation control')
    return cfg, backend


def _pretrained(cfg, backend):
    if backend == 'base':
        binding_path = BASE / 'local/campaign_configs/untrained_native_dev_v3_visible_runtime/mldr_en.bound.json'
        _guard_paths((binding_path,))
        if sha(binding_path) != 'bb212bf4a917afcb0b098f3e22aca1941a9e8f675338e708480d585c6bdeed69':
            raise ValueError('Existing exact base model-artifact authority changed')
        expected = json.loads(binding_path.read_text())['reference']['model_snapshot']
        snapshot = Path(expected['path'])
        files = {}
        for name in REQUIRED_ASSETS:
            actual = pin(snapshot / name)
            if any(actual[key] != expected['files'][name][key] for key in ('sha256', 'bytes')):
                raise ValueError(f'Pinned local base artifact changed: {name}')
            files[name] = actual
        return {'model_id': 'intfloat/e5-base-v2', 'revision': snapshot.name,
                'snapshot_path': str(snapshot), 'files': files}
    large = _original_module('large_encoder')
    status = large.asset_status(cfg['large_encoder']['model_cache'], authenticate=True)
    if not status['ready']:
        raise ValueError('Exact local large-model artifacts are unavailable; no downloads or fallback')
    files = {Path(row['file']).name: pin(row['file']) for row in status['assets']}
    return {'model_id': status['model_id'], 'revision': status['revision'],
            'snapshot_path': str(Path(status['assets'][0]['file']).parent), 'files': files}


def _verify_pretrained(declaration):
    current = _pretrained(declaration['effective_config'], declaration['backend'])
    if current != declaration['pretrained']:
        raise ValueError('Pristine native artifact identity changed')
    if declaration['backend'] == 'base':
        # The original constructor uses the default Hub cache. Authenticate the
        # exact resolved local assets rather than assuming HF_HOME/cache aliases.
        from huggingface_hub import try_to_load_from_cache
        for name, binding in current['files'].items():
            loaded = try_to_load_from_cache(current['model_id'], name, revision=current['revision'])
            if not isinstance(loaded, str) or Path(loaded).resolve() != Path(binding['path']).resolve():
                raise ValueError('Original native constructor would use a different local cache artifact')


def _ast_sha(tree):
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _training_tree(backend):
    if backend == 'base':
        original = ast.parse(SOURCE_PATHS['adapt_encoder'].read_text())
        nodes = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == 'run']
        if len(nodes) != 1:
            raise ValueError('Original run function shape changed')
        tree = ast.Module(body=[copy.deepcopy(nodes[0])], type_ignores=[])
        upstream = {'source_sha256': BASE_PINS['adapt_encoder'], 'backend': 'base'}
        original_out = "out = BASE / 'local/adapt_encoder' / cfg['run_id']"
    elif backend == 'large':
        trainer = _original_module('large_encoder')._backend_trees()[1]
        tree, upstream = copy.deepcopy(trainer[0]), trainer[1]
        original_out = "out = OUTPUT_ROOT / 'runs' / cfg['run_id']"
    else:
        raise ValueError('Only exact base/large producer backends are supported')
    original_sha = _ast_sha(tree)
    specifications = [
        (original_out, "out = OUTPUT_ROOT / 'runs' / cfg['run_id']", 'stmt', 1),
        ("previous = json.loads((out / 'resolved.json').read_text()) if resume else None",
         'previous = _previous(out, cfg, resume)', 'stmt', 1),
        ("restored = torch.load(checkpoint_path, map_location='cpu', weights_only=False)",
         'restored = _load_recovery(checkpoint_path, previous)', 'stmt', 1),
        ('named, groups = _parameter_groups(model, cfg)',
         'named, groups = _parameter_groups(model, cfg)\ncontext = _context(model, named, cfg, out)', 'stmt', 1),
        ("model.load_state_dict(restored['model'], strict=True)",
         "restored = _expand_restored(restored, model.state_dict(), context)\nmodel.load_state_dict(restored['model'], strict=True)", 'stmt', 1),
        ("save_checkpoint(generation / 'checkpoint.pt', state(step))",
         '_store_generation(generation, state(step), context, improved)', 'stmt', 1),
        ("artifacts = {str(path.relative_to(out)): digest(path) for path in generation.iterdir() if path.is_file()}",
         "artifacts = {str(path.relative_to(out)): digest(path) for path in generation.iterdir() if path.is_file() and path.name != 'recovery.pt'}", 'stmt', 1),
        ("str((generation / 'checkpoint.pt').relative_to(out))",
         "str((generation / 'recovery.pt').relative_to(out))", 'expr', 1),
        ("digest(generation / 'checkpoint.pt')", "digest(generation / 'recovery.pt')", 'expr', 1),
        ("work('checkpoint_committed', step=step, checkpoint=latest['checkpoint'], checkpoint_sha256=latest['checkpoint_sha256'])",
         "_finish_commit(out, latest, selected, context)\nwork('checkpoint_committed', step=step, checkpoint=latest['checkpoint'], checkpoint_sha256=latest['checkpoint_sha256'])", 'stmt', 1),
    ]
    rules = []
    for before, after, kind, count in specifications:
        expected = ast.parse(before, mode='eval').body if kind == 'expr' else ast.parse(before).body[0]
        replacement = ast.parse(after, mode='eval').body if kind == 'expr' else ast.parse(after).body
        rules.append((_ast_sha(expected), replacement, count))
    counts = [0] * len(rules)
    binding_count = 0

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            for index, (expected, replacement, _) in enumerate(rules):
                if _ast_sha(node) == expected:
                    counts[index] += 1
                    return copy.deepcopy(replacement)
            return super().visit(node)

        def visit_Assign(self, node):
            nonlocal binding_count
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'bindings':
                if not isinstance(node.value, ast.Dict):
                    raise ValueError('Original resolved bindings declaration changed')
                binding_count += 1
                return [node, ast.parse('bindings = _bindings(bindings, context)').body[0]]
            return self.generic_visit(node)

    tree = Adapter().visit(tree)
    if counts != [rule[2] for rule in rules] or binding_count != 1:
        raise ValueError(f'Unreviewed compact training AST shape: {counts}; bindings={binding_count}')
    ast.fix_missing_locations(tree)
    identity = {'upstream': upstream, 'original_ast_sha256': original_sha,
                'executed_ast_sha256': _ast_sha(tree), 'counted_replacements': [
                    {'before': before, 'after': after, 'kind': kind, 'count': count}
                    for before, after, kind, count in specifications],
                'resolved_extension_insertions': binding_count,
                'unchanged': ['all admission/sampler/masks', 'model/forward/loss', 'optimizer/scheduler',
                              'all RNG restoration/state', 'selection grid/comparisons', 'learning/work records']}
    return tree, identity


def bind_config(authority_path, *, run_id, role, execution_shape_overrides=None):
    """Prepare a fresh lineage; optional execution shapes are explicit kernel/cost diffs."""
    _guard_paths((authority_path,))
    authority = pin(authority_path)
    original, backend = _authority(authority)
    if role not in {'scientific', 'operational'}:
        raise ValueError('Explicit scientific/operational role required')
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('Fresh nontraversing run ID required')
    cfg = copy.deepcopy(original)
    cfg['run_id'] = run_id
    overrides = {} if execution_shape_overrides is None else execution_shape_overrides
    if (type(overrides) is not dict or not set(overrides) <= _EXECUTION_SHAPES
            or any(type(value) is not int or value < 1 for value in overrides.values())):
        raise ValueError('Only explicit positive execution-shape overrides are allowed')
    overrides = {key: value for key, value in overrides.items() if value != original[key]}
    cfg.update(overrides)
    cfg, _, _ = _science_resolve(cfg, backend)
    if role == 'operational' and (cfg['device'] != 'cpu' or cfg['precision'] != 'fp32' or cfg['threads'] != 1):
        raise ValueError('Operational declarations are explicit CPU1 FP32 only')
    declaration = {'format': FORMAT, 'role': role, 'backend': backend, 'authority': authority,
                   'effective_config': cfg, 'implementation_sha256': _implementation_pins(),
                   'pretrained': _pretrained(cfg, backend), 'retention_policy': copy.deepcopy(RETENTION_POLICY),
                   'training_backend': _training_tree(backend)[1],
                   'execution_shape_overrides': overrides}
    validate_declaration(declaration)
    return declaration


def validate_declaration(declaration, *, metadata_only=False):
    if type(declaration) is not dict or set(declaration) != _DECLARATION_KEYS or declaration['format'] != FORMAT:
        raise ValueError('Unknown compact lineage declaration format/keys')
    if declaration['role'] not in {'scientific', 'operational'} or declaration['backend'] not in {'base', 'large'}:
        raise ValueError('Unknown compact producer role/backend')
    _guard_paths(_artifact_paths(declaration))
    if declaration['implementation_sha256'] != _implementation_pins():
        raise ValueError('Compact wrapper/storage/native/original sources changed; use a new declaration')
    if declaration['retention_policy'] != RETENTION_POLICY or declaration['training_backend'] != _training_tree(declaration['backend'])[1]:
        raise ValueError('Compact retention or exact executed backend changed')
    original, backend = _authority(declaration['authority'], metadata_only=metadata_only)
    cfg = declaration['effective_config']
    canonical, resume, endpoint = _science_resolve(cfg, backend, metadata_only=metadata_only)
    overrides = declaration['execution_shape_overrides']
    if (type(overrides) is not dict or not set(overrides) <= _EXECUTION_SHAPES
            or any(type(value) is not int or value < 1 for value in overrides.values())
            or overrides != {key: cfg[key] for key in _EXECUTION_SHAPES if cfg[key] != original[key]}):
        raise ValueError('Declared execution-shape diff differs from authority/effective configuration')
    if (backend != declaration['backend'] or cfg != canonical or resume or endpoint != cfg['steps']
            or {key: value for key, value in cfg.items() if key not in {'run_id', *overrides}}
                != {key: value for key, value in original.items() if key not in {'run_id', *overrides}}):
        raise ValueError('Compact cutover may change only fresh run ID and explicitly pinned execution shapes')
    if declaration['role'] == 'operational' and (cfg['device'] != 'cpu' or cfg['precision'] != 'fp32' or cfg['threads'] != 1):
        raise ValueError('Operational role is CPU1 FP32 only')
    return cfg


def validate_resolved(resolved, files=None, *, metadata_only=False):
    extension = resolved.get('compact_storage')
    keys = {'format', 'declaration', 'reference', 'retention_policy', 'implementation_sha256', 'backend'}
    if type(extension) is not dict or set(extension) != keys or extension['format'] != FORMAT:
        raise ValueError('Published compact producer extension is missing or malformed')
    declaration = extension['declaration']
    cfg = validate_declaration(declaration, metadata_only=metadata_only)
    if (resolved.get('config') != cfg or extension['retention_policy'] != RETENTION_POLICY
            or extension['implementation_sha256'] != _implementation_pins()
            or extension['backend'] != declaration['training_backend']):
        raise ValueError('Published compact config/retention/source/backend identity differs')
    reference = extension['reference']
    if (type(reference) is not dict or reference.get('identity') != _reference_identity(cfg, declaration)
            or reference.get('reference_sha256') != _json_sha({key: value for key, value in reference.items() if key != 'reference_sha256'})):
        raise ValueError('Published compact pristine reference identity differs')
    if files is not None:
        for name, path in SOURCE_PATHS.items():
            files.check(path, extension['implementation_sha256'][name], implementation=True)
    return declaration


def _reference_identity(cfg, declaration):
    return {'model_id': declaration['pretrained']['model_id'], 'revision': declaration['pretrained']['revision'],
            'files': {name: {key: binding[key] for key in ('sha256', 'bytes')}
                      for name, binding in declaration['pretrained']['files'].items()},
            'construction': {'backend': declaration['backend'], 'state_prefix': 'encoder.model.',
                'mode': cfg['mode'], 'kind': cfg['kind'], 'hidden': cfg['hidden'], 'head_hidden': cfg['head_hidden'],
                'implementation_sha256': declaration['implementation_sha256'],
                'buffers': 'all persistent model-state axes; every nontrainable tensor authenticated, including non-encoder buffers',
                'constructor': 'unchanged pinned original NativeEncoder/AdaptRanker or declared large private constructor',
                'trainable_values': 'never omitted, even when exactly equal to pristine initialization'}}


def _reference_for_model(model, cfg, declaration):
    storage = _original_module('encoder_checkpoint_storage')
    names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    return storage.build_reference(model.state_dict(), names, identity=_reference_identity(cfg, declaration))


def run_directory(run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('Invalid fresh run ID')
    return OUTPUT_ROOT / 'runs' / run_id


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class OutputBudget:
    """Check EVERY write, including torch zip chunks and atomic temporary overlap.

    Allocated/logical file accounting includes the full new output+evidence roots.
    Each write reserves worst-case 4KiB-rounded growth plus one block. The free
    floor/other commitments/remaining namespace allocation is checked before the
    write. No preflight-estimate-only hard-cap claim or global IO monkeypatch.
    """
    def __init__(self, grant):
        self.maximum = grant['maximum_namespace_bytes']
        self.floor = grant['protected_floor_bytes']
        self.other = grant['other_outstanding_commitments_bytes']
        self.peak_observed_bytes = 0
        self.write_calls = 0
        self.bytes_written = 0
        self.roots = (CONFIG_ROOT, OUTPUT_ROOT)
        self.check(0)

    def observed(self):
        entries = [path for root in self.roots if root.exists() for path in (root, *root.rglob('*'))]
        logical = sum(path.stat().st_size for path in entries if path.is_file())
        allocated = sum(path.stat().st_blocks * 512 for path in entries)
        self.peak_observed_bytes = max(self.peak_observed_bytes, logical, allocated)
        return {'logical_bytes': logical, 'allocated_bytes': allocated,
                'available_bytes': shutil.disk_usage(BASE).free}

    def check(self, growth):
        value = self.observed()
        occupied = max(value['logical_bytes'], value['allocated_bytes'])
        reserve = max(0, self.maximum - occupied)
        if occupied + growth > self.maximum:
            raise OSError('Compact namespace output cap would be exceeded before write')
        if value['available_bytes'] < self.floor + self.other + max(reserve, growth):
            raise OSError('Fresh free bytes cannot preserve compact allocation/floor/other commitments')
        return value

    def path(self, path):
        path = Path(path).resolve(strict=False)
        if not any(path.is_relative_to(root.resolve()) for root in self.roots):
            raise ValueError('Bounded output escaped the exclusively owned new namespace')
        return path

    def sync_ancestry(self, directory):
        directory = self.path(directory)
        root = next(root.resolve() for root in self.roots if directory.is_relative_to(root.resolve()))
        current = directory
        while True:
            _fsync_directory(current)
            if current == root:
                _fsync_directory(current.parent)
                return
            current = current.parent

    def sync_file(self, path):
        path = self.path(path)
        with path.open('rb') as handle:
            os.fsync(handle.fileno())

    def mkdir(self, path, *, parents=True, exist_ok=True):
        path = self.path(path)
        missing, current = 0, path
        while not current.exists():
            missing += 1
            current = current.parent
        self.check(4096 * (missing + 1))
        path.mkdir(parents=parents, exist_ok=exist_ok)
        # The original trainer can create generation/ancestry directories before
        # the first bounded write; persist existing ancestry as well as new dirs.
        self.sync_ancestry(path)

    def open(self, path, mode, *, durable=True):
        path = self.path(path)
        self.mkdir(path.parent)
        self.check(4096)
        handle = path.open(mode)
        return _BoundedFile(handle, self, durable=durable)

    def replace(self, source, destination):
        source, destination = self.path(source), self.path(destination)
        self.mkdir(destination.parent)
        self.check(8192)
        if source.is_dir():
            self.sync_ancestry(source)
        else:
            self.sync_file(source)
            self.sync_ancestry(source.parent)
        source.replace(destination)
        self.sync_ancestry(destination.parent)
        if source.parent != destination.parent:
            self.sync_ancestry(source.parent)

    def json(self, path, value):
        path = self.path(path)
        temporary = path.with_suffix(path.suffix + '.tmp')
        content = (json.dumps(value, indent=2, allow_nan=False) + '\n').encode()
        with self.open(temporary, 'wb') as handle:
            handle.write(content)
        self.replace(temporary, path)

    def append(self, path, value, *, durable=False):
        path = self.path(path)
        if path.exists() and path.stat().st_size:
            with path.open('rb') as reader:
                reader.seek(-1, 2)
                incomplete = reader.read(1) != b'\n'
        else:
            incomplete = False
        content = ((('\n' if incomplete else '') + json.dumps(value, allow_nan=False) + '\n').encode())
        with self.open(path, 'ab', durable=durable) as handle:
            handle.write(content)

    def checkpoint(self, path, payload):
        torch = _original_module('adapt_encoder').torch
        path = self.path(path)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with self.open(temporary, 'wb') as handle:
            torch.save(payload, handle)
        self.replace(temporary, path)

    def npz(self, path, **arrays):
        np = _original_module('adapt_encoder').np
        path = self.path(path)
        temporary = path.with_suffix(path.suffix + '.tmp')
        with self.open(temporary, 'wb') as handle:
            np.savez_compressed(handle, **arrays)
        self.replace(temporary, path)


class _BoundedFile:
    def __init__(self, handle, budget, *, durable=True):
        self.handle, self.budget, self.durable = handle, budget, durable

    def write(self, data):
        size = memoryview(data).nbytes
        current = os.fstat(self.handle.fileno()).st_size
        end = self.handle.tell() + size
        growth = max(0, end - current)
        # Buffered writes may not yet appear in stat, hence tell()+size, not size.
        self.budget.check(((growth + 4095) // 4096) * 4096 + 4096)
        written = self.handle.write(data)
        self.budget.write_calls += 1
        self.budget.bytes_written += written
        return written

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def close(self):
        if self.handle.closed:
            return
        try:
            if self.durable:
                self.handle.flush()
                os.fsync(self.handle.fileno())
        finally:
            self.handle.close()
        if self.durable:
            self.budget.sync_ancestry(Path(self.handle.name).parent)

    def __enter__(self):
        return self

    def __exit__(self, exception_type, exception, traceback):
        if exception_type is None:
            self.close()
        else:
            # Failed partial writes remain as evidence, never as publication.
            self.handle.close()


def _execution_grant(binding, declaration, *, purpose, execution=None, execution_config=None):
    if purpose not in {'training', 'inference', 'native_dev', 'native_inference'}:
        raise ValueError('An explicit supported execution purpose is required')
    grant = _read_pin(binding)
    cfg = declaration['effective_config'] if execution is None else execution
    actual = declaration['effective_config'] if purpose == 'training' else execution_config
    if type(actual) is not dict:
        raise ValueError('The exact execution configuration must be supplied')
    if grant.get('schema') == 'phase2_encoder_compact_cpu_proof_resource_allocation/1':
        if (binding['sha256'] != _PARENT_CPU_SHA or declaration['role'] != 'operational'
                or grant.get('operation') != 'new_format_completed_state_serialization_then_train_only_cpu_acceptance'
                or purpose not in {'training', 'inference'}
                or (purpose == 'inference' and (
                    actual.get('format') != 'encoder-compact-inference-binding-v1'
                    or {'population_role', 'scope', 'source', 'corpus', 'queries'} & set(actual)))
                or grant.get('GPU_authorized') is not False or grant.get('CPU_threads') != 1
                or cfg['device'] != 'cpu' or cfg['precision'] != 'fp32' or cfg['threads'] != 1):
            raise ValueError('TRAIN-only CPU proof allocation cannot authorize this execution purpose/configuration')
    else:
        keys = {'schema', 'role', 'declaration_sha256', 'purpose', 'execution_config_sha256',
                'device', 'threads', 'maximum_namespace_bytes', 'protected_floor_bytes',
                'other_outstanding_commitments_bytes', 'GPU_authorized'}
        if (type(grant) is not dict or set(grant) != keys or grant['schema'] != 'phase2_encoder_compact_execution_grant/2'
                or grant['role'] != declaration['role'] or grant['declaration_sha256'] != _json_sha(declaration)
                or grant['purpose'] != purpose or grant['execution_config_sha256'] != _json_sha(actual)
                or grant['device'] != cfg['device'] or grant['threads'] != cfg['threads']
                or grant['GPU_authorized'] is not cfg['device'].startswith('cuda')):
            raise ValueError('A separate exact purpose/configuration/declaration execution grant is required')
    for key in ('maximum_namespace_bytes', 'protected_floor_bytes', 'other_outstanding_commitments_bytes'):
        if type(grant.get(key)) is not int or grant[key] < 0:
            raise ValueError('Execution grant storage accounting is invalid')
    if grant['maximum_namespace_bytes'] < 1:
        raise ValueError('Execution output allocation must be positive')
    if (os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1'):
        raise ValueError('All compact execution is explicitly offline; metadata never downloads assets')
    if not sys.dont_write_bytecode and os.environ.get('PYTHONDONTWRITEBYTECODE') != '1':
        raise ValueError('Compact execution must not create unbudgeted shared bytecode artifacts')
    if cfg['device'] == 'cpu' and os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU compact execution requires CUDA explicitly hidden')
    return grant


def _native_execution_context(cfg, declaration, grant, *, purpose, execution_config):
    allocation = _execution_grant(grant, declaration, purpose=purpose,
                                  execution=cfg, execution_config=execution_config)
    budget = OutputBudget(allocation)
    _verify_pretrained(declaration)
    if cfg['device'] == 'cpu':
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:cfg['threads']]))
    return budget


def _ledger(out):
    path = out / 'checkpoint_ownership.jsonl'
    if not path.exists():
        return []
    with path.open() as handle:
        # An interrupted final JSON row is retained but never treated as authority.
        rows = []
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows


def _owned_path(out, name):
    path = (out / name).resolve(strict=False)
    if (not path.is_relative_to((out / 'generations').resolve())
            or path.name not in {'recovery.pt', 'checkpoint.pt'}):
        raise ValueError('Checkpoint ownership path escaped the new run generation namespace')
    return path


def _publication_barrier(out, latest, selected, budget):
    """Persist every replacement dependency and pointer before irreversible deletion."""
    def artifact(name):
        path = (out / name).resolve(strict=True)
        if not path.is_relative_to(out.resolve()) or not path.is_file():
            raise ValueError('Publication dependency escaped the committed run')
        return path
    latest_path = artifact('latest.json')
    if json.loads(latest_path.read_text()) != latest:
        raise ValueError('Retirement requires the actual current authoritative publication')
    paths = {latest_path, artifact('resolved.json'), artifact('population.json'),
             artifact(latest['checkpoint'])}
    if selected is not None:
        selection_path = artifact(latest['selection_manifest'])
        convenience = artifact('selection.json')
        if (sha(selection_path) != latest['selection_sha256']
                or json.loads(selection_path.read_text()) != selected
                or json.loads(convenience.read_text()) != selected):
            raise ValueError('Retirement requires the current authenticated convenience selection')
        paths.update((selection_path, convenience))
        paths.update(artifact(name) for name in selected['artifacts'])
    for path in sorted(paths):
        budget.sync_file(path)
    for parent in sorted({path.parent for path in paths}):
        budget.sync_ancestry(parent)


def _finish_commit(out, latest, selected, context):
    budget = context['budget']
    ledger = _ledger(out)
    owned = {row['file']: row for row in ledger if row.get('event') == 'serialized'}
    current = {latest['checkpoint']}
    if selected is not None:
        inference = [name for name in selected['artifacts'] if Path(name).name == 'checkpoint.pt']
        if len(inference) != 1:
            raise ValueError('Compact current selection must identify exactly one inference artifact')
        current.add(inference[0])
    for name in current:
        if name not in owned or pin(_owned_path(out, name)) != owned[name]['pin']:
            raise ValueError('Current published checkpoint has no exact owned serialization receipt')
    _publication_barrier(out, latest, selected, budget)
    signature = _json_sha(latest)
    if not any(row.get('event') == 'committed' and row.get('publication_identity') == signature for row in ledger):
        budget.append(out / 'checkpoint_ownership.jsonl', {
            'event': 'committed', 'publication_identity': signature, 'publication': copy.deepcopy(latest),
            'published_owned_files': sorted(current), 'retention_policy': RETENTION_POLICY}, durable=True)
        ledger = _ledger(out)
    committed = {name for row in ledger if row.get('event') == 'committed' for name in row['published_owned_files']}
    done = {row['file'] for row in ledger if row.get('event') == 'retirement_done'}
    intents = {row['file']: row for row in ledger if row.get('event') == 'retirement_intent'}
    for name in sorted(committed - current - done):
        if name not in owned:
            raise ValueError('Committed retirement lacks original ownership receipt')
        path = _owned_path(out, name)
        expected = owned[name]['pin']
        if path.exists():
            if pin(path) != expected:
                raise ValueError('Owned committed neural artifact changed; refuse retirement')
            if name not in intents:
                budget.append(out / 'checkpoint_ownership.jsonl', {
                    'event': 'retirement_intent', 'file': name, 'pin': expected,
                    'allocated_bytes': path.stat().st_blocks * 512, 'after_publication_identity': signature,
                    'reason': 'superseded own committed recovery/inference; all scientific metadata retained'}, durable=True)
            path.unlink()
            already_absent = False
        elif name in intents:
            already_absent = True
        else:
            raise ValueError('Owned committed neural artifact vanished without retirement intent')
        budget.sync_ancestry(path.parent)
        budget.append(out / 'checkpoint_ownership.jsonl', {
            'event': 'retirement_done', 'file': name, 'pin': expected,
            'after_publication_identity': signature, 'already_absent_after_prior_intent': already_absent}, durable=True)


def _new_context(model, named, cfg, out, declaration, budget):
    reference = _reference_for_model(model, cfg, declaration)
    names = [name for group in named.values() for name, _ in group]
    if sorted(names) != reference['trainable_names']:
        raise ValueError('Original optimizer parameter groups differ from every trainable model axis')
    return {'reference': reference, 'trainable_names': names, 'declaration': declaration,
            'budget': budget, 'out': out}


def _previous(out, cfg, resume, declaration, budget):
    if not resume:
        return None
    previous = json.loads((out / 'resolved.json').read_text())
    if validate_resolved(previous) != declaration or previous['config'] != cfg:
        raise ValueError('Resume compact declaration/source/reference/retention changed before model construction')
    latest = json.loads((out / 'latest.json').read_text())
    checkpoint = _owned_path(out, latest['checkpoint'])
    if (latest['resolved_sha256'] != sha(out / 'resolved.json')
            or pin(checkpoint)['sha256'] != latest['checkpoint_sha256']):
        raise ValueError('Resume compact publication/checkpoint pin changed')
    selected = None
    if latest.get('selection_manifest'):
        producer = _original_module('adapt_encoder')
        selected = producer._selection(out, latest['selection_manifest'], latest['selection_sha256'])
        convenience = out / 'selection.json'
        try:
            matches = json.loads(convenience.read_text()) == selected
        except (FileNotFoundError, json.JSONDecodeError):
            matches = False
        if not matches:
            # Do this BEFORE pruning even when the original equal-endpoint
            # resume will return without entering its later repair branch.
            budget.json(convenience, selected)
    # Finish only a previously published commit/prune; orphan generations remain.
    _finish_commit(out, latest, selected, {'budget': budget})
    return previous


def _bindings(bindings, context):
    return {**bindings, 'compact_storage': {'format': FORMAT, 'declaration': context['declaration'],
        'reference': context['reference'], 'retention_policy': copy.deepcopy(RETENTION_POLICY),
        'implementation_sha256': _implementation_pins(), 'backend': context['declaration']['training_backend']}}


def _load_recovery(path, previous):
    storage = _original_module('encoder_checkpoint_storage')
    torch = _original_module('adapt_encoder').torch
    # CPU recovery must own RAM, not keep an unlinked retired file's mmap alive.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    header = storage.checkpoint_header(payload, role='recovery', reference=previous['compact_storage']['reference'])
    return {**header, '__compact_payload__': payload}


def _expand_restored(restored, pristine, context):
    storage = _original_module('encoder_checkpoint_storage')
    return storage.expand_checkpoint(restored['__compact_payload__'], pristine, context['reference'], role='recovery')


def _store_generation(generation, state, context, improved):
    storage = _original_module('encoder_checkpoint_storage')
    budget, out = context['budget'], context['out']
    for role, name in (('recovery', 'recovery.pt'), ('inference', 'checkpoint.pt')):
        if role == 'inference' and not improved:
            continue
        path = generation / name
        payload = storage.compact_checkpoint(state, context['trainable_names'], context['reference'], role=role)
        budget.checkpoint(path, payload)
        budget.append(out / 'checkpoint_ownership.jsonl', {
            'event': 'serialized', 'file': str(path.relative_to(out)), 'role': role,
            'pin': pin(path), 'allocated_bytes': path.stat().st_blocks * 512,
            'step': state['step'], 'attempt_id': state['attempt_id'],
            'reference_sha256': context['reference']['reference_sha256']}, durable=True)


def _training_backend(declaration, budget):
    backend = declaration['backend']
    namespace = (dict(vars(_original_module('adapt_encoder'))) if backend == 'base'
                 else _original_module('large_encoder')._training_backend())
    def resolve_invocation(raw):
        allowed = {'resume', 'stop_after'}
        canonical = {key: value for key, value in raw.items() if key not in allowed}
        if canonical != declaration:
            raise ValueError('Invocation declaration changed')
        cfg = validate_declaration(declaration)
        return _science_resolve({**cfg, **{key: value for key, value in raw.items() if key in allowed}}, backend)
    namespace.update(
        OUTPUT_ROOT=OUTPUT_ROOT, resolve_config=resolve_invocation,
        _previous=lambda out, cfg, resume: _previous(out, cfg, resume, declaration, budget),
        _load_recovery=_load_recovery,
        _context=lambda model, named, cfg, out: _new_context(model, named, cfg, out, declaration, budget),
        _bindings=_bindings, _expand_restored=_expand_restored, _store_generation=_store_generation,
        _finish_commit=_finish_commit, save=budget.json, append_record=budget.append,
        _save_npz=budget.npz)
    tree, _ = _training_tree(backend)
    exec(compile(tree, str(MODULE) + '#counted_original_training', 'exec'), namespace)
    return namespace


def train(declaration, *, grant, resume=False, stop_after=None):
    """Execute an independently granted fresh/resumed original-science schedule."""
    cfg = validate_declaration(declaration)
    allocation = _execution_grant(grant, declaration, purpose='training')
    budget = OutputBudget(allocation)
    _verify_pretrained(declaration)
    if cfg['device'] == 'cpu':
        os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:cfg['threads']]))
    raw = {**declaration, 'resume': resume}
    if stop_after is not None:
        raw['stop_after'] = stop_after
    try:
        result = _training_backend(declaration, budget)['run'](raw)
        out = run_directory(cfg['run_id'])
        budget.append(out / 'compact_execution.jsonl', {'event': 'completed', 'grant': grant,
            'resume': resume, 'stop_after': stop_after, 'result_status': result['status'],
            'output_budget': budget.observed(), 'peak_observed_namespace_bytes': budget.peak_observed_bytes,
            'bounded_write_calls': budget.write_calls, 'actual_bytes_written': budget.bytes_written,
            'hard_cap_method': 'per-write conservative allocated-growth guard including atomic temporary overlap'})
        return result
    except BaseException as error:
        out = run_directory(cfg['run_id'])
        if out.exists():
            # Preserve the first failure; resource exhaustion may itself prevent
            # further output. The caller also captures external command/stderr.
            try:
                budget.append(out / 'compact_execution.jsonl', {'event': 'failed', 'grant': grant,
                    'error_type': type(error).__name__, 'error': str(error), 'output_budget': budget.observed()})
            except OSError:
                pass
        raise


def bind_native_dev(*args, **kwargs):
    return _original_module('encoder_compact_native').bind_native_dev(*args, **kwargs)


def run_native_dev(*args, **kwargs):
    return _original_module('encoder_compact_native').run_native_dev(*args, **kwargs)


def bind_inference(*args, **kwargs):
    return _original_module('encoder_compact_native').bind_inference(*args, **kwargs)


def load_inference(*args, **kwargs):
    return _original_module('encoder_compact_native').load_inference(*args, **kwargs)


def _write_new(path, value):
    path = Path(path).resolve(strict=False)
    if not path.is_relative_to(CONFIG_ROOT.resolve()):
        raise ValueError('Declarations belong to the new compact evidence/config namespace')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return pin(path)


def _read_config(path):
    _guard_paths((path,))
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--authority', type=Path, required=True)
    prepare.add_argument('--run-id', required=True)
    prepare.add_argument('--role', choices=['scientific', 'operational'], required=True)
    prepare.add_argument('--write-config', type=Path, required=True)
    prepare.add_argument('--execution-shape-overrides', type=json.loads, default=None,
                         help='JSON object; only explicit microbatch/dev-document/threads kernel/cost changes')
    run = commands.add_parser('train')
    run.add_argument('--config', type=Path, required=True)
    run.add_argument('--grant', type=Path, required=True)
    run.add_argument('--grant-sha256', required=True)
    run.add_argument('--resume', action='store_true')
    run.add_argument('--stop-after', type=int)
    bind = commands.add_parser('bind-native-dev')
    bind.add_argument('--dataset-config', type=Path, required=True)
    bind.add_argument('--run-directory', type=Path, required=True)
    bind.add_argument('--endpoint-kind', choices=['selected', 'endpoint_only'], required=True)
    bind.add_argument('--write-config', type=Path, required=True)
    native = commands.add_parser('native-dev')
    native.add_argument('--config', type=Path, required=True)
    native.add_argument('--grant', type=Path, required=True)
    native.add_argument('--grant-sha256', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        result = _write_new(args.write_config, bind_config(args.authority, run_id=args.run_id, role=args.role,
            execution_shape_overrides=args.execution_shape_overrides))
    elif args.command == 'train':
        _guard_paths((args.grant,))
        grant = pin(args.grant)
        if grant['sha256'] != args.grant_sha256:
            raise ValueError('Invocation grant SHA differs')
        result = train(_read_config(args.config), grant=grant, resume=args.resume, stop_after=args.stop_after)
    elif args.command == 'bind-native-dev':
        result = _write_new(args.write_config, bind_native_dev(_read_config(args.dataset_config), args.run_directory, args.endpoint_kind))
    else:
        _guard_paths((args.grant,))
        grant = pin(args.grant)
        if grant['sha256'] != args.grant_sha256:
            raise ValueError('Invocation grant SHA differs')
        result = run_native_dev(_read_config(args.config), grant=grant)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
