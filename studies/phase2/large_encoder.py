"""Versioned E5-large-v2 current-weight retrieval; original producers are immutable.

prepare binds six fresh frozen/last-layer/full x weighted/transformer schedules
from an explicitly supplied admitted raw-text config. It does not import torch,
download weights, construct a model, or execute training. assets reports the exact
missing pinned files; this module never downloads anything. train and native-dev
are explicit, separately scheduled execution commands, not preparation side effects.

The native 1024D root is 4096 FP32 bytes, not the base encoder's 3072 bytes. This
arm changes pretrained encoder AND bottleneck size; it is not a parameter-only
fixed-768D comparison. Mean pooling, prefixes and differentiable token interfaces
are inherited from encoding.NativeEncoder, with an explicit new constructor.
Exact, counted AST substitutions retain adapt_encoder's training/admission/loss/
recovery and adapted_native_dev's complete DEV indexing, ranking and publication
contracts. No original function, registry, source or module global is rebound.
Input, authority and manifest aliases are rejected by the pinned native DEV guard
before their contents are opened. A path-name-only Phase2 inventory supplies final
payload inode identities even before provenance manifests can safely be read.

CLI examples and bounded CPU smoke design: local/campaign_configs/large_encoder_v1/
recipe.json. Frozen/selected/full are independent matched fresh-start conditions,
not a hidden sequential warm-start curriculum. Generic old E5 loaders reject the
new encoder identity and implementation axes. Only this entrypoint reconstructs it.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
from functools import cache
import json
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
CONFIG_ROOT = BASE / 'local/campaign_configs/large_encoder_v1'
OUTPUT_ROOT = BASE / 'local/large_encoder_v1'
MODEL_CACHE = OUTPUT_ROOT / 'model_cache'
SCHEMA = 'phase2_large_encoder/1'
ENCODER = 'e5_large_v2'
MODEL_ID = 'intfloat/e5-large-v2'
REVISION = 'f169b11e22de13617baa190a028a32f3493550b6'
SOURCE_MANIFEST = CONFIG_ROOT / 'sources.json'
SOURCE_MANIFEST_SHA = 'ffadd951d636c8f53a4a16f58ca245d144932c449949d54503d6a7bac457f792'
BASE_PINS = {
    'adapt_encoder': '3446e704be2fbffd8f07182e1af35cc088fc83ea1b035bfb55e0d5a7975383d6',
    'encoding': '291dd01c5668bfcef28ea080ea46e683b2eb4789d0ca794d793cab6551d47a72',
    'adapted_native_dev': '28bc134e4c15af51e064a99d37d47e49f7e891a137004bee27afed95f5d798d2',
}
DEPENDENCY_PATHS = {
    **{name: BASE / (name + '.py') for name in BASE_PINS},
    'native': BASE / 'native.py', 'retrieval': BASE / 'retrieval.py',
    **{f'onevector.{name}': BASE.parent.parent / 'src/onevector' / (name + '.py')
       for name in ('models', 'artifacts', 'evaluate')},
    'large_encoder': MODULE,
}
INPUTS = ('train_documents', 'train_queries', 'dev_documents', 'dev_queries')
REQUIRED_ASSETS = ('config.json', 'model.safetensors', 'special_tokens_map.json',
                   'tokenizer.json', 'tokenizer_config.json', 'vocab.txt')
INTERFACE = {
    'name': ENCODER, 'model_id': MODEL_ID, 'revision': REVISION,
    'tokenizer_revision': REVISION, 'tokenizer_class': 'BertTokenizerFast',
    'dimension': 1024, 'root_dtype': 'float32', 'root_coordinate_bytes': 4096,
    'pooling': 'attention_mask_mean_including_native_special_and_prefix_tokens_then_l2',
    'document_prefix': 'passage: ', 'query_prefix': 'query: ',
    'max_total': 512, 'leaf_total': 512, 'padding_side': 'right',
    'architecture': {'model_type': 'bert', 'hidden_size': 1024, 'num_hidden_layers': 24,
                     'num_attention_heads': 16, 'intermediate_size': 4096,
                     'max_position_embeddings': 512, 'vocab_size': 30522},
    'attention_implementation': 'sdpa', 'master_parameters': 'float32',
    'bf16_policy': 'CUDA native-forward autocast only; pooling, composers, heads and loss FP32',
    'dropout': 'disabled; differentiable eval-mode current-weight encoder',
    'cache_policy': 'no detached training leaf embeddings; native DEV roots bind exact checkpoint state',
}


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text())


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _path(path, *, exists=True):
    value = Path(path).expanduser().resolve(strict=exists)
    if not value.is_relative_to(BASE):
        raise ValueError('All larger-encoder paths must stay inside studies/phase2')
    return value


@cache
def _payload_guard():
    """Reuse the immutable native guard without importing any model libraries."""
    path = DEPENDENCY_PATHS['adapted_native_dev']
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != BASE_PINS['adapted_native_dev']:
        raise ValueError('Immutable larger-encoder source contract changed: adapted_native_dev')
    names = {'_same', '_forbid_payload_alias'}
    nodes = [node for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names):
        raise ValueError('Expected exactly the pinned native payload guard functions')
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path) + '#payload_guard', 'exec'), namespace)
    return namespace['_forbid_payload_alias']


def _guard_paths(paths, *, forbidden=()):
    # Directory entries and samefile/stat only: never discover final identities
    # by opening a manifest that could itself be an alias of a final payload.
    guard = _payload_guard()
    forbidden = (*forbidden, *(path for path in BASE.rglob('*.queries.*')
                              if path.name not in {'train.queries.jsonl', 'dev.queries.jsonl'}))
    for path in (*paths, SOURCE_MANIFEST):
        guard(_path(path, exists=False), forbidden)


def _artifact_paths(config):
    """Collect configured paths without opening declarations or their payloads."""
    if not isinstance(config, dict):
        return []
    paths = [config[key] for key in (*INPUTS, 'population_reservation', 'dev_native_manifest',
                                    'source_manifest', 'corpus', 'queries')
             if config.get(key) is not None]
    for declaration in (config, config.get('large_encoder')):
        if not isinstance(declaration, dict):
            continue
        paths.extend(declaration.get('source_manifests', ()))
        for key in ('authority', 'model_metadata'):
            entry = declaration.get(key)
            if isinstance(entry, dict) and 'path' in entry:
                paths.append(entry['path'])
        inputs = declaration.get('inputs', {})
        if isinstance(inputs, dict):
            paths.extend(entry['path'] for entry in inputs.values()
                         if isinstance(entry, dict) and 'path' in entry)
    if config.get('run_directory') is not None:
        paths.extend(Path(config['run_directory']) / name
                     for name in ('latest.json', 'resolved.json', 'population.json'))
    return paths


def _read_config(path):
    _guard_paths((path,))
    return _json(path)


def _pin(path):
    path = _path(path)
    return {'path': str(path), 'sha256': _sha(path)}


def _write_new(path, value):
    path = _path(path, exists=False)
    if not path.is_relative_to(CONFIG_ROOT):
        raise ValueError('New declarations belong only to large_encoder_v1 config namespace')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return _pin(path)


def _check_sources():
    for name, expected in BASE_PINS.items():
        if _sha(DEPENDENCY_PATHS[name]) != expected:
            raise ValueError(f'Immutable larger-encoder source contract changed: {name}')
    if _sha(SOURCE_MANIFEST) != SOURCE_MANIFEST_SHA:
        raise ValueError('Pinned model metadata declaration changed')


def _implementation_pins():
    _check_sources()
    return {name: _sha(path) for name, path in DEPENDENCY_PATHS.items()}


def _module(name):
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != DEPENDENCY_PATHS[name]:
        raise ValueError(f'Imported dependency is not the bound Phase2 source: {name}')
    return module


def _ast_sha(tree):
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _adapt(name, function, replacements=(), *, extend_policy=False):
    """Exact AST-node replacements with per-rule multiplicity; no textual rewrites."""
    _check_sources()
    source = ast.parse(DEPENDENCY_PATHS[name].read_text())
    functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == function]
    if len(functions) != 1:
        raise ValueError(f'Expected exactly one source function: {name}.{function}')
    tree = ast.Module(body=[copy.deepcopy(functions[0])], type_ignores=[])
    original = _ast_sha(tree)
    rules = []
    for before, after, mode, count in replacements:
        parse = lambda text: ast.parse(text, mode='eval').body if mode == 'expr' else ast.parse(text).body[0]
        rules.append((_ast_sha(parse(before)), parse(after), count))
    observed = [0] * len(rules)
    additions = []

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            current = _ast_sha(node)
            for index, (expected, replacement, _) in enumerate(rules):
                if current == expected:
                    observed[index] += 1
                    return ast.copy_location(copy.deepcopy(replacement), node)
            return super().visit(node)

        def visit_Assign(self, node):
            if (extend_policy and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'native_policy'):
                if not isinstance(node.value, ast.Dict):
                    raise ValueError('Original native_policy is no longer a literal dictionary')
                node.value = ast.Call(func=ast.Name(id='_native_policy', ctx=ast.Load()),
                                      args=[node.value, ast.Name(id='cfg', ctx=ast.Load())], keywords=[])
                additions.append('native_policy = _native_policy(original_native_policy, cfg)')
            return self.generic_visit(node)

    tree = Adapter().visit(tree)
    if observed != [rule[2] for rule in rules] or len(additions) != int(extend_policy):
        raise ValueError(f'Unreviewed AST shape: {name}.{function}: {observed}, additions={additions}')
    ast.fix_missing_locations(tree)
    identity = {'source_module': name, 'source_sha256': BASE_PINS[name], 'function': function,
                'original_ast_sha256': original, 'executed_ast_sha256': _ast_sha(tree),
                'replacements': [{'from': before, 'to': after, 'kind': mode, 'count': count}
                                 for before, after, mode, count in replacements], 'additions': additions}
    return tree, identity


def _backend_trees():
    validator = _adapt('adapt_encoder', 'resolve_config', (
        ("cfg['encoder'] != 'e5'", "cfg['encoder'] != ENCODER", 'expr', 1),
        (repr('Only pinned E5-base-v2 with frozen, selected_last_layer or full mode is supported'),
         repr('Only explicitly pinned E5-large-v2 frozen/selected_last_layer/full modes are supported'), 'expr', 1),
    ))
    trainer = _adapt('adapt_encoder', 'run', (
        ("out = BASE / 'local/adapt_encoder' / cfg['run_id']", "out = OUTPUT_ROOT / 'runs' / cfg['run_id']", 'stmt', 1),
        ("implementations['adapt_encoder'] = digest(Path(__file__))", 'implementations = _implementation_pins()', 'stmt', 1),
        ("encoder = NativeEncoder('e5', device=str(device), precision=cfg['precision'], trainable=False)",
         'encoder = _new_encoder(cfg, str(device))', 'stmt', 1),
        ("SPECS['e5'].revision", 'REVISION', 'expr', 1),
    ), extend_policy=True)
    evaluator = {}
    edits = {
        'checkpoint_binding': (("original['encoder'] != 'e5'", "original['encoder'] != ENCODER", 'expr', 1),),
        'reconstruct': (
            ("encoder = producer.NativeEncoder('e5', device=str(device), precision=cfg['precision'], trainable=False)",
             "encoder = _new_encoder(resolved['config'], str(device), cfg['precision'])", 'stmt', 1),
            ("SPECS['e5']", '_spec()', 'expr', 3)),
        '_index_identity': (("digest(Path(__file__))", '_sha(MODULE)', 'expr', 1),),
        'score_complete_index': (("SPECS['e5']", '_spec()', 'expr', 1),
                                 ("digest(Path(__file__))", '_sha(MODULE)', 'expr', 1)),
    }
    # Unchanged clones only provide lexical dispatch to the explicitly changed
    # functions in a private namespace, never monkeypatch the imported module.
    for name in ('checkpoint_binding', 'reconstruct', '_index_identity', 'document_index',
                 'score_complete_index', 'run', 'bind_checkpoint'):
        evaluator[name] = _adapt('adapted_native_dev', name, edits.get(name, ()))
    return validator, trainer, evaluator


def backend_identity():
    validator, trainer, evaluator = _backend_trees()
    return {'schema': SCHEMA, 'config': validator[1], 'training': trainer[1],
            'native_dev': {name: value[1] for name, value in evaluator.items()},
            'lexical_bindings': ['resolve_config=large_encoder.resolve_config',
                                 '_new_encoder=large_encoder._new_encoder',
                                 '_producer=large_encoder._producer',
                                 '_native_policy=large_encoder._native_policy'],
            'unchanged': ['admission, sampler and mandatory positives', 'source/self/date/family masks',
                          'loss, optimizer, LR schedule and selection grid', 'all RNG/recovery state',
                          'complete native DEV denominator and ranker tie behavior']}


def _raw_resolve(config):
    """Reuse the original strict validator without importing model libraries."""
    tree, _ = _adapt('adapt_encoder', 'resolve_config', (
        ("cfg['encoder'] != 'e5'", "cfg['encoder'] != ENCODER", 'expr', 1),
        (repr('Only pinned E5-base-v2 with frozen, selected_last_layer or full mode is supported'),
         repr('Only explicitly pinned E5-large-v2 frozen/selected_last_layer/full modes are supported'), 'expr', 1),
    ))
    namespace = {'json': json, 'math': math, 're': re, 'Path': Path, 'ENCODER': ENCODER}
    source = ast.parse(DEPENDENCY_PATHS['adapt_encoder'].read_text())
    for node in source.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in {'DEFAULTS', 'SOURCES', 'REQUIRED', 'CONTROLS'}:
                value = node.value
                namespace[key] = frozenset(ast.literal_eval(value.args[0])) if isinstance(value, ast.Call) else ast.literal_eval(value)
    exec(compile(tree, str(DEPENDENCY_PATHS['adapt_encoder']) + '#large_encoder_config_v1', 'exec'), namespace)
    return namespace['resolve_config'](config)


def _inputs(cfg):
    return {name: _pin(cfg[name]) for name in INPUTS}


def _manifests(cfg):
    paths = set(cfg['source_manifests'])
    if cfg['dev_native_manifest'] is not None:
        paths.add(cfg['dev_native_manifest'])
    return {path: _sha(_path(path)) for path in sorted(paths)}


def _admission(cfg, inputs):
    reservation = _json(_path(cfg['population_reservation']))
    if (not {inputs[key]['sha256'] for key in ('train_documents', 'train_queries')}
            <= set(reservation.get('permitted_training_input_sha256', []))
            or not set(cfg['train_sources']) <= set(reservation.get('permitted_training_sources', []))):
        raise ValueError('Fitting inputs/sources lack prospective admission; metadata never admits quarantined data')


def bind_config(config, *, role, authority, model_cache=MODEL_CACHE):
    """Create a runnable, source/input-pinned declaration, without model access."""
    if 'large_encoder' in config:
        raise ValueError('Bind a fresh declaration, never silently rebind a published config')
    _guard_paths((*_artifact_paths(config), authority))
    cfg, resume, endpoint = _raw_resolve(config)
    if resume or endpoint != cfg['steps']:
        raise ValueError('Bind the complete declared schedule; interruption is an invocation control')
    inputs = _inputs(cfg)
    _admission(cfg, inputs)
    cfg['large_encoder'] = {
        'schema': SCHEMA, 'entrypoint': str(MODULE), 'role': role,
        'interface': INTERFACE, 'model_cache': str(_path(model_cache, exists=False)),
        'model_metadata': _pin(SOURCE_MANIFEST), 'backend': backend_identity(),
        'implementation_sha256': _implementation_pins(), 'authority': _pin(authority),
        'inputs': inputs, 'source_manifests': _manifests(cfg),
    }
    return resolve_config(cfg)[0]


def resolve_config(config):
    """Validate every executable identity before model construction or cache reuse."""
    if not isinstance(config, dict) or 'large_encoder' not in config:
        raise ValueError('Explicit large_encoder declaration required; base configs are not upgraded implicitly')
    extension = config['large_encoder']
    if not isinstance(extension, dict) or set(extension) != {
            'schema', 'entrypoint', 'role', 'interface', 'model_cache', 'model_metadata', 'backend',
            'implementation_sha256', 'authority', 'inputs', 'source_manifests'}:
        raise ValueError('Unknown larger-encoder declaration fields')
    if extension['schema'] != SCHEMA or extension['entrypoint'] != str(MODULE):
        raise ValueError('Explicit larger-encoder entrypoint/schema differs')
    if extension['role'] not in {'scientific', 'constructed_operational'}:
        raise ValueError('Unknown experiment role')
    _guard_paths(_artifact_paths(config))
    if (extension['interface'] != INTERFACE or extension['model_metadata'] != _pin(SOURCE_MANIFEST)
            or extension['backend'] != backend_identity()
            or extension['implementation_sha256'] != _implementation_pins()):
        raise ValueError('Actual constructor/interface/source/AST identity changed; use a new versioned declaration')
    if extension['authority'] != _pin(extension['authority']['path']):
        raise ValueError('Input configuration authority changed')
    if extension['model_cache'] != str(_path(extension['model_cache'], exists=False)):
        raise ValueError('Model cache must be a canonical explicit Phase2 path')
    cfg, resume, endpoint = _raw_resolve({key: value for key, value in config.items() if key != 'large_encoder'})
    if cfg['kind'] not in {'weighted', 'transformer'} or cfg['query_length_policy'] != 'full_native_blocks':
        raise ValueError('Only matched flat weighted/transformer and all-token queries are declared')
    if extension['role'] == 'constructed_operational' and (cfg['device'] != 'cpu' or cfg['precision'] != 'fp32'):
        raise ValueError('Constructed operational execution must be explicitly CPU FP32')
    if extension['inputs'] != _inputs(cfg) or extension['source_manifests'] != _manifests(cfg):
        raise ValueError('Fitting/development inputs or provenance changed before execution')
    _admission(cfg, extension['inputs'])
    cfg['large_encoder'] = copy.deepcopy(extension)
    return cfg, resume, endpoint


def _native_policy(policy, cfg):
    return {**policy, 'large_encoder_interface': INTERFACE,
            'large_encoder_source_sha256': _sha(MODULE),
            'executed_backend': cfg['large_encoder']['backend']['training'],
            'tokenizer_assets': _json(SOURCE_MANIFEST)['selected_assets'],
            'parameter_storage': 'float32', 'native_forward_precision': cfg['precision'],
            'dimension_confound': '1024D/4096B root, not a fixed768D parameter-only control'}


def asset_status(model_cache=MODEL_CACHE, *, authenticate=False):
    """Inspect only the explicit local cache; never trigger a Hub request/download."""
    _check_sources()
    root = _path(model_cache, exists=False)
    snapshot = root / 'models--intfloat--e5-large-v2' / 'snapshots' / REVISION
    declared = {row['rfilename']: row for row in _json(SOURCE_MANIFEST)['selected_assets']}
    if set(declared) != set(REQUIRED_ASSETS):
        raise ValueError('Pinned required asset set differs')
    records = []
    for name in REQUIRED_ASSETS:
        entry = declared[name]
        path = snapshot / name
        present = path.is_file()
        valid = present and path.stat().st_size == entry['size']
        record = {'file': str(path), 'url': f'https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}',
                  'bytes': entry['size'], 'present': present, 'size_matches': valid,
                  'sha256': entry.get('lfs', {}).get('sha256'), 'git_blob_sha1': entry['blobId'],
                  'authenticated': False}
        if authenticate and valid:
            if 'lfs' in entry:
                valid = _sha(path) == entry['lfs']['sha256']
            else:
                data = path.read_bytes()
                valid = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == entry['blobId']
            record['authenticated'] = valid
        record['usable'] = valid and (not authenticate or record['authenticated'])
        records.append(record)
    return {'model_id': MODEL_ID, 'revision': REVISION, 'model_cache': str(root),
            'local_files_only': True, 'download_executed': False, 'assets': records,
            'ready': all(row['usable'] for row in records),
            'missing_or_changed_bytes': sum(row['bytes'] for row in records if not row['usable']),
            'required_download_bytes_if_empty': sum(row['bytes'] for row in records)}


def _spec():
    return _module('encoding').EncoderSpec(ENCODER, MODEL_ID, REVISION, 'mean', 512, 'passage: ', 'query: ')


def _new_encoder(cfg, device, precision=None):
    """Explicit constructor; all tokenization/forward/pooling methods stay inherited."""
    precision = cfg['precision'] if precision is None else precision
    if precision not in {'fp32', 'bf16'} or device == 'cpu' and precision != 'fp32':
        raise ValueError('CPU requires FP32; no implicit precision fallback')
    cache = cfg['large_encoder']['model_cache']
    status = asset_status(cache, authenticate=True)
    if not status['ready']:
        raise FileNotFoundError('Pinned local model assets missing or changed: ' + json.dumps(status))
    encoding = _module('encoding')
    import torch
    from transformers import AutoModel, AutoTokenizer

    class LargeNativeEncoder(encoding.NativeEncoder):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.spec = _spec()
            self.precision = precision
            arguments = {'revision': REVISION, 'cache_dir': cache, 'local_files_only': True,
                         'trust_remote_code': False}
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, **arguments)
            self.tokenizer.padding_side = 'right'
            if type(self.tokenizer).__name__ != INTERFACE['tokenizer_class']:
                raise ValueError('Loaded tokenizer class changed')
            self.model = AutoModel.from_pretrained(MODEL_ID, use_safetensors=True,
                                                   attn_implementation='sdpa', torch_dtype=torch.float32,
                                                   **arguments).to(device)
            if (self.model.config._commit_hash != REVISION
                    or any(getattr(self.model.config, key, None) != value
                           for key, value in INTERFACE['architecture'].items())
                    or self.model.config._attn_implementation != 'sdpa'):
                raise ValueError('Actual loaded commit/architecture/attention backend differs')
            if any(parameter.dtype != torch.float32 for parameter in self.model.parameters()):
                raise ValueError('Native master parameters must all be float32')
            self.model.requires_grad_(False)
            self.model.eval()
            self.dimension = self.model.config.hidden_size
            self.prefix_ids = {}
            for role, prefix in [('document', self.spec.document_prefix), ('query', self.spec.query_prefix)]:
                self.prefix_ids[role] = self.tokenizer(prefix, add_special_tokens=False)['input_ids']
                probe = 'Native token interface validation.'
                native = self.tokenizer(prefix + probe, add_special_tokens=True)['input_ids']
                content = self.tokenizer(probe, add_special_tokens=False)['input_ids']
                expected = [self.tokenizer.cls_token_id, *self.prefix_ids[role], *content, self.tokenizer.sep_token_id]
                if native != expected:
                    raise ValueError(f'Unvalidated E5-large native template: {role}')
            self.leaf_content = self.spec.leaf_total - 2 - len(self.prefix_ids['document'])
            if self.leaf_content != 508 or len(self.prefix_ids['query']) != 2:
                raise ValueError('Pinned E5-large prefix/content budget changed')

    return LargeNativeEncoder()


def _training_backend():
    _, trainer, _ = _backend_trees()
    for name in DEPENDENCY_PATHS.keys() - {'large_encoder'}:
        _module(name)
    namespace = dict(vars(_module('adapt_encoder')))
    namespace.update(resolve_config=resolve_config, OUTPUT_ROOT=OUTPUT_ROOT, REVISION=REVISION,
                     _new_encoder=_new_encoder, _native_policy=_native_policy,
                     _implementation_pins=_implementation_pins)
    exec(compile(trainer[0], str(DEPENDENCY_PATHS['adapt_encoder']) + '#explicit_large_encoder_v1', 'exec'), namespace)
    return namespace


def run(config):
    """Execute only on an explicitly granted CPU/GPU slot; never called by prepare."""
    resolve_config(config)
    return _training_backend()['run'](config)


def _producer(resolved, files):
    config = resolved.get('config', {})
    _guard_paths((*_artifact_paths(config), *_artifact_paths(resolved)), forbidden=files.forbidden)
    declared = resolved.get('implementation_sha256', {})
    if declared != _implementation_pins():
        raise ValueError('Native inference requires this exact larger-encoder producer and dependencies')
    for name, path in DEPENDENCY_PATHS.items():
        files.check(path, declared[name], implementation=True)
    effective, resume, endpoint = resolve_config(config)
    if effective != config or resume or endpoint != config['steps']:
        raise ValueError('Published larger-encoder configuration is not canonical')
    policy = resolved.get('native_policy', {})
    if (policy.get('large_encoder_interface') != INTERFACE
            or policy.get('large_encoder_source_sha256') != _sha(MODULE)
            or policy.get('executed_backend') != config['large_encoder']['backend']['training']):
        raise ValueError('Published current-weight encoder/backend identity differs')
    namespace = dict(vars(_module('adapt_encoder')))
    namespace['resolve_config'] = resolve_config
    return SimpleNamespace(**namespace)


def _evaluation_backend():
    _, _, evaluator = _backend_trees()
    for name in DEPENDENCY_PATHS.keys() - {'large_encoder'}:
        _module(name)
    namespace = dict(vars(_module('adapted_native_dev')))
    namespace.update(_producer=_producer, _new_encoder=_new_encoder, _spec=_spec,
                     ENCODER=ENCODER, MODULE=MODULE, _sha=_sha)
    for name, (tree, _) in evaluator.items():
        exec(compile(tree, str(DEPENDENCY_PATHS['adapted_native_dev']) + '#explicit_large_encoder_dev_v1', 'exec'), namespace)
    return namespace


def _dev_output(config):
    output = _path(config['output'], exists=False)
    if not output.is_relative_to(OUTPUT_ROOT / 'native_dev'):
        raise ValueError('Native roots require a separate large_encoder_v1/native_dev namespace')


def bind_native_dev(dataset_config, run_directory, endpoint_kind='selected'):
    """Bind an actual newly published large endpoint; base checkpoints are rejected."""
    _guard_paths(_artifact_paths({**dataset_config, 'run_directory': run_directory}))
    _dev_output(dataset_config)
    return _evaluation_backend()['bind_checkpoint'](dataset_config, run_directory, endpoint_kind)


def run_native_dev(config):
    """Complete same-checkpoint DEV index/score path, never a frozen base cache."""
    _guard_paths(_artifact_paths(config))
    _dev_output(config)
    return _evaluation_backend()['run'](config)


def load_inference(config):
    """Authenticate a bound DEV endpoint and return its strictly reconstructed model.

    Does not read DEV query payloads or build an index. The explicit bound source
    and checkpoint are required even for text inference, so no caller can quietly
    dispatch to the base E5 loader or omit selected-versus-endpoint identity.
    """
    _guard_paths(_artifact_paths(config))
    _dev_output(config)
    backend = _evaluation_backend()
    cfg, source, files = backend['development_binding'](config)
    producer, resolved, latest, selection, endpoint = backend['checkpoint_binding'](cfg, files)
    model, effective, state_hash, model_bytes, costs = backend['reconstruct'](
        cfg, producer, resolved, latest, selection, endpoint)
    return model, {'effective_config': effective, 'endpoint': endpoint, 'source': source,
                   'state_sha256': state_hash, 'model_bytes': model_bytes, 'costs': costs,
                   'query_payload_opened': False}


def prepare(template, *, prefix='e5_large_v1', model_cache=MODEL_CACHE):
    """Publish all six matched declarations; schedules/data come from the authority."""
    authority = _path(template)
    raw = _read_config(authority)
    base = copy.deepcopy(raw.get('config', raw))
    if base.get('encoder') != 'e5' or 'large_encoder' in base:
        raise ValueError('Preparation requires an explicit existing base-E5 adaptation authority')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', prefix):
        raise ValueError('Nontraversing fresh condition prefix required')
    declarations = []
    for mode in ('frozen', 'selected_last_layer', 'full'):
        for kind in ('weighted', 'transformer'):
            config = base | {'encoder': ENCODER, 'mode': mode, 'kind': kind,
                             'run_id': f'{prefix}_{mode}_{kind}',
                             'leaf_microbatch_size': 1, 'query_microbatch_size': 2,
                             'dev_document_batch_size': 1}
            config.pop('resume', None)
            config.pop('stop_after', None)
            bound = bind_config(config, role='scientific', authority=authority, model_cache=model_cache)
            declarations.append({'mode': mode, 'kind': kind,
                                 'config': _write_new(CONFIG_ROOT / (config['run_id'] + '.json'), bound)})
    plan = {'schema': SCHEMA, 'authority': _pin(authority), 'conditions': declarations,
            'progression': 'independent matched fresh starts: frozen -> selected_last_layer -> full; scheduler grants each stage',
            'matched': ['raw input hashes and admission', 'query batch and candidate count', 'schedule, seed and selection',
                        'equal-dimensional query/document residual heads', 'mode within each weighted/transformer pair'],
            'changed': ['encoder model/revision, 24 layers and1024D native bottleneck',
                        'conservative physical microbatches1/2, no cross-batch negative claim'],
            'not_claimed': ['data-rich scaling', 'fixed768D encoder-capacity isolation', 'full native DEV selection'],
            'native_dev': 'Bind each new selected checkpoint separately to the same complete source corpus/queries; never reuse base roots',
            'assets': asset_status(model_cache), 'execution_performed': False}
    return _write_new(CONFIG_ROOT / (prefix + '.plan.json'), plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    assets = commands.add_parser('assets')
    assets.add_argument('--model-cache', type=Path, default=MODEL_CACHE)
    assets.add_argument('--authenticate', action='store_true')
    prepare_parser = commands.add_parser('prepare')
    prepare_parser.add_argument('--template', type=Path, required=True)
    prepare_parser.add_argument('--prefix', default='e5_large_v1')
    prepare_parser.add_argument('--model-cache', type=Path, default=MODEL_CACHE)
    train = commands.add_parser('train')
    train.add_argument('--config', type=Path, required=True)
    train.add_argument('--resume', action='store_true')
    train.add_argument('--stop-after', type=int)
    bind = commands.add_parser('bind-dev')
    bind.add_argument('--dataset-config', type=Path, required=True)
    bind.add_argument('--run-directory', type=Path, required=True)
    bind.add_argument('--endpoint-kind', choices=['selected', 'endpoint_only'], required=True)
    bind.add_argument('--write-config', type=Path, required=True)
    native = commands.add_parser('native-dev')
    native.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'assets':
        result = asset_status(args.model_cache, authenticate=args.authenticate)
    elif args.command == 'prepare':
        result = prepare(args.template, prefix=args.prefix, model_cache=args.model_cache)
    elif args.command == 'train':
        config = _read_config(args.config)
        if args.resume:
            config['resume'] = True
        if args.stop_after is not None:
            config['stop_after'] = args.stop_after
        result = run(config)
    elif args.command == 'bind-dev':
        bound = bind_native_dev(_read_config(args.dataset_config), args.run_directory, args.endpoint_kind)
        result = _write_new(args.write_config, bound)
    else:
        result = run_native_dev(_read_config(args.config))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
