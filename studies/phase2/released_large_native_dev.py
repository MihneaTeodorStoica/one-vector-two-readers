"""Released E5-large-v2, headless weighted pooling on explicit DEV declarations.

prepare --dataset DATASET --write-config BOUND authenticates local sources/assets
without constructing a model or reading corpus/query payloads. native-dev --config
BOUND --grant GRANT --grant-sha256 SHA requires a separate exact execution grant.
No Phase2 checkpoint, query/document projection, optimizer or training is used.
Original consumers remain immutable; outputs use a distinct compact namespace.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
FORMAT = 'released-large-headless-native-dev-v1'
REFERENCE_KIND = 'released_e5_large_v2_headless_weighted_pool'
BATCHED_SHA = '7514c5255f58405a47e65a94677f9c275d1b6e19009fdca12b1a8166f094c135'
REFERENCE_SHA = 'f55901a43f4d23dcce69de5c6232fd10d53704e3a958b69bd50ba25c047b9b36'
NATIVE_LARGE = {
    'name': 'e5_large_v2', 'model_id': 'intfloat/e5-large-v2',
    'revision': 'f169b11e22de13617baa190a028a32f3493550b6', 'pooling': 'mean',
    'max_total': 512, 'document_prefix': 'passage: ', 'query_prefix': 'query: ',
    'leaf_total': 512,
}
_KEYS = {'format', 'dataset', 'declaration', 'reference'}


def _helpers():
    started = time.perf_counter()
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    batched = importlib.import_module('encoder_compact_native_batched')
    if Path(batched.__file__).resolve() != BASE / 'encoder_compact_native_batched.py':
        raise ValueError('Reference requires its canonical batched IO helper')
    wrapper, original, implementation = batched._implementation()
    wrapper._guard_paths((MODULE, BASE / 'untrained_native_dev.py'))
    if implementation['consumer']['sha256'] != BATCHED_SHA:
        raise ValueError('Immutable batched IO helper changed')
    reference_pin = wrapper.pin(BASE / 'untrained_native_dev.py')
    if reference_pin['sha256'] != REFERENCE_SHA:
        raise ValueError('Immutable headless reference source changed')
    implementation = {
        'consumer': wrapper.pin(MODULE),
        'dependencies': implementation['dependencies'] | {
            'encoder_compact_native_batched': implementation['consumer'],
            'untrained_native_dev': reference_pin,
        },
    }
    old = importlib.import_module('untrained_native_dev')
    if Path(old.__file__).resolve() != BASE / 'untrained_native_dev.py':
        raise ValueError('Reference helper import differs from authenticated source')
    large = wrapper._original_module('large_encoder')
    return wrapper, original, batched, old, large, implementation, {
        'helpers_source_authentication_and_import_wall_seconds': time.perf_counter() - started,
    }


def _metadata(dataset, helpers):
    wrapper, original, _, _, large, _, _ = helpers
    if not isinstance(dataset, dict) or dataset.get('population_role') != 'dev':
        raise ValueError('Only explicit DEV is authorized; final roles are forbidden')
    wrapper._guard_paths(wrapper._artifact_paths(dataset))
    native = original._evaluation_backend('base')
    cfg, source, files = native['development_binding'](dataset, bound=False)
    root = wrapper.OUTPUT_ROOT / 'released_large_reference_v1'
    if not Path(cfg['output']).is_relative_to(root) or Path(cfg['output']) == root:
        raise ValueError('Released-large reference needs its own fresh output namespace')
    if cfg['scope'] == 'constructed_operational' and (
            cfg['device'] != 'cpu' or cfg['precision'] != 'fp32'):
        raise ValueError('Constructed reference execution is CPU FP32 only')
    effective = {key: cfg[key] for key in ('device', 'precision', 'threads')}
    effective['large_encoder'] = {'model_cache': str(large.MODEL_CACHE)}
    declaration = {
        'format': FORMAT, 'role': ('operational' if cfg['scope'] == 'constructed_operational' else 'scientific'),
        'backend': 'large', 'effective_config': effective,
        'pretrained': wrapper._pretrained(effective, 'large'),
    }
    return cfg, source, files, declaration


def _identity(files, declaration, helpers):
    wrapper, _, _, old, _, implementation, _ = helpers
    dependencies = {}
    for name in sorted(old.DEPENDENCIES):
        path = Path(importlib.import_module(name).__file__).resolve(strict=True)
        dependencies[name] = {'path': str(path), **old._file_pin(path, files)}
    pristine = declaration['pretrained']
    return {
        'format': FORMAT, 'kind': REFERENCE_KIND, 'native_encoder': NATIVE_LARGE,
        'policy': dict(old.POLICY), **implementation,
        'runtime': old._runtime(), 'runtime_dependencies': dependencies,
        'model_snapshot': {'path': pristine['snapshot_path'], 'files': pristine['files']},
    }


def prepare(dataset, helpers):
    cfg, _, files, declaration = _metadata(dataset, helpers)
    _trees(helpers[1])  # Validate every counted adapter before publishing a binding.
    return {'format': FORMAT, 'dataset': cfg, 'declaration': declaration,
            'reference': _identity(files, declaration, helpers)}


def _trees(original):
    source = ast.parse((BASE / 'untrained_native_dev.py').read_bytes())
    functions = {}
    for name in ('reconstruct', '_storage', 'score_complete_index', 'run'):
        nodes = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(nodes) != 1:
            raise ValueError('Headless reference function identity changed: ' + name)
        rules = []
        if name == 'reconstruct':
            rules = [
                ("NativeEncoder('e5', device=str(device), precision=cfg['precision'], trainable=False)",
                 '_new_released_encoder(cfg, str(device))', 'expr', 1),
                ('encoder.dimension != 768', 'encoder.dimension != 1024', 'expr', 1),
            ]
        elif name == 'score_complete_index':
            rules = [
                ('output.mkdir(parents=True, exist_ok=False)',
                 '_bounded_mkdir(output, parents=True, exist_ok=False)', 'expr', 1),
                ("np.lib.format.open_memmap(output / 'scores.npy', mode='w+', dtype=np.float32, shape=(len(queries), len(metadata)))",
                 "_bounded_scores(output / 'scores.npy', mode='w+', dtype=np.float32, shape=(len(queries), len(metadata)))", 'expr', 1),
                ("np.save(output / 'queries.npy', query_vectors, allow_pickle=False)",
                 "_bounded_npy(output / 'queries.npy', query_vectors, allow_pickle=False)", 'expr', 1),
                ('digest(Path(__file__))', '_source_sha256()', 'expr', 1),
            ]
        elif name == 'run':
            rules = [
                ("costs['initial_source_and_dependency_pin_validation_wall_seconds'] = pin_seconds",
                 'costs.update(_reference_authentication_costs, prevalidated_reference_identity_comparison_seconds=pin_seconds)', 'stmt', 1),
                ("costs['authentication_io_seconds'] = files.seconds",
                 "costs['manifest_payload_and_runtime_dependency_pin_io_seconds'] = files.seconds", 'stmt', 2),
                ("costs['authentication_bytes_read'] = files.bytes",
                 "costs['manifest_payload_and_runtime_dependency_pin_bytes_read'] = files.bytes", 'stmt', 2),
            ]
        functions[name] = original._adapt(ast.Module(body=nodes, type_ignores=[]), name, rules)
    return functions


def native_dev(config, grant, helpers):
    started = time.perf_counter()
    wrapper, original, batched, old, large, _, helper_costs = helpers
    if type(config) is not dict or set(config) != _KEYS or config.get('format') != FORMAT:
        raise ValueError('A separately bound released-large reference configuration is required')
    cfg, source, files, declaration = _metadata(config['dataset'], helpers)
    identity = _identity(files, declaration, helpers)
    if config['declaration'] != declaration or config['reference'] != identity:
        raise ValueError('Released-large declaration, source/runtime or pristine asset identity changed')
    budget = wrapper._native_execution_context(
        cfg, declaration, grant, purpose='native_dev', execution_config=config)
    evaluator = wrapper._json_sha({'format': FORMAT, 'reference': identity})
    backend = batched._evaluation_backend(original, 'base', budget=budget, evaluator_sha256=evaluator)
    internal = cfg | {'reference': identity}

    def development(candidate, *, bound):
        if bound is not True or candidate != internal:
            raise ValueError('Headless execution differs from the validated DEV configuration')
        return cfg, source, files

    def reference_pins(checked_files, expected):
        if checked_files is not files or expected != identity:
            raise ValueError('Headless execution differs from the authenticated released identity')
        return identity

    def encoder(execution, device):
        return large._new_encoder(declaration['effective_config'], device, execution['precision'])

    namespace = dict(vars(old))
    namespace.update({key: backend[key] for key in (
        '_bounded_mkdir', '_bounded_scores', '_bounded_npy', 'save_json', '_source_sha256')})
    namespace.update(
        dev=SimpleNamespace(**backend), NATIVE_E5=NATIVE_LARGE,
        REFERENCE_KIND=REFERENCE_KIND, _development=development,
        _reference_pins=reference_pins, _new_released_encoder=encoder)
    for name, (tree, _) in _trees(original).items():
        exec(compile(tree, str(MODULE) + '#released_large:' + name, 'exec'), namespace)
    namespace['_reference_authentication_costs'] = helper_costs | {
        'pre_model_declaration_runtime_asset_grant_and_adapter_wall_seconds': time.perf_counter() - started,
        'authentication_cost_scope': (
            'Helper and native-dev validation timers enclose source/asset hashing, imports, '
            'declaration/runtime/grant validation and adapter construction; do not add them '
            'to whole wall. Manifest/payload/runtime-dependency pin counters exclude helper '
            'and pristine-asset hashes. Constructor asset authentication is enclosed by '
            'native_model_and_tokenizer_load_seconds. CLI config/grant loading is whole-only.'
        ),
    }
    return namespace['run'](internal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    bind = commands.add_parser('prepare')
    bind.add_argument('--dataset', type=Path, required=True)
    bind.add_argument('--write-config', type=Path, required=True)
    execute = commands.add_parser('native-dev')
    execute.add_argument('--config', type=Path, required=True)
    execute.add_argument('--grant', type=Path, required=True)
    execute.add_argument('--grant-sha256', required=True)
    args = parser.parse_args()
    helpers = _helpers()
    wrapper = helpers[0]
    if args.command == 'prepare':
        result = prepare(wrapper._read_config(args.dataset), helpers)
        wrapper._guard_paths((args.write_config,))
        result = wrapper._write_new(args.write_config, result)
    else:
        config = wrapper._read_config(args.config)
        wrapper._guard_paths((args.grant,))
        grant = wrapper.pin(args.grant)
        if grant['sha256'] != args.grant_sha256:
            raise ValueError('Execution grant differs from the invocation pin')
        result = native_dev(config, grant, helpers)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
