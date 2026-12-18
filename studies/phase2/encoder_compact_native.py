"""Strict native-DEV and query-free inference consumers for compact encoder runs.

Only private, counted AST clones dispatch to compact storage. Original producers,
parameter policies, complete native populations and strict current-weight checks
are unchanged. Generic inference bindings authenticate published metadata and
neural artifacts without opening any raw training or development query payload.
Binding never constructs a model; loading never writes an output artifact.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
import time

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
BINDING_FORMAT = 'encoder-compact-inference-binding-v1'
BACKEND_FORMAT = 'encoder-compact-native-backend-v1'
ORIGINAL_PINS = {
    'adapted_native_dev': '28bc134e4c15af51e064a99d37d47e49f7e891a137004bee27afed95f5d798d2',
    'large_encoder': '051b6dac0d546b82ebac24adc32891acdd8bc10128b2aeb4cb469b7e96c3da57',
}
_FUNCTIONS = ('development_binding', 'checkpoint_binding', 'reconstruct',
              '_index_identity', 'document_index', 'score_complete_index', 'run',
              'bind_checkpoint')
_EXECUTION_KEYS = {'device', 'precision', 'threads', 'leaf_microbatch_size',
                   'query_microbatch_size'}
_BINDING_KEYS = _EXECUTION_KEYS | {
    'format', 'entrypoint', 'backend', 'backend_identity', 'endpoint_kind',
    'run_directory', 'publication', 'resolved', 'population', 'selection', 'checkpoint',
}
_INPUT_ROLES = {'train_documents', 'train_queries', 'dev_documents', 'dev_queries'}
_SELECTION_KEYS = {'step', 'metric', 'value', 'artifacts', 'resolved_sha256',
                   'population_sha256', 'input_generation_sha256', 'attempt_id'}
_AUXILIARY_PAYLOAD = '_encoder_compact_payload'


def _wrapper():
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    module = importlib.import_module('encoder_compact')
    if Path(module.__file__).resolve() != BASE / 'encoder_compact.py':
        raise ValueError('Compact inference requires the dedicated Phase2 wrapper')
    return module


def _storage():
    module = importlib.import_module('encoder_checkpoint_storage')
    if Path(module.__file__).resolve() != BASE / 'encoder_checkpoint_storage.py':
        raise ValueError('Compact inference storage source differs')
    return module


def _source(name):
    path = BASE / (name + '.py')
    wrapper = _wrapper()
    wrapper._guard_paths((path,))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ORIGINAL_PINS[name]:
        raise ValueError(f'Immutable original native consumer changed: {name}')
    return path, ast.parse(data)


def _original_tree(name, function):
    path, source = _source(name)
    nodes = [node for node in source.body
             if isinstance(node, ast.FunctionDef) and node.name == function]
    if len(nodes) != 1:
        raise ValueError(f'Expected one original function: {name}.{function}')
    return ast.Module(body=[copy.deepcopy(nodes[0])], type_ignores=[])


def _ast_sha(tree):
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _adapt(tree, name, replacements):
    original = _ast_sha(tree)
    rules = []
    for before, after, kind, count in replacements:
        def parse(text):
            return (ast.parse(text, mode='eval').body if kind == 'expr'
                    else ast.parse(text).body[0])
        rules.append((_ast_sha(parse(before)), parse(after), count))
    observed = [0] * len(rules)

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            current = _ast_sha(node)
            for index, (expected, replacement, _) in enumerate(rules):
                if current == expected:
                    observed[index] += 1
                    return ast.copy_location(copy.deepcopy(replacement), node)
            return super().visit(node)

    tree = Adapter().visit(copy.deepcopy(tree))
    if observed != [rule[2] for rule in rules]:
        raise ValueError(f'Unreviewed compact consumer AST shape: {name}: {observed}')
    ast.fix_missing_locations(tree)
    return tree, {
        'function': name, 'original_ast_sha256': original,
        'executed_ast_sha256': _ast_sha(tree),
        'replacements': [{'from': before, 'to': after, 'kind': kind, 'count': count}
                         for before, after, kind, count in replacements],
    }


def _trees(backend):
    if backend not in {'base', 'large'}:
        raise ValueError('Compact native backend must be base or large')
    original_large = {}
    if backend == 'large':
        _source('large_encoder')
        large = _wrapper()._original_module('large_encoder')
        original_large = large._backend_trees()[2]
    result = {}
    for name in _FUNCTIONS:
        parent = original_large.get(name)
        tree = (parent[0] if parent is not None
                else _original_tree('adapted_native_dev', name))
        rules = []
        if name == 'reconstruct':
            rules = [
                ("torch.load(binding['checkpoint']['path'], map_location='cpu', mmap=True, weights_only=False)",
                 "_compact_header(binding['checkpoint']['path'], cfg, resolved)", 'expr', 1),
                ("state = checkpoint['model']",
                 'state = _expanded_model(checkpoint, expected_state, model, cfg, resolved)', 'stmt', 1),
            ]
        elif name == 'checkpoint_binding':
            rules = [
                ('return producer, resolved, latest, selection, binding',
                 'return _native_endpoint_result(cfg, files, producer, resolved, latest, selection, binding)',
                 'stmt', 1),
            ]
        elif name == 'document_index':
            rules = [
                ("output.mkdir(parents=True, exist_ok=True)",
                 "_bounded_mkdir(output, parents=True, exist_ok=True)", 'expr', 1),
                ("directory.mkdir(exist_ok=True)",
                 "_bounded_mkdir(directory, exist_ok=True)", 'expr', 1),
                ("json.loads(manifest_path.read_text())",
                 '_guarded_json(manifest_path)', 'expr', 1),
                ("Path(tempfile.mkdtemp(prefix='.uncommitted_', dir=directory))",
                 '_bounded_temporary(directory)', 'expr', 1),
                ("slice_path.open('wb')", "_bounded_open(slice_path, 'wb')", 'expr', 1),
                ("np.save(temporary / 'vectors.npy', roots, allow_pickle=False)",
                 "_bounded_npy(temporary / 'vectors.npy', roots, allow_pickle=False)", 'expr', 1),
                ('temporary.replace(directory / filename)',
                 '_bounded_replace(temporary, directory / filename)', 'expr', 1),
            ]
        elif name == '_index_identity':
            expression = '_sha(MODULE)' if backend == 'large' else 'digest(Path(__file__))'
            rules = [(expression, '_source_sha256()', 'expr', 1)]
        elif name == 'score_complete_index':
            expression = '_sha(MODULE)' if backend == 'large' else 'digest(Path(__file__))'
            rules = [
                (expression, '_source_sha256()', 'expr', 1),
                ("output.mkdir(parents=True, exist_ok=False)",
                 "_bounded_mkdir(output, parents=True, exist_ok=False)", 'expr', 1),
                ("np.lib.format.open_memmap(output / 'scores.npy', mode='w+', dtype=np.float32, shape=(len(queries), len(metadata)))",
                 "_bounded_scores(output / 'scores.npy', mode='w+', dtype=np.float32, shape=(len(queries), len(metadata)))",
                 'expr', 1),
                ("np.save(output / 'queries.npy', query_vectors, allow_pickle=False)",
                 "_bounded_npy(output / 'queries.npy', query_vectors, allow_pickle=False)", 'expr', 1),
            ]
        elif name == 'bind_checkpoint':
            rules = [('json.loads(latest_path.read_text())',
                      '_capture_json(files, latest_path)[0]', 'expr', 1)]
        adapted, identity = _adapt(tree, name, rules)
        identity['source_module'] = 'adapted_native_dev'
        identity['source_sha256'] = ORIGINAL_PINS['adapted_native_dev']
        if parent is not None:
            identity['original_large_backend'] = parent[1]
        result[name] = adapted, identity
    return result


def backend_identity():
    """Return source/AST identities without importing a model or opening queries."""
    wrapper = _wrapper()
    source_pins = {name: wrapper.pin(BASE / (name + '.py'))
                   for name in ('encoder_compact', 'encoder_checkpoint_storage')}
    for name in ORIGINAL_PINS:
        _source(name)
        source_pins[name] = wrapper.pin(BASE / (name + '.py'))
    producer_tree = _original_tree('large_encoder', '_producer')
    return {
        'format': BACKEND_FORMAT, 'entrypoint': wrapper.pin(MODULE),
        'sources': source_pins,
        'native_dev': {backend: {name: identity for name, (_, identity) in _trees(backend).items()}
                       for backend in ('base', 'large')},
        'generic_large_producer': {
            'source_sha256': ORIGINAL_PINS['large_encoder'],
            'original_ast_sha256': _ast_sha(producer_tree),
            'executed_ast_sha256': _ast_sha(producer_tree), 'replacements': [],
            'lexical_binding': 'resolve_config=published_metadata_only_large_config',
        },
        'lexical_bindings': ['Files=guarded_native_Files', '_producer=validated_original_producer',
                             'compact_header=externally_pinned_reference',
                             'expanded_model=exact_pristine_state_and_trainable_policy'],
        'unchanged': ['native source and complete DEV denominators',
                      'checkpoint schema/step/selection checks',
                      'exact tensor names/shapes/dtypes and finite checks',
                      'complete state hash, strict=True load and frozen parameter hash'],
        'generic_query_payload_opened': False,
    }


def _source_sha256():
    return _wrapper().sha(MODULE)


def _files_class(native):
    class GuardedFiles(native.Files):
        def __init__(self, forbidden=(), *, metadata_only=False):
            super().__init__(forbidden)
            self.metadata_only = metadata_only
            self.raw_queries = (list(BASE.rglob('*.jsonl')) + list(BASE.rglob('*.queries.*'))
                                if metadata_only else [])

        def guard(self, path, *, implementation=False):
            path = Path(path).expanduser().resolve(strict=True)
            forbidden = (*self.forbidden, *self.raw_queries)
            if implementation and not path.is_relative_to(BASE):
                native._forbid_payload_alias(path, forbidden)
            else:
                _wrapper()._guard_paths((path,), forbidden=forbidden)
            if not path.is_file():
                raise ValueError(f'Pinned input is not a regular file: {path}')
            return path

        def check(self, path, expected, *, implementation=False):
            self.guard(path, implementation=implementation)
            return super().check(path, expected, implementation=implementation)

    return GuardedFiles


def _capture_json(files, path):
    path = files.guard(path)
    started = time.perf_counter()
    data = path.read_bytes()
    pin = {'path': str(path), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
    value = json.loads(data)
    files.seconds += time.perf_counter() - started
    files.bytes += len(data)
    files.bindings[str(path)] = pin
    return value, pin


def _compact_header(path, cfg, resolved):
    import torch
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    role = 'inference' if cfg['endpoint_kind'] == 'selected' else 'recovery'
    header = _storage().checkpoint_header(
        payload, role=role, reference=resolved['compact_storage']['reference'])
    if _AUXILIARY_PAYLOAD in header:
        raise ValueError('Compact header uses a consumer-private auxiliary field')
    header = dict(header)
    header[_AUXILIARY_PAYLOAD] = payload
    return header


def _expanded_model(header, pristine, model, cfg, resolved):
    extension = resolved['compact_storage']
    reference = _wrapper()._reference_for_model(model, resolved['config'], extension['declaration'])
    if reference != extension['reference']:
        raise ValueError('Actual pristine model/trainable policy differs from the pinned compact reference')
    role = 'inference' if cfg['endpoint_kind'] == 'selected' else 'recovery'
    expanded = _storage().expand_checkpoint(
        header[_AUXILIARY_PAYLOAD], pristine, reference, role=role)
    return expanded['model']


def _published_large_config(config, resolved, files):
    """Reuse the wrapper's exact large metadata-only validator, never raw hashes."""
    _guard_metadata(config, files)
    cfg, resume, endpoint = _wrapper()._science_resolve(config, 'large', metadata_only=True)
    extension = cfg['large_encoder']
    if (extension['inputs'] != resolved.get('inputs')
            or extension['source_manifests'] != resolved.get('source_manifests')):
        raise ValueError('Published large fitting/provenance identities differ from resolved metadata')
    return cfg, resume, endpoint


def _guard_metadata(value, files):
    """Check pin paths, not raw input paths, before wrapper metadata readers run."""
    if isinstance(value, dict):
        if isinstance(value.get('path'), str) and 'sha256' in value:
            files.guard(value['path'], implementation=True)
        for key, child in value.items():
            if key not in {'inputs', 'source_manifests'}:
                _guard_metadata(child, files)
    elif isinstance(value, list):
        for child in value:
            _guard_metadata(child, files)


def _producer(resolved, files):
    if files.metadata_only:
        declaration = resolved.get('compact_storage', {}).get('declaration', {})
        _guard_metadata(declaration, files)
        authority = declaration.get('authority', {})
        if isinstance(authority, dict) and {'path', 'sha256'} <= set(authority):
            raw = files.json(authority['path'], authority['sha256'])
            _guard_metadata(raw, files)
    declaration = _wrapper().validate_resolved(
        resolved, files=files, metadata_only=files.metadata_only)
    if declaration['backend'] == 'base':
        return _wrapper()._original_module('adapted_native_dev')._producer(resolved, files)
    large = _wrapper()._original_module('large_encoder')
    if not files.metadata_only:
        return large._producer(resolved, files)
    # Unchanged original body, private lexical dispatch only. Its source identity,
    # implementation set and interface checks stay original, never monkeypatched.
    tree = _original_tree('large_encoder', '_producer')
    namespace = dict(vars(large))
    namespace['resolve_config'] = lambda cfg: _published_large_config(cfg, resolved, files)
    exec(compile(tree, str(large.MODULE) + '#compact_query_free_producer', 'exec'), namespace)
    return namespace['_producer'](resolved, files)


def _bounded_io(native, budget):
    """Lexical writers cover every native output byte, never global IO hooks."""
    def required():
        if budget is None:
            raise ValueError('Native output writing requires an explicit execution grant')
        return budget

    def guarded(path):
        path = Path(path).resolve(strict=False)
        _wrapper()._guard_paths((path,))
        return required().path(path)

    def mkdir(path, *, parents=False, exist_ok=False):
        path = guarded(path)
        return required().mkdir(path, parents=parents, exist_ok=exist_ok)

    def opened(path, mode):
        path = guarded(path)
        mkdir(path.parent, parents=True, exist_ok=True)
        return required().open(path, mode)

    def save_json(path, value):
        path = guarded(path)
        _wrapper()._guard_paths((path.with_suffix(path.suffix + '.tmp'),))
        mkdir(path.parent, parents=True, exist_ok=True)
        required().json(path, value)

    def temporary(directory):
        directory = guarded(directory)
        required().check(8192)
        path = Path(native.tempfile.mkdtemp(prefix='.uncommitted_', dir=directory))
        required().sync_ancestry(path)
        return path

    def replace(source, destination):
        source, destination = guarded(source), guarded(destination)
        return required().replace(source, destination)

    def npy(path, values, *, allow_pickle=False):
        if allow_pickle is not False:
            raise ValueError('Native numeric outputs never serialize objects')
        array = native.np.asarray(values, order='C')
        if array.dtype.hasobject:
            raise ValueError('Native numeric outputs never contain object arrays')
        with opened(path, 'wb') as handle:
            native.np.lib.format.write_array_header_1_0(
                handle, native.np.lib.format.header_data_from_array_1_0(array))
            data = memoryview(array).cast('B')
            for start in range(0, data.nbytes, 8 << 20):
                handle.write(data[start:start + (8 << 20)])

    def lines(path, rows):
        with opened(path, 'wb') as handle:
            for row in rows:
                handle.write((json.dumps(row, allow_nan=False) + '\n').encode())

    class Scores:
        def __init__(self, path, *, mode, dtype, shape):
            if mode != 'w+' or len(shape) != 2 or any(type(size) is not int or size < 1 for size in shape):
                raise ValueError('Native scores require one complete, positive two-dimensional axis')
            self.shape, self.dtype = shape, native.np.dtype(dtype)
            if self.dtype != native.np.dtype('float32'):
                raise ValueError('Native score outputs must be float32')
            self.position = 0
            self.handle = opened(path, 'wb')
            native.np.lib.format.write_array_header_1_0(self.handle, {
                'descr': native.np.lib.format.dtype_to_descr(self.dtype),
                'fortran_order': False, 'shape': self.shape,
            })

        def __setitem__(self, position, value):
            if type(position) is not int or position != self.position or position >= self.shape[0]:
                raise ValueError('Native score rows must be written once, in complete-axis order')
            row = native.np.asarray(value, dtype=self.dtype, order='C')
            if row.shape != (self.shape[1],):
                raise ValueError('Native score row differs from the full candidate denominator')
            data = memoryview(row).cast('B')
            if self.handle.write(data) != data.nbytes:
                raise OSError('Incomplete bounded native score write')
            self.position += 1

        def flush(self):
            if self.position != self.shape[0]:
                raise ValueError('An incomplete score matrix cannot be published')
            self.handle.flush()
            self.handle.close()
            self.handle = None

        def __del__(self):
            handle = getattr(self, 'handle', None)
            if handle is not None:
                handle.close()

    def read_shards(directory, manifest):
        for shard in manifest['shards']:
            _wrapper()._guard_paths(tuple(directory / shard['directory'] / name
                                         for name in ('vectors.npy', 'axis.jsonl')))
        return native._read_shards(directory, manifest)

    return {
        '_bounded_mkdir': mkdir, '_bounded_open': opened, '_bounded_temporary': temporary,
        '_bounded_replace': replace, '_bounded_npy': npy, '_bounded_scores': Scores,
        '_dump_lines': lines, 'save_json': save_json, '_read_shards': read_shards,
    }


def _guarded_json(path):
    _wrapper()._guard_paths((path,))
    return json.loads(Path(path).read_text())


def _evaluation_backend(backend, *, budget=None):
    wrapper = _wrapper()
    native = wrapper._original_module('adapted_native_dev')
    if backend == 'large':
        namespace = dict(wrapper._original_module('large_encoder')._evaluation_backend())
    elif backend == 'base':
        namespace = dict(vars(native))
    else:
        raise ValueError('Unknown compact native backend')
    namespace.update(Files=_files_class(native), _producer=_producer,
                     _compact_header=_compact_header, _expanded_model=_expanded_model,
                     _native_endpoint_result=_native_endpoint_result,
                     _source_sha256=_source_sha256, _capture_json=_capture_json,
                     _guarded_json=_guarded_json)
    namespace.update(_bounded_io(native, budget))
    for name, (tree, _) in _trees(backend).items():
        exec(compile(tree, str(MODULE) + '#' + backend + ':' + name, 'exec'), namespace)
    return namespace


def _run_directory(value):
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError('An explicit compact run directory is required')
    path = Path(value).expanduser().resolve(strict=True)
    root = (_wrapper().OUTPUT_ROOT / 'runs').resolve(strict=False)
    if path.parent != root or not path.is_dir():
        raise ValueError('Only a dedicated encoder_compact_v1/runs/<run_id> producer is admitted')
    _wrapper()._guard_paths(tuple(path / name for name in ('latest.json', 'resolved.json', 'population.json')))
    return path


def _dev_output(config):
    if not isinstance(config, dict) or not isinstance(config.get('output'), (str, Path)):
        raise ValueError('An explicit compact native-DEV output is required')
    output = Path(config['output']).expanduser().resolve(strict=False)
    root = (_wrapper().OUTPUT_ROOT / 'native_dev').resolve(strict=False)
    _wrapper()._guard_paths((*_wrapper()._artifact_paths(config), output))
    if not output.is_relative_to(root) or output == root:
        raise ValueError('Native outputs belong to encoder_compact_v1/native_dev/<fresh_name>')


def _pin_schema(value):
    if (not isinstance(value, dict) or set(value) != {'path', 'sha256', 'bytes'}
            or not isinstance(value['path'], str) or not value['path']
            or type(value['bytes']) is not int or value['bytes'] < 1
            or not isinstance(value['sha256'], str)
            or re.fullmatch('[0-9a-f]{64}', value['sha256']) is None):
        raise ValueError('Every generic inference artifact needs an exact path/SHA256/bytes pin')
    return value

def _read_json(files, path, expected=None):
    if expected is None:
        return _capture_json(files, path)
    _pin_schema(expected)
    value = files.json(path, expected['sha256'])
    actual = files.bindings[str(Path(path).resolve(strict=True))]
    if actual != expected:
        raise ValueError('Generic inference JSON path/size differs from its external pin')
    return value, actual


def _execution(values):
    if (not isinstance(values['device'], str)
            or re.fullmatch('cpu|cuda(?::[0-9]+)?', values['device']) is None
            or values['precision'] not in {'fp32', 'bf16'}
            or values['device'] == 'cpu' and values['precision'] != 'fp32'):
        raise ValueError('Explicit CPU FP32 or supported CUDA inference precision is required')
    for key in _EXECUTION_KEYS - {'device', 'precision'}:
        if type(values[key]) is not int or values[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    return {key: values[key] for key in sorted(_EXECUTION_KEYS)}


def _published_identity(producer, resolved, population, population_sha, run, files):
    original = resolved.get('config', {})
    if (not isinstance(original, dict) or original.get('run_id') != run.name
            or set(resolved.get('inputs', {})) != _INPUT_ROLES):
        raise ValueError('Published compact run/config/input roles differ')
    for role, entry in resolved['inputs'].items():
        if (not isinstance(entry, dict) or set(entry) != {'path', 'sha256'}
                or entry['path'] != original.get(role)):
            raise ValueError('Published config/input identity differs')
        if not isinstance(entry['sha256'], str) or re.fullmatch('[0-9a-f]{64}', entry['sha256']) is None:
            raise ValueError('Published input has no complete SHA256 identity')
        if role.endswith('queries'):
            files.raw_queries.append(Path(entry['path']).resolve(strict=True))
    effective, resume, endpoint = (
        _published_large_config(original, resolved, files)
        if resolved['compact_storage']['declaration']['backend'] == 'large'
        else producer.resolve_config(original))
    if effective != original or resume or endpoint != original['steps']:
        raise ValueError('Published producer configuration does not reconstruct canonically')
    encoder = 'e5_large_v2' if resolved['compact_storage']['declaration']['backend'] == 'large' else 'e5'
    if (original['encoder'] != encoder or original['query_length_policy'] != 'full_native_blocks'
            or resolved.get('scope', {}).get('final_comparative_outcomes_opened') is not False):
        raise ValueError('Only all-token, final-unopened original encoder producers are admitted')
    manifests = resolved.get('source_manifests')
    expected_manifests = set(original['source_manifests']) | (
        {original['dev_native_manifest']} if original['dev_native_manifest'] else set())
    if not isinstance(manifests, dict) or set(manifests) != expected_manifests:
        raise ValueError('Published source-manifest bindings are incomplete')
    for path, sha in manifests.items():
        if (not isinstance(path, str) or str(Path(path).resolve(strict=True)) != path
                or not isinstance(sha, str) or re.fullmatch('[0-9a-f]{64}', sha) is None):
            raise ValueError('Published source-manifest metadata identity is invalid')
    authenticated_manifests = {path: files.json(path, sha) for path, sha in manifests.items()}
    reservation = authenticated_manifests.get(original['population_reservation'], {})
    if (not {resolved['inputs'][key]['sha256'] for key in ('train_documents', 'train_queries')}
            <= set(reservation.get('permitted_training_input_sha256', []))
            or not set(original['train_sources']) <= set(reservation.get('permitted_training_sources', []))):
        raise ValueError('Published fitting inputs/sources lack prospective admission')
    if (resolved.get('population_file_sha256') != population_sha
            or producer._json_hash(population) != resolved.get('population_content_sha256')):
        raise ValueError('Published compact population identity/content changed')
    generated = producer._json_hash({
        'inputs': resolved['inputs'], 'source_manifests': manifests,
        'population': resolved['population_content_sha256'], 'native_policy': resolved['native_policy'],
    })
    if generated != resolved.get('input_generation_sha256'):
        raise ValueError('Published producer input-generation identity is invalid')
    return original, generated


def _selected_generation(run, latest, resolved, resolved_sha, population_sha, files, producer):
    name, sha = latest.get('selection_manifest'), latest.get('selection_sha256')
    if name is None and sha is None:
        return None, None, None
    if not isinstance(name, str) or not name or not isinstance(sha, str) or re.fullmatch('[0-9a-f]{64}', sha) is None:
        raise ValueError('Current selected publication is incomplete')
    path = producer._safe_artifact(run, name)
    selection = files.json(path, sha)
    if not isinstance(selection, dict) or set(selection) != _SELECTION_KEYS:
        raise ValueError('Selected generation metadata fields differ from the original producer')
    original = resolved['config']
    policy = resolved.get('selection_policy', {})
    step = selection['step']
    if (type(step) is not int or step not in original['eval_steps'] or step < 1
            or step > latest.get('step', -1) or selection['metric'] != 'query_macro/nDCG@10'
            or policy.get('steps') != original['eval_steps'] or policy.get('metric') != selection['metric']
            or policy.get('initial_is_selectable') is not False
            or policy.get('off_grid_stop_is_selectable') is not False
            or policy.get('strict_improvement') is not True
            or selection['resolved_sha256'] != resolved_sha
            or selection['population_sha256'] != population_sha
            or selection['input_generation_sha256'] != resolved['input_generation_sha256']):
        raise ValueError('Current selected endpoint violates original selection/input/population identity')
    artifacts = selection['artifacts']
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError('Selected generation has no authenticated artifacts')
    checkpoints = [name for name in artifacts if Path(name).suffix == '.pt']
    if (len(checkpoints) != 1 or Path(checkpoints[0]).name != 'checkpoint.pt'
            or any(Path(name).name == 'recovery.pt' for name in artifacts)):
        raise ValueError('Selected artifacts must contain inference checkpoint.pt only, never recovery.pt')
    checkpoint = producer._safe_artifact(run, checkpoints[0])
    if checkpoint.parent != path.parent:
        raise ValueError('Selected checkpoint does not belong to its actual selection generation')
    for artifact, expected in artifacts.items():
        files.check(producer._safe_artifact(run, artifact), expected)
    return selection, files.bindings[str(path)], checkpoint


def _role_artifacts(run, latest, selected_checkpoint, producer, files):
    recovery = producer._safe_artifact(run, latest.get('checkpoint', ''))
    files.guard(recovery)
    if recovery.name != 'recovery.pt':
        raise ValueError('Compact recovery publication must identify recovery.pt, not an inference checkpoint')
    if (not isinstance(latest.get('checkpoint_sha256'), str)
            or re.fullmatch('[0-9a-f]{64}', latest['checkpoint_sha256']) is None):
        raise ValueError('Published recovery checkpoint SHA256 is invalid')
    if selected_checkpoint is not None and (
            recovery == selected_checkpoint or recovery.samefile(selected_checkpoint)):
        raise ValueError('Selected inference and recovery endpoints must be distinct artifacts')
    return recovery


def _native_endpoint_result(cfg, files, producer, resolved, latest, selection, binding):
    run = Path(cfg['run_directory'])
    current, _, selected_checkpoint = _selected_generation(
        run, latest, resolved, cfg['resolved_sha256'], cfg['population_sha256'], files, producer)
    recovery = _role_artifacts(run, latest, selected_checkpoint, producer, files)
    if cfg['endpoint_kind'] == 'selected':
        if current != selection or Path(binding['checkpoint']['path']) != selected_checkpoint:
            raise ValueError('Native selected endpoint is not the current selected publication')
    elif Path(binding['checkpoint']['path']) != recovery:
        raise ValueError('Native endpoint-only binding is not the current recovery publication')
    return producer, resolved, latest, selection, binding


def _probe_declaration(run, resolved_sha=None):
    native = _wrapper()._original_module('adapted_native_dev')
    files = _files_class(native)()
    if resolved_sha is None:
        resolved, _ = _capture_json(files, run / 'resolved.json')
    else:
        resolved = files.json(run / 'resolved.json', resolved_sha)
    return _wrapper().validate_resolved(resolved, files=files)


def bind_native_dev(dataset_config, run_directory, endpoint_kind='selected'):
    """Bind complete native DEV using the compact producer's actual selected role."""
    _dev_output(dataset_config)
    run = _run_directory(run_directory)
    _wrapper()._guard_paths(_wrapper()._artifact_paths({**dataset_config, 'run_directory': str(run)}))
    backend = _evaluation_backend(_probe_declaration(run)['backend'])
    return backend['bind_checkpoint'](dataset_config, str(run), endpoint_kind)


def _native_invocation(config, grant, *, purpose):
    _dev_output(config)
    run = _run_directory(config.get('run_directory'))
    wrapper = _wrapper()
    wrapper._guard_paths(wrapper._artifact_paths(config))
    native = wrapper._original_module('adapted_native_dev')
    cfg = native._config(config)
    declaration = _probe_declaration(run, cfg['resolved_sha256'])
    budget = wrapper._native_execution_context(
        cfg, declaration, grant, purpose=purpose, execution_config=cfg)
    return cfg, _evaluation_backend(declaration['backend'], budget=budget)


def run_native_dev(config, *, grant):
    """Run complete native scoring only under its separate execution allocation."""
    cfg, backend = _native_invocation(config, grant, purpose='native_dev')
    return backend['run'](cfg)


def _generic_endpoint(run, endpoint_kind, execution, expected=None):
    if endpoint_kind not in {'selected', 'endpoint_only'}:
        raise ValueError('Explicit selected or endpoint_only inference role is required')
    wrapper = _wrapper()
    native = wrapper._original_module('adapted_native_dev')
    files = _files_class(native)(metadata_only=True)
    latest, publication_pin = _read_json(files, run / 'latest.json', None if expected is None else expected['publication'])
    resolved, resolved_pin = _read_json(files, run / 'resolved.json', None if expected is None else expected['resolved'])
    if not isinstance(resolved, dict):
        raise ValueError('Published resolved producer must be a JSON object')
    if not isinstance(latest, dict) or latest.get('schema') != 1 or latest.get('resolved_sha256') != resolved_pin['sha256']:
        raise ValueError('Publication does not identify the externally pinned compact resolved producer')
    for role in ('train_queries', 'dev_queries'):
        value = resolved.get('config', {}).get(role) if isinstance(resolved, dict) else None
        if isinstance(value, str):
            files.raw_queries.append(Path(value).resolve(strict=True))
    population, population_pin = _read_json(files, run / 'population.json', None if expected is None else expected['population'])
    producer = _producer(resolved, files)
    original, generated = _published_identity(
        producer, resolved, population, population_pin['sha256'], run, files)
    if type(latest.get('step')) is not int or not 0 <= latest['step'] <= original['steps']:
        raise ValueError('Published recovery step lies outside the original schedule')
    selection, selection_pin, selected_checkpoint = _selected_generation(
        run, latest, resolved, resolved_pin['sha256'], population_pin['sha256'], files, producer)
    recovery = _role_artifacts(run, latest, selected_checkpoint, producer, files)
    if endpoint_kind == 'selected':
        if selection is None:
            raise ValueError('No selected publication exists; recovery is a distinct endpoint_only role')
        checkpoint = selected_checkpoint
        checkpoint_sha = selection['artifacts'][str(checkpoint.relative_to(run))]
        step = selection['step']
    else:
        checkpoint, checkpoint_sha, step = recovery, latest['checkpoint_sha256'], latest['step']
    checkpoint_pin = files.check(checkpoint, checkpoint_sha)
    active_selection_pin = selection_pin if endpoint_kind == 'selected' else None
    identity = backend_identity()
    binding = execution | {
        'format': BINDING_FORMAT, 'entrypoint': str(MODULE),
        'backend': resolved['compact_storage']['declaration']['backend'], 'backend_identity': identity,
        'endpoint_kind': endpoint_kind, 'run_directory': str(run),
        'publication': publication_pin, 'resolved': resolved_pin, 'population': population_pin,
        'selection': active_selection_pin, 'checkpoint': checkpoint_pin,
    }
    if expected is not None and binding != expected:
        raise ValueError('Generic inference binding no longer matches the exact current selected/recovery publication')
    cfg = execution | {'endpoint_kind': endpoint_kind, 'run_directory': str(run),
                       'resolved_sha256': resolved_pin['sha256']}
    endpoint = {
        'endpoint_kind': endpoint_kind, 'optimizer_step': step,
        'publication': publication_pin, 'resolved': resolved_pin, 'population': population_pin,
        'checkpoint': checkpoint_pin,
        'selection_sha256': active_selection_pin['sha256'] if active_selection_pin is not None else None,
        'selection_manifest': latest.get('selection_manifest') if endpoint_kind == 'selected' else None,
        'input_generation_sha256': generated, 'implementation_sha256': resolved['implementation_sha256'],
        'training_precision': original['precision'], 'training_development_population': original['dev_population'],
        'input_files': copy.deepcopy(resolved['inputs']), 'source_manifests': copy.deepcopy(resolved['source_manifests']),
        'raw_input_payloads_opened': False,
    }
    return binding, cfg, producer, resolved, latest, selection if endpoint_kind == 'selected' else None, endpoint, files


def bind_inference(run_directory, endpoint_kind='selected', *, device='cpu', precision='fp32',
                   threads=1, leaf_microbatch_size=1, query_microbatch_size=1):
    """Capture a strict generic endpoint binding; no DEV declaration or query read."""
    execution = _execution({'device': device, 'precision': precision, 'threads': threads,
                            'leaf_microbatch_size': leaf_microbatch_size,
                            'query_microbatch_size': query_microbatch_size})
    return _generic_endpoint(_run_directory(run_directory), endpoint_kind, execution)[0]


def _generic_config(config):
    if not isinstance(config, dict) or set(config) != _BINDING_KEYS:
        raise ValueError('Generic compact inference binding fields differ from the explicit format')
    if (config['format'] != BINDING_FORMAT or config['entrypoint'] != str(MODULE)
            or config['backend'] not in {'base', 'large'}
            or config['endpoint_kind'] not in {'selected', 'endpoint_only'}):
        raise ValueError('Generic inference entrypoint/backend/role differs')
    for key in ('publication', 'resolved', 'population', 'checkpoint'):
        _pin_schema(config[key])
    if config['endpoint_kind'] == 'selected':
        _pin_schema(config['selection'])
    elif config['selection'] is not None:
        raise ValueError('A recovery binding cannot assert selected status')
    if config['backend_identity'] != backend_identity():
        raise ValueError('Generic inference producer/source/AST identity changed')
    return _execution(config)


def load_inference(config, *, grant):
    """Strictly reconstruct a generic or native-DEV compact inference endpoint."""
    if isinstance(config, dict) and config.get('format') == BINDING_FORMAT:
        execution = _generic_config(config)
        run = _run_directory(config['run_directory'])
        _, cfg, producer, resolved, latest, selection, endpoint, files = _generic_endpoint(
            run, config['endpoint_kind'], execution, expected=config)
        declaration = resolved['compact_storage']['declaration']
        _guard_metadata(grant, files)
        _guard_metadata(declaration['pretrained'], files)
        budget = _wrapper()._native_execution_context(
            cfg, declaration, grant, purpose='inference', execution_config=config)
        backend = _evaluation_backend(config['backend'], budget=budget)
        source = None
    else:
        configured, backend = _native_invocation(config, grant, purpose='native_inference')
        cfg, source, files = backend['development_binding'](configured)
        producer, resolved, latest, selection, endpoint = backend['checkpoint_binding'](cfg, files)
    model, effective, state_hash, model_bytes, costs = backend['reconstruct'](
        cfg, producer, resolved, latest, selection, endpoint)
    costs['authentication_io_seconds'] = files.seconds
    costs['authentication_bytes_read'] = files.bytes
    info = {'effective_config': effective, 'endpoint': endpoint,
            'state_sha256': state_hash, 'model_bytes': model_bytes, 'costs': costs,
            'backend_identity': backend_identity(), 'query_payload_opened': False}
    if source is not None:
        info['source'] = source
    return model, info
