"""Separately authenticated, byte-identical batched compact native-DEV consumer.

CLI:
  prepare --native-config ORIGINAL_BOUND_JSON --write-config NEW_WRAPPER_JSON
  native-dev --config WRAPPER_JSON --grant GRANT_JSON --grant-sha256 SHA256

The exact wrapper schema is {format, native_config, consumer, dependencies}.
format is encoder-compact-native-batched-config-v1; native_config is the original
bound native-DEV object, unchanged. consumer and every dependencies value are
exact {path, sha256, bytes} source pins. Dependency names/hashes are fixed below.
There is no buffer/configuration tuning parameter: the coalescer holds at most
one MiB. prepare exclusively creates its output under encoder_compact.CONFIG_ROOT
and authenticates the existing endpoint without constructing/loading a model.

Execution needs the original exact eleven-key execution-grant/2 with
purpose=native_dev and execution_config_sha256 equal to encoder_compact._json_sha
of the WHOLE wrapper object, not native_config or the wrapper file's raw bytes.
The evaluator identity hashes this consumer plus all original source pins, so an
original consumer's index cannot be adopted. Only private lexical IO/source
callbacks change; original science, guards, publication and durability remain.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
ROOT = BASE.parent.parent
FORMAT = 'encoder-compact-native-batched-config-v1'
_IDENTITY_FORMAT = 'encoder-compact-native-batched-evaluator-v1'
_BUFFER_CAPACITY = 1 << 20
_CONFIG_KEYS = {'format', 'native_config', 'consumer', 'dependencies'}
_SOURCE_SHA256 = {
    'encoder_compact': '090c7588edb2ceb574d9c140e226a2dad18b0e4c2c71f0a639d5130f887e00af',
    'encoder_compact_native': '258b5df7551dc9dc147f7cb542d3773519ec9fe007d16e57acc71f85b346ec22',
    'encoder_checkpoint_storage': '421ae1998b62e2a8a677ad90414bcfd03f726b02bdd2bd13e2f23fc4dc1e528f',
    'adapt_encoder': '3446e704be2fbffd8f07182e1af35cc088fc83ea1b035bfb55e0d5a7975383d6',
    'encoding': '291dd01c5668bfcef28ea080ea46e683b2eb4789d0ca794d793cab6551d47a72',
    'adapted_native_dev': '28bc134e4c15af51e064a99d37d47e49f7e891a137004bee27afed95f5d798d2',
    'large_encoder': '051b6dac0d546b82ebac24adc32891acdd8bc10128b2aeb4cb469b7e96c3da57',
    'native': 'ffae9e6fc422c808fb504d23329330a88b58e2da6b032aa421e1918a47da16a5',
    'retrieval': 'ecdb626609cf3adfc8b9c7a6a006ee3e4f0b94a8effaaa92d4bbff7613ea9253',
    'onevector.models': '971e3d772a7f0dc35c9e0767b95c39900a1ec0a1807868e3de32b18c5c9d89dd',
    'onevector.artifacts': '8c2cc39a34298518739a47e71bc08337f1e2da28a14671ff5868f43b2bd862d4',
    'onevector.evaluate': '338b739e60f2d51455bd20c75f8d756f8d6782f9b7f8291c4d54239188b14308',
}
_SOURCE_PATHS = {
    name: (ROOT / 'src/onevector' / (name.split('.', 1)[1] + '.py')
           if name.startswith('onevector.') else BASE / (name + '.py'))
    for name in _SOURCE_SHA256
}


def _source_bytes(path, expected, guard, forbidden):
    """Read only canonical source files, after name/inode checks, before decoding."""
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Consumer dependency is not its canonical regular source: {path}')
    if guard is None:
        # Bootstrap ONLY the hard-pinned original guard. Its two checks are
        # metadata-only; never open a final payload to discover its identity.
        if any(other.exists() and path.samefile(other) for other in forbidden):
            raise ValueError('Original guard source aliases a forbidden final query payload')
        if '.queries.' in path.name and path.name not in {'train.queries.jsonl', 'dev.queries.jsonl'}:
            raise ValueError('A query payload cannot supply the original source guard')
    else:
        guard(path, forbidden)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'Immutable batched native dependency changed: {path}')
    return {'path': str(path), 'sha256': digest, 'bytes': len(data)}, data


def _original_guard(forbidden):
    """Reuse just the authenticated original guard, without model-library imports."""
    name = 'adapted_native_dev'
    path = _SOURCE_PATHS[name]
    pin, data = _source_bytes(path, _SOURCE_SHA256[name], None, forbidden)
    names = {'_same', '_forbid_payload_alias'}
    nodes = [node for node in ast.parse(data).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names) or {node.name for node in nodes} != names:
        raise ValueError('Expected the exact original native path guard functions')
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path) + '#batched_source_guard',
                 'exec'), namespace)
    guard = namespace['_forbid_payload_alias']
    guard(path, forbidden)
    return guard, pin


def _import_source(name):
    path = _SOURCE_PATHS[name]
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None or Path(spec.origin).resolve(strict=True) != path:
        raise ValueError(f'Original helper import is not its authenticated source: {name}')
    module = importlib.import_module(name)
    if Path(module.__file__).resolve(strict=True) != path:
        raise ValueError(f'Original helper module source differs: {name}')
    return module


def _implementation():
    """Authenticate every original source before importing helpers/decoding JSON."""
    forbidden = tuple(path for path in BASE.rglob('*.queries.*')
                      if path.name not in {'train.queries.jsonl', 'dev.queries.jsonl'})
    guard, guard_pin = _original_guard(forbidden)
    dependencies = {}
    for name, expected in _SOURCE_SHA256.items():
        dependencies[name] = (guard_pin if name == 'adapted_native_dev' else
                              _source_bytes(_SOURCE_PATHS[name], expected, guard, forbidden)[0])
    consumer, _ = _source_bytes(MODULE, None, guard, forbidden)
    for directory in (ROOT / 'src', BASE):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    # These three modules contain only stdlib imports at module scope. The
    # original namespace builders perform all subsequent producer validation.
    _import_source('large_encoder')
    wrapper = _import_source('encoder_compact')
    wrapper._guard_paths((MODULE, *(path for path in _SOURCE_PATHS.values()
                                   if path.is_relative_to(BASE))))
    original = _import_source('encoder_compact_native')
    return wrapper, original, {'consumer': consumer, 'dependencies': dependencies}


class _CoalescingFile:
    """Binary context adapter; EVERY physical write goes through the old writer.

    A fixed-capacity bytearray owns small writes. Capacity-sized/oversized records
    bypass that array only after pending bytes have been written through base.
    Positive short writes are completed through base.write again (and therefore
    checked again). A failed write poisons the context even if its caller catches
    the error; exception exits discard pending bytes and invoke original cleanup.
    """
    def __init__(self, base):
        self._base = base
        self._pending = 0
        self._closed = False
        self._failed = False
        try:
            self._buffer = bytearray(_BUFFER_CAPACITY)
        except BaseException:
            self._abort(*sys.exc_info())
            raise

    @property
    def closed(self):
        return self._closed or self._base.closed

    def _check_open(self):
        if self.closed:
            raise ValueError('I/O operation on closed coalesced file')
        if self._failed:
            raise OSError('A failed coalesced file cannot accept or publish further bytes')

    def _poison(self):
        self._failed = True
        self._pending = 0
        self._buffer = None

    def _write_all(self, data):
        position = 0
        while position < data.nbytes:
            written = self._base.write(data[position:])
            if type(written) is not int or written <= 0 or written > data.nbytes - position:
                raise OSError('Incomplete or invalid bounded coalesced write')
            position += written

    def _flush_pending(self):
        if self._pending:
            with memoryview(self._buffer)[:self._pending] as data:
                self._write_all(data)
            self._pending = 0

    def write(self, data):
        self._check_open()
        try:
            with memoryview(data).cast('B') as content:
                size = content.nbytes
                if size >= _BUFFER_CAPACITY:
                    self._flush_pending()
                    self._write_all(content)
                elif size:
                    if size > _BUFFER_CAPACITY - self._pending:
                        self._flush_pending()
                    end = self._pending + size
                    self._buffer[self._pending:end] = content
                    self._pending = end
                    if end == _BUFFER_CAPACITY:
                        self._flush_pending()
                return size
        except BaseException:
            self._poison()
            raise

    def flush(self):
        self._check_open()
        try:
            self._flush_pending()
            self._base.flush()
        except BaseException:
            self._poison()
            raise

    def _abort(self, exception_type, exception, traceback):
        self._poison()
        self._closed = True
        try:
            # In particular, do NOT call flush/close's successful durability
            # path after an exception. Original __exit__ closes failed evidence.
            self._base.__exit__(exception_type, exception, traceback)
        except BaseException as cleanup_error:
            # Retain the first failure (including cap/floor or serialization
            # failure), while exposing any secondary close error as a note.
            exception.add_note(f'Original bounded-file cleanup also failed: {cleanup_error!r}')
        return False

    def close(self):
        if self._closed:
            return
        try:
            self.flush()
            self._base.close()
        except BaseException:
            self._failed = True
            self._abort(*sys.exc_info())
            raise
        finally:
            self._pending = 0
            self._buffer = None
            self._closed = True

    def __enter__(self):
        self._check_open()
        self._base.__enter__()
        return self

    def __exit__(self, exception_type, exception, traceback):
        if exception_type is not None:
            return self._abort(exception_type, exception, traceback)
        if self._failed:
            error = OSError('Failed coalesced output cannot be published')
            if not self._closed:
                self._abort(type(error), error, None)
            raise error
        self.close()
        return False


def _evaluation_backend(original, backend, *, budget, evaluator_sha256):
    # DO NOT copy this dictionary: original cloned functions' __globals__ must
    # refer to the very private namespace whose callbacks we replace here.
    namespace = original._evaluation_backend(backend, budget=budget)
    opened = namespace['_bounded_open']

    def coalesced_open(path, mode):
        base = opened(path, mode)
        if mode == 'wb' and Path(path).name == 'input.documents.jsonl':
            return _CoalescingFile(base)
        return base

    def lines(path, rows):
        with _CoalescingFile(opened(path, 'wb')) as handle:
            for row in rows:
                handle.write((json.dumps(row, allow_nan=False) + '\n').encode('utf-8'))

    namespace.update(_bounded_open=coalesced_open, _dump_lines=lines,
                     _source_sha256=lambda: evaluator_sha256)
    return namespace


def _validate_config(config, original, implementation):
    if (type(config) is not dict or set(config) != _CONFIG_KEYS or config['format'] != FORMAT
            or type(config['native_config']) is not dict):
        raise ValueError('An exact batched native wrapper configuration is required')
    original._pin_schema(config['consumer'])
    dependencies = config['dependencies']
    if type(dependencies) is not dict or set(dependencies) != set(_SOURCE_SHA256):
        raise ValueError('Every exact original batched-consumer dependency pin is required')
    for pin in dependencies.values():
        original._pin_schema(pin)
    # Never follow paths supplied by these pins. Sources were guarded, read and
    # authenticated at their fixed canonical paths before this JSON was decoded.
    if (config['consumer'] != implementation['consumer']
            or dependencies != implementation['dependencies']):
        raise ValueError('Batched consumer/source path, SHA256 or byte identity changed')
    return config['native_config']


def _native_metadata(config, wrapper, original):
    # Keep the original _native_invocation's ordering and validators, but pass
    # the WHOLE wrapper to its execution-context grant validator below.
    original._dev_output(config)
    run = original._run_directory(config.get('run_directory'))
    wrapper._guard_paths(wrapper._artifact_paths(config))
    native = wrapper._original_module('adapted_native_dev')
    cfg = native._config(config)
    declaration = original._probe_declaration(run, cfg['resolved_sha256'])
    return cfg, declaration


def _prepare_config(native_config, wrapper, original, implementation):
    cfg, declaration = _native_metadata(native_config, wrapper, original)
    backend = original._evaluation_backend(declaration['backend'])
    configured, _, files = backend['development_binding'](cfg)
    backend['checkpoint_binding'](configured, files)
    return {'format': FORMAT, 'native_config': native_config, **implementation}


def _run_native_dev(config, grant, wrapper, original, implementation):
    native_config = _validate_config(config, original, implementation)
    cfg, declaration = _native_metadata(native_config, wrapper, original)
    budget = wrapper._native_execution_context(
        cfg, declaration, grant, purpose='native_dev', execution_config=config)
    evaluator_sha256 = wrapper._json_sha({'format': _IDENTITY_FORMAT, **implementation})
    backend = _evaluation_backend(original, declaration['backend'], budget=budget,
                                  evaluator_sha256=evaluator_sha256)
    return backend['run'](cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--native-config', type=Path, required=True)
    prepare.add_argument('--write-config', type=Path, required=True)
    native = commands.add_parser('native-dev')
    native.add_argument('--config', type=Path, required=True)
    native.add_argument('--grant', type=Path, required=True)
    native.add_argument('--grant-sha256', required=True)
    args = parser.parse_args()
    wrapper, original, implementation = _implementation()
    if args.command == 'prepare':
        wrapper._guard_paths((args.write_config,))
        config = _prepare_config(wrapper._read_config(args.native_config),
                                 wrapper, original, implementation)
        result = wrapper._write_new(args.write_config, config)
    else:
        config = wrapper._read_config(args.config)
        wrapper._guard_paths((args.grant,))
        grant = wrapper.pin(args.grant)
        if grant['sha256'] != args.grant_sha256:
            raise ValueError('Invocation grant SHA differs')
        result = _run_native_dev(config, grant, wrapper, original, implementation)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
