"""Run unchanged Phase2 cache/reference lifecycles on reserved secondary storage.

Use ``[--storage-reservation PATH] cache`` before the original gradient-cache
prepare/train/bind-native-dev/native-dev arguments, or ``reference`` before the
released-large prepare/native-dev arguments. The optional reservation selects an
immutable allocation generation; declarations pin it and both storage adapters.
Existing declarations, run directories and original source files are not migrated.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
CACHE_FORMAT = 'phase2-encoder-gradcache-secondary-lineage-v1'
ENTRYPOINT_SHA256 = {
    'encoder_gradcache': '82330baae9c497c2cecdda184d797c6be889d8b10e558727eafd427650d5537d',
    'released_large_native_dev': 'd18a6118fbd9492ad3175c4f10c46062d97b1fec6d4ed7053d87b4cff84c5f3b',
}


def _private(name, expected):
    """Execute authenticated, unchanged bytes in an unregistered private module."""
    path = BASE / (name + '.py')
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('Secondary dependency is not its canonical regular source: ' + name)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Immutable secondary dependency changed: ' + name)
    spec = importlib.util.spec_from_file_location('_phase2_secondary_' + name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), 'exec'), vars(module))
    return module


def _storage():
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    storage = importlib.import_module('secondary_storage')
    if Path(storage.__file__).resolve(strict=True) != BASE / 'secondary_storage.py':
        raise ValueError('Secondary storage requires its canonical helper')
    return storage


@lru_cache(maxsize=None)
def _cache(reservation=None):
    """Return the original private cache wrapper, bound to one immutable ledger."""
    cache = _private('encoder_gradcache', ENTRYPOINT_SHA256['encoder_gradcache'])
    wrapper = cache._wrapper()
    wrapper.MODULE = MODULE
    wrapper.FORMAT = CACHE_FORMAT
    wrapper.SOURCE_PATHS = {
        **wrapper.SOURCE_PATHS,
        'encoder_gradcache': BASE / 'encoder_gradcache.py',
        'encoder_secondary': MODULE,
    }
    # Retain the original directory/train guards and their closed-over wrapper.
    # Only this private consumer's identity changes; its _wrapper callback stays.
    native = wrapper._original_module('encoder_compact_native')
    native.MODULE = MODULE
    native.BINDING_FORMAT = 'encoder-gradcache-secondary-inference-binding-v1'
    native.BACKEND_FORMAT = 'encoder-gradcache-secondary-native-backend-v1'
    return _storage().bind(wrapper, reservation=reservation)


@lru_cache(maxsize=None)
def _reference(reservation=None):
    reference = _private('released_large_native_dev',
                         ENTRYPOINT_SHA256['released_large_native_dev'])
    original_helpers = reference._helpers
    reference.MODULE = MODULE

    @lru_cache(maxsize=1)
    def helpers():
        # Run the real helper first: all original dependency and batched-consumer
        # pins remain mandatory. Never rebind its globally imported modules.
        loaded = original_helpers()
        _, _, batched, old, large, implementation, costs = loaded
        dependencies = implementation['dependencies']
        wrapper = _private('encoder_compact', dependencies['encoder_compact']['sha256'])
        native = _private('encoder_compact_native',
                          dependencies['encoder_compact_native']['sha256'])
        wrapper.MODULE = MODULE
        wrapper.FORMAT = 'phase2-encoder-compact-secondary-reference-lineage-v1'
        wrapper.SOURCE_PATHS = {
            **wrapper.SOURCE_PATHS,
            'encoder_secondary': MODULE,
            'released_large_native_dev': BASE / 'released_large_native_dev.py',
        }
        original_module = wrapper._original_module
        wrapper._original_module = (
            lambda name: native if name == 'encoder_compact_native' else original_module(name))
        native._wrapper = lambda: wrapper
        native.MODULE = MODULE
        wrapper = _storage().bind(wrapper, reservation=reservation)
        identity_paths = {
            name: wrapper.SOURCE_PATHS[name]
            for name in ('encoder_secondary', 'released_large_native_dev',
                         'secondary_storage', 'secondary_storage_reservation')
        }
        wrapper._guard_paths(tuple(identity_paths.values()))
        implementation = {
            **implementation,
            'dependencies': {
                **dependencies,
                **{name: wrapper.pin(path) for name, path in identity_paths.items()},
            },
        }
        return wrapper, native, batched, old, large, implementation, costs

    reference._helpers = helpers
    return reference


def _reference_helpers(reservation=None):
    """Return the released reference's real helpers with private storage bindings."""
    return _reference(reservation)._helpers()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage-reservation', type=Path,
                        help='immutable secondary-storage reservation ledger')
    parser.add_argument('family', choices=('cache', 'reference'))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    original_argv = sys.argv
    sys.argv = [original_argv[0], *args.arguments]
    try:
        if args.family == 'cache':
            _cache(args.storage_reservation).main()
        else:
            _reference(args.storage_reservation).main()
    finally:
        sys.argv = original_argv


if __name__ == '__main__':
    main()
