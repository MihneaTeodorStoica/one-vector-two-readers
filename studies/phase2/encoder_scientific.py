"""Run the unchanged gradient-cache lifecycle in the fixed scientific sibling.

Use ``[--storage-reservation PATH] cache`` before the original
prepare/train/bind-native-dev/native-dev arguments. Only a pre-existing immutable
science reservation is accepted. No old declaration, grant or run is migrated;
confirmation remains a protected future reserve, not an executable family.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
CACHE_FORMAT = 'phase2-encoder-gradcache-scientific-sibling-lineage-v1'
ENTRY_SHA256 = '668f2e844afd539dde3566061f2dfcc9355480330f5a1c7cae7b8b9546de286e'
STORAGE_SHA256 = '50698322e88078953d934e56cfe526baae67b88dd7a82ffb25c3f38719bcf09c'


def _load(name, expected):
    """Execute the authenticated bytes privately, without shared import hooks."""
    path = BASE / (name + '.py')
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('Scientific dependency is not its canonical regular source: ' + name)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('Immutable scientific entry dependency changed: ' + name)
    spec = importlib.util.spec_from_file_location('_scientific_entry_' + name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), 'exec'), vars(module))
    return module


@lru_cache(maxsize=1)
def _entry():
    entry = _load('encoder_secondary', ENTRY_SHA256)
    storage = _load('scientific_storage', STORAGE_SHA256)
    # _cache retains the original private gradcache/compact math and consumers,
    # but dispatches directly to the science binder, never an old-root budget.
    entry.MODULE = MODULE
    entry.CACHE_FORMAT = CACHE_FORMAT
    entry._storage = lambda: storage
    return entry


def _cache(reservation=None):
    """Return the original cache API privately bound to the fixed science ledger."""
    wrapper = _entry()._cache(reservation)
    wrapper.__doc__ = __doc__
    return wrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage-reservation', type=Path,
                        help='the immutable reservation_science_v1.json at the fixed scientific root')
    parser.add_argument('family', choices=('cache',))
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    original_argv = sys.argv
    sys.argv = [original_argv[0], *args.arguments]
    try:
        _cache(args.storage_reservation).main()
    finally:
        sys.argv = original_argv


if __name__ == '__main__':
    main()
