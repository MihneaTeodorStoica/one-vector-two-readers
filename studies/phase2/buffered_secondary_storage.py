"""Coalesce checkpoint stream fragments before the unchanged per-write guard.

Only new source-bound producers use this adapter. Every underlying write still
checks both filesystems, exact reservation identity and full namespace usage.
The bounded file remains responsible for fsync and atomic publication.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
from pathlib import Path

MODULE = Path(__file__).resolve()
BASE = MODULE.parent
ORIGINAL_SHA256 = '1a6c1961834601cd3da3d1eb5ee2ae87eab29620fecb2e9e7d0005333a1da4ca'
CHECKPOINT_BUFFER_BYTES = 16 * 1024 * 1024


class _CheckpointRaw(io.RawIOBase):
    """Non-owning stream; closing the outer bounded file supplies durability."""
    def __init__(self, bounded):
        super().__init__()
        self.bounded = bounded

    def writable(self):
        return True

    def write(self, data):
        return self.bounded.write(data)

    def tell(self):
        return self.bounded.tell()

    def flush(self):
        self.bounded.flush()


def bind(wrapper, *, reservation=None):
    path = BASE / 'secondary_storage.py'
    data = path.read_bytes()
    if path.resolve(strict=True) != path or hashlib.sha256(data).hexdigest() != ORIGINAL_SHA256:
        raise ValueError('Immutable predecessor storage helper changed')
    spec = importlib.util.spec_from_file_location('_buffered_secondary_predecessor', path)
    original = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), 'exec'), vars(original))
    wrapper = original.bind(wrapper, reservation=reservation)
    predecessor = wrapper.OutputBudget

    class BufferedSecondaryBudget(predecessor):
        def checkpoint(self, path, payload):
            torch = wrapper._original_module('adapt_encoder').torch
            path = self.path(path)
            temporary = path.with_suffix(path.suffix + '.tmp')
            with self.open(temporary, 'wb') as bounded:
                with io.BufferedWriter(_CheckpointRaw(bounded), CHECKPOINT_BUFFER_BYTES) as stream:
                    torch.save(payload, stream)
            self.replace(temporary, path)

    wrapper.SOURCE_PATHS = {**wrapper.SOURCE_PATHS, 'buffered_secondary_storage': MODULE}
    wrapper.OutputBudget = BufferedSecondaryBudget
    return wrapper
