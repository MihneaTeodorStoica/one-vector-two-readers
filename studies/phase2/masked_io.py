"""Guarded metadata discovery and native feature loading for new masked runs.

Known pins use confirmation_family.read_pinned_bytes. For a producer-owned file
whose pin must be discovered, retain one descriptor, exclude protected inodes
before reading, then bind exactly those bytes. Never hash first and guard later.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import stat

from expanded_features import load_cache
from large_encoder import _guard_paths
from long_supply_candidates import _forbidden_paths
from native import FeatureStore


def guarded_bytes(path, *, forbidden=None):
    path = Path(path).absolute()
    forbidden = _forbidden_paths() if forbidden is None else forbidden
    _guard_paths([path])
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    signature = lambda value: (value.st_dev, value.st_ino, value.st_mode,
        value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('Masked input must be a regular file')
        for excluded in forbidden:
            try:
                other = os.stat(excluded)
            except FileNotFoundError:
                continue
            if (before.st_dev, before.st_ino) == (other.st_dev, other.st_ino):
                raise ValueError('Masked descriptor aliases protected payload before reading')
        if signature(before) != signature(path.stat(follow_symlinks=False)):
            raise ValueError('Masked input path changed before reading')
        with os.fdopen(descriptor, 'rb', closefd=False) as handle:
            payload = handle.read()
        if signature(before) != signature(os.fstat(descriptor)) or signature(before) != signature(path.stat(follow_symlinks=False)):
            raise ValueError('Masked input changed during guarded read')
        return payload, {'path': str(path), 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}
    finally:
        os.close(descriptor)


def guarded_pin(path):
    return guarded_bytes(path)[1]


def guarded_json(path):
    return json.loads(guarded_bytes(path)[0])


def guarded_binding(path):
    pin = guarded_pin(path)
    return {'file': pin['path'], 'sha256': pin['sha256']}


def guarded_digest(path):
    return guarded_pin(path)['sha256']


class GuardedReadPath(type(Path())):
    """Read-only calls see a guarded private snapshot; ordinary writes unchanged."""
    def open(self, mode='r', buffering=-1, encoding=None, errors=None, newline=None):
        if mode not in {'r', 'rt', 'rb'}:
            return super().open(mode, buffering=buffering, encoding=encoding,
                                errors=errors, newline=newline)
        payload, _ = guarded_bytes(self)
        stream = io.BytesIO(payload)
        if 'b' in mode:
            return stream
        return io.TextIOWrapper(stream, encoding=encoding or 'utf-8',
                                errors=errors, newline=newline)


class GuardedFeatureStore(FeatureStore):
    """Keep the native interface; authenticate shard descriptors before reads."""
    def __init__(self, directory):
        self.directory = Path(directory).absolute()
        _, manifest_pin = guarded_bytes(self.directory / 'manifest.json')
        # Existing loader authenticates each retained shard descriptor against
        # the manifest before deserialization; no mutable-path torch.load here.
        store = load_cache(manifest_pin)
        self.manifest = store.manifest
        self.by_id = store.by_id
        self.rows = list(self.by_id.values())
