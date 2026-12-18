"""Small provenance helpers. No credentials or environment dump."""
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def save_json(path, value, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def event(kind, **fields):
    path = ROOT / 'runs/ledger.jsonl'
    path.parent.mkdir(exist_ok=True)
    record = {'time_unix': time.time(), 'event': kind, **fields}
    # One append call; no rewrite of earlier events.
    with path.open('a') as f:
        f.write(json.dumps(record, sort_keys=True, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def source_identity():
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT / 'src').rglob('*.py'))}


def environment():
    import torch
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            'threads': torch.get_num_threads(), 'source_hashes': source_identity()}


def verified_cache(split):
    """Authenticate actual tensors, not just the metadata beside them."""
    import torch
    manifest_path=ROOT/f'data/{split}_cache.json'
    manifest=json.loads(manifest_path.read_text())
    path=ROOT/f'data/cache/{split}.pt'
    if digest(path)!=manifest['tensor_sha256']:
        raise ValueError(f'{split} tensor digest differs from its immutable manifest')
    if digest(ROOT/'data/documents.json')!=manifest['spec']['documents_sha256']:
        raise ValueError('Cache population manifest changed')
    rows=torch.load(path,weights_only=False)
    if [r['id'] for r in rows]!=manifest['spec']['document_ids']:
        raise ValueError('Cache document identity/order differs')
    return rows


def validated_freeze():
    """Validate the complete prospective protocol before opening final scores."""
    frozen=json.loads((ROOT/'configs/freeze.json').read_text())
    if set(frozen['checkpoint_hashes'])!=set(frozen['all_run_ids']):
        raise ValueError('Frozen run/hash set differs')
    if set(frozen['initial_checkpoint_hashes'])!=set(frozen['all_run_ids']):
        raise ValueError('Frozen run/initial-state set differs')
    if digest(ROOT/'data/documents.json')!=frozen['documents_sha256']:
        raise ValueError('Frozen document population changed')
    if digest(ROOT/'data/cache/prepared.pt')!=frozen['prepared_tensor_sha256']:
        raise ValueError('Frozen source/query text changed')
    for role,key in [('selected','checkpoint_hashes'),('initial','initial_checkpoint_hashes')]:
        for name,expected in frozen[key].items():
            if digest(ROOT/f'runs/{name}/{role}.pt')!=expected:
                raise ValueError('Frozen checkpoint changed')
    for key in ['cache_manifests','evaluation_source_hashes']:
        for name,expected in frozen[key].items():
            if digest(ROOT/name)!=expected:
                raise ValueError(f'Frozen input/code changed: {name}')
    return frozen


FINAL_CACHE_PATHS = (
    'data/test_cache.json','data/cache/test.pt',
    'data/test_segments255_cache.json','data/cache/test_segments255.pt',
    'data/cache/bright/biology.json','data/cache/bright/biology.pt',
    'data/cache/bright/economics.json','data/cache/bright/economics.pt')


def validated_seal():
    """Final comparisons require immutable cache bytes as well as fixed policy."""
    frozen=validated_freeze()
    seal=json.loads((ROOT/'configs/evaluation-seal.json').read_text())
    if seal['protocol_freeze_sha256']!=digest(ROOT/'configs/freeze.json'):
        raise ValueError('Cache seal belongs to another prospective protocol')
    if set(seal['cache_hashes'])!=set(FINAL_CACHE_PATHS):
        raise ValueError('Final cache seal is incomplete')
    for name,expected in seal['cache_hashes'].items():
        if digest(ROOT/name)!=expected:
            raise ValueError(f'Sealed final cache changed: {name}')
    return frozen
