"""Evaluate fixed END/root and last-visible decoders on supplied frozen leaves.

Usage: python -IB artifact/evaluate_prediction.py DIR

DIR/model.json has exactly dimension, decoder_hidden (positive integers) and
architecture. The latter specifies hidden, layers, heads, intermediate (positive
integers), block="modern", position="rope" and local_window (positive integer or
null). Optional global_every, rope_theta, global_rope_theta and
gradient_checkpointing use ModernComposer defaults. The last decoder uses
architecture.hidden position channels. end.npz and last.npz contain the exact
FP32 state_dict arrays, named by parameter key, for these two models.

DIR/documents.npz contains exactly:
  train_id, train_group, train_text_sha256 [T]: TRAIN fit document metadata only;
  dev_id, dev_group, dev_text_sha256 [D]: one singleton positive per DEV row;
  leaves [L,dimension] FP32, counts [L] positive int64 or FP32, offsets [D+1]
  int64: ordered, unpadded DEV slices offsets[i]:offsets[i+1] spanning [0,L);
  retrieval [D] FP32 or FP64: aligned masked minus fresh nDCG@10 margins.
Identity axes are nonempty Unicode strings with no surrounding whitespace;
IDs are unique per split and text digests are 64 lowercase hex characters.
The screen counts matches by criterion before excluding their union. Retained
positives must have distinct groups and at least two leaves apiece.
No query text or TRAIN features are used. The caller must authenticate inputs,
verify reuse rights, and establish the exact splits, folds and singleton links.
"""

import argparse
import json
from math import ceil
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE.parent / 'src'), str(_HERE.parent / 'studies/phase2')]
try:
    from masked_chunk_model import MaskedChunkModel
    from masked_last_decoder import LastVisibleDecoder
    from prediction_audit import CONDITIONS, REPEATS, SEED, document_losses, summarize
finally:
    del sys.path[:3]

_IDENTITIES = ('id', 'group', 'text_sha256')
_FIELDS = {f'{split}_{key}' for split in ('train', 'dev') for key in _IDENTITIES}
_FIELDS.update(('leaves', 'counts', 'offsets', 'retrieval'))
_ARCH = {'hidden', 'layers', 'heads', 'intermediate', 'block', 'position', 'local_window'}
_OPTIONAL = {'global_every', 'rope_theta', 'global_rope_theta', 'gradient_checkpointing'}


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate configuration key')
    return obj


def _configuration(path):
    cfg = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique_object)
    if not isinstance(cfg, dict) or set(cfg) != {'dimension', 'architecture', 'decoder_hidden'}:
        raise ValueError('expected explicit model dimensions and architecture')
    arch = cfg['architecture']
    if (not isinstance(arch, dict) or not _ARCH <= arch.keys() <= _ARCH | _OPTIONAL
            or arch['block'] != 'modern' or arch['position'] != 'rope'):
        raise ValueError('expected the modern RoPE architecture')
    sizes = [cfg['dimension'], cfg['decoder_hidden'], arch['hidden'], arch['layers'],
             arch['heads'], arch['intermediate'], arch.get('global_every', 3)]
    if arch['local_window'] is not None:
        sizes.append(arch['local_window'])
    if (not all(type(n) is int and n > 0 for n in sizes)
            or type(arch.get('gradient_checkpointing', False)) is not bool
            or any(type(arch[k]) not in (int, float) for k in ('rope_theta', 'global_rope_theta') if k in arch)):
        raise ValueError('invalid model dimensions or options')
    return cfg['dimension'], arch, cfg['decoder_hidden']


def _arrays(path, fields):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError('expected NPZ archive')
    with archive:
        if len(archive.files) != len(fields) or set(archive.files) != set(fields):
            raise ValueError('missing, extra or duplicate array names')
        arrays = {key: archive[key] for key in fields}
    if not all(isinstance(value, np.ndarray) for value in arrays.values()):
        raise ValueError('expected only NumPy arrays')
    return arrays


def _load(model, path):
    expected = model.state_dict()
    arrays = _arrays(path, expected)
    for key, value in arrays.items():
        if (value.dtype != np.float32 or value.shape != expected[key].shape
                or not np.isfinite(value).all()):
            raise ValueError('expected finite FP32 weights matching every model tensor shape')
    model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()}, strict=True)
    model.eval()


def _screen(data):
    train, dev = data['train_id'].size, data['dev_id'].size
    inventory = {'train_documents': train, 'dev_positives': dev}
    excluded = np.zeros(dev, dtype=bool)
    for key in _IDENTITIES:
        fit, positives = data['train_' + key], data['dev_' + key]
        for axis, n in ((fit, train), (positives, dev)):
            if (not n or axis.shape != (n,) or axis.dtype.kind != 'U'
                    or any(not s or s.strip() != s or '\x00' in s for s in axis)):
                raise ValueError('missing or malformed document identities')
            if key == 'text_sha256' and not all(re.fullmatch('[0-9a-f]{64}', s) for s in axis):
                raise ValueError('expected lowercase SHA-256 text digests')
        seen = set(fit)
        if key == 'id' and (len(seen) != train or len(set(positives)) != dev):
            raise ValueError('expected unique document IDs per split')
        matched = np.fromiter((s in seen for s in positives), dtype=bool, count=dev)
        inventory[key] = int(matched.sum())
        excluded |= matched
    keep = np.flatnonzero(~excluded)
    if not keep.size or len(set(data['dev_group'][keep])) != keep.size:
        raise ValueError('need retained positives from distinct groups')
    inventory.update(union=dev - keep.size, retained=keep.size)
    return keep[np.argsort(data['dev_id'][keep])], inventory


def _documents(path, dimension):
    data = _arrays(path, _FIELDS)
    order, screen = _screen(data)
    n = screen['dev_positives']
    x, counts, offsets, retrieval = (data[k] for k in ('leaves', 'counts', 'offsets', 'retrieval'))
    if (x.dtype != np.float32 or x.shape != (counts.size, dimension) or not np.isfinite(x).all()
            or counts.dtype not in (np.int64, np.float32) or counts.shape != (len(x),)
            or not np.isfinite(counts).all() or (counts <= 0).any()
            or offsets.dtype != np.int64 or offsets.shape != (n + 1,) or offsets[0] != 0
            or offsets[-1] != len(x) or (offsets[1:] < offsets[:-1]).any()):
        raise ValueError('invalid DEV leaves, counts or offsets')
    lengths = offsets[order + 1] - offsets[order]
    if (lengths < 2).any():
        raise ValueError('each retained document needs at least two counted leaves')
    if (retrieval.dtype not in (np.float32, np.float64) or retrieval.shape != (n,)
            or not np.isfinite(retrieval).all() or (np.abs(retrieval) > 1).any()):
        raise ValueError('expected one bounded nDCG@10 margin per positive')
    return torch.from_numpy(x), torch.from_numpy(counts), offsets[order], lengths, retrieval[order], screen


def evaluate(directory):
    """Return aggregate document-level prediction statistics, never individual rows."""
    directory = Path(directory)
    dim, arch, width = _configuration(directory / 'model.json')
    x, counts, starts, lengths, retrieval, screen = _documents(directory / 'documents.npz', dim)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        end = MaskedChunkModel(dim, arch, readout='end', objective='root', decoder_hidden=width)
        last = LastVisibleDecoder(dim, arch['hidden'], width)
    _load(end.float(), directory / 'end.npz')
    _load(last.float(), directory / 'last.npz')
    rng = np.random.Generator(np.random.PCG64(SEED))
    losses = np.empty((len(lengths), REPEATS, len(CONDITIONS)), dtype=np.float64)
    for row, start, length in zip(losses, starts, lengths, strict=True):
        # document_losses calls the audit's windows once, advancing the shared stream.
        sl = slice(start, start + length)
        row[:] = document_losses(end, last, x[sl], counts[sl], rng)
    result = summarize(losses, lengths, retrieval)
    result.update(screen=screen, windows=REPEATS * len(lengths),
                  hidden_targets=REPEATS * sum(ceil(.30 * min(16, n)) for n in lengths))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directory', type=Path, metavar='DIR')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(evaluate(args.directory), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, ArithmeticError, RuntimeError, AssertionError):
        parser.error('prediction evaluation failed; check the model, arrays and document screen')
