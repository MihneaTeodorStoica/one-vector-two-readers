"""Run the masked-target assignment assay on a catalog, not on query labels.

Usage: python -IB artifact/catalog_assignment.py DIR
Use evaluate_prediction.py's model.json, end.npz and last.npz. residual.npz
and positions.npz must contain the corresponding residual/root and
END/positions state_dict arrays. catalog.npz contains the six TRAIN and DEV
identity arrays documented in evaluate_prediction.py, but now DEV is the full
catalog. Add int64 offsets[D+1] and positive int64 counts[L]. leaves.npy holds
FP32 [L,dimension] in catalog order. No relevance, query or rank inputs.
Callers must authenticate weights, feature and family identities and coverage.
The screen cannot detect unrecorded or semantic overlap.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_prediction as inputs
from target_assignment import CONDITIONS, REPEATS, SEED, document_losses

KEYS = ('id', 'group', 'text_sha256')
COHORTS = ('short', 'medium', 'long16', 'long64')
LIMIT = 384


def _identities(data, split):
    n = len(data[f'{split}_id'])
    for key in KEYS:
        axis = data[f'{split}_{key}']
        if (not n or axis.shape != (n,) or axis.dtype.kind != 'U'
                or any(not v or v.strip() != v or '\0' in v for v in axis)):
            raise ValueError('incomplete or misaligned document metadata')
        if key == 'text_sha256' and any(not re.fullmatch('[0-9a-f]{64}', v) for v in axis):
            raise ValueError('expected lowercase text digests')
    if len(set(data[f'{split}_id'])) != n:
        raise ValueError('duplicate document IDs')
    return n


def sample(data, lengths):
    """Return catalog row indices in assay order and anonymous screen counts."""
    train, dev = (_identities(data, s) for s in ('train', 'dev'))
    if lengths.shape != (dev,) or lengths.dtype.kind not in 'iu' or (lengths < 1).any():
        raise ValueError('expected positive leaf counts aligned with catalog IDs')
    excluded = lengths < 2
    reasons = {'too_short': int(excluded.sum())}
    for key in KEYS:
        values = data['dev_' + key]
        known = set(data['train_' + key])
        matched = np.fromiter((v in known for v in values), dtype=bool, count=dev)
        reasons['train_' + key] = int(matched.sum())
        excluded |= matched
        if key != 'id':
            # Count over the full catalog, before any other exclusion.
            counts = Counter(values)
            repeated = np.fromiter((counts[v] > 1 for v in values), dtype=bool, count=dev)
            reasons['repeated_' + key] = int(repeated.sum())
            excluded |= repeated
    ids = data['dev_id']

    def priority(i):
        return sha256(f'{SEED}:{ids[i]}'.encode()).digest(), ids[i]

    frames, chosen = {}, {}
    for label, valid in (('short', lengths < 16), ('medium', (lengths >= 16) & (lengths < 64)),
                         ('long', lengths >= 64)):
        rows = np.flatnonzero(valid & ~excluded)
        if not len(rows):
            raise ValueError('each length stratum needs eligible documents')
        frames[label] = len(rows)
        selected = sorted(rows, key=priority)[:LIMIT]
        chosen[label] = np.asarray(sorted(selected, key=ids.__getitem__), dtype=np.int64)
    screen = dict(train=train, candidates=dev, nonexclusive=reasons, excluded=int(excluded.sum()),
                  eligible=frames, sampled={label: len(rows) for label, rows in chosen.items()})
    return chosen, screen


def measure(models, selected, document, *, observe=None):
    """Evaluate aligned windows. document(i) returns one unpadded (leaves, counts) pair."""
    rng = np.random.Generator(np.random.PCG64(SEED))
    costs, exposure = {}, {}
    for cohort in COHORTS:
        indices = selected['long' if cohort.startswith('long') else cohort]
        losses = np.empty((len(indices), REPEATS, len(CONDITIONS), 2), dtype=np.float64)
        targets = single = 0
        for i, index in enumerate(indices):
            x, counts = document(int(index))
            width = len(x) if cohort == 'short' else (64 if cohort == 'long64' else 16)
            dose = ceil(.30 * width)
            targets += REPEATS * dose
            single += REPEATS * int(dose == 1)
            losses[i] = document_losses(models, x, counts, width, rng, check_hidden=i < 8, check_pairs=True)
            if observe is not None:
                observe(cohort, i + 1)
        costs[cohort] = losses
        exposure[cohort] = dict(documents=len(indices), windows=len(indices) * REPEATS,
                                hidden_targets=targets, single_target_windows=single,
                                hidden_checks=min(8, len(indices)))
    return costs, exposure


def predictors(directory, dim, arch, hidden):
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        result = {key: inputs.MaskedChunkModel(dim, arch, readout=readout, objective=objective,
                                               decoder_hidden=hidden)
                  for key, readout, objective in [('end', 'end', 'root'), ('residual', 'residual', 'root'),
                                                   ('positions', 'end', 'positions')]}
        result['trained_last'] = inputs.LastVisibleDecoder(dim, arch['hidden'], hidden)
    for key, model in result.items():
        file = 'last' if key == 'trained_last' else key
        inputs._load(model.float(), directory / f'{file}.npz')
    return result


def evaluate(directory, *, draws=50_000):
    from assignment_summary import summarize
    directory = Path(directory)
    dim, arch, hidden = inputs._configuration(directory / 'model.json')
    fields = {f'{s}_{k}' for s in ('train', 'dev') for k in KEYS}
    meta = inputs._arrays(directory / 'catalog.npz', fields | {'counts', 'offsets'})
    leaves = np.load(directory / 'leaves.npy', mmap_mode='r', allow_pickle=False)
    counts, offsets = meta['counts'], meta['offsets']
    if (leaves.dtype != np.float32 or leaves.shape != (counts.size, dim)
            or counts.dtype != np.int64 or counts.ndim != 1 or (counts <= 0).any()
            or offsets.dtype != np.int64 or offsets.shape != (meta['dev_id'].size + 1,)
            or offsets[0] != 0 or offsets[-1] != len(leaves) or (offsets[1:] <= offsets[:-1]).any()):
        raise ValueError('invalid catalog offsets or counted leaves')
    selected, screen = sample(meta, np.diff(offsets))
    models = predictors(directory, dim, arch, hidden)

    def document(i):
        sl = slice(offsets[i], offsets[i + 1])
        # Do not expose a read-only memmap as a mutable Tensor.
        return torch.tensor(leaves[sl]), torch.from_numpy(counts[sl])

    costs, exposure = measure(models, selected, document)
    return dict(screen=screen, exposure=exposure, statistics=summarize(costs, draws=draws))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('directory', type=Path, metavar='DIR')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(evaluate(args.directory), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, ArithmeticError, RuntimeError, AssertionError):
        parser.error('assignment evaluation failed; check weights, full catalog, metadata and terminal offsets')
