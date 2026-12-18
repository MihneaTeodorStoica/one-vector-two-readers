"""Run a small, CPU-only END transfer experiment, not the paper's training recipe.

python -IB artifact/run_pair.py --example
python -IB artifact/run_pair.py --features collection.npz --depth 20

Use trusted arrays from encode_documents.py or the same schema. One known
positive per query; every other TRAIN document is treated as negative. The
caller is responsible for split provenance and excluding near-duplicate families.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]
try:
    from end_pair import fit_pair
    from frozen_reader import directions, histogram, metrics
    from onevector.evaluate import document_vectors
    from onevector.models import build_model
    from prefix_grid import rerank
    from shortlist_contrast import analyze
finally:
    del sys.path[:2]


SPLITS = ('train', 'dev')
FIELDS = ('leaves', 'counts', 'offsets', 'document_ids', 'queries', 'query_ids', 'targets')


def example():
    """Fixed latent-topic vectors, independent of the model seed. No study data."""
    rng = np.random.default_rng(814)
    topics = directions(rng.normal(size=(8, 24)))
    arrays = {}
    for split, n in zip(SPLITS, (24, 48), strict=True):
        lengths = rng.integers(1, 6, size=n)
        offsets = np.r_[0, lengths.cumsum()]
        total = offsets[-1]
        theme = topics[np.arange(n) % len(topics)]
        signal = theme + rng.normal(0, .23, theme.shape)
        leaves = np.repeat(theme, lengths, axis=0) + rng.normal(0, .24, (total, 24))
        leaves[offsets[:-1] + rng.integers(lengths)] = signal
        targets = rng.permutation(n)
        queries = signal[targets] + rng.normal(0, .18, signal.shape)
        values = dict(leaves=directions(leaves).astype('f4'), counts=rng.integers(50, 511, total),
                      offsets=offsets, document_ids=np.array([f'{split}-d{i}' for i in range(n)]),
                      queries=directions(queries).astype('f4'), targets=targets,
                      query_ids=np.array([f'{split}-q{i}' for i in range(n)]))
        arrays.update({f'{split}_{k}': v for k, v in values.items()})
    return arrays


def _units(matrix):
    return (matrix.dtype == np.float32 and matrix.ndim == 2 and matrix.shape[1] >= 4
            and np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-5, rtol=0.))


def _ids(values, n):
    return (values.shape == (n,) and values.dtype.kind == 'U' and n >= 2
            and all(s.strip() for s in values) and len(set(values)) == n)


def collection(arrays):
    """Validate complete, unpadded split axes before touching the optimizer."""
    names = {f'{s}_{k}' for s in SPLITS for k in FIELDS}
    if len(arrays) != len(names) or set(arrays) != names:
        raise ValueError('expected exactly the train and dev feature fields')
    blocks = []
    for split in SPLITS:
        x, counts, offsets, ids, q, qids, targets = (arrays[f'{split}_{k}'] for k in FIELDS)
        if not (_units(x) and _units(q) and x.shape[1] == q.shape[1]):
            raise ValueError('expected finite FP32 unit directions of matching width >= 4')
        if not (_ids(ids, ids.size) and _ids(qids, len(q))):
            raise ValueError('need at least two unique, nonempty IDs on each axis')
        if (counts.dtype != np.int64 or counts.shape != (len(x),) or (counts <= 0).any()
                or offsets.dtype != np.int64 or offsets.shape != (len(ids)+1,)
                or offsets[0] != 0 or offsets[-1] != len(x) or (offsets[1:] <= offsets[:-1]).any()):
            raise ValueError('each document must have a nonempty slice of counted leaves')
        if split == 'train' and len(x) == len(ids):
            raise ValueError('masked training needs a document with at least two leaves')
        if (targets.dtype != np.int64 or targets.shape != (len(q),)
                or targets.min() < 0 or targets.max() >= len(ids)):
            raise ValueError('each query needs one in-split target index')
        leaves, counts = torch.from_numpy(x), torch.from_numpy(counts)
        rows = [{'leaves': leaves[i:j], 'counts': counts[i:j]}
                for i, j in zip(offsets[:-1], offsets[1:], strict=True)]
        blocks.append(dict(rows=rows, ids=ids, qids=qids, queries=torch.from_numpy(q),
                           targets=torch.from_numpy(targets)))
    train, dev = blocks
    if train['queries'].shape[1] != dev['queries'].shape[1]:
        raise ValueError('train/dev widths must match')
    for field in ('ids', 'qids'):
        if not set(train[field]).isdisjoint(dev[field]):
            raise ValueError('train/dev identifier overlap')
    return train, dev


def compare(ids, targets, scores, depth, *, draws=50_000):
    """Score the full catalog, then restrict the pooled reader to each actual list."""
    if not 1 <= depth <= len(ids):
        raise ValueError('depth outside the development catalog')
    ranks, rescored = {}, {}
    for name in ('pool', 'fresh', 'masked'):
        matrix = scores[name]
        if matrix.shape != (len(targets), len(ids)) or not np.isfinite(matrix).all():
            raise ValueError('missing or nonfinite document scores')
        ranks[name] = np.empty(len(targets), dtype='i8')
        if name != 'pool':
            rescored[name] = np.empty(len(targets), dtype='i8')
        for i, (row, target) in enumerate(zip(matrix, targets, strict=True)):
            order = np.lexsort((ids, row))[::-1]
            ranks[name][i] = np.flatnonzero(order == target)[0] + 1
            if name != 'pool':
                prefix = order[:depth]
                rescored[name][i] = rerank(ids[prefix], scores['pool'][i, prefix], ids[target], [depth])[depth][0]

    def contrast(pair, k):
        cells = histogram(pair['fresh'], pair['masked'], k)
        return {'paired_counts': cells, **analyze(cells, k, draws=draws)}

    return {'full_catalog': {key: {**metrics(r), f'R@{depth}': float((r <= depth).mean())}
                             for key, r in ranks.items()},
            'masked_minus_fresh': {'first_stage': contrast(ranks, len(ids)),
                                   'pooled_rerank': contrast(rescored, depth)}}


@torch.inference_mode()
def score(dev, models):
    rows, q = dev['rows'], dev['queries']
    pool = build_model('weighted', dim=q.shape[1])
    result = {'pool': (q @ document_vectors(pool, rows, 'cpu').T).numpy()}
    for name, (composer, doc_head, query_head) in models.items():
        roots = document_vectors(composer, rows, 'cpu')
        result[name] = (query_head(q) @ doc_head(roots).T).numpy()
    return result


def experiment(train, dev, *, depth, seed, pretrain_steps, retrieval_steps, draws=50_000):
    if not 1 <= depth <= len(dev['ids']):
        raise ValueError('depth outside the development catalog')
    models, training = fit_pair(train['rows'], train['queries'], train['targets'], seed=seed,
                                pretrain_steps=pretrain_steps, retrieval_steps=retrieval_steps)
    results = compare(dev['ids'], dev['targets'].numpy(), score(dev, models), depth, draws=draws)
    return {'schema': 'small_end_pair/1', 'scope': 'scaled CPU example, not study evidence',
            'ranking': 'descending score then descending ID; one positive per query',
            'reader': 'token-count weighted unit mean without fitted heads',
            'torch': str(torch.__version__), 'numpy': np.__version__, 'training': training,
            'dev_queries': len(dev['queries']), 'dev_documents': len(dev['ids']), **results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--example', action='store_true')
    source.add_argument('--features', type=Path)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--pretrain-steps', type=int, default=10)
    parser.add_argument('--retrieval-steps', type=int, default=12)
    parser.add_argument('--depth', type=int, help='default: 20 or the entire catalog if smaller')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not 0 <= args.seed < 2**32 or min(args.pretrain_steps, args.retrieval_steps) < 1:
        parser.error('use a 32-bit unsigned seed and positive step counts')
    try:
        if args.example:
            origin = {'kind': 'constructed latent topics', 'data_seed': 814}
            train, dev = collection(example())
        else:
            with args.features.open('rb') as src:
                origin = {'kind': 'supplied features', 'sha256': hashlib.file_digest(src, 'sha256').hexdigest()}
                src.seek(0)
                loaded = np.load(src, allow_pickle=False)
                if not isinstance(loaded, np.lib.npyio.NpzFile):
                    raise ValueError('features must be an NPZ archive')
                with loaded as arrays:
                    train, dev = collection(arrays)
        depth = min(20, len(dev['ids'])) if args.depth is None else args.depth
        result = experiment(train, dev, depth=depth, seed=args.seed,
                            pretrain_steps=args.pretrain_steps, retrieval_steps=args.retrieval_steps)
        print(json.dumps({'input': origin, **result}, indent=2, allow_nan=False))
    except (ValueError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
