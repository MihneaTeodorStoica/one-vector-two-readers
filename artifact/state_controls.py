"""Compare storage choices on a small collection, without fitting or loading heads.

python -IB artifact/state_controls.py --example
python -IB artifact/state_controls.py --features collection.npz

The complete small-example archive is checked as in run_pair.py. Only its DEV
split enters this experiment. These in-memory array sizes are not index files,
working memory, timing measurements or a replay of the selected study model.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
previous = sys.path[:]
sys.path[:0] = [str(HERE), str(HERE.parent / 'src'), str(HERE.parent / 'studies/phase2')]
try:
    from frozen_reader import directions, histogram, metrics
    from onevector.evaluate import document_vectors
    from run_pair import collection, example
    from state_budget import _ControlRetriever, partition_leaves
finally:
    sys.path[:] = previous


def compose(rows, k):
    """Use each input leaf once. None keeps all leaves, even beyond K8."""
    segments = []
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    for i, row in enumerate(rows, 1):
        x, weights = row['leaves'], row['counts']
        spans = (partition_leaves(weights, k) if k is not None
                 else ((j, j + 1) for j in range(len(x))))
        segments.extend({'leaves': x[a:b], 'counts': weights[a:b]} for a, b in spans)
        offsets[i] = len(segments)
    model = _ControlRetriever('weighted', rows[0]['leaves'].shape[1])
    return document_vectors(model, segments, 'cpu', batch_size=16).numpy(), offsets


def search(stored, offsets, ids, queries, targets):
    """Exhaustive max cosine. Use lengths *after* rounding the stored states."""
    vectors = stored.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1)
    nonzero = norms != 0
    rank = np.empty(len(queries), dtype=np.int64)
    top = np.empty((len(queries), min(10, len(ids))), dtype=np.int64)
    for i, (q, target) in enumerate(zip(queries, targets, strict=True)):
        cosine = vectors @ q
        # A zero resultant has zero dot product and stays zero.
        np.divide(cosine, norms, out=cosine, where=nonzero)
        scores = np.maximum.reduceat(cosine, offsets[:-1])
        order = np.lexsort((ids, scores))[::-1]
        rank[i] = np.flatnonzero(order == target)[0] + 1
        top[i] = order[:top.shape[1]]
    return rank, top


def compare(dev):
    queries = directions(dev['queries'].numpy())
    targets, ids = dev['targets'].numpy(), dev['ids']
    profiles, ranks, orders = {}, {}, {}
    for k in (1, 2, 4, 8, None):
        values, offsets = compose(dev['rows'], k)
        for precision in (('fp32', 'fp16') if k in (1, 2) else ('fp32',)):
            name = ('chunkmax' if k is None else f'k{k}') + '_' + precision
            stored = values if precision == 'fp32' else values.astype(np.float16)
            ranks[name], orders[name] = search(stored, offsets, ids, queries, targets)
            profiles[name] = dict(vectors=len(stored), coordinate_bytes=stored.nbytes,
                                  offset_bytes=offsets.nbytes, metrics=metrics(ranks[name]))
    pairs = {}
    for a, b in [('k2_fp16', 'k1_fp32'), ('k2_fp32', 'k1_fp32'), ('k2_fp16', 'k1_fp16'),
                 ('k1_fp16', 'k1_fp32'), ('k2_fp16', 'k2_fp32')]:
        first, second = profiles[a], profiles[b]
        pairs[f'{a}-{b}'] = {
            'delta_coordinate_bytes': first['coordinate_bytes'] - second['coordinate_bytes'],
            'delta_ndcg10': first['metrics']['nDCG@10'] - second['metrics']['nDCG@10'],
            'changed_top10_orders': int(np.any(orders[a] != orders[b], axis=1).sum()),
            'positive_rank_counts': histogram(ranks[b], ranks[a], depth=len(ids)),
        }
    return dict(schema='small_state_controls/1', scope='CPU weighted pooling, no heads; not study evidence',
                ranking='max stored cosine, then descending ID; one positive per query',
                sizes='array payloads only; exclude IDs, headers, metadata and working memory',
                queries=len(queries), documents=len(ids), dimension=queries.shape[1],
                profiles=profiles, differences=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--example', action='store_true')
    source.add_argument('--features', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.example:
            origin = {'kind': 'constructed latent topics', 'data_seed': 814}
            dev = collection(example())[1]
        else:
            with args.features.open('rb') as f:
                origin = {'kind': 'supplied features', 'sha256': hashlib.file_digest(f, 'sha256').hexdigest()}
                f.seek(0)
                data = np.load(f, allow_pickle=False)
                if not isinstance(data, np.lib.npyio.NpzFile):
                    raise ValueError('features must be an NPZ archive')
                with data:
                    dev = collection(data)[1]
        print(json.dumps({'input': origin, **compare(dev)}, indent=2, allow_nan=False))
    except (ValueError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
