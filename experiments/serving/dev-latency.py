#!/usr/bin/env python3
"""One CPU process repeat of the frozen MLDR DEV search-only measurement."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time

REPORT = '255a5bfb8ad1072e73cd735b0e96f565baa4737af1e218333d94f7399bca7842'
QUERY_CACHE = 'ab235b470838c4b5e9b2734f8bfb4b29cc630c34c32dacc04b31f7122a1898b2'
PROFILES = {'k1_fp32': 0, 'k2_fp16': 5}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=tuple(PROFILES))
    parser.add_argument('repeat', type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or len(os.sched_getaffinity(0)) != 2:
        raise SystemExit('Use a GPU-hidden process pinned to exactly two admitted CPU cores.')
    import numpy as np
    import torch
    import state_budget

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = state_budget.BASE.parent.parent
    report = state_budget.BASE / 'native_state_budget_development.json'
    if digest(report) != REPORT:
        raise ValueError('Development comparison changed')
    row = json.loads(report.read_text())['rows'][PROFILES[args.profile]]
    manifest = root / row['index']['path']
    evaluation = root / row['evaluation']['path']
    if digest(evaluation) != row['evaluation']['sha256']:
        raise ValueError('Development evaluation manifest changed')
    eval_manifest = json.loads(evaluation.read_text())
    cfg = eval_manifest['config']
    if cfg['split'] != 'dev' or cfg['device'] != 'cpu' or cfg['vector_batch'] != 65536:
        raise ValueError('Expected the exact CPU development comparison')
    feature_path = Path(cfg['query_features'])
    if digest(feature_path / 'manifest.json') != QUERY_CACHE:
        raise ValueError('Development feature manifest changed')
    started = time.perf_counter()
    index = state_budget.load_index(manifest.parent, row['index']['sha256'])
    load = time.perf_counter() - started
    try:
        started = time.perf_counter()
        queries, query_pin, permit = index.bind_queries(cfg['queries'], 'dev', query_manifest_sha256=QUERY_CACHE)
        binding = time.perf_counter() - started
        if permit is not None or len(queries) != 200 or len(index.document_ids) != 200000:
            raise ValueError('Development denominators differ')
        started = time.perf_counter()
        vectors, costs = state_budget.encode_queries(index, feature_path, queries, device='cpu', batch_size=32)
        encoding = time.perf_counter() - started
        elapsed_ns = []
        for i, (vector, query) in enumerate(zip(vectors, queries, strict=True)):
            started = time.perf_counter_ns()
            ranking = index.search(vector, query, device='cpu', vector_batch=65536)
            elapsed = time.perf_counter_ns() - started
            if len(ranking['ranked']) != 1000:
                raise ValueError('Native top-1000 contract differs')
            if i >= 10:
                elapsed_ns.append(elapsed)
        p50, p95 = np.quantile(elapsed_ns, [.50, .95]) / 1e6
        print(json.dumps({'profile': args.profile, 'repeat': args.repeat, 'native_dev_queries': len(queries),
            'warmup_queries': 10, 'timed_queries': len(elapsed_ns), 'candidates': len(index.document_ids),
            'index_manifest_sha256': index.manifest_sha256, 'development_query_sha256': query_pin['sha256'],
            'query_cache_manifest_sha256': QUERY_CACHE, 'search_ms_p50': float(p50), 'search_ms_p95': float(p95),
            'search_elapsed_ns_in_native_order': elapsed_ns, 'index_authentication_and_mmap_seconds': load,
            'native_query_table_authentication_seconds': binding, 'whole_cached_query_encoding_seconds': encoding,
            'cached_query_costs': costs, 'index_build_timings': index.manifest['timings'],
            'index_storage': index.manifest['storage'], 'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'machine': platform.machine(), 'threads': torch.get_num_threads(), 'affinity': sorted(os.sched_getaffinity(0)),
            'torch': str(torch.__version__), 'numpy': np.__version__, 'vector_batch': 65536,
            'search_scope': 'stored exact CPU cosine, dates/source/IDs, rank reduction, no prediction serialization'},
            sort_keys=True, allow_nan=False))
    finally:
        index.close()


if __name__ == '__main__':
    main()
