"""Read-only, CPU1 analysis of the completed legal512 pool experiment.

Inputs are explicit; OUTPUT must not exist. No model/checkpoint is loaded, no
features are generated, and no training or final-query evaluation is performed.
The resource log may be supplied on stdin (--resource-log -). Its exact text is
retained in the result, so a later invocation can use --resource-results RESULT
and a different --output without needing an ephemeral artifact URI.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import time

sys.dont_write_bytecode = True
ARMS = ('weighted_B', 'flat_attention_B')
STREAM_KEYS = ('step', 'query_ids', 'document_ids', 'effective_assumed_negatives_per_query')
MATCH_KEYS = (*STREAM_KEYS, 'candidate_count', 'effective_assumed_negatives',
              'document_token_presentations', 'leaf_presentations', 'next_update_lr')
THREAD_VARS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def value_sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


class Inputs:
    def __init__(self):
        self.files = {}

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        key = str(path)
        if key not in self.files:
            hasher = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    hasher.update(block)
            self.files[key] = {'path': key, 'sha256': hasher.hexdigest(), 'bytes': path.stat().st_size}
        item = self.files[key]
        require(expected is None or expected == item['sha256'], f'Input SHA mismatch: {path}')
        return item

    def reference(self, item):
        return self.bind(item['path'], item['sha256'])

    def json(self, path, expected=None):
        self.bind(path, expected)
        return json.loads(Path(path).read_text())

    def rows(self, path):
        self.bind(path)
        with Path(path).open() as handle:
            return [json.loads(line) for line in handle if line.strip()]


def stats(values):
    array = np.asarray(values, dtype=np.float64)
    require(len(array) > 0 and bool(np.isfinite(array).all()), 'Empty/nonfinite numeric series')
    return {'count': len(array), 'total': float(array.sum()), 'mean': float(array.mean()),
            'minimum': float(array.min()), 'maximum': float(array.max()),
            'q05_q50_q95': np.quantile(array, [.05, .5, .95]).tolist()}


def hist(counts):
    if not counts:
        return {'count': 0, 'histogram': {}}
    result = stats(np.repeat(list(counts), list(counts.values())))
    result['histogram'] = {str(key): int(value) for key, value in sorted(counts.items())}
    return result


def mask_sha(mask):
    return hashlib.sha256(canonical(list(mask.shape)) + np.packbits(mask).tobytes()).digest()


def read_source_tables(inputs, context):
    cfg = context['cfg']
    tables = {key: inputs.rows(cfg[key]) for key in ('train_queries', 'train_metadata', 'dev_queries', 'dev_metadata')}
    for key, rows in tables.items():
        require(len({row['id'] for row in rows}) == len(rows), f'Duplicate source IDs: {key}')
    require({row['id'] for row in tables['train_queries']} == {q['id'] for q in context['queries']},
            'Source training queries were filtered or changed')
    for table, store in (('train_metadata', 'train'), ('dev_metadata', 'dev')):
        by_id = {row['id']: row for row in tables[table]}
        for identifier, row in context[store].by_id.items():
            require(identifier in by_id and row['group'] == by_id[identifier]['group']
                    and row['source'] == by_id[identifier]['source'], 'Feature/source family or source mismatch')
    return tables


def labeling_audit(context):
    """Reconcile original edges and the trainer's existing admissible closure."""
    queries, known, catalog = context['queries'], context['known'], context['train_catalog']
    wording = defaultdict(list)
    for query in queries:
        wording[(query['source'], trainer.normalized(query['text']))].append(query)
    original, derived, rejected = set(), [], []
    raw_original_rows = 0
    original_missing = original_inadmissible = 0
    closure_rows = []
    for query in queries:
        originals = set(query['positive_ids'])
        raw_original_rows += len(query['positive_ids'])
        original.update((query['id'], identifier) for identifier in originals)
        original_missing += len(originals - context['pool_set'])
        original_inadmissible += int((~trainer.admissibility(query, sorted(originals), catalog)).sum())
        donors = wording[(query['source'], trainer.normalized(query['text']))]
        union = set().union(*(set(donor['positive_ids']) for donor in donors))
        ordered = sorted(union)
        admitted = {identifier for identifier, yes in zip(ordered, trainer.admissibility(query, ordered, catalog), strict=True) if yes}
        require(known[query['id']] == originals | admitted, 'Actual native same-wording closure differs')
        require(originals <= known[query['id']] <= context['pool_set'], 'Original edge lost or closure outside fitting pool')
        for identifier in sorted(union - originals):
            record = {'query_id': query['id'], 'document_id': identifier,
                      'donor_query_ids': sorted(donor['id'] for donor in donors if identifier in donor['positive_ids']),
                      'source': query['source'], 'normalized_wording_sha256': hashlib.sha256(trainer.normalized(query['text']).encode()).hexdigest()}
            if identifier in admitted:
                derived.append(record)
            else:
                excluded = {query['id'], query.get('source_document_id'), *query.get('excluded_ids', [])}
                record['failed_native_rules'] = [name for name, yes in (
                    ('same_source', catalog[identifier]['source'] == query['source']),
                    ('not_self_or_explicit_exclusion', identifier not in excluded),
                    ('strictly_prior_date', bool(catalog[identifier].get('date')) and catalog[identifier]['date'] < query['date'])) if not yes]
                rejected.append(record)
        closure_rows.append({'query_id': query['id'], 'original_ids': sorted(originals),
                             'known_ids': sorted(known[query['id']])})
    known_edges = {(query['id'], identifier) for query in queries for identifier in known[query['id']]}
    require(original <= known_edges and len(derived) == len(known_edges - original), 'Edge reconciliation failed')
    require(original_missing == original_inadmissible == 0, 'Original labels violate native fitting admission')
    original_documents = {identifier for _, identifier in original}
    return {'definition': 'Original = prepared training query positive_ids, not upstream unfiltered citations. Derived = union of another in-corpus same-source normalized-identical query wording, filtered by the unchanged native source/self/date rule; NOT additional human labels.',
            'raw_original_positive_id_entries': raw_original_rows, 'unique_original_edges': len(original),
            'original_duplicates': raw_original_rows - len(original), 'original_edges_retained': len(original & known_edges),
            'original_edges_lost': len(original - known_edges), 'original_edges_missing_documents': original_missing,
            'original_edges_inadmissible': original_inadmissible,
            'unique_derived_admissible_same_wording_edges': len(derived), 'unique_known_edges': len(known_edges),
            'proposed_nonoriginal_same_wording_edges_rejected_by_admissibility': len(rejected),
            'unique_original_positive_documents': len(original_documents),
            'candidate_only_documents_without_original_training_positive_labels': len(context['pool_set'] - original_documents),
            'known_positive_document_ids_not_in_original_positive_document_union': len({d for _, d in known_edges} - original_documents),
            'wording_groups': len(wording), 'repeated_wording_groups': sum(len(group) > 1 for group in wording.values()),
            'original_edges_sha256': value_sha(sorted(original)), 'known_edges_sha256': value_sha(sorted(known_edges)),
            'per_query_original_and_known_membership_sha256': value_sha(closure_rows),
            'derived_edges_with_same_wording_donors': derived, 'rejected_closure_proposals': rejected}, original_documents


class Accounting:
    """Reconstruct masks from authenticated native policy, not from log counts."""
    def __init__(self, context, original_documents, negative_masks):
        self.context = context
        self.query_position = {q['id']: i for i, q in enumerate(context['queries'])}
        self.document_position = context['pool_positions']
        self.negative = negative_masks
        self.positive = np.zeros(negative_masks.shape, dtype=bool)
        self.original_counts = np.asarray([len(set(q['positive_ids'])) for q in context['queries']], dtype=np.int64)
        self.known_counts = np.asarray([len(context['known'][q['id']]) for q in context['queries']], dtype=np.int64)
        for index, query in enumerate(context['queries']):
            self.positive[index, [self.document_position[d] for d in context['known'][query['id']]]] = True
        require(not bool((self.positive & self.negative).any()), 'Native positives became assumed negatives')
        self.candidate_only = np.asarray([d not in original_documents for d in context['pool']])
        rows = [context['train'].by_id[d] for d in context['pool']]
        self.tokens = np.asarray([row['tokens'] for row in rows], dtype=np.int64)
        self.leaves = np.asarray([len(row['leaves']) for row in rows], dtype=np.int64)
        self.query_tokens = np.asarray([context['train_q'].by_id[q['id']]['tokens'] for q in context['queries']], dtype=np.int64)
        self.query_leaves = np.asarray([len(context['train_q'].by_id[q['id']]['leaves']) for q in context['queries']], dtype=np.int64)
        self.doc_presentations = np.zeros(len(rows), dtype=np.int64)
        self.negative_presentations = np.zeros(len(rows), dtype=np.int64)
        self.positive_presentations = np.zeros(len(rows), dtype=np.int64)
        self.query_presentations = np.zeros(len(context['queries']), dtype=np.int64)
        self.per_query_negatives = np.zeros(len(context['queries']), dtype=np.int64)
        self.candidate_hist, self.effective_hist, self.candidate_negative_hist = Counter(), Counter(), Counter()
        self.mandatory_hist, self.fill_hist = Counter(), Counter()
        self.stream, self.query_stream, self.document_stream = (hashlib.sha256() for _ in range(3))
        self.positive_stream, self.allowed_stream = hashlib.sha256(), hashlib.sha256()
        self.total_tokens = self.total_leaves = self.total_query_tokens = self.total_query_leaves = 0
        self.original_edge_presentations = self.known_edge_presentations = 0
        self.step = 0

    def add(self, row):
        self.step += 1
        require(row['step'] == self.step, 'Missing/repeated/out-of-order learning update')
        q = np.asarray([self.query_position[x] for x in row['query_ids']], dtype=np.int64)
        d = np.asarray([self.document_position[x] for x in row['document_ids']], dtype=np.int64)
        require(len(set(q)) == len(q) == self.context['cfg']['batch_size'], 'Repeated or missing query slots')
        require(len(set(d)) == len(d) == row['candidate_count'], 'Repeated or missing document slots')
        positive = self.positive[np.ix_(q, d)]
        negative = self.negative[np.ix_(q, d)]
        allowed = positive | negative
        require(np.array_equal(positive.sum(1), self.known_counts[q]), 'Mandatory original/closure positive omitted')
        effective = negative.sum(1)
        require(bool((effective > 0).all()) and effective.tolist() == row['effective_assumed_negatives_per_query']
                and float(effective.mean()) == row['effective_assumed_negatives'], 'Reconstructed native negative array differs from actual log')
        token_count, leaf_count = int(self.tokens[d].sum()), int(self.leaves[d].sum())
        require(token_count == row['document_token_presentations'] and leaf_count == row['leaf_presentations'],
                'Feature token/leaf presentations differ from raw log')
        require(row['candidate_count'] >= self.context['cfg']['candidate_count'], 'Pool target underflow')
        self.doc_presentations[d] += 1
        self.query_presentations[q] += 1
        self.negative_presentations[d] += negative.sum(0)
        self.positive_presentations[d] += positive.sum(0)
        self.per_query_negatives[q] += effective
        self.total_tokens += token_count
        self.total_leaves += leaf_count
        self.total_query_tokens += int(self.query_tokens[q].sum())
        self.total_query_leaves += int(self.query_leaves[q].sum())
        self.original_edge_presentations += int(self.original_counts[q].sum())
        self.known_edge_presentations += int(self.known_counts[q].sum())
        self.candidate_hist[len(d)] += 1
        self.effective_hist.update(effective.tolist())
        self.candidate_negative_hist.update(negative[:, self.candidate_only[d]].sum(1).tolist())
        mandatory = int(positive.any(0).sum())
        self.mandatory_hist[mandatory] += 1
        self.fill_hist[len(d) - mandatory] += 1
        self.stream.update(canonical({key: row[key] for key in STREAM_KEYS}) + b'\n')
        self.query_stream.update(canonical(row['query_ids']) + b'\n')
        self.document_stream.update(canonical(row['document_ids']) + b'\n')
        self.positive_stream.update(mask_sha(positive))
        self.allowed_stream.update(mask_sha(allowed))

    def snapshot(self):
        seen = self.doc_presentations > 0
        seen_q = self.query_presentations > 0
        originals_seen = sum(int(self.original_counts[i]) for i in np.flatnonzero(seen_q))
        known_seen = sum(int(self.known_counts[i]) for i in np.flatnonzero(seen_q))
        active_negative = self.negative_presentations > 0
        documents = [d for d, yes in zip(self.context['pool'], seen, strict=True) if yes]
        return {'updates': self.step, 'query_presentations': int(self.query_presentations.sum()),
                'unique_queries': int(seen_q.sum()), 'missing_eligible_queries': int((~seen_q).sum()),
                'document_presentations': int(self.doc_presentations.sum()), 'unique_documents': int(seen.sum()),
                'unique_content_groups': len({self.context['train'].by_id[d]['group'] for d in documents}),
                'documents_by_source': dict(Counter(self.context['train'].by_id[d]['source'] for d in documents)),
                'query_presentations_by_source': dict(Counter({source: sum(int(self.query_presentations[i]) for i, q in enumerate(self.context['queries']) if q['source'] == source) for source in {q['source'] for q in self.context['queries']}})),
                'unique_original_training_positive_documents': int((seen & ~self.candidate_only).sum()),
                'unique_candidate_only_documents': int((seen & self.candidate_only).sum()),
                'candidate_only_document_presentations': int(self.doc_presentations[self.candidate_only].sum()),
                'unique_documents_used_as_legal_assumed_negatives': int(active_negative.sum()),
                'unique_candidate_only_documents_used_as_legal_assumed_negatives': int((active_negative & self.candidate_only).sum()),
                'candidate_only_assumed_negative_pair_presentations': int(self.negative_presentations[self.candidate_only].sum()),
                'unique_documents_never_used_as_known_positive': int((seen & (self.positive_presentations == 0)).sum()),
                'unique_original_positive_edges': originals_seen, 'unique_known_positive_edges': known_seen,
                'unique_derived_same_wording_edges': known_seen - originals_seen,
                'original_positive_edge_presentations': self.original_edge_presentations,
                'known_positive_edge_presentations': self.known_edge_presentations,
                'derived_same_wording_edge_presentations': self.known_edge_presentations - self.original_edge_presentations,
                'document_token_presentations': self.total_tokens, 'leaf_presentations': self.total_leaves,
                'query_source_token_presentations': self.total_query_tokens,
                'query_native_block_presentations': self.total_query_leaves,
                'query_work_boundary': 'Source-token/native-block dose only: trainer reuses precomputed frozen query blocks; these are not newly encoder-processed tokens.',
                'unique_source_tokens': int(self.tokens[seen].sum()), 'unique_leaf_vectors': int(self.leaves[seen].sum()),
                'candidate_only_unique_source_tokens': int(self.tokens[seen & self.candidate_only].sum()),
                'candidate_only_unique_leaf_vectors': int(self.leaves[seen & self.candidate_only].sum()),
                'distributions': {'candidate_count': hist(self.candidate_hist),
                    'effective_assumed_negatives_per_query': hist(self.effective_hist),
                    'candidate_only_effective_assumed_negatives_per_query': hist(self.candidate_negative_hist),
                    'mandatory_known_positive_union': hist(self.mandatory_hist), 'nonpositive_union_fill': hist(self.fill_hist),
                    'presentations_per_seen_query': hist(Counter(self.query_presentations[seen_q].tolist())),
                    'presentations_per_seen_document': hist(Counter(self.doc_presentations[seen].tolist()))},
                'batch_stream_sha256': self.stream.hexdigest(), 'query_id_stream_sha256': self.query_stream.hexdigest(),
                'document_id_stream_sha256': self.document_stream.hexdigest(),
                'reconstructed_positive_mask_stream_sha256': self.positive_stream.hexdigest(),
                'reconstructed_allowed_mask_stream_sha256': self.allowed_stream.hexdigest()}


def authenticate_run(inputs, config_path, run_root, expected_steps):
    config = inputs.json(config_path)
    directory = run_root / config['run_id']
    resolved = inputs.json(directory / 'resolved.json')
    result = inputs.json(directory / 'result.json')
    selection = inputs.json(directory / 'selection.json', result['selection_sha256'])
    require(resolved['config'] == trainer.DEFAULTS | config, 'Config/resolved mismatch')
    require(result['resolved_sha256'] == selection['resolved_sha256'] == inputs.bind(directory / 'resolved.json')['sha256'], 'Resolved pointer mismatch')
    require(result['step'] == expected_steps and result['selected_step'] == selection['step'], 'Actual endpoint/selection mismatch')
    require(result['status'] == ('completed' if expected_steps == config['steps'] else 'interrupted_for_resume_fixture'), 'Unexpected run status')
    inputs.bind(trainer.__file__, resolved['source_sha256'])
    for module, sha in resolved['consumed_sources'].items():
        inputs.bind(importlib.import_module(module).__file__, sha)
    for category in ('query_tables', 'metadata_tables'):
        for key, sha in resolved[category].items():
            inputs.bind(config[key], sha)
    for key, sha in resolved['feature_manifests'].items():
        inputs.bind(Path(config[key]) / 'manifest.json', sha)
    inputs.bind(config['population_reservation'], resolved['population_reservation_sha256'])
    for name in ('learning.jsonl', 'attempts.jsonl', 'initial_development.json', 'initial.pt', 'latest.pt'):
        inputs.bind(directory / name)
    if expected_steps == config['steps']:
        inputs.bind(directory / 'final.pt')
    for name, sha in selection['artifacts'].items():
        inputs.bind(directory / name, sha)
    metric_path = next(directory / name for name in selection['artifacts'] if name.endswith('/development.json'))
    raw_path = next(directory / name for name in selection['artifacts'] if name.endswith('/development.npz'))
    initial = inputs.json(directory / 'initial_development.json')
    selected = inputs.json(metric_path)
    attempts = inputs.rows(directory / 'attempts.jsonl')
    require([row['event'] for row in attempts] == ['start', 'end']
            and attempts[0]['attempt_id'] == attempts[1]['attempt_id']
            and attempts[0]['restored_step'] == 0 and attempts[1]['step'] == expected_steps,
            'Expected one complete unresumed attempt; do not discard retries silently')
    return {'config': config, 'resolved': resolved, 'result': result, 'selection': selection,
            'directory': directory, 'initial': initial, 'selected': selected, 'raw_path': raw_path, 'attempts': attempts,
            'curve': [], 'training': [], 'rows_by_step': {}}


def add_learning(run, row):
    cfg = run['resolved']['config']
    require(row['attempt_id'] == run['attempts'][0]['attempt_id'], 'Unknown attempt in learning log')
    require(bool(row['clipped']) == (row['gradient_norm'] > cfg['clip']), 'Raw clipping flag differs from recorded norm')
    require(all(np.isfinite(row[key]) for key in ('loss', 'gradient_norm', 'elapsed', 'attempt_seconds', 'next_update_lr')),
            'Nonfinite complete-run training statistics')
    step = row['step']
    lr = cfg['lr'] * ((step + 1) / max(1, cfg['warmup']) if step < cfg['warmup'] else
        .1 + .9 * (1 + np.cos(np.pi * min(1, (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])))) / 2)
    require(np.isclose(row['next_update_lr'], lr, rtol=1e-13, atol=0), 'Native fixed10k LR schedule changed')
    run['training'].append([step, row['loss'], row['gradient_norm'], row['clipped'], row['elapsed'], row['attempt_seconds'], row['next_update_lr']])
    run['rows_by_step'][step] = {'elapsed': row['elapsed'], 'attempt_seconds': row['attempt_seconds']}
    if 'development_ndcg10' in row:
        run['curve'].append({'step': step, 'nDCG@10': row['development_ndcg10'], 'loss': row['loss'],
                             'gradient_norm': row['gradient_norm'], 'clipped': row['clipped'],
                             'elapsed_pre_current_evaluation_seconds': row['elapsed']})


def scan_pair(runs, accounting, steps, snapshots, compare_to=None):
    same_batches = same_slots = same_documents = same_negatives = 0
    first_difference = None
    overlaps = Counter()
    streams = {arm: hashlib.sha256() for arm in ARMS}
    with ExitStack() as stack:
        handles = {arm: stack.enter_context((run['directory'] / 'learning.jsonl').open()) for arm, run in runs.items()}
        reference = stack.enter_context(compare_to.open()) if compare_to else None
        for step in range(1, steps + 1):
            rows = {arm: json.loads(handle.readline()) for arm, handle in handles.items()}
            row = rows[ARMS[0]]
            require(all(all(other[key] == row[key] for key in MATCH_KEYS) for other in rows.values()),
                    f'Architecture realized stream mismatch at step {step}')
            for arm, other in rows.items():
                require(other['step'] == step, 'Noncontiguous learning records')
                streams[arm].update(canonical({key: other[key] for key in STREAM_KEYS}) + b'\n')
                add_learning(runs[arm], other)
            accounting.add(row)
            if step in snapshots:
                snapshots[step] = accounting.snapshot()
            if reference and step <= 2000:
                old = json.loads(reference.readline())
                require(old['step'] == step, 'Unaligned128 comparison')
                equal = old['query_ids'] == row['query_ids']
                same_batches += equal
                same_slots += sum(a == b for a, b in zip(old['query_ids'], row['query_ids'], strict=True))
                same_documents += old['document_ids'] == row['document_ids']
                same_negatives += old['effective_assumed_negatives_per_query'] == row['effective_assumed_negatives_per_query']
                overlaps[len(set(old['query_ids']) & set(row['query_ids']))] += 1
                if not equal and first_difference is None:
                    first_difference = step
        require(not any(handle.readline() for handle in handles.values()), 'Unexpected learning rows after endpoint')
        if reference:
            require(not reference.readline(), 'Baseline128 has unexpected later records')
    require(len({stream.hexdigest() for stream in streams.values()}) == 1, 'Raw stream digests differ')
    return {'actual_rows_compared_per_architecture': steps, 'all_realized_query_ID_orders_document_ID_orders_and_effective_negative_arrays_equal': True,
            'tokens_leaves_candidate_counts_and_next_LR_equal': True,
            'batch_stream_sha256_by_architecture': {arm: stream.hexdigest() for arm, stream in streams.items()},
            'label_evidence_boundary': 'Logs contain IDs and per-query effective-negative counts, not full label matrices. Exact ID orders plus authenticated deterministic native closure/admissibility reconstruct identical positive/allowed matrices; counts alone are not evidence of label identity.',
            'comparison_to128_first2k': {'first_different_ordered_query_batch_step': first_difference,
                'same_ordered_query_batches_of2000': same_batches, 'same_query_ID_slots_of64000': same_slots,
                'same_document_orders_of2000': same_documents, 'same_effective_negative_arrays_of2000': same_negatives,
                'same_step_query_set_overlap': hist(overlaps)} if reference else None}


def metrics_from_archive(inputs, path, queries, context, expected=None, subset=False):
    inputs.bind(path)
    with np.load(path, allow_pickle=False) as archive:
        documents = archive['document_ids'].tolist()
        query_ids = archive['query_ids'].tolist()
        offsets, indices, scores = archive['rank_offsets'], archive['rank_indices'], archive['rank_scores']
        require(documents == [row['id'] for row in context['dev'].rows], 'Native candidate axis/order changed')
        require(len(set(query_ids)) == len(query_ids) and offsets.shape == (len(query_ids) + 1,)
                and offsets[0] == 0 and offsets[-1] == len(indices) == len(scores)
                and bool((np.diff(offsets) >= 0).all()), 'Invalid raw rank offsets')
        positions = {qid: i for i, qid in enumerate(query_ids)}
        require(set(q['id'] for q in queries) <= positions.keys(), 'Raw query axis missing selection queries')
        if not subset:
            require(query_ids == [q['id'] for q in queries], 'Selected raw query axis/order changed')
        result, lengths, eligible_counts = {}, [], []
        ties_out_of_ID_order = 0
        for query in queries:
            index = positions[query['id']]
            start, end = int(offsets[index]), int(offsets[index + 1])
            ranked_indices, ranked_scores = indices[start:end], scores[start:end]
            require(len(set(ranked_indices.tolist())) == len(ranked_indices)
                    and bool(((ranked_indices >= 0) & (ranked_indices < len(documents))).all())
                    and bool(np.isfinite(ranked_scores).all()) and bool((np.diff(ranked_scores) <= 0).all()), 'Invalid raw ranking')
            allowed = trainer.admissibility(query, documents, context['dev_catalog'])
            ranked = [documents[int(i)] for i in ranked_indices]
            require(len(ranked) == min(1000, int(allowed.sum())) and bool(allowed[ranked_indices].all()), 'Raw ranks violate native date/self/source mask')
            qrels = {identifier: int(query.get('positive_grades', {}).get(identifier, 1)) for identifier in query['positive_ids']}
            doc_positions = {identifier: i for i, identifier in enumerate(documents)} if index == positions[queries[0]['id']] else doc_positions
            require(all(identifier in doc_positions and allowed[doc_positions[identifier]] for identifier in qrels), 'Missing/inadmissible selection qrel')
            grades = np.asarray([qrels.get(identifier, 0) for identifier in ranked], dtype=float)
            ideal = sorted(qrels.values(), reverse=True)[:10]
            ideal_dcg = sum(grade / np.log2(rank + 2) for rank, grade in enumerate(ideal))
            relevant = sum(grade > 0 for grade in qrels.values())
            hits = np.flatnonzero(grades[:100] > 0)
            values = {'nDCG@10': float(sum(grade / np.log2(rank + 2) for rank, grade in enumerate(grades[:10])) / ideal_dcg),
                      'RR@100': float(1 / (hits[0] + 1)) if len(hits) else 0.0,
                      **{f'R@{k}': float((grades[:k] > 0).sum() / relevant) for k in (10, 100, 1000)}}
            if expected:
                require(all(np.isclose(value, expected['per_query'][query['id']][key], rtol=0, atol=1e-12) for key, value in values.items()), 'Raw ranks disagree with stored per-query metrics')
            for j in np.flatnonzero(np.diff(ranked_scores) == 0):
                ties_out_of_ID_order += ranked[int(j)] < ranked[int(j) + 1]
            result[query['id']] = values
            lengths.append(len(ranked))
            eligible_counts.append(int(allowed.sum()))
        aggregate = {key: float(np.mean([result[qid][key] for qid in sorted(result)])) for key in next(iter(result.values()))}
        if expected:
            require(set(expected['per_query']) == set(result) if not subset else set(result) <= set(expected['per_query']), 'Metric query axis changed')
            if not subset:
                require(all(np.isclose(value, expected['query_macro'][key], rtol=0, atol=1e-12) for key, value in aggregate.items()), 'Metric aggregate mismatch')
        return {'raw': inputs.bind(path), 'archive_query_count': len(query_ids), 'analyzed_query_count': len(queries),
                'candidate_count': len(documents), 'ordered_document_ids_sha256': value_sha(documents),
                'ordered_analyzed_query_ids_sha256': value_sha([q['id'] for q in queries]),
                'archive_fields': list(archive.files), 'array_shapes_dtypes': {key: {'shape': list(archive[key].shape), 'dtype': str(archive[key].dtype)} for key in archive.files},
                'rank_length_distribution': hist(Counter(lengths)), 'admissible_candidate_count_distribution': hist(Counter(eligible_counts)),
                'raw_FP32_equal_score_adjacent_pairs_out_of_descending_ID_order': int(ties_out_of_ID_order),
                'tie_boundary': 'Metrics recomputed from stored rank order. FP32 archives cannot recover any higher-precision pre-serialization score distinctions.',
                'query_macro_recomputed_from_stored_ranks': aggregate,
                'per_query_metrics_recomputed_from_stored_ranks': result,
                'native_source_date_self_masks_and_all_qrels_revalidated': True}


def summarize_run(run, snapshots, rank_evidence, full):
    expected_steps = [1, *range(200, (10000 if full else 2000) + 1, 200)]
    require([row['step'] for row in run['curve']] == expected_steps, 'Actual selection opportunities differ from schedule')
    selected = max(run['curve'], key=lambda row: row['nDCG@10'])
    require(selected['step'] == run['selection']['step'] and selected['nDCG@10'] == run['result']['best_development']
            == run['selected']['query_macro']['nDCG@10'], 'Earliest strict-improvement checkpoint selection mismatch')
    require(run['initial']['query_count'] == run['selected']['query_count'] == 1960
            and run['initial']['candidate_count'] == run['selected']['candidate_count'] == 15729, 'Metric population changed')
    require(set(run['initial']['per_query']) == set(run['selected']['per_query']), 'Initial/selected query axes differ')
    train = np.asarray(run['training'], dtype=float)
    windows = []
    for start in range(0, len(train), 200):
        window = train[start:start + 200]
        windows.append({'first_step': int(window[0, 0]), 'last_step': int(window[-1, 0]),
                        'loss': stats(window[:, 1]), 'gradient_norm': stats(window[:, 2]),
                        'clipped_updates': int(window[:, 3].sum()), 'clipped_fraction': float(window[:, 3].mean())})
    endpoint = snapshots[len(train)]
    for key, target in (('unique_documents', 'unique_documents'), ('unique_queries', 'unique_queries'),
                        ('unique_known_positive_edges', 'unique_positive_edges'), ('unique_content_groups', 'unique_content_groups'),
                        ('unique_source_tokens', 'unique_source_tokens'), ('unique_leaf_vectors', 'unique_leaf_vectors')):
        require(endpoint[key] == run['result'][target], f'Raw exposure disagrees with result: {target}')
    require(endpoint['document_presentations'] == run['result']['logged_attempted_paper_presentations'], 'Attempted work differs')
    best2k = max((row for row in run['curve'] if row['step'] <= 2000), key=lambda row: row['nDCG@10'])
    initial_score = run['initial']['query_macro']['nDCG@10']
    final_score = run['curve'][-1]['nDCG@10']
    return {'run_id': run['config']['run_id'], 'actual_updates': len(train), 'fixed_schedule_updates': run['config']['steps'],
            'status': run['result']['status'], 'config': run['resolved']['config'],
            'initial_step0_descriptive_not_selection_eligible': {'nDCG@10': initial_score, 'query_macro': run['initial']['query_macro']},
            'at2000': next(row for row in run['curve'] if row['step'] == 2000), 'best_within_first2000': best2k,
            'selected': selected | {'query_macro': run['selected']['query_macro']},
            'endpoint': run['curve'][-1], 'endpoint_minus_selected_nDCG10': final_score - selected['nDCG@10'],
            'selection': {'actual_positive_step_opportunities': len(run['curve']), 'initial_additional_evaluation': 1,
                          'rule': 'Earliest strict improvement (>), initial step0 excluded', 'steps': expected_steps},
            'development_curve_including_initial': [{'step': 0, 'nDCG@10': initial_score, 'selection_eligible': False},
                                                   *[row | {'selection_eligible': True} for row in run['curve']]],
            'training_curve_columns': ['step', 'loss', 'gradient_norm_before_clipping', 'clipped', 'elapsed_pre_current_eval_seconds', 'attempt_seconds_pre_current_eval', 'next_update_lr'],
            'training_curve_all_updates': run['training'], 'training_statistics_by200_updates': windows,
            'training_loss': stats(train[:, 1]), 'gradient_norm_before_clipping': stats(train[:, 2]),
            'clipped_updates': int(train[:, 3].sum()), 'clipped_fraction': float(train[:, 3].mean()),
            'attempt_records': run['attempts'], 'raw_result': run['result'],
            'exposure_snapshots': {str(key): value for key, value in snapshots.items()},
            'selected_rank_evidence': rank_evidence,
            'model_and_selected_index_cost': {'trainable_parameters': run['resolved']['trainable_parameters'],
                'FP32_trainable_parameter_coordinate_bytes_arithmetic_not_measured_memory': run['resolved']['trainable_parameters'] * 4,
                **{key: run['selected'][key] for key in ('index_coordinate_bytes', 'indexing_seconds', 'search_seconds', 'metric_seconds')},
                'boundary': 'Learned composer/query/document heads only. Checkpoints include optimizer/scheduler/RNG state and are not parameter-only memory. Index bytes are one FP32 768-coordinate root per native candidate, excluding IDs, model, frozen encoder/caches, metadata, ranks, allocator and search workspace. Selected evaluation wall components are not training-only CPU time.'},
            'timing': {'result_elapsed_seconds': run['result']['elapsed'], 'input_loading_seconds': run['result']['input_loading_seconds'],
                'logged_attempt_seconds_lower_bound': run['result']['logged_attempt_seconds_lower_bound'],
                'step2000_pre_evaluation_elapsed_seconds': run['rows_by_step'][2000]['elapsed'],
                'step2000_post_evaluation_prefix_upper_bound_seconds': run['rows_by_step'].get(2001, {}).get('elapsed'),
                'boundary': 'Learning elapsed is captured BEFORE the current evaluation. Completed result elapsed includes initial/all evaluations, checkpoint/rank writes and training after loading. Step2001 also includes its own update, so it is only an upper bound for the step2000 post-evaluation prefix. No per-update CPU-only or training-only timer exists.'}}


def resource_evidence(text, uri, runs):
    sections = re.split(r'\s*Command being timed: ', text)
    require(len(sections) == 3, 'Expected two complete GNU-time child reports')
    children = {}
    def field(section, label):
        match = re.search(r'^\s*' + re.escape(label) + r':\s*(.+)$', section, re.MULTILINE)
        require(match is not None, f'Missing measured resource field: {label}')
        return match.group(1).strip()
    for section in sections[1:]:
        arm = next(arm for arm in ARMS if f'/{arm}.json' in section.splitlines()[0])
        wall_string = field(section, 'Elapsed (wall clock) time (h:mm:ss or m:ss)')
        wall = 0.0
        for part in wall_string.split(':'):
            wall = wall * 60 + float(part)
        user, system = float(field(section, 'User time (seconds)')), float(field(section, 'System time (seconds)'))
        children[arm] = {'user_CPU_seconds': user, 'system_CPU_seconds': system, 'total_CPU_seconds': user + system,
                         'wall_seconds': wall, 'wall_original': wall_string,
                         'maximum_RSS_kbytes_GNU_time': int(field(section, 'Maximum resident set size (kbytes)')),
                         'maximum_RSS_bytes_GNU_time_kibibytes': int(field(section, 'Maximum resident set size (kbytes)')) * 1024,
                         'reported_CPU_percent': field(section, 'Percent of CPU this job got'),
                         'exit_status': int(field(section, 'Exit status'))}
    logged = defaultdict(list)
    for line in text.splitlines():
        for arm, run in runs.items():
            if line.startswith(run['config']['run_id'] + ' '):
                run_id, step, loss, ndcg, elapsed = line.split()
                logged[arm].append((int(step), float(loss), float(ndcg), float(elapsed)))
    for arm, run in runs.items():
        require(logged[arm] == [(r['step'], r['loss'], r['nDCG@10'], r['elapsed_pre_current_evaluation_seconds']) for r in run['curve']], 'Resource stdout does not authenticate actual learning curve')
        require(children[arm]['exit_status'] == 0, 'Child did not complete successfully')
    launcher = re.search(r'^Wall time: ([0-9.]+) seconds\s*$', text, re.MULTILINE)
    return {'source_uri': uri, 'UTF8_text_sha256': hashlib.sha256(text.encode()).hexdigest(), 'exact_log_text': text,
            'children': children, 'serial_launcher_wall_seconds': float(launcher.group(1)) if launcher else None,
            'all51_stdout_curve_rows_per_arm_match_actual_learning_logs': True,
            'boundary': 'Measured entire child process (startup/loading, optimization, all evaluations, ranking/checkpoint writes); not training-only or encoder-build cost. CPU8 environment does not imply eight continuously occupied cores. Concurrent external workloads/hardware isolation are unresolved. Launcher wall is separate, not additional child CPU time.'}


def metadata_evidence(context, tables):
    summary = {}
    for name, rows in tables.items():
        fields = Counter(key for row in rows for key in row)
        families = {key for row in rows for key in row.get('source_family_keys', [])}
        summary[name] = {'rows': len(rows), 'field_availability_counts': dict(sorted(fields.items())),
                         'unique_groups': len({row['group'] for row in rows if row.get('group')}),
                         'source_counts': dict(Counter(row['source'] for row in rows)),
                         'distinct_source_family_keys_when_present': len(families),
                         'section_evidence_annotations': 'Not supplied by these authenticated source/feature tables. Text/operational family keys and length metadata are not section-local relevance or rationale labels.'}
    candidate_rows = [{'id': row['id'], 'group': row['group'], 'source': row['source'],
                       'tokens': row['tokens'], 'native_leaves': len(row['leaves'])} for row in context['dev'].rows]
    query_rows = []
    for query in context['dev_queries']:
        feature = context['dev_q'].by_id[query['id']]
        query_rows.append({'id': query['id'], 'group': query.get('group'), 'source': query['source'],
                           'date': query['date'], 'tokens': feature['tokens'], 'native_blocks': len(feature['leaves']),
                           'positive_ids': query['positive_ids'], 'source_document_id': query.get('source_document_id')})
    return {'source_table_schema_and_family_availability': summary,
            'length_boundary': 'Token counts and leaf/block counts come from the authenticated actual GTE FeatureStore, not whitespace word counts or inferred sections. Group fields are existing operational content/family groups, not semantic section labels.',
            'selection_candidate_metadata_on_raw_document_axis': candidate_rows,
            'selection_query_metadata_on_raw_query_axis': query_rows,
            'candidate_tokens': stats([row['tokens'] for row in candidate_rows]),
            'candidate_native_leaves': hist(Counter(row['native_leaves'] for row in candidate_rows)),
            'query_tokens': stats([row['tokens'] for row in query_rows]),
            'query_native_blocks': hist(Counter(row['native_blocks'] for row in query_rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool-plan', required=True, type=Path)
    parser.add_argument('--stage128', required=True, type=Path)
    parser.add_argument('--prior', required=True, type=Path)
    parser.add_argument('--bm25', required=True, type=Path)
    parser.add_argument('--run-root', required=True, type=Path)
    resource_group = parser.add_mutually_exclusive_group(required=True)
    resource_group.add_argument('--resource-log', help='Exact GNU-time/stdout text path, or - for stdin')
    resource_group.add_argument('--resource-results', type=Path, help='Read retained exact resource text from a previous analysis result')
    parser.add_argument('--resource-uri', default='artifact://842')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and all(os.environ.get(key) == '1' for key in THREAD_VARS),
            'Explicitly hide CUDA and set all four numerical thread environment variables to1')
    if args.output.exists():
        raise FileExistsError(f'Immutable output already exists: {args.output}')
    started, cpu_started = time.perf_counter(), time.process_time()
    global np, trainer
    import numpy as np
    import torch
    import train_native as trainer
    from prepare_source_controls import cpu_native_functions
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    inputs = Inputs()
    implementation = inputs.bind(__file__)
    plan = inputs.json(args.pool_plan)
    stage = inputs.json(args.stage128)
    prior = inputs.json(args.prior)
    lexical = inputs.json(args.bm25)['ecthr_pcr_v2']
    phase2 = args.pool_plan.resolve().parent
    inputs.reference(plan['implementation'])
    inputs.reference(plan['read_only_original_legal_plan'])
    inputs.reference(stage['source_plan'])
    inputs.reference(stage['separate_larger_negative_pool_plan'])
    sampler = inputs.json(**{'path': plan['actual_CPU_sampler_evidence']['path'], 'expected': plan['actual_CPU_sampler_evidence']['sha256']})
    inputs.reference(sampler['reused_analysis_helper'])
    inputs.bind(phase2 / 'legal_population_exposure_v1.json', prior['selection_decision_sha256'])
    inputs.bind(phase2 / 'population_reservation_legal_v1.json')
    shared_costs = inputs.json(phase2 / 'legal_encoding_builds.json')
    for item in shared_costs['caches'].values():
        inputs.reference(item)
    runs, old_runs = {}, {}
    for arm in ARMS:
        cfg = inputs.reference(plan['resolved_new_configs'][arm])
        runs[arm] = authenticate_run(inputs, Path(cfg['path']), args.run_root, 10000)
        old = plan['read_only_actual_legal_first2k_runs'][arm]
        for key in ('config', 'resolved', 'result', 'selection', 'learning', 'initial_checkpoint', 'latest_checkpoint'):
            inputs.reference(old[key])
        old_runs[arm] = authenticate_run(inputs, Path(old['config']['path']), args.run_root, 2000)
        differences = {key for key in runs[arm]['config'] if runs[arm]['config'][key] != old_runs[arm]['resolved']['config'][key]}
        require(differences == {'candidate_count', 'run_id'}, '128/512 intervention altered another configuration field')
    load, _, interface = cpu_native_functions()
    require(interface == plan['native_interface'], 'Authenticated native AST preparation interface changed')
    context = load(runs[ARMS[0]]['resolved']['config'])
    old_context = dict(context, cfg=old_runs[ARMS[0]]['resolved']['config'])
    for arm, run in {**{f'512_{k}': v for k, v in runs.items()}, **{f'128_{k}': v for k, v in old_runs.items()}}.items():
        reference = runs[ARMS[0]]['resolved']
        for key in ('training_documents', 'feature_manifests', 'query_tables', 'metadata_tables', 'population_reservation_sha256',
                    'known_positive_policy', 'eligible_query_counts_by_source', 'eligible_document_counts_by_source', 'excluded_subset_query_ids'):
            require(run['resolved'][key] == reference[key], f'Native input/policy changed: {arm}/{key}')
    require((len(context['queries']), len(context['pool']), len(context['dev_queries']), len(context['dev'].rows)) == (9325, 10234, 1960, 15729), 'Actual legal population narrowed')
    require(context['pool'] == runs[ARMS[0]]['resolved']['training_documents'] and not context['excluded_queries'], 'Training document order or query inclusion changed')
    tables = read_source_tables(inputs, context)
    labels, originals = labeling_audit(context)
    require((labels['unique_original_edges'], labels['unique_known_edges'], labels['unique_derived_admissible_same_wording_edges']) == (83532, 85810, 2278), 'Expected original/derived accounting changed')
    negative = np.stack([context['negatives_for'](query) for query in context['queries']])
    require(bool(negative.any(1).all()), 'An eligible query lacks legal assumed negatives')
    old_accounting, accounting = Accounting(old_context, originals, negative), Accounting(context, originals, negative)
    old_snapshots = {step: None for step in (200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000)}
    old_pair = scan_pair(old_runs, old_accounting, 2000, old_snapshots)
    snapshots = {step: None for step in range(200, 10001, 200)}
    pair = scan_pair(runs, accounting, 10000, snapshots, old_runs[ARMS[0]]['directory'] / 'learning.jsonl')
    for step, expected in ((2000, plan['observed_first2k_information_dose']['new512']),):
        require(snapshots[step]['batch_stream_sha256'] == expected['batch_stream_sha256'], 'Actual512 differs from prospective prepared sampler stream')
        require(snapshots[step]['reconstructed_positive_mask_stream_sha256'] == expected['positive_mask_stream_sha256']
                and snapshots[step]['reconstructed_allowed_mask_stream_sha256'] == expected['allowed_mask_stream_sha256'], 'Reconstructed512 labels differ from prior native AST sampler masks')
    require(old_snapshots[2000]['batch_stream_sha256'] == plan['observed_first2k_information_dose']['old128']['batch_stream_sha256'], 'Actual128 changed since preparation')
    require(old_snapshots[2000]['reconstructed_positive_mask_stream_sha256'] == plan['observed_first2k_information_dose']['old128']['positive_mask_stream_sha256']
            and old_snapshots[2000]['reconstructed_allowed_mask_stream_sha256'] == plan['observed_first2k_information_dose']['old128']['allowed_mask_stream_sha256'], 'Reconstructed128 labels differ from prior native AST masks')
    reports, old_reports = {}, {}
    for arm in ARMS:
        rank_evidence = metrics_from_archive(inputs, runs[arm]['raw_path'], context['dev_queries'], context, runs[arm]['selected'])
        reports[arm] = summarize_run(runs[arm], snapshots, rank_evidence, True)
        old_rank = metrics_from_archive(inputs, old_runs[arm]['raw_path'], context['dev_queries'], context, old_runs[arm]['selected'])
        old_reports[arm] = summarize_run(old_runs[arm], old_snapshots, old_rank, False)
        require(old_reports[arm]['selected']['nDCG@10'] == stage['conditions'][arm]['selected']['development_ndcg10'], 'Preserved128 stage metric changed')
    bm_manifest = inputs.json(lexical['evaluation_manifest']['path'], lexical['evaluation_manifest']['sha256'])
    require(prior['BM25_full_dev_manifest']['sha256'] == lexical['evaluation_manifest']['sha256'], 'Prior/BM25 lineage differs')
    bm_metrics_entry = next(item for item in bm_manifest['artifacts'] if item['file'] == 'metrics.json')
    bm_metrics = inputs.json(Path(lexical['evaluation_manifest']['path']).parent / 'metrics.json', bm_metrics_entry['sha256'])
    inputs.reference(lexical['raw_predictions'])
    bm25 = metrics_from_archive(inputs, lexical['raw_predictions']['path'], context['dev_queries'], context, bm_metrics, subset=True)
    require(all(np.isclose(value, prior['BM25_same1960query_selection'][key], rtol=0, atol=1e-12)
                for key, value in bm25['query_macro_recomputed_from_stored_ranks'].items()), 'Same-axis1960 BM25 differs from bound prior report')
    if args.resource_results:
        previous = inputs.json(args.resource_results)
        text = previous['measured_resources']['exact_log_text']
        require(hashlib.sha256(text.encode()).hexdigest() == previous['measured_resources']['UTF8_text_sha256'], 'Retained resource text changed')
    elif args.resource_log == '-':
        text = sys.stdin.read()
    else:
        inputs.bind(args.resource_log)
        text = Path(args.resource_log).read_text()
    measured = resource_evidence(text, args.resource_uri, runs)
    comparisons = {}
    for arm in ARMS:
        new, old = reports[arm], old_reports[arm]
        comparisons[arm] = {'query_presentations_at2000_each': 64000,
            'at2000_nDCG10_512_minus128': new['at2000']['nDCG@10'] - old['at2000']['nDCG@10'],
            'best_within_first2000_nDCG10_512_minus128': new['best_within_first2000']['nDCG@10'] - old['best_within_first2000']['nDCG@10'],
            'step2000_pre_evaluation_wall_512_over128': new['timing']['step2000_pre_evaluation_elapsed_seconds'] / old['timing']['step2000_pre_evaluation_elapsed_seconds'],
            'cost_boundary': 'Actual same pre-current-evaluation wall boundary, including earlier evaluations/serialization and concurrent-work effects; not training-only time, CPU-seconds, FLOPs or matched compute. Full512 selected10k opportunity set is separate from128 attained2k.',
            'work_ratios512_over128_at2000': {key: snapshots[2000][key] / old_snapshots[2000][key]
                for key in ('document_presentations', 'document_token_presentations', 'leaf_presentations', 'unique_documents', 'unique_source_tokens', 'unique_leaf_vectors')}}
        selected_score, endpoint = new['selected']['nDCG@10'], new['endpoint']['nDCG@10']
        new['descriptive_control_differences'] = {'selected_minus_BM25_same1960': selected_score - prior['BM25_same1960query_selection']['nDCG@10'],
            'selected_minus_initial_same_axis': selected_score - new['initial_step0_descriptive_not_selection_eligible']['nDCG@10'],
            'endpoint10000_minus_selected': endpoint - selected_score,
            'selection_points_below_BM25_same1960': sum(row['nDCG@10'] < prior['BM25_same1960query_selection']['nDCG@10'] for row in runs[arm]['curve'])}
    feature_costs = {}
    for name, store in context['stores'].items():
        manifest = store.manifest
        feature_costs[name] = {'manifest': inputs.bind(Path(context['cfg'][name]) / 'manifest.json'),
            'authenticated_shards': len(manifest['shards']), 'shard_bytes': sum((store.directory / item['file']).stat().st_size for item in manifest['shards']),
            'records': len(store.rows), 'native_vectors': sum(len(row['leaves']) for row in store.rows),
            'source_tokens': sum(row['tokens'] for row in store.rows), 'dimension': manifest['dimension'],
            'coordinate_bytes_FP32_arithmetic': sum(len(row['leaves']) for row in store.rows) * manifest['dimension'] * 4,
            'recorded_shard_seconds': sum(item['seconds'] for item in manifest['shards']), 'identity': manifest['identity']}
    result = {'schema': 1, 'study': 'Completed legal512 negative-pool exploratory selection-DEV analysis',
        'status': 'actual_full10000_rows_per_arm_analyzed_read_only', 'implementation': implementation,
        'inputs': {'pool_plan': inputs.bind(args.pool_plan), 'stage128': inputs.bind(args.stage128),
                   'prior': inputs.bind(args.prior), 'BM25': inputs.bind(args.bm25), 'run_root': str(args.run_root.resolve())},
        'native_interface': interface, 'label_reconciliation': labels,
        'population': {'training_queries': 9325, 'training_documents': 10234, 'selection_queries': 1960, 'native_candidates': 15729,
            'full_legal_negative_population_count_per_query': hist(Counter(negative.sum(1).tolist())),
            'candidate_only_documents_legal_as_assumed_negative_for_any_training_query': int(negative[:, accounting.candidate_only].any(0).sum())},
        'realized512_pair': pair, 'preserved128_pair': old_pair, 'conditions512': reports,
        'matched2000_query_presentation_dose': {'conditions128': old_reports, 'comparisons512_vs128': comparisons,
            'stream_comparison': pair['comparison_to128_first2k'],
            'interpretation': 'Equal64000 query presentations, not exact query-ID/negative streams or total compute. The first differing ordered query batch is step2.128 attained only2000 updates of its unchanged10000 schedule; it is not a completed10k control.'},
        'controls_same1960_query_axis': {'BM25': bm25,
            'initial_dense_pool': reports[ARMS[0]]['initial_step0_descriptive_not_selection_eligible'],
            'initial_attention': reports[ARMS[1]]['initial_step0_descriptive_not_selection_eligible'],
            'initial_raw_ranks_available': False,
            'initial_boundary': 'Initial metrics/per-query axis are bound, but trainer discards initial raw rank archive. Initial attention is near its dense mean initialization, not assumed numerically identical.',
            'BM25_full2186_not_used_as_same_axis_control': lexical['metrics']['query_macro']['nDCG@10']},
        'metadata_availability': metadata_evidence(context, tables), 'measured_resources': measured,
        'shared_encoder_and_cache_costs': {'existing_build_report': shared_costs, 'actual_authenticated_feature_stores': feature_costs,
            'boundary': 'Existing shared frozen GTE encoder/cache acquisition is outside these CPU child runs; four separately stored populations overlap in text and must not be represented as disjoint acquired labels/documents. Build segment timers exclude source SHA passes; summed segment seconds are not a fresh end-to-end measurement. No encoder model was loaded here.',
            'unresolved': ['Encoder parameter/resident-memory footprint is not measured by these child reports.',
                           'Training-only CPU-seconds, per-evaluation CPU-seconds, hardware isolation and full energy/FLOPs are not recoverable from existing logs.']},
        'descriptive512_architecture_differences': {'selected_pooled_minus_selected_attention_nDCG10': reports['weighted_B']['selected']['nDCG@10'] - reports['flat_attention_B']['selected']['nDCG@10'],
            'at10000_pooled_minus_attention_nDCG10': reports['weighted_B']['endpoint']['nDCG@10'] - reports['flat_attention_B']['endpoint']['nDCG@10'],
            'attention_over_pooled_child_CPU_seconds': measured['children']['flat_attention_B']['total_CPU_seconds'] / measured['children']['weighted_B']['total_CPU_seconds'],
            'attention_over_pooled_child_wall_seconds': measured['children']['flat_attention_B']['wall_seconds'] / measured['children']['weighted_B']['wall_seconds'],
            'interpretation': 'Generic pooled control has the higher selected DEV score; attention costs more here. Both10000 endpoints are below their own earlier selected scores. One seed and development selection do not support superiority, mechanism, significance or a final verdict.'},
        'limits': ['All outcomes are exploratory one-seed, corpus-shared, development-exposed selected results; no confidence intervals or inferential/final superiority claim.',
                   'Actual candidate-only documents and legal assumed negatives are unjudged, not established irrelevant. Same-wording-derived edges are not new original human labels.',
                   '51 actual selection opportunities plus initial apply to each completed512 run. Preserved128 has11 positive-step opportunities plus initial at its actual2k pause, not51 already exercised.',
                   'Within512 actual ID and effective-negative arrays match for all10000 updates; architecture and microbatch work still differ.128vs512 streams differ from step2 and change denominator composition, query/edge presentations and compute.',
                   'Native full candidate/qrels/source/self/date policies are unchanged. Operational groups and ordinary token/leaf metadata do not provide section evidence annotations.',
                   'Existing original failed Phase1 CPU replay, prior128 evidence, running queues, implementations, inputs, plans, checkpoints and manuscripts remain untouched.'],
        'operations': {'new_training': False, 'new_model_inference': False, 'new_encoder_work': False,
                       'metrics_recomputed_from_existing_development_predictions': True, 'final_queries_or_outcomes_opened': False,
                       'checkpoint_bytes_hashed_only_never_loaded': True, 'torch_CPU_threads': torch.get_num_threads(),
                       'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'thread_environment': {key: os.environ[key] for key in THREAD_VARS}},
        'reproduction': {'command': 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:studies/phase2 .venv/bin/python studies/phase2/analyze_legal_negative_pool.py --pool-plan studies/phase2/legal_negative_pool_plan.json --stage128 studies/phase2/legal_retrieval_stage1.json --prior studies/phase2/legal_prior_development.json --bm25 studies/phase2/native_bm25_development.json --run-root studies/phase2/local/runs --resource-results studies/phase2/legal_negative_pool_results.json --output NEW_UNUSED_OUTPUT.json',
                         'output_policy': 'Exclusive creation only; refuses any existing output. All original evidence is read-only. Resource text retained for reproduction without the ephemeral artifact.'},
        'authenticated_input_files': list(inputs.files.values()),
        'analysis_resources': {'wall_seconds_before_output_serialization': time.perf_counter() - started,
            'process_CPU_seconds_before_output_serialization': time.process_time() - cpu_started,
            'maximum_RSS_bytes_before_output_serialization': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == implementation['sha256'], 'Analysis source changed during execution')
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'output': str(args.output), 'implementation_sha256': implementation['sha256'],
                      'selected': {arm: reports[arm]['selected'] for arm in ARMS},
                      'label_counts': {key: labels[key] for key in ('unique_original_edges', 'unique_derived_admissible_same_wording_edges', 'unique_known_edges')},
                      'full512_batch_stream_sha256': snapshots[10000]['batch_stream_sha256'],
                      'analysis_wall_seconds': time.perf_counter() - started}, sort_keys=True))


if __name__ == '__main__':
    main()
