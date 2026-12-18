"""Audit actual legal first2k records and prepare a larger-pool information dose.

Only authenticated existing inputs and the original NativeTrainer data/pool AST
are executed. No model, optimizer, forward pass, scoring, or training is run.
Existing legal plans, records, caches, reservation and implementations are read-only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from encoding import BASE, digest, save_json
from prepare_source_controls import (
    binding, canonical, cpu_native_functions, histogram_stats, integer_stats,
    masks_for_logged_pool, population, value_digest,
)
import train_native as trainer


ARMS = ('weighted_B', 'flat_attention_B')
BASELINE_ARMS = (*ARMS, 'flat_transformer_B', 'tree_transformer_B')
CONFIG_DIR = BASE / 'local/campaign_configs/legal_negative_pool_v1'
PRIVATE = BASE / 'local/diagnostics/legal_negative_pool_v1'
PLAN = BASE / 'legal_negative_pool_plan.json'
ENDPOINTS = tuple(range(200, 2001, 200))
DRAW_KEYS = ('cfg', 'queries', 'probabilities', 'negatives_for', 'pool_set',
             'pool_positions', 'known', 'pool', 'train_catalog', 'train')
RECORD_KEYS = ('step', 'query_ids', 'document_ids', 'candidate_count',
               'effective_assumed_negatives', 'effective_assumed_negatives_per_query',
               'document_token_presentations', 'leaf_presentations', 'next_update_lr')


def packed_digest(mask):
    return hashlib.sha256(canonical(list(mask.shape)) + np.packbits(mask).tobytes()).hexdigest()


class Exposure:
    def __init__(self, context, original_documents):
        self.context = context
        self.original_documents = original_documents
        self.query_presentations = Counter()
        self.document_presentations = Counter()
        self.negative_document_presentations = Counter()
        self.positive_document_presentations = Counter()
        self.fill_document_presentations = Counter()
        self.uniform_document_presentations = Counter()
        self.cover_document_presentations = Counter()
        self.original_edges = set()
        self.known_edges = set()
        self.original_edge_presentations = 0
        self.known_edge_presentations = 0
        self.tokens = 0
        self.leaves = 0
        self.masks = Counter()
        self.stats = defaultdict(Counter)
        self.per_query = defaultdict(lambda: Counter())
        self.stream = hashlib.sha256()
        self.query_stream = hashlib.sha256()
        self.positive_stream = hashlib.sha256()
        self.allowed_stream = hashlib.sha256()

    def add(self, step, selected, identifiers, positive, allowed, cover):
        context = self.context
        rows = [context['train'].by_id[identifier] for identifier in identifiers]
        positions = [context['pool_positions'][identifier] for identifier in identifiers]
        if len(set(identifiers)) != len(identifiers) or not set(identifiers) <= context['pool_set']:
            raise ValueError('Repeated or non-admitted candidate')
        known_union = set().union(*(context['known'][query['id']] for query in selected))
        cover_ids = [context['pool'][index] for index in cover]
        fill = set(identifiers) - known_union
        uniform = fill - set(cover_ids)
        if (not known_union <= set(identifiers) or not set(cover_ids) <= fill
                or len(identifiers) != max(context['cfg']['candidate_count'], len(known_union) + len(cover_ids))):
            raise ValueError('Native mandatory-positive/coverage/overflow accounting changed')
        negative = allowed & ~positive
        effective = negative.sum(1).tolist()
        candidate_only = np.asarray([identifier not in self.original_documents for identifier in identifiers])
        fill_mask = np.asarray([identifier in fill for identifier in identifiers])
        uniform_mask = np.asarray([identifier in uniform for identifier in identifiers])
        expected_negative = np.stack([context['negatives_for'](query)[positions] for query in selected])
        if not np.array_equal(negative, expected_negative):
            raise ValueError('Sample negative mask differs from the full native legal-negative mask')
        if not (positive & allowed).any(1).all() or not negative.any(1).all():
            raise ValueError('Missing admissible positive or assumed negative')
        raw = np.stack([trainer.admissibility(query, identifiers, context['train_catalog']) for query in selected])
        if (allowed & ~raw).any() or (positive & ~allowed).any():
            raise ValueError('Positive/admissibility mask violation')
        stages = Counter()
        for index, query in enumerate(selected):
            original = set(query['positive_ids'])
            known = context['known'][query['id']]
            if not original <= known <= set(identifiers):
                raise ValueError('Original or wording-union positive omitted')
            found = {identifier for identifier, yes in zip(identifiers, positive[index] & allowed[index], strict=True) if yes}
            if found != known:
                raise ValueError('Known-positive accounting differs from the unmodified labels')
            source_allowed = np.asarray([row['source'] == query['source'] for row in rows])
            excluded = {query['id'], query.get('source_document_id'), *query.get('excluded_ids', [])}
            self_allowed = np.asarray([identifier not in excluded for identifier in identifiers])
            temporal = np.asarray([context['train_catalog'][identifier]['date'] < query['date'] for identifier in identifiers])
            stages['source'] += int((~source_allowed).sum())
            stages['self_or_explicit_exclusion_after_source'] += int((source_allowed & ~self_allowed).sum())
            stages['not_strictly_prior_after_source_self'] += int((source_allowed & self_allowed & ~temporal).sum())
            stages['unjudged_positive_family_after_native_admissibility'] += int((raw[index] & ~allowed[index]).sum())
            if not np.array_equal(raw[index], source_allowed & self_allowed & temporal):
                raise ValueError('Independent temporal/source/self mask decomposition differs')
            self.query_presentations[query['id']] += 1
            self.original_edges.update((query['id'], identifier) for identifier in original)
            self.known_edges.update((query['id'], identifier) for identifier in found)
            self.original_edge_presentations += len(original)
            self.known_edge_presentations += len(found)
            counts = self.per_query[query['id']]
            counts['presentations'] += 1
            counts['effective_assumed_negative_presentations'] += effective[index]
            counts['candidate_only_effective_assumed_negative_presentations'] += int(negative[index, candidate_only].sum())
            counts['fill_effective_assumed_negative_presentations'] += int(negative[index, fill_mask].sum())
            counts['original_positive_edge_presentations'] += len(original)
            counts['wording_augmented_edge_presentations'] += len(found - original)
            counts['minimum_effective_assumed_negatives'] = min(counts.get('minimum_effective_assumed_negatives', effective[index]), effective[index])
            counts['maximum_effective_assumed_negatives'] = max(counts.get('maximum_effective_assumed_negatives', 0), effective[index])
        if sum(stages.values()) != int((~allowed).sum()):
            raise ValueError('Mask stages do not partition the excluded query-document pairs')
        self.masks.update(stages)
        for index, (identifier, row) in enumerate(zip(identifiers, rows, strict=True)):
            self.document_presentations[identifier] += 1
            self.negative_document_presentations[identifier] += int(negative[:, index].sum())
            self.positive_document_presentations[identifier] += int((positive[:, index] & allowed[:, index]).sum())
            if identifier in fill:
                self.fill_document_presentations[identifier] += 1
            if identifier in uniform:
                self.uniform_document_presentations[identifier] += 1
            if identifier in cover_ids:
                self.cover_document_presentations[identifier] += 1
        tokens = sum(row['tokens'] for row in rows)
        leaves = sum(len(row['leaves']) for row in rows)
        self.tokens += tokens
        self.leaves += leaves
        self.stats['candidate_count'][len(identifiers)] += 1
        self.stats['mandatory_known_positive_union'][len(known_union)] += 1
        self.stats['minimum_negative_cover_additions'][len(cover_ids)] += 1
        self.stats['uniform_random_fill_additions'][len(uniform)] += 1
        self.stats['all_nonpositive_union_fill_additions'][len(fill)] += 1
        self.stats['candidate_only_documents_in_pool'][int(candidate_only.sum())] += 1
        self.stats['effective_assumed_negatives'].update(effective)
        self.stats['candidate_only_effective_assumed_negatives'].update(negative[:, candidate_only].sum(1).tolist())
        self.stats['fill_effective_assumed_negatives'].update(negative[:, fill_mask].sum(1).tolist())
        self.stats['uniform_fill_effective_assumed_negatives'].update(negative[:, uniform_mask].sum(1).tolist())
        stream_row = {'step': step, 'query_ids': [query['id'] for query in selected], 'document_ids': identifiers,
                      'effective_assumed_negatives_per_query': effective}
        self.stream.update(canonical(stream_row) + b'\n')
        self.query_stream.update(canonical(stream_row['query_ids']) + b'\n')
        positive_hash, allowed_hash = packed_digest(positive), packed_digest(allowed)
        self.positive_stream.update(bytes.fromhex(positive_hash))
        self.allowed_stream.update(bytes.fromhex(allowed_hash))
        return stream_row | {
            'candidate_count': len(identifiers), 'mandatory_known_positive_union_count': len(known_union),
            'minimum_negative_cover_document_ids': cover_ids,
            'uniform_random_fill_document_ids': [identifier for identifier in identifiers if identifier in uniform],
            'candidate_only_document_count': int(candidate_only.sum()),
            'known_positive_counts_per_query': (positive & allowed).sum(1).tolist(),
            'candidate_only_effective_assumed_negatives_per_query': negative[:, candidate_only].sum(1).tolist(),
            'document_token_presentations': tokens, 'leaf_presentations': leaves,
            'positive_mask_sha256': positive_hash, 'allowed_mask_sha256': allowed_hash,
            'excluded_pair_stage_counts': dict(stages),
        }

    def snapshot(self, step):
        context = self.context
        documents = set(self.document_presentations)
        candidate_only = documents - self.original_documents
        active_negatives = {identifier for identifier, count in self.negative_document_presentations.items() if count}
        known_positive = {identifier for identifier, count in self.positive_document_presentations.items() if count}
        fill = set(self.fill_document_presentations)
        return {
            'optimizer_updates_equivalent_draws_not_training': step,
            'query_presentations': sum(self.query_presentations.values()), 'unique_queries': len(self.query_presentations),
            'missing_eligible_queries': len(context['queries']) - len(self.query_presentations),
            'document_presentations': sum(self.document_presentations.values()), 'unique_documents': len(documents),
            'unique_content_groups': len({context['train'].by_id[identifier]['group'] for identifier in documents}),
            'unique_original_training_positive_documents': len(documents & self.original_documents),
            'unique_candidate_only_documents': len(candidate_only),
            'candidate_only_coverage_fraction': len(candidate_only) / (len(context['pool']) - len(self.original_documents)),
            'candidate_only_document_presentations': sum(self.document_presentations[identifier] for identifier in candidate_only),
            'unique_documents_used_as_legal_assumed_negatives': len(active_negatives),
            'unique_candidate_only_documents_used_as_legal_assumed_negatives': len(active_negatives & candidate_only),
            'unique_documents_never_used_as_a_known_positive': len(documents - known_positive),
            'unique_fill_documents': len(fill), 'unique_uniform_random_fill_documents': len(self.uniform_document_presentations),
            'unique_minimum_cover_documents': len(self.cover_document_presentations),
            'unique_fill_documents_used_as_legal_assumed_negatives': len(fill & active_negatives),
            'unique_original_positive_edges': len(self.original_edges), 'unique_known_positive_edges': len(self.known_edges),
            'unique_wording_augmented_edges': len(self.known_edges - self.original_edges),
            'original_positive_edge_presentations': self.original_edge_presentations,
            'known_positive_edge_presentations': self.known_edge_presentations,
            'wording_augmented_edge_presentations': self.known_edge_presentations - self.original_edge_presentations,
            'document_token_presentations': self.tokens, 'leaf_presentations': self.leaves,
            'unique_source_tokens': sum(context['train'].by_id[identifier]['tokens'] for identifier in documents),
            'unique_leaf_vectors': sum(len(context['train'].by_id[identifier]['leaves']) for identifier in documents),
            'candidate_only_unique_source_tokens': sum(context['train'].by_id[identifier]['tokens'] for identifier in candidate_only),
            'candidate_only_unique_leaf_vectors': sum(len(context['train'].by_id[identifier]['leaves']) for identifier in candidate_only),
            'excluded_query_document_pair_stage_counts': dict(self.masks),
            'distributions': {name: histogram_stats(values) for name, values in self.stats.items()},
            'query_presentation_count_per_seen_query': integer_stats(self.query_presentations.values()),
            'batch_stream_sha256': self.stream.hexdigest(), 'query_id_stream_sha256': self.query_stream.hexdigest(),
            'positive_mask_stream_sha256': self.positive_stream.hexdigest(),
            'allowed_mask_stream_sha256': self.allowed_stream.hexdigest(),
        }

    def private_tables(self):
        context = self.context
        queries = []
        for query in context['queries']:
            original = set(query['positive_ids'])
            known = context['known'][query['id']]
            counts = dict(self.per_query[query['id']])
            presentations = counts.get('presentations', 0)
            queries.append({'id': query['id'], 'original_positive_count': len(original), 'known_positive_count': len(known),
                            'wording_augmented_count': len(known - original),
                            'full_population_legal_assumed_negative_count': int(context['negatives_for'](query).sum()),
                            **counts, 'mean_effective_assumed_negatives':
                            counts.get('effective_assumed_negative_presentations', 0) / presentations if presentations else None})
        documents = []
        for identifier in context['pool']:
            row = context['train'].by_id[identifier]
            documents.append({'id': identifier, 'group': row['group'], 'tokens': row['tokens'], 'leaves': len(row['leaves']),
                              'has_original_training_positive_label': identifier in self.original_documents,
                              'candidate_presentations': self.document_presentations[identifier],
                              'known_positive_query_pair_presentations': self.positive_document_presentations[identifier],
                              'legal_assumed_negative_query_pair_presentations': self.negative_document_presentations[identifier],
                              'nonpositive_union_fill_presentations': self.fill_document_presentations[identifier],
                              'uniform_random_fill_presentations': self.uniform_document_presentations[identifier],
                              'minimum_negative_cover_presentations': self.cover_document_presentations[identifier]})
        return {'queries': queries, 'documents': documents}


def lr_at(cfg, step):
    if step < cfg['warmup']:
        return cfg['lr'] * (step + 1) / max(1, cfg['warmup'])
    progress = (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])
    return cfg['lr'] * (.1 + .9 * (1 + np.cos(np.pi * min(1, progress))) / 2)


def prepare():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run with explicitly empty CUDA_VISIBLE_DEVICES')
    if any(path.exists() for path in (CONFIG_DIR, PRIVATE, PLAN)):
        raise FileExistsError('Legal negative-pool preparation is immutable; existing outputs are not overwritten')
    started = time.perf_counter()
    torch.set_num_threads(1)
    load, draw, interface = cpu_native_functions()
    baselines, baseline_bindings = {}, {}
    for arm in BASELINE_ARMS:
        config_path = BASE / 'local/campaign_configs/legal_gte_cpu_v1' / f'{arm}.json'
        config = json.loads(config_path.read_text())
        run_dir = BASE / 'local/runs' / config['run_id']
        resolved = json.loads((run_dir / 'resolved.json').read_text())
        result = json.loads((run_dir / 'result.json').read_text())
        if trainer.DEFAULTS | config != resolved['config'] or result['step'] != 2000:
            raise ValueError('Expected complete actual first2k within unchanged10k baseline configuration')
        if resolved['source_sha256'] != digest(Path(trainer.__file__)):
            raise ValueError('Original trainer changed since actual legal runs')
        current = {name: digest(Path(importlib.import_module(name).__file__)) for name in resolved['consumed_sources']}
        if current != resolved['consumed_sources']:
            raise ValueError('An original consumed implementation changed')
        baselines[arm] = resolved
        baseline_bindings[arm] = {'run_id': config['run_id'], 'config': binding(config_path),
                                 **{name: binding(run_dir / f'{name}.json') for name in ('resolved', 'result', 'selection')},
                                 'learning': binding(run_dir / 'learning.jsonl'),
                                 'initial_checkpoint': binding(run_dir / 'initial.pt'),
                                 'latest_checkpoint': binding(run_dir / 'latest.pt'),
                                 'recoverability': 'Existing run and all selection generations retained unchanged; no checkpoint overwritten.'}
    baseline = baselines[ARMS[0]]
    data_keys = ('feature_manifests', 'query_tables', 'metadata_tables', 'population_reservation_sha256',
                 'training_documents', 'excluded_subset_query_ids', 'eligible_query_counts_by_source',
                 'eligible_document_counts_by_source', 'known_positive_policy')
    if any(any(resolved[key] != baseline[key] for key in data_keys) for resolved in baselines.values()):
        raise ValueError('Actual legal architectures differ in population/provenance/policy')
    configs = {arm: baselines[arm]['config'] | {'candidate_count': 512,
                'run_id': f'legal_negative_pool_v1_{arm}_s17_10k'} for arm in ARMS}
    old = load(baseline['config'])
    contexts = [load(configs[arm]) for arm in ARMS]
    for context in [old, *contexts]:
        if (context['queries'] != old['queries'] or context['pool'] != old['pool']
                or context['known'] != old['known'] or context['excluded_queries']):
            raise ValueError('New larger-pool controls changed eligible supervision')
        if context['pool'] != baseline['training_documents']:
            raise ValueError('Reconstructed pool differs from actual resolved baseline')
        for key, store in context['stores'].items():
            if not store.manifest.get('complete') or store.manifest['identity'].get('limit') != 0:
                raise ValueError('Only complete authenticated existing caches are permitted')
            if digest(Path(context['cfg'][key]) / 'manifest.json') != baseline['feature_manifests'][key]:
                raise ValueError('Feature lineage changed since actual legal run')
        for category in ('query_tables', 'metadata_tables'):
            if any(digest(Path(context['cfg'][key])) != expected for key, expected in baseline[category].items()):
                raise ValueError('Text/qrels/metadata changed since actual legal run')
        if digest(Path(context['cfg']['population_reservation'])) != baseline['population_reservation_sha256']:
            raise ValueError('Prospective legal reservation changed')
    if (len(old['queries']), len(old['pool']), len(old['dev_queries']), len(old['dev'].rows)) != (9325, 10234, 1960, 15729):
        raise ValueError('Legal fitting or native selection population incomplete')
    negative_cache = {}
    ever_legal = np.zeros(len(old['pool']), dtype=bool)
    for query in old['queries']:
        mask = old['negatives_for'](query)
        if any(not np.array_equal(mask, context['negatives_for'](query)) for context in contexts):
            raise ValueError('Architecture/full legal-negative pools differ')
        ever_legal |= mask
        mask.setflags(write=False)
        negative_cache[query['id']] = mask
    for context in [old, *contexts]:
        context['negatives_for'] = lambda query: negative_cache[query['id']]
    eligible = population(old)
    originals = {identifier for query in old['queries'] for identifier in query['positive_ids']}
    candidate_only = old['pool_set'] - originals
    if (eligible['original_positive_edges'], len(originals), len(candidate_only),
            eligible['known_positive_edges_after_existing_wording_union']) != (83532, 5913, 4321, 85810):
        raise ValueError('Original versus wording-augmented legal accounting changed')
    eligible |= {'unique_candidate_only_documents_without_original_training_positive_labels': len(candidate_only),
                 'wording_augmented_edges_added': 85810 - 83532,
                 'candidate_only_documents_legal_for_at_least_one_training_query':
                 sum(bool(ever_legal[old['pool_positions'][identifier]]) for identifier in candidate_only)}
    native_cover = draw.__globals__['_minimum_negative_cover']
    trace = []

    def tracked_cover(*args, **kwargs):
        value = native_cover(*args, **kwargs)
        trace.append(list(value))
        return value

    draw.__globals__['_minimum_negative_cover'] = tracked_cover

    def one_draw(context, rng):
        trace.clear()
        value = draw(**{key: context[key] for key in DRAW_KEYS}, rng=rng)
        if len(trace) != 1:
            raise ValueError('Original sampler did not call exactly one native cover operation')
        return value, trace[0]

    old_exposure = Exposure(old, originals)
    new_exposure = Exposure(contexts[0], originals)
    old_endpoints, new_endpoints = [], []
    rng_old = np.random.default_rng(17)
    rngs = [np.random.default_rng(17), np.random.default_rng(17)]
    first_query_divergence = None
    same_ordered_batches = 0
    same_query_slots = 0
    query_set_overlap = Counter()
    PRIVATE.mkdir(parents=True, exist_ok=False)
    old_raw, new_raw = PRIVATE / 'actual128_replay_accounting.jsonl', PRIVATE / 'actual512_sampler_draws.jsonl'
    new_second_stream = hashlib.sha256()
    with ExitStack() as stack:
        handles = [stack.enter_context(Path(baseline_bindings[arm]['learning']['path']).open()) for arm in BASELINE_ARMS]
        old_output = stack.enter_context(old_raw.open('w'))
        new_output = stack.enter_context(new_raw.open('w'))
        for step in range(1, 2001):
            records = [json.loads(handle.readline()) for handle in handles]
            row = records[0]
            if row['step'] != step or any(any(record[key] != row[key] for key in RECORD_KEYS) for record in records):
                raise ValueError('Actual four-way query/document/pool/mask-accounting/LR records differ')
            if not np.isclose(row['next_update_lr'], lr_at(old['cfg'], step), rtol=1e-14, atol=0):
                raise ValueError('Actual learning-rate record differs from fixed10k/warm500 schedule')
            actual, cover = one_draw(old, rng_old)
            selected, identifiers, positive, allowed = actual
            if [query['id'] for query in selected] != row['query_ids'] or identifiers != row['document_ids']:
                raise ValueError('Exact original sampler replay differs from actual legal128 records')
            logged_positive, logged_allowed = masks_for_logged_pool(old, selected, row['document_ids'])
            if not np.array_equal(positive, logged_positive) or not np.array_equal(allowed, logged_allowed):
                raise ValueError('Independent logged-pool masks differ from original sampler')
            accounted = old_exposure.add(step, *actual, cover)
            if (len(identifiers) != row['candidate_count']
                    or accounted['effective_assumed_negatives_per_query'] != row['effective_assumed_negatives_per_query']
                    or float(np.mean(accounted['effective_assumed_negatives_per_query'])) != row['effective_assumed_negatives']
                    or accounted['document_token_presentations'] != row['document_token_presentations']
                    or accounted['leaf_presentations'] != row['leaf_presentations']):
                raise ValueError('Actual candidate/mask/token/leaf record cannot be reproduced')
            old_output.write(canonical(accounted).decode() + '\n')
            if rngs[0].bit_generator.state != rngs[1].bit_generator.state:
                raise ValueError('New architecture RNGs differ before draw')
            draws = [one_draw(context, rng) for context, rng in zip(contexts, rngs, strict=True)]
            (a, a_cover), (b, b_cover) = draws
            if ([query['id'] for query in a[0]] != [query['id'] for query in b[0]] or a[1] != b[1]
                    or not np.array_equal(a[2], b[2]) or not np.array_equal(a[3], b[3])
                    or a_cover != b_cover or rngs[0].bit_generator.state != rngs[1].bit_generator.state):
                raise ValueError('New512 architecture query/document/mask/coverage/RNG sequences differ')
            added = new_exposure.add(step, *a, a_cover)
            new_output.write(canonical(added).decode() + '\n')
            new_second_stream.update(canonical({'step': step, 'query_ids': [query['id'] for query in b[0]],
                                              'document_ids': b[1],
                                              'effective_assumed_negatives_per_query': (b[3] & ~b[2]).sum(1).tolist()}) + b'\n')
            new_queries = added['query_ids']
            equal = new_queries == row['query_ids']
            same_ordered_batches += int(equal)
            same_query_slots += sum(left == right for left, right in zip(new_queries, row['query_ids'], strict=True))
            query_set_overlap[len(set(new_queries) & set(row['query_ids']))] += 1
            if not equal and first_query_divergence is None:
                first_query_divergence = step
            if step in ENDPOINTS:
                old_endpoints.append(old_exposure.snapshot(step))
                new_endpoints.append(new_exposure.snapshot(step))
        if any(handle.readline() for handle in handles):
            raise ValueError('Actual legal baseline records extend past assigned first2k')
    old_summary, new_summary = old_endpoints[-1], new_endpoints[-1]
    if new_second_stream.hexdigest() != new_summary['batch_stream_sha256']:
        raise ValueError('Independently executed second512 stream hash differs')
    if first_query_divergence is None:
        raise ValueError('Expected pool-target RNG intervention did not change the observed query stream')
    result_keys = ('unique_documents', 'unique_queries', 'unique_positive_edges', 'unique_content_groups',
                   'unique_source_tokens', 'unique_leaf_vectors')
    expected_result = old_summary | {'unique_positive_edges': old_summary['unique_known_positive_edges']}
    for arm in BASELINE_ARMS:
        result = json.loads(Path(baseline_bindings[arm]['result']['path']).read_text())
        if any(result[key] != expected_result[key] for key in result_keys):
            raise ValueError('Actual run result exposure totals differ from all-record replay')
        if result['logged_attempted_paper_presentations'] != old_summary['document_presentations']:
            raise ValueError('Actual attempted document presentations differ from complete records')
    old_table, new_table = PRIVATE / 'actual128_query_document_exposure.json', PRIVATE / 'actual512_query_document_exposure.json'
    save_json(old_table, old_exposure.private_tables())
    save_json(new_table, new_exposure.private_tables())
    CONFIG_DIR.mkdir(parents=True, exist_ok=False)
    config_bindings = {}
    environment = 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 PYTHONPATH=src:studies/phase2'
    for arm in ARMS:
        path = CONFIG_DIR / f'{arm}.json'
        save_json(path, configs[arm])
        changed = {key: {'old': baselines[arm]['config'][key], 'new': configs[arm][key]}
                   for key in configs[arm] if configs[arm][key] != baselines[arm]['config'][key]}
        if set(changed) != {'run_id', 'candidate_count'}:
            raise ValueError('New control changed more than candidate target and run identity')
        base_command = f'{environment} .venv/bin/python studies/phase2/train_native.py --config {path}'
        config_bindings[arm] = binding(path) | {'changed_fields_only': changed,
                                               'full_schedule_command_parent_scheduling_only': base_command,
                                               'first2k_pause_command_parent_scheduling_only': base_command + ' --stop-after 2000',
                                               'continuation_command_parent_scheduling_only': base_command + ' --resume'}
    ratios = {}
    for key in ('document_presentations', 'document_token_presentations', 'leaf_presentations',
                'unique_documents', 'unique_source_tokens', 'unique_leaf_vectors'):
        ratios[key] = {'old128': old_summary[key], 'new512': new_summary[key],
                       'new_over_old': new_summary[key] / old_summary[key]}
    comparisons = {
        'observed_2000_draw_exposure_comparison': ratios,
        'mean_effective_assumed_negatives': {
            'old128': old_summary['distributions']['effective_assumed_negatives']['mean'],
            'new512': new_summary['distributions']['effective_assumed_negatives']['mean']},
        'unique_candidate_only_documents': {'old128': old_summary['unique_candidate_only_documents'],
                                             'new512': new_summary['unique_candidate_only_documents']},
        'first_different_ordered_query_batch_step': first_query_divergence,
        'same_ordered_query_batches_of_2000': same_ordered_batches,
        'same_query_ID_slots_of_64000': same_query_slots,
        'same_step_query_set_overlap': histogram_stats(query_set_overlap),
        'per_query_presentation_count_absolute_difference_total': sum(abs(old_exposure.query_presentations[query['id']]
            - new_exposure.query_presentations[query['id']]) for query in old['queries']),
        'query_streams_equal': False,
        'inference': 'The larger target changes random-fill RNG consumption, hence subsequent query-ID draws. Equal eligible supervision/distribution and64000 query presentations, not an exact-ID ablation against128.'}
    evidence = {
        'schema': 1, 'role': 'actual_CPU_only_data_and_original_AST_sampler_information_dose_no_model_training_or_scoring',
        'implementation': binding(Path(__file__)), 'reused_analysis_helper': binding(BASE / 'prepare_source_controls.py'),
        'native_interface': interface, 'actual_population': eligible,
        'native_selection': {'queries': 1960, 'candidates': 15729, 'scored': False},
        'baseline_actual_records': {'conditions': list(BASELINE_ARMS), 'records_per_condition': 2000,
            'total_actual_records_compared': 8000, 'all_records_step_query_document_order_pool_counts_negative_counts_tokens_leaves_LR_equal': True,
            'all_2000_original_AST_replay_query_document_sequences_exact': True,
            'positive_allowed_and_full_population_negative_masks_reconstructed_and_equal': True,
            'all_four_result_exposure_totals_match': True, 'all_source_self_temporal_family_guards_executed': True},
        'new512_actual_draws': {'conditions': list(ARMS), 'draws_per_condition': 2000, 'total_executed_new_draws': 4000,
            'query_document_ID_order_positive_allowed_masks_coverage_and_RNG_transitions_exact_between_architectures': True,
            'all_retained_query_full_legal_negative_pools_equal': True,
            'per_architecture_batch_stream_sha256': {ARMS[0]: new_summary['batch_stream_sha256'], ARMS[1]: new_second_stream.hexdigest()},
            'final_sampler_state': rngs[0].bit_generator.state},
        'old128_actual_record_endpoints': old_endpoints, 'new512_actual_sampler_endpoints': new_endpoints,
        'information_dose_and_RNG_comparison': comparisons,
        'private_raw_evidence': {'old128_replay': binding(old_raw), 'new512_draws': binding(new_raw),
            'old128_per_query_and_document': binding(old_table), 'new512_per_query_and_document': binding(new_table)},
        'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'torch_cpu_threads': torch.get_num_threads(),
                    'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'device': 'cpu',
                    'cover_instrumentation': 'Read-only wrapper records the return of the unchanged native _minimum_negative_cover; no RNG calls added.',
                    'cache_reuse': 'Existing authenticated FeatureStore and metadata objects cached read-only; exact full per-query negative masks compared before caching.'},
        'excluded_operations': interface['excluded_operations'], 'elapsed_seconds': time.perf_counter() - started,
        'new_model_training_performed': False, 'new_quality_scores_computed': False, 'final_query_or_outcomes_opened': False,
    }
    evidence_path = PRIVATE / 'sampler_evidence.json'
    save_json(evidence_path, evidence)
    plan = {
        'schema': 1, 'study': 'Phase2 legal negative-pool information-supply intervention',
        'status': 'prepared_with_all_actual_four_way_first2k_records_and_2000_new512_draws_per_architecture_no_new_training_or_scores',
        'hypothesis': 'The old minimum128 target is usually exhausted by the complete batch-positive union. Raising it to512 can expose admitted documents lacking training-positive labels and more legal assumed-negative alternatives; this does not establish their irrelevance or a quality benefit.',
        'scope': 'Exploratory legal corpus-shared fitting, before new larger-pool outcomes; no fresh confirmation or unseen-document induction claim.',
        'implementation': binding(Path(__file__)), 'native_interface': interface,
        'read_only_original_legal_plan': binding(BASE / 'legal_relevance_plan.json'),
        'read_only_actual_legal_first2k_runs': baseline_bindings,
        'resolved_new_configs': config_bindings, 'actual_CPU_sampler_evidence': binding(evidence_path),
        'actual_populations': {'training_queries': 9325, 'fit_documents': 10234, 'original_positive_edges': 83532,
            'original_training_positive_documents': 5913, 'candidate_only_documents_without_training_positive_labels': 4321,
            'known_positive_edges_after_unchanged_wording_union': 85810, 'wording_augmented_edges': 2278,
            'selection_queries': 1960, 'native_selection_candidates': 15729},
        'input_provenance': {'reservation': binding(old['cfg']['population_reservation']),
            'feature_manifests': {key: binding(Path(old['cfg'][key]) / 'manifest.json') for key in old['stores']},
            'query_tables': {key: binding(old['cfg'][key]) for key in ('train_queries', 'dev_queries')},
            'metadata_tables': {key: binding(old['cfg'][key]) for key in ('train_metadata', 'dev_metadata')},
            'consumed_sources': {name: binding(importlib.import_module(name).__file__) for name in baseline['consumed_sources']},
            'new_derived_input_seal_required': False,
            'seal_reason': 'Exact admitted text, qrels, dates, families, feature caches and reservation reused unchanged. Only candidate_count and new run_id differ; no merged/augmented/mined input table is created.'},
        'predeclared_schedules': {
            arm: {'run_id': configs[arm]['run_id'], 'device': 'cpu', 'trainer_threads': 8, 'seed': 17,
                  'fixed_optimizer_updates': 10000, 'query_batch_size': 32, 'candidate_count_target': 512,
                  'all_original_and_existing_wording_union_positives_mandatory': True,
                  'actual_pool_overflow_policy': 'Unmodified NativeTrainer retains every mandatory positive and native negative-cover addition; actual count may exceed512.',
                  'warmup': 500, 'lr': configs[arm]['lr'], 'weight_decay': configs[arm]['weight_decay'],
                  'temperature': configs[arm]['temperature'], 'gradient_clip': configs[arm]['clip'],
                  'lr_schedule': 'Unchanged warmup then cosine decay to0.1 of base LR over fixed10000 steps, including any2k inspection pause.',
                  'document_microbatch': configs[arm]['document_microbatch'], 'eval_microbatch': configs[arm]['eval_microbatch'],
                  'initial_development_step0': 'Descriptive only, not eligible for checkpoint selection.',
                  'eligible_selection_steps': [1, *range(200, 10001, 200)], 'selection_opportunities': 51,
                  'selection_metric': 'query_macro/nDCG@10 over all1960 native selection queries and all15729 candidate documents, with native admissibility before ranking',
                  'selection_rule': 'Unchanged strict improvement(>) selects earliest evaluated checkpoint on ties.',
                  'same_selection_opportunity_as_128': True, 'optional_scheduled_pause': 2000,
                  'pause_interpretation': 'A scheduled2k observation within the full10k schedule, not a completed10k effectiveness result.'}
            for arm in ARMS},
        'unchanged_guards': ['Complete9325 queries,10234 fit documents and all83532 original edges; no subset or truncation.',
            'Source-matched, strict candidate date<query date, self/source-document/explicit exclusions.',
            'Identical normalized wording unions only within source and native admissibility;2278 existing augmented edges unchanged.',
            'Unjudged positive-family siblings masked rather than credited or declared negative.',
            'At least one legal known positive and one legal assumed negative per sampled query.',
            'Reservation, input hashes, query-feature identity, feature roles, encoder, precision and every existing shard authenticated.',
            'No new labels, text, document acquisition, hard negatives, warm starts, trainer changes, seal changes, GPU or final outcomes.'],
        'observed_first2k_information_dose': {'old128': old_summary, 'new512': new_summary, 'comparison': comparisons},
        'predeclared_comparisons': [
            'New512 pooledB versus its preserved128 pooledB, and new512 flatattentionB versus its preserved128 flatattentionB, at the common declared update/selection opportunities; exploratory information-supply interventions, not exact-ID causal ablations.',
            'New512 pooledB versus new512 flatattentionB: first2000 actual query/document/mask/RNG streams proved identical; both retain their original architecture microbatch settings.',
            'Later full10k outcomes must be labeled as full10k only after completion; compare with preserved128 lineage at its actual attained endpoint, never treat a128 first2k pause as a completed10k control.'],
        'intervention_confounds': [
            'Changing candidate target consumes RNG differently through random fill; the observed128/512 query streams diverge. Same eligible supervision/distribution and total query exposure count, NOT exact query-ID stream or identical edge-presentation counts.',
            'Larger pools change denominator composition, effective negatives, total document/token/leaf work and generally wall time; equal updates is not equal total compute.',
            'Mandatory positive union sizes can exceed either nominal target; report actual pool-size histograms rather than assuming128 or512.',
            'Documents without original training-positive labels are unjudged/candidate-only, not verified irrelevant; additional assumed negatives may include unlabeled relevant documents.',
            'Selection is development-exposed and corpus-shared; native temporal masks do not create unseen-document induction or a new confirmation reserve.'],
        'later_matched_total_compute_caveat': {
            'predeclared': 'Any later matched-total-compute contrast is additional to these fixed10k equal-update schedules, not silently substituted for them.',
            'required_accounting': ['actual document presentations', 'actual source-token presentations', 'actual leaf presentations', 'architecture-dependent work/length shapes', 'measured CPU training/evaluation time with concurrency disclosed'],
            'interpretation': 'Use logged cumulative resource work and measured compute to declare any matched-compute endpoint before opening its comparative outcomes. Token/leaf exposure ratios below are information/work proxies, not measured FLOPs or equal-time endpoints.',
            'no_matched_compute_effectiveness_claim_now': True},
        'parent_launch_recommendation': 'Launch the two ready CPU8 configs under parent resource scheduling, with CUDA hidden, as a larger legal information dose within the unchanged10k/warm500 schedule. A common scheduled2k pause is available. Interpret quality only after actual training; the sampler evidence establishes added exposure, not a quality gain.',
        'preservation': 'Every old model, run directory, generation, input, reservation, original plan and producer remains untouched and recoverable.',
        'new_model_training_performed': False, 'new_quality_scores_computed': False, 'final_query_or_outcomes_opened': False,
        'reproduction_command': 'CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:studies/phase2 .venv/bin/python studies/phase2/prepare_legal_negative_pool.py',
        'reproduction_output_policy': 'One-shot immutable preparation. Reproduction requires a separate fresh output location or preserving/removing only these preparation artifacts by an explicit owner decision; never overwrite original runs.',
    }
    save_json(PLAN, plan)
    print(json.dumps({'plan': binding(PLAN), 'evidence': binding(evidence_path), 'configs': config_bindings,
                      'old128_unique_documents': old_summary['unique_documents'],
                      'new512_unique_documents': new_summary['unique_documents'],
                      'old128_candidate_only_documents': old_summary['unique_candidate_only_documents'],
                      'new512_candidate_only_documents': new_summary['unique_candidate_only_documents'],
                      'first_different_query_batch': first_query_divergence,
                      'comparison': comparisons, 'elapsed_seconds': time.perf_counter() - started}, sort_keys=True))


if __name__ == '__main__':
    prepare()
