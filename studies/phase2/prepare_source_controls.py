"""Prepare authenticated MLDR-only controls and CPU-only native sampler evidence.

No model, encoder, optimizer, scoring, or training is instantiated. The input
preparation and pool draw are compiled from the bound NativeTrainer AST, not a
second sampler implementation. Existing source plans/runs are read-only.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
from functools import cache
import hashlib
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from encoding import BASE, digest, save_json
import train_native as trainer


OUTPUT = BASE / 'local/campaign_configs/source_controls_v1'
PLAN = BASE / 'source_control_plan.json'
STAGE = BASE / 'expanded_retrieval_stage1.json'
ARMS = ('weighted_B', 'flat_attention_B')
ENDPOINTS = tuple(range(200, 2001, 200))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def value_digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def binding(path):
    return {'path': str(path), 'sha256': digest(Path(path))}


def assigned(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name
                                              for target in node.targets)


def cpu_native_functions():
    """Extract unchanged data-loading guards and exact pool draw from run()."""
    source = Path(trainer.__file__)
    tree = ast.parse(source.read_text())
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    begin = next(i for i, node in enumerate(run.body) if assigned(node, 'stores'))
    end = next(i for i, node in enumerate(run.body) if assigned(node, 'model'))
    if not assigned(run.body[0], 'cfg') or end <= begin:
        raise ValueError('NativeTrainer authenticated preparation interface changed')
    preparation = [deepcopy(run.body[0]), *deepcopy(run.body[begin:end])]
    preparation.append(ast.Return(value=ast.Call(func=ast.Name(id='locals', ctx=ast.Load()), args=[], keywords=[])))
    load = ast.FunctionDef(name='load_native_inputs', args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg='config')], kwonlyargs=[], kw_defaults=[], defaults=[]),
        body=preparation, decorator_list=[])
    loop = next(node for node in run.body if isinstance(node, ast.For)
                and isinstance(node.target, ast.Name) and node.target.id == 'step')
    first = next(i for i, node in enumerate(loop.body) if assigned(node, 'selected'))
    last = next(i for i, node in enumerate(loop.body)
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'zero_grad')
    draw_body = deepcopy(loop.body[first:last])
    draw_body.append(ast.Return(value=ast.Tuple(elts=[ast.Name(id=name, ctx=ast.Load())
                                                      for name in ('selected', 'identifiers', 'positive', 'allowed')],
                                               ctx=ast.Load())))
    names = ('cfg', 'queries', 'rng', 'probabilities', 'negatives_for', 'pool_set',
             'pool_positions', 'known', 'pool', 'train_catalog', 'train')
    draw = ast.FunctionDef(name='draw_native_pool', args=ast.arguments(
        posonlyargs=[], args=[ast.arg(arg=name) for name in names],
        kwonlyargs=[], kw_defaults=[], defaults=[]), body=draw_body, decorator_list=[])
    namespace = vars(trainer).copy()
    # The exact FeatureStore loader authenticates every shard once. Reuse only
    # immutable stores/catalogs across configurations with identical input paths.
    namespace['FeatureStore'] = cache(trainer.FeatureStore)
    namespace['metadata'] = cache(trainer.metadata)
    module = ast.fix_missing_locations(ast.Module(body=[load, draw], type_ignores=[]))
    exec(compile(module, str(source) + ':cpu_data_only', 'exec'), namespace)
    return namespace['load_native_inputs'], namespace['draw_native_pool'], {
        'trainer': binding(source),
        'preparation_ast_sha256': hashlib.sha256(ast.dump(ast.Module(body=preparation[:-1], type_ignores=[])).encode()).hexdigest(),
        'pool_draw_ast_sha256': hashlib.sha256(ast.dump(ast.Module(body=draw_body[:-1], type_ignores=[])).encode()).hexdigest(),
        'preparation_original_lines': [run.body[begin].lineno, run.body[end - 1].end_lineno],
        'pool_draw_original_lines': [loop.body[first].lineno, loop.body[last - 1].end_lineno],
        'excluded_operations': ['CUDA initialization', 'NativeRetriever construction', 'encoder construction',
                                'forward passes', 'optimizer construction', 'loss/backward',
                                'development scoring', 'checkpoint loading/writing'],
    }


def integer_stats(values):
    counts = Counter(int(value) for value in values)
    return histogram_stats(counts)


def histogram_stats(counts):
    total = sum(counts.values())
    if not total:
        return {'presentations': 0}
    expanded = np.repeat(list(counts), list(counts.values()))
    return {'presentations': total, 'total': sum(value * count for value, count in counts.items()),
            'mean': float(np.average(expanded)), 'minimum': min(counts), 'maximum': max(counts),
            'q05_q50_q95': np.quantile(expanded, [.05, .5, .95]).tolist(),
            'histogram': {str(value): count for value, count in sorted(counts.items())}}


class Presentations:
    def __init__(self, context):
        self.context = context
        self.query_presentations = Counter()
        self.document_presentations = Counter()
        self.tokens = Counter()
        self.leaves = Counter()
        self.queries = defaultdict(set)
        self.documents = defaultdict(set)
        self.negative_counts = defaultdict(Counter)
        self.same_source_counts = defaultdict(Counter)
        self.cross_source_counts = defaultdict(Counter)
        self.family_masks = Counter()
        self.original_positive_edges = Counter()
        self.known_positive_edges = Counter()
        self.pool_sizes = Counter()
        self.stream = hashlib.sha256()

    def add(self, step, selected, identifiers, positive, allowed):
        context = self.context
        catalog = context['train_catalog']
        self.pool_sizes[len(identifiers)] += 1
        document_sources = Counter(catalog[identifier]['source'] for identifier in identifiers)
        for identifier in identifiers:
            row = context['train'].by_id[identifier]
            source = row['source']
            self.document_presentations[source] += 1
            self.documents[source].add(identifier)
            self.tokens[source] += row['tokens']
            self.leaves[source] += len(row['leaves'])
        effective = (allowed & ~positive).sum(1).tolist()
        for index, query in enumerate(selected):
            source = query['source']
            if not set(query['positive_ids']) <= set(identifiers):
                raise ValueError('A sampled query lost an original positive')
            positions = {identifier: i for i, identifier in enumerate(identifiers)}
            if not all(positive[index, positions[identifier]] and allowed[index, positions[identifier]]
                       for identifier in query['positive_ids']):
                raise ValueError('An original sampled positive became inadmissible')
            raw = trainer.admissibility(query, identifiers, catalog)
            if (allowed[index] & ~raw).any() or effective[index] < 1:
                raise ValueError('Illegal candidate or missing effective assumed negative')
            self.query_presentations[source] += 1
            self.queries[source].add(query['id'])
            self.negative_counts[source][effective[index]] += 1
            self.same_source_counts[source][document_sources[source]] += 1
            self.cross_source_counts[source][len(identifiers) - document_sources[source]] += 1
            self.family_masks[source] += int((raw & ~allowed[index]).sum())
            self.original_positive_edges[source] += len(query['positive_ids'])
            self.known_positive_edges[source] += int((positive[index] & allowed[index]).sum())
        stream_row = {'step': step, 'query_ids': [query['id'] for query in selected],
                      'document_ids': identifiers, 'effective_assumed_negatives_per_query': effective}
        self.stream.update(canonical(stream_row) + b'\n')

    def snapshot(self, step):
        sources = sorted(set(self.query_presentations) | set(self.document_presentations))
        return {'optimizer_updates': step, 'total_query_presentations': sum(self.query_presentations.values()),
                'candidate_count_histogram': dict(sorted(self.pool_sizes.items())),
                'batch_stream_sha256': self.stream.hexdigest(),
                'by_source': {source: {
                    'query_presentations': self.query_presentations[source],
                    'unique_queries': len(self.queries[source]),
                    'document_presentations': self.document_presentations[source],
                    'unique_documents': len(self.documents[source]),
                    'document_token_presentations': self.tokens[source],
                    'leaf_presentations': self.leaves[source],
                    'original_positive_edge_presentations': self.original_positive_edges[source],
                    'known_positive_edge_presentations': self.known_positive_edges[source],
                    'family_sibling_candidate_masks': self.family_masks[source],
                    'effective_assumed_negatives': histogram_stats(self.negative_counts[source]),
                    'same_source_candidates_before_self_family_mask': histogram_stats(self.same_source_counts[source]),
                    'cross_source_candidates_masked': histogram_stats(self.cross_source_counts[source]),
                } for source in sources}}


def masks_for_logged_pool(context, selected, identifiers):
    positive = np.asarray([[identifier in context['known'][query['id']] for identifier in identifiers]
                           for query in selected])
    allowed = np.stack([trainer.admissibility(query, identifiers, context['train_catalog']) for query in selected])
    for index, query in enumerate(selected):
        groups = {context['train'].by_id[identifier]['group'] for identifier in context['known'][query['id']]}
        allowed[index] &= np.asarray([positive[index, j] or context['train'].by_id[identifier]['group'] not in groups
                                      for j, identifier in enumerate(identifiers)])
    return positive, allowed


def population(context):
    queries, pool = context['queries'], context['pool']
    records = []
    for query in queries:
        original = query['positive_ids']
        if not set(original) <= context['pool_set']:
            raise ValueError('Original positives missing after source filtering')
        if not trainer.admissibility(query, original, context['train_catalog']).all():
            raise ValueError('Original positives violate native source/self/date rules')
        negative_count = int(context['negatives_for'](query).sum())
        if negative_count < 1:
            raise ValueError('Retained query has no legal assumed-negative document')
        records.append({'id': query['id'], 'positive_ids': original,
                        'known_positive_ids': sorted(context['known'][query['id']]),
                        'legal_assumed_negative_count': negative_count})
    return {'query_count': len(queries), 'document_count': len(pool),
            'query_counts_by_source': dict(context['query_counts']),
            'document_counts_by_source': dict(Counter(context['train'].by_id[identifier]['source'] for identifier in pool)),
            'original_positive_edges': sum(len(query['positive_ids']) for query in queries),
            'unique_original_positive_documents': len({identifier for query in queries for identifier in query['positive_ids']}),
            'known_positive_edges_after_existing_wording_union': sum(len(context['known'][query['id']]) for query in queries),
            'original_positive_count_per_query': integer_stats(len(query['positive_ids']) for query in queries),
            'legal_assumed_negative_count_per_query': integer_stats(row['legal_assumed_negative_count'] for row in records),
            'missing_original_positive_ids': 0, 'inadmissible_original_positive_ids': 0,
            'excluded_subset_query_ids': context['excluded_queries'],
            'ordered_document_ids_sha256': value_digest(pool),
            'ordered_query_ids_sha256': value_digest([query['id'] for query in queries]),
            'original_positive_and_legal_negative_audit_sha256': value_digest(records)}


def prepare():
    if OUTPUT.exists() or PLAN.exists():
        raise FileExistsError('Source control preparation is immutable; existing outputs are not overwritten')
    started = time.perf_counter()
    started_unix_seconds = time.time()
    torch.set_num_threads(1)
    load, draw, interface = cpu_native_functions()
    stage = json.loads(STAGE.read_text())
    baseline_configs, baseline_bindings, baselines = {}, {}, {}
    configs = {}
    for arm in ARMS:
        config_path = BASE / 'local/campaign_configs/expanded_gte_v1' / f'{arm}.json'
        config = json.loads(config_path.read_text())
        run_dir = BASE / 'local/runs' / config['run_id']
        resolved_path = run_dir / 'resolved.json'
        resolved = json.loads(resolved_path.read_text())
        if trainer.DEFAULTS | config != resolved['config']:
            raise ValueError('Existing config no longer resolves to its actual baseline run')
        condition = stage['conditions'][arm]
        learning_path = run_dir / 'learning.jsonl'
        if (digest(resolved_path) != condition['resolved']['sha256']
                or digest(learning_path) != condition['learning']['sha256']):
            raise ValueError('Baseline run no longer matches the recorded first2k stage')
        if resolved['source_sha256'] != digest(Path(trainer.__file__)):
            raise ValueError('NativeTrainer changed since the authenticated baseline')
        current_consumed = {name: digest(Path(importlib.import_module(name).__file__))
                            for name in resolved['consumed_sources']}
        if current_consumed != resolved['consumed_sources']:
            raise ValueError('A consumed implementation changed since the authenticated baseline')
        baseline_configs[arm] = resolved['config']
        baseline_bindings[arm] = {'config': binding(config_path), 'resolved': binding(resolved_path),
                                  'learning': binding(learning_path), 'run_id': config['run_id'],
                                  'eligible_query_counts_by_source': resolved['eligible_query_counts_by_source'],
                                  'eligible_document_counts_by_source': resolved['eligible_document_counts_by_source']}
        baselines[arm] = resolved
        configs[arm] = resolved['config'] | {
            'run_id': f'source_controls_v1_mldr_{arm}_s17_10k',
            'train_sources': ['mldr_en'], 'source_query_weights': {'mldr_en': 1.0},
            'training_regime': 'existing_admitted_corpus_shared_fitting_cache_mldr_source_restricted_native_mldr_dev',
        }
    mixed = load(baseline_configs[ARMS[0]])
    contexts = {arm: load(configs[arm]) for arm in ARMS}
    first, second = [contexts[arm] for arm in ARMS]
    for context in [mixed, first, second]:
        for key, store in context['stores'].items():
            if store.manifest['identity'].get('limit') != 0 or not store.manifest.get('complete'):
                raise ValueError('Only complete existing fitting/development caches are allowed')
            if digest(Path(context['cfg'][key]) / 'manifest.json') != baselines[ARMS[0]]['feature_manifests'][key]:
                raise ValueError('Feature lineage no longer matches the baseline')
        for key, expected in baselines[ARMS[0]]['query_tables'].items():
            if digest(Path(context['cfg'][key])) != expected:
                raise ValueError('Query table changed since the baseline')
        for key, expected in baselines[ARMS[0]]['metadata_tables'].items():
            if digest(Path(context['cfg'][key])) != expected:
                raise ValueError('Metadata table changed since the baseline')
        if digest(Path(context['cfg']['population_reservation'])) != baselines[ARMS[0]]['population_reservation_sha256']:
            raise ValueError('Prospective training reservation changed')
    if len(first['dev_queries']) != 200 or len(first['dev'].rows) != 200000:
        raise ValueError('Native development is not the complete 200-query/200k-candidate interface')
    if first['queries'] != second['queries'] or first['pool'] != second['pool'] or first['known'] != second['known']:
        raise ValueError('Source-only controls have unequal query/document/positive pools')
    # Cache exact native legal-negative masks after checking both configurations
    # for every retained query. The sampler never mutates these masks.
    native_negative = first['negatives_for']
    negative_cache = {}
    for query in first['queries']:
        mask = native_negative(query)
        if not np.array_equal(mask, second['negatives_for'](query)):
            raise ValueError('Source-only configurations have unequal legal-negative pools')
        mask.setflags(write=False)
        negative_cache[query['id']] = mask
    for context in [first, second]:
        context['negatives_for'] = lambda query: negative_cache[query['id']]
    source_population = population(first)
    if source_population['excluded_subset_query_ids']:
        raise ValueError('Source restriction unexpectedly excluded retained-source queries')
    mixed_query_by_id = {query['id']: query for query in mixed['queries']}
    original_mldr = [query for query in mixed['queries'] if query['source'] == 'mldr_en']
    if original_mldr != first['queries']:
        raise ValueError('Source restriction narrowed or changed the original retained-source labels')
    mixed_presentations = Presentations(mixed)
    mixed_endpoints = []
    with Path(baseline_bindings[ARMS[0]]['learning']['path']).open() as left, Path(baseline_bindings[ARMS[1]]['learning']['path']).open() as right:
        for step in range(1, 2001):
            rows = [json.loads(handle.readline()) for handle in [left, right]]
            keys = ('step', 'query_ids', 'document_ids', 'candidate_count', 'effective_assumed_negatives_per_query',
                    'document_token_presentations', 'leaf_presentations', 'next_update_lr')
            if any(rows[0][key] != rows[1][key] for key in keys) or rows[0]['step'] != step:
                raise ValueError('Actual mixed-source baseline pool/order/negative/schedule records differ')
            row = rows[0]
            selected = [mixed_query_by_id[identifier] for identifier in row['query_ids']]
            positive, allowed = masks_for_logged_pool(mixed, selected, row['document_ids'])
            counts = (allowed & ~positive).sum(1).tolist()
            if counts != row['effective_assumed_negatives_per_query'] or float(np.mean(counts)) != row['effective_assumed_negatives']:
                raise ValueError('Logged effective negative accounting differs from native admissibility/family masks')
            mixed_presentations.add(step, selected, row['document_ids'], positive, allowed)
            if step in ENDPOINTS:
                mixed_endpoints.append(mixed_presentations.snapshot(step))
        if left.readline() or right.readline():
            raise ValueError('Baseline learning records extend beyond the bound first2k endpoint')
    source_presentations = Presentations(first)
    source_endpoints = []
    rngs = [np.random.default_rng(configs[arm]['seed']) for arm in ARMS]
    for step in range(1, 2001):
        if rngs[0].bit_generator.state != rngs[1].bit_generator.state:
            raise ValueError('Source-only sampler RNG states differ before drawing')
        draws = [draw(**{key: context[key] for key in (
            'cfg', 'queries', 'probabilities', 'negatives_for', 'pool_set', 'pool_positions',
            'known', 'pool', 'train_catalog', 'train')}, rng=rng)
            for context, rng in zip([first, second], rngs, strict=True)]
        a, b = draws
        if ([query['id'] for query in a[0]] != [query['id'] for query in b[0]] or a[1] != b[1]
                or not np.array_equal(a[2], b[2]) or not np.array_equal(a[3], b[3])
                or rngs[0].bit_generator.state != rngs[1].bit_generator.state):
            raise ValueError('Source-only controls drew unequal pools/masks/RNG transitions')
        source_presentations.add(step, *a)
        if step in ENDPOINTS:
            source_endpoints.append(source_presentations.snapshot(step))
    comparisons = []
    for mixed_endpoint, source_endpoint in zip(mixed_endpoints, source_endpoints, strict=True):
        mldr_mixed = mixed_endpoint['by_source']['mldr_en']
        mldr_source = source_endpoint['by_source']['mldr_en']
        comparisons.append({
            'optimizer_updates': mixed_endpoint['optimizer_updates'],
            'mixed_mldr_query_presentations': mldr_mixed['query_presentations'],
            'source_only_mldr_query_presentations': mldr_source['query_presentations'],
            'source_only_to_mixed_mldr_query_exposure_ratio': mldr_source['query_presentations'] / mldr_mixed['query_presentations'],
            'mixed_mldr_presentations_divided_by_source_only_batch_size_not_a_matched_run': mldr_mixed['query_presentations'] / 32,
            'mixed_mldr_effective_assumed_negatives_mean': mldr_mixed['effective_assumed_negatives']['mean'],
            'source_only_mldr_effective_assumed_negatives_mean': mldr_source['effective_assumed_negatives']['mean'],
        })
    OUTPUT.mkdir(parents=True, exist_ok=False)
    config_bindings = {}
    for arm in ARMS:
        path = OUTPUT / f'{arm}.json'
        save_json(path, configs[arm])
        changed = {key: {'mixed': baseline_configs[arm][key], 'source_only': configs[arm][key]}
                   for key in configs[arm] if configs[arm][key] != baseline_configs[arm][key]}
        config_bindings[arm] = binding(path) | {'changed_fields_only': changed,
            'command': f'PYTHONPATH=src:studies/phase2 .venv/bin/python studies/phase2/train_native.py --config {path} --stop-after 2000'}
    evidence = {'schema': 1, 'role': 'CPU_only_data_loading_and_native_sampler_analysis_no_training_or_scoring',
                'implementation': binding(Path(__file__)), 'native_interface': interface,
                'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'cpu_threads': 1},
                'cache_reuse': 'Exact authenticated FeatureStore and metadata loads reused read-only; exhaustive equality checked before caching native per-query legal-negative masks.',
                'native_development': {'queries': len(first['dev_queries']), 'documents': len(first['dev'].rows),
                                       'scored': False, 'query_text_exported': False},
                'source_only_population': source_population,
                'mixed_source_actual_record_endpoints': mixed_endpoints,
                'source_only_actual_sampler_endpoints': source_endpoints,
                'matched_total_update_exposure_comparisons': comparisons,
                'pool_equality': {'configurations': list(ARMS), 'actual_cpu_draws_per_configuration': 2000,
                                  'same_rng_state_before_each_draw': True, 'query_ids_and_order_equal': True,
                                  'document_ids_and_order_equal': True, 'positive_and_allowed_masks_equal': True,
                                  'same_rng_state_after_each_draw': True,
                                  'complete_legal_negative_pools_equal_for_every_retained_query': True,
                                  'final_sampler_state': rngs[0].bit_generator.state},
                'mixed_baseline_equality': {'actual_records_per_architecture': 2000,
                                            'query_document_ID_order_negative_counts_and_LR_equal': True,
                                            'negative_counts_independently_recomputed': True},
                'timing': {'started_unix_seconds': started_unix_seconds,
                           'finished_unix_seconds': time.time(),
                           'concurrent_jobs': 'Main GPU work and CPU pretraining/overlap work active; no isolated hardware throughput claim.'},
                'elapsed_seconds': time.perf_counter() - started}
    evidence_path = OUTPUT / 'sampler_evidence.json'
    save_json(evidence_path, evidence)
    cfg = configs[ARMS[0]]
    plan = {
        'schema': 1, 'study': 'Phase2 MLDR-only source-restriction controls',
        'status': 'prepared_with_actual_CPU_loading_and_2000_draws_per_control_no_control_training_or_scores',
        'scope': 'Exploratory before any source-only training outcome; not a fresh confirmation design or causal decomposition.',
        'immutable_baseline_commit': 'eadfbef19812c04ba6dcf662de7f9d192f61a123',
        'implementation': binding(Path(__file__)), 'native_interface': interface,
        'baseline_stage': binding(STAGE), 'mixed_source_baselines': baseline_bindings,
        'resolved_source_only_configs': config_bindings, 'cpu_evidence': binding(evidence_path),
        'input_provenance': {
            'reservation': binding(cfg['population_reservation']),
            'feature_manifests': {key: binding(Path(cfg[key]) / 'manifest.json') for key in first['stores']},
            'query_tables': {key: binding(cfg[key]) for key in ('train_queries', 'dev_queries')},
            'metadata_tables': {key: binding(cfg[key]) for key in ('train_metadata', 'dev_metadata')},
            'consumed_sources': {name: binding(importlib.import_module(name).__file__)
                                 for name in baselines[ARMS[0]]['consumed_sources']},
            'guards': ['Exact NativeTrainer reservation/input/query-feature hashes and role/encoder/precision guards executed.',
                       'Every FeatureStore shard hash/identity and complete row count authenticated by the existing loader.',
                       'Original input files and labels unchanged; no subset query file or new corpus admitted.',
                       'MLDR filtering uses existing train_sources and source_query_weights before subset eligibility.',
                       'All 9937 original MLDR queries and every original positive retained; every full legal-negative pool checked.',
                       'No document limit, document-ID subset, warm start, mined negatives, new text, or changed labels.'],
        },
        'actual_populations': {
            'complete_shared_training_feature_documents': len(first['train'].rows),
            'complete_shared_training_feature_queries': len(first['train_q'].rows),
            'original_mixed_query_counts_by_source': dict(mixed['query_counts']),
            'original_mixed_document_counts_by_source': dict(Counter(mixed['train'].by_id[identifier]['source'] for identifier in mixed['pool'])),
            'source_only': source_population,
            'native_development_queries': 200, 'native_development_candidates': 200000,
        },
        'schedule_and_selection': {
            'seed': 17, 'fixed_optimizer_updates': 10000, 'batch_size': 32, 'candidate_count_target': 128,
            'all_original_and_wording_union_positives_mandatory': True,
            'positive_overflow_policy': 'NativeTrainer retains all mandatory positives/provided negatives even above candidate_count; actual counts recorded.',
            'lr': cfg['lr'], 'weight_decay': cfg['weight_decay'], 'warmup': 500,
            'lr_schedule': 'Unchanged NativeTrainer warmup then cosine decay to 0.1 of base LR across the fixed10000 schedule.',
            'temperature': cfg['temperature'], 'gradient_clip': cfg['clip'],
            'query_projection': True, 'document_projection': True, 'head_hidden': cfg['head_hidden'],
            'initial_development_step0': 'Descriptive only; existing trainer does not select initial.pt.',
            'eligible_selection_steps': [1, *range(200, 10001, 200)],
            'selection_metric': 'query_macro/nDCG@10 over all200 native development queries and all200000 native candidates',
            'selection_rule': 'Existing strict improvement (>) keeps earliest evaluated step on ties; no source-only-specific selection grid.',
            'execution_endpoints': [2000, 10000],
            'pause_rule': 'Scheduled2k inspection within unchanged10k schedule; no claimed10k outcome from a2k pause.',
            'continuation_command': 'Use the corresponding unchanged --config with --resume and no --stop-after to complete10000; only after parent serial GPU scheduling.',
        },
        'predeclared_comparisons': [
            {'contrast': 'MLDR-only weightedB versus existing mixed-source weightedB',
             'informative_endpoints': [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 10000],
             'metrics': ['native development query-macro nDCG@10', 'RR@100', 'Recall@10', 'Recall@100', 'Recall@1000'],
             'interpretation': 'Within-architecture source restriction at equal total updates; paired development differences are exploratory and development-exposed.'},
            {'contrast': 'MLDR-only flat attentionB versus existing mixed-source flat attentionB',
             'informative_endpoints': [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 10000],
             'metrics': ['native development query-macro nDCG@10', 'RR@100', 'Recall@10', 'Recall@100', 'Recall@1000'],
             'interpretation': 'Same within-architecture descriptive source contrast, not a held-out causal test.'},
            {'contrast': 'MLDR-only flat attentionB versus MLDR-only weightedB',
             'informative_endpoints': [2000, 10000],
             'interpretation': 'Same actual sampler streams for the checked first2000 draws; compare learned pooling after each architecture retains its baseline microbatch sizes.'},
            {'contrast': 'Selected-checkpoint descriptive comparison',
             'interpretation': 'Same complete fixed10k grid required before claiming full-grid selection; a2k best is explicitly partial-grid and all development queries are already exposed.'},
        ],
        'baseline_source_specific_exposure_and_negatives': mixed_endpoints,
        'source_only_CPU_exposure_and_negatives': source_endpoints,
        'matched_total_update_exposure_comparisons': comparisons,
        'unobserved_10k_exposure': {
            'source_only_mldr_query_presentations': 320000,
            'status': 'Schedule arithmetic32*10000 only; no10k training or10k sampler observations.',
            'mixed_mldr_query_presentations': None,
            'reason': 'Only actual first2000 mixed-source records are available; do not label nominal one-third weights as an observed10k count.',
        },
        'non_isolated_tradeoffs': [
            'Equal total updates and batch32 replace roughly two-thirds of mixed-source query slots with MLDR: source-only MLDR exposure is not matched.',
            'Even a nearby source-only update with the same nominal presentation total would not match query IDs, repetitions, optimizer/LR state, gradients, or document/negative exposure; no exact matched-exposure claim.',
            'Mixed-source batches already mask cross-source documents for each query. Removing other sources changes how many of the shared128 candidates are legal MLDR assumed negatives, their distribution, and total MLDR candidate/token/leaf presentations.',
            'Source-only retains the full22862 MLDR fitting-document pool but removes FiQA/NarrativeQA from query sampling and candidate sampling. This jointly changes domain mix, repetition, supervision diversity, and effective contrastive denominator.',
            'Unjudged legal nonpositives remain assumed negatives; source restriction does not adjudicate false negatives or change original labels.',
            'Same nominal candidate target, seed, heads, temperature and update schedule do not hold compute, token/leaf work, native-negative difficulty, or exposure fixed.',
            'One seed and already-open native development do not establish isolated cause, causal mechanism, exact exposure matching, confirmation superiority, or uncertainty.',
            'The existing corpus-shared provenance remains corpus-shared; source restriction does not create strict inductive independence or remove unknown encoder pretraining exposure.',
        ],
        'closed_final_population': {
            'confirmation_queries_or_comparative_outcomes_opened': False,
            'candidate_metadata_or_text_used_for_new_fitting': False,
            'new_permission_or_admitted_corpus_created': False,
            'final_selection_or_statistical_freeze_changed': False,
            'policy': 'All final query populations and comparative outcomes remain closed; source-control development evidence may inform a later separately frozen campaign but is not final confirmation.',
        },
        'next_runnable_command': config_bindings[ARMS[0]]['command'],
        'execution_policy': 'Prepared commands only. This preparation launched no GPU work; parent owns serial GPU scheduling.',
    }
    save_json(PLAN, plan)
    print(json.dumps({'plan': binding(PLAN), 'evidence': binding(evidence_path),
                      'configs': {arm: binding(OUTPUT / f'{arm}.json') for arm in ARMS},
                      'source_population': source_population,
                      'mixed_mldr_at2000': mixed_endpoints[-1]['by_source']['mldr_en'],
                      'source_only_mldr_at2000': source_endpoints[-1]['by_source']['mldr_en'],
                      'exposure_comparisons': comparisons,
                      'elapsed_seconds': evidence['elapsed_seconds']}, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    prepare()


if __name__ == '__main__':
    main()
