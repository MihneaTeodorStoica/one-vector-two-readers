"""Source-bound frozen-feature native retrieval: geometry, composition and negatives.

Optional initial_composer_checkpoint explicitly names a completed pretrain
selection.json. Its manifest/checkpoint/source/encoder interface is authenticated
before strict composer-only initialization. Retrieval query/document projections
always start fresh; a predictive head is never a retrieval query head.
Optional train_document_ids names JSON with a unique document_ids list. Its
source/train eligibility and complete content families are checked and its SHA256
is bound; it is mutually exclusive with the legacy train_document_limit.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from collections import Counter
import random
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encoding import BASE, digest
from native import FeatureStore, NativeRanker, native_metrics, read_queries, _minimum_negative_cover
from retrieval import Projection, append_record, attempted_work, save, save_checkpoint, validate_selection
from onevector.models import build_model
from onevector.evaluate import collate

DEFAULTS = {'kind': 'attention', 'recursive': False, 'hidden': 128, 'arity': 4,
            'query_projection': True, 'document_projection': True, 'head_hidden': 128,
            'seed': 17, 'steps': 10000, 'batch_size': 32, 'candidate_count': 128,
            'hard_negatives_per_query': 0, 'document_microbatch': 8, 'eval_microbatch': 16,
            'lr': 3e-4, 'weight_decay': .01, 'warmup': 500, 'clip': 1., 'temperature': .07,
            'eval_every': 1000, 'device': 'cuda', 'train_document_limit': 0, 'source_query_weights': None,
            'reign_hidden': 768, 'reign_layers': 3, 'reign_heads': 12, 'reign_intermediate': 3072,
            'initial_composer_checkpoint': None, 'train_document_ids': None}


class NativeRetriever(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.query = Projection(dim, cfg['head_hidden']) if cfg['query_projection'] else nn.Identity()
        self.document = Projection(dim, cfg['head_hidden']) if cfg['document_projection'] else nn.Identity()
        if cfg['kind'] == 'reign':
            if cfg['reign_hidden'] != dim:
                raise ValueError('Matched-root REIGN requires hidden == native dimension; reduced-root study needs an explicit query mapping')
            from reign import ReignComposer
            self.composer = ReignComposer(dim=dim, hidden=cfg['reign_hidden'], layers=cfg['reign_layers'],
                                          heads=cfg['reign_heads'], intermediate=cfg['reign_intermediate'])
        else:
            self.composer = build_model(cfg['kind'], dim=dim, hidden=cfg['hidden'],
                                        arity=cfg['arity'], recursive=cfg['recursive'])
            if cfg['kind'] == 'transformer':
                nn.init.zeros_(self.composer.output_projection.weight)
                nn.init.zeros_(self.composer.output_projection.bias)

    def forward(self, x, counts, mask):
        return self.document(self.composer(x, counts, mask))


def metadata(path, store):
    if not path:
        return {r['id']: {k: r[k] for k in ['id', 'group', 'source', 'split']} for r in store.rows}
    rows = {}
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)
            if row['id'] in store.by_id:
                rows[row['id']] = {k: row[k] for k in ['id', 'group', 'source', 'split', 'date'] if k in row}
    if set(rows) != set(store.by_id):
        raise ValueError('Candidate metadata/feature axes differ')
    return rows


def admissibility(query, identifiers, catalog):
    excluded = {query['id'], query.get('source_document_id'), *query.get('excluded_ids', [])}
    allowed = np.array([catalog[identifier]['source'] == query['source'] and identifier not in excluded for identifier in identifiers])
    if query['source'] == 'ecthr_pcr':
        if not query.get('date') or any(allowed[i] and not catalog[identifier].get('date') for i, identifier in enumerate(identifiers)):
            raise ValueError('Legal retrieval requires explicit ISO query/candidate dates')
        allowed &= np.array([bool(catalog[identifier].get('date')) and catalog[identifier]['date'] < query['date'] for identifier in identifiers])
    return allowed


def loss_for_pool(query, roots, positives, allowed, temperature):
    if not (positives & allowed).any(1).all() or not (allowed & ~positives).any(1).all():
        raise ValueError('Every query needs an admissible positive and assumed negative')
    logits = query @ roots.T / temperature
    return (torch.logsumexp(logits.masked_fill(~allowed, -torch.inf), 1)
            - torch.logsumexp(logits.masked_fill(~positives | ~allowed, -torch.inf), 1)).mean()


def roots_for_pool(model, store, identifiers, device, microbatch):
    order = sorted(range(len(identifiers)), key=lambda i: len(store.by_id[identifiers[i]]['leaves']))
    ordered = [identifiers[i] for i in order]
    roots = torch.cat([model(*collate([store.by_id[identifier] for identifier in ordered[start:start + microbatch]], device))
                       for start in range(0, len(ordered), microbatch)])
    return roots[torch.tensor(np.argsort(order), device=device)]


@torch.inference_mode()
def evaluate(model, documents, queries, query_features, catalog, cfg):
    model.eval()
    started = time.perf_counter()
    identifiers = [row['id'] for row in documents.rows]
    vectors = torch.empty(len(identifiers), documents.manifest['dimension'])
    order = sorted(range(len(identifiers)), key=lambda i: len(documents.rows[i]['leaves']))
    for start in range(0, len(order), cfg['eval_microbatch']):
        indices = order[start:start + cfg['eval_microbatch']]
        vectors[indices] = model(*collate([documents.rows[i] for i in indices], cfg['device'])).cpu()
    indexing_seconds = time.perf_counter() - started
    ranker = NativeRanker(identifiers)
    roots = vectors.to(cfg['device'])
    runs, indices, scores, positive_scores = {}, [], [], []
    positions = {identifier: i for i, identifier in enumerate(identifiers)}
    search_start = time.perf_counter()
    for query in queries:
        q = model.query(query_features.query(query['id']).unsqueeze(0).to(cfg['device']))
        similarity = (q @ roots.T)[0].cpu().numpy()
        allowed = admissibility(query, identifiers, catalog)
        if any(identifier not in positions or not allowed[positions[identifier]] for identifier in query['positive_ids']):
            raise ValueError('A native qrel positive is missing/inadmissible; never narrow labels silently')
        ranked = ranker.top(similarity, allowed, cutoff=1000)
        runs[query['id']] = ranked
        indices.append(np.array([positions[identifier] for identifier, _ in ranked], dtype=np.int32))
        scores.append(np.array([score for _, score in ranked], dtype=np.float32))
        positive_scores.append({identifier: float(similarity[positions[identifier]]) for identifier in query['positive_ids']})
    metric_start = time.perf_counter()
    summary = native_metrics(queries, runs)
    summary['indexing_seconds'] = indexing_seconds
    summary['search_seconds'] = metric_start - search_start
    summary['metric_seconds'] = time.perf_counter() - metric_start
    summary['index_coordinate_bytes'] = vectors.numel() * vectors.element_size()
    summary['candidate_count'] = len(identifiers)
    summary['root_norm_minmax'] = [float(vectors.norm(dim=1).min()), float(vectors.norm(dim=1).max())]
    # Variable native temporal pool sizes are encoded without pickle/object arrays.
    offsets = np.cumsum([0] + [len(value) for value in indices], dtype=np.int64)
    archive = {'document_ids': np.asarray(identifiers), 'query_ids': np.asarray([q['id'] for q in queries]),
               'rank_offsets': offsets, 'rank_indices': np.concatenate(indices), 'rank_scores': np.concatenate(scores)}
    summary['positive_scores'] = positive_scores
    return summary, archive


def run(config, resume=False, stop_after=None):
    cfg = DEFAULTS | config
    for key in ['run_id', 'train_documents', 'train_query_features', 'train_queries', 'dev_documents',
                'dev_query_features', 'dev_queries', 'train_sources', 'dev_sources', 'population_reservation', 'training_regime']:
        if key not in cfg:
            raise ValueError(f'Missing explicit native experiment field: {key}')
    if cfg['steps'] < 1 or cfg['eval_every'] < 1 or cfg['batch_size'] < 2 or cfg['temperature'] <= 0:
        raise ValueError('Invalid training schedule/pool')
    end = cfg['steps'] if stop_after is None else stop_after
    if not 1 <= end <= cfg['steps']:
        raise ValueError('Stop endpoint lies outside the fixed training schedule')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    load_start = time.perf_counter()
    stores = {key: FeatureStore(cfg[key]) for key in ['train_documents', 'train_query_features', 'dev_documents', 'dev_query_features']}
    train, train_q, dev, dev_q = [stores[key] for key in ['train_documents', 'train_query_features', 'dev_documents', 'dev_query_features']]
    for key, store in stores.items():
        expected = 'query' if 'query_features' in key else 'document'
        if store.manifest['identity']['role'] != expected:
            raise ValueError('Document/query feature interface differs')
        if store.manifest['identity']['encoder'] != train.manifest['identity']['encoder']:
            raise ValueError('Encoder revision/interface differs across populations')
        if store.manifest['identity']['precision'] != train.manifest['identity']['precision']:
            raise ValueError('Precision differs across train/development feature lineages')
    reservation = json.loads(Path(cfg['population_reservation']).read_text())
    permitted = set(reservation['permitted_training_input_sha256'])
    if any(value not in permitted for value in [train.manifest['identity']['input_sha256'],
           train_q.manifest['identity']['input_sha256'], digest(Path(cfg['train_queries']))]):
        raise ValueError('Training inputs are not permitted by the prospective population reservation')
    queries = read_queries(cfg['train_queries'], cfg['train_sources'], 'train')
    dev_queries = read_queries(cfg['dev_queries'], cfg['dev_sources'], 'dev')
    if train_q.manifest['identity']['input_sha256'] != digest(Path(cfg['train_queries'])):
        raise ValueError('Training qrels/text and query features differ')
    if dev_q.manifest['identity']['input_sha256'] != digest(Path(cfg['dev_queries'])):
        raise ValueError('Development qrels/text and query features differ')
    train_catalog = metadata(cfg.get('train_metadata'), train)
    dev_catalog = metadata(cfg.get('dev_metadata'), dev)
    pool = [row['id'] for row in train.rows if row['source'] in cfg['train_sources'] and row['split'] == 'train']
    if cfg['train_document_ids'] is not None:
        if cfg['train_document_limit']:
            raise ValueError('train_document_ids and train_document_limit are mutually exclusive')
        from teacher_spans import select_document_ids
        pool = [row['id'] for row in select_document_ids([train.by_id[identifier] for identifier in pool],
                                                       cfg['train_document_ids'])]
    # Nested populations use source/group hash order, independent of optimization seed.
    pool.sort(key=lambda identifier: digest_text(train.by_id[identifier]['group']))
    if cfg['train_document_limit']:
        pool = pool[:cfg['train_document_limit']]
    pool_set = set(pool)
    excluded_queries = [q['id'] for q in queries if not set(q['positive_ids']) <= pool_set]
    queries = [q for q in queries if set(q['positive_ids']) <= pool_set]
    if len(queries) < cfg['batch_size'] or len(pool) < cfg['candidate_count']:
        raise ValueError('Insufficient distinct information for configured query/candidate pool')
    for query in queries + dev_queries:
        feature = train_q if query['split'] == 'train' else dev_q
        if query['id'] not in feature.by_id:
            raise ValueError('Eligible query is missing current frozen query features')
    by_wording, known = {}, {}
    for query in queries:
        by_wording.setdefault((query['source'], normalized(query['text'])), set()).update(query['positive_ids'])
    for query in queries:
        if not admissibility(query, query['positive_ids'], train_catalog).all():
            raise ValueError('Original training positives violate source/self/chronology eligibility')
        augmented = sorted(by_wording[(query['source'], normalized(query['text']))])
        known[query['id']] = set(query['positive_ids']) | {
            identifier for identifier, allowed in zip(augmented, admissibility(query, augmented, train_catalog), strict=True) if allowed}
    pool_positions = {identifier: i for i, identifier in enumerate(pool)}
    pool_sources = np.asarray([train_catalog[identifier]['source'] for identifier in pool])
    pool_groups = np.asarray([train.by_id[identifier]['group'] for identifier in pool])
    pool_dates = np.asarray([train_catalog[identifier].get('date', '') for identifier in pool])

    def negatives_for(query):
        allowed = pool_sources == query['source']
        if query['source'] == 'ecthr_pcr':
            if (pool_dates[allowed] == '').any():
                raise ValueError('Legal training candidate metadata lacks native dates')
            allowed &= pool_dates < query['date']
        for identifier in {query['id'], query.get('source_document_id'), *query.get('excluded_ids', [])}:
            if identifier in pool_positions:
                allowed[pool_positions[identifier]] = False
        positive_groups = {train.by_id[identifier]['group'] for identifier in known[query['id']]}
        return allowed & ~np.isin(pool_groups, list(positive_groups))
    query_counts = Counter(query['source'] for query in queries)
    probabilities = None
    if cfg['source_query_weights']:
        if any(query['source'] not in cfg['source_query_weights'] for query in queries):
            raise ValueError('Missing explicit sampling weight for a training source')
        probabilities = np.array([cfg['source_query_weights'][query['source']] / query_counts[query['source']] for query in queries], dtype=float)
        probabilities /= probabilities.sum()
    model = NativeRetriever(cfg, train.manifest['dimension']).to(cfg['device'])
    initialization = None
    if cfg['initial_composer_checkpoint'] is not None:
        from pretrain import authenticate_composer_selection, composer_interface
        composer_state, initialization = authenticate_composer_selection(
            cfg['initial_composer_checkpoint'], composer_interface(train, cfg), cfg['population_reservation'])
        model.composer.load_state_dict(composer_state, strict=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError('Untrained controls use inference, not an empty optimizer')
    optimizer = torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    def schedule(step):
        if step < cfg['warmup']: return (step + 1) / max(1, cfg['warmup'])
        progress = (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])
        return .1 + .9 * (1 + np.cos(np.pi * min(1, progress))) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    consumed = ['encoding', 'native', 'retrieval', 'onevector.models', 'onevector.evaluate']
    if cfg['kind'] == 'reign': consumed.append('reign')
    if cfg['train_document_ids'] is not None:
        consumed.append('teacher_spans')
    if cfg['initial_composer_checkpoint'] is not None:
        consumed.extend(['pretrain', 'teacher_spans', 'onevector.objectives'])
    bindings = {'config': cfg, 'source_sha256': digest(Path(__file__)),
                'consumed_sources': {name: digest(Path(importlib.import_module(name).__file__)) for name in consumed},
                'feature_manifests': {key: digest(Path(cfg[key]) / 'manifest.json') for key in stores},
                'population_reservation_sha256': digest(Path(cfg['population_reservation'])),
                'query_tables': {key: digest(Path(cfg[key])) for key in ['train_queries', 'dev_queries']},
                'metadata_tables': {key: digest(Path(cfg[key])) for key in ['train_metadata', 'dev_metadata'] if cfg.get(key)},
                'train_document_ids_sha256': digest(Path(cfg['train_document_ids'])) if cfg['train_document_ids'] is not None else None,
                'initial_composer': initialization,
                'training_documents': pool, 'excluded_subset_query_ids': excluded_queries,
                'trainable_parameters': sum(p.numel() for p in parameters),
                'known_positive_policy': 'All original positives mandatory; identical wording augmented only within source/admissibility; unjudged positive-family siblings masked, not credited',
                'eligible_query_counts_by_source': dict(query_counts),
                'eligible_document_counts_by_source': dict(Counter(train.by_id[identifier]['source'] for identifier in pool)),
                'runtime': {'torch': torch.__version__, 'numpy': np.__version__}}
    out = BASE / 'local/runs' / cfg['run_id']
    step0 = 0; best = -1.; best_step = 0; elapsed = 0.
    seen_documents, seen_queries, seen_edges = set(), set(), set()
    if resume:
        if json.loads((out / 'resolved.json').read_text()) != bindings:
            raise ValueError('Native resume identity changed')
        state = torch.load(out / 'latest.pt', weights_only=False, map_location=cfg['device'])
        step0 = state['step']
        if end < step0: raise ValueError('Requested endpoint precedes restored optimizer state')
        if end == step0: return
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'].cpu()); rng.bit_generator.state = state['sampler']
        if cfg['device'].startswith('cuda'): torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        best, best_step, elapsed = state['best'], state['best_step'], state['elapsed']
        seen_documents, seen_queries, seen_edges = [set(state[key]) for key in ['seen_documents', 'seen_queries', 'seen_edges']]
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / 'resolved.json', bindings)
    loaded_seconds = time.perf_counter() - load_start
    started = time.perf_counter(); attempt_id = uuid.uuid4().hex
    append_record(out / 'attempts.jsonl', {'event': 'start', 'attempt_id': attempt_id, 'restored_step': step0,
                  'restored_checkpoint_sha256': digest(out / 'latest.pt') if resume else None,
                  'input_loading_seconds': loaded_seconds, 'started_unix_seconds': time.time()})
    if cfg['device'].startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    def checkpoint(step):
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'step': step, 'best': best, 'best_step': best_step, 'elapsed': elapsed + time.perf_counter() - started,
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'sampler': rng.bit_generator.state,
                'seen_documents': sorted(seen_documents), 'seen_queries': sorted(seen_queries), 'seen_edges': sorted(seen_edges),
                'attempt_id': attempt_id, 'config': cfg}
    if not resume:
        save_checkpoint(out / 'initial.pt', checkpoint(0))
        initial, _ = evaluate(model, dev, dev_queries, dev_q, dev_catalog, cfg)
        save(out / 'initial_development.json', initial)
    for step in range(step0 + 1, end + 1):
        model.train()
        selected = [queries[i] for i in rng.choice(len(queries), cfg['batch_size'], replace=False, p=probabilities)]
        identifiers, negative_masks = [], []
        for query in selected:
            negative = negatives_for(query)
            negative_masks.append(negative)
            identifiers.extend(sorted(known[query['id']]))
            negatives = [identifier for identifier in query.get('selected_negative_ids', [])
                         if identifier in pool_set and negative[pool_positions[identifier]]]
            if negatives and cfg['hard_negatives_per_query']:
                count = min(len(negatives), cfg['hard_negatives_per_query'])
                identifiers.extend(negatives[i] for i in rng.choice(len(negatives), count, replace=False))
        identifiers = list(dict.fromkeys(identifiers))
        coverage = _minimum_negative_cover(np.asarray(negative_masks), {pool_positions[identifier] for identifier in identifiers},
                                           max(len(selected), cfg['candidate_count'] - len(identifiers)), rng)
        identifiers.extend(pool[index] for index in coverage)
        mandatory = len(identifiers)
        while len(identifiers) < cfg['candidate_count']:
            identifiers = list(dict.fromkeys(identifiers + [pool[i] for i in rng.choice(len(pool), cfg['candidate_count'], replace=False)]))
        # Keep every selected positive/hard negative; count actual pool if that exceeds the target.
        identifiers = identifiers[:max(cfg['candidate_count'], mandatory)]
        positive = np.array([[identifier in known[query['id']] for identifier in identifiers] for query in selected])
        allowed = np.stack([admissibility(query, identifiers, train_catalog) for query in selected])
        # Version/family siblings of positives are unjudged, not automatic negatives.
        for i, query in enumerate(selected):
            positive_groups = {train.by_id[identifier]['group'] for identifier in known[query['id']]}
            allowed[i] &= np.array([positive[i, j] or train.by_id[identifier]['group'] not in positive_groups
                                    for j, identifier in enumerate(identifiers)])
        if not (positive & allowed).any(1).all() or not (allowed & ~positive).any(1).all():
            raise ValueError('Sample has no valid positive/negative; inspect temporal/source labels before scaling')
        optimizer.zero_grad(set_to_none=True)
        roots = roots_for_pool(model, train, identifiers, cfg['device'], cfg['document_microbatch'])
        native_queries = torch.stack([train_q.query(query['id']) for query in selected]).to(cfg['device'])
        projected_queries = model.query(native_queries)
        positive_tensor = torch.from_numpy(positive).to(cfg['device'])
        allowed_tensor = torch.from_numpy(allowed).to(cfg['device'])
        loss = loss_for_pool(projected_queries, roots, positive_tensor, allowed_tensor, cfg['temperature'])
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite native contrastive loss')
        loss.backward()
        gradient = float(nn.utils.clip_grad_norm_(parameters, cfg['clip'], error_if_nonfinite=True))
        optimizer.step(); scheduler.step()
        seen_documents.update(identifiers); seen_queries.update(query['id'] for query in selected)
        seen_edges.update((query['id'], identifier) for i, query in enumerate(selected)
                          for j, identifier in enumerate(identifiers) if positive[i, j] and allowed[i, j])
        record = {'step': step, 'attempt_id': attempt_id, 'attempt_seconds': time.perf_counter() - started,
                  'loss': float(loss.detach()), 'gradient_norm': gradient, 'clipped': gradient > cfg['clip'],
                  'next_update_lr': scheduler.get_last_lr()[0], 'document_ids': identifiers,
                  'query_ids': [query['id'] for query in selected], 'candidate_count': len(identifiers),
                  'effective_assumed_negatives': float((allowed & ~positive).sum(1).mean()),
                  'effective_assumed_negatives_per_query': (allowed & ~positive).sum(1).tolist(),
                  'document_token_presentations': sum(train.by_id[identifier]['tokens'] for identifier in identifiers),
                  'leaf_presentations': sum(len(train.by_id[identifier]['leaves']) for identifier in identifiers),
                  'elapsed': elapsed + time.perf_counter() - started}
        if step == 1 or step % cfg['eval_every'] == 0 or step == cfg['steps']:
            summary, archive = evaluate(model, dev, dev_queries, dev_q, dev_catalog, cfg)
            score = summary['query_macro']['nDCG@10']
            record['development_ndcg10'] = score
            if score > best:
                best, best_step = score, step
                generation = out / f'selection_step_{step:08d}_{attempt_id}'
                generation.mkdir()
                save_checkpoint(generation / 'checkpoint.pt', checkpoint(step))
                save(generation / 'development.json', summary)
                np.savez_compressed(generation / 'development.npz', **archive)
                save(out / 'selection.json', {'step': step, 'resolved_sha256': digest(out / 'resolved.json'),
                     'artifacts': {str(path.relative_to(out)): digest(path) for path in generation.iterdir()}})
            save_checkpoint(out / 'latest.pt', checkpoint(step))
            print(cfg['run_id'], step, record['loss'], score, record['elapsed'], flush=True)
        append_record(out / 'learning.jsonl', record)
    save_checkpoint(out / ('final.pt' if end == cfg['steps'] else 'latest.pt'), checkpoint(end))
    append_record(out / 'attempts.jsonl', {'event': 'end', 'attempt_id': attempt_id, 'step': end,
                  'seconds': time.perf_counter() - started})
    result = {'run_id': cfg['run_id'], 'status': 'completed' if end == cfg['steps'] else 'interrupted_for_resume_fixture',
              'step': end, 'selected_step': best_step, 'best_development': best,
              'elapsed': elapsed + time.perf_counter() - started, 'input_loading_seconds': loaded_seconds,
              'unique_documents': len(seen_documents), 'unique_queries': len(seen_queries), 'unique_positive_edges': len(seen_edges),
              'unique_content_groups': len({train.by_id[identifier]['group'] for identifier in seen_documents}),
              'observed_documents_by_source': dict(Counter(train.by_id[identifier]['source'] for identifier in seen_documents)),
              'unique_source_tokens': sum(train.by_id[identifier]['tokens'] for identifier in seen_documents),
              'unique_leaf_vectors': sum(len(train.by_id[identifier]['leaves']) for identifier in seen_documents),
              'parameters': bindings['trainable_parameters'], 'selection_sha256': validate_selection(out),
              'resolved_sha256': digest(out / 'resolved.json'),
              'peak_gpu_bytes': torch.cuda.max_memory_allocated() if cfg['device'].startswith('cuda') else None,
              **attempted_work(out)}
    save(out / 'result.json', result)
    append_record(BASE / 'events.jsonl', result)
    return result


def normalized(text):
    return ' '.join(text.casefold().split())


def digest_text(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    run(json.loads(Path(args.config).read_text()), args.resume, args.stop_after)


if __name__ == '__main__':
    main()
