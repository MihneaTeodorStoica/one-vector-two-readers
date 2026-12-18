"""Source-bound masked continuous-chunk pretraining, separate from old producers.

The endpoint, not reconstruction loss, selects the export. Scientific fitting
requires the reviewed clean cache and a separate execution/resource decision.
Operational mode is bounded CPU-only constructed data, never quality evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
for directory in (BASE, ROOT / 'src'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
sys.modules.setdefault('masked_chunk_pretrain', sys.modules[__name__])

from confirmation_family import file_pin, read_pinned_bytes
from expanded_features import load_cache
from long_supply_candidates import _forbidden_paths
from masked_chunk_model import MaskedChunkModel
from masked_io import guarded_bytes, guarded_json, guarded_pin
from onevector.evaluate import collate
from pretrain import _covered_tokens, _merge_interval
from retrieval import append_record, save, save_checkpoint
from teacher_spans import feature_interface

SCHEMA = 'phase2_masked_chunk_pretrain/1'
AREA = BASE / 'local/campaign_configs/masked_chunk_v1'
FLOOR = 39752942592
PUBLICATION_SHA = '7ae94e874d82d483250294e42b76cb5d6f888a17e79c86974480941adae65bfc'
FEATURE_SHA = '55b79f79499864af1a4269a3699f44691c3092f2e4d39654b6cc7c11e5dbee21'
DEFAULTS = dict(mode='admitted_native', authority=None, resource_decision=None,
    readout='end', objective='root', decoder_hidden=256, seed=17, steps=10000,
    batch_size=32, microbatch=4, mask_fraction=.3, mask_span=2,
    curriculum=[{'until_step': 10000, 'span_leaves': 16}],
    lr=3e-4, weight_decay=.01, warmup=500, min_lr_ratio=.1, clip=1.,
    checkpoint_every=1000, device='cuda', precision='bf16', threads=2,
    max_output_bytes=2147483648, other_committed_bytes=0,
    max_wall_seconds=86400., dimension=None, architecture=None)
MODULES = ('masked_chunk_pretrain', 'masked_chunk_model', 'masked_io', 'modern_composer',
           'expanded_features', 'confirmation_family', 'long_supply_candidates',
           'encoding', 'retrieval', 'pretrain', 'teacher_spans',
           'onevector.models', 'onevector.evaluate')


def require(value, message):
    if not value:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read_pin(pin):
    require(isinstance(pin, dict) and set(pin) == {'path', 'sha256', 'bytes'}, 'Strict file pin required')
    return read_pinned_bytes(pin, forbidden_paths=_forbidden_paths())


def implementations():
    return {name: file_pin(importlib.import_module(name).__file__) for name in MODULES}


def output_directory(run_id):
    require(isinstance(run_id, str) and re.fullmatch(r'masked_[A-Za-z0-9_.-]+', run_id), 'Fresh masked_ run ID required')
    out = AREA / 'runs' / run_id
    require(out.resolve().is_relative_to(AREA.resolve()), 'Output escapes masked namespace')
    return out


def resolve_config(config):
    require(isinstance(config, dict) and set(config) <= set(DEFAULTS) | {'schema', 'run_id'}, 'Unknown masked config field')
    require(config.get('schema') == SCHEMA and 'run_id' in config, 'Explicit masked schema/run required')
    cfg = json.loads(canonical(DEFAULTS | config))
    output_directory(cfg['run_id'])
    require(cfg['mode'] in {'admitted_native', 'constructed_operational'}, 'Unknown data mode')
    require(cfg['readout'] in {'end', 'residual', 'pooled'} and cfg['objective'] in {'root', 'positions'}, 'Unknown readout/objective')
    require(not (cfg['readout'] == 'pooled' and cfg['objective'] == 'positions'), 'Pooling has no contextual-position objective')
    for key in ('steps', 'batch_size', 'microbatch', 'mask_span', 'decoder_hidden', 'checkpoint_every', 'threads', 'max_output_bytes'):
        require(type(cfg[key]) is int and cfg[key] > 0, f'{key} must be a positive integer')
    require(cfg['microbatch'] <= cfg['batch_size'] and cfg['batch_size'] >= 2, 'Invalid physical batch size')
    require(type(cfg['other_committed_bytes']) is int and cfg['other_committed_bytes'] >= 0, 'Invalid outstanding storage commitments')
    require(type(cfg['seed']) is int and 0 <= cfg['seed'] < 2 ** 32, 'Invalid seed')
    require(type(cfg['warmup']) is int and 0 <= cfg['warmup'] <= cfg['steps'], 'Invalid warmup')
    for key in ('lr', 'clip', 'max_wall_seconds'):
        require(type(cfg[key]) in (float, int) and math.isfinite(cfg[key]) and cfg[key] > 0, f'Invalid {key}')
    for key in ('weight_decay', 'min_lr_ratio'):
        require(type(cfg[key]) in (float, int) and math.isfinite(cfg[key]) and cfg[key] >= 0, f'Invalid {key}')
    require(cfg['min_lr_ratio'] <= 1 and type(cfg['mask_fraction']) in (float, int)
            and 0 < cfg['mask_fraction'] < 1, 'Invalid schedule/mask fraction')
    require(cfg['precision'] in {'fp32', 'bf16'} and isinstance(cfg['device'], str)
            and re.fullmatch(r'cpu|cuda(?::[0-9]+)?', cfg['device']), 'Invalid precision/device')
    require(type(cfg['dimension']) is int and cfg['dimension'] > 0 and isinstance(cfg['architecture'], dict), 'Explicit dimension/architecture required')
    stages, previous = cfg['curriculum'], 0
    require(isinstance(stages, list) and stages, 'Explicit length curriculum required')
    for stage in stages:
        require(isinstance(stage, dict) and set(stage) == {'until_step', 'span_leaves'}
                and type(stage['until_step']) is int and previous < stage['until_step'] <= cfg['steps']
                and type(stage['span_leaves']) is int and stage['span_leaves'] >= 2, 'Invalid curriculum boundary')
        previous = stage['until_step']
    require(previous == cfg['steps'], 'Curriculum must cover entire declared schedule')
    if cfg['mode'] == 'constructed_operational':
        require(cfg['authority'] is None and cfg['resource_decision'] is None and cfg['device'] == 'cpu'
                and cfg['threads'] <= 2 and cfg['steps'] <= 16 and cfg['dimension'] <= 1024
                and cfg['batch_size'] <= 8 and cfg['max_output_bytes'] <= 268435456
                and cfg['architecture'].get('hidden', 128) <= 128
                and cfg['architecture'].get('layers', 6) <= 3
                and cfg['decoder_hidden'] <= 512
                and (cfg['architecture'].get('intermediate') is None
                     or type(cfg['architecture']['intermediate']) is int
                     and 0 < cfg['architecture']['intermediate'] <= 512)
                and max(s['span_leaves'] for s in stages) <= 16, 'Constructed mode is bounded CPU-only')
    else:
        require(isinstance(cfg['authority'], dict) and isinstance(cfg['resource_decision'], dict), 'Scientific authority and resource decision required')
    return cfg


def load_source(cfg):
    """Authenticate fitting role/lineage before feature tensor deserialization."""
    if cfg['mode'] == 'constructed_operational':
        generator = torch.Generator().manual_seed(913)
        length = max(stage['span_leaves'] for stage in cfg['curriculum']) + 3
        rows = []
        for index in range(max(12, cfg['batch_size'] * 2)):
            vectors = F.normalize(torch.randn(length, cfg['dimension'], generator=generator), dim=-1)
            rows.append({'id': f'constructed:{index}', 'group': f'constructed-family:{index}',
                         'source': 'constructed', 'split': 'train', 'leaves': vectors,
                         'counts': torch.full((length,), 8.), 'tokens': length * 8})
        return rows, {'mode': cfg['mode'], 'scientific': False, 'fixture_seed': 913}, {'dimension': cfg['dimension'], 'fixture': True}
    authority = json.loads(read_pin(cfg['authority']))
    require(authority.get('schema') == 'phase2_masked_chunk_authority/1'
            and authority.get('objective') == 'masked_chunk_embeddings_then_retrieval'
            and authority.get('confirmation_outcomes_opened') is False, 'Wrong masked authority')
    publication = json.loads(read_pin(authority['publication_manifest']))
    require(authority['publication_manifest']['sha256'] == PUBLICATION_SHA
            and publication['status'] == 'complete_admitted_training_publication', 'Only reviewed clean publication is supported')
    reservation = json.loads(read_pin(authority['population_reservation']))
    require(reservation['status'] == 'admitted_for_declared_training_only'
            and reservation['training_variant'] == 'corpus_shared_owner_families_excluded', 'Wrong training reservation')
    require(authority['population_reservation']['sha256'] == 'a69f4ccb24bee19581db33a4da6b51a31b316373c644dcefc1d2405c3c304437'
            and json.loads(read_pin(reservation['decision'])) == publication['decision'],
            'Publication/reservation decision crosslink differs')
    metadata_pin = authority['metadata']
    published_metadata = [item for item in publication['artifacts'] if Path(item['path']).name == 'train.metadata.jsonl']
    require(len(published_metadata) == 1 and metadata_pin == {k: published_metadata[0][k] for k in ('path', 'sha256', 'bytes')}, 'Metadata is not the published TRAIN axis')
    metadata = [json.loads(line) for line in read_pin(metadata_pin).splitlines()]
    require(len(metadata) == publication['counts']['documents'] and len({row['id'] for row in metadata}) == len(metadata), 'TRAIN metadata denominator differs')
    feature_pin = authority['feature_manifest']
    require(feature_pin['sha256'] == FEATURE_SHA, 'Fresh masked producer requires the complete clean feature axis')
    manifest = json.loads(read_pin(feature_pin))
    require(manifest['identity']['input_sha256'] in reservation['permitted_training_input_sha256']
            and manifest['identity']['role'] == 'document' and manifest['complete'] is True
            and manifest['dimension'] == cfg['dimension'], 'Feature role/admission/interface differs')
    sources = authority['sources']
    require(isinstance(sources, list) and len(set(sources)) == len(sources) and sources
            and set(sources) <= set(reservation['permitted_training_sources']), 'Unadmitted source selection')
    store = load_cache(feature_pin)
    require(set(store.by_id) == {row['id'] for row in metadata}, 'Cache and admitted metadata axes differ')
    for row in metadata:
        cached = store.by_id[row['id']]
        require(row['split'] == 'train' and row['eligible'] is True and row['fit_admission'] is True
                and row['source'] in reservation['permitted_training_sources'], 'Non-fitting row reached pretraining')
        require(all(cached[key] == row[key] for key in ('id', 'group', 'source', 'split', 'text_sha256')), 'Cached family/text identity differs')
        counts = cached['counts']
        width = manifest['leaf_content_tokens']
        require(len(counts) > 0 and bool(torch.isfinite(counts).all()) and bool((counts > 0).all())
                and bool((counts <= width).all()) and bool((counts == counts.round()).all())
                and bool((counts[:-1] == width).all()) and int(counts.sum()) == cached['tokens']
                and cached['encoded_tokens'] == cached['tokens'] and cached['truncated_tokens'] == 0,
                'Native feature token boundaries/truncation differ')
    rows = [row for row in store.by_id.values() if row['source'] in sources]
    require({row['source'] for row in rows} == set(sources), 'Selected source has no TRAIN documents')
    return rows, {'authority': cfg['authority'], 'publication': authority['publication_manifest'],
        'reservation': authority['population_reservation'], 'metadata': metadata_pin, 'features': feature_pin,
        'sources': sources, 'documents': len(rows), 'families': len({r['group'] for r in rows}),
        'cache_creation_costs': {key: manifest.get(key) for key in ('segments', 'source_cache_costs')},
        'residual_limits': reservation['residual_limits']}, feature_interface(store)


class MaskSampler:
    """Uniform eligible source, then distinct families, random natural spans."""
    def __init__(self, rows, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg['seed'])
        self.rows = {row['id']: row for row in rows}
        self.by_length, self.availability = {}, {}
        for length in sorted({stage['span_leaves'] for stage in cfg['curriculum']}):
            groups = {}
            for row in rows:
                if len(row['leaves']) >= length:
                    groups.setdefault(row['source'], {}).setdefault(row['group'], []).append(row['id'])
            supported = {source: values for source, values in groups.items() if len(values) >= cfg['batch_size']}
            self.availability[str(length)] = {'eligible_families_by_source': {source: len(values) for source, values in groups.items()},
                'supported_sources': sorted(supported), 'unsupported_sources': sorted({row['source'] for row in rows} - set(supported)),
                'documents_shorter_than_span': sum(len(row['leaves']) < length for row in rows)}
            require(supported, f'No natural population supports length {length} with distinct families')
            self.by_length[length] = supported

    def batch(self, step):
        length = next(stage['span_leaves'] for stage in self.cfg['curriculum'] if step <= stage['until_step'])
        sources = sorted(self.by_length[length])
        source = sources[int(self.rng.integers(len(sources)))]
        groups = self.by_length[length][source]
        selected = self.rng.choice(sorted(groups), self.cfg['batch_size'], replace=False)
        spans, tensors, masks = [], [], []
        masked_count = max(1, min(length - 1, math.ceil(length * self.cfg['mask_fraction'])))
        for group in selected:
            identifiers = groups[str(group)]
            identifier = identifiers[int(self.rng.integers(len(identifiers)))]
            row = self.rows[identifier]
            start = int(self.rng.integers(len(row['leaves']) - length + 1))
            stop = start + length
            masked = np.zeros(length, dtype=bool)
            while int(masked.sum()) < masked_count:
                first = int(self.rng.integers(length))
                for offset in range(self.cfg['mask_span']):
                    position = first + offset
                    if position < length and not masked[position]:
                        masked[position] = True
                        if int(masked.sum()) == masked_count:
                            break
            vectors, counts = row['leaves'][start:stop], row['counts'][start:stop]
            token_start = int(row['counts'][:start].sum())
            spans.append({'document_id': identifier, 'group': str(group), 'source': source,
                'start_leaf': start, 'end_leaf': stop, 'start_token': token_start,
                'end_token': token_start + int(counts.sum()), 'masked_positions': np.flatnonzero(masked).tolist(),
                'masked_tokens': int(counts[torch.from_numpy(masked)].sum())})
            tensors.append({'leaves': vectors, 'counts': counts})
            masks.append(torch.from_numpy(masked))
        return tensors, torch.stack(masks), spans

    def state_dict(self):
        return {'rng': self.rng.bit_generator.state}

    def load_state_dict(self, state):
        require(set(state) == {'rng'}, 'Unknown sampler state')
        self.rng.bit_generator.state = state['rng']


def schedule(cfg, index):
    if index < cfg['warmup']:
        return (index + 1) / max(1, cfg['warmup'])
    fraction = min(1., (index - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup']))
    return cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * (1 + math.cos(math.pi * fraction)) / 2


def resource_guard(out, cfg, additional):
    out.parent.mkdir(parents=True, exist_ok=True)
    used = sum(path.stat().st_size for path in out.rglob('*') if path.is_file()) if out.exists() else 0
    require(used + additional <= cfg['max_output_bytes'], 'Output allowance exhausted; no recovery files deleted')
    require(shutil.disk_usage(out.parent).free >= FLOOR + cfg['other_committed_bytes'] + additional,
            'Protected storage floor/outstanding commitments would be consumed')


def journal(out, cfg, name, value):
    # Existing append_record preserves partial crash rows. Reserve exact UTF8
    # serialization plus a possible separating newline before any append.
    payload_bytes = len((json.dumps(value, allow_nan=False) + '\n').encode())
    resource_guard(out, cfg, payload_bytes + 1)
    append_record(out / name, value)


def load_checkpoint(out, pointer, resolved_sha):
    require(set(pointer) == {'generation', 'manifest_sha256'}
            and re.fullmatch(r'checkpoint_[0-9]{8}_[0-9a-f]{32}', pointer['generation']), 'Invalid checkpoint pointer')
    directory = out / pointer['generation']
    require(directory.resolve().is_relative_to(out.resolve()), 'Checkpoint escaped run')
    payload, pin = guarded_bytes(directory / 'manifest.json')
    require(pin['sha256'] == pointer['manifest_sha256'], 'Checkpoint manifest changed')
    manifest = json.loads(payload)
    require(manifest['schema'] == SCHEMA and manifest['resolved_sha256'] == resolved_sha
            and set(manifest['artifacts']) == {'checkpoint.pt', 'composer.pt'}, 'Checkpoint binding differs')
    values = {}
    for name, artifact in manifest['artifacts'].items():
        require(Path(artifact['path']).absolute() == (directory / name).absolute(), 'Checkpoint artifact path differs')
        values[name] = torch.load(io.BytesIO(read_pin(artifact)), weights_only=False, map_location='cpu')
    state = values['checkpoint.pt']
    require(state['resolved_sha256'] == resolved_sha and state['step'] == manifest['step'], 'Checkpoint state boundary differs')
    return state, values['composer.pt'], manifest


def run(config, resume=False, stop_after=None):
    started = time.perf_counter()
    cfg = resolve_config(config)
    endpoint = cfg['steps'] if stop_after is None else stop_after
    require(type(resume) is bool and type(endpoint) is int and 1 <= endpoint <= cfg['steps'], 'Invalid resume/endpoint')
    out = output_directory(cfg['run_id'])
    require(out.is_dir() if resume else not out.exists(), 'Fresh/resume namespace mismatch')
    if cfg['device'] == 'cpu':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA for CPU execution')
    else:
        require(torch.cuda.is_available(), 'Scientific CUDA execution has no CPU fallback')
    resource_guard(out, cfg, 8 << 20)
    if cfg['mode'] == 'admitted_native':
        decision = json.loads(read_pin(cfg['resource_decision']))
        require(decision.get('schema') == 'phase2_masked_chunk_resource_decision/1'
                and cfg['run_id'] in decision.get('authorized_runs', [])
                and decision.get('authority') == cfg['authority']
                and decision.get('device') == cfg['device']
                and decision.get('maximum_output_bytes', 0) >= cfg['max_output_bytes']
                and decision.get('other_committed_bytes') == cfg['other_committed_bytes'], 'No matching scientific execution grant')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    cuda = cfg['device'].startswith('cuda')
    if cuda:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.cuda.reset_peak_memory_stats(cfg['device'])
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.default_generator.manual_seed(cfg['seed'])
    rows, population, interface = load_source(cfg)
    sampler = MaskSampler(rows, cfg)
    model = MaskedChunkModel(cfg['dimension'], cfg['architecture'], readout=cfg['readout'],
        objective=cfg['objective'], decoder_hidden=cfg['decoder_hidden']).to(cfg['device'])
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg['weight_decay'], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda index: schedule(cfg, index))
    bindings = {'schema': SCHEMA, 'config': cfg, 'population': population, 'interface': interface,
        'availability': sampler.availability, 'implementations': implementations(),
        'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.version.cuda,
            'precision': cfg['precision'], 'device_name': torch.cuda.get_device_name(cfg['device']) if cuda else 'CPU'},
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'objective': 'mean_masked_chunk_cosine_distance_query_independent',
        'positions': 'span-relative chunk indices; no document IDs supplied to decoder',
        'selection': 'fixed completed endpoint, no reconstruction-loss or DEV selection',
        'scope': 'TRAIN pretraining only; not held-out retrieval utility'}
    step0, work, coverage, observed, pointer = 0, Counter(), {}, set(), None
    if resume:
        resolved_payload, resolved_pin = guarded_bytes(out / 'resolved.json')
        require(json.loads(resolved_payload) == bindings, 'Resume input/source/runtime/config changed')
        resolved_sha = resolved_pin['sha256']
        pointer = guarded_json(out / 'latest.json')
        state, _, _ = load_checkpoint(out, pointer, resolved_sha)
        step0 = state['step']
        require(step0 <= endpoint, 'Requested endpoint precedes restored state')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        sampler.load_state_dict(state['sampler'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if cuda:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        work, coverage, observed = Counter(state['work']), state['coverage'], set(state['observed_documents'])
    else:
        out.mkdir(exist_ok=False)
        save(out / 'resolved.json', bindings)
        resolved_sha = guarded_pin(out / 'resolved.json')['sha256']
    attempt = uuid.uuid4().hex
    journal(out, cfg, 'attempts.jsonl', {'event': 'start', 'attempt_id': attempt,
        'restored_step': step0, 'input_loading_seconds': time.perf_counter() - started,
        'started_unix_seconds': time.time(), 'restored_pointer': pointer})
    estimate = 24 * sum(parameter.numel() for parameter in model.parameters()) + (16 << 20)

    def checkpoint(step):
        resource_guard(out, cfg, estimate)
        generation = out / f'checkpoint_{step:08d}_{uuid.uuid4().hex}'
        generation.mkdir(exist_ok=False)
        state = {'step': step, 'resolved_sha256': resolved_sha, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'sampler': sampler.state_dict(),
            'work': dict(work), 'coverage': coverage, 'observed_documents': sorted(observed),
            'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if cuda else []}
        save_checkpoint(generation / 'checkpoint.pt', state)
        save_checkpoint(generation / 'composer.pt', {'schema': SCHEMA, 'step': step,
            'resolved_sha256': resolved_sha, 'interface': interface, 'architecture': cfg['architecture'],
            'readout': cfg['readout'], 'composer': model.composer.state_dict()})
        save(generation / 'manifest.json', {'schema': SCHEMA, 'step': step, 'resolved_sha256': resolved_sha,
            'artifacts': {name: guarded_pin(generation / name) for name in ('checkpoint.pt', 'composer.pt')}})
        result = {'generation': generation.name, 'manifest_sha256': guarded_pin(generation / 'manifest.json')['sha256']}
        save(out / 'latest.json', result)
        return result

    if not resume:
        pointer = checkpoint(0)
    final_step, reason = step0, 'requested_endpoint'
    for step in range(step0 + 1, endpoint + 1):
        if time.perf_counter() - started >= cfg['max_wall_seconds']:
            reason = 'wall_budget_interruption_not_completion'
            break
        tensor_rows, masked, spans = sampler.batch(step)
        scheduled = {'optimizer_updates': 1, 'document_span_presentations': len(spans),
            'chunk_presentations': masked.numel(), 'masked_chunk_predictions': int(masked.sum()),
            'visible_chunk_presentations': int((~masked).sum()),
            'represented_content_tokens': sum(span['end_token'] - span['start_token'] for span in spans),
            'hidden_content_tokens': sum(span['masked_tokens'] for span in spans), 'new_encoder_forward_calls': 0}
        journal(out, cfg, 'work.jsonl', {'event': 'intent', 'attempt_id': attempt, 'step': step,
            'spans': spans, 'scheduled_work_not_completed': scheduled})
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_total, baseline_total, root_sum = 0., 0., torch.zeros(cfg['dimension'], device=cfg['device'])
        root_norm_min, root_norm_max = math.inf, 0.
        denominator = int(masked.sum())
        for first in range(0, len(spans), cfg['microbatch']):
            last = min(first + cfg['microbatch'], len(spans))
            leaves, counts, valid = collate(tensor_rows[first:last], cfg['device'])
            hidden = masked[first:last].to(cfg['device'])
            with torch.autocast(torch.device(cfg['device']).type, dtype=torch.bfloat16, enabled=cfg['precision'] == 'bf16'):
                output = model(leaves, counts, valid, hidden)
            require(torch.equal(output['reconstruction_mask'], hidden & valid), 'Model changed requested target mask')
            distance = 1 - (output['predictions'].float() * output['targets'].float()).sum(-1)
            loss = distance[hidden].sum() / denominator
            require(bool(torch.isfinite(loss)), 'Nonfinite masked reconstruction loss')
            loss.backward()
            loss_total += float(loss.detach())
            with torch.no_grad():
                visible_weights = counts * (valid & ~hidden)
                baseline = F.normalize((leaves.float() * visible_weights[..., None]).sum(1), dim=-1)
                baseline_total += float((1 - (baseline[:, None] * output['targets']).sum(-1))[hidden].sum()) / denominator
                norms = output['root'].float().norm(dim=-1)
                root_norm_min = min(root_norm_min, float(norms.min()))
                root_norm_max = max(root_norm_max, float(norms.max()))
                root_sum += output['root'].detach().float().sum(0)
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, cfg['clip'], error_if_nonfinite=True)
        rate = optimizer.param_groups[0]['lr']
        optimizer.step()
        scheduler.step()
        work.update(scheduled)
        for span in spans:
            identifier = span['document_id']
            observed.add(identifier)
            coverage[identifier] = _merge_interval(coverage.get(identifier, []), span['start_token'], span['end_token'])
        final_step = step
        journal(out, cfg, 'learning.jsonl', {'attempt_id': attempt, 'step': step, 'cosine_distance': loss_total,
            'visible_pool_target_distance': baseline_total, 'gradient_norm_before_clip': float(gradient_norm),
            'root_norm_min': root_norm_min, 'root_norm_max': root_norm_max,
            'root_mean_norm': float((root_sum / len(spans)).norm()), 'learning_rate': rate,
            'completed_work': scheduled, 'attempt_seconds': time.perf_counter() - started})
        if step % cfg['checkpoint_every'] == 0 or step == endpoint:
            pointer = checkpoint(step)
    if final_step > step0 and final_step % cfg['checkpoint_every'] and final_step != endpoint:
        pointer = checkpoint(final_step)
    complete = final_step == cfg['steps']
    if complete:
        save(out / 'selection.json', {'schema': SCHEMA, 'schedule_completed': True,
            'resolved_sha256': resolved_sha, 'step': final_step, 'checkpoint': pointer,
            'scientific_native': cfg['mode'] == 'admitted_native', 'readout': cfg['readout'],
            'selection_policy': 'fixed completed endpoint; retrieval utility must be evaluated separately'})
    result = {'schema': SCHEMA, 'run_id': cfg['run_id'], 'step': final_step,
        'schedule_completed': complete, 'reason': reason, 'checkpoint': pointer, 'work': dict(work),
        'observed_documents': len(observed), 'unique_represented_source_tokens': _covered_tokens(coverage),
        'attempt_wall_seconds': time.perf_counter() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated(cfg['device']) if cuda else 0,
        'scientific_native': cfg['mode'] == 'admitted_native', 'held_out_quality_claim': False}
    journal(out, cfg, 'attempts.jsonl', {'event': 'finish', 'attempt_id': attempt, **result})
    save(out / 'result.json', result)
    return result


def load_composer_selection(selection_pin, expected_interface, *, operational=False):
    path = Path(selection_pin['path']).absolute()
    require(path.name == 'selection.json' and path.resolve().is_relative_to((AREA / 'runs').resolve()), 'Wrong selection namespace')
    selected = json.loads(read_pin(selection_pin))
    out = path.parent
    resolved_payload, resolved_pin = guarded_bytes(out / 'resolved.json')
    require(selected['schema'] == SCHEMA and selected['resolved_sha256'] == resolved_pin['sha256']
            and selected['schedule_completed'] is True, 'Incomplete or changed selection')
    resolved = json.loads(resolved_payload)
    cfg = resolve_config(resolved['config'])
    require((operational and cfg['mode'] == 'constructed_operational')
            or (not operational and cfg['mode'] == 'admitted_native'), 'Operational/scientific export boundary differs')
    require(resolved['implementations'] == implementations(), 'Producer implementation changed')
    require(selected['scientific_native'] == (cfg['mode'] == 'admitted_native')
            and selected['step'] == cfg['steps'] and resolved['interface'] == expected_interface, 'Export interface/endpoint differs')
    if cfg['mode'] == 'admitted_native':
        _, population, interface = load_source(cfg)
        require(population == resolved['population'] and interface == expected_interface, 'Native fitting lineage changed')
    state, export, _ = load_checkpoint(out, selected['checkpoint'], selected['resolved_sha256'])
    composer = {key.removeprefix('composer.'): value for key, value in state['model'].items() if key.startswith('composer.')}
    require(state['step'] == export['step'] == selected['step'] and export['schema'] == SCHEMA
            and export['resolved_sha256'] == selected['resolved_sha256'] and export['interface'] == expected_interface
            and export['architecture'] == cfg['architecture'] and export['readout'] == cfg['readout']
            and composer.keys() == export['composer'].keys()
            and all(torch.equal(value, export['composer'][key]) for key, value in composer.items()), 'Export is not the recovery composer')
    return composer, {'selection': selection_pin, 'readout': cfg['readout'], 'architecture': cfg['architecture'],
        'interface': expected_interface, 'work': state['work'], 'mode': cfg['mode'],
        'head_policy': 'composer only; mask vector and reconstruction decoder excluded'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-pin', required=True, help='JSON path/SHA256/bytes pin')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    config = json.loads(read_pin(json.loads(args.config_pin)))
    print(json.dumps(run(config, args.resume, args.stop_after), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
