"""Exact-original-token GTE span targets; never pooled-leaf surrogate teachers.

CLI: ``python studies/phase2/teacher_spans.py --config FILE.json [--resume]
[--stop-after N]``; Python: ``run(config, resume=False, stop_after=None)``.
Required JSON: run_id, canonical_documents (training JSONL), feature_cache,
population_reservation, train_sources. Optional keys/defaults are DEFAULTS.
Outputs are restricted to local/teacher_spans/RUN_ID. stop_after counts targets
in the immutable random plan, not optimization steps. No encoder is executed on
import. build_targets(config, encoder, ...) accepts an already-created *real*
NativeEncoder; run creates the pinned GTE encoder only when work is required.

The reservation must explicitly permit the canonical input SHA256 in
permitted_training_input_sha256. Every feature/canonical row must be training;
source and optional train_groups restrict the population further. Plans balance
supported lengths, sources, position bins and content families, without joining
documents. Counts define exact original token boundaries. All targets include
explicit leaf/token intervals, token-ID hashes and tokenizer/interface bindings.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid

import numpy as np
import torch
from torch.nn import functional as F
_MODULE = Path(__file__).resolve().parent
if str(_MODULE) not in sys.path:
    sys.path.insert(0, str(_MODULE))


from encoding import BASE, NativeEncoder, SPECS, digest
from native import FeatureStore
from retrieval import append_record, save, save_checkpoint

DEFAULTS = {'seed': 17, 'lengths': [4, 16], 'spans_per_length': 1024,
            'train_groups': None, 'device': 'cuda', 'precision': 'bf16',
            'batch_size': 4, 'shard_spans': 32, 'threads': 8}
REQUIRED = {'run_id', 'canonical_documents', 'feature_cache',
            'population_reservation', 'train_sources'}


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def local_output(area, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('run_id must be a single nontraversing namespace component')
    root = (BASE / 'local').resolve()
    out = root / area / run_id
    if not out.resolve().is_relative_to(root):
        raise ValueError('Output escapes the Phase2 local namespace')
    return out


def implementation_bindings(names):
    return {name: {'file': str(Path(importlib.import_module(name).__file__).resolve()),
                   'sha256': digest(Path(importlib.import_module(name).__file__))}
            for name in names}


def authenticate_implementations(bindings):
    for name, entry in bindings.items():
        if digest(Path(entry['file'])) != entry['sha256']:
            raise ValueError(f'Consumed implementation changed: {name}')


def feature_interface(store):
    identity = store.manifest['identity']
    return {'encoder': identity['encoder'], 'precision': identity['precision'],
            'dimension': store.manifest['dimension'],
            'model_commit': store.manifest.get('model_commit'),
            'leaf_content_tokens': store.manifest['leaf_content_tokens'],
            'document_length_policy': identity['document_length_policy'],
            'feature_schema': identity['schema'],
            'encoder_implementation_sha256': identity['code_sha256']}


def select_document_ids(rows, path):
    """Apply an explicit population without splitting eligible content families."""
    if path is None:
        return rows
    population = json.loads(Path(path).read_text())
    identifiers = population.get('document_ids')
    if (not isinstance(identifiers, list) or not identifiers or
        any(not isinstance(value, str) or not value for value in identifiers) or
        len(set(identifiers)) != len(identifiers)):
        raise ValueError('train_document_ids must contain a nonempty unique document_ids list')
    by_id = {row['id']: row for row in rows}
    selected = set(identifiers)
    if not selected <= set(by_id):
        raise ValueError('Explicit document IDs lie outside the eligible source/train population')
    groups = {by_id[value]['group'] for value in selected}
    if any(row['group'] in groups and row['id'] not in selected for row in rows):
        raise ValueError('Explicit population splits an eligible content family')
    return [by_id[value] for value in identifiers]


def training_population(store, reservation_path, sources, groups=None):
    """Authenticate an entirely train-only, full-natural-document population."""
    if not isinstance(sources, list) or not sources or any(not isinstance(v, str) or not v for v in sources) or len(set(sources)) != len(sources):
        raise ValueError('train_sources must explicitly list unique source names')
    if groups is not None and (not isinstance(groups, list) or not groups or
                               any(not isinstance(v, str) or not v for v in groups) or len(set(groups)) != len(groups)):
        raise ValueError('train_groups must be null or explicit unique content-family IDs')
    identity = store.manifest['identity']
    if identity['role'] != 'document' or identity['document_length_policy'] != 'all_tokens_independent_nonoverlapping_native_leaves':
        raise ValueError('Pretraining requires full independent natural-document leaf features')
    reservation = json.loads(Path(reservation_path).read_text())
    if identity['input_sha256'] not in reservation['permitted_training_input_sha256']:
        raise ValueError('Training population was not prospectively permitted')
    if any(row['split'] != 'train' for row in store.rows):
        raise ValueError('Nontraining/final rows are forbidden even when outside the requested source filter')
    width = store.manifest['leaf_content_tokens']
    for row in store.rows:
        counts = row['counts'].tolist()
        if (not row.get('group') or not row.get('source') or not row.get('text_sha256') or
            not counts or any(not math.isfinite(v) or int(v) != v or v <= 0 or v > width for v in counts) or
            any(v != width for v in counts[:-1]) or sum(counts) != row['tokens'] or
            row.get('encoded_tokens') != row['tokens'] or row.get('truncated_tokens') != 0):
            raise ValueError('Features lack exact, complete, natural document-token boundaries')
    selected = [row for row in store.rows if row['source'] in sources and
                (groups is None or row['group'] in groups)]
    if not selected or set(sources) != {row['source'] for row in selected}:
        raise ValueError('An explicitly requested training source is empty')
    if groups is not None and set(groups) != {row['group'] for row in selected}:
        raise ValueError('An explicitly requested training family is empty')
    # Optional stricter reservation axes are honored, never inferred from names.
    if 'permitted_training_sources' in reservation and not set(sources) <= set(reservation['permitted_training_sources']):
        raise ValueError('Source was not permitted by the reservation')
    if 'permitted_training_groups' in reservation and not {r['group'] for r in selected} <= set(reservation['permitted_training_groups']):
        raise ValueError('Content family was not permitted by the reservation')
    return selected


def position_bin(start, length, total):
    midpoint = (start + length / 2) / total
    return ('begin', 'middle', 'end')[min(2, int(midpoint * 3))]


def span_metadata(row, start, length, feature_sha256):
    end = start + length
    if type(start) is not int or type(length) is not int or length < 1 or start < 0 or end > len(row['leaves']):
        raise ValueError('Span lies outside its natural document')
    counts = row['counts'].tolist()
    token_start, token_end = int(sum(counts[:start])), int(sum(counts[:end]))
    value = {'document_id': row['id'], 'group': row['group'], 'source': row['source'],
             'text_sha256': row['text_sha256'], 'start_leaf': start, 'end_leaf': end,
             'actual_leaves': length, 'start_token': token_start, 'end_token': token_end,
             'content_tokens': token_end - token_start, 'document_tokens': row['tokens'],
             'document_leaves': len(row['leaves']), 'position_bin': position_bin(start, length, len(row['leaves'])),
             'feature_manifest_sha256': feature_sha256}
    value['span_id'] = json_hash(value)
    return value


def cache_cost(store):
    """Recorded creation work, not an inferred accelerator/FLOP measurement."""
    manifest = store.manifest
    segments = manifest.get('segments', [])
    return {'manifest_sha256': digest(store.directory / 'manifest.json'),
            'recorded_creation_seconds': sum(s.get('seconds', 0.) for s in segments),
            'recorded_shard_seconds': sum(s.get('seconds', 0.) for s in manifest['shards']),
            'document_content_tokens': sum(r['tokens'] for r in store.rows),
            'leaf_vectors': sum(len(r['leaves']) for r in store.rows),
            'creation_segments': segments,
            'cost_policy': 'shared frozen-cache creation cost recorded separately; add once per declared compute comparison'}


def resolve_config(config):
    if not isinstance(config, dict) or (set(config) - REQUIRED - set(DEFAULTS)) or (REQUIRED - set(config)):
        raise ValueError(f'Teacher config requires {sorted(REQUIRED)} and accepts only DEFAULTS options')
    cfg = json.loads(json.dumps(DEFAULTS | config, allow_nan=False))
    local_output('teacher_spans', cfg['run_id'])
    for key in ('spans_per_length', 'batch_size', 'shard_spans', 'threads'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if type(cfg['seed']) is not int or not 0 <= cfg['seed'] < 2 ** 32:
        raise ValueError('seed must lie in [0,2**32)')
    if (not isinstance(cfg['lengths'], list) or not cfg['lengths'] or
        any(type(v) is not int or v not in {4, 16} for v in cfg['lengths']) or len(set(cfg['lengths'])) != len(cfg['lengths'])):
        raise ValueError('Exact GTE teacher lengths must be a unique subset of [4,16]; 64/128 cannot fit')
    if cfg['precision'] not in {'fp32', 'bf16'} or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', cfg['device']):
        raise ValueError('Invalid teacher precision/device')
    if cfg['device'] == 'cpu' and cfg['precision'] != 'fp32':
        raise ValueError('CPU teacher execution requires fp32')
    for key in ('canonical_documents', 'feature_cache', 'population_reservation'):
        cfg[key] = str(Path(cfg[key]).expanduser().resolve(strict=True))
    cfg['lengths'] = sorted(cfg['lengths'])
    if not isinstance(cfg['train_sources'], list) or not cfg['train_sources'] or any(not isinstance(v, str) for v in cfg['train_sources']):
        raise ValueError('train_sources must explicitly list source strings')
    cfg['train_sources'] = sorted(cfg['train_sources'])
    if cfg['train_groups'] is not None:
        if not isinstance(cfg['train_groups'], list) or any(not isinstance(v, str) for v in cfg['train_groups']):
            raise ValueError('train_groups must be null or a list of family strings')
        cfg['train_groups'] = sorted(cfg['train_groups'])
    return cfg


def _plan(rows, cfg, feature_sha):
    # Enumerating starts (not vectors/token text) gives exact without-replacement
    # sampling and graceful exhaustion even for a small parent smoke population.
    rng = np.random.default_rng(cfg['seed'])
    result, availability = [], {}
    for length in cfg['lengths']:
        buckets = {}
        for row in rows:
            width = int(row['counts'][0])
            for start in range(len(row['leaves']) - length + 1):
                tokens = min(length * width, row['tokens'] - start * width)
                if tokens > 8190:
                    continue
                key = (row['source'], position_bin(start, length, len(row['leaves'])), row['group'])
                buckets.setdefault(key, []).append((row, start))
        available = sum(len(v) for v in buckets.values())
        availability[str(length)] = {'available_unique_spans': available,
                                      'requested_spans': cfg['spans_per_length'],
                                      'selected_spans': min(available, cfg['spans_per_length'])}
        for values in buckets.values():
            rng.shuffle(values)
        # Round-robin least-used available source/bin/family strata. The random
        # tiebreaks are all in the immutable plan, not re-sampled on resume.
        source_use, bin_use, family_use = Counter(), Counter(), Counter()
        for _ in range(min(available, cfg['spans_per_length'])):
            keys = list(buckets)
            scores = [(source_use[k[0]], bin_use[k[:2]], family_use[k]) for k in keys]
            best = min(scores)
            choices = [k for k, score in zip(keys, scores) if score == best]
            key = choices[int(rng.integers(len(choices)))]
            row, start = buckets[key].pop()
            if not buckets[key]:
                del buckets[key]
            result.append(span_metadata(row, start, length, feature_sha))
            source_use[key[0]] += 1; bin_use[key[:2]] += 1; family_use[key] += 1
    if not result:
        raise ValueError('No natural 4/16-leaf span fits the exact GTE teacher budget')
    # Interleave lengths while retaining balance within each requested length.
    ordered = []
    by_length = {length: [v for v in result if v['actual_leaves'] == length] for length in cfg['lengths']}
    for i in range(max(map(len, by_length.values()))):
        for length in cfg['lengths']:
            if i < len(by_length[length]):
                ordered.append(by_length[length][i])
    return ordered, availability


def tokenizer_binding(encoder):
    tokenizer = encoder.tokenizer
    if not getattr(tokenizer, 'is_fast', False):
        raise ValueError('Exact teacher cache requires the pinned serializable fast tokenizer')
    return {'model_id': encoder.spec.model_id, 'revision': encoder.spec.revision,
            'backend_sha256': text_hash(tokenizer.backend_tokenizer.to_str()),
            'class': type(tokenizer).__name__, 'cls_token_id': tokenizer.cls_token_id,
            'sep_token_id': tokenizer.sep_token_id, 'pad_token_id': tokenizer.pad_token_id,
            'document_prefix_ids': encoder.prefix_ids['document'],
            'leaf_content_tokens': encoder.leaf_content, 'max_total': encoder.spec.max_total}


def _authenticate_manifest(out, resolved, plan):
    manifest = json.loads((out / 'manifest.json').read_text())
    if manifest['resolved_sha256'] != digest(out / 'resolved.json') or json.loads((out / 'resolved.json').read_text()) != resolved:
        raise ValueError('Teacher resume source/config/cache identity changed')
    if manifest['plan_sha256'] != digest(out / 'plan.json') or json.loads((out / 'plan.json').read_text()) != plan:
        raise ValueError('Teacher random-span plan changed')
    completed = 0
    for entry in manifest['shards']:
        if entry['start'] != completed or digest(out / entry['file']) != entry['sha256']:
            raise ValueError('Teacher shard integrity/order changed')
        shard = torch.load(out / entry['file'], weights_only=False, mmap=True, map_location='cpu')
        if (shard['resolved_sha256'] != manifest['resolved_sha256'] or shard['plan_sha256'] != manifest['plan_sha256'] or
            shard['records'] != plan[completed:completed + entry['records']] or len(shard['vectors']) != entry['records']):
            raise ValueError('Teacher shard/plan identity differs')
        completed += entry['records']
    if manifest['completed'] != completed or manifest['complete'] != (completed == len(plan)):
        raise ValueError('Teacher completion boundary differs')
    return manifest


def build_targets(config, encoder=None, resume=False, stop_after=None):
    cfg = resolve_config(config)
    torch.set_num_threads(cfg['threads'])
    load_started = time.perf_counter()
    store = FeatureStore(cfg['feature_cache'])
    rows = training_population(store, cfg['population_reservation'], cfg['train_sources'], cfg['train_groups'])
    interface = feature_interface(store)
    if interface['encoder'] != asdict(SPECS['gte']) or interface['precision'] != cfg['precision']:
        raise ValueError('Exact teacher alignment supports only the same pinned GTE/precision as the leaf cache')
    if interface['encoder_implementation_sha256'] != digest(Path(importlib.import_module('encoding').__file__)):
        raise ValueError('Exact teacher requires the same native-encoding implementation as the frozen leaf cache')
    canonical_sha = digest(Path(cfg['canonical_documents']))
    if canonical_sha != store.manifest['identity']['input_sha256']:
        raise ValueError('Canonical source text differs from the authenticated leaf-cache input')
    feature_sha = digest(store.directory / 'manifest.json')
    plan, availability = _plan(rows, cfg, feature_sha)
    end = len(plan) if stop_after is None else stop_after
    if type(end) is not int or not 1 <= end <= len(plan):
        raise ValueError('Teacher stop_after must lie within the fixed target plan')
    out = local_output('teacher_spans', cfg['run_id'])
    resolved = {'schema': 'phase2_exact_gte_teacher/1', 'config': cfg,
                'canonical_sha256': canonical_sha, 'feature_manifest_sha256': feature_sha,
                'population_reservation_sha256': digest(Path(cfg['population_reservation'])),
                'interface': interface, 'availability': availability,
                'source_implementations': implementation_bindings(['teacher_spans', 'encoding', 'native', 'retrieval']),
                'cache_creation_cost': cache_cost(store),
                'policy': 'only exact original document token IDs; no decoded retokenization, no pooled-leaf teacher, no truncation'}
    if resume:
        manifest = _authenticate_manifest(out, resolved, plan)
        if end < manifest['completed']:
            raise ValueError('Teacher endpoint precedes the committed target generation')
        if end == manifest['completed']:
            return manifest
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / 'resolved.json', resolved)
        save(out / 'plan.json', plan)
        manifest = {'schema': resolved['schema'], 'resolved_sha256': digest(out / 'resolved.json'),
                    'plan_sha256': digest(out / 'plan.json'), 'shards': [], 'completed': 0,
                    'complete': False, 'tokenizer': None, 'committed_content_tokens': 0,
                    'committed_native_input_tokens': 0, 'committed_encoder_forward_calls': 0,
                    'committed_encoding_seconds': 0.}
        save(out / 'manifest.json', manifest)
    # No NativeEncoder/tokenizer is instantiated for a validated equal resume.
    started = time.perf_counter(); attempt = uuid.uuid4().hex
    append_record(out / 'attempts.jsonl', {'event': 'start', 'attempt_id': attempt,
                  'restored_targets': manifest['completed'], 'input_loading_seconds': started - load_started,
                  'started_unix_seconds': time.time()})
    if encoder is None:
        encoder = NativeEncoder('gte', device=cfg['device'], precision=cfg['precision'], trainable=False)
    if not isinstance(encoder, NativeEncoder) or asdict(encoder.spec) != interface['encoder']:
        raise ValueError('Teacher builder requires a real pinned GTE NativeEncoder')
    if (encoder.precision != cfg['precision'] or encoder.dimension != interface['dimension'] or
        encoder.leaf_content != interface['leaf_content_tokens'] or encoder.prefix_ids['document'] or
        encoder.model.config._commit_hash != interface['model_commit'] or
        any(parameter.requires_grad for parameter in encoder.parameters())):
        raise ValueError('Teacher model/interface/weights are not the frozen leaf-cache encoder')
    requested_device = torch.device(cfg['device'])
    if (encoder.device.type != requested_device.type or
        (requested_device.index is not None and encoder.device.index != requested_device.index)):
        raise ValueError('Provided teacher encoder executes on a different configured device')
    encoder.eval()
    tokenizer = tokenizer_binding(encoder)
    if manifest['tokenizer'] is not None and manifest['tokenizer'] != tokenizer:
        raise ValueError('Teacher tokenizer changed on resume')
    manifest['tokenizer'] = tokenizer
    needed = {span['document_id'] for span in plan[manifest['completed']:end]}
    tokens = {}
    by_id = {r['id']: r for r in rows}
    seen = set()
    encoded_ids = set()
    limit = store.manifest['identity']['limit']
    with Path(cfg['canonical_documents']).open() as handle:
        for line in handle:
            document = json.loads(line)
            if document['split'] != 'train' or document['id'] in seen:
                raise ValueError('Canonical teacher input has nontraining or duplicate documents')
            seen.add(document['id'])
            if not limit or len(seen) <= limit:
                encoded_ids.add(document['id'])
            if document['id'] not in needed:
                continue
            row = by_id[document['id']]
            if (document['source'] != row['source'] or document['group'] != row['group'] or
                text_hash(document['text']) != row['text_sha256']):
                raise ValueError('Canonical document/source/family differs from frozen features')
            ids = encoder.content_ids(document['text'])
            if len(ids) != row['tokens']:
                raise ValueError('Canonical tokenization and leaf-cache token counts differ')
            tokens[document['id']] = ids
    if set(tokens) != needed or encoded_ids != set(store.by_id):
        raise ValueError('Canonical and feature document axes differ')
    while manifest['completed'] < end:
        start = manifest['completed']; stop = min(end, start + cfg['shard_spans'])
        records = [dict(span) for span in plan[start:stop]]
        sequences = []
        token_hashes = []
        for span in records:
            ids = tokens[span['document_id']][span['start_token']:span['end_token']]
            if not ids or len(ids) != span['content_tokens'] or len(ids) > 8190:
                raise ValueError('Exact teacher span exceeds the native budget or changed token boundaries')
            sequences.append(ids); token_hashes.append(json_hash(ids))
        encoding_started = time.perf_counter()
        append_record(out / 'encoding.jsonl', {'event': 'start', 'attempt_id': attempt,
                      'start': start, 'stop': stop, 'span_ids': [r['span_id'] for r in records],
                      'content_tokens': sum(map(len, sequences)), 'attempt_seconds': encoding_started - started})
        with torch.inference_mode():
            vectors = encoder.frozen_vectors(sequences, role='document', batch_size=cfg['batch_size']).float().cpu()
        if vectors.shape != (len(records), interface['dimension']) or not torch.isfinite(vectors).all() or not (vectors.norm(dim=1) > 0).all():
            raise ValueError('Teacher returned invalid exact-span target vectors')
        elapsed = time.perf_counter() - encoding_started
        name = f'targets_{start:08d}_{uuid.uuid4().hex}.pt'
        save_checkpoint(out / name, {'resolved_sha256': manifest['resolved_sha256'],
                        'plan_sha256': manifest['plan_sha256'], 'records': records,
                        'token_ids_sha256': token_hashes, 'tokenizer': tokenizer,
                        'vectors': F.normalize(vectors, dim=-1)})
        entry = {'file': name, 'sha256': digest(out / name), 'start': start,
                 'records': len(records), 'content_tokens': sum(map(len, sequences)),
                 'native_input_tokens': sum(len(v) + 2 for v in sequences),
                 'encoder_forward_calls': math.ceil(len(records) / cfg['batch_size']), 'encoding_seconds': elapsed}
        manifest['shards'].append(entry)
        manifest['completed'] = stop; manifest['complete'] = stop == len(plan)
        for key, field in [('committed_content_tokens', 'content_tokens'),
                           ('committed_native_input_tokens', 'native_input_tokens'),
                           ('committed_encoder_forward_calls', 'encoder_forward_calls'),
                           ('committed_encoding_seconds', 'encoding_seconds')]:
            manifest[key] += entry[field]
        save(out / 'manifest.json', manifest)
        append_record(out / 'encoding.jsonl', {'event': 'committed', 'attempt_id': attempt,
                      'start': start, 'stop': stop, 'shard': name, 'attempt_seconds': time.perf_counter() - started})
    append_record(out / 'attempts.jsonl', {'event': 'end', 'attempt_id': attempt,
                  'step': manifest['completed'], 'seconds': time.perf_counter() - started})
    return manifest


def run(config, resume=False, stop_after=None):
    return build_targets(config, resume=resume, stop_after=stop_after)


class TeacherStore:
    """Authenticate immutable exact-span targets against an existing FeatureStore."""
    def __init__(self, directory, features, reservation_sha256):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        self.resolved = json.loads((self.directory / 'resolved.json').read_text())
        plan = json.loads((self.directory / 'plan.json').read_text())
        self.manifest = _authenticate_manifest(self.directory, self.resolved, plan)
        if not self.manifest['complete'] or self.resolved['schema'] != 'phase2_exact_gte_teacher/1':
            raise ValueError('Exact teacher cache is incomplete/unsupported')
        if (self.resolved['feature_manifest_sha256'] != digest(features.directory / 'manifest.json') or
            self.resolved['interface'] != feature_interface(features) or
            self.resolved['interface']['encoder'] != asdict(SPECS['gte']) or
            self.resolved['population_reservation_sha256'] != reservation_sha256):
            raise ValueError('Teacher source/cache/encoder/reservation binding differs')
        if digest(Path(self.resolved['config']['canonical_documents'])) != self.resolved['canonical_sha256']:
            raise ValueError('Exact teacher canonical source changed')
        authenticate_implementations(self.resolved['source_implementations'])
        self.rows, self.by_id = [], {}
        for entry in self.manifest['shards']:
            value = torch.load(self.directory / entry['file'], weights_only=False, mmap=True, map_location='cpu')
            if value['tokenizer'] != self.manifest['tokenizer'] or len(value['token_ids_sha256']) != len(value['records']):
                raise ValueError('Teacher tokenizer/token identities differ')
            for metadata, vector, token_sha in zip(value['records'], value['vectors'], value['token_ids_sha256']):
                row = features.by_id[metadata['document_id']]
                expected = span_metadata(row, metadata['start_leaf'], metadata['actual_leaves'], self.resolved['feature_manifest_sha256'])
                if (metadata != expected or metadata['content_tokens'] > 8190 or metadata['actual_leaves'] not in {4, 16} or
                    not isinstance(token_sha, str) or len(token_sha) != 64 or metadata['span_id'] in self.by_id or
                    vector.shape != (features.manifest['dimension'],) or not torch.isfinite(vector).all() or vector.norm() <= 0):
                    raise ValueError('Teacher exact-span metadata/target differs')
                target = {**metadata, 'token_ids_sha256': token_sha, 'target': vector}
                self.rows.append(target); self.by_id[metadata['span_id']] = target

    def cost(self):
        return {'manifest_sha256': digest(self.directory / 'manifest.json'),
                'resolved_sha256': digest(self.directory / 'resolved.json'),
                'content_tokens': self.manifest['committed_content_tokens'],
                'native_input_tokens': self.manifest['committed_native_input_tokens'],
                'encoder_forward_calls': self.manifest['committed_encoder_forward_calls'],
                'encoding_seconds': self.manifest['committed_encoding_seconds'],
                'attempted_work': teacher_attempted_work(self.directory)}


def teacher_attempted_work(directory):
    directory = Path(directory)
    result = {'logged_scheduled_target_presentations': 0, 'logged_scheduled_content_tokens': 0,
              'logged_attempt_seconds_lower_bound': 0., 'logged_input_loading_seconds': 0., 'incomplete_records': 0}
    attempts = {}
    for name in ('encoding.jsonl', 'attempts.jsonl'):
        path = directory / name
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    result['incomplete_records'] += 1; continue
                if name == 'encoding.jsonl' and row['event'] == 'start':
                    result['logged_scheduled_target_presentations'] += row['stop'] - row['start']
                    result['logged_scheduled_content_tokens'] += row['content_tokens']
                if name == 'attempts.jsonl' and row['event'] == 'start':
                    result['logged_input_loading_seconds'] += row['input_loading_seconds']
                attempts[row['attempt_id']] = max(attempts.get(row['attempt_id'], 0.), row.get('attempt_seconds', row.get('seconds', 0.)))
    result['logged_attempt_seconds_lower_bound'] = sum(attempts.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(Path(args.config).read_text()), args.resume, args.stop_after)), flush=True)


if __name__ == '__main__':
    main()
