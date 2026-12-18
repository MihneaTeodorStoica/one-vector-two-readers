"""Configured random-position pretraining of frozen-native-feature composers.

``run(config, resume=False, stop_after=None)`` or ``python
studies/phase2/pretrain.py --config FILE.json [--resume] [--stop-after UPDATE]``.
Required JSON keys: run_id, mode, train_documents (FeatureStore directory),
train_sources, population_reservation, training_regime (explicit provenance).
DEFAULTS is the remaining strict schema; no input paths are discovered.

Modes are deliberately separate:
* future_ranking: a root-only identical PredictionHead ranks frozen token-weighted
  future targets of 1/4 leaves after a natural visible 4/16/64/128-leaf prefix.
* teacher_alignment: root_alignment to a teacher_spans exact-original-token GTE
  cache. Set teacher_targets and span_lengths=[4,16]; no predictive head and no
  truncated 64/128-leaf teacher targets are permitted.
* span_contrastive: two disjoint, naturally contiguous views of one training
  document; both composer/head branches receive gradients. Other-family views
  are negatives, never pooled-leaf or artificial-concatenation substitutes.

kind accepts weighted, last, attention, transformer; recursive controls learned
roots. Weighted/last have the same fresh trained PredictionHead as learned roots
in both ranking modes. Transformer output residuals start at zero, as in the
native retrieval trainer. Composer and head learning rates are separate.

candidate_count defaults to 256 (1024 is supported); insufficient populations
raise instead of silently shrinking the pool. Sampling is source/content-family
balanced without replacement within a candidate pool. All known same-family
false negatives are masked. Unsupported natural lengths are reported, not made
by joining documents. Teacher alignment requires at least batch_size distinct
eligible documents; ranking requires candidate_count distinct eligible documents.
Optional train_document_ids names JSON with a unique document_ids list; entire
eligible content families are required and its file SHA256 is bound.

local/pretrain/RUN_ID holds immutable checkpoint generations with full optimizer,
scheduler, random and sampler state, composer-only exports, and atomic latest.json.
Checkpoint choice is fixed by selection_step (default the declared endpoint),
never by training loss or development feedback. selection.json is published only
when the entire declared schedule finishes; off-grid stops are recovery-only.
It is the authenticated initial_composer_checkpoint API for train_native.
No training/development retrieval projections are exported or inherited.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
_MODULE = Path(__file__).resolve().parent
if str(_MODULE) not in sys.path:
    sys.path.insert(0, str(_MODULE))


from encoding import BASE, digest
from native import FeatureStore
from retrieval import append_record, save, save_checkpoint
from teacher_spans import (TeacherStore, authenticate_implementations, cache_cost,
                           feature_interface, implementation_bindings,
                           local_output, select_document_ids, span_metadata, training_population)
from onevector.evaluate import collate
from onevector.models import build_model
from onevector.objectives import PredictionHead, root_alignment

REQUIRED = {'run_id', 'mode', 'train_documents', 'train_sources',
            'population_reservation', 'training_regime'}
DEFAULTS = {'kind': 'attention', 'recursive': False, 'hidden': 128, 'arity': 4,
            'head_hidden': 128, 'seed': 17, 'steps': 10000, 'batch_size': 32,
            'candidate_count': 256, 'span_lengths': [4, 16, 64, 128], 'horizons': [1, 4],
            'train_groups': None, 'train_document_ids': None, 'teacher_targets': None, 'composer_lr': 3e-4,
            'head_lr': 3e-4, 'weight_decay': .01, 'warmup': 500, 'min_lr_ratio': .1,
            'clip': 1., 'temperature': .07, 'checkpoint_every': 1000,
            'selection_step': None, 'document_microbatch': 8, 'device': 'cuda',
            'threads': 8, 'deterministic': True}
WORK_KEYS = ('optimizer_updates', 'anchor_presentations', 'candidate_presentations',
             'document_span_presentations', 'composer_root_presentations',
             'composer_leaf_presentations', 'frozen_target_leaf_presentations',
             'root_content_token_presentations', 'target_content_token_presentations',
             'represented_content_token_presentations', 'head_vector_presentations',
             'frozen_encoder_forward_calls')


def resolve_config(config):
    if not isinstance(config, dict):
        raise TypeError('Pretraining config must be a JSON object')
    unknown, missing = set(config) - REQUIRED - set(DEFAULTS), REQUIRED - set(config)
    if unknown or missing:
        raise ValueError(f'Unknown pretraining keys: {sorted(unknown)}; missing: {sorted(missing)}')
    cfg = json.loads(json.dumps(DEFAULTS | config, allow_nan=False))
    local_output('pretrain', cfg['run_id'])
    if cfg['mode'] not in {'future_ranking', 'teacher_alignment', 'span_contrastive'}:
        raise ValueError('mode must explicitly distinguish future_ranking, teacher_alignment, span_contrastive')
    if cfg['kind'] not in {'weighted', 'last', 'attention', 'transformer'}:
        raise ValueError('Unsupported composer kind')
    if type(cfg['recursive']) is not bool or type(cfg['deterministic']) is not bool:
        raise ValueError('recursive and deterministic must be booleans')
    if cfg['kind'] in {'weighted', 'last'} and cfg['recursive']:
        raise ValueError('weighted and last are explicitly flat controls')
    for key in ('hidden', 'arity', 'head_hidden', 'steps', 'batch_size', 'candidate_count',
                'checkpoint_every', 'document_microbatch', 'threads'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['arity'] < 2 or cfg['candidate_count'] < 2 or cfg['batch_size'] < 2:
        raise ValueError('arity/candidate_count/batch_size must be at least two')
    if cfg['mode'] != 'teacher_alignment' and cfg['batch_size'] > cfg['candidate_count']:
        raise ValueError('batch_size cannot exceed the configured candidate count')
    if cfg['kind'] == 'transformer' and cfg['hidden'] % 4:
        raise ValueError('Transformer hidden dimension must be divisible by four')
    if type(cfg['seed']) is not int or not 0 <= cfg['seed'] < 2 ** 32:
        raise ValueError('seed must lie in [0,2**32)')
    if type(cfg['warmup']) is not int or not 0 <= cfg['warmup'] <= cfg['steps']:
        raise ValueError('warmup must lie within the declared horizon')
    for key in ('composer_lr', 'head_lr', 'temperature', 'clip'):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (float, int)) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('weight_decay', 'min_lr_ratio'):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (float, int)) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if cfg['min_lr_ratio'] > 1:
        raise ValueError('min_lr_ratio cannot exceed one')
    for key, allowed in [('span_lengths', {4, 16, 64, 128}), ('horizons', {1, 4})]:
        values = cfg[key]
        if not isinstance(values, list) or not values or any(type(v) is not int or v not in allowed for v in values) or len(set(values)) != len(values):
            raise ValueError(f'{key} must be a nonempty unique subset of {sorted(allowed)}')
        cfg[key] = sorted(values)
    if cfg['mode'] == 'teacher_alignment':
        if not cfg['teacher_targets'] or not set(cfg['span_lengths']) <= {4, 16}:
            raise ValueError('GTE alignment requires teacher_targets and explicit span_lengths limited to [4,16]')
        if cfg['kind'] in {'weighted', 'last'}:
            raise ValueError('Direct teacher alignment has no trained head; fixed roots have no trainable parameters')
    elif cfg['teacher_targets'] is not None:
        raise ValueError('teacher_targets is exclusive to exact teacher_alignment')
    if not isinstance(cfg['training_regime'], str) or not cfg['training_regime'].strip():
        raise ValueError('training_regime must explicitly state the population/provenance regime')
    if not isinstance(cfg['device'], str) or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', cfg['device']):
        raise ValueError('device must be cpu, cuda, or cuda:N')
    if cfg['selection_step'] is None:
        cfg['selection_step'] = cfg['steps']
    if type(cfg['selection_step']) is not int or not 1 <= cfg['selection_step'] <= cfg['steps']:
        raise ValueError('selection_step must be fixed within the full declared horizon')
    for key in ('train_documents', 'population_reservation', 'teacher_targets', 'train_document_ids'):
        if cfg[key] is not None:
            cfg[key] = str(Path(cfg[key]).expanduser().resolve(strict=True))
    if not isinstance(cfg['train_sources'], list) or not cfg['train_sources'] or any(not isinstance(v, str) for v in cfg['train_sources']):
        raise ValueError('train_sources must explicitly list source strings')
    cfg['train_sources'] = sorted(cfg['train_sources'])
    if cfg['train_groups'] is not None:
        if not isinstance(cfg['train_groups'], list) or any(not isinstance(v, str) for v in cfg['train_groups']):
            raise ValueError('train_groups must be null or a list of family strings')
        cfg['train_groups'] = sorted(cfg['train_groups'])
    return cfg


class Pretrainer(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.composer = build_model(cfg['kind'], dim=dim, hidden=cfg['hidden'],
                                    arity=cfg['arity'], recursive=cfg['recursive'])
        if cfg['kind'] == 'transformer':
            nn.init.zeros_(self.composer.output_projection.weight)
            nn.init.zeros_(self.composer.output_projection.bias)
        # This head never becomes a native retrieval query/document projection.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed((cfg['seed'] + 104729) % (2 ** 32))
            self.head = PredictionHead(dim, cfg['head_hidden']) if cfg['mode'] != 'teacher_alignment' else nn.Identity()


def composer_interface(store, cfg):
    return {**feature_interface(store), 'kind': cfg['kind'], 'recursive': cfg['recursive'],
            'arity': cfg['arity'], 'hidden': cfg['hidden']}


def _depth(length, arity, recursive):
    if length == 1:
        return 0
    if not recursive:
        return 1
    depth = 0
    while length > 1:
        length = (length + arity - 1) // arity; depth += 1
    return depth


class SpanSampler:
    """Only metadata and the caller-owned RNG; all adaptive balance state resumes."""
    def __init__(self, rows, cfg, feature_sha, rng, teacher=None):
        self.cfg, self.feature_sha, self.rng = cfg, feature_sha, rng
        self.balance = Counter()
        self.teacher = teacher
        self.teacher_by_document = {}
        if teacher is not None:
            for value in teacher.rows:
                if value['actual_leaves'] in cfg['span_lengths']:
                    self.teacher_by_document.setdefault(value['document_id'], []).append(value)
        self.options = {}
        for row in rows:
            n = len(row['leaves'])
            if cfg['mode'] == 'future_ranking':
                options = [(length, horizon) for length in cfg['span_lengths'] for horizon in cfg['horizons'] if n >= length + horizon]
            elif cfg['mode'] == 'span_contrastive':
                options = [(length, 0) for length in cfg['span_lengths'] if n >= 2 * length]
            else:
                options = [(v['actual_leaves'], 0) for v in self.teacher_by_document.get(row['id'], [])]
            if options:
                self.options[row['id']] = sorted(set(options))
        self.rows = [row for row in rows if row['id'] in self.options]
        self.groups = {}
        for row in self.rows:
            self.groups.setdefault(row['source'], {}).setdefault(row['group'], []).append(row['id'])
        self.by_id = {row['id']: row for row in self.rows}
        required = cfg['batch_size'] if cfg['mode'] == 'teacher_alignment' else cfg['candidate_count']
        if len(self.rows) < required:
            raise ValueError(f'Need {required} distinct eligible natural documents, found {len(self.rows)}; no candidate-pool reduction is permitted')
        if cfg['mode'] != 'teacher_alignment' and len({r['group'] for r in self.rows}) < 2:
            raise ValueError('No genuine different-family negative population')

    def state_dict(self):
        return dict(self.balance)

    def load_state_dict(self, state):
        self.balance = Counter(state)

    def _balanced_choice(self, values, prefix):
        counts = [self.balance[f'{prefix}:{value}'] for value in values]
        best = min(counts)
        choices = [value for value, count in zip(values, counts) if count == best]
        value = choices[int(self.rng.integers(len(choices)))]
        self.balance[f'{prefix}:{value}'] += 1
        return value

    def documents(self, count):
        remaining = {source: {group: list(values) for group, values in groups.items()}
                     for source, groups in self.groups.items()}
        chosen = []
        for _ in range(count):
            available = remaining
            if (self.cfg['mode'] != 'teacher_alignment' and len(chosen) == count - 1 and
                len({self.by_id[value]['group'] for value in chosen}) == 1):
                first_group = self.by_id[chosen[0]]['group']
                available = {source: {group: values for group, values in groups.items() if group != first_group}
                             for source, groups in remaining.items()}
                available = {source: groups for source, groups in available.items() if groups}
            source = self._balanced_choice(list(available), 'source')
            group = self._balanced_choice(list(available[source]), f'family:{source}')
            values = remaining[source][group]
            i = int(self.rng.integers(len(values)))
            chosen.append(values.pop(i))
            if not values:
                del remaining[source][group]
            if not remaining[source]:
                del remaining[source]
        return chosen

    def _span(self, row, start, length, role):
        value = span_metadata(row, int(start), int(length), self.feature_sha)
        return {**value, 'requested_leaves': int(length), 'role': role,
                'composer_depth': _depth(int(length), self.cfg['arity'], self.cfg['recursive'])}

    def pair(self, identifier):
        row = self.by_id[identifier]; total = len(row['leaves'])
        options = self.options[identifier]
        encoded = [f'{length}/{horizon}' for length, horizon in options]
        choice = self._balanced_choice(encoded, 'length_horizon')
        length, horizon = map(int, choice.split('/'))
        if self.cfg['mode'] == 'teacher_alignment':
            values = [v for v in self.teacher_by_document[identifier] if v['actual_leaves'] == length]
            bins = sorted({v['position_bin'] for v in values})
            selected_bin = self._balanced_choice(bins, f'position:{choice}')
            values = [v for v in values if v['position_bin'] == selected_bin]
            target = values[int(self.rng.integers(len(values)))]
            return self._span(row, target['start_leaf'], length, 'aligned_root'), target
        if self.cfg['mode'] == 'future_ranking':
            limit = total - length - horizon
            ranges = []
            for bin_index in range(3):
                low = max(0, math.ceil(total * bin_index / 3 - length / 2))
                high = min(limit, math.ceil(total * (bin_index + 1) / 3 - length / 2) - 1)
                if low <= high:
                    ranges.append((('begin', 'middle', 'end')[bin_index], low, high))
            selected_bin = self._balanced_choice([v[0] for v in ranges], f'position:{choice}')
            _, low, high = next(v for v in ranges if v[0] == selected_bin)
            start = int(self.rng.integers(low, high + 1))
            visible = self._span(row, start, length, 'visible_prefix')
            future = self._span(row, start + length, horizon, 'frozen_future')
            visible['future_horizon_leaves'] = horizon
            future['future_horizon_leaves'] = horizon
            if visible['end_token'] != future['start_token']:
                raise ValueError('Future boundary must be strictly after all visible token IDs')
            return visible, future
        left = int(self.rng.integers(total - 2 * length + 1))
        right = int(self.rng.integers(left + length, total - length + 1))
        if self.rng.integers(2):
            left, right = right, left
        first = self._span(row, left, length, 'contrastive_anchor')
        second = self._span(row, right, length, 'contrastive_positive')
        if not (first['end_token'] <= second['start_token'] or second['end_token'] <= first['start_token']):
            raise ValueError('Contrastive positive views overlap')
        return first, second

    def batch(self):
        count = self.cfg['batch_size'] if self.cfg['mode'] == 'teacher_alignment' else self.cfg['candidate_count']
        identifiers = self.documents(count)
        pairs = [self.pair(identifier) for identifier in identifiers]
        anchors = [v[0] for v in pairs[:self.cfg['batch_size']]]
        targets = [v[1] for v in pairs]
        return anchors, targets

    def availability(self):
        result = {}
        for length in self.cfg['span_lengths']:
            counts = [r for r in self.rows if any(option[0] == length for option in self.options[r['id']])]
            result[str(length)] = {'eligible_documents': len(counts),
                                   'eligible_families': len({r['group'] for r in counts}),
                                   'by_source': dict(Counter(r['source'] for r in counts)),
                                   'supported': bool(counts)}
        return result


def compose_spans(composer, store, spans, device, microbatch):
    order = sorted(range(len(spans)), key=lambda i: spans[i]['actual_leaves'])
    outputs = []
    for start in range(0, len(order), microbatch):
        rows = []
        for index in order[start:start + microbatch]:
            span = spans[index]; row = store.by_id[span['document_id']]
            a, b = span['start_leaf'], span['end_leaf']
            rows.append({'leaves': row['leaves'][a:b], 'counts': row['counts'][a:b]})
        outputs.append(composer(*collate(rows, device)))
    values = torch.cat(outputs)
    return values[torch.tensor(np.argsort(order), device=device)]


def pooled_targets(store, spans, device):
    targets = []
    with torch.no_grad():
        for span in spans:
            row = store.by_id[span['document_id']]; a, b = span['start_leaf'], span['end_leaf']
            targets.append(F.normalize((row['leaves'][a:b].float() * row['counts'][a:b, None]).sum(0), dim=0))
        return torch.stack(targets).to(device).detach()


def ranking_loss(predictions, candidates, anchor_groups, candidate_groups, temperature):
    """Positive i is candidate i; mask all other known same-family candidates.

    Targets are NOT detached here: future callers explicitly freeze pooled
    targets; span-contrastive callers deliberately train both view branches.
    """
    if (predictions.ndim != 2 or candidates.ndim != 2 or predictions.shape[1] != candidates.shape[1] or
        len(predictions) != len(anchor_groups) or len(candidates) != len(candidate_groups) or
        len(predictions) > len(candidates) or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('Invalid ranking/positive candidate axes or temperature')
    if any(anchor_groups[i] != candidate_groups[i] for i in range(len(anchor_groups))):
        raise ValueError('Each aligned positive must retain its source content family')
    allowed = torch.tensor([[left != right or i == j for j, right in enumerate(candidate_groups)]
                            for i, left in enumerate(anchor_groups)], device=predictions.device)
    negatives = allowed.sum(1) - 1
    if not (negatives > 0).all():
        raise ValueError('Every anchor needs a real unmasked different-family negative')
    logits = F.normalize(predictions, dim=-1) @ F.normalize(candidates, dim=-1).T / temperature
    logits = logits.masked_fill(~allowed, -torch.inf)
    return F.cross_entropy(logits, torch.arange(len(predictions), device=predictions.device)), negatives, (~allowed).sum(1)


@torch.no_grad()
def geometry(vectors):
    values = vectors.detach().float()
    normalized = F.normalize(values, dim=-1)
    similarities = normalized @ normalized.T
    off_diagonal = similarities[~torch.eye(len(values), dtype=torch.bool, device=values.device)]
    return {'norm_min': float(values.norm(dim=1).min()), 'norm_max': float(values.norm(dim=1).max()),
            'mean_vector_norm': float(normalized.mean(0).norm()),
            'mean_coordinate_std': float(values.std(dim=0, unbiased=False).mean()),
            'off_diagonal_cosine_mean': float(off_diagonal.mean()),
            'off_diagonal_cosine_std': float(off_diagonal.std(unbiased=False))}


def _gradient_norm(parameters):
    return math.sqrt(sum(float(parameter.grad.detach().float().square().sum())
                         for parameter in parameters if parameter.grad is not None))


def _span_log(span):
    return {key: value for key, value in span.items() if key != 'target'}


def _work(anchors, targets, cfg):
    root_spans = anchors + (targets if cfg['mode'] == 'span_contrastive' else [])
    represented = anchors + targets
    counts = {key: 0 for key in WORK_KEYS}
    counts.update({'optimizer_updates': 1, 'anchor_presentations': len(anchors),
                   'candidate_presentations': len(targets), 'document_span_presentations': len(represented),
                   'composer_root_presentations': len(root_spans),
                   'composer_leaf_presentations': sum(s['actual_leaves'] for s in root_spans),
                   'frozen_target_leaf_presentations': sum(s['actual_leaves'] for s in targets) if cfg['mode'] == 'future_ranking' else 0,
                   'root_content_token_presentations': sum(s['content_tokens'] for s in root_spans),
                   'target_content_token_presentations': sum(s['content_tokens'] for s in targets),
                   'represented_content_token_presentations': sum(s['content_tokens'] for s in represented),
                   'head_vector_presentations': len(root_spans) if cfg['mode'] != 'teacher_alignment' else 0})
    return counts


def _read_jsonl(path):
    if not path.exists():
        return
    with path.open() as handle:
        for line in handle:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield None


def attempted_work(out):
    counts = {key: 0 for key in WORK_KEYS if key != 'optimizer_updates'}
    attempts, incomplete, scheduled = {}, 0, 0
    loading_seconds = 0.
    for row in _read_jsonl(out / 'work.jsonl'):
        if row is None:
            incomplete += 1; continue
        scheduled += 1
        for key in counts:
            counts[key] += row['work'][key]
        attempts[row['attempt_id']] = max(attempts.get(row['attempt_id'], 0.), row['attempt_seconds'])
    committed = 0
    for row in _read_jsonl(out / 'learning.jsonl'):
        if row is None:
            incomplete += 1; continue
        committed += 1
        attempts[row['attempt_id']] = max(attempts.get(row['attempt_id'], 0.), row['attempt_seconds'])
    for row in _read_jsonl(out / 'attempts.jsonl'):
        if row is None:
            incomplete += 1; continue
        attempts[row['attempt_id']] = max(attempts.get(row['attempt_id'], 0.), row.get('seconds', 0.))
        if row['event'] == 'start':
            loading_seconds += row['input_loading_seconds']
    return {'logged_scheduled_updates': scheduled, 'logged_completed_updates_including_rolled_back_attempts': committed,
            'scheduled_presentations_including_uncommitted_attempts': counts,
            'logged_attempt_seconds_lower_bound': sum(attempts.values()), 'incomplete_records': incomplete,
            'logged_input_loading_seconds': loading_seconds,
            'policy': 'work intents precede forwards; intents are scheduled work, not invented completed GPU work; completed logs include rolled-back attempts'}


def _covered_tokens(intervals):
    total = 0
    for values in intervals.values():
        end = -1
        for first, last in sorted(values):
            if last > end:
                total += last - max(first, end); end = last
    return total


def _merge_interval(values, first, last):
    result = []
    for a, b in values:
        if b < first:
            result.append((a, b))
        elif last < a:
            result.append((first, last)); first, last = a, b
        else:
            first, last = min(first, a), max(last, b)
    result.append((first, last))
    return result


def _checkpoint_manifest(out, pointer):
    generation = out / pointer['generation']
    root = out.resolve()
    if not generation.resolve().is_relative_to(root):
        raise ValueError('Checkpoint pointer escapes its run')
    path = generation / 'manifest.json'
    if digest(path) != pointer['manifest_sha256']:
        raise ValueError('Checkpoint generation manifest changed')
    manifest = json.loads(path.read_text())
    if manifest['resolved_sha256'] != digest(out / 'resolved.json'):
        raise ValueError('Checkpoint source/config binding changed')
    if manifest['schema'] != 'phase2_pretrain_checkpoint/1' or set(manifest['artifacts']) != {'checkpoint.pt', 'composer.pt'}:
        raise ValueError('Checkpoint generation schema/artifact axes differ')
    for name, expected in manifest['artifacts'].items():
        if name not in {'checkpoint.pt', 'composer.pt'} or digest(generation / name) != expected:
            raise ValueError('Checkpoint/composer generation changed')
    return generation, manifest


def _load_latest(out, bindings):
    if json.loads((out / 'resolved.json').read_text()) != bindings:
        raise ValueError('Pretraining resume input/source/config identity changed')
    pointer = json.loads((out / 'latest.json').read_text())
    generation, manifest = _checkpoint_manifest(out, pointer)
    state = torch.load(generation / 'checkpoint.pt', weights_only=False, map_location='cpu')
    if state['resolved_sha256'] != manifest['resolved_sha256'] or state['step'] != manifest['step']:
        raise ValueError('Checkpoint optimizer boundary differs from manifest')
    state['elapsed'] = manifest['elapsed_after_tensor_persistence']
    return state, pointer


def authenticate_composer_selection(selection_path, expected_interface, reservation_path):
    """Authenticate a completed pretrain selection; return composer state + identity.

    The explicit selection.json is the warmstart API. No predictive head is
    returned. The caller MUST load returned composer state with strict=True.
    """
    path = Path(selection_path).expanduser().resolve(strict=True)
    if path.name != 'selection.json' or not path.is_relative_to((BASE / 'local').resolve()):
        raise ValueError('initial_composer_checkpoint must explicitly name a Phase2-local pretrain selection.json')
    out = path.parent
    selection = json.loads(path.read_text())
    publication = out / selection['manifest']
    if not publication.resolve().is_relative_to(out) or digest(publication) != selection['manifest_sha256']:
        raise ValueError('Selected pretraining manifest changed')
    manifest = json.loads(publication.read_text())
    resolved = json.loads((out / 'resolved.json').read_text())
    if (manifest['schema'] != 'phase2_pretrained_composer/1' or not manifest['schedule_completed'] or
        manifest['resolved_sha256'] != digest(out / 'resolved.json') or
        manifest['step'] != resolved['config']['selection_step'] or
        manifest['completed_updates'] != resolved['config']['steps'] or
        manifest['interface'] != expected_interface or resolved['interface'] != expected_interface):
        raise ValueError('Pretrained composer schedule/encoder/dimension/kind/recursive/arity/hidden binding differs')
    authenticate_implementations(resolved['source_implementations'])
    if digest(Path(resolved['feature_directory']) / 'manifest.json') != resolved['feature_manifest_sha256']:
        raise ValueError('Pretraining feature manifest changed')
    # Recheck shards and full population identity, rather than trusting a hash of
    # an otherwise stale manifest whose constituent files could have changed.
    features = FeatureStore(resolved['feature_directory'])
    permitted = json.loads(Path(reservation_path).read_text())['permitted_training_input_sha256']
    if (features.manifest['identity']['input_sha256'] not in permitted or
        digest(Path(reservation_path)) != resolved['population_reservation_sha256'] or
        digest(Path(resolved['config']['population_reservation'])) != resolved['population_reservation_sha256']):
        raise ValueError('Pretraining population is not authenticated by the retrieval reservation')
    permitted_rows = training_population(features, reservation_path, resolved['config']['train_sources'], resolved['config']['train_groups'])
    if resolved['config']['train_document_ids'] is not None:
        if digest(Path(resolved['config']['train_document_ids'])) != resolved['train_document_ids_sha256']:
            raise ValueError('Explicit pretrained document population changed')
        select_document_ids(permitted_rows, resolved['config']['train_document_ids'])
    if resolved['config']['teacher_targets'] is not None:
        teacher = TeacherStore(resolved['config']['teacher_targets'], features, resolved['population_reservation_sha256'])
        if teacher.cost() != resolved['teacher_creation_cost']:
            raise ValueError('Exact teacher target/cost provenance changed')
    generation, checkpoint_manifest = _checkpoint_manifest(out, manifest['checkpoint_generation'])
    value = torch.load(generation / 'composer.pt', weights_only=False, map_location='cpu')
    checkpoint = torch.load(generation / 'checkpoint.pt', weights_only=False, map_location='cpu')
    if (value['interface'] != expected_interface or value['resolved_sha256'] != manifest['resolved_sha256'] or
        value['step'] != manifest['step'] or checkpoint_manifest['step'] != manifest['step'] or
        checkpoint['resolved_sha256'] != manifest['resolved_sha256'] or checkpoint['step'] != manifest['step']):
        raise ValueError('Selected composer tensor/checkpoint interface differs')
    composer_state = {key.removeprefix('composer.'): tensor for key, tensor in checkpoint['model'].items() if key.startswith('composer.')}
    if set(composer_state) != set(value['composer']) or any(not torch.equal(tensor, value['composer'][key]) for key, tensor in composer_state.items()):
        raise ValueError('Composer export does not match the authenticated training checkpoint')
    identity = {'selection_file': str(path), 'selection_sha256': digest(path),
                'manifest_file': str(publication), 'manifest_sha256': selection['manifest_sha256'],
                'checkpoint_sha256': checkpoint_manifest['artifacts']['checkpoint.pt'],
                'composer_sha256': checkpoint_manifest['artifacts']['composer.pt'],
                'resolved_sha256': manifest['resolved_sha256'], 'selected_step': manifest['step'],
                'pretraining_mode': resolved['config']['mode'], 'interface': expected_interface,
                'source_implementations': resolved['source_implementations'],
                'pretraining_input_sha256': features.manifest['identity']['input_sha256'],
                'feature_manifest_sha256': resolved['feature_manifest_sha256'],
                'population_reservation_sha256': resolved['population_reservation_sha256'],
                'train_document_ids_sha256': resolved['train_document_ids_sha256'],
                'train_sources': resolved['config']['train_sources'], 'train_groups': resolved['config']['train_groups'],
                'training_regime': resolved['config']['training_regime'],
                'total_pretraining_cost': manifest['total_pretraining_cost'],
                'head_policy': 'strict composer only; predictive head and all retrieval projections are never inherited'}
    return value['composer'], identity


def run(config, resume=False, stop_after=None):
    cfg = resolve_config(config)
    if type(resume) is not bool:
        raise ValueError('resume must be boolean')
    end = cfg['steps'] if stop_after is None else stop_after
    if type(end) is not int or not 1 <= end <= cfg['steps']:
        raise ValueError('stop_after must lie within the full declared schedule')
    if cfg['deterministic'] and cfg['device'].startswith('cuda'):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    load_start = time.perf_counter()
    torch.set_num_threads(cfg['threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(cfg['deterministic'])
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    store = FeatureStore(cfg['train_documents'])
    rows = training_population(store, cfg['population_reservation'], cfg['train_sources'], cfg['train_groups'])
    rows = select_document_ids(rows, cfg['train_document_ids'])
    feature_sha = digest(store.directory / 'manifest.json')
    reservation_sha = digest(Path(cfg['population_reservation']))
    teacher = TeacherStore(cfg['teacher_targets'], store, reservation_sha) if cfg['teacher_targets'] is not None else None
    sampler = SpanSampler(rows, cfg, feature_sha, rng, teacher)
    model = Pretrainer(cfg, store.manifest['dimension']).to(cfg['device'])
    composer_parameters = [p for p in model.composer.parameters() if p.requires_grad]
    head_parameters = [p for p in model.head.parameters() if p.requires_grad]
    parameters = composer_parameters + head_parameters
    groups = []
    if composer_parameters:
        groups.append({'params': composer_parameters, 'lr': cfg['composer_lr'], 'name': 'composer'})
    if head_parameters:
        groups.append({'params': head_parameters, 'lr': cfg['head_lr'], 'name': 'prediction_head'})
    if not parameters:
        raise ValueError('No trainable composer/head parameters')
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])
    def schedule(step):
        if step < cfg['warmup']:
            return (step + 1) / max(1, cfg['warmup'])
        fraction = (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])
        return cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * (1 + math.cos(math.pi * min(1., fraction))) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    bindings = {'schema': 'phase2_random_position_pretrain/1', 'config': cfg,
                'interface': composer_interface(store, cfg), 'feature_directory': str(store.directory.resolve()),
                'feature_manifest_sha256': feature_sha, 'population_reservation_sha256': reservation_sha,
                'input_sha256': store.manifest['identity']['input_sha256'],
                'train_document_ids_sha256': digest(Path(cfg['train_document_ids'])) if cfg['train_document_ids'] is not None else None,
                'source_implementations': implementation_bindings(['pretrain', 'teacher_spans', 'encoding', 'native',
                                                                   'retrieval', 'onevector.models', 'onevector.objectives', 'onevector.evaluate']),
                'eligible_document_ids': [r['id'] for r in sampler.rows], 'availability': sampler.availability(),
                'cache_creation_cost': cache_cost(store), 'teacher_creation_cost': teacher.cost() if teacher else None,
                'teacher_manifest_sha256': digest(teacher.directory / 'manifest.json') if teacher else None,
                'trainable_composer_parameters': sum(p.numel() for p in composer_parameters),
                'trainable_head_parameters': sum(p.numel() for p in head_parameters),
                'selection_policy': {'fixed_update': cfg['selection_step'], 'training_loss_used': False,
                                     'development_used': False, 'publish_only_after_schedule_completion': True},
                'runtime': {'torch': torch.__version__, 'numpy': np.__version__}}
    out = local_output('pretrain', cfg['run_id'])
    step0, elapsed, selected_generation = 0, 0., None
    counters = {key: 0 for key in WORK_KEYS}
    timing = {'sampling_seconds': 0., 'forward_loss_seconds': 0., 'backward_optimizer_seconds': 0.}
    observed_documents, observed_spans, covered = set(), set(), {}
    histogram = Counter()
    previous_pointer = None
    if resume:
        state, previous_pointer = _load_latest(out, bindings)
        step0 = state['step']
        if end < step0:
            raise ValueError('Requested endpoint precedes restored optimizer state')
        if end == step0:
            if end == cfg['steps']:
                authenticate_composer_selection(out / 'selection.json', bindings['interface'], cfg['population_reservation'])
            path = out / 'result.json'
            return json.loads(path.read_text()) if path.exists() and json.loads(path.read_text())['step'] == end else {'run_id': cfg['run_id'], 'step': end, 'status': 'unchanged_authenticated_resume'}
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['torch_rng'].cpu()); rng.bit_generator.state = state['numpy_generator']
        if cfg['device'].startswith('cuda'):
            torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        sampler.load_state_dict(state['sampler_balance'])
        elapsed, selected_generation = state['elapsed'], state['selected_generation']
        counters, timing = state['work'], state['timing']
        observed_documents, observed_spans = set(state['observed_documents']), set(state['observed_spans'])
        covered = state['covered_intervals']; histogram = Counter(state['span_histogram'])
        if selected_generation is not None:
            if 'manifest_sha256' not in selected_generation:
                selected_generation = {**selected_generation,
                                       'manifest_sha256': digest(out / selected_generation['generation'] / 'manifest.json')}
            _checkpoint_manifest(out, selected_generation)
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / 'resolved.json', bindings)
    loading_seconds = time.perf_counter() - load_start
    started, attempt = time.perf_counter(), uuid.uuid4().hex
    append_record(out / 'attempts.jsonl', {'event': 'start', 'attempt_id': attempt, 'restored_step': step0,
                  'restored_checkpoint': previous_pointer, 'input_loading_seconds': loading_seconds,
                  'started_unix_seconds': time.time(),
                  'rollback_policy': 'Only state through the authenticated recovery generation is canonical; all other logged attempts remain compute evidence'})
    if cfg['device'].startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(cfg['device'])
    resolved_sha = digest(out / 'resolved.json')

    def state_for(step):
        return {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'step': step, 'elapsed': elapsed + time.perf_counter() - started,
                'resolved_sha256': resolved_sha, 'selected_generation': selected_generation,
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'numpy_generator': rng.bit_generator.state,
                'sampler_balance': sampler.state_dict(), 'work': counters, 'timing': timing,
                'observed_documents': sorted(observed_documents), 'observed_spans': sorted(observed_spans),
                'covered_intervals': covered, 'span_histogram': dict(histogram), 'attempt_id': attempt}

    def checkpoint(step, select=False, publish=True):
        nonlocal selected_generation
        name = f'checkpoint_{step:08d}_{uuid.uuid4().hex}'
        directory = out / name; directory.mkdir(exist_ok=False)
        if select:
            # The manifest hash is filled after writing; state only needs the
            # generation name, so no recursive artifact/hash dependency exists.
            selected_generation = {'generation': name}
        save_checkpoint(directory / 'checkpoint.pt', state_for(step))
        save_checkpoint(directory / 'composer.pt', {'composer': model.composer.state_dict(),
                        'interface': bindings['interface'], 'resolved_sha256': resolved_sha, 'step': step})
        manifest = {'schema': 'phase2_pretrain_checkpoint/1', 'step': step, 'resolved_sha256': resolved_sha,
                    'artifacts': {name: digest(directory / name) for name in ('checkpoint.pt', 'composer.pt')},
                    'elapsed_after_tensor_persistence': elapsed + time.perf_counter() - started}
        save(directory / 'manifest.json', manifest)
        pointer = {'generation': name, 'manifest_sha256': digest(directory / 'manifest.json')}
        if select:
            selected_generation = pointer
        if publish:
            save(out / 'latest.json', pointer)
        return pointer

    if not resume:
        checkpoint(0)
    final_pointer = None
    for step in range(step0 + 1, end + 1):
        model.train(); sampling_start = time.perf_counter()
        anchors, targets = sampler.batch()
        work = _work(anchors, targets, cfg)
        timing['sampling_seconds'] += time.perf_counter() - sampling_start
        append_record(out / 'work.jsonl', {'step': step, 'attempt_id': attempt,
                      'attempt_seconds': time.perf_counter() - started, 'work': work,
                      'anchors': [_span_log(s) for s in anchors], 'candidates': [_span_log(s) for s in targets]})
        optimizer.zero_grad(set_to_none=True)
        forward_start = time.perf_counter()
        roots = compose_spans(model.composer, store, anchors, cfg['device'], cfg['document_microbatch'])
        predictions = model.head(roots)
        effective, masked = None, None
        if cfg['mode'] == 'future_ranking':
            candidates = pooled_targets(store, targets, cfg['device'])
        elif cfg['mode'] == 'span_contrastive':
            target_roots = compose_spans(model.composer, store, targets, cfg['device'], cfg['document_microbatch'])
            candidates = model.head(target_roots)
        else:
            candidates = torch.stack([s['target'] for s in targets]).to(cfg['device']).float().detach()
        if cfg['mode'] == 'teacher_alignment':
            loss = root_alignment(roots, candidates)
        else:
            loss, effective, masked = ranking_loss(predictions, candidates,
                         [s['group'] for s in anchors], [s['group'] for s in targets], cfg['temperature'])
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite pretraining objective')
        timing['forward_loss_seconds'] += time.perf_counter() - forward_start
        backward_start = time.perf_counter()
        loss.backward()
        composer_gradient, head_gradient = _gradient_norm(composer_parameters), _gradient_norm(head_parameters)
        gradient = float(nn.utils.clip_grad_norm_(parameters, cfg['clip'], error_if_nonfinite=True))
        optimizer.step(); scheduler.step()
        timing['backward_optimizer_seconds'] += time.perf_counter() - backward_start
        for key in counters:
            counters[key] += work[key]
        for span in anchors + targets:
            identifier = span['document_id']; observed_documents.add(identifier); observed_spans.add(span['span_id'])
            covered[identifier] = _merge_interval(covered.get(identifier, []), span['start_token'], span['end_token'])
            role = span.get('role', 'exact_teacher_target')
            for axis, value in [('length', span['actual_leaves']), ('position', span['position_bin']),
                                ('source', span['source']), ('depth', span.get('composer_depth', 0)),
                                ('start_leaf', span['start_leaf'])]:
                histogram[f'{role}/{axis}/{value}'] += 1
        pooled = pooled_targets(store, anchors, cfg['device'])
        record = {'step': step, 'attempt_id': attempt, 'attempt_seconds': time.perf_counter() - started,
                  'loss': float(loss.detach()), 'gradient_norm': gradient, 'composer_gradient_norm': composer_gradient,
                  'head_gradient_norm': head_gradient, 'clipped': gradient > cfg['clip'],
                  'next_update_lrs': {group['name']: lr for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr())},
                  'candidate_count': len(targets), 'effective_negative_counts': effective.tolist() if effective is not None else [],
                  'masked_same_family_counts': masked.tolist() if masked is not None else [],
                  'root_geometry': geometry(roots), 'prediction_geometry': geometry(predictions),
                  'root_pooled_cosine_mean': float((F.normalize(roots.detach(), dim=-1) * pooled).sum(1).mean()),
                  'work': work, 'canonical_work': dict(counters), 'timing': dict(timing),
                  'canonical_unique_documents': len(observed_documents), 'canonical_unique_spans': len(observed_spans),
                  'elapsed': elapsed + time.perf_counter() - started}
        append_record(out / 'learning.jsonl', record)
        is_selection = step == cfg['selection_step']
        if step % cfg['checkpoint_every'] == 0 or is_selection or step == end:
            final_pointer = checkpoint(step, select=is_selection, publish=step != cfg['steps'])

    completed = end == cfg['steps']
    append_record(out / 'attempts.jsonl', {'event': 'end', 'attempt_id': attempt, 'step': end,
                  'seconds': time.perf_counter() - started, 'checkpoint': final_pointer})
    cost = {'canonical_work': dict(counters), 'canonical_training_seconds': elapsed + time.perf_counter() - started,
            'canonical_section_seconds': dict(timing), 'this_attempt_input_loading_seconds': loading_seconds,
            'attempted_work': attempted_work(out), 'frozen_cache_creation': bindings['cache_creation_cost'],
            'exact_teacher_creation': bindings['teacher_creation_cost'],
            'cost_scope': 'full declared schedule including updates after the fixed selected checkpoint; shared cache/teacher costs separate; no inferred FLOPs'}
    selection_sha = None
    if completed:
        if selected_generation is None:
            raise ValueError('Full schedule finished without its predetermined checkpoint')
        if 'manifest_sha256' not in selected_generation:
            directory = out / selected_generation['generation']
            selected_generation = {**selected_generation, 'manifest_sha256': digest(directory / 'manifest.json')}
        _checkpoint_manifest(out, selected_generation)
        directory = out / f'selected_{cfg["selection_step"]:08d}_{uuid.uuid4().hex}'
        directory.mkdir(exist_ok=False)
        publication = {'schema': 'phase2_pretrained_composer/1', 'step': cfg['selection_step'],
                       'schedule_completed': True, 'completed_updates': cfg['steps'],
                       'resolved_sha256': resolved_sha, 'interface': bindings['interface'],
                       'checkpoint_generation': selected_generation, 'total_pretraining_cost': cost,
                       'selection_policy': bindings['selection_policy']}
        save(directory / 'manifest.json', publication)
        save(out / 'selection.json', {'manifest': str((directory / 'manifest.json').relative_to(out)),
                                     'manifest_sha256': digest(directory / 'manifest.json')})
        selection_sha = digest(out / 'selection.json')
    covered_count = _covered_tokens(covered)
    result = {'run_id': cfg['run_id'], 'mode': cfg['mode'], 'step': end,
              'status': 'completed' if completed else 'interrupted_for_resume_fixture',
              'selected_step': cfg['selection_step'] if completed else None, 'selection_sha256': selection_sha,
              'selection_file': str(out / 'selection.json') if completed else None,
              'resolved_sha256': resolved_sha, 'checkpoint': final_pointer,
              'unique_documents': len(observed_documents), 'unique_spans': len(observed_spans),
              'unique_content_groups': len({store.by_id[v]['group'] for v in observed_documents}),
              'unique_source_tokens_in_observed_documents': sum(store.by_id[v]['tokens'] for v in observed_documents),
              'unique_covered_content_tokens': covered_count,
              'repeated_represented_content_tokens': counters['represented_content_token_presentations'] - covered_count,
              'observed_documents_by_source': dict(Counter(store.by_id[v]['source'] for v in observed_documents)),
              'span_histogram': dict(histogram), 'availability': bindings['availability'], 'total_pretraining_cost': cost,
              'peak_gpu_bytes_this_attempt': torch.cuda.max_memory_allocated(cfg['device']) if cfg['device'].startswith('cuda') else None}
    save(out / 'result.json', result)
    if completed:
        # Publish the recovery boundary last. A crash before it replays from the
        # preceding optimizer generation; no equal-resume finalization mutates files.
        save(out / 'latest.json', final_pointer)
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
