"""Phase2 current-weight E5 adaptation and matched frozen-encoder controls.

Entrypoints: ``run(config: dict)`` and ``python studies/phase2/adapt_encoder.py
--config FILE.json``. Required JSON keys are run_id, train_documents,
train_queries, dev_documents, dev_queries, train_sources, dev_sources, and
population_reservation. Both fitting input hashes and every training source
must be prospectively admitted before constructing the native model.
Every input path is supplied by the caller. See DEFAULTS and resolve_config for
the complete, strict configuration schema; resume and stop_after are invocation
controls, not changes to the declared optimization/selection schedule.

Outputs live exclusively in local/adapt_encoder/<run_id> beneath this module.
latest.json atomically names an immutable, authenticated recovery generation;
selection.json authenticates the canonical selected checkpoint, scores, metric,
and inputs. Only predetermined evaluation updates are selectable. An equal
resume endpoint is a validated, read-only no-op; a backward endpoint is an error.

Documents use ALL ordinary tokens in independent, nonoverlapping native E5
passage leaves. Queries use the native query prefix per supported block; the
default full_native_blocks policy preserves all tokens. Explicit alternative
length policies retain source/encoded/truncated counts. Only authoritative separate
query files supply supervision. Token IDs may be retained; current-weight
embeddings are never cached between losses/evaluations. Ordinary accumulation
adds gradients from independent candidate pools, NOT cross-batch negatives.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import date
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint as activation_checkpoint
import transformers

# Also support loading run() through a file/module import from the project root.
BASE = Path(__file__).resolve().parent
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))
from encoding import NativeEncoder, SPECS, digest
from native import NativeRanker, native_metrics, _minimum_negative_cover
from retrieval import Projection, append_record, save, save_checkpoint, validate_selection
from onevector.models import build_model


SOURCES = frozenset({'mldr_en', 'fiqa', 'narrativeqa', 'ecthr_pcr', 'qasper_retrospective'})
REQUIRED = frozenset({'run_id', 'train_documents', 'train_queries', 'dev_documents',
                      'dev_queries', 'train_sources', 'dev_sources', 'population_reservation'})
DEFAULTS = {
    'encoder': 'e5', 'mode': 'selected_last_layer', 'kind': 'weighted',
    'precision': 'bf16', 'device': 'cuda', 'seed': 17, 'threads': 8,
    'hidden': 128, 'head_hidden': 128, 'steps': 200,
    'query_batch_size': 4, 'candidate_count': 16,
    'leaf_microbatch_size': 4, 'query_microbatch_size': 4,
    'dev_document_batch_size': 8, 'gradient_accumulation_steps': 1,
    'encoder_lr': 2e-5, 'composer_lr': 3e-4, 'head_lr': 3e-4,
    'weight_decay': .01, 'warmup': 20, 'min_lr_ratio': .1,
    'temperature': .05, 'clip': 1., 'eval_every': 50, 'eval_steps': None,
    'checkpoint_every': 50, 'initial_evaluation': True,
    'query_length_policy': 'full_native_blocks',
    'max_train_document_tokens': 0,
    'train_missing_positive_policy': 'error', 'dev_missing_positive_policy': 'error',
    'provided_negatives_per_query': 0,
    'train_document_splits': ['train'], 'dev_document_splits': ['train', 'dev'],
    'dev_population': 'diagnostic_subset', 'dev_native_manifest': None,
    'source_manifests': [], 'activation_checkpointing': False, 'deterministic': True,
}
CONTROLS = frozenset({'resume', 'stop_after'})
COUNTERS = ('query_presentations', 'document_presentations', 'document_content_tokens',
            'document_leaves', 'query_source_tokens', 'query_encoded_tokens',
            'query_truncated_tokens', 'native_input_tokens', 'native_forward_calls',
            'positive_edge_presentations', 'candidate_masked_pairs')


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _normalise(value):
    return ' '.join(value.casefold().split())


def resolve_config(config):
    """Return effective immutable config and validated per-invocation controls.

    native development manifests, when requested, must have scope
    'complete_native_development', document_sha256, query_sha256,
    document_count, and query_count matching the supplied files/population.
    source_manifests is a list of additional provenance files to authenticate.
    No implicit file discovery, data limits, or default data paths exist.
    """
    if not isinstance(config, dict):
        raise TypeError('Configuration must be a JSON object')
    unknown = set(config) - REQUIRED - set(DEFAULTS) - CONTROLS
    missing = REQUIRED - set(config)
    if unknown or missing:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}; missing: {sorted(missing)}')
    cfg = {**DEFAULTS, **{key: value for key, value in config.items() if key not in CONTROLS}}
    cfg = json.loads(json.dumps(cfg, allow_nan=False))
    if not isinstance(cfg['run_id'], str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', cfg['run_id']):
        raise ValueError('run_id must be one nontraversing namespace component')
    if cfg['encoder'] != 'e5' or cfg['mode'] not in {'frozen', 'selected_last_layer', 'full'}:
        raise ValueError('Only pinned E5-base-v2 with frozen, selected_last_layer or full mode is supported')
    if cfg['kind'] not in {'weighted', 'attention', 'transformer'}:
        raise ValueError('kind must be weighted, attention, or transformer (all flat)')
    if cfg['precision'] not in {'fp32', 'bf16'}:
        raise ValueError('precision must be fp32 or bf16')
    if not isinstance(cfg['device'], str) or not re.fullmatch(r'cpu|cuda(?::[0-9]+)?', cfg['device']):
        raise ValueError('device must be cpu, cuda, or cuda:N')
    if cfg['device'] == 'cpu' and cfg['precision'] != 'fp32':
        raise ValueError('CPU execution requires explicitly declared fp32 precision')
    positive_ints = ('threads', 'hidden', 'head_hidden', 'steps', 'query_batch_size',
                     'candidate_count', 'leaf_microbatch_size', 'query_microbatch_size',
                     'dev_document_batch_size', 'gradient_accumulation_steps', 'eval_every',
                     'checkpoint_every')
    for key in positive_ints:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('seed', 'warmup', 'max_train_document_tokens', 'provided_negatives_per_query'):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    if cfg['seed'] >= 2 ** 32 or cfg['warmup'] > cfg['steps'] or cfg['candidate_count'] < 2:
        raise ValueError('Invalid seed, warmup horizon, or candidate count')
    for key in ('encoder_lr', 'composer_lr', 'head_lr', 'temperature', 'clip'):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key in ('weight_decay', 'min_lr_ratio'):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError(f'{key} must be finite and nonnegative')
    if cfg['min_lr_ratio'] > 1:
        raise ValueError('min_lr_ratio cannot exceed one')
    for key in ('initial_evaluation', 'activation_checkpointing', 'deterministic'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if cfg['kind'] == 'transformer' and cfg['hidden'] % 4:
        raise ValueError('Transformer hidden dimension must be divisible by four')
    for key in ('train_sources', 'dev_sources'):
        values = cfg[key]
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values) or len(values) != len(set(values)) or not set(values) <= SOURCES:
            raise ValueError(f'{key} must explicitly list unique allowed Phase2 sources')
        cfg[key] = sorted(values)
    for key in ('train_document_splits', 'dev_document_splits'):
        values = cfg[key]
        allowed = {'train'} if key.startswith('train') else {'train', 'dev'}
        if not isinstance(values, list) or not values or not all(isinstance(v, str) for v in values) or len(values) != len(set(values)) or not set(values) <= allowed:
            raise ValueError(f'Invalid {key}; confirmation inputs are never admitted')
        cfg[key] = sorted(values)
    if cfg['query_length_policy'] not in {'full_native_blocks', 'truncate_to_native_budget', 'error_on_long'}:
        raise ValueError('Unsupported query_length_policy')
    for key in ('train_missing_positive_policy', 'dev_missing_positive_policy'):
        if cfg[key] not in {'error', 'exclude_query'}:
            raise ValueError(f'{key} must be error or exclude_query')
    if cfg['dev_population'] not in {'diagnostic_subset', 'complete_native_development'}:
        raise ValueError('dev_population must explicitly name diagnostic_subset or complete_native_development')
    if (cfg['dev_population'] == 'complete_native_development') != (cfg['dev_native_manifest'] is not None):
        raise ValueError('Only complete_native_development requires a dev_native_manifest')
    paths = ('train_documents', 'train_queries', 'dev_documents', 'dev_queries', 'population_reservation')
    for key in paths:
        if not isinstance(cfg[key], str) or not cfg[key]:
            raise ValueError(f'{key} must be an explicit path')
        cfg[key] = str(Path(cfg[key]).expanduser().resolve(strict=True))
        if not Path(cfg[key]).is_file():
            raise ValueError(f'{key} is not a file')
    if cfg['train_queries'] == cfg['dev_queries']:
        raise ValueError('Training and development require separate authoritative query files')
    if not isinstance(cfg['source_manifests'], list) or not all(isinstance(v, str) and v for v in cfg['source_manifests']):
        raise ValueError('source_manifests must list explicit provenance paths')
    cfg['source_manifests'] = sorted({str(Path(p).expanduser().resolve(strict=True))
                                    for p in cfg['source_manifests']} | {cfg['population_reservation']})
    if cfg['dev_native_manifest'] is not None:
        cfg['dev_native_manifest'] = str(Path(cfg['dev_native_manifest']).expanduser().resolve(strict=True))
    if cfg['eval_steps'] is None:
        cfg['eval_steps'] = sorted({1, cfg['steps'], *range(cfg['eval_every'], cfg['steps'] + 1, cfg['eval_every'])})
    else:
        values = cfg['eval_steps']
        if not isinstance(values, list) or not values or any(type(v) is not int or not 1 <= v <= cfg['steps'] for v in values) or len(set(values)) != len(values):
            raise ValueError('eval_steps must be unique updates within the full declared horizon')
        cfg['eval_steps'] = sorted(set(values) | {cfg['steps']})
    resume = config.get('resume', False)
    endpoint = config.get('stop_after', cfg['steps'])
    if type(resume) is not bool or type(endpoint) is not int or not 1 <= endpoint <= cfg['steps']:
        raise ValueError('resume must be boolean; stop_after must lie within the declared schedule')
    return cfg, resume, endpoint


@dataclass
class Record:
    data: dict
    sequences: list
    source_tokens: int
    truncated_tokens: int = 0
    normalised_query: str = ''
    known_positive_ids: frozenset = field(default_factory=frozenset)

    @property
    def id(self):
        return self.data['id']

    def metadata(self):
        return {**self.data, 'source_tokens': self.source_tokens,
                'encoded_tokens': sum(map(len, self.sequences)),
                'truncated_tokens': self.truncated_tokens, 'leaves': len(self.sequences),
                'counts': list(map(len, self.sequences)),
                **({'known_positive_ids': sorted(self.known_positive_ids)} if self.normalised_query else {})}


def _string_ids(value, label, nonempty=False):
    if not isinstance(value, list) or (nonempty and not value) or not all(isinstance(v, str) and v for v in value) or len(set(value)) != len(value):
        raise ValueError(f'{label} must be a list of unique nonempty string IDs')
    return value


def _iso_date(value, label):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError(f'{label} requires a top-level canonical ISO date')
    return date.fromisoformat(value).toordinal()


def _load_records(path, encoder, role, sources, splits, cfg, training=False):
    records, excluded, seen = [], [], set()
    with Path(path).open() as handle:
        for line_number, line in enumerate(handle, 1):
            row = json.loads(line)
            label = f'{path}:{line_number}'
            if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not row['id']:
                raise ValueError(f'{label}: invalid record ID')
            if row['id'] in seen:
                raise ValueError(f'{label}: duplicate ID {row["id"]}')
            seen.add(row['id'])
            native_readonly = (not training and row.get('fit_admission') is False
                               and row.get('role') == ('native_candidate_only' if role == 'document' else 'native_official_query_only')
                               and (role == 'document' or row.get('split') in splits and row.get('split') != 'train'))
            if row.get('fit_admission') is False and (training or role == 'query' and row.get('split') == 'train'):
                raise ValueError(f'{label}: readonly native evaluation text cannot enter fitting')
            if (row.get('source') not in sources or row.get('eligible') is False
                    or not native_readonly and (row.get('eligible') is not True or row.get('split') not in splits)):
                raise ValueError(f'{label}: input is not the explicit fitting or readonly native evaluation population')
            text = row.get('text')
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'{label}: empty/nontext content')
            metadata = {key: row[key] for key in ('id', 'source', 'split', 'date', 'source_document_id', 'role', 'fit_admission') if key in row}
            metadata['group'] = row.get('group', row['id'])
            if not isinstance(metadata['group'], str) or not metadata['group']:
                raise ValueError(f'{label}: invalid content group')
            metadata['text_sha256'] = _text_hash(text)
            metadata['normalized_text_sha256'] = _text_hash(_normalise(text))
            if row['source'] == 'ecthr_pcr':
                _iso_date(row.get('date'), label)
            ids = encoder.content_ids(text)  # Explicitly truncation=False in NativeEncoder.
            if not ids:
                raise ValueError(f'{label}: native tokenizer returned no ordinary tokens')
            if role == 'document':
                if training and cfg['max_train_document_tokens'] and len(ids) > cfg['max_train_document_tokens']:
                    excluded.append({**metadata, 'source_tokens': len(ids), 'leaves': math.ceil(len(ids) / encoder.leaf_content),
                                     'reason': 'explicit_max_train_document_tokens_before_query_filter_and_sampling'})
                    continue
                sequences = encoder.sequences(ids, 'document', cfg['query_length_policy'])
                records.append(Record(metadata, sequences, len(ids)))
                continue
            for key in ('positive_ids', 'selected_negative_ids', 'excluded_ids'):
                metadata[key] = _string_ids(row.get(key, []), f'{label}/{key}', key == 'positive_ids')
            if row['source'] == 'ecthr_pcr':
                source_id = row.get('source_document_id')
                if not isinstance(source_id, str) or not source_id or source_id not in metadata['excluded_ids']:
                    raise ValueError(f'{label}: legal query must explicitly exclude its source judgment')
            grades = row.get('positive_grades', {})
            if not isinstance(grades, dict) or any(pid not in metadata['positive_ids'] or type(grade) is not int or grade < 1 for pid, grade in grades.items()):
                raise ValueError(f'{label}: invalid positive relevance grades')
            if grades:
                metadata['positive_grades'] = grades
            sequences = encoder.sequences(ids, 'query', cfg['query_length_policy'])
            records.append(Record(metadata, sequences, len(ids), len(ids) - sum(map(len, sequences)), _normalise(text),
                                  frozenset(metadata['positive_ids'])))
    if not records:
        raise ValueError(f'No usable {role} records in {path}')
    return records, excluded


def admissible(query, document):
    """Task/source, self, and strictly-prior-date constraints precede ALL logits/top-k."""
    q, d = query.data, document.data
    if q['source'] != d['source'] or document.id == q.get('source_document_id') or document.id == query.id or document.id in q['excluded_ids']:
        return False
    return q['source'] != 'ecthr_pcr' or d['date'] < q['date']


class Corpus:
    def __init__(self, documents):
        self.rows = documents
        self.by_id = {r.id: r for r in documents}
        self.position = {r.id: i for i, r in enumerate(documents)}
        self.sources = np.asarray([r.data['source'] for r in documents])
        self.dates = np.asarray([_iso_date(r.data['date'], r.id) if r.data['source'] == 'ecthr_pcr' else 0 for r in documents])
        self.groups = np.asarray([r.data['group'] for r in documents])

    def mask(self, query):
        value = self.sources == query.data['source']
        if query.data['source'] == 'ecthr_pcr':
            value &= self.dates < _iso_date(query.data['date'], query.id)
        for identifier in [query.id, query.data.get('source_document_id'), *query.data['excluded_ids']]:
            position = self.position.get(identifier)
            if position is not None:
                value[position] = False
        return value

    def training_mask(self, query):
        allowed = self.mask(query)
        positive_groups = {self.by_id[identifier].data['group'] for identifier in query.known_positive_ids
                           if identifier in self.by_id}
        siblings = np.isin(self.groups, list(positive_groups))
        for identifier in query.known_positive_ids:
            position = self.position.get(identifier)
            if position is not None:
                siblings[position] = False
        return allowed & ~siblings


def _prepare_queries(queries, corpus, policy, augment_wording):
    known = {}
    if augment_wording:
        for query in queries:
            known.setdefault((query.data['source'], query.normalised_query), set()).update(query.data['positive_ids'])
    kept, excluded = [], []
    for query in queries:
        augmented = known[(query.data['source'], query.normalised_query)] if augment_wording else set()
        query.known_positive_ids = frozenset(query.data['positive_ids']) | frozenset(
            identifier for identifier in augmented
            if identifier in corpus.by_id and admissible(query, corpus.by_id[identifier]))
        reasons = []
        for identifier in sorted(query.known_positive_ids):
            document = corpus.by_id.get(identifier)
            if document is None:
                reasons.append({'positive_id': identifier, 'reason': 'positive_absent_from_supplied_or_explicitly_length_filtered_corpus'})
            elif not admissible(query, document):
                reasons.append({'positive_id': identifier, 'reason': 'positive_violates_source_self_exclusion_or_strict_chronology'})
        if augment_wording and not reasons and corpus.training_mask(query).sum() <= len(query.known_positive_ids):
            reasons.append({'reason': 'no_admissible_known_nonpositive_candidate'})
        if reasons:
            exclusion = {'query_id': query.id, 'source': query.data['source'],
                         'positive_ids_unchanged': query.data['positive_ids'],
                         'known_positive_ids': sorted(query.known_positive_ids), 'reasons': reasons}
            if policy == 'error':
                raise ValueError(f'Full-query exclusion would be required; configure exclude_query explicitly: {exclusion}')
            excluded.append(exclusion)
        else:
            kept.append(query)
    if not kept:
        raise ValueError('No complete-positive queries survive the explicit query policy')
    return kept, excluded


def _select_encoder(encoder, mode):
    if getattr(encoder.model.config, 'model_type', None) != 'bert':
        raise ValueError('E5 adaptation requires an actual BERT backbone, not a guessed layer layout')
    candidates = [(name, module) for name, module in encoder.model.named_modules()
                  if isinstance(module, nn.ModuleList) and (name == 'encoder.layer' or name.endswith('.encoder.layer'))]
    if len(candidates) != 1:
        raise ValueError(f'Expected exactly one BERT encoder.layer ModuleList: {[name for name, _ in candidates]}')
    name, layers = candidates[0]
    if len(layers) != encoder.model.config.num_hidden_layers or not len(layers):
        raise ValueError('Discovered BERT layer count differs from native model config')
    for layer in layers:
        if not all(hasattr(layer, attr) for attr in ('attention', 'intermediate', 'output')):
            raise ValueError('Discovered ModuleList does not contain validated BERT encoder blocks')
    encoder.model.requires_grad_(False)
    if mode == 'frozen':
        selected_modules = []
    elif mode == 'selected_last_layer':
        layers[-1].requires_grad_(True)
        selected_modules = [f'{name}.{len(layers) - 1}']
    else:
        # NativeEncoder consumes last_hidden_state, never the unused BERT pooler.
        root = name[:-len('encoder.layer')]
        embeddings = dict(encoder.model.named_modules()).get(root + 'embeddings')
        if embeddings is None:
            raise ValueError('Full BERT mode requires discovered native embeddings')
        embeddings.requires_grad_(True)
        layers.requires_grad_(True)
        selected_modules = [root + 'embeddings', name]
    selected = [key for key, value in encoder.model.named_parameters() if value.requires_grad]
    if (mode != 'frozen' and not selected) or any(not any(key.startswith(module + '.') for module in selected_modules) for key in selected):
        raise ValueError('Encoder trainable-parameter selection is empty or outside the declared blocks')
    return {'mode': mode, 'layer_container': name, 'layer_count': len(layers),
            'selected_modules': selected_modules, 'selected_parameter_names': selected,
            'selected_parameters': sum(p.numel() for p in encoder.model.parameters() if p.requires_grad),
            'unused_pooler': 'frozen and excluded even in full mode',
            'encoder_dropout': 'disabled for frozen and trainable blocks; eval mode does not disable gradients'}


class AdaptRanker(nn.Module):
    """One shared current-weight encoder; document composition receives no query."""
    def __init__(self, encoder, cfg):
        super().__init__()
        self.encoder = encoder
        self.cfg = cfg
        self.query_head = Projection(encoder.dimension, cfg['head_hidden'])
        self.document_head = Projection(encoder.dimension, cfg['head_hidden'])
        # Initialize identical heads before architecture-dependent composer RNG draws.
        self.composer = build_model(cfg['kind'], dim=encoder.dimension, hidden=cfg['hidden'], recursive=False)
        if cfg['kind'] == 'transformer':
            nn.init.zeros_(self.composer.output_projection.weight)
            nn.init.zeros_(self.composer.output_projection.bias)
        self.to(encoder.device)

    def train(self, mode=True):
        super().train(mode)
        # Stable frozen lower states and matched, explicitly disabled native dropout.
        self.encoder.model.eval()
        return self

    def _native(self, sequences, role, size):
        values = []
        for start in range(0, len(sequences), size):
            chunk = sequences[start:start + size]
            if self.training and self.cfg['activation_checkpointing']:
                # Non-reentrant checkpointing retains parameter gradients even when
                # inputs are integer token lists and lower-layer weights are frozen.
                values.append(activation_checkpoint(lambda chunk=chunk: self.encoder(chunk, role),
                                                    use_reentrant=False, preserve_rng_state=True))
            else:
                values.append(self.encoder(chunk, role))
        return torch.cat(values)

    def documents(self, rows):
        sequences = [leaf for row in rows for leaf in row.sequences]
        # Sorting affects execution/padding only; restore genuine document/leaf order.
        order = sorted(range(len(sequences)), key=lambda index: len(sequences[index]), reverse=True)
        encoded = self._native([sequences[index] for index in order], 'document', self.cfg['leaf_microbatch_size'])
        inverse = torch.as_tensor(np.argsort(order), device=encoded.device)
        encoded = encoded.index_select(0, inverse)
        sizes = [len(row.sequences) for row in rows]
        leaves = pad_sequence(encoded.split(sizes), batch_first=True)
        counts = pad_sequence([torch.tensor(list(map(len, row.sequences)), dtype=encoded.dtype, device=encoded.device)
                               for row in rows], batch_first=True)
        mask = torch.arange(leaves.shape[1], device=encoded.device)[None, :] < torch.tensor(sizes, device=encoded.device)[:, None]
        return self.document_head(self.composer(leaves, counts, mask))

    def queries(self, rows):
        sequences = [block for row in rows for block in row.sequences]
        encoded = self._native(sequences, 'query', self.cfg['query_microbatch_size'])
        sizes = [len(row.sequences) for row in rows]
        roots = []
        for row, blocks in zip(rows, encoded.split(sizes), strict=True):
            counts = blocks.new_tensor(list(map(len, row.sequences)))
            roots.append(F.normalize((blocks * counts[:, None]).sum(0), dim=-1))
        return self.query_head(torch.stack(roots))


def _parameter_groups(model, cfg):
    modules = {'encoder': model.encoder, 'composer': model.composer,
               'query_head': model.query_head, 'document_head': model.document_head}
    rates = {'encoder': cfg['encoder_lr'], 'composer': cfg['composer_lr'],
             'query_head': cfg['head_lr'], 'document_head': cfg['head_lr']}
    named = {group: [(f'{group}.{name}', parameter) for name, parameter in module.named_parameters() if parameter.requires_grad]
             for group, module in modules.items()}
    groups = [{'params': [p for _, p in values], 'lr': rates[group], 'name': group}
              for group, values in named.items() if values]
    if len({id(p) for group in groups for p in group['params']}) != sum(len(group['params']) for group in groups):
        raise ValueError('Shared encoder parameters must appear exactly once in the optimizer')
    return named, groups


def _tensor_bytes(tensor):
    return memoryview(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).cast('B')


def _weights_hash(named):
    value = hashlib.sha256()
    for name, parameter in named:
        value.update(name.encode() + b'\0' + str(parameter.dtype).encode() + str(tuple(parameter.shape)).encode())
        value.update(_tensor_bytes(parameter))
    return value.hexdigest()


def _weight_changes(named, initial):
    result = {}
    for group, parameters in named.items():
        squares, changed_elements, changed_tensors = 0., 0, 0
        for name, parameter in parameters:
            now = parameter.detach().cpu()
            before = initial[name]
            changed = int(torch.count_nonzero(now != before))
            changed_elements += changed
            changed_tensors += int(changed > 0)
            squares += float(torch.linalg.vector_norm(now - before, dtype=torch.float64)) ** 2
        result[group] = {'changed_elements': changed_elements, 'changed_tensors': changed_tensors,
                         'l2_from_initial': math.sqrt(squares), 'sha256': _weights_hash(parameters),
                         'parameters': sum(p.numel() for _, p in parameters)}
    return result


def _gradient_stats(named):
    result = {}
    for group, parameters in named.items():
        gradients = [p.grad for _, p in parameters if p.grad is not None]
        norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in gradients]))) if gradients else 0.
        if not math.isfinite(norm):
            raise FloatingPointError(f'Nonfinite {group} gradients')
        result[group] = {'norm_before_clip': norm, 'tensors_with_grad': len(gradients),
                         'trainable_tensors': len(parameters)}
        if parameters and not gradients:
            raise RuntimeError(f'Trainable {group} is disconnected from the current loss')
    return result


def _sample_batch(queries, corpus, cfg, rng):
    positions = rng.choice(len(queries), cfg['query_batch_size'], replace=False)
    selected = [queries[int(index)] for index in positions]
    candidate_ids = set().union(*(query.known_positive_ids for query in selected))
    provided = {}
    allowed_union = np.zeros(len(corpus.rows), dtype=bool)
    allowed_masks = {}
    for query in selected:
        allowed = corpus.training_mask(query)
        allowed_masks[query.id] = allowed
        allowed_union |= corpus.mask(query)
        options = sorted({identifier for identifier in query.data['selected_negative_ids']
                          if identifier in corpus.by_id and identifier not in query.known_positive_ids
                          and allowed[corpus.position[identifier]]})
        number = min(cfg['provided_negatives_per_query'], len(options))
        chosen = [options[int(i)] for i in rng.choice(len(options), number, replace=False)] if number else []
        provided[query.id] = chosen
        candidate_ids.update(chosen)
    negative = np.asarray([allowed_masks[query.id] for query in selected]).copy()
    for i, query in enumerate(selected):
        for identifier in query.known_positive_ids:
            negative[i, corpus.position[identifier]] = False
    cover = _minimum_negative_cover(negative, {corpus.position[identifier] for identifier in candidate_ids},
                                    max(len(selected), cfg['candidate_count'] - len(candidate_ids)), rng)
    candidate_ids.update(corpus.rows[index].id for index in cover)
    remaining = [int(index) for index in np.flatnonzero(allowed_union) if corpus.rows[int(index)].id not in candidate_ids]
    needed = max(0, cfg['candidate_count'] - len(candidate_ids))
    if needed > len(remaining):
        raise ValueError('candidate_count exceeds this actual query batch\'s union of legal source/temporal candidates')
    if needed:
        candidate_ids.update(corpus.rows[remaining[int(i)]].id for i in rng.choice(len(remaining), needed, replace=False))
    ordered = sorted(candidate_ids)
    candidates = [corpus.by_id[ordered[int(i)]] for i in rng.permutation(len(ordered))]
    allowed = np.asarray([[allowed_masks[query.id][corpus.position[document.id]] for document in candidates]
                          for query in selected], dtype=bool)
    positives = np.asarray([[document.id in query.known_positive_ids for document in candidates] for query in selected], dtype=bool)
    if not positives.any(1).all() or not (allowed & ~positives).any(1).all() or (positives & ~allowed).any():
        raise ValueError('Sampler did not preserve complete positives and at least one admissible nonpositive per query')
    return selected, candidates, allowed, positives, provided


def contrastive_loss(queries, documents, allowed, positives, temperature):
    if queries.ndim != 2 or documents.ndim != 2 or allowed.shape != positives.shape or tuple(allowed.shape) != (len(queries), len(documents)):
        raise ValueError('Candidate, admissibility, and positive axes differ')
    if (positives & ~allowed).any() or not positives.any(1).all() or not (allowed & ~positives).any(1).all():
        raise ValueError('Each query needs complete admissible positives and a legal known-nonpositive')
    logits = queries @ documents.T / temperature
    masked = logits.masked_fill(~allowed, -torch.inf)
    loss = (torch.logsumexp(masked, 1) - torch.logsumexp(masked.masked_fill(~positives, -torch.inf), 1)).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite multi-positive contrastive loss')
    hit = positives.gather(1, masked.argmax(1, keepdim=True)).float().mean()
    return loss, float(hit.detach())


def _exposure(queries, documents, encoder, cfg, positives=0, masked=0):
    leaves = sum(len(row.sequences) for row in documents)
    document_tokens = sum(row.source_tokens for row in documents)
    query_tokens = sum(sum(map(len, row.sequences)) for row in queries)
    query_blocks = sum(len(row.sequences) for row in queries)
    return {'query_presentations': len(queries), 'document_presentations': len(documents),
            'document_content_tokens': document_tokens, 'document_leaves': leaves,
            'query_source_tokens': sum(row.source_tokens for row in queries),
            'query_encoded_tokens': query_tokens,
            'query_truncated_tokens': sum(row.truncated_tokens for row in queries),
            'native_input_tokens': document_tokens + leaves * (2 + len(encoder.prefix_ids['document'])) + query_tokens + query_blocks * (2 + len(encoder.prefix_ids['query'])),
            'native_forward_calls': math.ceil(leaves / cfg['leaf_microbatch_size']) + math.ceil(query_blocks / cfg['query_microbatch_size']),
            'positive_edge_presentations': int(positives), 'candidate_masked_pairs': int(masked)}


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _memory(device):
    return ({'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated(device),
             'peak_reserved_gpu_bytes': torch.cuda.max_memory_reserved(device)} if device.type == 'cuda'
            else {'peak_allocated_gpu_bytes': None, 'peak_reserved_gpu_bytes': None})


def _save_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


@torch.inference_mode()
def evaluate(model, corpus, queries, cfg, record_work, step):
    """Reencode current-weight documents ONCE, independently of all queries."""
    model.eval()
    start = time.perf_counter()
    documents = []
    for position in range(0, len(corpus.rows), cfg['dev_document_batch_size']):
        rows = corpus.rows[position:position + cfg['dev_document_batch_size']]
        record_work('eval_document_batch_start', step=step, document_ids=[row.id for row in rows])
        documents.append(model.documents(rows).cpu())
        record_work('eval_document_batch_complete', step=step,
                    document_ids=[row.id for row in rows],
                    exposure=_exposure([], rows, model.encoder, cfg))
    document_vectors = torch.cat(documents)
    _sync(model.encoder.device)
    indexing_seconds = time.perf_counter() - start
    query_start = time.perf_counter()
    projected = []
    for position in range(0, len(queries), cfg['query_microbatch_size']):
        rows = queries[position:position + cfg['query_microbatch_size']]
        record_work('eval_query_batch_start', step=step, query_ids=[row.id for row in rows])
        projected.append(model.queries(rows).cpu())
        record_work('eval_query_batch_complete', step=step, query_ids=[row.id for row in rows],
                    exposure=_exposure(rows, [], model.encoder, cfg))
    query_vectors = torch.cat(projected)
    _sync(model.encoder.device)
    query_seconds = time.perf_counter() - query_start
    search_start = time.perf_counter()
    scores = (query_vectors @ document_vectors.T).numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite current-weight development scores')
    ranker = NativeRanker([row.id for row in corpus.rows])
    runs, allowed_counts = {}, {}
    for query, score in zip(queries, scores):
        allowed = corpus.mask(query)
        # Never remove or replace an official/qrel positive during ranking.
        if not all(allowed[corpus.position[pid]] for pid in query.data['positive_ids']):
            raise ValueError(f'Development positives became inadmissible: {query.id}')
        runs[query.id] = ranker.top(score, allowed, cutoff=1000)
        allowed_counts[query.id] = int(allowed.sum())
    summary = native_metrics([query.data for query in queries], runs)
    summary.update({'optimizer_step': step, 'population': cfg['dev_population'],
                    'candidate_policy': 'supplied corpus; same-source, explicit self/exclusions and date<query.date masks BEFORE ranking; all qrels retained',
                    'document_count': len(corpus.rows), 'admissible_candidate_counts': allowed_counts,
                    'current_weight_document_index_count': len(corpus.rows),
                    'query_independent_index': True, 'indexing_seconds': indexing_seconds,
                    'query_encoding_seconds': query_seconds,
                    'search_and_metric_seconds': time.perf_counter() - search_start,
                    'total_seconds': time.perf_counter() - start,
                    'query_source_tokens': sum(q.source_tokens for q in queries),
                    'query_encoded_tokens': sum(sum(map(len, q.sequences)) for q in queries),
                    'query_truncated_tokens': sum(q.truncated_tokens for q in queries),
                    **_memory(model.encoder.device)})
    return summary, scores, document_vectors.numpy(), query_vectors.numpy()


def _safe_artifact(out, name):
    path = (out / name).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file():
        raise ValueError(f'Invalid run artifact: {name}')
    return path


def _selection(out, name, expected_hash=None):
    path = _safe_artifact(out, name)
    if expected_hash is not None and digest(path) != expected_hash:
        raise ValueError('Selected-generation manifest changed')
    selection = json.loads(path.read_text())
    if selection['resolved_sha256'] != digest(out / 'resolved.json'):
        raise ValueError('Selected resolved input identity changed')
    resolved = json.loads((out / 'resolved.json').read_text())
    if selection['input_generation_sha256'] != resolved['input_generation_sha256'] or selection['population_sha256'] != digest(out / 'population.json'):
        raise ValueError('Selected population/input generation changed')
    for filename, expected in selection['artifacts'].items():
        if digest(_safe_artifact(out, filename)) != expected:
            raise ValueError(f'Selected artifact changed: {filename}')
    return selection


def _attempted_work(out):
    """Completed forward/backward units only; partial crashes are lower bounds."""
    totals = {'train': {key: 0 for key in COUNTERS}, 'development': {key: 0 for key in COUNTERS}}
    seconds, incomplete, started_batches, completed_batches = {}, 0, 0, 0
    for filename in ('attempts.jsonl', 'work.jsonl', 'learning.jsonl'):
        path = out / filename
        if not path.exists():
            continue
        with path.open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    incomplete += 1
                    continue
                attempt = row.get('attempt_id')
                if attempt is not None:
                    seconds[attempt] = max(seconds.get(attempt, 0.), float(row.get('attempt_seconds', 0.)))
                if filename != 'work.jsonl':
                    continue
                if row['event'] == 'train_batch_start':
                    started_batches += 1
                if row['event'] == 'train_batch_complete':
                    completed_batches += 1
                if 'exposure' in row and row['event'].endswith('_complete'):
                    scope = 'train' if row['event'].startswith('train_') else 'development'
                    for key in COUNTERS:
                        totals[scope][key] += row['exposure'][key]
    return {'completed_attempted_work_lower_bound': totals,
            'logged_attempt_seconds_lower_bound': sum(seconds.values()),
            'train_batch_starts': started_batches, 'train_batch_completions': completed_batches,
            'incomplete_json_records': incomplete,
            'accounting_limit': 'Includes completed replayed/failed-attempt units. A crash inside an uncompleted or unlogged unit can have additional unmeasured work. Activation-checkpoint recomputations and padding are excluded from logical token/forward exposure counts.'}


def _runtime(device):
    native_module = importlib.import_module('native')
    return {'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'transformers': transformers.__version__,
            'ir_measures': native_module.ir_measures.__version__, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def run(config):
    """Execute or exactly resume a fully source-/input-/native-model-bound run."""
    invoked = time.perf_counter()
    cfg, resume, endpoint = resolve_config(config)
    out = BASE / 'local/adapt_encoder' / cfg['run_id']
    if resume and not out.is_dir():
        raise FileNotFoundError(out)
    if not resume and out.exists():
        raise FileExistsError(f'Fresh runs never overwrite a namespace: {out}')
    input_paths = {key: cfg[key] for key in ('train_documents', 'train_queries', 'dev_documents', 'dev_queries')}
    inputs = {key: {'path': path, 'sha256': digest(Path(path))} for key, path in input_paths.items()}
    reservation = json.loads(Path(cfg['population_reservation']).read_text())
    if (not {inputs[key]['sha256'] for key in ('train_documents', 'train_queries')}
            <= set(reservation.get('permitted_training_input_sha256', []))
            or not set(cfg['train_sources']) <= set(reservation.get('permitted_training_sources', []))):
        raise ValueError('Live adaptation requires prospectively admitted fitting hashes and training sources')
    manifests = {path: digest(Path(path)) for path in cfg['source_manifests']}
    if cfg['dev_native_manifest'] is not None:
        manifests[cfg['dev_native_manifest']] = digest(Path(cfg['dev_native_manifest']))
        declaration = json.loads(Path(cfg['dev_native_manifest']).read_text())
        expected_identity = {'scope': cfg['dev_population'],
                             'document_sha256': inputs['dev_documents']['sha256'],
                             'query_sha256': inputs['dev_queries']['sha256']}
        if any(declaration.get(key) != value for key, value in expected_identity.items()):
            raise ValueError('Native development identity differs before model construction')
    implementations = {name: digest(Path(importlib.import_module(name).__file__))
                       for name in ('encoding', 'native', 'retrieval', 'onevector.models', 'onevector.artifacts', 'onevector.evaluate')}
    implementations['adapt_encoder'] = digest(Path(__file__))
    # Reject changed inputs/source before constructing or executing the native model.
    previous = json.loads((out / 'resolved.json').read_text()) if resume else None
    if previous is not None and any(previous[key] != value for key, value in
                                    [('config', cfg), ('inputs', inputs), ('source_manifests', manifests),
                                     ('implementation_sha256', implementations)]):
        raise ValueError('Resume config/input/source identity changed; use a new Phase2 namespace')
    if previous is not None and digest(out / 'population.json') != previous['population_file_sha256']:
        raise ValueError('Resume tokenized population artifact changed')
    restored, latest = None, None
    if resume:
        latest = json.loads((out / 'latest.json').read_text())
        checkpoint_path = _safe_artifact(out, latest['checkpoint'])
        if latest['resolved_sha256'] != digest(out / 'resolved.json') or digest(checkpoint_path) != latest['checkpoint_sha256']:
            raise ValueError('Recovery checkpoint/input identity changed')
        restored = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        if restored['step'] != latest['step'] or restored['resolved_sha256'] != latest['resolved_sha256']:
            raise ValueError('Recovery checkpoint step/identity differs from its atomic pointer')
        if endpoint < restored['step']:
            raise ValueError('Requested endpoint precedes the restored optimizer update')
        if latest.get('selection_manifest'):
            _selection(out, latest['selection_manifest'], latest['selection_sha256'])
        if restored['selection_manifest'] != latest.get('selection_manifest'):
            raise ValueError('Recovery selection generation differs from the committed checkpoint')
        if endpoint == restored['step']:
            # No model execution, attempt append, pointer repair, or result mutation.
            return {'run_id': cfg['run_id'], 'status': 'validated_equal_endpoint_noop',
                    'step': restored['step'], 'checkpoint_sha256': latest['checkpoint_sha256']}
    torch.set_num_threads(cfg['threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if cfg['deterministic']:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(cfg['deterministic'])
    device = torch.device('cuda:0' if cfg['device'] == 'cuda' else cfg['device'])
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Configured CUDA device is unavailable; no implicit CPU fallback')
        torch.cuda.set_device(device)
        if cfg['precision'] == 'bf16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Configured GPU does not support the declared bfloat16 precision')
        torch.cuda.reset_peak_memory_stats(device)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(cfg['seed'])
    sampler = np.random.default_rng(cfg['seed'])
    encoder = NativeEncoder('e5', device=str(device), precision=cfg['precision'], trainable=False)
    if encoder.model.config._commit_hash != SPECS['e5'].revision:
        raise ValueError('Loaded native model commit differs from pinned E5 revision')
    parameter_policy = _select_encoder(encoder, cfg['mode'])
    model = AdaptRanker(encoder, cfg)
    named, groups = _parameter_groups(model, cfg)
    initial = {name: parameter.detach().to(device='cpu', copy=True)
               for values in named.values() for name, parameter in values}
    frozen = [(name, parameter) for name, parameter in model.named_parameters() if not parameter.requires_grad]
    frozen_hash = _weights_hash(frozen)
    initial_hashes = {group: _weights_hash(values) for group, values in named.items()}
    train_documents, excluded_documents = _load_records(cfg['train_documents'], encoder, 'document', cfg['train_sources'], cfg['train_document_splits'], cfg, training=True)
    dev_documents, _ = _load_records(cfg['dev_documents'], encoder, 'document', cfg['dev_sources'], cfg['dev_document_splits'], cfg)
    train_queries, _ = _load_records(cfg['train_queries'], encoder, 'query', cfg['train_sources'], ['train'], cfg)
    dev_queries, _ = _load_records(cfg['dev_queries'], encoder, 'query', cfg['dev_sources'], ['dev'], cfg)
    train_corpus, dev_corpus = Corpus(train_documents), Corpus(dev_documents)
    train_queries, excluded_train_queries = _prepare_queries(train_queries, train_corpus, cfg['train_missing_positive_policy'], True)
    dev_queries, excluded_dev_queries = _prepare_queries(dev_queries, dev_corpus, cfg['dev_missing_positive_policy'], False)
    if cfg['dev_population'] == 'complete_native_development':
        declaration = json.loads(Path(cfg['dev_native_manifest']).read_text())
        expected = {'scope': cfg['dev_population'], 'document_sha256': inputs['dev_documents']['sha256'],
                    'query_sha256': inputs['dev_queries']['sha256'], 'document_count': len(dev_documents),
                    'query_count': len(dev_queries)}
        if any(declaration.get(key) != value for key, value in expected.items()) or excluded_dev_queries:
            raise ValueError('Native-development manifest does not authenticate the complete supplied corpus/query denominator')
    if cfg['query_batch_size'] > len(train_queries) or cfg['candidate_count'] > len(train_documents):
        raise ValueError('Actual query batch/candidate count exceeds the retained training population')
    if cfg['kind'] != 'weighted' and not any(len(row.sequences) > 1 for row in train_documents):
        raise ValueError('Learned composition requires some genuine multi-leaf training documents')
    population = {'train_documents': [row.metadata() for row in train_documents],
                  'train_queries': [row.metadata() for row in train_queries],
                  'dev_documents': [row.metadata() for row in dev_documents],
                  'dev_queries': [row.metadata() for row in dev_queries],
                  'excluded_training_documents': excluded_documents,
                  'excluded_training_queries': excluded_train_queries,
                  'excluded_development_queries': excluded_dev_queries,
                  'exclusion_counts': {'training_documents': len(excluded_documents),
                                       'training_queries': len(excluded_train_queries),
                                       'development_queries': len(excluded_dev_queries)},
                  'nested_document_queries': 'never read or used',
                  'query_filter': 'exclude entire affected query or error; never reduce its positive_ids',
                  'known_positive_policy': 'union identical normalized wording within source, augment only admissible labels; validate every original positive; mask unjudged siblings of all known positive content families'}
    native_policy = {'spec': asdict(encoder.spec), 'loaded_model_commit': encoder.model.config._commit_hash,
                     'dimension': encoder.dimension, 'leaf_content': encoder.leaf_content,
                     'prefix_ids': encoder.prefix_ids,
                     'query_content_budget': encoder.spec.max_total - 2 - len(encoder.prefix_ids['query']),
                     'query_length_policy': cfg['query_length_policy'],
                     'query_block_aggregation': 'normalize_content_count_weighted_sum_of_unit_native_blocks_before_learned_query_head',
                     'document_policy': 'all text-only ordinary tokens; independent nonoverlapping native passage leaves; content-count-weighted flat pooling or flat learned composer',
                     'head_policy': 'distinct learned normalized residual MLP query/document projections; zero final layer initialization',
                     'composer_policy': 'query independent; all document leaves; inherited flat attention has log(content-count) prior; transformer has zero output correction initialization',
                     'candidate_policy': 'deduplicated minimum configured pool; retain all known positives/provided negatives and expand for per-query legal nonpositive coverage; same-source/self/excluded/strict-prior-date masks before loss and ranking; actual size logged per batch',
                     'negative_policy': 'known nonpositive, not exhaustively judged irrelevant; no stale queue; independent accumulation pools',
                     'parameter_policy': parameter_policy}
    bindings = {'schema': 1, 'config': cfg, 'inputs': inputs, 'source_manifests': manifests,
                'implementation_sha256': implementations, 'runtime': _runtime(device),
                'native_policy': native_policy, 'population_content_sha256': _json_hash(population),
                'initial_trainable_sha256': initial_hashes, 'initial_frozen_sha256': frozen_hash,
                'trainable_parameters': {name: sum(p.numel() for _, p in values) for name, values in named.items()},
                'selection_policy': {'metric': 'query_macro/nDCG@10', 'steps': cfg['eval_steps'],
                                     'strict_improvement': True, 'initial_is_selectable': False,
                                     'off_grid_stop_is_selectable': False},
                'scope': {'study_id': reservation.get('study_id'),
                          'stage': 'exploratory_development_encoder_adaptation',
                          'development_population': cfg['dev_population'],
                          'final_comparative_outcomes_opened': False}}
    bindings['input_generation_sha256'] = _json_hash({'inputs': inputs, 'source_manifests': manifests,
                                                      'population': bindings['population_content_sha256'], 'native_policy': native_policy})
    if resume:
        bindings['population_file_sha256'] = previous['population_file_sha256']
        if bindings != previous or digest(out / 'population.json') != previous['population_file_sha256']:
            raise ValueError('Resume native/runtime/population/initial-weight identity changed')
    else:
        out.mkdir(parents=True, exist_ok=False)
        save(out / 'population.json', population)
        bindings['population_file_sha256'] = digest(out / 'population.json')
        save(out / 'resolved.json', bindings)
    resolved_hash = digest(out / 'resolved.json')
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg['weight_decay'])

    def schedule(update):
        if update < cfg['warmup']:
            return (update + 1) / max(1, cfg['warmup'])
        fraction = min(1., (update - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup']))
        return cfg['min_lr_ratio'] + (1 - cfg['min_lr_ratio']) * (1 + math.cos(math.pi * fraction)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    step0, best, best_step, elapsed = 0, None, None, 0.
    selection_name = None
    canonical = {key: 0 for key in COUNTERS}
    observed = {key: set() for key in ('documents', 'queries', 'groups', 'document_texts', 'query_wordings', 'positive_edges')}
    gradient_nonzero = {key: False for key in named}
    initial_evaluated = not cfg['initial_evaluation']
    if restored is not None:
        model.load_state_dict(restored['model'], strict=True)
        if _weights_hash(frozen) != frozen_hash:
            raise ValueError('Restored checkpoint changed frozen lower layers/unused pooler')
        optimizer.load_state_dict(restored['optimizer']); scheduler.load_state_dict(restored['scheduler'])
        torch.set_rng_state(restored['torch_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([state.cpu() for state in restored['cuda_rng']])
        random.setstate(restored['python_rng']); np.random.set_state(restored['numpy_rng'])
        sampler.bit_generator.state = restored['sampler_rng']
        step0, best, best_step, elapsed = restored['step'], restored['best'], restored['best_step'], restored['elapsed']
        selection_name = restored['selection_manifest']
        canonical = restored['canonical_exposures']
        observed = {key: set(value) for key, value in restored['observed'].items()}
        gradient_nonzero = restored['gradient_nonzero']
        initial_evaluated = restored['initial_evaluated']
    # State has been copied to the live model/optimizer; avoid retaining a second
    # complete CPU model and optimizer throughout resumed execution.
    restored = None
    attempt_id = uuid.uuid4().hex
    committed_step, completed_step = step0, step0
    started = invoked

    def work(event, **values):
        append_record(out / 'work.jsonl', {'attempt_id': attempt_id, 'event': event,
                                          'attempt_seconds': time.perf_counter() - started, **values})

    def state(step):
        return {'schema': 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(), 'step': step, 'best': best, 'best_step': best_step,
                'selection_manifest': selection_name, 'elapsed': elapsed + time.perf_counter() - started,
                'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
                'sampler_rng': sampler.bit_generator.state,
                'canonical_exposures': canonical, 'observed': {key: sorted(values) for key, values in observed.items()},
                'gradient_nonzero': gradient_nonzero, 'initial_evaluated': initial_evaluated,
                'attempt_id': attempt_id, 'resolved_sha256': resolved_hash,
                'input_generation_sha256': bindings['input_generation_sha256']}

    def commit(step, evaluation=None, arrays=None, improved=False):
        nonlocal committed_step, selection_name, latest
        generation = out / 'generations' / f'step_{step:08d}_{attempt_id}_{uuid.uuid4().hex[:8]}'
        generation.mkdir(parents=True, exist_ok=False)
        if improved:
            selection_name = str((generation / 'selection.json').relative_to(out))
        changes = _weight_changes(named, initial)
        save(generation / 'weight_changes.json', changes)
        if evaluation is not None:
            save(generation / 'development.json', evaluation)
        save_checkpoint(generation / 'checkpoint.pt', state(step))
        if improved:
            scores, document_vectors, query_vectors = arrays
            _save_npz(generation / 'development.npz', scores=scores,
                      document_vectors=document_vectors, query_vectors=query_vectors,
                      document_ids=np.asarray([row.id for row in dev_documents]),
                      query_ids=np.asarray([row.id for row in dev_queries]))
            artifacts = {str(path.relative_to(out)): digest(path) for path in generation.iterdir() if path.is_file()}
            selected = {'step': step, 'metric': 'query_macro/nDCG@10', 'value': best,
                        'artifacts': artifacts, 'resolved_sha256': resolved_hash,
                        'population_sha256': bindings['population_file_sha256'],
                        'input_generation_sha256': bindings['input_generation_sha256'],
                        'attempt_id': attempt_id}
            save(generation / 'selection.json', selected)
        selected = _selection(out, selection_name) if selection_name is not None else None
        latest = {'schema': 1, 'step': step, 'checkpoint': str((generation / 'checkpoint.pt').relative_to(out)),
                  'checkpoint_sha256': digest(generation / 'checkpoint.pt'), 'resolved_sha256': resolved_hash,
                  'selection_manifest': selection_name,
                  'selection_sha256': digest(out / selection_name) if selection_name is not None else None,
                  'attempt_id': attempt_id}
        save(out / 'latest.json', latest)  # The sole authoritative recovery commit.
        committed_step = step
        if selected is not None:
            save(out / 'selection.json', selected)
        work('checkpoint_committed', step=step, checkpoint=latest['checkpoint'], checkpoint_sha256=latest['checkpoint_sha256'])
        return changes

    append_record(out / 'attempts.jsonl', {'attempt_id': attempt_id, 'event': 'start',
                  'restored_step': step0, 'endpoint': endpoint,
                  'restored_checkpoint': latest['checkpoint'] if resume else None,
                  'restored_checkpoint_sha256': latest['checkpoint_sha256'] if resume else None,
                  'setup_seconds': time.perf_counter() - started, 'attempt_seconds': time.perf_counter() - started,
                  'started_unix_seconds': time.time(), 'resolved_sha256': resolved_hash,
                  'canonical_history': 'Only lineage reachable from latest.json is committed. Earlier-attempt updates beyond its restored boundary are rolled back, not deleted; attempted work remains in append-only ledgers.'})
    try:
        if not resume:
            commit(0)
        elif selection_name is not None:
            # A crash may leave a convenience pointer ahead of the authoritative
            # committed generation; restore that pointer without deleting evidence.
            save(out / 'selection.json', _selection(out, selection_name, latest['selection_sha256']))
        if not initial_evaluated:
            summary, _, _, _ = evaluate(model, dev_corpus, dev_queries, cfg, work, 0)
            summary['selectable'] = False
            initial_dir = out / 'initial_diagnostics' / attempt_id
            initial_dir.mkdir(parents=True, exist_ok=False)
            save(initial_dir / 'development.json', summary)
            initial_evaluated = True
            commit(step0)
        parameters = [parameter for group in groups for parameter in group['params']]
        for step in range(step0 + 1, endpoint + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            batches, losses, hits = [], [], []
            for accumulation in range(cfg['gradient_accumulation_steps']):
                queries, documents, allowed_np, positive_np, provided = _sample_batch(train_queries, train_corpus, cfg, sampler)
                exposure = _exposure(queries, documents, encoder, cfg, positive_np.sum(), (~allowed_np).sum())
                batch = {'step': step, 'accumulation_index': accumulation,
                         'query_ids': [row.id for row in queries], 'document_ids': [row.id for row in documents],
                         'provided_negative_ids': provided,
                         'effective_candidate_counts': allowed_np.sum(1).tolist(),
                         'effective_positive_counts': positive_np.sum(1).tolist(),
                         'effective_negative_counts': (allowed_np & ~positive_np).sum(1).tolist(),
                         'candidate_count_before_per_query_masks': len(documents),
                         'multi_leaf_document_count': sum(len(row.sequences) > 1 for row in documents)}
                work('train_batch_start', **batch, planned_exposure=exposure)
                query_vectors = model.queries(queries)
                document_vectors = model.documents(documents)
                allowed = torch.as_tensor(allowed_np, dtype=torch.bool, device=device)
                positives = torch.as_tensor(positive_np, dtype=torch.bool, device=device)
                loss, hit = contrastive_loss(query_vectors, document_vectors, allowed, positives, cfg['temperature'])
                (loss / cfg['gradient_accumulation_steps']).backward()
                value = float(loss.detach())
                losses.append(value); hits.append(hit); batches.append(batch)
                for key in COUNTERS:
                    canonical[key] += exposure[key]
                observed['documents'].update(row.id for row in documents)
                observed['queries'].update(row.id for row in queries)
                observed['groups'].update(row.data['group'] for row in documents)
                observed['document_texts'].update(row.data['normalized_text_sha256'] for row in documents)
                observed['query_wordings'].update(row.data['normalized_text_sha256'] for row in queries)
                observed['positive_edges'].update(query.id + '\0' + document.id
                                                  for i, query in enumerate(queries) for j, document in enumerate(documents) if positive_np[i, j])
                work('train_batch_complete', **batch, exposure=exposure, loss=value, batch_positive_hit_at_1=hit)
                del query_vectors, document_vectors, loss
            gradients = _gradient_stats(named)
            if any(parameter.grad is not None for _, parameter in frozen):
                raise RuntimeError('Frozen lower encoder layers unexpectedly received gradients')
            for group, values in gradients.items():
                gradient_nonzero[group] |= values['norm_before_clip'] > 0
            global_norm = float(nn.utils.clip_grad_norm_(parameters, cfg['clip'], error_if_nonfinite=True))
            applied_lr = {group['name']: group['lr'] for group in optimizer.param_groups}
            optimizer.step(); scheduler.step()
            _sync(device)
            completed_step = step
            factor = min(1., cfg['clip'] / (global_norm + 1e-6))
            for values in gradients.values():
                values['norm_after_clip'] = values['norm_before_clip'] * factor
            record = {'step': step, 'attempt_id': attempt_id, 'attempt_seconds': time.perf_counter() - started,
                      'elapsed': elapsed + time.perf_counter() - started,
                      'loss': float(np.mean(losses)), 'batch_positive_hit_at_1': float(np.mean(hits)),
                      'gradient_norm_before_clip': global_norm, 'clipped': global_norm > cfg['clip'],
                      'gradient_groups': gradients, 'learning_rates_applied': applied_lr,
                      'learning_rates_next_update': {group['name']: group['lr'] for group in optimizer.param_groups},
                      'actual_query_batch_size': cfg['query_batch_size'],
                      'gradient_accumulation_steps': cfg['gradient_accumulation_steps'],
                      'negative_pool_policy': 'each batch has its own pool; accumulation is not a larger negative pool',
                      'batches': batches, 'canonical_exposures': dict(canonical),
                      'unique_exposures': {key: len(values) for key, values in observed.items()},
                      **_memory(device)}
            scheduled = step in cfg['eval_steps']
            evaluation, arrays, improved = None, None, False
            if scheduled:
                evaluation, scores, document_vectors, query_vectors = evaluate(model, dev_corpus, dev_queries, cfg, work, step)
                metric = evaluation['query_macro']['nDCG@10']
                record['development_ndcg10'] = metric
                record['development_seconds'] = evaluation['total_seconds']
                improved = best is None or metric > best
                if improved:
                    best, best_step = metric, step
                    arrays = (scores, document_vectors, query_vectors)
            # Append BEFORE committing: a crash between these operations leaves
            # distinguishable attempted/replayed work rather than erasing it.
            append_record(out / 'learning.jsonl', record)
            if scheduled or step % cfg['checkpoint_every'] == 0 or step == endpoint:
                record_changes = commit(step, evaluation, arrays, improved)
                work('weight_change_measurement', step=step, groups=record_changes)
            if scheduled:
                print(json.dumps({'run_id': cfg['run_id'], 'step': step, 'loss': record['loss'],
                                  'development_ndcg10': record['development_ndcg10'],
                                  'selected_step': best_step, 'elapsed': record['elapsed']}), flush=True)
                arrays = None
                del scores, document_vectors, query_vectors
        changes = _weight_changes(named, initial)
        if _weights_hash(frozen) != frozen_hash:
            raise RuntimeError('Frozen encoder weights changed during adaptation')
        if endpoint == cfg['steps']:
            required_groups = {group for group, values in named.items() if values}
            invalid = [group for group in sorted(required_groups)
                       if not gradient_nonzero[group] or changes[group]['changed_elements'] == 0]
            if invalid:
                raise RuntimeError(f'Completed training did not establish nonzero gradients AND actual changed weights for {invalid}')
        _sync(device)
        append_record(out / 'attempts.jsonl', {'attempt_id': attempt_id, 'event': 'end',
                      'step': completed_step, 'committed_step': committed_step,
                      'attempt_seconds': time.perf_counter() - started,
                      'checkpoint': latest['checkpoint'], 'checkpoint_sha256': latest['checkpoint_sha256'],
                      **_memory(device)})
        selected_hash = validate_selection(out) if selection_name is not None else None
        result = {'run_id': cfg['run_id'], 'status': 'completed' if endpoint == cfg['steps'] else 'stopped_for_resume',
                  'step': completed_step, 'best_development_ndcg10': best, 'selected_step': best_step,
                  'selection_manifest': selection_name, 'selection_sha256': selected_hash,
                  'selected_generation_sha256': digest(out / selection_name) if selection_name else None,
                  'latest_checkpoint': latest['checkpoint'], 'latest_checkpoint_sha256': latest['checkpoint_sha256'],
                  'resolved_sha256': resolved_hash, 'input_generation_sha256': bindings['input_generation_sha256'],
                  'elapsed': elapsed + time.perf_counter() - started,
                  'canonical_exposures': canonical, 'unique_exposures': {key: len(values) for key, values in observed.items()},
                  'gradient_nonzero': gradient_nonzero, 'weight_changes': changes,
                  'frozen_weights_unchanged': True, 'dev_population': cfg['dev_population'],
                  **_memory(device), **_attempted_work(out)}
        save(out / 'result.json', result)
        append_record(out.parent / 'events.jsonl', result)
        return result
    except BaseException as error:
        # Never promote partial accumulation or partially evaluated weights to a
        # recovery/selection checkpoint. Immutable orphan generations are evidence.
        failure = {'attempt_id': attempt_id, 'event': 'failed', 'error_type': type(error).__name__,
                   'error': str(error), 'completed_optimizer_step_in_memory': completed_step,
                   'committed_step': committed_step, 'attempt_seconds': time.perf_counter() - started,
                   'resolved_sha256': resolved_hash, **_memory(device)}
        append_record(out / 'attempts.jsonl', failure)
        save(out / 'failures' / f'{attempt_id}.json', {**failure, **_attempted_work(out)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    result = run(json.loads(args.config.read_text()))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
