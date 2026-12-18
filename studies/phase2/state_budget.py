"""Query-independent native state-budget indexes; no training or ANN entry point.

APIs: partition_leaves(counts, k), build_index(config),
load_index(directory, manifest_sha256), encode_queries(index, features, queries),
evaluate(config), and load_evaluation(directory, manifest_sha256). CLI:
    python studies/phase2/state_budget.py index --config index.json
    python studies/phase2/state_budget.py evaluate --config evaluation.json
Paths in configurations are explicit; outputs must remain under studies/phase2.

Index configuration requires documents (FeatureStore directory), corpus (complete
native corpus JSONL), source_manifest (acquisition.publish_native manifest),
output, and composer. Optional fields: representation='segments', k=1,
precision='fp32', device='cpu', microbatch=16, query_mode='native'. k is one of
1/2/4/8; representation='chunkmax' requires k=null and retains every native leaf.
Controls: composer={'type': 'control', 'kind': 'weighted'|'mean'|'first'}.
Selected inference: composer={'type': 'selected_native', 'selection': PATH,
'selection_sha256': SHA256, 'state_config': {ALL STATE_CONFIG_KEYS below}}.
query_mode='selected' uses exactly that retriever's query projection; 'native'
explicitly omits it. Every segment/chunk still gets the selected document head.
Only the query head, if used, is exported: search never needs leaves, text,
composer, document head, optimizer, or query-conditioned document state.

Evaluation requires index, index_manifest_sha256, queries, query_features, output.
Optional fields: split='dev', device='cpu', vector_batch=65536,
query_microbatch=32, freeze_permit=null, freeze_permit_sha256=null. Exactly one
complete native source/corpus is admitted per index; no query/candidate subsets,
label narrowing, cache limits, truncated queries, or adapted-encoder checkpoints
are admitted. NativeRetriever selections must match current implementation and
selected training-feature encoder/dimension/precision/document-leaf interfaces.
No train_native.run call, pretrain-head transplant, or training-default inference
is used. Frozen controls are flat, not normalized recursive pooling. Selected
exact_tree uses its existing additive mass state, never mass times count again.

Confirmation is closed by default, including StoredIndex.search/encode_queries.
Development access also requires bind_queries() against the source-declared full
query table; mutable row labels alone never authorize search. Binding reads query
metadata separately; subsequent search needs only its in-memory row digests.
The caller must supply an already read-only, SHA256-pinned JSON permit with:
  schema=1, purpose='phase2_state_budget_confirmation', allow_confirmation=true,
  confirmation_unopened_at_freeze=true, frozen_unix_seconds=TIME,
  bindings=confirmation_bindings(index, query_sha256, query_manifest_sha256).
The freeze must postdate index publication and predate this invocation. SHA256
pins make content immutable; the read-only permission is an additional guard,
not a claim of trusted historical attestation. No permit is generated here.

K>1 reuse is INFERENCE segmentation/distribution shift, NOT a matched-trained
multi-vector retriever. Chunkmax is a variable-leaf higher-storage reference.
All representations exist before query arrival, score only max stored-vector
cosine, and apply source/self/explicit/date masks before exact native top-1000.
FP16 coordinates are promoted for cosine; their actual quantized norms are used.
A zero resultant has score zero, consistent with the composer zero convention.

Parent acceptance cases (not executed by this module): compare K1 FP32 with the
same model(*collate([whole_document])) and its document head; uneven counts and
leaves<K must partition exactly once in order; index construction must never
open query tables and search must work with corpus/features/checkpoint removed;
count raw coordinate bytes, fewer actual segments, all chunk counts and every
metadata/model file; put a higher-scoring future/same-day/self/cross-source case
above a legal positive and verify masking precedes top-1000; mutate selected
development scores, checkpoint, index vectors/offsets/catalog, permit, or saved
predictions/metrics and verify the corresponding pinned loader rejects them.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import time
import uuid

import numpy as np
import torch
from torch import nn

from encoding import BASE, digest
from native import FeatureStore, NativeRanker, native_metrics, read_queries
from onevector.evaluate import collate
from onevector.models import build_model, unit_vector

SCHEMA = 1
STATE_CONFIG_KEYS = (
    'kind', 'recursive', 'hidden', 'arity', 'query_projection',
    'document_projection', 'head_hidden', 'reign_hidden', 'reign_layers',
    'reign_heads', 'reign_intermediate',
)
INDEX_DEFAULTS = {'representation': 'segments', 'k': 1, 'precision': 'fp32',
                  'device': 'cpu', 'microbatch': 16, 'query_mode': 'native'}
EVALUATE_DEFAULTS = {'split': 'dev', 'device': 'cpu', 'vector_batch': 65536,
                     'query_microbatch': 32, 'freeze_permit': None,
                     'freeze_permit_sha256': None}


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _json_sha(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _save_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as handle:
        handle.write(_json_bytes(value))
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('An explicit lowercase SHA256 pin is required')
    return value


def _existing(path):
    return Path(path).expanduser().resolve(strict=True)


def _output(path):
    result = Path(path).expanduser().resolve()
    if not result.is_relative_to(BASE.resolve()) or result == BASE.resolve():
        raise ValueError('State-budget outputs must remain beneath studies/phase2')
    if result.exists():
        raise FileExistsError(f'Refusing to replace an existing output: {result}')
    return result


def _config(config, defaults, required):
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a JSON object')
    missing = set(required) - set(config)
    unknown = set(config) - set(required) - set(defaults)
    if missing or unknown:
        raise ValueError(f'Missing fields: {sorted(missing)}; unknown fields: {sorted(unknown)}')
    cfg = defaults | config
    if cfg['device'] != 'cpu' and not (isinstance(cfg['device'], str) and
            (cfg['device'] == 'cuda' or (cfg['device'].startswith('cuda:') and cfg['device'][5:].isdigit()))):
        raise ValueError('device must be cpu, cuda, or cuda:N; scheduling belongs to the caller')
    return cfg


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _file(path):
    return {'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size}


def _sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)


def _memory(device):
    # Linux reports ru_maxrss in KiB. It includes mmap pages and caller history;
    # it is deliberately not mislabeled as isolated temporary allocation bytes.
    result = {'process_lifetime_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)}
    status = Path('/proc/self/status')
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith('VmRSS:'):
                result['current_process_rss_bytes'] = int(line.split()[1]) * 1024
                break
    if str(device).startswith('cuda'):
        result |= {'cuda_allocated_bytes': torch.cuda.memory_allocated(device),
                   'cuda_reserved_bytes': torch.cuda.memory_reserved(device),
                   'cuda_process_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                   'cuda_process_peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}
    return result


def _code_bindings(names):
    result = {}
    for name in sorted(set(names)):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin:
            raise ValueError(f'Unavailable implementation: {name}')
        result[name] = _file(Path(spec.origin).resolve(strict=True))
    return result


def _check_code(bindings):
    for name, entry in bindings.items():
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin or digest(Path(spec.origin)) != entry['sha256']:
            raise ValueError(f'Bound implementation changed: {name}')


def _date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError('Official temporal eligibility requires ISO YYYY-MM-DD dates')
    return value


def _counts(row):
    counts = np.asarray(row['counts'].cpu(), dtype=np.float64)
    if counts.ndim != 1 or not len(counts) or len(counts) != len(row['leaves']):
        raise ValueError('Document leaf/count axes are empty or differ')
    if not np.isfinite(counts).all() or (counts <= 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('Natural leaves require positive integer content-token counts')
    counts = counts.astype(np.int64)
    if int(counts.sum()) != row['tokens'] or row.get('truncated_tokens', 0) != 0 or row.get('encoded_tokens', row['tokens']) != row['tokens']:
        raise ValueError('State-budget documents must preserve every ordinary token')
    return counts


def partition_leaves(counts, k):
    """Return contiguous [start,end) leaf intervals, never splitting a leaf.

    Cuts are the closest feasible cumulative-token boundary to j*total/min(k,n),
    retaining at least one leaf per remaining segment; exact distance ties use
    the earlier boundary. Thus unavoidable mass imbalance is exposed, not hidden
    by splitting/duplicating/dropping an already encoded leaf.
    """
    if type(k) is not int or k not in {1, 2, 4, 8}:
        raise ValueError('k must be one of 1, 2, 4, 8')
    if isinstance(counts, torch.Tensor):
        counts = counts.detach().cpu().numpy()
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values <= 0).any() or (values != np.floor(values)).any():
        raise ValueError('Partition counts must be a nonempty positive-integer vector')
    values = values.astype(np.int64)
    prefix = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(values)))
    n, segments = len(values), min(k, len(values))
    boundaries = [0]
    for j in range(1, segments):
        low, high = boundaries[-1] + 1, n - (segments - j)
        # Integer-scaled distances avoid a floating-point tie at a token edge.
        target = int(prefix[-1]) * j
        position = int(np.searchsorted(prefix, target / segments))
        candidates = {max(low, min(high, position)), max(low, min(high, position - 1))}
        boundaries.append(min(candidates, key=lambda i: (abs(int(prefix[i]) * segments - target), i)))
    boundaries.append(n)
    return list(zip(boundaries[:-1], boundaries[1:]))


def _source(path, corpus):
    manifest = _read_json(path)
    if (manifest.get('role') != 'complete_native_scoring_only' or manifest.get('fit_admission') is not False
            or manifest.get('audit_filtered') is not False or manifest.get('ready_for_native_scoring') is not True):
        raise ValueError('An unfiltered complete native scoring-only source manifest is required')
    source = manifest.get('source')
    if not isinstance(source, str) or not source:
        raise ValueError('Native source identity is missing')
    entries = manifest['artifacts']
    corpus_entries = [entry for entry in entries if Path(entry['path']).name == 'corpus.documents.jsonl']
    if len(corpus_entries) != 1:
        raise ValueError('Source manifest must declare exactly one complete native corpus')
    declared = corpus_entries[0]
    actual = _file(corpus)
    if declared['sha256'] != actual['sha256'] or declared['bytes'] != actual['bytes'] or declared['rows'] != manifest['candidate_corpus_documents']:
        raise ValueError('Corpus differs from its complete native source declaration')
    query_tables = {}
    for split, count in manifest['official_query_counts'].items():
        matches = [entry for entry in entries if Path(entry['path']).name == f'{split}.queries.jsonl']
        if len(matches) != 1 or matches[0]['rows'] != count:
            raise ValueError('Incomplete native query-table declaration')
        query_tables[split] = {key: matches[0][key] for key in ('sha256', 'bytes', 'rows')}
    return {'manifest': _file(path), 'source': source, 'dataset': manifest['dataset'],
            'revision': manifest['revision'], 'corpus': actual, 'document_count': declared['rows'],
            'query_tables': query_tables, 'fit_admission': False}


def _document_interface(manifest):
    identity = manifest['identity']
    return {'encoder': identity['encoder'], 'precision': identity['precision'],
            'dimension': manifest['dimension'], 'leaf_content_tokens': manifest['leaf_content_tokens'],
            'document_length_policy': identity.get('document_length_policy')}


class _ControlRetriever(nn.Module):
    def __init__(self, kind, dimension):
        super().__init__()
        self.composer = build_model(kind, dim=dimension, recursive=False)
        self.query = nn.Identity()
        self.document = nn.Identity()

    def forward(self, x, counts, mask):
        # Only leaves, never normalized intermediate parents, receive counts.
        # Zero leaves remain zero; this is flat normalize(sum(count_i*unit_i)).
        x = unit_vector(x.masked_fill(~mask.unsqueeze(-1), 0))
        return self.document(self.composer(x, counts, mask))


def _selected_model(specification, documents):
    required = {'type', 'selection', 'selection_sha256', 'state_config'}
    if set(specification) != required:
        raise ValueError(f'Selected composer requires exactly {sorted(required)}')
    selection_path = _existing(specification['selection'])
    if selection_path.name != 'selection.json' or digest(selection_path) != _sha(specification['selection_sha256']):
        raise ValueError('Selected NativeRetriever manifest pin differs')
    root = selection_path.parent
    selection = _read_json(selection_path)
    resolved_path = root / 'resolved.json'
    if digest(resolved_path) != selection['resolved_sha256']:
        raise ValueError('Selected NativeRetriever resolved inputs changed')
    resolved = _read_json(resolved_path)
    state_cfg = specification['state_config']
    if not isinstance(state_cfg, dict) or set(state_cfg) != set(STATE_CONFIG_KEYS):
        raise ValueError(f'Explicit stable NativeRetriever state_config requires {STATE_CONFIG_KEYS}')
    if state_cfg != {key: resolved['config'][key] for key in STATE_CONFIG_KEYS}:
        raise ValueError('Declared inference class configuration differs from selected training configuration')
    artifacts, checkpoints = {}, []
    for name, expected in selection['artifacts'].items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f'Selected artifact changed or escapes selection directory: {name}')
        artifacts[name] = _file(path)
        if path.name == 'checkpoint.pt':
            checkpoints.append(path)
    if len(checkpoints) != 1 or type(selection['step']) is not int or selection['step'] < 1:
        raise ValueError('Selection must name exactly one noninitial NativeRetriever checkpoint')
    source_names = set(resolved['consumed_sources']) | {'train_native'}
    source_bindings = _code_bindings(source_names)
    expected_sources = resolved['consumed_sources'] | {'train_native': resolved['source_sha256']}
    if any(source_bindings[name]['sha256'] != value for name, value in expected_sources.items()):
        raise ValueError('Selected NativeRetriever consumed implementation changed')
    selected_features = {}
    for key, expected in resolved['feature_manifests'].items():
        path = _existing(resolved['config'][key]) / 'manifest.json'
        if digest(path) != expected:
            raise ValueError(f'Selected training/development feature lineage changed: {key}')
        selected_features[key] = _file(path)
    training = _read_json(Path(selected_features['train_documents']['path']))
    if training['identity']['role'] != 'document' or _document_interface(training) != _document_interface(documents.manifest):
        raise ValueError('Selected composer and indexed documents have incompatible frozen feature interfaces')
    state = torch.load(checkpoints[0], map_location='cpu', weights_only=False)
    if state['config'] != resolved['config'] or state['step'] != selection['step']:
        raise ValueError('Selected model state/configuration/step differs from selection')
    # Import the class, not the training entry point; no initialization transfer
    # or run() side effect is needed to load the selected retrieval state.
    from train_native import NativeRetriever
    model = NativeRetriever(dict(state_cfg), documents.manifest['dimension'])
    model.load_state_dict(state['model'], strict=True)
    binding = {'type': 'selected_native', 'selection': _file(selection_path),
               'resolved': _file(resolved_path), 'checkpoint': _file(checkpoints[0]),
               'selected_step': selection['step'], 'state_config': dict(state_cfg),
               'selected_artifacts': artifacts, 'selected_feature_manifests': selected_features,
               'selected_source_bindings': source_bindings,
               'initial_composer_provenance': resolved.get('initial_composer')}
    return model, binding


def _model(specification, documents):
    if not isinstance(specification, dict):
        raise ValueError('composer must declare a control or a selected native state')
    if specification.get('type') == 'selected_native':
        return _selected_model(specification, documents)
    if set(specification) != {'type', 'kind'} or specification['type'] != 'control' or specification['kind'] not in {'weighted', 'mean', 'first'}:
        raise ValueError('Untrained controls must explicitly declare weighted, mean, or first')
    return _ControlRetriever(specification['kind'], documents.manifest['dimension']), dict(specification)


def _catalog(corpus, documents, source):
    catalog = {}
    with corpus.open(encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            identifier = row['id']
            if identifier in catalog or identifier not in documents.by_id or row['source'] != source:
                raise ValueError('Complete native corpus/feature/source axes differ')
            if row.get('fit_admission') is not False or row.get('eligible_for_native_candidates') is not True:
                raise ValueError('Native scoring-only candidate declaration differs')
            feature = documents.by_id[identifier]
            if feature['source'] != source or feature['text_sha256'] != hashlib.sha256(row['text'].encode('utf-8')).hexdigest():
                raise ValueError('Candidate ID/text feature binding differs')
            value = {'id': identifier, 'source': source}
            if row.get('date') is not None:
                value['date'] = _date(row['date'])
            if source == 'ecthr_pcr' and 'date' not in value:
                raise ValueError('Every legal candidate requires a publication date')
            catalog[identifier] = value
    if set(catalog) != set(documents.by_id):
        raise ValueError('A complete native candidate is missing from the feature store')
    return [catalog[row['id']] for row in documents.rows]


def _tensor_bytes(state):
    return sum(value.numel() * value.element_size() for value in state.values() if isinstance(value, torch.Tensor))


def _artifact_table(directory, names):
    return {name: {'sha256': digest(directory / name), 'bytes': (directory / name).stat().st_size} for name in names}


def _publish_manifest(directory, manifest, index=False):
    # Account for the manifest itself without a self-checksum: decimal byte
    # lengths stabilize after at most a few serialization passes.
    payload = sum(entry['bytes'] for entry in manifest['artifacts'].values())
    manifest['storage']['artifact_payload_bytes'] = payload
    manifest['storage']['manifest_bytes'] = 0
    manifest['storage']['total_directory_bytes'] = payload
    for _ in range(16):
        length = len(_json_bytes(manifest))
        if manifest['storage']['manifest_bytes'] == length:
            break
        manifest['storage']['manifest_bytes'] = length
        manifest['storage']['total_directory_bytes'] = payload + length
        if index:
            manifest['storage']['index_metadata_bytes'] = (manifest['artifacts']['offsets.npy']['bytes']
                + manifest['artifacts']['documents.jsonl']['bytes'] + length)
    else:
        raise RuntimeError('Manifest byte accounting failed to stabilize')
    for name in manifest['artifacts']:
        with (directory / name).open('rb') as handle:
            os.fsync(handle.fileno())
    _save_json(directory / 'manifest.json', manifest)


def _temporary(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.with_name(output.name + '.building-' + uuid.uuid4().hex)
    path.mkdir(exist_ok=False)
    return path


def _commit(temporary, output):
    if output.exists():
        raise FileExistsError(f'Output appeared while building: {output}')
    os.rename(temporary, output)
    descriptor = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@torch.inference_mode()
def build_index(config):
    """Materialize one immutable corpus index without opening any query table."""
    started = time.perf_counter()
    cfg = _config(config, INDEX_DEFAULTS, {'documents', 'corpus', 'source_manifest', 'output', 'composer'})
    _positive_integer(cfg['microbatch'], 'microbatch')
    if cfg['precision'] not in {'fp32', 'fp16'} or cfg['representation'] not in {'segments', 'chunkmax'}:
        raise ValueError('Use fp32/fp16 coordinates and segments/chunkmax representation')
    if cfg['representation'] == 'segments':
        if type(cfg['k']) is not int or cfg['k'] not in {1, 2, 4, 8}:
            raise ValueError('Segment k must be one of 1, 2, 4, 8')
    elif cfg['k'] is not None:
        raise ValueError('Variable-leaf chunkmax requires k=null; it has no fixed vector budget')
    if cfg['query_mode'] not in {'native', 'selected'}:
        raise ValueError('query_mode must be native or selected')
    for key in ('documents', 'corpus', 'source_manifest'):
        cfg[key] = str(_existing(cfg[key]))
    output = _output(cfg['output'])
    cfg['output'] = str(output)
    before_memory = _memory(cfg['device'])
    source = _source(Path(cfg['source_manifest']), Path(cfg['corpus']))
    documents = FeatureStore(cfg['documents'])
    feature_manifest = _file(Path(cfg['documents']) / 'manifest.json')
    identity = documents.manifest['identity']
    if identity['role'] != 'document' or identity['input_sha256'] != source['corpus']['sha256'] or identity.get('limit', 0) != 0:
        raise ValueError('Indexing requires the exact complete native document cache, never a fitting subset')
    if identity.get('document_length_policy') != 'all_tokens_independent_nonoverlapping_native_leaves':
        raise ValueError('Unrecognized complete-document native leaf interface')
    if len(documents.rows) != source['document_count']:
        raise ValueError('Feature cache does not cover the complete declared native corpus')
    catalog = _catalog(Path(cfg['corpus']), documents, source['source'])
    model, composer = _model(cfg['composer'], documents)
    if cfg['query_mode'] == 'selected' and composer['type'] != 'selected_native':
        raise ValueError('Selected query projection requires a selected NativeRetriever checkpoint')
    model.eval().requires_grad_(False).to(cfg['device'])
    model_bytes = _tensor_bytes(model.state_dict())
    names = {'encoding', 'native', 'onevector.models', 'onevector.evaluate'}
    if composer['type'] == 'selected_native':
        names |= set(composer['selected_source_bindings']) | {'retrieval', 'train_native'}
    code = _code_bindings(names)
    implementation = _file(Path(__file__).resolve())
    offsets = np.zeros(len(documents.rows) + 1, dtype=np.int64)
    histogram, leaf_histogram = Counter(), Counter()
    coverage = hashlib.sha256()
    leaves_total, tokens_total, max_mass_spread, max_leaf_mass = 0, 0, 0, 0
    for i, row in enumerate(documents.rows):
        counts = _counts(row)
        intervals = (partition_leaves(counts, cfg['k']) if cfg['representation'] == 'segments'
                     else [(j, j + 1) for j in range(len(counts))])
        masses = [int(counts[start:end].sum()) for start, end in intervals]
        offsets[i + 1] = offsets[i] + len(intervals)
        histogram[len(intervals)] += 1
        leaf_histogram[len(counts)] += 1
        leaves_total += len(counts)
        tokens_total += int(counts.sum())
        max_mass_spread = max(max_mass_spread, max(masses) - min(masses))
        max_leaf_mass = max(max_leaf_mass, int(counts.max()))
        coverage.update(_json_bytes({'id': row['id'], 'intervals': intervals, 'masses': masses}))
    dimension, vector_count = documents.manifest['dimension'], int(offsets[-1])
    if not vector_count:
        raise ValueError('Cannot export an empty native index')
    dtype = np.dtype('<f4' if cfg['precision'] == 'fp32' else '<f2')
    temporary = _temporary(output)
    vectors = None
    try:
        vectors = np.memmap(temporary / 'vectors.bin', dtype=dtype, mode='w+', shape=(vector_count, dimension))
        np.save(temporary / 'offsets.npy', offsets, allow_pickle=False)
        with (temporary / 'documents.jsonl').open('w', encoding='utf-8') as handle:
            for row in catalog:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        head_class, query_head_bytes, query_file = 'Identity', 0, None
        if cfg['query_mode'] == 'selected' and composer['state_config']['query_projection']:
            head_class = 'Projection'
            head_state = {key: value.detach().cpu() for key, value in model.query.state_dict().items()}
            query_head_bytes = _tensor_bytes(head_state)
            query_file = 'query_projection.pt'
            torch.save({'schema': SCHEMA, 'class': head_class, 'dimension': dimension,
                        'hidden': composer['state_config']['head_hidden'], 'state_dict': head_state}, temporary / query_file)
        prepared = time.perf_counter()
        cursor, maximum_input_bytes, maximum_output_bytes = 0, 0, 0
        norm_min, norm_max = float('inf'), 0.
        pending = []
        _sync(cfg['device'])
        composition_started = time.perf_counter()

        def flush():
            nonlocal cursor, maximum_input_bytes, maximum_output_bytes, norm_min, norm_max
            if not pending:
                return
            args = collate(pending, cfg['device'])
            maximum_input_bytes = max(maximum_input_bytes, sum(value.numel() * value.element_size() for value in args))
            roots = model(*args)
            if roots.shape != (len(pending), dimension) or not bool(torch.isfinite(roots).all()):
                raise ValueError('Composer emitted invalid segment coordinates')
            # Keep K1's exact model output; cosine corrects stored norms at search.
            values = roots.float().cpu().numpy().astype(dtype, copy=False)
            if not np.isfinite(values).all():
                raise ValueError('Selected storage precision cannot represent segment coordinates')
            norms = np.linalg.norm(values.astype(np.float32, copy=False), axis=1)
            norm_min, norm_max = min(norm_min, float(norms.min())), max(norm_max, float(norms.max()))
            maximum_output_bytes = max(maximum_output_bytes, roots.numel() * roots.element_size() + values.nbytes)
            vectors[cursor:cursor + len(pending)] = values
            cursor += len(pending)
            pending.clear()

        for row in documents.rows:
            counts = _counts(row)
            intervals = (partition_leaves(counts, cfg['k']) if cfg['representation'] == 'segments'
                         else ((j, j + 1) for j in range(len(counts))))
            for start, end in intervals:
                pending.append({'leaves': row['leaves'][start:end], 'counts': row['counts'][start:end]})
                if len(pending) == cfg['microbatch']:
                    flush()
        flush()
        _sync(cfg['device'])
        composition_seconds = time.perf_counter() - composition_started
        if cursor != vector_count:
            raise RuntimeError('Materialized vector axis differs from partition plan')
        vectors.flush()
        vectors._mmap.close()
        vectors = None
        artifact_names = ['vectors.bin', 'offsets.npy', 'documents.jsonl'] + ([query_file] if query_file else [])
        artifacts = _artifact_table(temporary, artifact_names)
        if artifacts['vectors.bin']['bytes'] != vector_count * dimension * dtype.itemsize:
            raise RuntimeError('Raw coordinate byte accounting differs')
        _check_code(code)
        if digest(Path(__file__)) != implementation['sha256']:
            raise ValueError('Index implementation changed during construction')
        for entry in (feature_manifest, source['manifest'], source['corpus']):
            if digest(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Native source/cache changed during index construction')
        if composer['type'] == 'selected_native':
            for entry in [composer['selection'], composer['resolved'], *composer['selected_artifacts'].values(), *composer['selected_feature_manifests'].values()]:
                if digest(Path(entry['path'])) != entry['sha256']:
                    raise ValueError('Selected inference state changed during index construction')
        label = ('INFERENCE segmentation/distribution shift: single-root weights reused per segment; NOT matched-trained multi-vector retrieval'
                 if cfg['representation'] == 'segments' and cfg['k'] > 1 else
                 'Variable-leaf higher-storage chunkmax reference; singleton composer and same document projection; NOT matched-trained multi-vector retrieval'
                 if cfg['representation'] == 'chunkmax' else 'Same full-document single-root composer and document projection')
        index_identity = {'config': cfg, 'implementation': implementation, 'consumed_sources': code,
                          'source': source, 'document_cache_manifest': feature_manifest,
                          'document_feature_interface': _document_interface(documents.manifest),
                          'document_cache_identity': identity, 'composer': composer,
                          'query_projection': {'mode': cfg['query_mode'], 'class': head_class,
                                               'hidden': composer.get('state_config', {}).get('head_hidden'), 'artifact': query_file}}
        manifest = {'schema': SCHEMA, 'kind': 'phase2_state_budget_index', 'complete': True,
                    'identity': index_identity, 'identity_sha256': _json_sha(index_identity),
                    'completed_unix_seconds': time.time(), 'artifacts': artifacts,
                    'axes': {'document_count': len(documents.rows), 'dimension': dimension,
                             'vector_count': vector_count, 'coordinates': vector_count * dimension,
                             'coordinate_dtype': dtype.str, 'offset_dtype': '<i8',
                             'requested_k': cfg['k'], 'representation': cfg['representation'],
                             'actual_vectors_per_document_histogram': dict(sorted(histogram.items())),
                             'natural_leaves_per_document_histogram': dict(sorted(leaf_histogram.items()))},
                    'composition': {'interpretation': label, 'query_conditional': False,
                                    'partition': 'closest feasible cumulative content-token mass; contiguous whole natural leaves; earlier edge breaks ties',
                                    'coverage_sha256': coverage.hexdigest(), 'covered_leaves': leaves_total,
                                    'covered_content_tokens': tokens_total, 'maximum_segment_mass_spread_tokens': max_mass_spread,
                                    'maximum_natural_leaf_content_tokens': max_leaf_mass,
                                    'retained_document_leaves_or_text': False, 'source_query_recomputation': False,
                                    'score': 'exact max cosine over stored segments/chunks; no ANN, hybrid, or reranking'},
                    'storage': {'coordinate_bytes': artifacts['vectors.bin']['bytes'],
                                'offset_file_bytes': artifacts['offsets.npy']['bytes'],
                                'document_ids_and_eligibility_file_bytes': artifacts['documents.jsonl']['bytes'],
                                'stored_query_model_file_bytes': artifacts[query_file]['bytes'] if query_file else 0,
                                'model_state_tensor_bytes_at_build': model_bytes,
                                'stored_query_model_state_tensor_bytes': query_head_bytes,
                                'selected_checkpoint_file_bytes_external_not_retained': composer.get('checkpoint', {}).get('bytes', 0),
                                'backbone_storage': 'external frozen cache producer; no backbone loaded or exported'},
                    'temporary_build_memory': {'before': before_memory, 'after': _memory(cfg['device']),
                                               'maximum_padded_input_tensor_bytes': maximum_input_bytes,
                                               'maximum_output_tensor_and_cast_bytes': maximum_output_bytes,
                                               'offset_array_bytes': offsets.nbytes,
                                               'accounting': 'Observed Linux process RSS/high-water (includes mapped files and caller history), plus actual explicit tensor workspace floors; not an isolated allocator peak'},
                    'timings': {'input_authentication_and_preparation_seconds': prepared - started,
                                'document_composition_and_vector_write_seconds': composition_seconds,
                                'build_seconds_before_manifest_publication': time.perf_counter() - started},
                    'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'device': cfg['device']}}
        _publish_manifest(temporary, manifest, index=True)
        _commit(temporary, output)
    except BaseException:
        if vectors is not None:
            vectors._mmap.close()
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {'index': str(output), 'index_manifest_sha256': digest(output / 'manifest.json'),
            'identity_sha256': manifest['identity_sha256'], 'axes': manifest['axes'], 'storage': manifest['storage']}


def _authenticate(directory, pin, kind):
    directory = _existing(directory)
    path = directory / 'manifest.json'
    if digest(path) != _sha(pin):
        raise ValueError('Pinned artifact manifest changed')
    manifest = _read_json(path)
    if manifest.get('schema') != SCHEMA or manifest.get('kind') != kind or manifest.get('complete') is not True:
        raise ValueError('Incomplete or incompatible state-budget artifact')
    actual_names = {entry.name for entry in directory.iterdir()}
    if actual_names != set(manifest['artifacts']) | {'manifest.json'}:
        raise ValueError('Unexpected/unaccounted state-budget payload')
    for name, entry in manifest['artifacts'].items():
        artifact = (directory / name).resolve(strict=True)
        if artifact.parent != directory or artifact.stat().st_size != entry['bytes'] or digest(artifact) != entry['sha256']:
            raise ValueError(f'State-budget artifact changed: {name}')
    storage = manifest['storage']
    if (storage['manifest_bytes'] != path.stat().st_size
            or storage['artifact_payload_bytes'] != sum(entry['bytes'] for entry in manifest['artifacts'].values())
            or storage['total_directory_bytes'] != sum(entry.stat().st_size for entry in directory.iterdir())):
        raise ValueError('Actual payload byte accounting differs from manifest')
    return directory, manifest


class StoredIndex:
    """CPU-mapped exported state only; search never opens source/cache/checkpoint."""
    def __init__(self, directory, manifest_sha256):
        self.directory, self.manifest = _authenticate(directory, manifest_sha256, 'phase2_state_budget_index')
        self.manifest_sha256 = manifest_sha256
        identity, axes = self.manifest['identity'], self.manifest['axes']
        if _json_sha(identity) != self.manifest['identity_sha256']:
            raise ValueError('Index identity changed')
        if digest(Path(__file__)) != identity['implementation']['sha256']:
            raise ValueError('State-budget implementation differs from published index')
        _check_code(identity['consumed_sources'])
        required = {'vectors.bin', 'offsets.npy', 'documents.jsonl'}
        query_file = identity['query_projection']['artifact']
        if query_file is not None:
            required.add(query_file)
        if set(self.manifest['artifacts']) != required:
            raise ValueError('Index retains state outside its declared scoring payload')
        self.offsets = np.load(self.directory / 'offsets.npy', mmap_mode='r', allow_pickle=False)
        if (self.offsets.dtype != np.dtype('<i8') or self.offsets.shape != (axes['document_count'] + 1,)
                or self.offsets[0] != 0 or self.offsets[-1] != axes['vector_count'] or (np.diff(self.offsets) <= 0).any()):
            raise ValueError('Invalid document-to-stored-vector offset axis')
        dtype = np.dtype(axes['coordinate_dtype'])
        if dtype not in {np.dtype('<f4'), np.dtype('<f2')} or axes['coordinates'] != axes['vector_count'] * axes['dimension']:
            raise ValueError('Invalid coordinate precision/axis')
        if self.manifest['artifacts']['vectors.bin']['bytes'] != axes['coordinates'] * dtype.itemsize:
            raise ValueError('Stored coordinates have an invalid byte length')
        self.vectors = np.memmap(self.directory / 'vectors.bin', dtype=dtype, mode='r',
                                 shape=(axes['vector_count'], axes['dimension']))
        with (self.directory / 'documents.jsonl').open(encoding='utf-8') as handle:
            self.catalog = [json.loads(line) for line in handle]
        if len(self.catalog) != axes['document_count'] or any(set(row) - {'id', 'source', 'date'} for row in self.catalog):
            raise ValueError('Invalid/undeclared document eligibility payload')
        self.document_ids = [row['id'] for row in self.catalog]
        self.positions = {identifier: i for i, identifier in enumerate(self.document_ids)}
        self.ranker = NativeRanker(self.document_ids)
        self.sources = np.asarray([row['source'] for row in self.catalog])
        self.dates = np.asarray([_date(row['date']) if row.get('date') else '' for row in self.catalog])
        if any(row['source'] == 'ecthr_pcr' and not row.get('date') for row in self.catalog):
            raise ValueError('Legal index lacks candidate dates')
        self._authorized_queries = {}
        self._authorized_query_cache_manifests = {}
        self._confirmation_permit = None

    def close(self):
        self.vectors._mmap.close()
        if getattr(self.offsets, '_mmap', None) is not None:
            self.offsets._mmap.close()

    def bind_queries(self, query_path, split, *, query_manifest_sha256=None,
                     freeze_permit=None, freeze_permit_sha256=None, invocation_time=None):
        """Authenticate a complete native table before granting exact-row access."""
        now = time.time()
        invocation_time = now if invocation_time is None else invocation_time
        if (type(invocation_time) not in {int, float} or not np.isfinite(invocation_time)
                or invocation_time > now):
            raise ValueError('Query authorization requires a finite invocation time no later than the actual clock')
        source = self.manifest['identity']['source']
        declared = source['query_tables'].get(split)
        if split not in {'dev', 'confirmation'} or declared is None:
            raise ValueError('Source does not declare this native query role')
        permit = None
        if split == 'confirmation':
            permit = _authorize_confirmation(
                self, declared['sha256'], query_manifest_sha256,
                freeze_permit, freeze_permit_sha256, invocation_time)
        elif freeze_permit is not None or freeze_permit_sha256 is not None:
            raise ValueError('A confirmation permit is not an implicit development configuration field')
        # Authorization above MUST precede hashing or parsing held-out queries.
        query_path = _existing(query_path)
        identity = _file(query_path)
        if identity['sha256'] != declared['sha256'] or identity['bytes'] != declared['bytes']:
            raise ValueError('Queries differ from the complete native source declaration')
        queries = read_queries(query_path, [source['source']], split)
        with query_path.open(encoding='utf-8') as handle:
            actual_rows = sum(1 for _ in handle)
        if (len(queries) != declared['rows'] or actual_rows != declared['rows']
                or len({query['id'] for query in queries}) != len(queries)):
            raise ValueError('Native query denominator differs; no convenience subsets are admitted')
        self._authorized_queries.update({(split, query['id']): _json_sha(query) for query in queries})
        self._authorized_query_cache_manifests[split] = query_manifest_sha256
        return queries, identity, permit

    def _access(self, query):
        role = query.get('split')
        if (role not in {'dev', 'confirmation'}
                or self._authorized_queries.get((role, query.get('id'))) != _json_sha(query)):
            raise ValueError('Scoring/encoding requires this exact query under an authenticated native role')

    def admissibility(self, query):
        self._access(query)
        if query['source'] != self.manifest['identity']['source']['source']:
            raise ValueError('Query source differs from the declared complete native corpus')
        allowed = self.sources == query['source']
        for identifier in [query['id'], *query.get('excluded_ids', []), query.get('source_document_id')]:
            if identifier in self.positions:
                allowed[self.positions[identifier]] = False
        if query['source'] == 'ecthr_pcr':
            if not query.get('source_document_id'):
                raise ValueError('Legal query requires an explicit source_document_id for self-exclusion')
            allowed &= self.dates < _date(query.get('date'))
        positives = query['positive_ids']
        if not positives or len(positives) != len(set(positives)):
            raise ValueError('Native positives must be nonempty and unique')
        if any(identifier not in self.positions or not allowed[self.positions[identifier]] for identifier in positives):
            raise ValueError('A native positive is missing/inadmissible; qrels must never be narrowed')
        grades = query.get('positive_grades', {})
        if not isinstance(grades, dict) or set(grades) - set(positives):
            raise ValueError('Native positive grades differ from the complete positive axis')
        for identifier in positives:
            grade = grades.get(identifier, 1)
            if (type(grade) not in {int, float} or not np.isfinite(grade)
                    or grade < 1 or grade != int(grade)):
                raise ValueError('Native positive grades must be finite positive integral numbers')
        return allowed

    def search(self, query_vector, query, *, device='cpu', vector_batch=65536):
        """Exact top-1000 from reusable stored state; all masks precede top-k."""
        _positive_integer(vector_batch, 'vector_batch')
        allowed = self.admissibility(query)
        if isinstance(query_vector, torch.Tensor):
            query_vector = query_vector.detach().cpu().numpy()
        value = np.asarray(query_vector, dtype=np.float32)
        if value.shape != (self.manifest['axes']['dimension'],) or not np.isfinite(value).all():
            raise ValueError('Query vector does not match the stored native coordinate axis')
        norm = float(np.linalg.norm(value))
        value = value / norm if norm else np.zeros_like(value)
        result = np.full(len(self.document_ids), -np.inf, dtype=np.float32)
        gpu_query = torch.from_numpy(value).to(device) if str(device).startswith('cuda') else None
        for start in range(0, len(self.vectors), vector_batch):
            end = min(start + vector_batch, len(self.vectors))
            if gpu_query is None:
                vectors = np.asarray(self.vectors[start:end], dtype=np.float32)
                lengths = np.linalg.norm(vectors, axis=1)
                scores = np.divide(vectors @ value, lengths, out=np.zeros(end - start, dtype=np.float32), where=lengths != 0)
            else:
                # One bounded CPU copy makes the read-only mmap safe for Torch;
                # only this coordinate batch, never the whole index, enters GPU.
                vectors = torch.from_numpy(np.array(self.vectors[start:end], dtype=np.float32, copy=True)).to(device)
                lengths = torch.linalg.vector_norm(vectors, dim=1)
                scores = torch.where(lengths == 0, 0., (vectors @ gpu_query) / torch.where(lengths == 0, 1., lengths)).cpu().numpy()
            first = int(np.searchsorted(self.offsets, start, side='right') - 1)
            last = int(np.searchsorted(self.offsets, end - 1, side='right') - 1)
            local_starts = np.maximum(self.offsets[first:last + 1], start) - start
            result[first:last + 1] = np.maximum(result[first:last + 1], np.maximum.reduceat(scores, local_starts))
        ranked = self.ranker.top(result, allowed, cutoff=1000)
        positive_scores = {identifier: float(result[self.positions[identifier]]) for identifier in query['positive_ids']}
        return {'ranked': ranked, 'positive_scores': positive_scores, 'admissible_candidates': int(allowed.sum())}


def load_index(directory, manifest_sha256):
    return StoredIndex(directory, manifest_sha256)


def confirmation_bindings(index, query_sha256, query_manifest_sha256):
    """Exact binding object an external, prospectively frozen permit must carry."""
    identity = index.manifest['identity']
    composer = identity['composer']
    return {'source': identity['source']['source'],
            'source_manifest_sha256': identity['source']['manifest']['sha256'],
            'corpus_sha256': identity['source']['corpus']['sha256'],
            'document_cache_manifest_sha256': identity['document_cache_manifest']['sha256'],
            'queries_sha256': _sha(query_sha256), 'query_cache_manifest_sha256': _sha(query_manifest_sha256),
            'checkpoint_sha256': composer.get('checkpoint', {}).get('sha256'),
            'composer_identity_sha256': _json_sha(composer), 'index_manifest_sha256': index.manifest_sha256,
            'index_identity_sha256': index.manifest['identity_sha256'],
            'evaluation_implementation_sha256': digest(Path(__file__))}


def _authorize_confirmation(index, query_sha256, query_manifest_sha256, permit_path, permit_sha256, invocation_time):
    if not permit_path or not permit_sha256:
        raise ValueError('Confirmation evaluation is closed without an explicit immutable freeze permit and SHA256 pin')
    path = _existing(permit_path)
    if path.stat().st_mode & 0o222 or digest(path) != _sha(permit_sha256):
        raise ValueError('Freeze permit must already be read-only and match its immutable SHA256 pin')
    permit = _read_json(path)
    if (permit.get('schema') != SCHEMA or permit.get('purpose') != 'phase2_state_budget_confirmation'
            or permit.get('allow_confirmation') is not True or permit.get('confirmation_unopened_at_freeze') is not True):
        raise ValueError('Permit does not explicitly authorize prospective confirmation scoring')
    frozen = permit.get('frozen_unix_seconds')
    if type(frozen) not in {int, float} or not np.isfinite(frozen) or not index.manifest['completed_unix_seconds'] <= frozen <= invocation_time or path.stat().st_mtime > invocation_time:
        raise ValueError('Freeze must postdate the exact published index and precede this evaluation invocation')
    if permit.get('bindings') != confirmation_bindings(index, query_sha256, query_manifest_sha256):
        raise ValueError('Freeze source/query/corpus/cache/checkpoint/index/code identities differ')
    index._confirmation_permit = _file(path)
    return index._confirmation_permit


@torch.inference_mode()
def encode_queries(index, features, queries, *, device='cpu', batch_size=32):
    """Pool cached full native query blocks and apply only the exported query head.

    This is timed separately from search. Tokenizer/backbone work is a previously
    bound cache-production cost, NOT silently included in or claimed as latency.
    No document features, composer, source text, or selected checkpoint is read.
    """
    _positive_integer(batch_size, 'batch_size')
    if not queries or len({query['id'] for query in queries}) != len(queries):
        raise ValueError('A nonempty unique authenticated query population is required')
    for query in queries:
        index._access(query)
    splits = {query['split'] for query in queries}
    if len(splits) != 1:
        raise ValueError('One complete authoritative native query split is required')
    split = next(iter(splits))
    source, interface = index.manifest['identity']['source'], index.manifest['identity']['document_feature_interface']
    directory = features.directory if isinstance(features, FeatureStore) else _existing(features)
    manifest_path = directory / 'manifest.json'
    manifest_pin = index._authorized_query_cache_manifests.get(split)
    if manifest_pin is not None and digest(manifest_path) != manifest_pin:
        raise ValueError('Query cache manifest differs from the authorized immutable pin')
    manifest = _read_json(manifest_path)
    identity = manifest['identity']
    declared = source['query_tables'].get(split)
    if declared is None or identity['input_sha256'] != declared['sha256'] or len(queries) != declared['rows']:
        raise ValueError('Query cache is not the complete source-declared native query table')
    if (identity['role'] != 'query' or identity.get('limit', 0) != 0 or manifest['dimension'] != interface['dimension']
            or identity['encoder'] != interface['encoder'] or identity['precision'] != interface['precision']
            or identity.get('query_length_policy') != 'full_native_blocks'
            or identity.get('query_block_aggregation') != 'normalize_content_count_weighted_sum_of_unit_native_blocks'):
        raise ValueError('Query features must use the compatible, complete native full-block interface')
    # Only authenticated source/role/cache metadata may admit feature payloads.
    if isinstance(features, FeatureStore):
        if features.manifest != manifest:
            raise ValueError('Loaded query features differ from the authenticated cache manifest')
    else:
        features = FeatureStore(directory)
    if set(features.by_id) != {query['id'] for query in queries}:
        raise ValueError('Complete native query and feature axes differ')
    for query in queries:
        row = features.by_id[query['id']]
        _counts(row)
        if (query['source'] != source['source'] or row['source'] != query['source'] or row['split'] != query['split']
                or row['text_sha256'] != hashlib.sha256(query['text'].encode('utf-8')).hexdigest()):
            raise ValueError('Query source/split/text and frozen feature identity differ')
    projection = index.manifest['identity']['query_projection']
    if projection['class'] == 'Projection':
        from retrieval import Projection
        head = Projection(interface['dimension'], projection['hidden'])
        state = torch.load(index.directory / projection['artifact'], map_location='cpu', weights_only=True)
        if (state['schema'] != SCHEMA or state['class'] != 'Projection' or state['dimension'] != interface['dimension']
                or state['hidden'] != projection['hidden']):
            raise ValueError('Exported selected query projection interface differs')
        head.load_state_dict(state['state_dict'], strict=True)
    elif projection['class'] == 'Identity' and projection['artifact'] is None:
        head = nn.Identity()
    else:
        raise ValueError('Unsupported exported query projection')
    head.eval().requires_grad_(False).to(device)
    _sync(device)
    started = time.perf_counter()
    vectors = np.empty((len(queries), interface['dimension']), dtype=np.float32)
    for start in range(0, len(queries), batch_size):
        batch = torch.stack([features.query(query['id']) for query in queries[start:start + batch_size]]).to(device)
        encoded = head(batch)
        if not bool(torch.isfinite(encoded).all()):
            raise ValueError('Query projection emitted nonfinite coordinates')
        vectors[start:start + len(batch)] = encoded.float().cpu().numpy()
    _sync(device)
    return vectors, {'cached_query_pooling_and_projection_seconds': time.perf_counter() - started,
                     'query_native_cache_production_seconds_reported': sum(float(segment['seconds']) for segment in manifest.get('segments', [])),
                     'cost_scope': 'Cached full native block pooling plus selected query head only; backbone/tokenization cache production is separate and not re-executed'}


def _evaluation_config(config):
    cfg = _config(config, EVALUATE_DEFAULTS, {'index', 'index_manifest_sha256', 'queries', 'query_features', 'output'})
    if cfg['split'] not in {'dev', 'confirmation'}:
        raise ValueError('Only explicit native dev or permitted confirmation evaluation is supported')
    _positive_integer(cfg['vector_batch'], 'vector_batch')
    _positive_integer(cfg['query_microbatch'], 'query_microbatch')
    _sha(cfg['index_manifest_sha256'])
    for key in ('index', 'queries', 'query_features'):
        cfg[key] = str(_existing(cfg[key]))
    cfg['output'] = str(_output(cfg['output']))
    if cfg['split'] == 'confirmation' and (not cfg['freeze_permit'] or not cfg['freeze_permit_sha256']):
        raise ValueError('Confirmation is closed by default; supply a prospective immutable freeze permit')
    if cfg['freeze_permit'] is not None:
        cfg['freeze_permit'] = str(_existing(cfg['freeze_permit']))
        _sha(cfg['freeze_permit_sha256'])
    return cfg


def evaluate(config):
    """Authenticate, independently encode queries, then search one reusable index."""
    invocation_time, started = time.time(), time.perf_counter()
    cfg = _evaluation_config(config)
    index = load_index(cfg['index'], cfg['index_manifest_sha256'])
    temporary = None
    try:
        index_loaded = time.perf_counter()
        source = index.manifest['identity']['source']
        query_manifest = _file(Path(cfg['query_features']) / 'manifest.json')
        queries, query_identity, permit = index.bind_queries(
            cfg['queries'], cfg['split'], query_manifest_sha256=query_manifest['sha256'],
            freeze_permit=cfg['freeze_permit'], freeze_permit_sha256=cfg['freeze_permit_sha256'],
            invocation_time=invocation_time)
        features = FeatureStore(cfg['query_features'])
        if features.manifest['identity']['input_sha256'] != query_identity['sha256']:
            raise ValueError('Authoritative query/qrel table and query cache differ')
        if len(features.rows) != len(queries):
            raise ValueError('Native query feature denominator differs')
        for query in queries:
            index.admissibility(query)
        authenticated = time.perf_counter()
        query_vectors, query_costs = encode_queries(index, features, queries, device=cfg['device'], batch_size=cfg['query_microbatch'])
        output = Path(cfg['output'])
        temporary = _temporary(output)
        runs, rank_indices, rank_scores = {}, [], []
        positive_indices, positive_scores, positive_grades, rank_offsets, positive_offsets = [], [], [], [0], [0]
        query_axes = []
        _sync(cfg['device'])
        search_started = time.perf_counter()
        with (temporary / 'predictions.jsonl').open('w', encoding='utf-8') as handle:
            for i, query in enumerate(queries):
                result = index.search(query_vectors[i], query, device=cfg['device'], vector_batch=cfg['vector_batch'])
                ranked = result['ranked']
                runs[query['id']] = ranked
                rank_indices.extend(index.positions[identifier] for identifier, _ in ranked)
                rank_scores.extend(score for _, score in ranked)
                rank_offsets.append(len(rank_indices))
                positive_indices.extend(index.positions[identifier] for identifier in query['positive_ids'])
                positive_scores.extend(result['positive_scores'][identifier] for identifier in query['positive_ids'])
                positive_grades.extend(int(query.get('positive_grades', {}).get(identifier, 1)) for identifier in query['positive_ids'])
                positive_offsets.append(len(positive_indices))
                axis = {key: query[key] for key in ('id', 'source', 'split', 'date', 'source_document_id', 'excluded_ids') if key in query}
                axis['admissible_candidates'] = result['admissible_candidates']
                axis['positive_ids'] = query['positive_ids']
                axis['positive_grades'] = {identifier: int(query.get('positive_grades', {}).get(identifier, 1)) for identifier in query['positive_ids']}
                feature = features.by_id[query['id']]
                axis['native_query_content_tokens'] = int(feature['tokens'])
                axis['native_query_blocks'] = len(feature['leaves'])
                axis['positive_stored_vector_counts'] = {
                    identifier: int(index.offsets[index.positions[identifier] + 1] - index.offsets[index.positions[identifier]])
                    for identifier in query['positive_ids']}
                query_axes.append(axis)
                handle.write(json.dumps({'query_id': query['id'], 'ranked': ranked,
                                         'positive_scores': result['positive_scores'], 'native_axis': axis}, allow_nan=False) + '\n')
        _sync(cfg['device'])
        search_seconds = time.perf_counter() - search_started
        metric_started = time.perf_counter()
        metrics = native_metrics(queries, runs)
        metric_seconds = time.perf_counter() - metric_started
        _save_json(temporary / 'metrics.json', metrics)
        _save_json(temporary / 'native_axes.json', {'source': source['source'], 'split': cfg['split'],
                    'candidate_count': len(index.document_ids), 'query_count': len(queries), 'queries': query_axes,
                    'candidate_mask': 'same source; query ID, explicit exclusions and source_document_id; legal candidate.date < query.date BEFORE exact top-1000',
                    'tie_policy': 'exact descending document ID, no near-tie tolerance',
                    'graded_positive_policy': 'all authoritative native positive IDs and grades, no narrowing'})
        np.savez_compressed(temporary / 'predictions.npz', document_ids=np.asarray(index.document_ids),
                            document_sources=index.sources, document_dates=index.dates,
                            query_ids=np.asarray([query['id'] for query in queries]),
                            rank_offsets=np.asarray(rank_offsets, dtype=np.int64),
                            rank_indices=np.asarray(rank_indices, dtype=np.int64), rank_scores=np.asarray(rank_scores, dtype=np.float32),
                            positive_offsets=np.asarray(positive_offsets, dtype=np.int64),
                            positive_indices=np.asarray(positive_indices, dtype=np.int64),
                            positive_scores=np.asarray(positive_scores, dtype=np.float32), positive_grades=np.asarray(positive_grades, dtype=np.int32))
        # All score-bearing files, native axes, and metrics are covered by the
        # immutable evaluation manifest. Its externally returned pin detects an
        # attacker updating both a score and that score's local checksum.
        for entry in (query_identity, query_manifest, permit):
            if entry is not None and digest(Path(entry['path'])) != entry['sha256']:
                raise ValueError('Query population/cache/freeze changed during evaluation')
        if digest(index.directory / 'manifest.json') != index.manifest_sha256:
            raise ValueError('Index manifest changed during evaluation')
        for name, entry in index.manifest['artifacts'].items():
            if digest(index.directory / name) != entry['sha256']:
                raise ValueError('Stored scoring state changed during evaluation')
        _check_code(index.manifest['identity']['consumed_sources'])
        if digest(Path(__file__)) != index.manifest['identity']['implementation']['sha256']:
            raise ValueError('Evaluation implementation changed')
        artifacts = _artifact_table(temporary, ['predictions.jsonl', 'predictions.npz', 'native_axes.json', 'metrics.json'])
        manifest = {'schema': SCHEMA, 'kind': 'phase2_state_budget_evaluation', 'complete': True,
                    'completed_unix_seconds': time.time(), 'config': cfg,
                    'bindings': {'index_manifest_sha256': index.manifest_sha256,
                                 'index_identity_sha256': index.manifest['identity_sha256'], 'query_table': query_identity,
                                 'query_cache_manifest': query_manifest, 'freeze_permit': permit,
                                 'implementation_sha256': digest(Path(__file__))},
                    'interpretation': index.manifest['composition']['interpretation'],
                    'query_independent_index_reused': True, 'query_conditional_composition': False,
                    'artifacts': artifacts, 'storage': {}, 'index_storage': index.manifest['storage'],
                    'timings': {'index_authentication_and_mmap_seconds': index_loaded - started,
                                'query_input_authentication_seconds': authenticated - index_loaded,
                                **query_costs, 'search_and_raw_prediction_stream_seconds': search_seconds,
                                'native_metric_seconds': metric_seconds,
                                'total_seconds_before_manifest_publication': time.perf_counter() - started},
                    'runtime': {'device': cfg['device'], 'torch': torch.__version__, 'numpy': np.__version__},
                    'memory': _memory(cfg['device'])}
        _publish_manifest(temporary, manifest)
        _commit(temporary, output)
        temporary = None
        return {'evaluation': str(output), 'evaluation_manifest_sha256': digest(output / 'manifest.json'),
                'metrics': metrics, 'timings': manifest['timings'], 'index_storage': index.manifest['storage']}
    finally:
        index.close()
        if temporary is not None and temporary.exists():
            shutil.rmtree(temporary)


def load_evaluation(directory, manifest_sha256):
    """Authenticate raw scores/axes/metrics before consuming an evaluation."""
    directory, manifest = _authenticate(directory, manifest_sha256, 'phase2_state_budget_evaluation')
    return {'manifest': manifest, 'metrics': _read_json(directory / 'metrics.json'),
            'native_axes': _read_json(directory / 'native_axes.json'), 'predictions': str(directory / 'predictions.npz')}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=['index', 'evaluate'])
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    result = build_index(_read_json(args.config)) if args.command == 'index' else evaluate(_read_json(args.config))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
