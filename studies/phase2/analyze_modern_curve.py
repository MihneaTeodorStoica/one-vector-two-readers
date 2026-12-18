"""Read-only CPU1 summary of a completed source-bound ModernComposer stage.

Required: --run RUN --expected-step N --output NEW.json. N is a scientific
1000-update boundary, or 8 for the actual scientific GPU recovery smoke only.
Optional --export MANIFEST and --cli-receipt JSON (repeatable) bind existing DEV
exports and outer CLI clocks explicitly; neither discovers or evaluates data.
Schema phase2_modern_curve_analysis/1 includes provenance, all recorded DEV
points/retained query metrics, 1000-update windows, canonical/attempted exposure,
checkpoint/index contracts and clock boundaries. Failures produce a new error
JSON and a nonzero exit; no input, model, rank, mask or prediction is rewritten.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import statistics
import sys
import time
import zipfile

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
SCHEMA = 'phase2_modern_curve_analysis/1'
THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def value_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class Inputs:
    """Hash once, record exact bytes, and reject inputs changing during analysis."""
    def __init__(self):
        self.files, self.stamps = {}, {}

    @staticmethod
    def stamp(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns

    def bind(self, path, expected=None):
        path = Path(path).resolve(strict=True)
        key = str(path)
        if key not in self.files:
            before = self.stamp(path)
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                    digest.update(chunk)
            require(before == self.stamp(path), f'Input changed while hashing: {path}')
            self.files[key] = {'file': key, 'sha256': digest.hexdigest(), 'bytes': before[2]}
            self.stamps[key] = before
        require(self.stamps[key] == self.stamp(path), f'Input changed during analysis: {path}')
        row = self.files[key]
        require(expected is None or expected == row['sha256'], f'SHA256 differs: {path}')
        return dict(row)

    def reference(self, identity):
        return self.bind(identity['file'], identity['sha256'])

    def json(self, path, expected=None):
        identity = self.bind(path, expected)
        with Path(identity['file']).open() as handle:
            return json.load(handle, parse_constant=lambda value: require(False, f'Nonfinite JSON constant: {value}'))

    def rows(self, path):
        self.bind(path)
        with Path(path).open() as handle:
            for line, text in enumerate(handle, 1):
                if not text.strip():
                    continue
                try:
                    row = json.loads(text, parse_constant=lambda value: require(False, f'Nonfinite JSON constant: {value}'))
                    require(isinstance(row, dict), 'JSONL record is not an object')
                except (ValueError, TypeError) as exc:
                    raise ValueError(f'{path}:{line}: invalid record (not skipped): {exc}') from exc
                yield line, row

    def stable(self):
        for name, stamp in self.stamps.items():
            require(self.stamp(Path(name)) == stamp, f'Input changed during analysis: {name}')


def stats(values):
    values = list(values)
    require(values and all(math.isfinite(float(value)) for value in values), 'Missing/nonfinite numerical observations')
    return {'n': len(values), 'min': min(values), 'mean': statistics.fmean(values),
            'median': statistics.median(values), 'max': max(values)}


def metadata(inputs, directory, manifest):
    """Only mmap authenticated training-shard metadata; never build FeatureStore."""
    records = {}
    for entry in manifest['shards']:
        path = Path(directory) / entry['file']
        inputs.bind(path, entry['sha256'])
        shard = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
        require(shard['identity'] == manifest['identity'] and len(shard['records']) == entry['records'],
                f'Training shard identity/record count differs: {path}')
        require(tuple(shard['vectors'].shape) == (entry['vectors'], manifest['dimension']), f'Shard vector axes differ: {path}')
        tokens = leaves = 0
        for row in shard['records']:
            length, offset = row['leaves'], row['offset']
            require(row['id'] not in records and type(length) is int and length > 0
                    and 0 <= offset <= offset + length <= entry['vectors']
                    and len(row['counts']) == length and sum(row['counts']) == row['tokens'],
                    f'Training metadata accounting differs: {path}')
            records[row['id']] = {key: row.get(key) for key in ('source', 'split', 'group', 'tokens', 'leaves')}
            tokens += row['tokens']; leaves += length
        require(tokens == entry['source_tokens'] and leaves == entry['vectors'], f'Shard dose totals differ: {path}')
        del shard
    require(len(records) == sum(row['records'] for row in manifest['shards']), 'Training metadata population differs')
    return records


class Dose:
    def __init__(self, documents, queries):
        self.documents, self.queries = documents, queries
        self.d, self.q = Counter(), Counter()

    def add(self, row, queries=True):
        ids = row['document_ids']
        require(len(ids) == len(set(ids)) == row['candidate_count'], 'Document/candidate axes differ')
        require(all(identifier in self.documents for identifier in ids), 'Logged document lacks authenticated training metadata')
        require(sum(self.documents[d]['tokens'] for d in ids) == row['document_token_presentations']
                and sum(self.documents[d]['leaves'] for d in ids) == row['leaf_presentations'], 'Logged document dose differs')
        self.d.update(ids)
        if queries:
            qids = row['query_ids']
            require(len(qids) == len(set(qids)) and all(q in self.queries for q in qids), 'Logged query metadata/axes differ')
            self.q.update(qids)

    @staticmethod
    def axis(counts, records, query=False):
        seen = list(counts)
        return {'presentations': sum(counts.values()), 'unique_IDs': len(seen),
                'source_token_presentations': sum(count * records[key]['tokens'] for key, count in counts.items()),
                'native_block_presentations': sum(count * records[key]['leaves'] for key, count in counts.items()),
                'unique_ID_source_tokens': sum(records[key]['tokens'] for key in seen),
                'unique_ID_native_blocks': sum(records[key]['leaves'] for key in seen),
                'repeated_ID_presentations': sum(counts.values()) - len(seen),
                'presentations_per_seen_ID_histogram': dict(sorted(Counter(counts.values()).items())),
                'sorted_seen_IDs_sha256': value_sha(sorted(seen)),
                **({} if query else {'unique_operational_content_groups': len({records[key]['group'] for key in seen})})}

    def summary(self):
        sources = sorted({self.documents[d]['source'] for d in self.d} | {self.queries[q]['source'] for q in self.q})
        return {'documents': self.axis(self.d, self.documents), 'queries': self.axis(self.q, self.queries, True),
                'by_source': {source: {
                    'documents': self.axis(Counter({d: n for d, n in self.d.items() if self.documents[d]['source'] == source}), self.documents),
                    'queries': self.axis(Counter({q: n for q, n in self.q.items() if self.queries[q]['source'] == source}), self.queries, True)}
                    for source in sources}}


def pool_key(row, audit=False):
    return value_sha([row['step'], row['document_ids'], row['document_token_presentations'], row['leaf_presentations'],
                      row['assumed_negatives_per_query'] if audit else row['effective_assumed_negatives_per_query']])


def checkpoint(inputs, path, cfg, step):
    artifact = inputs.bind(path)
    state = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
    require(state['config'] == cfg and state['step'] == step, f'Checkpoint config/step differs: {path}')
    model = state['model']
    signature = modern._json_sha({'schema': modern.SCHEMA, 'architecture': cfg['modern']['architecture'], 'dimension': 768})
    require(model['_modern_architecture_signature'].dtype == torch.uint8
            and bytes(model['_modern_architecture_signature'].tolist()).hex() == signature
            and int(model['_modern_completed_updates']) == step, f'Checkpoint architecture/dose differs: {path}')
    tensors = {name: tensor for name, tensor in model.items() if not name.startswith('_modern_')}
    require(all(value.device.type == 'cpu' and value.dtype == torch.float32 for value in tensors.values()), 'Saved master parameter axes/dtypes differ')
    counts = {prefix: sum(value.numel() for name, value in tensors.items() if name.startswith(prefix + '.'))
              for prefix in ('composer', 'query', 'document')}
    require(counts['query'] == counts['document'] == 197504 and sum(counts.values()) == sum(value.numel() for value in tensors.values()),
            'Matched native head/parameter axes differ')
    require(state['scheduler']['last_epoch'] == step, 'Saved scheduler update differs')
    lrs = [group['lr'] for group in state['optimizer']['param_groups']]
    require(lrs and all(value == cfg['lr'] * modern.wsd_multiplier(step + 1) for value in lrs), 'Saved next-update LR differs')
    seen = {name: set(tuple(value) if isinstance(value, list) else value for value in state[name])
            for name in ('seen_documents', 'seen_queries', 'seen_edges')}
    require(all(len(seen[name]) == len(state[name]) for name in seen), 'Duplicate checkpoint seen-state entries')
    evidence = {'artifact': artifact, 'step': step, 'attempt_id': state['attempt_id'],
                'recoverable': True, 'availability': 'present_authenticated_and_inspected', 'tensor_metadata_inspected': True,
                'best_step': state['best_step'], 'best_development': state['best'] if state['best_step'] else None,
                'elapsed_inclusive_saved_clock_seconds': state['elapsed'], 'architecture_signature_sha256': signature,
                'parameter_counts': counts, 'trainable_parameters': sum(counts.values()),
                'parameter_shapes_dtypes': {name: {'shape': list(value.shape), 'dtype': str(value.dtype)} for name, value in tensors.items()},
                'optimizer_next_update_LRs': lrs, 'optimizer_state_parameter_count': len(state['optimizer']['state']),
                'scheduler': state['scheduler'],
                'seen_state': {name: {'count': len(values), 'sorted_sha256': value_sha(sorted(values))} for name, values in seen.items()},
                'resume_axes_present': all(name in state for name in ('optimizer', 'scheduler', 'sampler', 'torch_rng', 'cuda_rng', 'python_rng', 'numpy_rng'))}
    return evidence, seen


def archive_metadata(inputs, path, summary):
    identity = inputs.bind(path)
    headers = {}
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            require(member.endswith('.npy') and '/' not in member, 'Unexpected native DEV archive member')
            with archive.open(member) as handle:
                version = np.lib.format.read_magic(handle)
                require(version in {(1, 0), (2, 0)}, f'Unsupported explicit NPY schema: {version}')
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, fortran, dtype = reader(handle)
                require(not dtype.hasobject, 'Object/pickle DEV archives are not accepted')
                headers[member[:-4]] = {'shape': list(shape), 'dtype': str(dtype), 'fortran_order': fortran}
    require(set(headers) == {'document_ids', 'query_ids', 'rank_offsets', 'rank_indices', 'rank_scores'}, 'Native DEV archive axes differ')
    require(headers['document_ids']['shape'] == [summary['candidate_count']]
            and headers['query_ids']['shape'] == [summary['query_count']]
            and headers['rank_offsets']['shape'] == [summary['query_count'] + 1]
            and headers['rank_indices']['shape'] == headers['rank_scores']['shape'], 'Native DEV archive dimensions differ')
    with np.load(path, allow_pickle=False) as archive:
        qids = archive['query_ids'].tolist()
    require(len(set(qids)) == len(qids) and set(qids) == set(summary['per_query']), 'Retained DEV query axes differ')
    return {'artifact': identity, 'array_headers': headers, 'ordered_query_IDs_sha256': value_sha(qids),
            'ranks_scores_and_masks_reconstructed': False}


def clocks(intervals):
    require(all(math.isfinite(start) and math.isfinite(end) and end >= start for start, end in intervals), 'Invalid observed clock interval')
    if not intervals:
        return {'observations': 0, 'sum_observed_wall_seconds': None, 'inclusive_first_start_to_last_end_seconds': None,
                'union_observed_wall_seconds': None, 'maximum_observed_overlap_within_this_run': None}
    events = sorted([(start, 1) for start, _ in intervals] + [(end, -1) for _, end in intervals], key=lambda item: (item[0], item[1]))
    active = peak = 0
    union = 0.
    previous = events[0][0]
    for at, change in events:
        if active:
            union += at - previous
        active += change; peak = max(peak, active); previous = at
    return {'observations': len(intervals), 'sum_observed_wall_seconds': sum(end - start for start, end in intervals),
            'inclusive_first_start_to_last_end_seconds': max(end for _, end in intervals) - min(start for start, _ in intervals),
            'union_observed_wall_seconds': union, 'maximum_observed_overlap_within_this_run': peak}


def launch_accounting(inputs, run_id, cfg, sources, extra):
    records, inner_intervals, outer = [], [], defaultdict(list)
    process_cpu = {}
    external_paths = set()
    for path in sorted((modern.SCRATCH / 'launches').glob(run_id + '_*.json')):
        if not re.fullmatch(re.escape(run_id) + r'_\d+\.json', path.name):
            continue
        launch = inputs.json(path)
        require(launch['schema'] == modern.SCHEMA and launch['config_sha256'] == modern._json_sha(cfg)
                and launch['sources'] == sources and launch['backend'] == modern.BACKEND_IDENTITY, 'Internal launch identity differs')
        entry = {'launch_artifact': inputs.bind(path), 'launch': launch, 'returned': None}
        returned_path = path.with_name(path.stem + '_returned.json')
        if returned_path.exists():
            returned = inputs.json(returned_path)
            inputs.reference(returned['launch'])
            require(Path(returned['launch']['file']).resolve() == path.resolve()
                    and returned['status'] in {'returned', 'failed'}, 'Internal returned receipt identity differs')
            pending = returned.get('pending_update_if_failed')
            entry['returned'] = {key: value for key, value in returned.items() if key != 'pending_update_if_failed'}
            entry['returned']['pending_work_if_failed'] = None if pending is None else {
                key: value for key, value in pending.items() if key not in {'positive_mask', 'allowed_mask'}}
            entry['returned_artifact'] = inputs.bind(returned_path)
            inner_intervals.append((launch['started_unix'], launch['started_unix'] + returned['wall_seconds']))
            cpu = returned['cpu_user_seconds'] + returned['cpu_system_seconds']
            process_cpu[launch['pid']] = max(process_cpu.get(launch['pid'], 0.), cpu)
        external = path.with_name(path.stem + '_external_exit.json')
        if external.exists():
            external_paths.add(external.resolve())
        records.append(entry)
    external_paths.update(extra)
    receipts = []
    for path in sorted(external_paths):
        row = inputs.json(path)
        launch = inputs.json(row['launch']['file'], row['launch']['sha256'])
        require(launch['sources'] == sources and launch['backend'] == modern.BACKEND_IDENTITY
                and launch['config_sha256'] == modern._json_sha(cfg), 'Outer CLI launch identity differs')
        if row.get('schema') == 'phase2_modern_external_cli_exit/1':
            inputs.reference(row['observer'])
            config = inputs.json(row['config']['file'], row['config']['sha256'])
            require(modern.train_native.DEFAULTS | config == cfg, 'External CLI config differs')
            command = row['command']
            require(command == launch.get('command', command) and str(modern.MODULE) in command and 'train' in command,
                    'External CLI command differs')
            interval = row['started_unix'], row['exited_unix']
            kind = 'external_child_exit_unix_clock'
        else:
            require({'argv', 'returncode', 'wall_seconds', 'stdout', 'resources'} <= set(row), 'Unknown outer CLI receipt schema')
            require(row['argv'] == launch['argv'] and str(modern.MODULE) in row['argv'] and 'train' in row['argv'], 'Outer CLI argv differs')
            config = inputs.json(launch['config']['file'], launch['config']['sha256'])
            require(modern.train_native.DEFAULTS | config == cfg, 'Outer CLI config differs')
            inputs.reference(row['stdout']); inputs.reference(row['resources'])
            interval = launch['started_unix'], launch['started_unix'] + row['wall_seconds']
            kind = 'outer_wrapper_measured_duration_unix_anchor'
        outer[kind].append(interval)
        receipts.append({'artifact': inputs.bind(path), 'receipt': row, 'clock_kind': kind,
                         'start_unix': interval[0], 'end_unix_or_duration_anchored_estimate': interval[1]})
    return {'internal_invocations_including_failures': records, 'internal_invocation_clocks': clocks(inner_intervals),
            'outer_CLI_receipts': receipts, 'outer_CLI_clocks_by_measurement_kind': {kind: clocks(values) for kind, values in outer.items()},
            'sum_latest_process_cumulative_CPU_seconds_by_PID': sum(process_cpu.values()) if process_cpu else None,
            'boundaries': [
                'Internal run() wall excludes CLI imports/preflight and the later completed-manifest publication. A returned internal receipt is not proof of successful outer CLI exit.',
                'All failed/replayed launches remain included. Missing returned/outer receipts are unobserved, not zero cost or an inferred process exit.',
                'CPU counters and RSS are process-lifetime observations, not training-only costs. Repeated observations of one PID are not summed as independent CPU work.',
                'Wall sums are work across invocations; inclusive clocks include scheduling gaps, and union clocks remove observed overlap. Internal and outer clocks overlap and must not be added.',
                'Overlap is only among supplied/discovered invocations of this run. No evidence of other jobs, GPU exclusivity, CPU isolation or scheduler ownership is inferred. Duration-anchored ends are cross-clock estimates.']}


def analyze(args, inputs):
    global torch, modern, np
    for key in THREADS:
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path[:0] = [str(BASE), str(ROOT / 'src')]
    os.chdir(ROOT)  # Frozen configurations use repository-relative input paths.
    import torch
    import numpy as np
    import modern_train as modern
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out, end = args.run, args.expected_step
    require(out.is_relative_to(BASE) and out.is_dir(), 'Run must be an existing Phase2 directory')
    resolved = inputs.json(out / 'resolved.json')
    cfg = resolved['config']
    require(cfg['modern']['role'] == 'scientific50000', 'Only scientific50000 runs are accepted, not operational8 selection')
    require(type(end) is int and 1 <= end <= 50000 and (end == 8 or end % 1000 == 0), 'Use scientific multiples of1000, or explicitly labelled recovery smoke8')
    cfg = modern.preflight(cfg)  # Source/config/input manifests only; no model/store construction.
    require(out.name == cfg['run_id'], 'Run directory/config run_id differs')
    sources = modern._sources()
    for identity in sources.values():
        inputs.reference(identity['file'] if isinstance(identity['file'], dict) else identity)
    for identity in cfg['modern']['pins']['inputs'].values():
        inputs.reference(identity)
    require(resolved['source_sha256'] == modern.BACKEND_IDENTITY['base_source']['sha256']
            and resolved['modern_backend'] == modern.BACKEND_IDENTITY, 'Resolved original/executed backend differs')
    require(set(resolved['consumed_sources']) == (set(modern.CORE) | {'modern_train'}) - {'train_native'}, 'Resolved consumed-source axes differ')
    for name, digest in resolved['consumed_sources'].items():
        require(sources[name]['sha256'] == digest, f'Resolved consumed source differs: {name}')
    import modern_retention as retention
    retention_reader = inputs.bind(retention.MODULE)
    retired, retirement_receipts = retention._prior_retirements(out, cfg)  # Read-only journal authentication only.
    for binding in retirement_receipts:
        prior = inputs.json(binding['file'], binding['sha256'])
        if prior.get('retired'):
            plan = inputs.json(prior['plan']['file'], prior['plan']['sha256'])
            inputs.reference(prior['action_journal'])
            for authority in [*plan['prior_receipts'], *plan.get('caller_bindings', {}).values(),
                              *(item['authority'] for item in prior['retired'])]:
                inputs.reference(authority)
    retention_history = {'reader': 'modern_retention._prior_retirements', 'reader_source': retention_reader,
                         'receipt_bindings': retirement_receipts, 'explicitly_retired_payloads': retired,
                         'boundary': 'Only authenticated historical payload retirements explain missing weights. Retained metadata/DEV summaries do not make those payloads recoverable; current and aliased checkpoints retain original strict guards.'}
    receipt, generation = modern._durable_receipt(out, 'latest.pt')
    require(receipt['step'] == end, 'Latest immutable durable step is not the exact requested endpoint')
    latest_path = modern._checked_checkpoint(out, 'latest.pt')
    publication = inputs.json(out / 'modern_checkpoint_manifest.json')
    require(publication['schema'] == modern.SCHEMA and publication['publication_schema'] == 'phase2_modern_completed_attempt/2'
            and publication['sources'] == sources and publication['backend'] == modern.BACKEND_IDENTITY
            and publication['durable_schema'] == modern.DURABLE_SCHEMA
            and publication['latest_durable_receipt'] == str((generation / 'receipt.json').relative_to(out))
            and publication['selected'] == receipt['selected'], 'Completed invocation/immutable latest identity differs')
    required = {'resolved.json', 'result.json', 'initial.pt', 'latest.pt', 'initial_development.json', 'learning.jsonl',
                'attempts.jsonl', 'modern_updates.jsonl', 'modern_resources.jsonl', 'modern_native_events.jsonl'}
    require(required <= set(publication['artifacts']), 'Completed publication lacks required raw evidence')
    for name, digest in publication['artifacts'].items():
        inputs.bind(modern._inside(out, name), digest)
    inputs.bind(generation / 'receipt.json')
    result = inputs.json(out / 'result.json')
    selected_step = receipt['selected']['step'] if receipt['selected'] is not None else None
    require(result['run_id'] == cfg['run_id'] and result['step'] == end and result['selected_step'] == selected_step
            and result['status'] == ('completed' if end == 50000 else 'interrupted_for_resume_fixture')
            and result['resolved_sha256'] == inputs.bind(out / 'resolved.json')['sha256']
            and result['selection_sha256'] == (receipt['selected']['sha256'] if selected_step is not None else None), 'Completed native result identity differs')
    events = [row for _, row in inputs.rows(out / 'modern_native_events.jsonl')]
    require(events and events[-1] == result, 'Last native completion event differs from result')
    learning = list(inputs.rows(out / 'learning.jsonl'))
    canonical = {}
    for line, row in learning:
        require(type(row['step']) is int and 1 <= row['step'] <= end, f'learning.jsonl:{line}: step outside requested canonical stream')
        canonical[row['step']] = (line, row)
    require(set(canonical) == set(range(1, end + 1)), 'Canonical learning stream is not complete1..requested-step')
    # Same last-row-per-update rule as modern_train._canonical_rows, without a second giant read.
    ordered = [canonical[step][1] for step in range(1, end + 1)]
    manifests = {key: inputs.json(Path(cfg[key]) / 'manifest.json', resolved['feature_manifests'][key]) for key in modern.FEATURES}
    for key, manifest in manifests.items():
        require(manifest['complete'] and manifest['dimension'] == 768
                and manifest['identity']['role'] == ('query' if 'query_features' in key else 'document'), 'Feature manifest role/dimension/completeness differs')
    documents = metadata(inputs, cfg['train_documents'], manifests['train_documents'])
    queries = metadata(inputs, cfg['train_query_features'], manifests['train_query_features'])
    require(set(resolved['training_documents']) <= set(documents), 'Resolved training population lacks authenticated metadata')
    require(all(documents[d]['split'] == 'train' and documents[d]['source'] in cfg['train_sources'] for d in resolved['training_documents']), 'Resolved training population admission differs')
    admitted = set(resolved['training_documents'])
    all_work, canonical_work, orphan_work = [Dose(documents, queries) for _ in range(3)]
    per_attempt = defaultdict(lambda: {'learning_rows': 0, 'last_logged_attempt_seconds': 0., 'document_presentations': 0, 'query_presentations': 0})
    learning_keys = Counter()
    curve = []
    for line, row in learning:
        require(set(row['document_ids']) <= admitted and len(row['query_ids']) == cfg['batch_size']
                and all(queries[q]['split'] == 'train' and queries[q]['source'] in cfg['train_sources'] for q in row['query_ids']), f'learning.jsonl:{line}: admitted axes differ')
        require(bool(row['clipped']) == (row['gradient_norm'] > cfg['clip'])
                and row['next_update_lr'] == cfg['lr'] * modern.wsd_multiplier(row['step'] + 1), 'Logged clipping/next-update LR differs')
        all_work.add(row)
        learning_keys[pool_key(row)] += 1
        attempt = per_attempt[row['attempt_id']]
        attempt['learning_rows'] += 1; attempt['document_presentations'] += len(row['document_ids'])
        attempt['query_presentations'] += len(row['query_ids'])
        attempt['last_logged_attempt_seconds'] = max(attempt['last_logged_attempt_seconds'], row['attempt_seconds'])
        if 'development_ndcg10' in row:
            require(row['step'] % 1000 == 0, 'Scientific DEV selection was recorded outside multiples1000')
            curve.append({'step': row['step'], 'nDCG@10': row['development_ndcg10'], 'attempt_id': row['attempt_id'],
                          'learning_line': line, 'canonical': canonical[row['step']][0] == line,
                          'selection_eligible_in_canonical_state': canonical[row['step']][0] == line,
                          'elapsed_pre_current_evaluation_seconds': row['elapsed'],
                          'attempt_seconds_pre_current_evaluation': row['attempt_seconds']})
    expected_keys = {step: pool_key(row) for step, (_, row) in canonical.items()}
    audits, audit_rows, orphan_rows, audit_queries, orphan_queries = {}, 0, [], 0, 0
    diagnostics = []
    for line, row in inputs.rows(out / 'modern_updates.jsonl'):
        audit_rows += 1
        require(type(row['step']) is int and 1 <= row['step'] <= 50000, f'modern_updates.jsonl:{line}: invalid attempted step')
        require(row['actual_update_lr'] == cfg['lr'] * modern.wsd_multiplier(row['step'])
                and row['frozen_document_and_query_cache_gradients'] == 0 and row['text_reencoding_tokens'] == 0,
                'Actual optimizer LR/frozen-cache audit differs')
        qcount = len(row['positives_per_query'])
        require(qcount == cfg['batch_size'] == len(row['assumed_negatives_per_query'])
                and len(row['positive_mask']) == len(row['allowed_mask']) == qcount
                and all(len(values) == row['candidate_count'] for values in row['positive_mask'])
                and all(len(values) == row['candidate_count'] for values in row['allowed_mask']), 'Recorded audit mask axes differ')
        audit_queries += qcount
        key = pool_key(row, True)
        compact = {name: value for name, value in row.items() if name not in {'positive_mask', 'allowed_mask', 'document_ids'}}
        compact['audit_line'] = line; compact['pool_axis_sha256'] = key
        if expected_keys.get(row['step']) == key:
            audits[row['step']] = compact
        if learning_keys[key]:
            learning_keys[key] -= 1
        else:
            orphan_work.add(row, queries=False); orphan_queries += qcount
            orphan_rows.append({'step': row['step'], 'audit_line': line, 'pool_axis_sha256': key, 'query_count_without_IDs': qcount})
        if 'parameter_gradient_norms_after_native_clip' in row:
            diagnostics.append(compact)
    require(not any(learning_keys.values()) and set(audits) == set(canonical), 'Learning/audit pool-count correspondence is incomplete')
    resources = list(inputs.rows(out / 'modern_resources.jsonl'))
    resource_aligned = len(resources) == len(learning) and all(r['step'] == l['step'] for (_, r), (_, l) in zip(resources, learning))
    resource_by_line = {learning[index][0]: row for index, (_, row) in enumerate(resources)} if resource_aligned else {}
    attempts = [row for _, row in inputs.rows(out / 'attempts.jsonl')]
    starts, ends = {}, {}
    for row in attempts:
        require(row['event'] in {'start', 'end'}, 'Unknown native attempt event schema')
        table = starts if row['event'] == 'start' else ends
        require(row['attempt_id'] not in table, 'Duplicate native attempt start/end')
        table[row['attempt_id']] = row
    require(set(per_attempt) <= set(starts) and set(ends) <= set(starts), 'Native attempt IDs lack starts')
    for attempt_id, row in starts.items():
        per_attempt[attempt_id]['start_record'] = row
        per_attempt[attempt_id]['end_record'] = ends.get(attempt_id)
    checkpoints, known_paths = {}, {}
    def inspect_checkpoint(label, path, step):
        path = Path(path).resolve(strict=True)
        if path not in known_paths:
            evidence, seen = checkpoint(inputs, path, cfg, step)
            known_paths[path] = (evidence, seen)
        evidence, seen = known_paths[path]
        require(evidence['step'] == step, 'Conflicting checkpoint step identities')
        checkpoints[label] = evidence
        return evidence, seen
    initial_path = modern._checked_checkpoint(out, 'initial.pt')
    initial_cp, _ = inspect_checkpoint('initial0', initial_path, 0)
    latest_cp, seen = inspect_checkpoint('endpoint', latest_path, end)
    require(latest_cp['best_step'] == (selected_step or 0)
            and latest_cp['trainable_parameters'] == resolved['trainable_parameters'] == result['parameters'], 'Endpoint selection/parameter count differs')
    for row in ordered:
        canonical_work.add(row)
    require(set(canonical_work.d) == seen['seen_documents'] and set(canonical_work.q) == seen['seen_queries'], 'Canonical logs/checkpoint seen-state differ')
    dose = canonical_work.summary()
    for observed, expected in ((dose['documents']['unique_IDs'], result['unique_documents']),
                               (dose['queries']['unique_IDs'], result['unique_queries']),
                               (dose['documents']['unique_ID_source_tokens'], result['unique_source_tokens']),
                               (dose['documents']['unique_ID_native_blocks'], result['unique_leaf_vectors']),
                               (dose['documents']['unique_operational_content_groups'], result['unique_content_groups']),
                               (len(seen['seen_edges']), result['unique_positive_edges']),
                               (sum(all_work.d.values()), result['logged_attempted_paper_presentations'])):
        require(observed == expected, 'Result/checkpoint/log exposure accounting differs')
    require(math.isclose(sum(row['last_logged_attempt_seconds'] for row in per_attempt.values()), result['logged_attempt_seconds_lower_bound'], rel_tol=0, abs_tol=1e-8)
            and result['incomplete_log_records'] == 0, 'Native attempted-work lower-bound/schema accounting differs')
    retained = {}
    query_ids = None
    def development(path, step, event, role, cp, raw=None):
        nonlocal query_ids
        summary = inputs.json(path)
        require(summary['query_count'] == 200 and summary['candidate_count'] == 200000
                and summary['index_coordinate_bytes'] == 200000 * 768 * 4
                and len(summary['per_query']) == 200 and 'nDCG@10' in summary['query_macro'], 'Full native DEV summary axes differ')
        current_ids = set(summary['per_query'])
        require(query_ids is None or current_ids == query_ids, 'Recorded DEV query population changed')
        query_ids = current_ids
        for metric, value in summary['query_macro'].items():
            require(math.isfinite(value) and all(metric in row and math.isfinite(row[metric]) for row in summary['per_query'].values())
                    and math.isclose(value, statistics.fmean(row[metric] for row in summary['per_query'].values()), rel_tol=0, abs_tol=1e-12),
                    'Stored native DEV macro/per-query metrics differ')
        entry = retained.setdefault(event, {'step': step, 'event_identity': event, 'roles': [], 'summary': summary,
                                          'checkpoint_bindings': [], 'artifacts': [], 'raw_archives': []})
        require(entry['summary'] == summary and entry['step'] == step, 'Conflicting copies of one recorded DEV evaluation')
        # Raw and selected serializations of one evaluation have separate byte identities.
        entry['checkpoint_bindings'].append({key: cp[key] for key in
                                            ('artifact', 'recoverable', 'availability', 'tensor_metadata_inspected')})
        if 'retirement' in cp:
            entry['checkpoint_bindings'][-1]['retirement'] = cp['retirement']
        entry['roles'].append(role); entry['artifacts'].append(inputs.bind(path))
        if raw is not None:
            entry['raw_archives'].append(archive_metadata(inputs, raw, summary))
        return entry
    initial_event = initial_cp['attempt_id'] + ':0'
    initial = development(out / 'initial_development.json', 0, initial_event, 'initial0_descriptive_not_selection_eligible', initial_cp)
    for step in modern.RAW_STEPS:
        alias = f'raw_step_{step:08d}/checkpoint.pt'
        if not (out / alias).exists():
            continue
        raw_receipt, raw_generation = modern._durable_receipt(out, alias)
        require(raw_receipt['step'] == step, 'Raw checkpoint declared step differs')
        inputs.bind(raw_generation / 'receipt.json')
        cp, _ = inspect_checkpoint('raw' + str(step), modern._checked_checkpoint(out, alias), step)
        development(raw_generation / 'development.json', step, cp['attempt_id'] + ':' + str(step),
                    'raw_scientific_checkpoint', cp, raw_generation / 'development.npz')
    selected_event = None
    for path in sorted(out.glob('selection_step_*/selection.json')):
        manifest = inputs.json(path)
        step = manifest['step']
        require(type(step) is int and 1 <= step <= 50000 and step % 1000 == 0, 'Retained scientific selection outside multiples1000')
        identity = {'step': step, 'manifest': str(path.relative_to(out)), 'sha256': inputs.bind(path)['sha256']}
        checkpoint_name = str((path.parent / 'checkpoint.pt').relative_to(out))
        old = retired.get(checkpoint_name)
        if old is None:
            selection = modern._selection_manifest(out, identity)  # Current/available payloads stay fully strict.
            cp, _ = inspect_checkpoint('selection_generation:' + path.parent.name, out / checkpoint_name, step)
            require(cp['best_step'] == step, 'Selected checkpoint does not bind its own selection step')
        else:
            match = re.fullmatch(r'selection_step_(\d{8})_([0-9a-f]{32})', path.parent.name)
            names = {str((path.parent / name).relative_to(out)) for name in ('checkpoint.pt', 'development.json', 'development.npz')}
            require(identity != receipt['selected'] and not path.is_symlink() and not path.parent.is_symlink()
                    and match is not None and int(match[1]) == step
                    and set(manifest) == {'step', 'resolved_sha256', 'artifacts'}
                    and manifest['resolved_sha256'] == inputs.bind(out / 'resolved.json')['sha256']
                    and set(manifest['artifacts']) == names, 'Retired historical selection metadata differs')
            require(old['kind'] == 'selected' and old['step'] == step and old['attempt_id'] == match[2]
                    and old['attempt_id'] in ends and ends[old['attempt_id']]['step'] >= step
                    and old['authority'] == {'file': str(path), 'sha256': identity['sha256']}
                    and old['sha256'] == manifest['artifacts'][checkpoint_name]
                    and not os.path.lexists(out / checkpoint_name), 'Historical retirement digest/authority/attempt differs')
            for name, digest in manifest['artifacts'].items():
                if name != checkpoint_name:
                    inputs.bind(modern._inside(out, name), digest)
            cp = {'artifact': {'file': str(out / checkpoint_name), 'sha256': old['sha256'], 'bytes': old['bytes']},
                  'step': step, 'attempt_id': old['attempt_id'], 'recoverable': False,
                  'availability': 'explicitly_retired_historical_NONRECOVERABLE', 'tensor_metadata_inspected': False,
                  'retirement': old}
            checkpoints['selection_generation:' + path.parent.name] = cp
        event = cp['attempt_id'] + ':' + str(step)
        role = ('historical_selected_NONRECOVERABLE_authorized_retirement' if old is not None else
                'committed_selected' if identity == receipt['selected'] else 'historical_or_uncommitted_selection_not_current_choice')
        development(path.parent / 'development.json', step, event, role, cp, path.parent / 'development.npz')
        if identity == receipt['selected']:
            selected_event = event
    canonical_curve = [point for point in curve if point['canonical']]
    require([point['step'] for point in canonical_curve] == list(range(1000, end + 1, 1000)), 'Scientific canonical selection opportunities differ')
    if canonical_curve:
        choice = max(canonical_curve, key=lambda point: point['nDCG@10'])
        require(choice['step'] == selected_step and selected_event is not None
                and choice['nDCG@10'] == result['best_development'] == latest_cp['best_development']
                == retained[selected_event]['summary']['query_macro']['nDCG@10'], 'Earliest strict-improvement canonical selection differs')
    else:
        require(selected_step is None and selected_event is None and result['best_development'] is None, 'Smoke8 must not invent an eligible selected checkpoint')
    for point in curve:
        event = point['attempt_id'] + ':' + str(point['step'])
        if event in retained:
            require(retained[event]['summary']['query_macro']['nDCG@10'] == point['nDCG@10'], 'Learning/retained DEV metric differs')
        point['retained_full_query_metrics_event'] = event if event in retained else None
    exports = []
    for manifest_path in args.export:
        manifest = inputs.json(manifest_path)
        require(manifest['schema'] == modern.SCHEMA and manifest['sources'] == sources
                and manifest['documents'] == cfg['modern']['pins']['inputs']['dev_documents']
                and manifest['queries'] == cfg['modern']['pins']['inputs']['dev_queries']
                and manifest['dimension'] == 768 and manifest['bytes_per_document'] == 3072
                and manifest['query_independent_document_index'] is True
                and set(manifest['artifacts']) == {'development.json', 'development.npz', 'index.pt'}, 'Existing DEV export contract differs')
        model_identity = manifest['model']
        cp_path = Path(model_identity['checkpoint']['file']).resolve(strict=True)
        require(cp_path in known_paths and model_identity['checkpoint']['sha256'] == known_paths[cp_path][0]['artifact']['sha256']
                and model_identity['step'] == known_paths[cp_path][0]['step']
                and model_identity['architecture'] == cfg['modern']['architecture']
                and model_identity['resolved'] == {'file': str(out / 'resolved.json'), 'sha256': inputs.bind(out / 'resolved.json')['sha256']},
                'DEV export does not bind an authenticated checkpoint/config/source identity')
        directory = manifest_path.parent
        for name, digest in manifest['artifacts'].items():
            require((directory / name).resolve().parent == directory, 'DEV export artifact escapes its directory')
            inputs.bind(directory / name, digest)
        index = torch.load(directory / 'index.pt', weights_only=False, mmap=True, map_location='cpu')
        require(tuple(index['vectors'].shape) == (200000, 768) and index['vectors'].dtype == torch.float32
                and index['query_head_hidden'] == cfg['head_hidden']
                and manifest['coordinate_bytes'] == index['vectors'].numel() * index['vectors'].element_size(), 'Saved export index coordinates differ')
        with np.load(directory / 'development.npz', allow_pickle=False) as archive:
            require(index['document_ids'] == archive['document_ids'].tolist(), 'Export index/raw document axes differ')
        saved = torch.load(cp_path, weights_only=False, mmap=True, map_location='cpu')['model']
        require(set(index['query_projection']) == {name.removeprefix('query.') for name in saved if name.startswith('query.')}
                and all(torch.equal(value, saved['query.' + name]) for name, value in index['query_projection'].items()), 'Export query head differs from bound checkpoint')
        event = 'existing_DEV_export:' + str(manifest_path)
        development(directory / 'development.json', model_identity['step'], event, 'explicit_preexisting_DEV_export_not_new_analysis_inference',
                    known_paths[cp_path][0], directory / 'development.npz')
        exports.append({'manifest': inputs.bind(manifest_path), 'identity': manifest, 'event_identity': event})
        del index, saved
    windows, progress = [], Dose(documents, queries)
    for start in range(1, end + 1, 1000):
        stop = min(start + 999, end)
        rows = ordered[start - 1:stop]
        for row in rows:
            progress.add(row)
        segments = []
        for attempt_id in dict.fromkeys(row['attempt_id'] for row in rows):
            segment = [row for row in rows if row['attempt_id'] == attempt_id]
            first, last = segment[0], segment[-1]
            first_resource = resource_by_line.get(canonical[first['step']][0])
            last_resource = resource_by_line.get(canonical[last['step']][0])
            segments.append({'attempt_id': attempt_id, 'first_step': first['step'], 'last_step': last['step'],
                             'first_elapsed_pre_current_eval_seconds': first['elapsed'], 'last_elapsed_pre_current_eval_seconds': last['elapsed'],
                             'first_attempt_pre_current_eval_seconds': first['attempt_seconds'], 'last_attempt_pre_current_eval_seconds': last['attempt_seconds'],
                             'between_logged_boundaries_seconds': last['attempt_seconds'] - first['attempt_seconds'],
                             'first_resource_snapshot': first_resource, 'last_resource_snapshot': last_resource,
                             'CPU_seconds_between_snapshots': None if first_resource is None or last_resource is None else
                             last_resource['cpu_user_seconds'] + last_resource['cpu_system_seconds'] - first_resource['cpu_user_seconds'] - first_resource['cpu_system_seconds']})
        windows.append({'first_step': start, 'last_step': stop, 'updates': len(rows), 'partial_window': len(rows) != 1000,
                        'loss': stats(row['loss'] for row in rows), 'gradient_norm_before_clipping': stats(row['gradient_norm'] for row in rows),
                        'clipped_updates': sum(bool(row['clipped']) for row in rows),
                        'actual_update_LR': stats(audits[row['step']]['actual_update_lr'] for row in rows),
                        'first_actual_update_LR': audits[start]['actual_update_lr'], 'last_actual_update_LR': audits[stop]['actual_update_lr'],
                        'next_update_LR_after_window': rows[-1]['next_update_lr'], 'clock_resource_segments': segments,
                        'cumulative_canonical_exposure': progress.summary()})
    attempted = Dose(documents, queries)
    attempted.d.update(all_work.d); attempted.d.update(orphan_work.d); attempted.q.update(all_work.q)
    logged_events = {initial_event, *(point['attempt_id'] + ':' + str(point['step']) for point in curve)}
    extra_events = [event for event in retained if event not in logged_events]
    eval_count = 1 + len(curve) + len(extra_events)
    evaluation_per_pass = {'document_presentations': 200000, 'query_presentations': 200,
                           'document_source_token_presentations': sum(row['source_tokens'] for row in manifests['dev_documents']['shards']),
                           'document_native_leaf_presentations': sum(row['vectors'] for row in manifests['dev_documents']['shards']),
                           'query_source_token_presentations': sum(row['source_tokens'] for row in manifests['dev_query_features']['shards']),
                           'query_native_block_presentations': sum(row['vectors'] for row in manifests['dev_query_features']['shards']),
                           'full_corpus_score_pair_presentations': 200000 * 200}
    endpoint_event = ordered[-1]['attempt_id'] + ':' + str(end)
    endpoint_point = next((point for point in canonical_curve if point['step'] == end), None)
    attempt_intervals = [(starts[key]['started_unix_seconds'], starts[key]['started_unix_seconds'] + row['seconds']) for key, row in ends.items()]
    launch_cost = launch_accounting(inputs, cfg['run_id'], cfg, sources, args.cli_receipt)
    require((out / 'latest.pt').resolve(strict=True) == latest_path, 'Latest durable pointer changed during analysis')
    inputs.stable()
    return {'schema': SCHEMA, 'analysis_status': 'complete', 'run_id': cfg['run_id'], 'run_directory': str(out),
            'classification': 'scientific_config_actual_GPU_recovery8_SMOKE_NOT_substantive_quality' if end == 8 else 'completed_requested_scientific_stage_not_necessarily_complete50k',
            'actual_updates': end, 'unchanged_full_schedule_updates': 50000, 'resolved_config': cfg,
            'authentication': {'sources': sources, 'backend': modern.BACKEND_IDENTITY, 'resolved': inputs.bind(out / 'resolved.json'),
                               'completed_publication': inputs.bind(out / 'modern_checkpoint_manifest.json'),
                               'latest_receipt': inputs.bind(generation / 'receipt.json'), 'latest_durable_identity': receipt,
                               'source_input_pins': cfg['modern']['pins'], 'checkpoints': checkpoints, 'existing_DEV_exports': exports,
                               'retention_history': retention_history},
            'selection': {'rule': 'Earliest strict improvement in native DEV nDCG@10; initial0 excluded; scientific selection only multiples1000',
                          'eligible_canonical_steps': [point['step'] for point in canonical_curve], 'eligible_canonical_opportunities': len(canonical_curve),
                          'raw_attempted_positive_step_DEV_evaluations': len(curve), 'initial0_selection_eligible': False,
                          'selected_step': selected_step, 'selected_metrics_event': selected_event,
                          'selected_query_macro': retained[selected_event]['summary']['query_macro'] if selected_event else None},
            'initial0_native_metrics': initial['summary']['query_macro'],
            'endpoint_native_metrics': {'step': end, 'nDCG@10': endpoint_point['nDCG@10'] if endpoint_point else None,
                                        'query_macro': retained[endpoint_event]['summary']['query_macro'] if endpoint_event in retained else None,
                                        'boundary': 'No endpoint metric is invented when no evaluation/summary was recorded; recovery8 has only descriptive initial DEV.'},
            'DEV_curve_all_recorded_points': [{'step': 0, 'selection_eligible_in_canonical_state': False,
                                               'nDCG@10': initial['summary']['query_macro']['nDCG@10'], 'retained_full_query_metrics_event': initial_event}, *curve],
            'retained_DEV_evaluation_summaries_complete_observed_query_metrics': retained,
            'training_windows_every1000_updates': windows, 'recorded_parameter_gradient_norm_diagnostics_all_attempts': diagnostics,
            'exposure': {'canonical_checkpoint_trajectory': dose, 'all_learning_rows_including_failed_replayed_work': all_work.summary(),
                         'additional_optimizer_audit_rows_without_corresponding_learning_rows': {'records': orphan_rows, 'document_exposure': orphan_work.summary()['documents'],
                                                                                               'query_presentations_without_query_IDs': orphan_queries},
                         'all_observed_completed_optimizer_work': attempted.summary(),
                         'all_observed_completed_optimizer_query_presentations_including_ID_unknown_audits': sum(all_work.q.values()) + orphan_queries,
                         'unique_query_ID_and_query_token_counts_are_lower_bounds_if_audit_only_rows_exist': bool(orphan_rows),
                         'learning_rows': len(learning), 'canonical_rows': end, 'replayed_or_discarded_learning_rows': len(learning) - end,
                         'optimizer_audit_rows': audit_rows, 'optimizer_audit_query_presentations': audit_queries,
                         'correspondence_boundary': 'Audit records have document/mask/count axes but no query IDs or attempt IDs; correspondence checks pool/count occurrences, not reconstructed masks or labels.',
                         'information_boundary': 'Unique tokens/blocks sum authenticated per-ID metadata, not text-level global deduplication. Repeated updates are exposure, not new unique data or new labels. Content groups are operational family keys, not semantic evidence.'},
            'development_work': {'observed_completed_evaluation_count_lower_bound': eval_count, 'retained_events_absent_from_learning': extra_events,
                                 'one_full_native_DEV_pass': evaluation_per_pass,
                                 'all_observed_passes': {key: count * eval_count for key, count in evaluation_per_pass.items()},
                                 'existing_export_additional_index_build_work': {
                                     key: evaluation_per_pass[key] * len(exports) for key in
                                     ('document_presentations', 'document_source_token_presentations', 'document_native_leaf_presentations')},
                                 'timing_components_of_retained_distinct_evaluation_events': {event: {key: record['summary'][key] for key in ('indexing_seconds', 'search_seconds', 'metric_seconds')} for event, record in retained.items()},
                                 'sum_timing_components_retained_events_only_seconds': sum(record['summary'][key] for record in retained.values() for key in ('indexing_seconds', 'search_seconds', 'metric_seconds')),
                                 'boundary': 'Copied raw/selected summaries share an attempt:step event and are counted once. Log-only evaluations lack discarded per-query metrics/timings. Explicit exports also compose a second index after their evaluation, accounted separately from evaluator passes; its wall is not present in evaluator sub-timers. Failed unrecorded evaluation work is unknowable. Evaluator sub-timers exclude some transfer/ranker/allocation/serialization gaps; sums are neither full CLI wall nor isolated pipeline cost.'},
            'parameter_index_contract': {'trainable_parameters': resolved['trainable_parameters'], 'parameter_groups': latest_cp['parameter_counts'],
                                         'FP32_trainable_parameter_coordinate_bytes_arithmetic': resolved['trainable_parameters'] * 4,
                                         'document_root_dimension': 768, 'document_root_dtype': 'float32', 'query_independent_root': True,
                                         'one_index_bytes_per_document': 3072, 'one_full_DEV_index_coordinate_bytes': 200000 * 3072,
                                         'head_matching': '197504 trainable parameters per native head is matched capacity, NOT proof of identical initialized head tensors across composer widths; constructor RNG consumption can differ.',
                                         'boundary': 'Coordinate arithmetic excludes frozen encoder/cache, optimizer, gradients, metadata, ranks, allocator and workspace. Checkpoint bytes are not model-only RAM. No model was constructed or executed.'},
            'cost': {'raw_result': result, 'all_native_completion_events': events, 'native_attempt_records': attempts,
                     'per_attempt_observed_work': dict(per_attempt), 'ended_native_attempt_clocks': clocks(attempt_intervals),
                     'sum_native_start_record_input_loading_seconds': sum(row['input_loading_seconds'] for row in starts.values()),
                     'sum_learning_attempt_clock_lower_bounds_seconds': sum(row['last_logged_attempt_seconds'] for row in per_attempt.values()),
                     'raw_resource_rows': [row for _, row in resources], 'resource_rows_align_one_to_one_with_learning': resource_aligned,
                     'resource_attribution_boundary': 'Resource snapshots lack attempt IDs. Attempt attribution is made only when every row aligns by position/step with learning; otherwise window resource boundaries are unavailable, not imputed.',
                     'elapsed_boundary': 'Result/checkpoint elapsed follows restored canonical trajectory and can exclude discarded failed work. Learning elapsed/attempt clocks precede their current DEV evaluation; resource snapshots follow it. Window first-to-last deltas exclude the first sample interval and are not training-only time. CPU/RSS/GPU snapshots are cumulative/high-water observations; never subtract across attempts or sum peaks.',
                     **launch_cost},
            'feature_manifest_accounting': {key: {'manifest': inputs.bind(Path(cfg[key]) / 'manifest.json'), 'identity': manifest['identity'],
                                                  'records': sum(row['records'] for row in manifest['shards']),
                                                  'source_tokens': sum(row['source_tokens'] for row in manifest['shards']),
                                                  'native_vectors': sum(row['vectors'] for row in manifest['shards']),
                                                  'recorded_shard_encoding_seconds_sum': sum(row['seconds'] for row in manifest['shards']),
                                                  'recorded_cache_build_segments': manifest.get('segments', []),
                                                  'analysis_shard_scope': 'authenticated mmap metadata only' if key.startswith('train_') else 'manifest only; no DEV FeatureStore/vector loading'} for key, manifest in manifests.items()},
            'operations': {'CPU_threads': torch.get_num_threads(), 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],
                           'CUDA_API_called': False, 'model_or_encoder_constructed': False, 'training_or_inference': False,
                           'new_predictions': False, 'rank_or_mask_reconstruction': False, 'full_FeatureStores_loaded': False,
                           'final_confirmation_query_payloads_opened': False, 'input_mutations': False},
            'limits': ['One observed run/seed and repeatedly consulted DEV; no semantic interpretation, quality gain, comparative superiority or final/confirmation outcome is inferred.',
                       'Recovery8 is a short scientific-configuration GPU smoke with zero eligible scientific selections, not a substantive quality experiment.',
                       'All saved per-query metrics are copied, not newly predicted. Missing initial/unselected raw predictions or discarded per-query metrics are not reconstructed.',
                       'Explicitly retired historical selections retain authenticated DEV summaries and original byte identities, not checkpoint tensors or recoverability. Optional export tensor verification still requires its authenticated checkpoint to remain present.',
                       'Native evaluator timers, resident benchmarks and cache build segment/shard sums are not full pipeline wall, FLOPs, isolated throughput or projected50k feasibility.',
                       'Work totals cover recorded learning/audit/evaluation evidence only. Pending failed work is retained in launch receipts, not mislabeled as completed optimizer updates; unlogged work remains unknown.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--expected-step', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tool-sha256', help='Require this exact analyzer source SHA256')
    parser.add_argument('--export', type=Path, action='append', default=[], help='Explicit existing DEV export manifest; repeatable, no new evaluation')
    parser.add_argument('--cli-receipt', type=Path, action='append', default=[], help='Existing outer CLI return/external-exit receipt; repeatable')
    args = parser.parse_args()
    args.run = args.run.resolve(strict=True)
    args.output = args.output.resolve()
    args.export = [path.resolve(strict=True) for path in args.export]
    args.cli_receipt = [path.resolve(strict=True) for path in args.cli_receipt]
    require(args.output.is_relative_to(BASE) and args.output.parent.is_dir()
            and not args.output.exists() and not args.output.is_symlink(), 'Use a new JSON output in an existing Phase2 directory')
    require(all(path.is_relative_to(BASE) for path in [*args.export, *args.cli_receipt]), 'Additional evidence must remain inside Phase2')
    started, cpu_started = time.perf_counter(), time.process_time()
    inputs = Inputs()
    code = 0
    try:
        tool = inputs.bind(__file__, args.tool_sha256)
        result = analyze(args, inputs)
        result['implementation'] = tool
    except Exception as exc:
        code = 1
        result = {'schema': SCHEMA, 'analysis_status': 'failed_authentication_or_schema',
                  'run_directory': str(args.run), 'expected_step': args.expected_step,
                  'error': {'type': type(exc).__name__, 'message': str(exc)},
                  'boundary': 'No scientific summary is certified. Invalid/partial records were not silently skipped; raw inputs and this new failure output are preserved.'}
    result['authenticated_or_observed_input_bindings'] = list(inputs.files.values())
    result['analysis_resources_before_output_serialization'] = {
        'wall_seconds': time.perf_counter() - started, 'CPU_seconds': time.process_time() - cpu_started,
        'maxrss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    with args.output.open('x') as handle:
        handle.write(payload)
    print(json.dumps({'output': str(args.output), 'sha256': hashlib.sha256(payload.encode()).hexdigest(),
                      'analysis_status': result['analysis_status'], 'expected_step': args.expected_step}, sort_keys=True))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
