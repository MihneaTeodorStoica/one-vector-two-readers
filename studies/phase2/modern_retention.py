"""Explicit, offline retention for completed ModernComposer training phases.

The producer is unchanged. The caller MUST wait for the training CLI to exit and
must not start/resume a writer until this call returns. There is no watcher,
polling, training, model construction, optimizer step, or CUDA work here.

CLI/API authorization is a SHA-pinned operational plan, written BEFORE the first
training launch it authorizes. Version2 additionally binds the unchanged original
science plan, an archived copy of its original retention tool, and modern_cli.py.
Both plans must predate every authorized launch. No scientific config changes::

    schema: phase2_modern_training_retention/2
    sources: modern_train._sources()
    backend: modern_train.BACKEND_IDENTITY
    source_bound_plan: modern_train._file(modern_train.PLAN)
    science_plan: {file, sha256}  # original immutable version1 training plan
    original_retention_tool_snapshot: {file, sha256}
    retention_tool: modern_train._file(modern_retention.__file__)
    cli_exit_observer: modern_train._file(modern_cli.__file__)
    runs: [{run_id, run_directory, config: {file, sha256},
            declared_new_run: true, phase_steps: [10000, 20000, 50000]}]

Every invocation must have a successful external subprocess-wait receipt. A failed
or unknown CLI exit forbids ALL public pruning for that run, including after a
successful recovery. Producer finally receipts alone never authorize deletion.

Use retain_completed_phase(..., apply=False) first; --apply is explicit. --output
must be a NEW *.json file directly in RUN/checkpoint_retention. Its immutable
*.plan.json is fsynced before any unlink; an append-only *.actions.jsonl records
each intent/outcome, and the output records success or failure without replacing
old evidence. An interrupted process without a final receipt fails closed on the
next invocation; its plan/journal are retained for inspection, not replayed.

Only authenticated, successful-attempt, unreferenced checkpoint.pt files can be
retired. All directories, original receipts, selection metadata, DEV JSON/NPZ,
logs and other bytes remain. A retained older receipt may explicitly name a
retired payload; it is NOT advertised as a recoverable checkpoint. Previous
retirement receipts explain those absences. Logical payload bytes are reported,
not a promise about Btrfs shared extents or filesystem free space.

For persistence-only smoke on a shutil.copytree(..., symlinks=True) copy of real
CPU stop3/resume8 evidence, call _plan_retention(copy, 3 or 8), then
_execute_plan(copy, plan, copy/'checkpoint_retention'/'smoke.json', apply=True).
These private helpers retain the real operational config/source/receipt guards
but omit the scientific CLI authorization/launch gate; NEVER use them on the
original operational/proof evidence. No training or fabricated states are needed.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

MODULE = Path(__file__).resolve()
for directory in (MODULE.parents[2] / 'src', MODULE.parent):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import modern_train as modern

SCHEMA = 'phase2_modern_checkpoint_retention/1'
CALLER_SCHEMA = 'phase2_modern_training_retention/2'
EXTERNAL_EXIT_SCHEMA = 'phase2_modern_external_cli_exit/1'
PHASES = (10000, 20000, 50000)
HISTORY = 'checkpoint_retention'
SHA = re.compile(r'[0-9a-f]{64}')
NONCE = re.compile(r'[0-9a-f]{32}')
POLICY = [
    'Offline only: the completed training CLI has exited; the caller excludes all writers.',
    'Keep initial.pt/latest.pt/final.pt and every raw_step_* target and their selected dependencies.',
    'Keep one previous recoverable successful latest/final generation, preferring the highest strictly earlier update; otherwise keep an unaliased same-dose predecessor.',
    'Keep failed, pending, uncommitted, unknown, symlinked and hardlinked payloads; never repair or delete corruption.',
    'Keep all original metadata, directories, logs, metrics and per-query development artifacts.',
    'Unlink only authenticated unreferenced complete checkpoint.pt payloads; never change training state or sources.',
    'Payload byte totals are logical file sizes, not a measured filesystem-space saving.',
]


def _checked(record):
    if not isinstance(record, dict) or set(record) != {'file', 'sha256'}:
        raise ValueError('A complete file/SHA256 binding is required')
    if not isinstance(record['sha256'], str) or not SHA.fullmatch(record['sha256']):
        raise ValueError('Invalid explicit SHA256')
    actual = modern._file(record['file'])
    if actual != record:
        raise ValueError(f'Changed or noncanonical bound file: {record["file"]}')
    return Path(actual['file'])


def _write_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    modern._sync_directory(Path(path).parent)


def _output(out, output):
    output = Path(output).absolute()
    parent = out / HISTORY
    if output.parent != parent or output.suffix != '.json' or output.name.endswith('.plan.json'):
        raise ValueError(f'Use a new *.json output directly in {parent}')
    if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
        raise ValueError('Retention evidence directory must be a real directory')
    parent.mkdir(exist_ok=True)
    modern._sync_directory(out)
    for path in (output, output.with_name(output.name + '.plan.json'),
                 output.with_name(output.name + '.actions.jsonl')):
        if os.path.lexists(path):
            raise FileExistsError(f'Retention never overwrites evidence: {path}')
    return output


def _snapshot(out):
    """Do not follow symlink directories, including raw checkpoint aliases."""
    entries = {}
    for path in sorted(out.rglob('*')):
        name = str(path.relative_to(out))
        if path == out / HISTORY or (out / HISTORY) in path.parents:
            continue
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            entries[name] = {'type': 'symlink', 'target': os.readlink(path)}
        elif stat.S_ISDIR(info.st_mode):
            entries[name] = {'type': 'directory'}
        elif stat.S_ISREG(info.st_mode):
            entries[name] = {'type': 'file', 'sha256': modern.digest(path), 'bytes': info.st_size}
        else:
            raise ValueError(f'Unexpected special file in checkpoint evidence: {name}')
    return {'sha256': modern._json_sha(entries), 'entries': entries}


def _resolved(out):
    resolved = modern._json(out / 'resolved.json')
    cfg = modern.preflight(resolved['config'])
    sources = modern._sources()
    consumed = ('encoding', 'native', 'retrieval', 'onevector.models', 'onevector.evaluate',
                'modern_train', 'modern_composer')
    expected = {
        'config': cfg, 'source_sha256': modern.BACKEND_IDENTITY['base_source']['sha256'],
        'modern_backend': modern.BACKEND_IDENTITY,
        'consumed_sources': {key: sources[key]['sha256'] for key in consumed},
        'feature_manifests': {key: cfg['modern']['pins']['inputs'][key]['sha256'] for key in modern.FEATURES},
        'population_reservation_sha256': cfg['modern']['pins']['inputs']['population_reservation']['sha256'],
        'query_tables': {key: cfg['modern']['pins']['inputs'][key]['sha256'] for key in ('train_queries', 'dev_queries')},
        'metadata_tables': {key: cfg['modern']['pins']['inputs'][key]['sha256'] for key in ('train_metadata', 'dev_metadata') if cfg.get(key)},
        'train_document_ids_sha256': None, 'initial_composer': None,
        'runtime': {'torch': modern.torch.__version__, 'numpy': modern.np.__version__},
    }
    if any(resolved.get(key) != value for key, value in expected.items()):
        raise ValueError('Full resolved config/source/input/backend/runtime identity changed')
    return cfg


def _attempts(out, expected_step, failed_launch_intervals):
    rows = modern._rows(out / 'attempts.jsonl')
    attempts = {}
    for row in rows:
        identity = row['attempt_id']
        if not isinstance(identity, str) or not NONCE.fullmatch(identity):
            raise ValueError('Invalid training attempt identity')
        if row['event'] == 'start' and identity not in attempts:
            failed = any(start <= row['started_unix_seconds'] < end for start, end in failed_launch_intervals)
            attempts[identity] = {'start': row['restored_step'], 'end': None, 'failed_launch': failed}
        elif row['event'] == 'end' and identity in attempts and attempts[identity]['end'] is None:
            attempts[identity]['end'] = row['step']
        else:
            raise ValueError('Ambiguous training attempt start/end evidence')
    if not rows or rows[-1]['event'] != 'end' or rows[-1]['step'] != expected_step:
        raise ValueError('Retention requires a completed invocation at the exact expected update')
    for item in attempts.values():
        if type(item['start']) is not int or not 0 <= item['start'] <= expected_step:
            raise ValueError('Invalid restored attempt boundary')
        if item['end'] is not None and (type(item['end']) is not int or not item['start'] <= item['end'] <= expected_step):
            raise ValueError('Invalid completed attempt boundary')
    return attempts


def _prior_retirements(out, cfg):
    retired, bindings = {}, []
    root = out / HISTORY
    if not root.exists():
        return retired, bindings
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Retention history must not be a symlink')
    sources = modern._sources()
    tool, resolved = modern._file(MODULE), modern._file(out / 'resolved.json')
    config_sha = modern._json_sha(cfg)
    for path in sorted(root.glob('*.json.plan.json')):
        result_path = path.with_name(path.name.removesuffix('.plan.json'))
        if not result_path.is_file() or result_path.is_symlink():
            raise ValueError(f'Unfinished retention plan; inspect its journal without replay: {path}')
    for path in sorted(root.glob('*.json')):
        if path.name.endswith('.plan.json'):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError('Retention history contains an indirect receipt')
        receipt = modern._json(path)
        if receipt.get('schema') != SCHEMA or receipt.get('record') != 'result':
            raise ValueError(f'Unknown retention history: {path}')
        bindings.append(modern._file(path))
        if not receipt.get('retired'):
            continue
        plan = modern._json(_checked(receipt['plan']))
        if (receipt['status'] not in {'applied', 'failed'} or receipt['apply'] is not True
                or plan['schema'] != SCHEMA or plan['record'] != 'plan'
                or plan['tool'] != tool or plan['run_directory'] != str(out)
                or plan['run_id'] != cfg['run_id'] or plan['sources'] != sources
                or plan['backend'] != modern.BACKEND_IDENTITY
                or plan['full_config_sha256'] != config_sha or plan['resolved'] != resolved):
            raise ValueError('Prior retirement is not authenticated to this exact run and tool')
        for binding in plan['prior_receipts']:
            _checked(binding)
        for binding in plan.get('caller_bindings', {}).values():
            _checked(binding)
        expected = dict(plan['before_integrity']['entries'])
        journal = modern._rows(_checked(receipt['action_journal']))
        for item in receipt['retired']:
            if item not in plan['retire'] or item['path'] in retired:
                raise ValueError('Prior retirement has an unplanned or duplicate payload')
            _checked(item['authority'])
            if (expected.get(item['path']) != {'type': 'file', 'sha256': item['sha256'], 'bytes': item['bytes']}
                    or not any(row.get('event') == 'intent' and row.get('payload') == item
                               and row.get('plan') == receipt['plan'] for row in journal)):
                raise ValueError('Prior retirement lacks matching original bytes and a durable action intent')
            del expected[item['path']]
            if os.path.lexists(out / item['path']):
                raise ValueError('Previously retired payload reappeared; inspect instead of deleting it again')
            retired[item['path']] = item
        if (receipt['before_integrity'] != plan['before_integrity']
                or receipt['after_integrity'] != {'sha256': modern._json_sha(expected), 'entries': expected}):
            raise ValueError('Prior retirement integrity differs beyond its explicit payload removals')
    return retired, bindings


def _state(path, cfg, step, attempts, selected_step=None):
    # mmap inspects real checkpoint metadata without materializing model/AdamW tensors.
    state = modern.torch.load(path, weights_only=False, map_location='cpu', mmap=True)
    required = {'model', 'optimizer', 'scheduler', 'step', 'best', 'best_step', 'elapsed', 'torch_rng',
                'cuda_rng', 'python_rng', 'numpy_rng', 'sampler', 'seen_documents', 'seen_queries',
                'seen_edges', 'attempt_id', 'config'}
    signature = list(bytes.fromhex(modern._json_sha({
        'schema': modern.SCHEMA, 'architecture': cfg['modern']['architecture'], 'dimension': 768})))
    if (set(state) != required or state['config'] != cfg or state['step'] != step
            or int(state['model']['_modern_completed_updates']) != step
            or state['model']['_modern_architecture_signature'].tolist() != signature
            or state['scheduler']['last_epoch'] != step
            or (selected_step is not None and state['best_step'] != selected_step)):
        raise ValueError(f'Authenticated checkpoint config/architecture/step/schedule/selection differs: {path}')
    identity = state['attempt_id']
    if identity not in attempts:
        raise ValueError(f'Checkpoint has no actual training attempt: {path}')
    attempt = attempts[identity]
    if step < attempt['start'] or (attempt['end'] is not None and step > attempt['end']):
        raise ValueError(f'Checkpoint lies outside its actual attempt boundary: {path}')
    return identity, attempt['end'] is not None and not attempt['failed_launch']


def _plan_retention(run, expected_step, *, failed_launch_intervals=()):
    """Private graph helper; a copied CPU3/resume8 run retains its REAL config."""
    out = Path(run).resolve(strict=True)
    cfg = _resolved(out)
    sources = modern._sources()
    resolved_binding = modern._file(out / 'resolved.json')
    resolved_sha, config_sha = resolved_binding['sha256'], modern._json_sha(cfg)
    if type(expected_step) is not int or not 1 <= expected_step <= cfg['steps']:
        raise ValueError('Expected completed update is outside the fixed schedule')
    attempts = _attempts(out, expected_step, failed_launch_intervals)
    retired, prior = _prior_retirements(out, cfg)
    latest, latest_generation = modern._durable_receipt(out, 'latest.pt')
    if latest['step'] != expected_step:
        raise ValueError('Latest durable update is not the requested completed boundary')
    result = modern._json(out / 'result.json')
    if (result['run_id'] != cfg['run_id'] or result['step'] != expected_step
            or result['resolved_sha256'] != resolved_sha
            or result['selected_step'] != (latest['selected']['step'] if latest['selected'] else None)
            or result['selection_sha256'] != (latest['selected']['sha256'] if latest['selected'] else None)
            or result['status'] != ('completed' if expected_step == cfg['steps'] else 'interrupted_for_resume_fixture')):
        raise ValueError('Completed result and durable boundary/selection disagree')
    manifest_path = out / 'modern_checkpoint_manifest.json'
    manifest = modern._json(manifest_path)
    if (manifest['schema'] != modern.SCHEMA or manifest['publication_schema'] != 'phase2_modern_completed_attempt/2'
            or manifest['sources'] != sources or manifest['backend'] != modern.BACKEND_IDENTITY
            or manifest['durable_schema'] != modern.DURABLE_SCHEMA or manifest['selected'] != latest['selected']
            or manifest['latest_durable_receipt'] != str((latest_generation / 'receipt.json').relative_to(out))):
        raise ValueError('Completed invocation manifest differs from current durable publication')
    for name, sha in manifest['artifacts'].items():
        if modern.digest(modern._inside(out, name)) != sha:
            raise ValueError(f'Completed invocation artifact changed: {name}')

    before = _snapshot(out)
    entries = before['entries']
    verified, protected, reasons, skipped = {}, set(), {}, []
    selections, generations, referenced = {}, {}, set()
    uncertain_dependencies = False

    def protect(name, reason):
        protected.add(name)
        reasons.setdefault(name, []).append(reason)

    def artifact(path, sha, authority):
        name = str(path.relative_to(out))
        if not isinstance(sha, str) or not SHA.fullmatch(sha):
            raise ValueError(f'Invalid artifact SHA256: {name}')
        if name in retired:
            old = retired[name]
            if old['sha256'] != sha or old['authority'] != authority or os.path.lexists(path):
                raise ValueError(f'Retired payload authority changed: {name}')
            return False
        entry = entries.get(name)
        if entry is None or entry['type'] != 'file' or entry['sha256'] != sha:
            raise ValueError(f'Absent, indirect or corrupt complete checkpoint artifact: {name}')
        verified[name] = {'path': name, 'sha256': sha, 'bytes': entry['bytes'], 'authority': authority}
        return True

    for directory in sorted(out.glob('selection_step_*')):
        match = re.fullmatch(r'selection_step_(\d{8})_([0-9a-f]{32})', directory.name)
        if directory.is_symlink() or not directory.is_dir() or not match or not (directory / 'selection.json').is_file():
            skipped.append({'path': str(directory.relative_to(out)), 'reason': 'incomplete or unknown selection; untouched'})
            uncertain_dependencies = True
            continue
        selection_path = directory / 'selection.json'
        if selection_path.is_symlink():
            raise ValueError('Selection manifest must be a real immutable file')
        selection = modern._json(selection_path)
        step = int(match[1])
        names = {str((directory / name).relative_to(out)) for name in ('checkpoint.pt', 'development.json', 'development.npz')}
        if (set(selection) != {'step', 'resolved_sha256', 'artifacts'} or selection['step'] != step
                or selection['resolved_sha256'] != resolved_sha
                or set(selection['artifacts']) != names):
            raise ValueError('Selection generation step/resolved/artifact identity changed')
        authority = modern._file(selection_path)
        checkpoint = str((directory / 'checkpoint.pt').relative_to(out))
        for name, sha in selection['artifacts'].items():
            artifact(out / name, sha, authority)
        if checkpoint in retired:
            identity, complete = retired[checkpoint]['attempt_id'], True
            if identity not in attempts or attempts[identity]['end'] is None:
                raise ValueError('Retired selection no longer has a completed actual attempt')
        else:
            identity, complete = _state(directory / 'checkpoint.pt', cfg, step, attempts, step)
        if identity != match[2]:
            raise ValueError('Selected checkpoint and selection attempt directory disagree')
        selections[str(selection_path.relative_to(out))] = {
            'step': step, 'sha256': authority['sha256'], 'checkpoint': checkpoint,
            'artifacts': list(selection['artifacts']), 'attempt_id': identity, 'complete': complete,
        }

    durable = out / 'durable_states'
    if durable.is_symlink() or not durable.is_dir():
        raise ValueError('Durable generation root must be a real directory')
    required = {'schema', 'kind', 'step', 'sources', 'backend', 'config_sha256', 'resolved_sha256', 'selected', 'artifacts'}
    for directory in sorted(durable.iterdir()):
        match = re.fullmatch(r'(initial|latest|final|raw_step_\d{8})_(\d{8})_([0-9a-f]{32})_([0-9a-f]{64})', directory.name)
        if directory.is_symlink() or not directory.is_dir() or not match or not (directory / 'receipt.json').is_file():
            skipped.append({'path': str(directory.relative_to(out)), 'reason': 'pending, failed or unknown generation; untouched'})
            uncertain_dependencies = True
            continue
        receipt_path = directory / 'receipt.json'
        if receipt_path.is_symlink():
            raise ValueError('Durable receipt must be a real immutable file')
        receipt = modern._json(receipt_path)
        kind = match[1] if match[1].startswith('raw_step_') else match[1] + '.pt'
        artifact_names = {'checkpoint.pt', 'development.json', 'development.npz'} if kind.startswith('raw_step_') else {'checkpoint.pt'}
        if (set(receipt) != required or receipt['schema'] != modern.DURABLE_SCHEMA
                or modern._json_sha(receipt) != match[4] or receipt['kind'] != kind
                or type(receipt['step']) is not int or receipt['step'] != int(match[2])
                or not 0 <= receipt['step'] <= cfg['steps']
                or receipt['sources'] != sources or receipt['backend'] != modern.BACKEND_IDENTITY
                or receipt['config_sha256'] != config_sha or receipt['resolved_sha256'] != resolved_sha
                or set(receipt['artifacts']) != artifact_names):
            raise ValueError(f'Durable generation receipt identity changed: {directory}')
        selected = receipt['selected']
        if selected is not None:
            if (not isinstance(selected, dict) or set(selected) != {'step', 'manifest', 'sha256'}
                    or selected['manifest'] not in selections
                    or any(selected[key] != selections[selected['manifest']][key] for key in ('step', 'sha256'))
                    or not 1 <= selected['step'] <= receipt['step']):
                raise ValueError('Durable selected dependency is absent or unauthenticated')
            referenced.add(selected['manifest'])
        authority = modern._file(receipt_path)
        checkpoint = str((directory / 'checkpoint.pt').relative_to(out))
        for name, sha in receipt['artifacts'].items():
            artifact(directory / name, sha, authority)
        if checkpoint in retired:
            identity, complete = retired[checkpoint]['attempt_id'], True
            if identity not in attempts or attempts[identity]['end'] is None:
                raise ValueError('Retired generation no longer has a completed actual attempt')
        else:
            identity, complete = _state(directory / 'checkpoint.pt', cfg, receipt['step'], attempts,
                                        selected['step'] if selected else 0)
        generations[str(directory.relative_to(out))] = {
            'checkpoint': checkpoint, 'receipt': str(receipt_path.relative_to(out)), 'kind': kind,
            'step': receipt['step'], 'selected': selected, 'attempt_id': identity, 'complete': complete,
            'mtime_ns': directory.stat().st_mtime_ns,
        }

    aliases = {}
    alias_names = ['initial.pt', 'latest.pt']
    if os.path.lexists(out / 'final.pt') or expected_step == cfg['steps']:
        alias_names.append('final.pt')
    known_raw = {f'raw_step_{step:08d}' for step in modern.RAW_STEPS}
    if any(path.name not in known_raw for path in out.glob('raw_step_*')):
        raise ValueError('Unknown raw checkpoint alias; no retention is authorized')
    alias_names.extend(path.name + '/checkpoint.pt' for path in sorted(out.glob('raw_step_*')))
    if cfg['modern']['role'] == 'scientific50000' and any(
            not (out / f'raw_step_{step:08d}').is_symlink() for step in modern.RAW_STEPS if step <= expected_step):
        raise ValueError('A declared raw scientific checkpoint target is missing')
    for alias in alias_names:
        receipt, directory = modern._durable_receipt(out, alias)
        name = str(directory.relative_to(out))
        if name not in generations or receipt['step'] > expected_step:
            raise ValueError('Protected alias is not a recognized completed-boundary generation')
        protect(generations[name]['checkpoint'], 'committed alias: ' + alias)
        aliases[alias] = {'target': str((directory / 'checkpoint.pt').relative_to(out)),
                          'receipt': modern._file(directory / 'receipt.json')}
    if latest['selected'] is not None:
        pointer = out / 'selection.json'
        if not pointer.is_symlink() or pointer.resolve(strict=True) != out / latest['selected']['manifest']:
            raise ValueError('Current selection pointer differs from the committed latest selection')
    elif os.path.lexists(out / 'selection.json'):
        raise ValueError('A selection pointer exists without a committed selection')

    for generation in generations.values():
        checkpoint = generation['checkpoint']
        if not generation['complete'] or generation['kind'] == 'initial.pt' or generation['kind'].startswith('raw_step_'):
            protect(checkpoint, 'failed/uncommitted, initial, or raw generation')
    for kind in ('latest.pt', 'final.pt'):
        eligible = [item for item in generations.values()
                    if item['kind'] == kind and item['complete'] and item['step'] <= expected_step
                    and item['checkpoint'] not in retired and item['checkpoint'] not in protected
                    and (item['selected'] is None or selections[item['selected']['manifest']]['checkpoint'] not in retired)]
        earlier = [item for item in eligible if item['step'] < expected_step]
        if eligible:
            previous = max(earlier or eligible, key=lambda item: (item['step'], item['mtime_ns'], item['checkpoint']))
            protect(previous['checkpoint'], 'previous recoverable ' + kind)

    # Preserve any other aliases, including interrupted atomic-publication symlinks.
    for name, entry in entries.items():
        if entry['type'] == 'symlink':
            target = (out / name).resolve(strict=False)
            for candidate in verified:
                if out / candidate == target or target in (out / candidate).parents:
                    protect(candidate, 'existing symlink: ' + name)
    for name, item in verified.items():
        if name.endswith('/checkpoint.pt') and (out / name).stat().st_nlink != 1:
            protect(name, 'hardlinked payload; not eligible for retirement')
    for generation in generations.values():
        if generation['checkpoint'] in protected:
            protect(generation['receipt'], 'metadata of protected durable generation')
        if generation['checkpoint'] in protected and generation['selected'] is not None:
            selected = generation['selected']
            modern._selection_manifest(out, selected)  # Original strict guard, never retirement-aware.
            for name in selections[selected['manifest']]['artifacts'] + [selected['manifest']]:
                protect(name, 'dependency of protected durable receipt: ' + generation['receipt'])
    for manifest_name, selection in selections.items():
        if uncertain_dependencies or not selection['complete'] or manifest_name not in referenced:
            for name in selection['artifacts'] + [manifest_name]:
                protect(name, 'pending/failed/uncommitted or unknown-dependency selection')
    if any(name in retired for name in protected):
        raise ValueError('A protected receipt depends on retired weights; no deletion is safe')

    actions = []
    for generation in generations.values():
        name = generation['checkpoint']
        if generation['complete'] and name not in protected and name not in retired:
            actions.append({**verified[name], 'attempt_id': generation['attempt_id'],
                            'kind': generation['kind'], 'step': generation['step']})
    for manifest_name, selection in selections.items():
        name = selection['checkpoint']
        if selection['complete'] and manifest_name in referenced and name not in protected and name not in retired:
            actions.append({**verified[name], 'attempt_id': selection['attempt_id'],
                            'kind': 'selected', 'step': selection['step']})
    actions.sort(key=lambda item: item['path'])
    return {
        'schema': SCHEMA, 'record': 'plan', 'tool': modern._file(MODULE),
        'run_directory': str(out), 'run_id': cfg['run_id'], 'expected_step': expected_step,
        'failed_launch_intervals': list(failed_launch_intervals),
        'full_config_sha256': config_sha, 'resolved': resolved_binding,
        'sources': sources, 'backend': modern.BACKEND_IDENTITY,
        'boundary_evidence': {name: modern._file(out / name) for name in
                              ('attempts.jsonl', 'result.json', 'modern_checkpoint_manifest.json')},
        'protected_aliases': aliases,
        'protected_bindings': {name: {'binding': entries[name], 'reasons': reasons[name]} for name in sorted(protected)},
        'preserved_incomplete': skipped, 'prior_receipts': prior,
        'before_integrity': before, 'retire': actions,
        'retire_payload_bytes': sum(item['bytes'] for item in actions), 'boundaries': POLICY,
    }


def _execute_plan(run, plan, output, *, apply=False):
    """Private action helper for a checked graph; caller guarantees no writer."""
    out = Path(run).resolve(strict=True)
    output = _output(out, output)
    plan_path = output.with_name(output.name + '.plan.json')
    journal_path = output.with_name(output.name + '.actions.jsonl')
    retired, failures, after = [], [], None
    plan_binding = None
    started = time.time()
    try:
        if (plan['schema'] != SCHEMA or plan['record'] != 'plan' or plan['run_directory'] != str(out)
                or plan['tool'] != modern._file(MODULE) or plan['sources'] != modern._sources()
                or plan['backend'] != modern.BACKEND_IDENTITY
                or plan['full_config_sha256'] != modern._json_sha(_resolved(out))):
            raise ValueError('Action plan is not bound to this current run/config/source/tool')
        _checked(plan['resolved'])
        for binding in plan['prior_receipts']:
            _checked(binding)
        for binding in plan.get('caller_bindings', {}).values():
            _checked(binding)
        if _snapshot(out) != plan['before_integrity']:
            raise ValueError('Run changed after planning; no deletion is authorized')
        paths = [item['path'] for item in plan['retire']]
        if len(paths) != len(set(paths)):
            raise ValueError('Duplicate retirement action')
        for item in plan['retire']:
            path = out / item['path']
            if (path.name != 'checkpoint.pt' or path.parent.parent not in (out, out / 'durable_states')
                    or '..' in Path(item['path']).parts or Path(item['path']).is_absolute()
                    or item['path'] in plan['protected_bindings'] or path.is_symlink()
                    or path.parent.is_symlink() or path.stat().st_nlink != 1
                    or plan['before_integrity']['entries'].get(item['path']) != {
                        'type': 'file', 'sha256': item['sha256'], 'bytes': item['bytes']}):
                raise ValueError('Action is not an unreferenced regular checkpoint payload')
            _checked(item['authority'])
        _write_new(plan_path, plan)
        plan_binding = modern._file(plan_path)
        if apply:
            with journal_path.open('x') as journal:
                def event(value):
                    journal.write(json.dumps(value, allow_nan=False) + '\n')
                    journal.flush()
                    os.fsync(journal.fileno())
                modern._sync_directory(output.parent)
                for item in plan['retire']:
                    path = out / item['path']
                    if (path.is_symlink() or path.parent.is_symlink() or path.stat().st_nlink != 1
                            or path.stat().st_size != item['bytes'] or modern.digest(path) != item['sha256']):
                        raise ValueError(f'Payload changed before retirement: {path}')
                    _checked(item['authority'])
                    event({'event': 'intent', 'plan': plan_binding, 'payload': item})
                    path.unlink()
                    retired.append(item)
                    modern._sync_directory(path.parent)
                    event({'event': 'retired', 'payload': item})
        after = _snapshot(out)
        expected = dict(plan['before_integrity']['entries'])
        for item in retired:
            del expected[item['path']]
        if after['entries'] != expected:
            raise ValueError('Post-retention integrity differs beyond the explicitly retired payloads')
        for alias in plan['protected_aliases']:
            modern._durable_receipt(out, alias)
    except BaseException as exc:
        failures.append({'type': type(exc).__name__, 'message': str(exc)})
        try:
            after = _snapshot(out)
        except BaseException as integrity_error:
            failures.append({'type': type(integrity_error).__name__, 'message': str(integrity_error),
                             'boundary': 'after-integrity snapshot'})
    receipt = {
        'schema': SCHEMA, 'record': 'result', 'status': 'failed' if failures else ('applied' if apply else 'dry_run'),
        'tool': modern._file(MODULE), 'run_directory': str(out), 'run_id': plan['run_id'],
        'expected_step': plan['expected_step'], 'apply': bool(apply), 'plan': plan_binding,
        'protected_bindings': plan['protected_bindings'], 'before_integrity': plan['before_integrity'],
        'after_integrity': after, 'retired': retired, 'retired_payload_bytes': sum(item['bytes'] for item in retired),
        'failures': failures, 'started_unix': started, 'ended_unix': time.time(), 'boundaries': POLICY,
    }
    if journal_path.exists():
        receipt['action_journal'] = modern._file(journal_path)
    _write_new(output, receipt)
    return {'receipt': modern._file(output), 'status': receipt['status'],
            'planned_payload_bytes': plan['retire_payload_bytes'], 'retired_payload_bytes': receipt['retired_payload_bytes']}


def _authorization(run, config, config_sha256, expected_step, training_plan, training_plan_sha256):
    config_path = _checked({'file': str(Path(config).resolve(strict=True)), 'sha256': config_sha256})
    cfg = modern.preflight(modern._json(config_path))
    out = Path(run).absolute()
    if (cfg['modern']['role'] != 'scientific50000' or cfg['device'] != 'cuda'
            or not re.fullmatch(r'modern_composer_v3_[A-Za-z0-9_]+', cfg['run_id'])
            or cfg['kind'] not in {'modern_composer_v1', 'modern_pooled_v1'}
            or out != modern.BASE / 'local/runs' / cfg['run_id'] or out.resolve(strict=True) != out
            or type(expected_step) is not int or expected_step not in PHASES):
        raise ValueError('CLI/API retention accepts only an exact NEW v3 scientific run at10k/20k/50k, never proof/operational runs')
    caller_path = _checked({'file': str(Path(training_plan).resolve(strict=True)), 'sha256': training_plan_sha256})
    caller = modern._json(caller_path)
    producer_plan = modern._json(modern.PLAN)
    science_path = _checked(caller['science_plan'])
    science = modern._json(science_path)
    _checked(caller['original_retention_tool_snapshot'])
    observer = modern._file(MODULE.with_name('modern_cli.py'))
    if (caller['schema'] != CALLER_SCHEMA or caller['sources'] != modern._sources()
            or caller['backend'] != modern.BACKEND_IDENTITY or caller['retention_tool'] != modern._file(MODULE)
            or caller['cli_exit_observer'] != observer
            or caller['source_bound_plan'] != modern._file(modern.PLAN)
            or producer_plan['sources'] != modern._sources() or producer_plan['backend'] != modern.BACKEND_IDENTITY
            or science['schema'] != 'phase2_modern_training_retention/1'
            or any(science[key] != caller[key] for key in ('sources', 'backend', 'source_bound_plan'))
            or caller['original_retention_tool_snapshot']['sha256'] != science['retention_tool']['sha256']):
        raise ValueError('Pinned operational authorization must bind the unchanged science plan, archived original tool, current tool and external exit observer')
    rows = [row for row in caller['runs'] if row['run_id'] == cfg['run_id']]
    original_rows = [row for row in science['runs'] if row['run_id'] == cfg['run_id']]
    if (len(rows) != 1 or rows != original_rows or rows[0]['run_directory'] != str(out)
            or rows[0]['config'] != modern._file(config_path) or rows[0]['declared_new_run'] is not True
            or rows[0]['phase_steps'] != list(PHASES)):
        raise ValueError('Both plans must declare the identical new run/config and all three retention boundaries')
    return out, cfg, {'training_plan': modern._file(caller_path), 'config': modern._file(config_path),
                      'science_plan': modern._file(science_path), 'cli_exit_observer': observer,
                      'original_retention_tool_snapshot': caller['original_retention_tool_snapshot'],
                      'producer_plan': modern._file(modern.PLAN), 'retention_tool': modern._file(MODULE)}


def _exited_launches(cfg, expected_step, caller_bindings):
    launches, bindings = [], {}
    sources, config_sha = modern._sources(), modern._json_sha(cfg)
    for path in sorted((modern.SCRATCH / 'launches').glob(cfg['run_id'] + '_*.json')):
        if not re.fullmatch(re.escape(cfg['run_id']) + r'_\d+\.json', path.name):
            continue
        launch = modern._json(path)
        if (launch['config_sha256'] != config_sha or launch['sources'] != sources
                or launch['backend'] != modern.BACKEND_IDENTITY or type(launch['pid']) is not int or launch['pid'] <= 0):
            raise ValueError('Training launch is not source/config/backend/PID authenticated')
        try:
            os.kill(launch['pid'], 0)
        except OSError as exc:
            if exc.errno != errno.ESRCH:
                raise ValueError('Cannot establish that the training process has exited') from exc
        else:
            raise ValueError('Training PID still exists (including PID reuse); retention must not run concurrently')
        returned = path.with_name(path.stem + '_returned.json')
        result = modern._json(returned) if returned.is_file() else None
        if (result is None or result['launch'] != modern._file(path)
                or result['status'] != 'returned' or result['error'] is not None
                or result['pending_update_if_failed'] is not None):
            raise ValueError('A failed or unknown producer invocation forbids all pruning for this run')
        external_path = path.with_name(path.stem + '_external_exit.json')
        if external_path.is_symlink() or not external_path.is_file():
            raise ValueError('Missing actual external CLI exit evidence; preserve all checkpoint payloads')
        external = modern._json(external_path)
        command = [sys.executable, str(modern.MODULE), 'train', '--config', caller_bindings['config']['file']]
        if launch['resume']:
            command.append('--resume')
        if launch['stop_after'] is not None:
            command.extend(['--stop-after', str(launch['stop_after'])])
        if (external['schema'] != EXTERNAL_EXIT_SCHEMA
                or external['observer'] != caller_bindings['cli_exit_observer']
                or external['config'] != caller_bindings['config']
                or external['launch'] != modern._file(path) or external['child_pid'] != launch['pid']
                or external['command'] != command
                or not external['started_unix'] <= launch['started_unix'] <= external['exited_unix']
                or type(external['exit_code']) is not int or external['exit_code'] != 0):
            raise ValueError('Failed or unauthenticated actual CLI exit; preserve all checkpoint payloads even after recovery')
        bindings.update({path.name: modern._file(path), returned.name: modern._file(returned),
                         external_path.name: modern._file(external_path)})
        launches.append(launch)
    if not launches:
        raise ValueError('No actual training CLI launch/exit evidence exists for this run')
    launches.sort(key=lambda item: item['started_unix'])
    latest = launches[-1]
    if (latest['stop_after'] if latest['stop_after'] is not None else cfg['steps']) != expected_step:
        raise ValueError('The most recent CLI invocation did not exit at the requested boundary')
    earliest = min(int(item['started_unix'] * 1e9) for item in launches)
    if any(Path(caller_bindings[key]['file']).stat().st_mtime_ns > earliest
           for key in ('training_plan', 'science_plan')):
        raise ValueError('Both pinned plans must predeclare the NEW run before its first launch')
    return bindings, []


def retain_completed_phase(run, config, config_sha256, expected_step, output, *,
                           training_plan, training_plan_sha256, apply=False):
    """Scientific-only API; return a new receipt binding and explicit status.

    Caller excludes writers until return. A failed status is NOT permission to
    continue automatically; inspect the retained failure/plan/journal first.
    """
    out, cfg, bindings = _authorization(run, config, config_sha256, expected_step,
                                        training_plan, training_plan_sha256)
    output = _output(out, output)
    with (output.parent / '.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            launches, failed = _exited_launches(cfg, expected_step, bindings)
            plan = _plan_retention(out, expected_step, failed_launch_intervals=failed)
        except BaseException as exc:
            receipt = {'schema': SCHEMA, 'record': 'result', 'status': 'failed', 'apply': bool(apply),
                       'tool': modern._file(MODULE), 'run_directory': str(out), 'run_id': cfg['run_id'],
                       'expected_step': expected_step, 'caller_bindings': bindings, 'plan': None,
                       'before_integrity': None, 'after_integrity': None, 'retired': [],
                       'failures': [{'type': type(exc).__name__, 'message': str(exc)}], 'boundaries': POLICY}
            _write_new(output, receipt)
            return {'receipt': modern._file(output), 'status': 'failed', 'retired_payload_bytes': 0}
        plan['caller_bindings'] = {**bindings, **launches}
        return _execute_plan(out, plan, output, apply=apply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--config-sha256', required=True)
    parser.add_argument('--training-plan', required=True)
    parser.add_argument('--training-plan-sha256', required=True)
    parser.add_argument('--expected-step', required=True, type=int, choices=PHASES)
    parser.add_argument('--output', required=True)
    parser.add_argument('--apply', action='store_true', help='Actually unlink the planned payloads; default is dry-run')
    args = parser.parse_args()
    result = retain_completed_phase(args.run, args.config, args.config_sha256, args.expected_step, args.output,
                                   training_plan=args.training_plan, training_plan_sha256=args.training_plan_sha256,
                                   apply=args.apply)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 1 if result['status'] == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
