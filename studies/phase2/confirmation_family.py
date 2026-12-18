"""Metadata-only, pre-score complete-family freezes; never scoring permission.

All metadata paths are absolute, resolved paths. Outputs must be in phase2 and
fresh. A plan has schema ``phase2.confirmation_family_plan.v1`` and the exact
keys checked in ``validate_plan``. ``sources`` prints the required local code
and numerical-runtime identities; it does not choose any scientific values.
``publish --plan P --plan-sha256 SHA --output F`` publishes a read-only freeze.
``validate --freeze F --freeze-sha256 SHA`` authenticates it without scores.

Query axes are JSONL metadata, not native query/qrel tables. Native query and
corpus pins, and selected checkpoint pins, are DECLARATIONS: this module never
opens those payloads/tensors. Their metadata, model/profile specifications,
DEV decision metadata and implementation files are authenticated. Such pins
are bindings, not proof of truthful metadata or historical nonaccess.

An outcome set has schema ``phase2.confirmation_outcome_set.v1`` and exact keys
``schema, family_id, freeze, complete, completed_unix_seconds, implementations,
units``. Each ordered unit has ``population_id, model_id, seed_id, binding_sha256,
provenance, executed, completed_unix_seconds, metrics``. ``metrics`` is a file
pin (path/sha256/bytes), and ``provenance`` must equal ``outcome_provenance``.
This externally SHA-pinned metadata attests execution; it does not independently
prove rank/metric recomputation. Scoring and existing permits are out of scope.
"""
from __future__ import annotations
from contextlib import contextmanager

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import stat
import secrets
import time
from typing import Any


BASE = Path(__file__).resolve().parent
PLAN_SCHEMA = 'phase2.confirmation_family_plan.v1'
FREEZE_SCHEMA = 'phase2.confirmation_family_freeze.v1'
OUTCOME_SCHEMA = 'phase2.confirmation_outcome_set.v1'
RESULT_SCHEMA = 'phase2.confirmation_family_analysis.v1'
SCOPE = 'This gates only the full-family analyzer; it grants no native scoring or other read access.'
CAVEATS = (
    'Query macro of fixed seed-mean paired effects, not equal-cluster macro.',
    'Conditional fixed-checkpoint, fixed-corpus cluster-bootstrap intervals have approximate Bonferroni coverage only.',
    'Operational groups and their sampling relevance/independence are caller assumptions, not proven independent units.',
    'Seed SD and crossed seed-cluster ranges are descriptive, not retraining-population inference.',
    'The external outcome metadata authenticates supplied executed metric exports; rankings and relevance metrics are not independently recomputed.',
    'Read-only files and SHA pins do not establish secrecy, trusted timestamps or historical nonaccess; query acquisition may predate this freeze.',
)


def _keys(value: Any, required: set[str], name: str, optional: set[str] | None = None) -> dict:
    if type(value) is not dict:
        raise ValueError(f'{name} must be an object')
    actual, allowed = set(value), required | (optional or set())
    if required - actual or actual - allowed:
        raise ValueError(f'{name}: missing={sorted(required - actual)}, unknown={sorted(actual - allowed)}')
    return value


def _text(value: Any, name: str) -> str:
    if type(value) is not str or not value or value != value.strip() or '\x00' in value:
        raise ValueError(f'{name} must be an explicit nonempty, unpadded string')
    return value


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _number(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f'{name} must be a finite real number, not boolean')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f'{name} must be finite')
    return float(value)


def _literal(value: Any, expected: Any, name: str) -> None:
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f'{name} must explicitly be {expected!r}')


def _array(value: Any, name: str, *, nonempty: bool = True) -> list:
    if type(value) is not list or (nonempty and not value):
        raise ValueError(f'{name} must be an explicit {"nonempty " if nonempty else ""}array')
    return value


def _axis(value: Any, name: str, *, unique: bool = True) -> list[str]:
    axis = _array(value, name)
    for item in axis:
        _text(item, name)
    if unique and len(set(axis)) != len(axis):
        raise ValueError(f'{name} contains duplicate identifiers')
    return axis


def _sha(value: Any, name: str) -> str:
    if type(value) is not str or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError(f'{name} must be a lowercase SHA256 hex digest')
    return value


def _path(value: Any, name: str, *, output: bool = False) -> Path:
    value = _text(value, name)
    path = Path(value)
    if not path.is_absolute() or str(path.resolve()) != value:
        raise ValueError(f'{name} must be an absolute, resolved path')
    if output and (path == BASE or not path.is_relative_to(BASE)):
        raise ValueError(f'{name} must be a file within {BASE}')
    return path


def _pin(value: Any, name: str, *, rows: bool = False, metadata: bool = False) -> dict:
    _keys(value, {'path', 'sha256', 'bytes'} | ({'rows'} if rows else set()), name)
    path = _path(value['path'], f'{name}.path')
    _sha(value['sha256'], f'{name}.sha256')
    _integer(value['bytes'], f'{name}.bytes', 1)
    if rows:
        _integer(value['rows'], f'{name}.rows', 1)
    if metadata and path.suffix not in {'.json', '.jsonl'}:
        raise ValueError(f'{name} must name JSON/JSONL metadata, not a tensor or raw payload')
    return value


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                       allow_nan=False) + '\n').encode('utf-8')


def object_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON field: {key}')
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise ValueError(f'Nonfinite JSON number: {value}')


def parse_json(payload: bytes | str, name: str) -> Any:
    try:
        return json.loads(payload, object_pairs_hook=_object, parse_constant=_bad_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError(f'Invalid strict JSON in {name}: {exc}') from exc


def read_pinned_bytes(pin: dict, *, readonly: bool = False,
                      forbidden_paths: list[str] | tuple[str, ...] = ()) -> bytes:
    """Authenticate one retained descriptor, refusing payload aliases before reads."""
    _pin(pin, 'file pin')
    path = _path(pin['path'], 'file pin.path')
    signature = lambda s: (s.st_dev, s.st_ino, s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f'Pinned input is not a regular file: {path}')
        if readonly and before.st_mode & 0o222:
            raise ValueError(f'Freeze must be read-only: {path}')
        if before.st_size != pin['bytes']:
            raise ValueError(f'Pinned file size differs: {path}')
        for forbidden in forbidden_paths:
            try:
                other = os.stat(forbidden)
            except FileNotFoundError:
                continue
            if (before.st_dev, before.st_ino) == (other.st_dev, other.st_ino):
                raise ValueError(f'Metadata descriptor aliases a declared payload before reading: {path}')
        if signature(before) != signature(path.stat(follow_symlinks=False)):
            raise ValueError(f'Pinned path changed before reading: {path}')
        with os.fdopen(descriptor, 'rb', closefd=False) as handle:
            payload = handle.read()
        if (signature(before) != signature(os.fstat(descriptor))
                or signature(before) != signature(path.stat(follow_symlinks=False))
                or hashlib.sha256(payload).hexdigest() != pin['sha256']):
            raise ValueError(f'Pinned file changed or SHA256 differs: {path}')
        return payload
    finally:
        os.close(descriptor)


def file_pin(path: str | Path) -> dict:
    """Return a pin for a known metadata/code file (or an already admitted export)."""
    path = Path(path).resolve()
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f'Expected regular file: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError(f'File changed while hashing: {path}')
    return {'path': str(path), 'sha256': digest.hexdigest(), 'bytes': after.st_size}


def source_identities() -> dict:
    return {key: file_pin(BASE / filename) for key, filename in (
        ('freeze', 'confirmation_family.py'), ('analysis', 'analyze_confirmation_family.py'),
        ('uncertainty', 'uncertainty.py'))}


def runtime_identity() -> dict:
    return {'python_version': platform.python_version(),
            'numpy_version': importlib.metadata.version('numpy')}


def _base_pin(pin: dict) -> dict:
    return {key: pin[key] for key in ('path', 'sha256', 'bytes')}


def metadata_pins(plan: dict) -> list[dict]:
    """All files this layer authenticates, excluding declared raw/tensor inputs."""
    pins = list(plan['implementations'].values())
    for scorer in plan['scorers']:
        pins.extend([scorer['implementation'], scorer['configuration'], *scorer['consumed_sources']])
    for model in plan['models']:
        pins.extend([model['model_specification'], model['profile_specification'],
                     model['seed_selection']['declaration']])
        for selection in model['selections']:
            pins.extend([selection['identity']['metadata'],
                         selection['development_selection']['evidence_metadata']])
    for protocol in plan['protocols']:
        pins.append(protocol['native_inputs']['source_manifest'])
    for population in plan['populations']:
        pins.extend([population['native_queries'], population['analysis_queries'],
                     population['cluster_definition']['provenance_metadata']])
    unique = {}
    for pin in pins:
        pin = _base_pin(pin)
        if pin['path'] in unique and pin != unique[pin['path']]:
            raise ValueError(f'Conflicting metadata pins for {pin["path"]}')
        unique[pin['path']] = pin
    return list(unique.values())


def planned_output_paths(plan: dict) -> list[str]:
    return [plan['outcome_set_path'], plan['analysis_output_path'],
            *(unit['metrics_path'] for unit in plan['units'])]


def declared_payload_paths(plan: dict) -> list[str]:
    """Declared native inputs/checkpoints are not opened by this layer."""
    paths = [protocol['native_inputs'][key]['path'] for protocol in plan['protocols']
             for key in ('query_table', 'corpus')]
    paths.extend(selection['identity']['checkpoint']['path'] for model in plan['models']
                 if model['kind'] == 'selected_checkpoint' for selection in model['selections'])
    return paths


def _separate_files(opened: list[str], forbidden: list[str]) -> None:
    """Reject declared payload aliases, including existing hardlinks, by stat only."""
    paths, identities = set(opened), set()
    for path in opened:
        try:
            info = Path(path).stat()
        except FileNotFoundError:
            continue
        identities.add((info.st_dev, info.st_ino))
    for path in forbidden:
        if path in paths:
            raise ValueError('Metadata/publication file aliases a declared raw or score payload')
        try:
            info = Path(path).stat()
        except FileNotFoundError:
            continue
        if (info.st_dev, info.st_ino) in identities:
            raise ValueError('Metadata/publication file is a hardlink alias of a declared payload')


def _not_nested(paths: list[str], name: str) -> None:
    if len(set(paths)) != len(paths):
        raise ValueError(f'{name} contain duplicate paths')
    ordered = sorted(Path(path).parts for path in paths)
    for left, right in zip(ordered, ordered[1:]):
        if len(left) < len(right) and right[:len(left)] == left:
            raise ValueError(f'{name} contain a file/ancestor collision')
    identities = set()
    for path in paths:
        try:
            info = Path(path).stat()
        except FileNotFoundError:
            continue
        identity = (info.st_dev, info.st_ino)
        if identity in identities:
            raise ValueError(f'{name} contain hardlink aliases')
        identities.add(identity)


def _jsonl_rows(payload: bytes, pin: dict, population: dict, *, analysis: bool) -> list[dict]:
    allowed = {'id', 'group', 'source', 'split', 'role', 'source_document_id', 'owner',
               'owner_id', 'group_status', 'fit_admission', 'fit', 'fit_allowed',
               'eligible', 'reserved_from_fitting'}
    rows = []
    for index, line in enumerate(payload.splitlines(), 1):
        if not line.strip():
            raise ValueError(f'Blank metadata row at {pin["path"]}:{index}')
        row = parse_json(line, f'{pin["path"]}:{index}')
        _keys(row, {'id', 'group'} if analysis else {'id'}, 'query metadata row', allowed)
        for key, value in row.items():
            if key in {'fit_admission', 'fit', 'fit_allowed', 'eligible'}:
                if value is not False and not (key == 'eligible' and value is None):
                    raise ValueError('Final query metadata cannot admit fitting')
            elif key == 'reserved_from_fitting':
                _literal(value, True, key)
            else:
                _text(value, f'query metadata.{key}')
        if 'source' in row and row['source'] != population['source']:
            raise ValueError('Query metadata source differs from the frozen population')
        if 'split' in row and row['split'] != 'confirmation':
            raise ValueError('Query metadata must describe confirmation, not training/DEV')
        rows.append(row)
    if len(rows) != pin['rows'] or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Query metadata count/unique native denominator differs')
    return rows


def _validate_native_source(protocol: dict, payload: bytes) -> dict:
    """Cross-check declarations using the existing native manifest, never raw tables."""
    inputs = protocol['native_inputs']
    manifest = parse_json(payload, inputs['source_manifest']['path'])
    required = {'source', 'revision', 'candidate_corpus_documents', 'official_query_counts', 'artifacts'}
    if type(manifest) is not dict or not required <= manifest.keys():
        raise ValueError('Native source manifest lacks its complete native table declarations')
    _text(manifest['source'], 'native source.source')
    _text(manifest['revision'], 'native source.revision')
    counts = manifest['official_query_counts']
    if type(counts) is not dict or 'confirmation' not in counts:
        raise ValueError('Native source manifest lacks the official confirmation query count')
    if (_integer(counts['confirmation'], 'native confirmation count', 1) != inputs['query_table']['rows']
            or _integer(manifest['candidate_corpus_documents'], 'native corpus count', 1) != inputs['corpus']['rows']):
        raise ValueError('Native source manifest counts contradict the declared native denominator/corpus')
    selected = {}
    names = {'confirmation.queries.jsonl': 'query_table', 'corpus.documents.jsonl': 'corpus'}
    for artifact in _array(manifest['artifacts'], 'native source.artifacts'):
        _keys(artifact, {'path', 'sha256', 'bytes', 'rows'}, 'native source artifact')
        path = Path(_text(artifact['path'], 'native source artifact.path'))
        if not path.is_absolute():
            path = BASE.parent.parent / path
        declared = {**artifact, 'path': str(path.resolve())}
        _pin(declared, 'native source artifact', rows=True)
        if path.name in names:
            key = names[path.name]
            if key in selected:
                raise ValueError('Native source manifest repeats a required native table')
            selected[key] = declared
    if set(selected) != {'query_table', 'corpus'}:
        raise ValueError('Native source manifest lacks its confirmation/corpus artifacts')
    for key, declared in selected.items():
        if canonical_bytes(declared) != canonical_bytes(inputs[key]):
            raise ValueError(f'Native source manifest artifact contradicts native_inputs.{key}')
    return manifest


def validate_plan(plan: dict, *, require_fresh_outcomes: bool) -> dict:
    """Validate structure and all metadata/code; never open raw queries or scores."""
    _keys(plan, {'schema', 'family_id', 'scope', 'approval', 'attestations', 'implementations',
                 'uncertainty', 'models', 'scorers', 'protocols', 'populations', 'family_count',
                 'planned_comparisons', 'units', 'outcome_set_path', 'analysis_output_path'}, 'plan')
    _literal(plan['schema'], PLAN_SCHEMA, 'plan.schema')
    _text(plan['family_id'], 'family_id')
    if plan['scope'] not in {'constructed_fixture', 'research_confirmation'}:
        raise ValueError('scope must explicitly distinguish constructed_fixture from research_confirmation')
    approval = _keys(plan['approval'], {'approved_for_analysis', 'approver_id', 'decision_id', 'rationale'}, 'approval')
    _literal(approval['approved_for_analysis'], True, 'approval.approved_for_analysis')
    for key in ('approver_id', 'decision_id', 'rationale'):
        _text(approval[key], f'approval.{key}')
    attestation = _keys(plan['attestations'], {'final_outcomes_not_inspected', 'acquisition_exposure_caveat',
        'no_historical_nonaccess_claim', 'no_filesystem_secrecy_claim', 'no_scoring_authorization'}, 'attestations')
    for key in ('final_outcomes_not_inspected', 'no_historical_nonaccess_claim',
                'no_filesystem_secrecy_claim', 'no_scoring_authorization'):
        _literal(attestation[key], True, f'attestations.{key}')
    _text(attestation['acquisition_exposure_caveat'], 'attestations.acquisition_exposure_caveat')
    implementations = _keys(plan['implementations'], {'freeze', 'analysis', 'uncertainty'}, 'implementations')
    for key, filename in (('freeze', 'confirmation_family.py'), ('analysis', 'analyze_confirmation_family.py'),
                          ('uncertainty', 'uncertainty.py')):
        _pin(implementations[key], f'implementations.{key}')
        if implementations[key]['path'] != str(BASE / filename):
            raise ValueError(f'Wrong local {key} implementation path')
    options = _keys(plan['uncertainty'], {'alpha', 'replicates', 'seed', 'chunk_size', 'python_version',
        'numpy_version', 'estimand', 'interval_method', 'crossed_seed_sensitivity', 'rng', 'quantile_method'}, 'uncertainty')
    alpha = _number(options['alpha'], 'uncertainty.alpha')
    if not 0 < alpha < 1:
        raise ValueError('alpha must be strictly between zero and one')
    _integer(options['replicates'], 'uncertainty.replicates', 2)
    _integer(options['seed'], 'uncertainty.seed')
    _integer(options['chunk_size'], 'uncertainty.chunk_size', 1)
    for key in ('python_version', 'numpy_version'):
        _text(options[key], f'uncertainty.{key}')
    for key, value in (('estimand', 'query_macro_fixed_seed_mean'),
        ('interval_method', 'bonferroni_conditional_cluster_percentile'),
        ('crossed_seed_sensitivity', 'descriptive'), ('rng', 'numpy.PCG64.SeedSequence'),
        ('quantile_method', 'linear')):
        _literal(options[key], value, f'uncertainty.{key}')

    scorers = {}
    for scorer in _array(plan['scorers'], 'scorers'):
        _keys(scorer, {'scorer_id', 'implementation', 'consumed_sources', 'configuration',
                      'protocol_identity', 'authorization_scope'}, 'scorer')
        identifier = _text(scorer['scorer_id'], 'scorer_id')
        if identifier in scorers:
            raise ValueError('Duplicate scorer_id')
        _pin(scorer['implementation'], 'scorer.implementation')
        if Path(scorer['implementation']['path']).suffix != '.py':
            raise ValueError('Scorer implementation must be a Python source file, not a payload')
        _pin(scorer['configuration'], 'scorer.configuration', metadata=True)
        _text(scorer['protocol_identity'], 'scorer.protocol_identity')
        _literal(scorer['authorization_scope'], 'external_existing_guards_unchanged', 'scorer.authorization_scope')
        code_paths = [scorer['implementation']['path']]
        for pin in _array(scorer['consumed_sources'], 'scorer.consumed_sources', nonempty=False):
            _pin(pin, 'scorer.consumed_source')
            if Path(pin['path']).suffix != '.py':
                raise ValueError('Consumed scorer sources must be Python source files')
            code_paths.append(pin['path'])
        if len(set(code_paths)) != len(code_paths):
            raise ValueError('Duplicated scorer source files')
        scorers[identifier] = scorer

    models = {}
    for model in _array(plan['models'], 'models'):
        _keys(model, {'model_id', 'profile_id', 'kind', 'model_specification', 'profile_specification',
                      'seed_ids', 'seed_selection', 'selections'}, 'model')
        identifier = _text(model['model_id'], 'model_id')
        if identifier in models:
            raise ValueError('Duplicate model_id')
        _text(model['profile_id'], 'profile_id')
        if model['kind'] not in {'selected_checkpoint', 'fixed_method'}:
            raise ValueError('Model kind must be selected_checkpoint or fixed_method')
        _pin(model['model_specification'], 'model.model_specification', metadata=True)
        _pin(model['profile_specification'], 'model.profile_specification', metadata=True)
        seeds = _axis(model['seed_ids'], 'model.seed_ids')
        if model['kind'] == 'fixed_method' and len(seeds) != 1:
            raise ValueError('A fixed method has exactly one explicitly labeled row')
        seed_selection = _keys(model['seed_selection'], {'stage', 'declaration', 'rationale',
                                                       'final_outcomes_used'}, 'seed_selection')
        if seed_selection['stage'] not in {'previously_predeclared_seed_selection', 'development_seed_selection'}:
            raise ValueError('Seed-selection provenance must be distinguished from this final pre-score freeze')
        _pin(seed_selection['declaration'], 'seed_selection.declaration', metadata=True)
        _text(seed_selection['rationale'], 'seed_selection.rationale')
        _literal(seed_selection['final_outcomes_used'], False, 'seed_selection.final_outcomes_used')
        selected_seeds = []
        for selection in _array(model['selections'], 'model.selections'):
            _keys(selection, {'seed_id', 'identity', 'development_selection'}, 'selection')
            selected_seeds.append(_text(selection['seed_id'], 'selection.seed_id'))
            identity = selection['identity']
            if model['kind'] == 'selected_checkpoint':
                _keys(identity, {'kind', 'checkpoint', 'metadata'}, 'selected identity')
                _pin(identity['checkpoint'], 'selected identity.checkpoint')
            else:
                _keys(identity, {'kind', 'method_id', 'revision', 'metadata'}, 'fixed identity')
                _text(identity['method_id'], 'fixed identity.method_id')
                _text(identity['revision'], 'fixed identity.revision')
            _literal(identity['kind'], model['kind'], 'identity.kind')
            _pin(identity['metadata'], 'identity.metadata', metadata=True)
            development = _keys(selection['development_selection'], {'role', 'population_ids', 'evidence_metadata',
                'selection_rule', 'rationale', 'final_outcomes_used'}, 'development_selection')
            _literal(development['role'], 'dev', 'development_selection.role')
            _axis(development['population_ids'], 'development_selection.population_ids')
            _pin(development['evidence_metadata'], 'development_selection.evidence_metadata', metadata=True)
            _text(development['selection_rule'], 'development_selection.selection_rule')
            _text(development['rationale'], 'development_selection.rationale')
            _literal(development['final_outcomes_used'], False, 'development_selection.final_outcomes_used')
        if selected_seeds != seeds:
            raise ValueError('Every model seed needs exactly one selected identity in declared seed order')
        models[identifier] = model

    protocols = {}
    for protocol in _array(plan['protocols'], 'protocols'):
        _keys(protocol, {'protocol_id', 'scorer_id', 'native_inputs', 'candidate_policy', 'exclusion_policy',
            'tie_policy', 'positive_policy', 'ranking_policy', 'query_input_policy', 'document_input_policy',
            'top_k', 'aggregation', 'metric_rules', 'export_provenance', 'query_macro_tolerance'}, 'protocol')
        identifier = _text(protocol['protocol_id'], 'protocol_id')
        if identifier in protocols or protocol['scorer_id'] not in scorers:
            raise ValueError('Duplicate protocol or unknown scorer')
        inputs = _keys(protocol['native_inputs'], {'source_manifest', 'query_table', 'corpus'}, 'native_inputs')
        _pin(inputs['source_manifest'], 'native_inputs.source_manifest', metadata=True)
        for key in ('query_table', 'corpus'):
            _pin(inputs[key], f'native_inputs.{key}', rows=True)
        for key in ('candidate_policy', 'exclusion_policy', 'tie_policy', 'positive_policy', 'ranking_policy',
                    'query_input_policy', 'document_input_policy'):
            _text(protocol[key], f'protocol.{key}')
        _integer(protocol['top_k'], 'protocol.top_k', 1)
        _literal(protocol['aggregation'], 'query_macro', 'protocol.aggregation')
        metrics = []
        for rule in _array(protocol['metric_rules'], 'protocol.metric_rules'):
            _keys(rule, {'metric', 'definition', 'raw_unit', 'higher_is_better', 'minimum', 'maximum'}, 'metric rule')
            metrics.append(_text(rule['metric'], 'metric rule.metric'))
            _text(rule['definition'], 'metric rule.definition')
            _text(rule['raw_unit'], 'metric rule.raw_unit')
            if type(rule['higher_is_better']) is not bool:
                raise ValueError('metric higher_is_better must be boolean')
            if _number(rule['minimum'], 'metric minimum') >= _number(rule['maximum'], 'metric maximum'):
                raise ValueError('Metric bounds must be ordered and nondegenerate')
        if len(set(metrics)) != len(metrics):
            raise ValueError('Duplicate metric rule')
        provenance = _keys(protocol['export_provenance'], {'evaluator', 'ir_measures_version',
                                                        'tie_policy', 'candidate_policy'}, 'export_provenance')
        for key, value in provenance.items():
            _text(value, f'export_provenance.{key}')
        tolerance = _keys(protocol['query_macro_tolerance'], {'absolute', 'relative'}, 'query_macro_tolerance')
        for key, value in tolerance.items():
            if not 0 <= _number(value, f'query_macro_tolerance.{key}') <= 1e-10:
                raise ValueError('Exported-mean numerical tolerances must be explicit and between 0 and 1e-10')
        protocols[identifier] = protocol

    populations = {}
    planned = []
    expected_units = []
    used_models, used_protocols, used_scorers = set(), set(), set()
    for population in _array(plan['populations'], 'populations'):
        _keys(population, {'population_id', 'source', 'revision', 'protocol_id', 'native_queries', 'analysis_queries',
            'native_query_ids', 'analysis_query_ids', 'analysis_query_cluster_ids', 'analysis_subset_rationale',
            'cluster_definition', 'seed_ids', 'model_ids', 'metric', 'higher_is_better', 'contrasts'}, 'population')
        identifier = _text(population['population_id'], 'population_id')
        if identifier in populations or population['protocol_id'] not in protocols:
            raise ValueError('Duplicate population or unknown protocol')
        for key in ('source', 'revision', 'analysis_subset_rationale', 'metric'):
            _text(population[key], f'population.{key}')
        protocol = protocols[population['protocol_id']]
        metric = next((rule for rule in protocol['metric_rules'] if rule['metric'] == population['metric']), None)
        if metric is None or type(population['higher_is_better']) is not bool or population['higher_is_better'] != metric['higher_is_better']:
            raise ValueError('Population metric/direction must exactly match a declared native metric rule')
        _pin(population['native_queries'], 'population.native_queries', rows=True, metadata=True)
        _pin(population['analysis_queries'], 'population.analysis_queries', rows=True, metadata=True)
        native = _axis(population['native_query_ids'], 'native_query_ids')
        analysis = _axis(population['analysis_query_ids'], 'analysis_query_ids')
        clusters = _axis(population['analysis_query_cluster_ids'], 'analysis_query_cluster_ids', unique=False)
        if len(native) != population['native_queries']['rows'] or len(native) != protocol['native_inputs']['query_table']['rows']:
            raise ValueError('Complete native query counts differ')
        if len(analysis) != population['analysis_queries']['rows'] or len(analysis) != len(clusters):
            raise ValueError('Analysis needs exactly one metadata row and supplied cluster per declared query')
        selected = set(analysis)
        if [query for query in native if query in selected] != analysis:
            raise ValueError('Analysis must be a declared native subset preserving native order')
        if len(set(clusters)) < 2:
            raise ValueError('Inferential API requires at least two explicitly justified supplied clusters')
        if set(clusters) & set(native):
            raise ValueError('Query IDs cannot themselves be supplied as cluster IDs')
        cluster = _keys(population['cluster_definition'], {'axis_origin', 'description', 'justification',
            'independence_assumption', 'derived_from_query_ids', 'operational_groups_not_proven_independent',
            'provenance_metadata'}, 'cluster_definition')
        if cluster['axis_origin'] not in {'source_content_family', 'source_document_family', 'provided_justified_group'}:
            raise ValueError('A justified external cluster axis is required; query-ID-derived groups are forbidden')
        for key in ('description', 'justification', 'independence_assumption'):
            _text(cluster[key], f'cluster_definition.{key}')
        _literal(cluster['derived_from_query_ids'], False, 'cluster_definition.derived_from_query_ids')
        _literal(cluster['operational_groups_not_proven_independent'], True, 'cluster_definition.operational_groups_not_proven_independent')
        _pin(cluster['provenance_metadata'], 'cluster_definition.provenance_metadata', metadata=True)
        seeds = _axis(population['seed_ids'], 'population.seed_ids')
        model_ids = _axis(population['model_ids'], 'population.model_ids')
        if not set(model_ids) <= set(models):
            raise ValueError('Population references unknown model IDs')
        contrast_ids, participating = [], set()
        for contrast in _array(population['contrasts'], 'population.contrasts'):
            _keys(contrast, {'contrast_id', 'candidate_model_id', 'baseline_model_id', 'baseline_mode',
                            'practical_margin', 'margin_rationale', 'contrast_rationale'}, 'contrast')
            contrast_id = _text(contrast['contrast_id'], 'contrast_id')
            contrast_ids.append(contrast_id)
            candidate_id, baseline_id = contrast['candidate_model_id'], contrast['baseline_model_id']
            if candidate_id not in model_ids or baseline_id not in model_ids or candidate_id == baseline_id:
                raise ValueError('Contrast must name distinct, declared candidate and baseline models')
            if models[candidate_id]['seed_ids'] != seeds:
                raise ValueError('Candidate seed axis differs from the explicit population seed order')
            if contrast['baseline_mode'] == 'fixed':
                if len(models[baseline_id]['seed_ids']) != 1:
                    raise ValueError('Fixed baseline must have exactly one explicitly labeled row')
            elif contrast['baseline_mode'] == 'matched':
                if models[baseline_id]['seed_ids'] != seeds:
                    raise ValueError('Matched baseline must have the exact population seed IDs/order')
            else:
                raise ValueError('baseline_mode must explicitly be fixed or matched')
            if _number(contrast['practical_margin'], 'practical_margin') < 0:
                raise ValueError('Raw-unit practical margin cannot be negative')
            _text(contrast['margin_rationale'], 'margin_rationale')
            _text(contrast['contrast_rationale'], 'contrast_rationale')
            participating.update((candidate_id, baseline_id))
            planned.append({'population_id': identifier, 'contrast_id': contrast_id})
        if len(set(contrast_ids)) != len(contrast_ids) or participating != set(model_ids):
            raise ValueError('Duplicate contrasts or models outside the complete planned comparisons')
        for model_id in model_ids:
            expected_units.extend((identifier, model_id, seed) for seed in models[model_id]['seed_ids'])
        used_models.update(model_ids)
        used_protocols.add(population['protocol_id'])
        used_scorers.add(protocol['scorer_id'])
        populations[identifier] = population
    if used_models != set(models) or used_protocols != set(protocols) or used_scorers != set(scorers):
        raise ValueError('Unused model/protocol/scorer declarations are not a complete exact family')
    family_count = _integer(plan['family_count'], 'family_count', 1)
    for comparison in _array(plan['planned_comparisons'], 'planned_comparisons'):
        _keys(comparison, {'population_id', 'contrast_id'}, 'planned comparison')
        _text(comparison['population_id'], 'planned population_id')
        _text(comparison['contrast_id'], 'planned contrast_id')
    if family_count != len(planned) or plan['planned_comparisons'] != planned:
        raise ValueError('family_count and the full ordered population/contrast family must agree exactly')
    tail = alpha / family_count / 2
    if not 0 < tail < 0.5 or 1.0 - tail == 1.0:
        raise ValueError('Adjusted uncertainty tails are not representable at float64 precision')
    units = []
    for unit in _array(plan['units'], 'units'):
        _keys(unit, {'population_id', 'model_id', 'seed_id', 'metrics_path'}, 'planned unit')
        for key in ('population_id', 'model_id', 'seed_id'):
            _text(unit[key], f'planned unit.{key}')
        units.append((unit['population_id'], unit['model_id'], unit['seed_id']))
        _path(unit['metrics_path'], 'planned unit.metrics_path', output=True)
    if units != expected_units:
        raise ValueError('Expected full ordered population/model/seed units, without missing, extra or duplicated arms')
    for key in ('outcome_set_path', 'analysis_output_path'):
        _path(plan[key], key, output=True)
    outputs = planned_output_paths(plan)
    _not_nested(outputs, 'Planned outputs')
    pins = metadata_pins(plan)
    declared_payloads = declared_payload_paths(plan)
    inputs = {pin['path'] for pin in pins} | set(declared_payloads)
    for output in outputs:
        output_path = Path(output)
        if any(output_path == Path(path) or output_path in Path(path).parents or Path(path) in output_path.parents for path in inputs):
            raise ValueError('A planned output aliases or encloses a declared input')
        if require_fresh_outcomes and os.path.lexists(output):
            raise FileExistsError(f'Pre-score freeze requires every planned outcome/output to be absent: {output}')
    _separate_files([pin['path'] for pin in pins], [*declared_payloads, *outputs])

    # All structural/family/output-path checks above precede metadata file access.
    forbidden = [*declared_payloads, *outputs]
    payloads = {pin['path']: read_pinned_bytes(pin, forbidden_paths=forbidden) for pin in pins}
    native_sources = {identifier: _validate_native_source(protocol, payloads[protocol['native_inputs']['source_manifest']['path']])
                      for identifier, protocol in protocols.items()}
    for key, expected in runtime_identity().items():
        if options[key] != expected:
            raise ValueError(f'Frozen numerical runtime differs: {key}')
    for population in populations.values():
        source = native_sources[population['protocol_id']]
        if source['source'] != population['source'] or source['revision'] != population['revision']:
            raise ValueError('Native source manifest source/revision differs from the population')
        native = _jsonl_rows(payloads[population['native_queries']['path']], population['native_queries'], population, analysis=False)
        analysis = _jsonl_rows(payloads[population['analysis_queries']['path']], population['analysis_queries'], population, analysis=True)
        if [row['id'] for row in native] != population['native_query_ids']:
            raise ValueError('Complete native metadata ID/order differs from the explicit frozen axis')
        if [row['id'] for row in analysis] != population['analysis_query_ids'] or [row['group'] for row in analysis] != population['analysis_query_cluster_ids']:
            raise ValueError('Analysis metadata query/cluster order differs from the frozen axis')
        by_id = {row['id']: row for row in native}
        for row in analysis:
            if any(row[key] != by_id[row['id']][key] for key in row.keys() & by_id[row['id']].keys()):
                raise ValueError('Analysis metadata changes native query/group/source/owner/fit metadata')
    return plan


def outcome_provenance(plan: dict, unit: dict) -> dict:
    """Exact metadata required for one executed export; no scores or I/O."""
    population = next(p for p in plan['populations'] if p['population_id'] == unit['population_id'])
    model = next(m for m in plan['models'] if m['model_id'] == unit['model_id'])
    selection = next(s for s in model['selections'] if s['seed_id'] == unit['seed_id'])
    protocol = next(p for p in plan['protocols'] if p['protocol_id'] == population['protocol_id'])
    scorer = next(s for s in plan['scorers'] if s['scorer_id'] == protocol['scorer_id'])
    return {
        'protocol_sha256': object_sha256(protocol), 'scorer_sha256': object_sha256(scorer),
        'model_sha256': object_sha256(model), 'selection_sha256': object_sha256(selection),
        'native_inputs_sha256': object_sha256(protocol['native_inputs']),
        'population_sha256': object_sha256(population),
        'native_query_ids': population['native_query_ids'], 'analysis_query_ids': population['analysis_query_ids'],
        'analysis_query_cluster_ids': population['analysis_query_cluster_ids'],
        'model_seed_ids': model['seed_ids'], 'population_seed_ids': population['seed_ids'],
        'metric_names': [rule['metric'] for rule in protocol['metric_rules']],
        'export_provenance': protocol['export_provenance'],
    }


def outcome_binding_sha256(plan: dict, unit: dict) -> str:
    return object_sha256({'family_id': plan['family_id'], 'unit': unit,
                          'provenance': outcome_provenance(plan, unit)})


def _check_publication_parent(path: Path, parent_fd: int) -> None:
    _path(str(path), 'publication output', output=True)
    current, retained = path.parent.stat(follow_symlinks=False), os.fstat(parent_fd)
    if (current.st_dev, current.st_ino) != (retained.st_dev, retained.st_ino):
        raise ValueError('Publication parent changed after admission')


@contextmanager
def publication_parent(path: str | Path):
    """Retain the canonical parent, traversing/creating directories without symlinks."""
    path = _path(str(Path(path)), 'publication output', output=True)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    parent_fd = os.open(BASE, flags)
    try:
        for component in path.parent.relative_to(BASE).parts:
            try:
                child_fd = os.open(component, flags, dir_fd=parent_fd)
            except FileNotFoundError:
                try:
                    os.mkdir(component, dir_fd=parent_fd)
                except FileExistsError:
                    pass
                child_fd = os.open(component, flags, dir_fd=parent_fd)
            os.close(parent_fd)
            parent_fd = child_fd
        _check_publication_parent(path, parent_fd)
        yield parent_fd
    finally:
        os.close(parent_fd)


def write_fresh_json(path: str | Path, value: Any, *, parent_fd: int | None = None) -> dict:
    """Publish no-overwrite through the admitted directory; reject path remapping."""
    path = _path(str(Path(path)), 'publication output', output=True)
    if parent_fd is None:
        with publication_parent(path) as retained:
            return write_fresh_json(path, value, parent_fd=retained)
    _check_publication_parent(path, parent_fd)
    payload = canonical_bytes(value)
    temporary = f'.family-{secrets.token_hex(16)}'
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent_fd)
    linked = False
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
        _check_publication_parent(path, parent_fd)
        os.link(temporary, path.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd,
                follow_symlinks=False)
        linked = True
        os.fsync(parent_fd)
        _check_publication_parent(path, parent_fd)
    except BaseException:
        if linked:
            os.unlink(path.name, dir_fd=parent_fd)
        raise
    finally:
        os.unlink(temporary, dir_fd=parent_fd)
    return {'path': str(path), 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}




def publish_freeze(plan_path: str | Path, plan_sha256: str, output: str | Path) -> dict:
    """Freeze an explicitly approved, complete pre-score metadata plan."""
    plan_path, output = Path(plan_path).resolve(), Path(output).resolve()
    _sha(plan_sha256, 'plan_sha256')
    plan_pin = {'path': str(plan_path), 'sha256': plan_sha256, 'bytes': plan_path.stat().st_size}
    _pin(plan_pin, 'plan', metadata=True)
    plan = parse_json(read_pinned_bytes(plan_pin), str(plan_path))
    validate_plan(plan, require_fresh_outcomes=True)
    _path(str(output), 'freeze output', output=True)
    _not_nested([str(output), str(plan_path), *planned_output_paths(plan)], 'Plan/freeze/outcome files')
    _separate_files([str(output), str(plan_path)], declared_payload_paths(plan))
    for pin in metadata_pins(plan):
        other = Path(pin['path'])
        if output == other or output in other.parents or other in output.parents:
            raise ValueError('Freeze output aliases or encloses bound metadata')
    # Recheck the original plan and prospective nonexistence immediately before publication.
    forbidden = [*declared_payload_paths(plan), *planned_output_paths(plan)]
    read_pinned_bytes(plan_pin, forbidden_paths=forbidden)
    for pin in metadata_pins(plan):
        read_pinned_bytes(pin, forbidden_paths=forbidden)
    for path in planned_output_paths(plan):
        if os.path.lexists(path):
            raise FileExistsError(f'Outcome path appeared before freeze publication: {path}')
    freeze = {'schema': FREEZE_SCHEMA, 'purpose': 'pre_score_full_family_analysis_only',
              'published_unix_seconds': time.time(), 'plan': plan_pin, 'bindings': plan}
    result = write_fresh_json(output, freeze)
    return {'freeze': result, 'family_id': plan['family_id'], 'scope': plan['scope'],
            'family_count': plan['family_count'], 'unit_count': len(plan['units']), 'authorization_scope': SCOPE}


def load_freeze(path: str | Path, sha256: str) -> tuple[dict, dict]:
    """Authenticate an externally SHA-pinned read-only freeze and its metadata."""
    path = Path(path).resolve()
    _sha(sha256, 'freeze_sha256')
    pin = {'path': str(path), 'sha256': sha256, 'bytes': path.stat().st_size}
    freeze = parse_json(read_pinned_bytes(pin, readonly=True), str(path))
    _keys(freeze, {'schema', 'purpose', 'published_unix_seconds', 'plan', 'bindings'}, 'freeze')
    _literal(freeze['schema'], FREEZE_SCHEMA, 'freeze.schema')
    _literal(freeze['purpose'], 'pre_score_full_family_analysis_only', 'freeze.purpose')
    published = _number(freeze['published_unix_seconds'], 'freeze.published_unix_seconds')
    if not 0 < published <= time.time():
        raise ValueError('Freeze publication time must be positive and not in the future; it is not a trusted timestamp')
    _pin(freeze['plan'], 'freeze.plan', metadata=True)
    _not_nested([str(path), freeze['plan']['path'], *planned_output_paths(freeze['bindings'])], 'Plan/freeze/outcome files')
    _separate_files([str(path), freeze['plan']['path']], declared_payload_paths(freeze['bindings']))
    validate_plan(freeze['bindings'], require_fresh_outcomes=False)
    forbidden = [*declared_payload_paths(freeze['bindings']), *planned_output_paths(freeze['bindings'])]
    plan_payload = read_pinned_bytes(freeze['plan'], forbidden_paths=forbidden)
    original = parse_json(plan_payload, freeze['plan']['path'])
    if canonical_bytes(original) != canonical_bytes(freeze['bindings']):
        raise ValueError('Frozen bindings differ from the externally pinned original plan')
    return freeze, pin


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('sources', help='Print code/runtime pins; choose no scientific options')
    publish = commands.add_parser('publish', help='Publish a fresh metadata-only pre-score freeze')
    publish.add_argument('--plan', required=True)
    publish.add_argument('--plan-sha256', required=True)
    publish.add_argument('--output', required=True)
    validate = commands.add_parser('validate', help='Validate an approved freeze without score reads')
    validate.add_argument('--freeze', required=True)
    validate.add_argument('--freeze-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'sources':
            result = {'implementations': source_identities(), 'runtime': runtime_identity()}
        elif args.command == 'publish':
            result = publish_freeze(args.plan, args.plan_sha256, args.output)
        else:
            freeze, pin = load_freeze(args.freeze, args.freeze_sha256)
            plan = freeze['bindings']
            result = {'freeze': pin, 'family_id': plan['family_id'], 'scope': plan['scope'],
                      'family_count': plan['family_count'], 'unit_count': len(plan['units']), 'authorization_scope': SCOPE}
    except (OSError, ValueError, TypeError, KeyError, importlib.metadata.PackageNotFoundError) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
