"""Lossless, reference-bound checkpoint storage; no trainer or retention policy.

A caller first authenticates its local pristine artifacts and constructs the exact
model (including non-encoder buffers), then calls ``build_reference`` once. Pin
that JSON manifest's ``reference_sha256`` in the new producer lineage, outside the
checkpoint. Never accept a checkpoint's own reference as the expected reference.
Artifact verification/model construction belongs to the caller; artifact labels,
SHA-256/byte pins, revision and construction policy are part of reference identity.

``compact_checkpoint(state, trainable_names, reference, *, role)`` accepts a
training-state dict containing ``model``. Recovery retains EVERY other entry;
inference deliberately projects only scalar publication/selection identity.
``expand_checkpoint(payload, pristine_model_state, reference, *, role)`` returns
the original recovery dict or an explicitly non-recoverable inference-state dict.
Its ``model`` is always complete, suitable for the consumer's existing exact-axis
checks and ``load_state_dict(..., strict=True)``. Roles never auto-convert.
``checkpoint_header(payload, *, role, reference=None)`` validates the format and
returns non-model metadata before model construction. Without an external
reference it checks self-consistency ONLY, not external reference authenticity;
publication SHA pins must already be checked. Expansion always needs the pinned
external reference and authenticates all pristine omitted tensor bytes.

Returned tensors/metadata alias caller inputs except retained tensor views whose
backing storage would serialize unrelated bytes. Consume/save synchronously; do
not mutate inputs concurrently. Expansion aliases the pristine frozen tensors:
load into the live model before discarding the pristine state. No model tensor is
cast, rounded or silently initialized. Non-tensor model extra-state is rejected.
Serialization uses the existing retrieval.save_checkpoint atomic writer; this
module intentionally makes no files and owns no commit/retention decisions.
"""

from collections import OrderedDict
from collections.abc import Mapping
import hashlib
import json
import math
import re

import torch


REFERENCE_FORMAT = 'encoder-checkpoint-reference-v1'
CHECKPOINT_FORMAT = 'encoder-compact-checkpoint-v1'
INFERENCE_STATE_FORMAT = 'encoder-inference-state-v1'
_INFERENCE_FIELDS = frozenset({
    'schema', 'step', 'best', 'best_step', 'selection_manifest', 'attempt_id',
    'resolved_sha256', 'input_generation_sha256', 'elapsed',
})
_HEX64 = re.compile(r'[0-9a-f]{64}\Z')
_HEX40 = re.compile(r'[0-9a-f]{40}\Z')
_REFERENCE_KEYS = frozenset({
    'format', 'identity', 'model_axes', 'trainable_names', 'frozen_sha256',
    'reference_sha256',
})
_PAYLOAD_KEYS = frozenset({
    'format', 'role', 'reference', 'reference_sha256', 'model_axes',
    'trainable_names', 'frozen_sha256', 'model', 'model_order',
    'model_mapping_type', 'model_metadata_present', 'model_metadata',
    'state_keys', 'state',
})


def _json_bytes(value):
    """Strict JSON identity: no tuple coercion, non-string keys, NaNs or objects."""
    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float:
            if not math.isfinite(item):
                raise ValueError('Reference identity contains a nonfinite float')
            return
        if type(item) is list:
            for child in item:
                check(child)
            return
        if type(item) is dict and all(type(key) is str for key in item):
            for child in item.values():
                check(child)
            return
        raise ValueError('Reference identity must contain only strict JSON values')
    check(value)
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('ascii')


def _exact_keys(value, keys, label):
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError(f'{label} keys differ from the explicit format')


def _identity(value):
    _exact_keys(value, {'model_id', 'revision', 'files', 'construction'}, 'Reference identity')
    if (type(value['model_id']) is not str or not value['model_id']
            or type(value['revision']) is not str or not _HEX40.fullmatch(value['revision'])
            or type(value['files']) is not dict or not value['files']
            or type(value['construction']) is not dict or not value['construction']):
        raise ValueError('Reference needs a model ID, exact revision, files and construction policy')
    for label, entry in value['files'].items():
        _exact_keys(entry, {'sha256', 'bytes'}, 'Reference artifact')
        if (type(label) is not str or not label
                or type(entry['sha256']) is not str or not _HEX64.fullmatch(entry['sha256'])
                or type(entry['bytes']) is not int or entry['bytes'] < 0):
            raise ValueError('Reference artifact byte/SHA-256 pin is invalid')
    return json.loads(_json_bytes(value))


def _model(state):
    if type(state) not in (dict, OrderedDict) or not state:
        raise ValueError('Model state must be a nonempty dict or OrderedDict')
    for name, tensor in state.items():
        if type(name) is not str or not name or not isinstance(tensor, torch.Tensor):
            raise ValueError('Model axes must be named tensors only')
        if (tensor.layout != torch.strided or tensor.is_quantized
                or tensor.device.type == 'meta' or tensor.is_conj() or tensor.is_neg()):
            raise ValueError(f'Unsupported exact tensor storage: {name}')
    if hasattr(state, '__dict__') and set(vars(state)) - {'_metadata'}:
        raise ValueError('Model state has unsupported mapping attributes')
    return state


def _axes(state):
    return [{'name': name, 'dtype': str(state[name].dtype),
             'shape': list(state[name].shape),
             'bytes': state[name].numel() * state[name].element_size()}
            for name in sorted(state)]


def _names(names, model_names):
    if isinstance(names, (str, bytes)):
        raise ValueError('Trainable names must be a collection, not a string')
    names = list(names)
    if (any(type(name) is not str for name in names)
            or len(set(names)) != len(names) or not set(names) <= set(model_names)):
        raise ValueError('Trainable names are duplicated or outside the model axes')
    return sorted(names)


def _tensor_sha256(tensor):
    # CPU/contiguous inputs are views, not copies; at most ONE tensor is staged.
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw).cast('B')).hexdigest()


def _reference(reference):
    _exact_keys(reference, _REFERENCE_KEYS, 'Reference')
    if reference['format'] != REFERENCE_FORMAT:
        raise ValueError('Unknown checkpoint reference format')
    _identity(reference['identity'])
    axes = reference['model_axes']
    if type(axes) is not list or not axes:
        raise ValueError('Reference model axes must be a nonempty canonical list')
    names = []
    for axis in axes:
        _exact_keys(axis, {'name', 'dtype', 'shape', 'bytes'}, 'Reference model axis')
        if (type(axis['name']) is not str or not axis['name']
                or type(axis['dtype']) is not str or not axis['dtype'].startswith('torch.')
                or type(axis['shape']) is not list
                or any(type(size) is not int or size < 0 for size in axis['shape'])
                or type(axis['bytes']) is not int or axis['bytes'] < 0):
            raise ValueError('Invalid reference model axis')
        names.append(axis['name'])
    if names != sorted(set(names)):
        raise ValueError('Reference model axes are duplicated or not canonical')
    if (type(reference['trainable_names']) is not list
            or _names(reference['trainable_names'], names) != reference['trainable_names']):
        raise ValueError('Reference trainable names are not canonical')
    frozen = set(names) - set(reference['trainable_names'])
    hashes = reference['frozen_sha256']
    if (type(hashes) is not dict or set(hashes) != frozen
            or any(type(value) is not str or not _HEX64.fullmatch(value) for value in hashes.values())):
        raise ValueError('Reference omitted-tensor byte pins differ from frozen axes')
    body = {key: value for key, value in reference.items() if key != 'reference_sha256'}
    if reference['reference_sha256'] != hashlib.sha256(_json_bytes(body)).hexdigest():
        raise ValueError('Reference canonical SHA-256 differs')
    return reference


def build_reference(pristine_model_state, trainable_names, *, identity):
    """Build a JSON-only manifest from caller-authenticated pristine frozen bytes.

    ``identity`` has exactly model_id, revision (40 lowercase hex), files (artifact
    label -> {sha256, bytes}), construction (nonempty JSON policy). Include buffer
    initialization/mapping and model-construction source pins in construction.
    Trainable pristine VALUES are irrelevant; all their axes still must be exact.
    """
    model = _model(pristine_model_state)
    names = _names(trainable_names, model)
    trainable = set(names)
    result = {'format': REFERENCE_FORMAT, 'identity': _identity(identity),
              'model_axes': _axes(model), 'trainable_names': names,
              'frozen_sha256': {name: _tensor_sha256(model[name]) for name in sorted(model)
                                if name not in trainable}}
    result['reference_sha256'] = hashlib.sha256(_json_bytes(result)).hexdigest()
    return result


def _authenticate_model(model, reference, *, frozen):
    if _axes(_model(model)) != reference['model_axes']:
        raise ValueError('Model key/dtype/shape/byte axes differ from the pristine reference')
    if frozen:
        for name, expected in reference['frozen_sha256'].items():
            if _tensor_sha256(model[name]) != expected:
                raise ValueError(f'Frozen tensor bytes differ from the pristine reference: {name}')


def _role(role):
    if type(role) is not str or role not in {'recovery', 'inference'}:
        raise ValueError('Checkpoint role must be exactly recovery or inference')


def _stored_tensor(tensor):
    # torch.save serializes an entire backing storage for views. Copy ONLY when
    # necessary to avoid leaking unrelated/frozen backing bytes into the payload.
    if (tensor.is_contiguous() and tensor.storage_offset() == 0
            and tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()):
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def compact_checkpoint(state, trainable_names, reference, *, role):
    """Project exact current weights and state into an explicit, role-bound format."""
    _role(role)
    reference = _reference(reference)
    if type(state) is not dict or 'model' not in state or any(type(key) is not str for key in state):
        raise ValueError('Checkpoint state must be a string-keyed dict containing model')
    model = state['model']
    if _names(trainable_names, model) != reference['trainable_names']:
        raise ValueError('Trainable parameter policy differs from the pinned reference')
    _authenticate_model(model, reference, frozen=True)
    if role == 'recovery':
        metadata = {key: value for key, value in state.items() if key != 'model'}
        state_keys = list(state)
    else:
        metadata = {key: value for key, value in state.items() if key in _INFERENCE_FIELDS}
        if any(value is not None and type(value) not in (str, int, bool, float)
               for value in metadata.values()):
            raise ValueError('Inference publication metadata must be scalar, never training state')
        state_keys = sorted(metadata)
    # Copy the small manifest only, never the model or optimizer tensors.
    expected = json.loads(_json_bytes(reference))
    return {'format': CHECKPOINT_FORMAT, 'role': role, 'reference': expected,
            'reference_sha256': expected['reference_sha256'],
            'model_axes': expected['model_axes'], 'trainable_names': expected['trainable_names'],
            'frozen_sha256': expected['frozen_sha256'],
            'model': {name: _stored_tensor(model[name]) for name in expected['trainable_names']},
            'model_order': list(model), 'model_mapping_type': type(model).__name__,
            'model_metadata_present': hasattr(model, '_metadata'),
            'model_metadata': getattr(model, '_metadata', None),
            'state_keys': state_keys, 'state': metadata}


def checkpoint_header(payload, *, role, reference=None):
    """Validate axes/role/metadata without constructing a model; return metadata.

    Recovery returns every original non-model field. Inference returns only
    schema, step, best, best_step, selection_manifest, attempt_id,
    resolved_sha256, input_generation_sha256 and elapsed when originally present.
    ``reference=None`` is structural validation, never an external identity pin.
    """
    _role(role)
    _exact_keys(payload, _PAYLOAD_KEYS, 'Compact checkpoint')
    embedded = _reference(payload['reference'])
    reference = _reference(reference) if reference is not None else embedded
    if payload['format'] != CHECKPOINT_FORMAT or payload['role'] != role:
        raise ValueError('Compact checkpoint format/role differs; inference is not recovery')
    if (_json_bytes(payload['reference']) != _json_bytes(reference)
            or payload['reference_sha256'] != reference['reference_sha256']):
        raise ValueError('Compact checkpoint reference identity differs from the external pin')
    for key in ('model_axes', 'trainable_names', 'frozen_sha256'):
        if _json_bytes(payload[key]) != _json_bytes(reference[key]):
            raise ValueError(f'Compact checkpoint {key} differs from the pinned reference')
    retained = payload['model']
    if type(retained) is not dict or set(retained) != set(reference['trainable_names']):
        raise ValueError('Compact checkpoint retained tensor keys differ from all trainable axes')
    if retained:
        _model(retained)
        expected_axes = [axis for axis in reference['model_axes'] if axis['name'] in retained]
        if _axes(retained) != expected_axes:
            raise ValueError('Compact checkpoint retained tensor dtype/shape/bytes differ')
    order = payload['model_order']
    expected_names = {axis['name'] for axis in reference['model_axes']}
    if (type(order) is not list or any(type(name) is not str for name in order)
            or len(order) != len(expected_names) or set(order) != expected_names):
        raise ValueError('Compact checkpoint original model order has missing/extra/duplicate axes')
    if (payload['model_mapping_type'] not in {'dict', 'OrderedDict'}
            or type(payload['model_metadata_present']) is not bool
            or (not payload['model_metadata_present'] and payload['model_metadata'] is not None)
            or (payload['model_mapping_type'] == 'dict' and payload['model_metadata_present'])):
        raise ValueError('Compact checkpoint model mapping/metadata is invalid')
    metadata = payload['state']
    state_keys = payload['state_keys']
    if (type(metadata) is not dict or any(type(key) is not str for key in metadata)
            or type(state_keys) is not list or any(type(key) is not str for key in state_keys)
            or len(state_keys) != len(set(state_keys))):
        raise ValueError('Compact checkpoint state key schema is invalid')
    if role == 'recovery':
        if 'model' in metadata or set(state_keys) != set(metadata) | {'model'}:
            raise ValueError('Recovery metadata has missing/extra keys')
    elif (not set(metadata) <= _INFERENCE_FIELDS or state_keys != sorted(metadata)
          or any(value is not None and type(value) not in (str, int, bool, float)
                 for value in metadata.values())):
        raise ValueError('Inference checkpoint contains recovery-only state')
    return metadata


def expand_checkpoint(payload, pristine_model_state, reference, *, role):
    """Return complete exact recovery state or explicit inference state; fail closed."""
    metadata = checkpoint_header(payload, role=role, reference=reference)
    reference = _reference(reference)
    _authenticate_model(pristine_model_state, reference, frozen=True)
    retained, order = payload['model'], payload['model_order']
    state_keys = payload['state_keys']
    constructor = OrderedDict if payload['model_mapping_type'] == 'OrderedDict' else dict
    model = constructor((name, retained[name] if name in retained else pristine_model_state[name])
                        for name in order)
    if payload['model_metadata_present']:
        model._metadata = payload['model_metadata']
    if role == 'inference':
        return {'format': INFERENCE_STATE_FORMAT, 'model': model, 'metadata': metadata}
    return {key: model if key == 'model' else metadata[key] for key in state_keys}
