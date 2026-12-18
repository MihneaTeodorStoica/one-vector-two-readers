"""Last-visible native-leaf masked-value control; decoder only, never a composer.

The original frozen masked producer owns admitted TRAIN loading, MaskSampler
(the original span/data/mask stream), cosine schedule and journal conventions.
This explicit producer instantiates only its identical position-conditioned MLP.
Scientific dispatch needs a fresh exact-config/source/attempt/resource grant.
CPU constructed proofs are neither native-stream equality nor quality evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shutil
import sys
import time
import uuid

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
for directory in (BASE, ROOT / 'src'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import masked_chunk_pretrain as original
from masked_chunk_model import _compact, _unit_fp32, _validate_inputs
from masked_io import guarded_bytes, guarded_json, guarded_pin
from modern_composer import ModernComposer
from onevector.evaluate import collate
from pretrain import _covered_tokens, _merge_interval
from retrieval import append_record, save

SCHEMA = 'phase2_last_visible_decoder/1'
CONFIG_SCHEMA = 'phase2_last_visible_decoder_config/1'
GRANT_SCHEMA = 'phase2_last_visible_decoder_execution_grant/1'
AREA = BASE / 'local/campaign_configs/masked_chunk_v1/last_decoder_v1'
FLOOR = 39752942592
CPU_CAP = 32 << 20
PEER_CAP = 16 << 20
OTHER_COMMITMENTS = 32 << 30
FRESH_END_STORAGE_RELEASE = {
    'path': str(AREA / 'fresh_end_unused_reservation_release_v1.json'),
    'sha256': '31ed5583ebd7e9383a657a00919d1ba461da4b02d1f4882600d3981a52426cdb',
    'bytes': 847,
}
FRESH_END = BASE / 'local/runs/joint_masktransfer_admitted_v2_rope768x12_fresh_end_s17_u10000'
ADDENDUM = BASE / 'local/campaign_configs/masked_chunk_v1/native_control_family_v1/last_control_addendum_v1.json'
PARENT_SHA = '163bf1bd1125503a0a2669d0addf2598382e82e4898ded9989300fffb6bc1376'
REFERENCE_SHA = 'f499290bf4b8cecc79f19e6d4575357787eb13184df961ea348f231375040f6f'
COMMON_RESOLVED_SHA = 'ef8e740bd887e2d4aa6add2dc419f6adbc465a9e40de553f2d3d0f4815663edc'
COMMON_CHECKPOINT_SHA = '74bb7a00934aecaebb39cdcfb53c0e3344dfec8c0c4906b5635ee86a975e5fa6'
FIELDS = {
    'schema', 'run_id', 'mode', 'readout', 'objective', 'dimension',
    'position_hidden', 'decoder_hidden', 'seed', 'steps', 'batch_size',
    'microbatch', 'mask_fraction', 'mask_span', 'curriculum', 'lr',
    'weight_decay', 'warmup', 'min_lr_ratio', 'clip', 'checkpoint_every',
    'device', 'precision', 'threads', 'max_output_bytes', 'max_wall_seconds',
    'authority', 'reference_config', 'initialization',
}
MATCHED = ('dimension', 'decoder_hidden', 'seed', 'steps', 'batch_size',
           'mask_fraction', 'mask_span', 'curriculum', 'lr', 'weight_decay',
           'warmup', 'min_lr_ratio', 'clip', 'precision', 'authority')

require = original.require
canonical = original.canonical
read_pin = original.read_pin


def implementations():
    return original.implementations() | {'masked_last_decoder': guarded_pin(__file__)}


def state_digest(state):
    """Stable decoder tensor identity, independent of torch.save container bytes."""
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(canonical({'key': name, 'dtype': str(tensor.dtype), 'shape': list(tensor.shape)}))
        digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class LastVisibleDecoder(nn.Module):
    """Only unit(last VALID AND NOT TARGET leaf) and fixed semantic positions.

    No encoder/composer/mask embedding is constructed or retained. Target values
    are detached, and selected root values are detached frozen inputs. Padding
    is sanitized before arithmetic; arbitrary padding preserves valid order.
    State keys are decoder.0/2.{weight,bias}; there is no retrieval export.
    """
    def __init__(self, dimension: int, position_hidden: int, decoder_hidden: int):
        super().__init__()
        for value in (dimension, position_hidden, decoder_hidden):
            require(type(value) is int and value > 0, 'Positive decoder dimensions required')
        self.dim = dimension
        self.hidden = position_hidden
        self.decoder_hidden = decoder_hidden
        # Exactly masked_chunk_model.MaskedChunkModel.decoder, without the
        # preceding composer/mask allocations. Native initialization is loaded
        # exclusively from authenticated COMMON STEP ZERO, never these RNG draws.
        self.decoder = nn.Sequential(
            nn.Linear(dimension + position_hidden, decoder_hidden),
            nn.GELU(),
            nn.Linear(decoder_hidden, dimension),
        )
        self.register_buffer('_sinusoidal_cache', torch.empty(0, position_hidden, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        self._sinusoidal_cache = torch.empty(0, self.hidden, device=self._sinusoidal_cache.device, dtype=torch.float32)
        return result

    def forward(self, leaves, counts, valid, masked):
        leaves, counts = _validate_inputs(leaves, counts, valid, self.dim)
        require(masked.shape == valid.shape and masked.dtype == torch.bool
                and masked.device == leaves.device, 'Boolean target mask must match valid on the input device')
        require(not bool((masked & ~valid).any()), 'Targets must be a subset of valid leaves')
        visible = valid & ~masked
        require(bool(masked.any(dim=1).all()) and bool(visible.any(dim=1).all()),
                'Each row needs a masked target and a visible leaf')
        indices = torch.arange(valid.shape[1], device=leaves.device).expand_as(valid)
        root_indices = indices.masked_fill(~visible, -1).amax(dim=1)
        selected = leaves.detach().gather(1, root_indices[:, None, None].expand(-1, 1, self.dim))[:, 0]
        root = _unit_fp32(selected)
        targets = _unit_fp32(leaves.detach())
        _, _, compact_valid, order = _compact(leaves, counts, valid)
        width = compact_valid.shape[1]
        # Call the original nonpersistent, FP32 sinusoidal cache implementation
        # directly, with only its two small cache attributes; no composer object.
        positions = ModernComposer._positions(self, width, root).unsqueeze(0).expand(root.shape[0], -1, -1)
        decoder_input = torch.cat((root[:, None].expand(-1, width, -1), positions), dim=-1)
        decoded = self.decoder(decoder_input.to(dtype=self.decoder[0].weight.dtype))
        compact_predictions = _unit_fp32(decoded).masked_fill(~compact_valid.unsqueeze(-1), 0)
        predictions = compact_predictions.new_zeros(leaves.shape).scatter(
            1, order.unsqueeze(-1).expand(-1, -1, self.dim), compact_predictions)
        return {'predictions': predictions, 'root': root, 'targets': targets,
                'reconstruction_mask': masked, 'root_indices': root_indices}


def output_directory(run_id):
    require(isinstance(run_id, str) and re.fullmatch(r'last_decoder_[A-Za-z0-9_.-]+', run_id),
            'Explicit last_decoder_ namespace required')
    out = AREA / 'runs' / run_id
    require(out.resolve().is_relative_to(AREA.resolve()), 'Output escapes last decoder namespace')
    return out


def resolve_config(value):
    require(isinstance(value, dict) and set(value) == FIELDS, 'Complete explicit decoder config required; unknown/missing fields')
    cfg = json.loads(canonical(value))
    require(cfg['schema'] == CONFIG_SCHEMA and cfg['mode'] in {'constructed_proof', 'admitted_native'}, 'Wrong decoder configuration role')
    output_directory(cfg['run_id'])
    require(cfg['readout'] == 'last_visible_native_leaf' and cfg['objective'] == 'root_to_masked_chunk_values',
            'Decoder control is neither pooled nor contextual-position readout')
    for name in ('dimension', 'position_hidden', 'decoder_hidden', 'steps', 'batch_size', 'microbatch',
                 'mask_span', 'checkpoint_every', 'threads', 'max_output_bytes'):
        require(type(cfg[name]) is int and cfg[name] > 0, f'Invalid positive integer {name}')
    require(cfg['batch_size'] >= 2 and cfg['microbatch'] <= cfg['batch_size'], 'Invalid logical/physical batch')
    require(type(cfg['seed']) is int and 0 <= cfg['seed'] < 2**32, 'Invalid seed')
    require(type(cfg['warmup']) is int and 0 <= cfg['warmup'] <= cfg['steps'], 'Invalid warmup')
    for name in ('lr', 'clip', 'max_wall_seconds'):
        require(type(cfg[name]) in (int, float) and math.isfinite(cfg[name]) and cfg[name] > 0, f'Invalid {name}')
    for name in ('weight_decay', 'min_lr_ratio'):
        require(type(cfg[name]) in (int, float) and math.isfinite(cfg[name]) and cfg[name] >= 0, f'Invalid {name}')
    require(0 <= cfg['min_lr_ratio'] <= 1 and type(cfg['mask_fraction']) in (int, float)
            and 0 < cfg['mask_fraction'] < 1, 'Invalid cosine floor or masking')
    require(cfg['precision'] in {'fp32', 'bf16'} and isinstance(cfg['device'], str)
            and re.fullmatch(r'cpu|cuda(?::[0-9]+)?', cfg['device']), 'Invalid precision/device')
    previous = 0
    require(isinstance(cfg['curriculum'], list) and cfg['curriculum'], 'Explicit curriculum required')
    for stage in cfg['curriculum']:
        require(isinstance(stage, dict) and set(stage) == {'until_step', 'span_leaves'}
                and type(stage['until_step']) is int and previous < stage['until_step'] <= cfg['steps']
                and type(stage['span_leaves']) is int and stage['span_leaves'] >= 2, 'Invalid curriculum')
        previous = stage['until_step']
    require(previous == cfg['steps'], 'Curriculum must cover fixed endpoint')
    if cfg['mode'] == 'constructed_proof':
        require(cfg['device'] == 'cpu' and cfg['threads'] == 1 and cfg['steps'] <= 16
                and cfg['batch_size'] <= 8 and cfg['dimension'] <= 64 and cfg['position_hidden'] <= 64
                and cfg['decoder_hidden'] <= 64 and cfg['max_output_bytes'] <= CPU_CAP
                and cfg['max_wall_seconds'] <= 240 and max(s['span_leaves'] for s in cfg['curriculum']) <= 16
                and cfg['authority'] is None and cfg['reference_config'] is None
                and cfg['initialization'] == {'kind': 'constructed_seeded_fixture'}, 'CPU proof exceeds its small new-path boundary')
    else:
        reference = json.loads(read_pin(cfg['reference_config']))
        require(reference['schema'] == original.SCHEMA and reference['mode'] == 'admitted_native'
                and reference['readout'] == 'end' and reference['objective'] == 'root'
                and all(cfg[name] == reference[name] for name in MATCHED)
                and cfg['position_hidden'] == reference['architecture']['hidden'], 'Native control diverges from common END/root science')
        require(cfg['reference_config']['sha256'] == REFERENCE_SHA, 'Only the completed common END/root configuration is supported')
        require(cfg['seed'] == 17 and cfg['steps'] == 10000 and cfg['batch_size'] == 32
                and cfg['dimension'] == cfg['position_hidden'] == 768 and cfg['decoder_hidden'] == 256
                and cfg['curriculum'] == [{'until_step': 7500, 'span_leaves': 16}, {'until_step': 10000, 'span_leaves': 64}]
                and cfg['device'].startswith('cuda') and cfg['precision'] == 'bf16', 'Fixed native exposure/shape/device contract differs')
        init = cfg['initialization']
        require(isinstance(init, dict) and set(init) == {'kind', 'resolved', 'manifest', 'checkpoint'}
                and init['kind'] == 'archived_common_step0'
                and init['resolved']['sha256'] == COMMON_RESOLVED_SHA
                and init['checkpoint']['sha256'] == COMMON_CHECKPOINT_SHA, 'Authenticated common step-zero initialization required')
    return cfg


def logical_bytes(path):
    """Stat-only inventory; never read active scientific output payloads."""
    total = 0
    if path.exists():
        for directory, _, files in os.walk(path):
            for name in files:
                entry = Path(directory) / name
                require(not entry.is_symlink(), 'Symlinks are not output artifacts')
                total += entry.stat().st_size
    return total


def storage_snapshot():
    # Parent observed bg_289 WHOLE completion and explicitly released unused
    # 5 GiB allowance. Existing bytes are already deducted from filesystem
    # free; never double-reserve them or inspect the completed payload here.
    return {'observed_unix_seconds': time.time(), 'free_bytes': shutil.disk_usage(BASE).free,
            'protected_floor_bytes': FLOOR, 'other_committed_bytes': OTHER_COMMITMENTS,
            'fresh_end_remaining_commitment_bytes': 0,
            'fresh_end_unused_allowance_release': FRESH_END_STORAGE_RELEASE,
            'peer_slice_reserved_bytes': PEER_CAP}


def resource_guard(cfg, additional=0):
    require(type(additional) is int and additional >= 0, 'Invalid write reservation')
    used = logical_bytes(output_directory(cfg['run_id']))
    require(used + additional <= cfg['max_output_bytes'], 'Run allowance exhausted; preserve recovery/failure files')
    snapshot = storage_snapshot()
    own_remaining = max(0, cfg['max_output_bytes'] - used)
    if cfg['mode'] == 'constructed_proof':
        # The 32 MiB reservation includes ALL source/config/proof artifacts,
        # not just the individual lifecycle run whose writer called this guard.
        namespace_used = logical_bytes(AREA) + Path(__file__).stat().st_size
        require(namespace_used + additional <= CPU_CAP, '32 MiB total decoder slice artifact cap exhausted')
        own_remaining = CPU_CAP - namespace_used
    needed = FLOOR + OTHER_COMMITMENTS + snapshot['fresh_end_remaining_commitment_bytes'] + PEER_CAP + own_remaining
    require(snapshot['free_bytes'] >= needed, 'Protected floor and all outstanding reservations fail closed')
    return snapshot | {'namespace_or_run_remaining_bytes': own_remaining, 'required_free_bytes': needed}


def cpu_environment():
    for name in ('CUDA_VISIBLE_DEVICES',):
        require(os.environ.get(name) == '', 'CPU proof must hide CUDA before interpreter startup')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        require(os.environ.get(name) == '1', f'CPU1 environment requires {name}=1')
    require(os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1', 'CPU proof must remain offline')
    address = resource.getrlimit(resource.RLIMIT_AS)[0]
    cpu = resource.getrlimit(resource.RLIMIT_CPU)[0]
    require(0 < address <= 24 << 30 and 0 < cpu <= 180, 'CPU1 proof needs AS<=24GiB and CPU<=180s limits')
    require(len(os.sched_getaffinity(0)) == 1, 'CPU proof must have one-core affinity')


def _gpu_uuid_matches(actual, expected):
    """Compare Torch bare UUIDs with NVIDIA's GPU-prefixed identifiers."""
    return uuid.UUID(str(actual).removeprefix('GPU-')) == uuid.UUID(str(expected).removeprefix('GPU-'))


def validate_latest_gpu_release(grant):
    """Authenticate the allocator-named latest owner, not a historical success.

    The trusted parent decides WHICH owner is latest and pins its exact lease
    and whole release in this fresh grant. A failed process can release its
    slot after reaping/restoring reservations; that is not scientific success.
    No timestamp comparison establishes latest ownership.
    """
    expected = grant.get('latest_exclusive_slot')
    require(isinstance(expected, dict) and set(expected) == {
        'owner_job', 'owner_attempt', 'lease', 'gpu_uuid', 'whole_release'},
        'Latest exclusive owner/job/attempt/lease/GPU/whole-release binding required')
    require(all(isinstance(expected[key], str) and expected[key]
                for key in ('owner_job', 'owner_attempt', 'gpu_uuid'))
            and expected['gpu_uuid'] == grant.get('gpu_uuid'),
            'Latest exclusive owner GPU identity differs from this grant')
    lease = json.loads(read_pin(expected['lease']))
    lease_attempts = [lease[key] for key in ('attempt', 'attempt_id') if key in lease]
    lease_exclusive = [lease[key] for key in ('exclusive_campaign_gpu', 'exclusive_gpu') if key in lease]
    require(lease.get('GPU_authorized') is True and lease.get('gpu_uuid') == expected['gpu_uuid']
            and lease_attempts and all(value == expected['owner_attempt'] for value in lease_attempts)
            and lease_exclusive and all(value is True for value in lease_exclusive)
            and ('owner_job' not in lease or lease['owner_job'] == expected['owner_job']),
            'Pinned latest lease does not authorize the expected attempt/exclusive GPU identity')
    released = json.loads(read_pin(expected['whole_release']))
    require(released.get('schema') == 'phase2_gpu_exclusive_slot_whole_release/1'
            and released.get('owner_job') == expected['owner_job']
            and released.get('owner_attempt') == expected['owner_attempt']
            and released.get('lease') == expected['lease']
            and released.get('gpu_uuid') == expected['gpu_uuid'],
            'Whole release is not the exact allocator-named latest owner/lease/GPU')
    require(released.get('whole_process_completed') is True
            and released.get('worker_reaped') is True and released.get('gpu_lease_released') is True
            and released.get('future_storage_reservation_restored') is True
            and type(released.get('outstanding_commitments_bytes_restored')) is int
            and released['outstanding_commitments_bytes_restored'] >= OTHER_COMMITMENTS
            and type(released.get('actual_cli_exit_code')) is int,
            'Latest whole release lacks reaping/released GPU/restored full storage evidence')
    return {'owner_job': expected['owner_job'], 'owner_attempt': expected['owner_attempt'],
            'lease': expected['lease'], 'gpu_uuid': expected['gpu_uuid'],
            'whole_release': expected['whole_release'],
            'released_process_exit_code': released['actual_cli_exit_code'],
            'scientific_success_inferred': False}


def authorize(cfg, config_pin, grant_pin, attempt_id):
    require(isinstance(attempt_id, str) and re.fullmatch(r'[0-9a-f]{32}', attempt_id), 'Fresh explicit attempt ID required')
    require(isinstance(grant_pin, dict), 'No execution without a fresh exact-purpose grant')
    grant = json.loads(read_pin(grant_pin))
    sources = implementations()
    require(grant.get('schema') == GRANT_SCHEMA and grant.get('config') == config_pin
            and grant.get('sources') == sources and grant.get('attempt_id') == attempt_id
            and grant.get('namespace') == str(output_directory(cfg['run_id']))
            and grant.get('device') == cfg['device'] and grant.get('maximum_output_bytes') == cfg['max_output_bytes'],
            'Grant is not exact source/config/attempt/namespace/device/storage bound')
    require(grant.get('protected_floor_bytes') == FLOOR and grant.get('other_committed_bytes') == OTHER_COMMITMENTS
            and grant.get('peer_slice_reserved_bytes') == PEER_CAP
            and grant.get('fresh_end_remaining_commitment_bytes') == 0
            and grant.get('fresh_end_storage_release') == FRESH_END_STORAGE_RELEASE, 'Grant omits standing resource reservations/release')
    release = json.loads(read_pin(FRESH_END_STORAGE_RELEASE))
    completion = json.loads(read_pin(release['actual_whole_completion']))
    require(release.get('unused_allowance_released') is True and release.get('remaining_commitment_bytes') == 0
            and release.get('run_id') == FRESH_END.name
            and completion.get('actual_cli_exit_code') == 0
            and completion.get('observed_status') == 'actual_whole_background_tool_completion_delivered'
            and completion.get('scientific_result', {}).get('status') == 'completed'
            and completion['scientific_result'].get('step') == 10000, 'Missing actual fresh-END completion/storage release')
    now = time.time()
    require(type(grant.get('issued_unix_seconds')) in (int, float)
            and type(grant.get('expires_unix_seconds')) in (int, float)
            and grant['issued_unix_seconds'] <= now <= grant['expires_unix_seconds']
            and grant['expires_unix_seconds'] - grant['issued_unix_seconds'] <= 3600, 'Stale/nonfinite execution admission')
    if cfg['mode'] == 'constructed_proof':
        require(grant.get('purpose') == 'new_last_decoder_synthetic_train_resume_only'
                and grant.get('scientific_execution_authorized') is False and grant.get('GPU_authorized') is False
                and grant.get('cpu_cores') == 1 and grant.get('cpu_seconds') == 180
                and grant.get('address_space_bytes') == 24 << 30 and grant.get('wall_seconds') <= 240,
                'Wrong CPU-only purpose/allocation')
        cpu_environment()
    else:
        require(grant.get('purpose') == 'serial_native_last_visible_decoder_fixed10000'
                and grant.get('scientific_execution_authorized') is True and grant.get('GPU_authorized') is True
                and grant.get('exclusive_gpu') is True and grant.get('gpu_lease_released') is True
                and grant.get('confirmation_compute_fraction', 0) >= .25
                and type(grant.get('maximum_gpu_seconds')) in (int, float)
                and grant['maximum_gpu_seconds'] >= cfg['max_wall_seconds']
                and isinstance(grant.get('gpu_uuid'), str) and grant['gpu_uuid'].startswith('GPU-')
                and isinstance(grant.get('microbatch_capacity_receipt'), dict)
                and isinstance(grant.get('previous_gpu_actual_whole_completion'), dict),
                'Native CUDA has no fresh released lease/compute/storage/whole-completion authority')
        addendum = json.loads(read_pin(grant['last_control_addendum']))
        require(Path(grant['last_control_addendum']['path']).resolve() == ADDENDUM.resolve()
                and addendum['preserved_parent_declaration']['sha256'] == PARENT_SHA,
                'Wrong last-control role/declaration binding')
        previous_pin = grant['previous_gpu_actual_whole_completion']
        previous = json.loads(read_pin(previous_pin))
        clock = previous.get('external_process_clock', {})
        require(previous_pin == release['actual_whole_completion']
                and previous.get('schema') == 'phase2_scientific_masked_native_transfer_actual_whole/1'
                and previous.get('actual_cli_exit_code') == 0
                and previous.get('observed_status') == 'actual_whole_background_tool_completion_delivered'
                and previous.get('scientific_result', {}).get('status') == 'completed'
                and previous['scientific_result'].get('step') == 10000
                and clock.get('actual_cli_exit_code') == 0 and clock.get('wall_seconds', 0) > 0
                and Path(previous_pin['path']).stat().st_mtime <= grant['issued_unix_seconds'],
                'Previous successful science WHOLE completion clock is required, not latest-slot release')
        validate_latest_gpu_release(grant)
        capacity = json.loads(read_pin(grant['microbatch_capacity_receipt']))
        require(capacity.get('schema') == 'phase2_last_decoder_native_capacity/1'
                and capacity.get('sources') == sources and capacity.get('config') == config_pin
                and capacity.get('microbatch') == cfg['microbatch'] and capacity.get('span_leaves') == 64
                and capacity.get('actual_forward_backward_optimizer_completed') is True
                and capacity.get('peak_gpu_bytes', 0) > 0, 'New native decoder microbatch must be measured, not inherited')
    return grant, sources, resource_guard(cfg)


def initial_decoder(model, cfg):
    if cfg['mode'] == 'constructed_proof':
        return {'kind': 'constructed_seeded_fixture', 'native_common_initialization_proven': False,
                'decoder_sha256': state_digest(model.state_dict())}
    init = cfg['initialization']
    resolved_bytes = read_pin(init['resolved'])
    resolved = json.loads(resolved_bytes)
    reference = json.loads(read_pin(cfg['reference_config']))
    require(hashlib.sha256(resolved_bytes).hexdigest() == COMMON_RESOLVED_SHA
            and resolved['schema'] == original.SCHEMA and resolved['config'] == original.resolve_config(reference),
            'Common initialization resolved configuration differs')
    manifest = json.loads(read_pin(init['manifest']))
    require(manifest['schema'] == original.SCHEMA and manifest['step'] == 0
            and manifest['resolved_sha256'] == COMMON_RESOLVED_SHA
            and manifest['artifacts']['checkpoint.pt'] == init['checkpoint'], 'Not the authenticated common scientific step-zero checkpoint')
    # Authorized native dispatch only: deserialize the archived state, but do
    # not instantiate or execute any old composer. Exclude trained values by
    # exact historical pin, endpoint zero, and empty optimizer/work state.
    payload = read_pin(init['checkpoint'])
    state = torch.load(io.BytesIO(payload), weights_only=False, map_location='cpu')
    require(state['step'] == 0 and state['resolved_sha256'] == COMMON_RESOLVED_SHA
            and state['optimizer']['state'] == {} and state['work'] == {}
            and state['coverage'] == {} and state['observed_documents'] == [],
            'Trained or exposed state is not an initialization donor')
    decoder = {key: value for key, value in state['model'].items() if key.startswith('decoder.')}
    require(set(decoder) == set(model.state_dict()), 'Common decoder architecture/head keys differ')
    model.load_state_dict(decoder, strict=True)
    torch.set_rng_state(state['torch_rng'])
    return {'kind': init['kind'], 'resolved': init['resolved'], 'manifest': init['manifest'],
            'checkpoint': init['checkpoint'], 'decoder_sha256': state_digest(model.state_dict()),
            'native_common_initialization_proven': True,
            'archived_bytes_read': len(payload), 'archived_composer_constructed': False,
            'archived_composer_forward_calls': 0}


class ConstructedStream:
    """New synthetic changed-path fixture, deliberately NOT the old sampler.

    This is only CPU lifecycle evidence. Native execution uses the unchanged
    original.MaskSampler and original.load_source admission. No native/sampler
    equivalence is inferred from this separate fixture.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg['seed'])
        self.availability = {'constructed_only': True, 'old_sampler_executed': False}

    def state_dict(self):
        return {'rng': self.rng.bit_generator.state}

    def load_state_dict(self, state):
        require(set(state) == {'rng'}, 'Unexpected fixture stream state')
        self.rng.bit_generator.state = state['rng']

    def batch(self, step):
        cfg = self.cfg
        length = next(s['span_leaves'] for s in cfg['curriculum'] if step <= s['until_step'])
        tensors, masks, spans = [], [], []
        count = max(1, min(length - 1, math.ceil(length * cfg['mask_fraction'])))
        for index in range(cfg['batch_size']):
            values = self.rng.standard_normal((length, cfg['dimension'])).astype('float32')
            leaf = F.normalize(torch.from_numpy(values), dim=-1)
            mask = torch.zeros(length, dtype=torch.bool)
            mask[torch.from_numpy(self.rng.choice(length, count, replace=False))] = True
            identifier = f'new-decoder-fixture:{index}'
            tensors.append({'leaves': leaf, 'counts': torch.full((length,), 8.)})
            masks.append(mask)
            spans.append({'document_id': identifier, 'group': identifier, 'source': 'constructed_train_only',
                          'start_leaf': 0, 'end_leaf': length, 'start_token': 0, 'end_token': length * 8,
                          'masked_positions': mask.nonzero().flatten().tolist(), 'masked_tokens': count * 8})
        return tensors, torch.stack(masks), spans


def load_population(cfg):
    if cfg['mode'] == 'constructed_proof':
        return ConstructedStream(cfg), {'mode': 'constructed_proof', 'scientific': False}, {'dimension': cfg['dimension'], 'fixture': True}
    # Use the REAL admitted TRAIN source and unchanged original span sampler;
    # these functions are never called by the CPU-only changed-path proof.
    reference = json.loads(read_pin(cfg['reference_config']))
    rows, population, interface = original.load_source(reference)
    require(population['documents'] == 49147 and set(population['sources']) == {
        'mldr_en', 'fiqa', 'narrativeqa', 'msmarco_qa_v2_1', 'natural_questions'}, 'Full native five-source TRAIN population required')
    return original.MaskSampler(rows, cfg), population, interface


def journal(out, cfg, name, value):
    resource_guard(cfg, len((json.dumps(value, allow_nan=False) + '\n').encode()) + 1)
    append_record(out / name, value)


def write_json(out, cfg, name, value):
    resource_guard(cfg, len((json.dumps(value, indent=2, allow_nan=False) + '\n').encode()))
    save(out / name, value)


def load_checkpoint(out, pointer, resolved_sha):
    require(set(pointer) == {'generation', 'manifest_sha256'}
            and re.fullmatch(r'checkpoint_[0-9]{8}_[0-9a-f]{32}', pointer['generation']), 'Invalid decoder recovery pointer')
    directory = out / pointer['generation']
    require(directory.resolve().is_relative_to(out.resolve()), 'Checkpoint escaped decoder run')
    payload, pin = guarded_bytes(directory / 'manifest.json')
    require(pin['sha256'] == pointer['manifest_sha256'], 'Decoder checkpoint manifest changed')
    manifest = json.loads(payload)
    require(manifest['schema'] == SCHEMA and manifest['resolved_sha256'] == resolved_sha
            and set(manifest['artifacts']) == {'checkpoint.pt', 'decoder.pt'}, 'Not a decoder-only checkpoint interface')
    states = {}
    for name, artifact in manifest['artifacts'].items():
        require(Path(artifact['path']).absolute() == (directory / name).absolute(), 'Recovery artifact path differs')
        states[name] = torch.load(io.BytesIO(read_pin(artifact)), weights_only=False, map_location='cpu')
    state, export = states['checkpoint.pt'], states['decoder.pt']
    require(state['schema'] == export['schema'] == SCHEMA
            and state['step'] == export['step'] == manifest['step']
            and state['resolved_sha256'] == export['resolved_sha256'] == resolved_sha
            and export['purpose'] == 'masked_value_prediction_only_not_composer_transfer'
            and state_digest(state['decoder']) == state_digest(export['decoder']), 'Decoder recovery/export endpoints differ')
    return state, export, manifest


def load_decoder_selection(selection_pin, *, operational=False):
    path = Path(selection_pin['path']).absolute()
    require(path.name == 'selection.json' and path.resolve().is_relative_to((AREA / 'runs').resolve()), 'Wrong decoder selection namespace')
    selection = json.loads(read_pin(selection_pin))
    payload, pin = guarded_bytes(path.parent / 'resolved.json')
    bindings = json.loads(payload)
    cfg = resolve_config(bindings['config'])
    require(selection['schema'] == SCHEMA and selection['resolved_sha256'] == pin['sha256']
            and selection['schedule_completed'] is True and selection['step'] == cfg['steps']
            and selection['purpose'] == 'masked_value_prediction_only_not_composer_transfer'
            and operational == (cfg['mode'] == 'constructed_proof')
            and selection['scientific_native'] == (cfg['mode'] == 'admitted_native')
            and bindings['implementations'] == implementations(), 'Selection/source/role/endpoint mismatch')
    state, export, _ = load_checkpoint(path.parent, selection['checkpoint'], pin['sha256'])
    require(state['step'] == selection['step'] and export['interface'] == bindings['interface']
            and export['decoder_shape'] == {key: cfg[key] for key in ('dimension', 'position_hidden', 'decoder_hidden')}, 'Decoder selection interface differs')
    return export['decoder'], {'selection': selection_pin, 'purpose': selection['purpose'],
                               'retrieval_handoff': None, 'work': state['work']}


def run(config_pin, grant_pin, attempt_id, *, resume=False, stop_after=None):
    started = time.perf_counter()
    cfg = resolve_config(json.loads(read_pin(config_pin)))
    endpoint = cfg['steps'] if stop_after is None else stop_after
    require(type(resume) is bool and type(endpoint) is int and 1 <= endpoint <= cfg['steps'], 'Invalid resume/fixed endpoint')
    out = output_directory(cfg['run_id'])
    require(out.is_dir() if resume else not out.exists(), 'Fresh/resume decoder namespace mismatch')
    grant, sources, admission = authorize(cfg, config_pin, grant_pin, attempt_id)
    # Attempt grants are consumed before loading data or constructing any NN.
    admissions = AREA / 'admissions'
    admissions.mkdir(parents=True, exist_ok=True)
    marker = admissions / f'{attempt_id}.json'
    require(not marker.exists(), 'An execution attempt grant is single-use, including failed attempts')
    marker_payload = json.dumps({'schema': SCHEMA, 'attempt_id': attempt_id, 'config': config_pin,
                                 'grant': grant_pin, 'admission': admission}, indent=2) + '\n'
    resource_guard(cfg, len(marker_payload.encode()))
    with marker.open('x') as handle:
        handle.write(marker_payload)
    cuda = cfg['device'].startswith('cuda')
    if cuda:
        # No CUDA API, including availability/device queries, occurs before the
        # full fresh native authority and actual previous whole completion.
        require(torch.cuda.is_available(), 'Scientific CUDA has no CPU fallback')
        properties = torch.cuda.get_device_properties(cfg['device'])
        require(_gpu_uuid_matches(properties.uuid, grant['gpu_uuid']), 'Released GPU UUID differs from exact grant')
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.manual_seed_all(cfg['seed'])
        torch.cuda.reset_peak_memory_stats(cfg['device'])
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.default_generator.manual_seed(cfg['seed'])
    source_start = time.perf_counter()
    sampler, population, interface = load_population(cfg)
    source_seconds = time.perf_counter() - source_start
    model_start = time.perf_counter()
    model = LastVisibleDecoder(cfg['dimension'], cfg['position_hidden'], cfg['decoder_hidden'])
    initialization = initial_decoder(model, cfg)
    model.to(cfg['device'])
    model_seconds = time.perf_counter() - model_start
    parameters = list(model.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cfg['lr'], weight_decay=cfg['weight_decay'], foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda index: original.schedule(cfg, index))
    bindings = {'schema': SCHEMA, 'config': cfg, 'config_pin': config_pin, 'population': population,
                'interface': interface, 'availability': sampler.availability, 'implementations': sources,
                'initialization': initialization,
                'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'cuda': torch.version.cuda,
                            'precision': cfg['precision'], 'device': cfg['device']},
                'parameters': {'active_decoder': sum(p.numel() for p in parameters), 'inactive': 0,
                               'composer_constructed': 0, 'encoder_constructed': 0, 'mask_embedding_constructed': 0},
                'selection': 'fixed completed endpoint only', 'retrieval_handoff': None,
                'objective': 'mean_masked_chunk_cosine_distance_query_independent',
                'positions': 'original compacted span-relative sinusoidal positions; no text or IDs',
                'scope': 'TRAIN continuous frozen GTE values; not token MLM or retrieval quality'}
    step0, work, coverage, observed, pointer, training_seconds = 0, Counter(), {}, set(), None, 0.
    if resume:
        payload, pin = guarded_bytes(out / 'resolved.json')
        require(json.loads(payload) == bindings, 'Resume config/source/initialization/runtime/population changed')
        resolved_sha = pin['sha256']
        pointer = guarded_json(out / 'latest.json')
        state, _, _ = load_checkpoint(out, pointer, resolved_sha)
        step0 = state['step']
        require(step0 <= endpoint, 'Requested endpoint precedes restored state')
        model.load_state_dict(state['decoder'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        sampler.load_state_dict(state['sampler'])
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        if cuda:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        work, coverage, observed = Counter(state['work']), state['coverage'], set(state['observed_documents'])
        training_seconds = state['training_seconds']
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out, cfg, 'resolved.json', bindings)
        resolved_sha = guarded_pin(out / 'resolved.json')['sha256']
    journal(out, cfg, 'attempts.jsonl', {'event': 'start', 'attempt_id': attempt_id, 'grant': grant_pin,
            'restored_step': step0, 'started_unix_seconds': time.time(), 'restored_pointer': pointer,
            'source_loading_seconds': source_seconds, 'decoder_initialization_seconds': model_seconds,
            'input_and_model_loading_seconds': time.perf_counter() - started})

    def checkpoint(step):
        checkpoint_start = time.perf_counter()
        state = {'schema': SCHEMA, 'step': step, 'resolved_sha256': resolved_sha, 'decoder': model.state_dict(),
                 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'sampler': sampler.state_dict(),
                 'work': dict(work), 'coverage': coverage, 'observed_documents': sorted(observed),
                 'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
                 'cuda_rng': torch.cuda.get_rng_state_all() if cuda else [], 'training_seconds': training_seconds}
        export = {'schema': SCHEMA, 'step': step, 'resolved_sha256': resolved_sha, 'interface': interface,
                  'decoder_shape': {key: cfg[key] for key in ('dimension', 'position_hidden', 'decoder_hidden')},
                  'purpose': 'masked_value_prediction_only_not_composer_transfer', 'decoder': model.state_dict()}
        # Serialize once for exact reservation; retain failed/partial generations.
        serialized = {}
        for name, value in (('checkpoint.pt', state), ('decoder.pt', export)):
            buffer = io.BytesIO()
            torch.save(value, buffer)
            serialized[name] = buffer.getvalue()
        resource_guard(cfg, sum(map(len, serialized.values())) + 8192)
        generation = out / f'checkpoint_{step:08d}_{uuid.uuid4().hex}'
        generation.mkdir(exist_ok=False)
        for name, payload in serialized.items():
            with (generation / name).open('xb') as handle:
                handle.write(payload)
        write_json(generation, cfg, 'manifest.json', {'schema': SCHEMA, 'step': step, 'resolved_sha256': resolved_sha,
                   'artifacts': {name: guarded_pin(generation / name) for name in serialized}})
        result = {'generation': generation.name, 'manifest_sha256': guarded_pin(generation / 'manifest.json')['sha256']}
        write_json(out, cfg, 'latest.json', result)
        journal(out, cfg, 'io.jsonl', {'event': 'checkpoint', 'attempt_id': attempt_id, 'step': step,
                 'bytes': sum(map(len, serialized.values())), 'seconds': time.perf_counter() - checkpoint_start})
        return result

    if not resume:
        pointer = checkpoint(0)
    final_step, reason = step0, 'requested_endpoint'
    try:
        for step in range(step0 + 1, endpoint + 1):
            if time.perf_counter() - started >= cfg['max_wall_seconds']:
                reason = 'wall_budget_interruption_not_completion'
                break
            step_started = time.perf_counter()
            tensor_rows, masked, spans = sampler.batch(step)
            scheduled = {'optimizer_updates': 1, 'document_span_presentations': len(spans),
                         'chunk_presentations': masked.numel(), 'masked_chunk_predictions': int(masked.sum()),
                         'visible_chunk_presentations': int((~masked).sum()),
                         'represented_content_tokens': sum(s['end_token'] - s['start_token'] for s in spans),
                         'hidden_content_tokens': sum(s['masked_tokens'] for s in spans),
                         'new_encoder_forward_calls': 0, 'new_composer_forward_calls': 0}
            journal(out, cfg, 'work.jsonl', {'event': 'intent', 'attempt_id': attempt_id, 'step': step,
                    'spans': spans, 'scheduled_work_not_completed': scheduled,
                    'stream_sha256': hashlib.sha256(canonical({'spans': spans, 'mask': masked.tolist()})).hexdigest()})
            model.train()
            optimizer.zero_grad(set_to_none=True)
            denominator = int(masked.sum())
            loss_total, baseline_total = 0., 0.
            root_sum = torch.zeros(cfg['dimension'], device=cfg['device'])
            root_min, root_max = math.inf, 0.
            for first in range(0, len(spans), cfg['microbatch']):
                last = min(first + cfg['microbatch'], len(spans))
                leaves, counts, valid = collate(tensor_rows[first:last], cfg['device'])
                hidden = masked[first:last].to(cfg['device'])
                with torch.autocast(torch.device(cfg['device']).type, dtype=torch.bfloat16, enabled=cfg['precision'] == 'bf16'):
                    output = model(leaves, counts, valid, hidden)
                require(torch.equal(output['reconstruction_mask'], hidden & valid), 'Decoder changed requested mask')
                distance = 1 - (output['predictions'].float() * output['targets'].float()).sum(-1)
                loss = distance[hidden].sum() / denominator
                require(bool(torch.isfinite(loss)), 'Nonfinite last-root decoder loss')
                loss.backward()
                loss_total += float(loss.detach())
                with torch.no_grad():
                    weights = counts * (valid & ~hidden)
                    baseline = F.normalize((leaves.float() * weights[..., None]).sum(1), dim=-1)
                    baseline_total += float((1 - (baseline[:, None] * output['targets']).sum(-1))[hidden].sum()) / denominator
                    norms = output['root'].float().norm(dim=-1)
                    root_min, root_max = min(root_min, float(norms.min())), max(root_max, float(norms.max()))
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
            training_seconds += time.perf_counter() - step_started
            journal(out, cfg, 'learning.jsonl', {'attempt_id': attempt_id, 'step': step, 'cosine_distance': loss_total,
                    'visible_pool_target_distance': baseline_total, 'gradient_norm_before_clip': float(gradient_norm),
                    'root_norm_min': root_min, 'root_norm_max': root_max, 'root_mean_norm': float((root_sum / len(spans)).norm()),
                    'learning_rate': rate, 'completed_work': scheduled, 'attempt_seconds': time.perf_counter() - started})
            if step % cfg['checkpoint_every'] == 0 or step == endpoint:
                pointer = checkpoint(step)
        if final_step > step0 and final_step % cfg['checkpoint_every'] and final_step != endpoint:
            pointer = checkpoint(final_step)
    except BaseException as error:
        journal(out, cfg, 'attempts.jsonl', {'event': 'failure', 'attempt_id': attempt_id,
                'last_completed_in_memory_step': final_step, 'last_durable_checkpoint': pointer,
                'exception_type': type(error).__name__, 'exception': str(error),
                'attempt_wall_seconds': time.perf_counter() - started, 'schedule_completed': False})
        raise
    complete = final_step == cfg['steps']
    if complete:
        write_json(out, cfg, 'selection.json', {'schema': SCHEMA, 'schedule_completed': True,
                'resolved_sha256': resolved_sha, 'step': final_step, 'checkpoint': pointer,
                'scientific_native': cfg['mode'] == 'admitted_native',
                'purpose': 'masked_value_prediction_only_not_composer_transfer',
                'selection_policy': 'fixed completed endpoint; no loss/DEV selection', 'retrieval_handoff': None})
    result = {'schema': SCHEMA, 'run_id': cfg['run_id'], 'step': final_step, 'schedule_completed': complete,
              'reason': reason, 'checkpoint': pointer, 'work': dict(work), 'observed_documents': len(observed),
              'unique_represented_source_tokens': _covered_tokens(coverage),
              'attempt_wall_seconds': time.perf_counter() - started, 'cumulative_training_seconds': training_seconds,
              'process_max_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              'process_cpu_seconds': resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
              'peak_gpu_bytes': torch.cuda.max_memory_allocated(cfg['device']) if cuda else 0,
              'output_logical_bytes_before_result': logical_bytes(out),
              'scientific_native': cfg['mode'] == 'admitted_native', 'held_out_quality_claim': False,
              'whole_process_completion': False, 'retrieval_handoff': None}
    journal(out, cfg, 'attempts.jsonl', {'event': 'finish', 'attempt_id': attempt_id, **result})
    write_json(out, cfg, 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-pin', required=True, help='JSON path/SHA256/bytes pin')
    parser.add_argument('--grant-pin', required=True, help='Fresh exact-source/config/attempt execution pin')
    parser.add_argument('--attempt-id', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.config_pin), json.loads(args.grant_pin), args.attempt_id,
                         resume=args.resume, stop_after=args.stop_after), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
