"""Explicit masked-pretraining composer -> fresh-head native retrieval transfer.

The reconstruction decoder and mask vector are never inherited. Readout and
initialization are explicit and source-bound; old native/joint producers remain
unchanged. Pretraining is paid separately from retrieval and all cache creation.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
import io
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn

import joint_scaling as joint
import masked_chunk_pretrain as producer
from masked_chunk_model import MaskedChunkModel
from large_encoder import _guard_paths
from masked_io import (GuardedFeatureStore as FeatureStore, GuardedReadPath,
                       guarded_binding, guarded_bytes, guarded_digest,
                       guarded_json)
from retrieval import save
from teacher_spans import feature_interface

MODULE = Path(__file__).resolve()
sys.modules.setdefault('masked_retrieval_transfer', sys.modules[__name__])
SCHEMA = 'phase2_masked_retrieval_transfer/1'
KEY = 'masked_transfer'
require = joint.require


def _guarded_clone(function, **overrides):
    """Same helper AST, isolated read namespace; no global monkeypatch."""
    namespace = vars(sys.modules[function.__module__]).copy()
    namespace.update(Path=GuardedReadPath, **overrides)
    tree = ast.parse(inspect.getsource(function))
    exec(compile(tree, inspect.getsourcefile(function) + ':masked_guarded', 'exec'), namespace)
    return namespace[function.__name__]


def _input_bindings(cfg):
    pins = {key: guarded_binding(Path(cfg[key]) / 'manifest.json') for key in joint.FEATURES}
    pins.update({key: guarded_binding(cfg[key]) for key in joint.TABLES})
    if cfg['joint']['resource_decision'] is not None:
        pins['resource_decision'] = guarded_binding(cfg['joint']['resource_decision'])
    return pins


def _joint_preflight(config, sealing=False):
    lease = _guarded_clone(joint._lease_completion, binding=guarded_binding,
                          read_json=guarded_json, digest=guarded_digest)
    preflight = _guarded_clone(joint.preflight, input_bindings=_input_bindings,
        read_json=guarded_json, digest=guarded_digest, _lease_completion=lease)
    return preflight(config, sealing=sealing)


def _validate_selection(out):
    selected = guarded_json(out / 'selection.json')
    for name, expected in selected['artifacts'].items():
        path = (out / name).resolve(strict=True)
        require(path.is_relative_to(out.resolve()), 'Selected artifact escaped run')
        require(guarded_digest(path) == expected, 'Selected artifact changed')
    require(guarded_digest(out / 'resolved.json') == selected['resolved_sha256'],
            'Selected source/config binding changed')
    return guarded_digest(out / 'selection.json')


def _native_digest(path, code_pins):
    path = Path(path).resolve(strict=True)
    if path.is_relative_to(joint.BASE.resolve()):
        return guarded_digest(path)
    # Only the two explicitly consumed native package modules may live outside
    # Phase2. Their preflight-bound expected SHA still uses the descriptor/inode
    # exclusion before reading; no data path gains an outside-Phase2 exemption.
    for name in ('onevector.models', 'onevector.evaluate'):
        module_path = Path(producer.importlib.import_module(name).__file__).resolve()
        if path == module_path:
            require(code_pins is not None and name in code_pins
                    and Path(code_pins[name]['file']).resolve() == path, 'Bound native code pin required')
            pin = {'path': str(path), 'sha256': code_pins[name]['sha256'], 'bytes': path.stat().st_size}
            producer.read_pin(pin)
            return pin['sha256']
    raise ValueError('Only declared native package code may be read outside Phase2')


def architecture(cfg):
    return {key: value for key, value in cfg['joint']['architecture'].items()
            if key not in {'arity', 'recursive', 'zero_init_output'}}


def signature(cfg):
    value = {'schema': SCHEMA, 'architecture': architecture(cfg), 'readout': cfg[KEY]['readout'],
             'dimension': cfg['joint']['dimension'], 'heads': 'independent_seed_plus_one_v1'}
    return torch.tensor(list(hashlib.sha256(joint.canonical(value)).digest()), dtype=torch.uint8)


class MaskedRetriever(nn.Module):
    def __init__(self, cfg, dimension, initial_state=None):
        super().__init__()
        require(dimension == cfg['joint']['dimension'], 'Native dimension differs')
        # Scope RNG independently: architecture draws cannot change head weights.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed((cfg['seed'] + 1) % (2 ** 32))
            self.query = joint.FP32Projection(dimension, cfg['head_hidden'])
            self.document = joint.FP32Projection(dimension, cfg['head_hidden'])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(cfg['seed'])
            self.composer = MaskedChunkModel(dimension, architecture(cfg),
                readout=cfg[KEY]['readout'], objective='root').composer
        if cfg[KEY]['selection'] is not None:
            require(initial_state is not None, 'Authenticated pretrained composer required')
            self.composer.load_state_dict(initial_state, strict=True)
        else:
            require(initial_state is None, 'Fresh control cannot inherit tensors')
        self.precision = cfg['joint']['precision']
        self.register_buffer('_joint_signature', joint._signature(cfg))
        self.register_buffer('_masked_signature', signature(cfg))

    def forward(self, leaves, counts, mask):
        require(not leaves.requires_grad and not counts.requires_grad, 'Cached path cannot adapt text encoder')
        with torch.autocast(leaves.device.type, dtype=torch.bfloat16,
                            enabled=self.training and self.precision == 'bf16'):
            root = self.composer(leaves, counts, mask)
        require(root.dtype == torch.float32, 'Readout normalization must remain FP32')
        return self.document(root)


def _selected_checkpoint(state):
    """Immutable inference selection, not another optimizer recovery generation."""
    return {'schema': 'phase2_masked_selected_inference/1',
            'recovery_state_included': False,
            **{key: state[key] for key in ('model', 'config', 'step', 'best', 'best_step')}}


def backend(resume_state=None, initial_state=None, initialization=None, *, code_pins=None):
    _, inherited = joint._backend(resume_state)
    changes = [(item['before'], item['after']) for item in inherited['exact_statement_changes']]
    changes.append(('initialization = None', 'initialization = masked_initialization'))
    changes.append(('from teacher_spans import select_document_ids',
                    'select_document_ids = masked_select_document_ids'))
    changes.append(("if json.loads((out / 'resolved.json').read_text()) != bindings:\n    raise ValueError('Native resume identity changed')",
                    "if guarded_json(out / 'resolved.json') != bindings:\n    raise ValueError('Native resume identity changed')"))
    changes.append(("save_checkpoint(generation / 'checkpoint.pt', checkpoint(step))",
                    "save_checkpoint(generation / 'checkpoint.pt', masked_selected_checkpoint(checkpoint(step)))"))
    patterns = {ast.dump(ast.parse(before).body[0], include_attributes=False): (index, after)
                for index, (before, after) in enumerate(changes)}
    counts = [0] * len(changes)
    tree = ast.parse(inspect.getsource(joint.native_train.run))

    class Adapter(ast.NodeTransformer):
        def visit(self, node):
            match = patterns.get(ast.dump(node, include_attributes=False))
            if match is not None:
                index, after = match
                counts[index] += 1
                return [ast.copy_location(item, node) for item in ast.parse(after).body]
            return super().visit(node)

    tree = ast.fix_missing_locations(Adapter().visit(tree))
    require(counts == [1] * len(changes), 'Native masked-transfer AST statements changed')
    namespace = vars(joint.native_train).copy()
    namespace.update(NativeRetriever=lambda cfg, dimension: MaskedRetriever(cfg, dimension, initial_state),
        joint_mask_sha=joint.mask_sha, joint_resume_state=resume_state, masked_initialization=initialization,
        FeatureStore=FeatureStore, Path=GuardedReadPath, digest=lambda path: _native_digest(path, code_pins),
        guarded_json=guarded_json, validate_selection=_validate_selection,
        masked_selected_checkpoint=_selected_checkpoint,
        attempted_work=lambda out: _guarded_clone(joint.native_train.attempted_work)(GuardedReadPath(out)),
        metadata=_guarded_clone(joint.native_train.metadata),
        read_queries=_guarded_clone(joint.native_train.read_queries),
        masked_select_document_ids=_guarded_clone(producer.importlib.import_module('teacher_spans').select_document_ids))
    exec(compile(tree, str(joint.native_train.__file__) + ':masked_transfer', 'exec'), namespace)
    return namespace['run'], {'inherited_joint_backend': inherited,
        'executed_ast_sha256': hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        'additional_statements': [{'before': before, 'after': after}
                                 for before, after in changes[len(inherited['exact_statement_changes']):]],
        'guarded_read_namespace': 'masked_io private snapshots; native package code uses preflight-bound expected SHA with descriptor exclusion',
        'guarded_preflight': 'isolated joint.preflight and lease helper with descriptor-guarded readers',
        'selected_storage': 'All selected model weights retained; optimizer/scheduler/all RNG remain in native latest/final recovery checkpoints, not duplicated into inference selections',
        'constructor': 'masked_retrieval_transfer.MaskedRetriever'}


def pretraining(selection, interface, operational):
    if selection is None:
        return None, None, None
    state, initialization = producer.load_composer_selection(selection, interface, operational=operational)
    out = Path(selection['path']).parent
    result_payload, result_pin = guarded_bytes(out / 'result.json')
    result = json.loads(result_payload)
    selected = json.loads(producer.read_pin(selection))
    require(result['schedule_completed'] is True and result['schema'] == producer.SCHEMA
            and result['step'] == selected['step'] and result['checkpoint'] == selected['checkpoint']
            and result['work'] == initialization['work'], 'Pretraining result/export mismatch')
    journal_payload, journal_pin = guarded_bytes(out / 'attempts.jsonl')
    attempts, incomplete = [], 0
    for line in journal_payload.splitlines():
        if line:
            try:
                attempts.append(json.loads(line))
            except json.JSONDecodeError:
                incomplete += 1
    starts = [row['attempt_id'] for row in attempts if row.get('event') == 'start']
    finishes = [row for row in attempts if row.get('event') == 'finish']
    finished = [row['attempt_id'] for row in finishes]
    require(len(starts) == len(set(starts)) and len(finished) == len(set(finished))
            and set(finished) <= set(starts), 'Ambiguous producer attempts')
    cost = {'result': result_pin, 'attempts': journal_pin,
        'finished_attempt_wall_seconds': sum(row['attempt_wall_seconds'] for row in finishes),
        'unclosed_attempt_ids': sorted(set(starts) - set(finished)), 'incomplete_log_records': incomplete,
        'work': result['work'], 'scope': 'Producer attempts exclude outer overhead; unclosed attempt costs unknown. Cache creation remains paid separately.'}
    return state, initialization, cost


def preflight(config, sealing=False):
    require(isinstance(config, dict) and KEY in config, 'Explicit masked-transfer declaration required')
    base = copy.deepcopy(config)
    transfer = base.pop(KEY)
    require(isinstance(transfer, dict) and set(transfer) == {'schema', 'readout', 'selection', 'pins', 'backend'}
            and transfer['schema'] == SCHEMA and transfer['readout'] in {'end', 'residual', 'pooled'}, 'Unknown transfer fields')
    require(base.get('run_id', '').startswith('joint_masktransfer_'), 'Fresh masked-transfer namespace required')
    paths = [base[key] for key in (*joint.FEATURES, *joint.TABLES)]
    if base['joint']['resource_decision'] is not None:
        paths.append(base['joint']['resource_decision'])
    _guard_paths([Path(path) for path in paths])
    cfg = _joint_preflight(base, sealing=sealing)
    arch = cfg['joint']['architecture']
    require(isinstance(arch, dict) and arch['recursive'] is False and arch['zero_init_output'] is False,
            'New readout uses flat composition and matched nonzero output initialization')
    train = FeatureStore(cfg['train_documents'])
    dev = FeatureStore(cfg['dev_documents'])
    interface = feature_interface(train)
    operational = cfg['joint']['role'] == 'operational'
    if transfer['selection'] is not None and operational:
        # Constructed producer interface is explicit, never native quality evidence.
        producer_interface = {'dimension': cfg['joint']['dimension'], 'fixture': True}
    else:
        producer_interface = interface
    require(feature_interface(dev) == interface, 'Train/dev native composer interfaces differ')
    state, initialization, cost = pretraining(transfer['selection'], producer_interface, operational)
    if initialization is not None:
        require(initialization['architecture'] == architecture(cfg) and initialization['readout'] == transfer['readout'],
                'Pretrained readout/architecture differs')
    _, executed_backend = backend()
    pins = {'consumer': joint.binding(MODULE), 'producer': joint.binding(producer.__file__),
        'model': joint.binding(producer.importlib.import_module('masked_chunk_model').__file__),
        'guarded_io': joint.binding(producer.importlib.import_module('masked_io').__file__),
        'interface': interface, 'initialization': initialization, 'pretraining_cost': cost}
    if sealing:
        require(transfer['pins'] is None and transfer['backend'] is None, 'Only unsealed new transfer may be sealed')
        transfer['pins'], transfer['backend'] = pins, executed_backend
    else:
        require(transfer['pins'] == pins and transfer['backend'] == executed_backend, 'Masked-transfer identity changed')
    cfg[KEY] = transfer
    return cfg, state, initialization


def seal(config, output):
    target = Path(output).resolve()
    require(target.is_relative_to((joint.BASE / 'local').resolve()) and not target.exists(), 'Fresh local sealed configuration required')
    cfg, _, _ = preflight(config, sealing=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x') as handle:
        json.dump(cfg, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return joint.binding(target)


def authenticate_checkpoint(state, cfg):
    joint._authenticate_checkpoint(state, cfg)
    require(KEY in state['config'] and torch.equal(state['model']['_masked_signature'].cpu(), signature(cfg)),
            'Masked-readout checkpoint signature differs')


def run(config, resume=False, stop_after=None):
    started = time.perf_counter()
    cfg, initial, initialization = preflight(config)
    if cfg['device'] == 'cpu':
        require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Hide CUDA for operational CPU execution')
    state, out = None, joint.BASE / 'local/runs' / cfg['run_id']
    if resume:
        require(guarded_json(out / 'resolved.json')['config'] == cfg, 'Transfer resume resolution differs')
        state = torch.load(io.BytesIO(guarded_bytes(out / 'latest.pt')[0]), weights_only=False, map_location='cpu')
        require(all(key in state for key in ('optimizer', 'scheduler', 'torch_rng', 'sampler')),
                'Recovery requires a full native recovery checkpoint, never an inference selection')
        authenticate_checkpoint(state, cfg)
    execute, _ = backend(state, initial, initialization, code_pins=cfg['joint']['pins']['implementations'])
    result = execute(cfg, resume=resume, stop_after=stop_after)
    if result is not None:
        save(out / f'masked_transfer_invocation_{time.time_ns()}.json', {'schema': SCHEMA,
            'config_sha256': hashlib.sha256(joint.canonical(cfg)).hexdigest(), 'resume': resume,
            'stop_after': stop_after, 'wall_seconds_including_preflight': time.perf_counter() - started,
            'result': guarded_binding(out / 'result.json'), 'pretraining_paid_separately': cfg[KEY]['pins']['pretraining_cost']})
    return result


def load_inference(run_directory, device='cpu'):
    out = Path(run_directory).resolve(strict=True)
    require(out.is_relative_to((joint.BASE / 'local/runs').resolve()), 'Wrong inference namespace')
    cfg, initial, _ = preflight(guarded_json(out / 'resolved.json')['config'])
    receipts = sorted(out.glob('masked_transfer_invocation_*.json'))
    require(bool(receipts), 'No committed masked-transfer result')
    receipt, result = guarded_json(receipts[-1]), guarded_json(out / 'result.json')
    require(receipt['schema'] == SCHEMA and receipt['config_sha256'] == hashlib.sha256(joint.canonical(cfg)).hexdigest()
            and receipt['result'] == guarded_binding(out / 'result.json')
            and result['resolved_sha256'] == guarded_digest(out / 'resolved.json'), 'Committed result differs')
    selection_sha = _validate_selection(out)
    selected = guarded_json(out / 'selection.json')
    require(result['selection_sha256'] == selection_sha and result['selected_step'] == selected['step'], 'Selected endpoint differs')
    names = [name for name in selected['artifacts'] if name.endswith('/checkpoint.pt')]
    require(len(names) == 1, 'Exactly one selected checkpoint required')
    path = (out / names[0]).resolve(strict=True)
    require(path.is_relative_to(out), 'Selected checkpoint escaped run')
    payload, selected_pin = guarded_bytes(path)
    require(selected_pin['sha256'] == selected['artifacts'][names[0]], 'Selected checkpoint changed after validation')
    state = torch.load(io.BytesIO(payload), weights_only=False, map_location='cpu')
    require(state.get('schema') == 'phase2_masked_selected_inference/1'
            and state.get('recovery_state_included') is False, 'Wrong selected inference format')
    authenticate_checkpoint(state, cfg)
    require(state['step'] == selected['step'], 'Selected checkpoint step differs')
    model = MaskedRetriever(cfg, cfg['joint']['dimension'], initial)
    model.load_state_dict(state['model'], strict=True)
    return model.eval().to(device), cfg, {'checkpoint': {'file': selected_pin['path'], 'sha256': selected_pin['sha256']}, 'step': state['step'],
        'coordinates': cfg['joint']['dimension'], 'coordinate_bytes_FP32': 4 * cfg['joint']['dimension'],
        'pretraining_paid_separately': cfg[KEY]['pins']['pretraining_cost']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prepare = sub.add_parser('seal')
    prepare.add_argument('--config-pin', required=True)
    prepare.add_argument('--output', required=True)
    train = sub.add_parser('train')
    train.add_argument('--config-pin', required=True)
    train.add_argument('--resume', action='store_true')
    train.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    config = json.loads(producer.read_pin(json.loads(args.config_pin)))
    result = seal(config, args.output) if args.command == 'seal' else run(config, args.resume, args.stop_after)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
