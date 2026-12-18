"""TRAIN-only paired decoder interventions for a completed masked-root endpoint.

This does not select checkpoints or establish retrieval quality. A lower loss
with correct roots than shuffled roots demonstrates conditional decoder use on
these recorded TRAIN spans, not generalization or a pooling win.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import masked_chunk_pretrain as producer
from masked_chunk_model import MaskedChunkModel, _unit_fp32, _visible_pool
from masked_io import guarded_bytes, guarded_json
from onevector.evaluate import collate

SCHEMA = 'phase2_masked_root_use_diagnostic/1'
AREA = producer.AREA / 'root_use_diagnostic_v1'


def require(value, message):
    if not value:
        raise ValueError(message)


def decode(model, roots, length):
    positions = model.composer._positions(length, roots)[None].expand(len(roots), -1, -1)
    inputs = torch.cat((roots[:, None].expand(-1, length, -1), positions), dim=-1)
    return _unit_fp32(model.decoder(inputs.to(dtype=model.decoder[0].weight.dtype)))


def root_geometry(roots):
    values = roots.detach().float()
    centered = values - values.mean(0)
    energy = torch.linalg.svdvals(centered).square()
    participation = float(energy.sum().square() / energy.square().sum()) if bool(energy.square().sum() > 0) else 0.
    return {'sample_count': len(values), 'mean_vector_norm': float(values.mean(0).norm()),
            'mean_coordinate_standard_deviation': float(values.std(0, unbiased=False).mean()),
            'centered_covariance_participation_ratio': participation,
            'maximum_sample_centered_rank': len(values) - 1,
            'scope': 'Small paired TRAIN sample, not full-corpus rank or representation capacity.'}


def run(declaration_pin):
    started = time.perf_counter()
    declaration = json.loads(producer.read_pin(declaration_pin))
    require(declaration.get('schema') == SCHEMA and set(declaration) == {
        'schema', 'selection', 'output', 'seed', 'batch_size', 'cells', 'threads',
        'maximum_output_bytes', 'other_committed_bytes', 'scope'}, 'Unknown diagnostic declaration')
    require(declaration['scope'] == 'TRAIN_only_paired_root_use_no_checkpoint_selection', 'Wrong diagnostic scope')
    require(isinstance(declaration['cells'], list) and 0 < len(declaration['cells']) <= 8,
            'Declare one to eight source/length diagnostic cells')
    require(type(declaration['seed']) is int and 0 <= declaration['seed'] < 2 ** 32
            and type(declaration['batch_size']) is int and 2 <= declaration['batch_size'] <= 16
            and type(declaration['threads']) is int and 1 <= declaration['threads'] <= 2,
            'Bounded deterministic CPU diagnostic required')
    require(type(declaration['maximum_output_bytes']) is int and 0 < declaration['maximum_output_bytes'] <= 32 << 20
            and type(declaration['other_committed_bytes']) is int and declaration['other_committed_bytes'] >= 0,
            'Explicit output/storage budget required')
    output = Path(declaration['output']).resolve()
    require(output.is_relative_to(AREA.resolve()) and output != AREA.resolve() and not output.exists(), 'Fresh diagnostic namespace required')
    import os
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Run the diagnostic in a CUDA-hidden CPU process')
    torch.set_num_threads(declaration['threads'])
    selected = json.loads(producer.read_pin(declaration['selection']))
    out = Path(declaration['selection']['path']).parent.resolve()
    require(out.is_relative_to((producer.AREA / 'runs').resolve()) and Path(declaration['selection']['path']).name == 'selection.json',
            'Wrong producer endpoint namespace')
    resolved_payload, resolved_pin = guarded_bytes(out / 'resolved.json')
    resolved = json.loads(resolved_payload)
    cfg = producer.resolve_config(resolved['config'])
    require(selected['schema'] == producer.SCHEMA and selected['schedule_completed'] is True
            and selected['scientific_native'] is True and selected['step'] == cfg['steps']
            and selected['resolved_sha256'] == resolved_pin['sha256']
            and cfg['mode'] == 'admitted_native' and cfg['objective'] == 'root', 'Only a completed scientific root-objective endpoint is diagnostic input')
    require(resolved['implementations'] == producer.implementations(), 'Producer source identity changed')
    rows, population, interface = producer.load_source(cfg)
    require(population == resolved['population'] and interface == resolved['interface'], 'TRAIN population/interface changed')
    state, exported, _ = producer.load_checkpoint(out, selected['checkpoint'], selected['resolved_sha256'])
    require(state['step'] == exported['step'] == selected['step'], 'Selected optimizer boundary differs')
    with torch.random.fork_rng(devices=[]):
        model = MaskedChunkModel(cfg['dimension'], cfg['architecture'], readout=cfg['readout'],
            objective='root', decoder_hidden=cfg['decoder_hidden']).eval()
    model.load_state_dict(state['model'], strict=True)
    del state, exported
    budget_cfg = {'max_output_bytes': declaration['maximum_output_bytes'],
                  'other_committed_bytes': declaration['other_committed_bytes']}
    producer.resource_guard(output, budget_cfg, declaration['maximum_output_bytes'])
    output.mkdir(exist_ok=False)
    cells, work = [], {'root_forward_document_presentations': 0, 'root_forward_chunk_presentations': 0,
                       'decoder_condition_chunk_predictions': 0, 'new_native_encoder_forwards': 0}
    known_sources = set(population['sources'])
    for index, cell in enumerate(declaration['cells']):
        require(isinstance(cell, dict) and set(cell) == {'source', 'span_leaves'}
                and cell['source'] in known_sources and type(cell['span_leaves']) is int and cell['span_leaves'] >= 2,
                'Each diagnostic cell needs one admitted source/natural length')
        length, count = cell['span_leaves'], declaration['batch_size']
        sampling_cfg = {**cfg, 'seed': (declaration['seed'] + index) % (2 ** 32),
            'batch_size': 2 * count, 'curriculum': [{'until_step': 1, 'span_leaves': length}]}
        sampler = producer.MaskSampler([row for row in rows if row['source'] == cell['source']], sampling_cfg)
        tensors, masked, spans = sampler.batch(1)
        require(len({span['group'] for span in spans}) == 2 * count, 'Anchors/donors must be different TRAIN families')
        leaves, counts, valid = collate(tensors, 'cpu')
        with torch.inference_mode():
            actual = model(leaves, counts, valid, masked)
            roots = actual['root'][:count]
            targets = actual['targets'][:count]
            anchor_mask = masked[:count]
            visible = valid[:count] & ~anchor_mask
            pool = _unit_fp32(_visible_pool(leaves[:count], counts[:count], visible))
            indices = torch.arange(length).expand(count, -1).masked_fill(~visible, -1).max(1).values
            last = _unit_fp32(leaves[:count].gather(1, indices[:, None, None].expand(-1, 1, cfg['dimension']))[:, 0])
            conditions = {'correct': roots, 'zero': torch.zeros_like(roots),
                'shuffled': roots.roll(1, 0), 'unrelated': actual['root'][count:], 'pooled': pool, 'last': last}
            per_condition = {}
            for name, values in conditions.items():
                predictions = decode(model, values, length)
                if name == 'correct':
                    torch.testing.assert_close(predictions, actual['predictions'][:count], atol=5e-6, rtol=5e-6)
                distances = 1 - (predictions * targets).sum(-1)
                per_anchor = (distances * anchor_mask).sum(1) / anchor_mask.sum(1)
                require(bool(torch.isfinite(per_anchor).all()), 'Nonfinite diagnostic loss')
                per_condition[name] = per_anchor.tolist()
            paired = {name: (np.asarray(values) - np.asarray(per_condition['correct'])).tolist()
                      for name, values in per_condition.items() if name != 'correct'}
        row = {'source': cell['source'], 'span_leaves': length, 'anchors': spans[:count],
            'unrelated_donors': spans[count:], 'conditions_mean_cosine_distance': {
                name: float(np.mean(values)) for name, values in per_condition.items()},
            'per_anchor_cosine_distance': per_condition,
            'paired_other_minus_correct_distance': paired, 'root_geometry': root_geometry(roots),
            'precision': 'FP32 CPU inference, distinct from BF16 training curves',
            'interpretation': 'Positive other-minus-correct indicates decoder benefit from correct root on these TRAIN spans only. Same trained decoder, not equally trained objective controls.'}
        cells.append(row)
        work['root_forward_document_presentations'] += 2 * count
        work['root_forward_chunk_presentations'] += 2 * count * length
        # The forward decodes all anchor/donor positions; interventions add six
        # anchor decodes. Count physical decoder positions, not only loss terms.
        work['decoder_condition_chunk_predictions'] += (2 + len(conditions)) * count * length
        payload = producer.canonical(row) + b'\n'
        producer.resource_guard(output, budget_cfg, len(payload))
        with (output / f'cell_{index:03d}.json').open('xb') as handle:
            handle.write(payload)
    result = {'schema': SCHEMA, 'status': 'complete_TRAIN_only_paired_diagnostic',
        'declaration': declaration_pin, 'selection': declaration['selection'], 'resolved': resolved_pin,
        'producer_implementations': producer.implementations(), 'diagnostic': producer.file_pin(Path(__file__)),
        'work': work, 'cells': [producer.file_pin(output / f'cell_{index:03d}.json') for index in range(len(cells))],
        'wall_seconds_before_result': time.perf_counter() - started,
        'checkpoint_selection_changed_or_retrieval_outcomes_opened': False,
        'decoder_forward_equivalence_FP32_tolerance': {'atol': 5e-6, 'rtol': 5e-6},
        'limits': ['TRAIN-only decoder interventions, no held-out utility/uncertainty or pooling-superiority claim.',
                   'Correct/shuffled/unrelated controls preserve learned root norm/distribution; zero is deliberately a null intervention.',
                   'Pooling/last use the same trained decoder but are not separately pretrained controls.',
                   'Sample geometry does not establish full-corpus rank, information capacity or causality for retrieval.']}
    payload = producer.canonical(result) + b'\n'
    producer.resource_guard(output, budget_cfg, len(payload))
    with (output / 'result.json').open('xb') as handle:
        handle.write(payload)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration-pin', required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.declaration_pin)), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
