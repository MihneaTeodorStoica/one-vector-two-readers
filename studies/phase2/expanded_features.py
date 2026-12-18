"""Prepare missing-only encodes and assemble a new admitted frozen-feature axis.

Unchanged old text never needs another encoder forward merely because its content
family changed. Native shards are repacked with the new IDs/groups and explicit
parent identities; original caches and producers remain immutable.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch

from confirmation_family import file_pin, read_pinned_bytes
from encoding import SPECS, digest
from long_supply_candidates import _forbidden_paths
from retrieval_supply_admission import canonical, require

BASE = Path(__file__).resolve().parent
AREA = BASE / 'local/data_growth/expanded_features'
SCHEMA = 'phase2_expanded_frozen_features/1'
FLOOR = 39752942592


def read_pin(pin):
    return read_pinned_bytes(pin, forbidden_paths=_forbidden_paths())


def write_new(path, value):
    data = (canonical(value) + '\n').encode()
    with Path(path).open('xb') as handle:
        handle.write(data)
    return file_pin(path)


def load_cache(pin):
    manifest = json.loads(read_pin(pin))
    directory = Path(pin['path']).parent
    require(manifest.get('complete') is True and manifest['identity']['limit'] == 0,
            'Reuse requires a complete unlimited native cache')
    require(manifest['identity']['code_sha256'] == digest(BASE / 'encoding.py'),
            'Reuse requires the same unchanged native encoder implementation')
    forbidden = _forbidden_paths()
    by_id = {}
    for shard in manifest['shards']:
        path = directory / shard['file']
        require(path.resolve(strict=True).is_relative_to(directory.resolve()), 'Shard escapes source cache')
        data = read_pinned_bytes({'path': str(path), 'sha256': shard['sha256'], 'bytes': path.stat().st_size},
                                 forbidden_paths=forbidden)
        value = torch.load(io.BytesIO(data), weights_only=False, map_location='cpu')
        require(value['identity'] == manifest['identity'] and len(value['records']) == shard['records'],
                'Feature shard identity or population differs')
        for metadata in value['records']:
            identifier, start, length = metadata['id'], metadata['offset'], metadata['leaves']
            require(identifier not in by_id, 'Repeated cached feature identity')
            by_id[identifier] = dict(metadata, leaves=value['vectors'][start:start + length],
                                     counts=torch.tensor(metadata['counts'], dtype=torch.float32))
    require(len(by_id) == sum(s['records'] for s in manifest['shards']), 'Incomplete cached feature axis')
    return SimpleNamespace(manifest=manifest, by_id=by_id)


def capacity(config):
    maximum, committed = config['maximum_output_bytes'], config['other_committed_bytes']
    require(type(maximum) is int and 0 < maximum <= 8 * (1 << 30), 'Explicit cache output cap at most8GiB required')
    require(type(committed) is int and committed >= 0, 'Nonnegative outstanding storage commitments required')
    require(shutil.disk_usage(BASE).free >= FLOOR + maximum + committed, 'Protected storage reserve would be consumed')
    return maximum


def prepare(config):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Preparation runs CPU-only with CUDA hidden')
    require(config['schema'] == SCHEMA, 'Unknown frozen expansion schema')
    maximum = capacity(config)
    output = Path(config['output']).resolve()
    require(output.is_relative_to(AREA.resolve()) and not output.exists(), 'Fresh feature preparation namespace required')
    reservation = json.loads(read_pin(config['population_reservation']))
    require(reservation['status'] == 'admitted_for_declared_training_only'
            and config['input']['sha256'] in reservation['permitted_training_input_sha256'],
            'Only independently admitted complete TRAIN input may be prepared')
    source = load_cache(config['reuse_manifest'])
    identity = source.manifest['identity']
    require(identity['role'] == config['role'] and config['role'] in ('document', 'query'), 'Native feature role differs')
    require(identity['encoder'] == asdict(SPECS[config['encoder']]), 'Pretrained encoder interface differs')
    rows = [json.loads(line) for line in read_pin(config['input']).splitlines()]
    require(rows and len({r['id'] for r in rows}) == len(rows), 'Empty or repeated input axis')
    metadata, missing, reused = [], [], 0
    for row in rows:
        require(row['split'] == 'train' and row['eligible'] is True and row['fit_admission'] is True,
                'Unadmitted text reached feature preparation')
        require(row['source'] in reservation['permitted_training_sources'], 'Source outside admitted fitting axis')
        text_sha = hashlib.sha256(row['text'].encode()).hexdigest()
        old = source.by_id.get(row['id'])
        if old is not None:
            require(old['text_sha256'] == text_sha, 'An existing feature ID changed its source text')
            reused += 1
        else:
            missing.append(row)
        metadata.append({'id': row['id'], 'group': row.get('group', row['id']),
                         'source': row['source'], 'split': row['split'], 'text_sha256': text_sha,
                         'origin': 'reused' if old is not None else 'missing'})
    require(missing, 'No missing text; this preparation is for an actual information expansion')
    output.mkdir(parents=True, exist_ok=False)
    missing_path = output / ('missing.train.documents.jsonl' if config['role'] == 'document' else 'missing.train.queries.jsonl')
    used = 0
    with missing_path.open('xb') as handle:
        for row in missing:
            data = (canonical(row) + '\n').encode()
            require(used + len(data) + (16 << 20) <= maximum, 'Missing-only table exceeds preparation allowance')
            handle.write(data)
            used += len(data)
    plan = {'schema': SCHEMA, 'status': 'prepared_missing_only_not_encoded', 'config': config,
            'implementation': file_pin(Path(__file__)), 'native_identity': identity,
            'reuse_manifest': config['reuse_manifest'], 'missing_input': file_pin(missing_path),
            'input_axis': metadata, 'reused_records': reused, 'missing_records': len(missing),
            'permitted_encoding_input_sha256': [digest(missing_path)],
            'encoder_forwards_executed': False, 'old_caches_modified': False}
    data = (canonical(plan) + '\n').encode()
    require(used + len(data) <= maximum, 'Preparation metadata exceeds allowance')
    return write_new(output / 'plan.json', plan)


def merge(plan_pin, missing_manifest_pin, output, maximum_output_bytes, other_committed_bytes):
    started = time.perf_counter()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Assembly runs CPU-only with CUDA hidden')
    maximum = capacity({'maximum_output_bytes': maximum_output_bytes, 'other_committed_bytes': other_committed_bytes})
    plan = json.loads(read_pin(plan_pin))
    require(plan['schema'] == SCHEMA and plan['status'] == 'prepared_missing_only_not_encoded'
            and plan['implementation'] == file_pin(Path(__file__)), 'Feature preparation source changed')
    # Authenticate admission and exact complete input again, not only the missing subset.
    reservation = json.loads(read_pin(plan['config']['population_reservation']))
    require(plan['config']['input']['sha256'] in reservation['permitted_training_input_sha256'], 'Fitting admission changed')
    read_pin(plan['config']['input'])
    read_pin(plan['missing_input'])
    old, new = load_cache(plan['reuse_manifest']), load_cache(missing_manifest_pin)
    require(old.manifest['identity'] == plan['native_identity'], 'Reuse encoder identity changed')
    require(new.manifest['identity']['input_sha256'] == plan['missing_input']['sha256'], 'Missing cache encodes another input')
    mutable = {'input_sha256', 'shard_documents', 'batch_size', 'derivation'}
    require({k: v for k, v in old.manifest['identity'].items() if k not in mutable} ==
            {k: v for k, v in new.manifest['identity'].items() if k not in mutable}, 'Native encoding semantics differ')
    for key in ('dimension', 'leaf_content_tokens', 'model_commit', 'torch_version'):
        require(old.manifest[key] == new.manifest[key], 'Native cache implementation/runtime differs: ' + key)
    missing_ids = {r['id'] for r in plan['input_axis'] if r['origin'] == 'missing'}
    require(set(new.by_id) == missing_ids, 'Missing cache is not the exact missing-only axis')
    output = Path(output).resolve()
    require(output.is_relative_to(AREA.resolve()) and not output.exists(), 'Fresh assembled feature namespace required')
    identity = dict(old.manifest['identity'], input_sha256=plan['config']['input']['sha256'],
                    shard_documents=32,
                    derivation={'schema': SCHEMA, 'plan': plan_pin, 'implementation': file_pin(Path(__file__)),
                                'source_manifests': [plan['reuse_manifest'], missing_manifest_pin],
                                'encoder_execution': 'only missing records; retained rows copied bit-exactly'})
    manifest = {key: old.manifest[key] for key in ('dimension', 'leaf_content_tokens', 'model_commit', 'torch_version')}
    manifest.update(identity=identity, shards=[], segments=[], complete=False)
    manifest['source_cache_costs'] = []
    for origin, source, source_pin in (('reused', old, plan['reuse_manifest']), ('missing', new, missing_manifest_pin)):
        manifest['segments'].extend(dict(segment, source_manifest=segment.get('source_manifest', source_pin),
                                        source_segment_index=segment.get('source_segment_index', index))
                                    for index, segment in enumerate(source.manifest.get('segments', [])))
        manifest['source_cache_costs'].append({
            'origin': origin, 'manifest': source_pin,
            'recorded_creation_seconds': sum(s.get('seconds', 0.) for s in source.manifest.get('segments', [])),
            'recorded_shard_seconds': sum(s.get('seconds', 0.) for s in source.manifest['shards']),
            'scope': 'Whole parent production, including excluded rows; shared work counted once, not apportioned to retained vectors'})
    output.mkdir(parents=True, exist_ok=False)
    used = 0
    for start in range(0, len(plan['input_axis']), 32):
        shard_started = time.perf_counter()
        records, blocks, offset = [], [], 0
        for row in plan['input_axis'][start:start + 32]:
            source = old if row['origin'] == 'reused' else new
            original = source.by_id[row['id']]
            require(original['text_sha256'] == row['text_sha256'], 'Prepared source-text identity differs')
            vectors = original['leaves']
            counts = original['counts'].tolist()
            require(vectors.dtype == torch.float32 and vectors.shape[1] == manifest['dimension'], 'Native vector storage differs')
            record = {k: v for k, v in original.items() if k not in ('leaves', 'counts', 'offset')}
            record.update({k: row[k] for k in ('id', 'group', 'source', 'split', 'text_sha256')})
            record.update(offset=offset, leaves=len(vectors), counts=[int(v) for v in counts])
            records.append(record)
            blocks.append(vectors)
            offset += len(vectors)
        vectors = torch.cat(blocks)
        require(used + vectors.numel() * vectors.element_size() + (16 << 20) <= maximum,
                'Assembled features exceed reserved capacity')
        name = f'{len(manifest["shards"]):06d}.pt'
        path = output / name
        with path.open('xb') as handle:
            torch.save({'identity': identity, 'records': records, 'vectors': vectors}, handle)
        used += path.stat().st_size
        require(used + (1 << 20) <= maximum, 'Actual feature shard exceeds reserved capacity')
        manifest['shards'].append({'file': name, 'sha256': digest(path), 'records': len(records),
            'vectors': len(vectors), 'source_tokens': sum(r['tokens'] for r in records),
            'encoded_tokens': sum(r['encoded_tokens'] for r in records),
            'seconds': time.perf_counter() - shard_started,
            'seconds_scope': 'CPU repacking only; parent native shard costs are in source_cache_costs'})
    manifest['complete'] = True
    manifest['segments'].append({'seconds': time.perf_counter() - started,
        'cost_kind': 'CPU assembly including authentication/loading/repacking; no native encoder forwards',
        'reused_records': plan['reused_records'], 'newly_encoded_records': plan['missing_records'],
        'encoder_forwards_executed_by_assembler': False, 'bytes_written_before_manifest': used})
    require(used + len((canonical(manifest) + '\n').encode()) <= maximum, 'Final manifest exceeds allowance')
    return write_new(output / 'manifest.json', manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--config-pin', required=True, help='JSON path/SHA256/bytes pin')
    combine = sub.add_parser('merge')
    combine.add_argument('--declaration-pin', required=True, help='JSON path/SHA256/bytes pin')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == 'prepare':
        result = prepare(json.loads(read_pin(json.loads(args.config_pin))))
    else:
        declaration = json.loads(read_pin(json.loads(args.declaration_pin)))
        result = merge(**declaration)
    print(canonical(result), flush=True)


if __name__ == '__main__':
    main()
