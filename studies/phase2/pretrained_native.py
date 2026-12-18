"""Full-native DEV evaluation of authenticated completed predictive checkpoints.

Root and predictive-head exports are separately named controls. Neither export
uses the search query during document indexing, adapts query geometry, or trains
anything. This is not a new claim about prediction-head export as an architecture.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from encoding import digest, save_json
from native import FeatureStore, read_queries
from pretrain import Pretrainer, authenticate_composer_selection, composer_interface
from train_native import NativeRetriever, evaluate, metadata


class UnitHead(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, root):
        return F.normalize(self.head(root), dim=-1)


@torch.inference_mode()
def run(pretraining_directories, native_run, output):
    started = time.perf_counter()
    output, native_run = Path(output), Path(native_run)
    if output.exists():
        raise FileExistsError('Pretrained development evaluations never overwrite evidence')
    torch.set_num_threads(4)
    native_binding = json.loads((native_run / 'resolved.json').read_text())
    cfg = native_binding['config']
    if digest(Path(importlib.import_module('train_native').__file__)) != native_binding['source_sha256']:
        raise ValueError('Reference native implementation changed')
    for module, expected in native_binding['consumed_sources'].items():
        if digest(Path(importlib.import_module(module).__file__)) != expected:
            raise ValueError(f'Reference dependency changed: {module}')
    # Validate the complete explicit DEV role before opening any feature payload.
    if digest(Path(cfg['dev_queries'])) != native_binding['query_tables']['dev_queries']:
        raise ValueError('Reference native DEV query table changed')
    queries = read_queries(cfg['dev_queries'], cfg['dev_sources'], 'dev')
    stores = {}
    for key in ['train_documents', 'dev_documents', 'dev_query_features']:
        if digest(Path(cfg[key]) / 'manifest.json') != native_binding['feature_manifests'][key]:
            raise ValueError(f'Reference feature manifest changed: {key}')
        stores[key] = FeatureStore(cfg[key])
    documents, query_features = stores['dev_documents'], stores['dev_query_features']
    if query_features.manifest['identity']['input_sha256'] != native_binding['query_tables']['dev_queries']:
        raise ValueError('Native query features do not match the full DEV table')
    catalog = metadata(cfg.get('dev_metadata'), documents)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for directory in map(Path, pretraining_directories):
        resolved = json.loads((directory / 'resolved.json').read_text())
        pre_cfg = resolved['config']
        state, provenance = authenticate_composer_selection(directory / 'selection.json',
            composer_interface(stores['train_documents'], pre_cfg), pre_cfg['population_reservation'])
        publication = json.loads(Path(provenance['manifest_file']).read_text())
        checkpoint_path = directory / publication['checkpoint_generation']['generation'] / 'checkpoint.pt'
        if digest(checkpoint_path) != provenance['checkpoint_sha256']:
            raise ValueError('Authenticated predictive-head checkpoint changed')
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location='cpu')
        pretrained = Pretrainer(pre_cfg, documents.manifest['dimension']).eval()
        pretrained.load_state_dict(checkpoint['model'], strict=True)
        pretrained.composer.load_state_dict(state, strict=True)
        evaluation_cfg = cfg | {key: pre_cfg[key] for key in ['kind', 'recursive', 'hidden', 'arity']} | {
            'query_projection': False, 'document_projection': False, 'device': 'cpu', 'eval_microbatch': 64}
        model = NativeRetriever(evaluation_cfg, documents.manifest['dimension']).eval()
        model.composer = pretrained.composer
        for export in ['root', 'prediction_head']:
            model.document = nn.Identity() if export == 'root' else UnitHead(pretrained.head)
            summary, archive = evaluate(model, documents, queries, query_features, catalog, evaluation_cfg)
            destination = output / f'{pre_cfg["run_id"]}_{export}'
            destination.mkdir(exist_ok=False)
            save_json(destination / 'metrics.json', summary)
            np.savez_compressed(destination / 'predictions.npz', **archive)
            entry = {'run_id': pre_cfg['run_id'], 'export': export, 'pretrained_step': checkpoint['step'],
                     'pretraining': provenance, 'query_interface': 'unchanged frozen native query embeddings',
                     'query_macro': summary['query_macro'], 'indexing_seconds': summary['indexing_seconds'],
                     'search_seconds': summary['search_seconds'], 'metric_seconds': summary['metric_seconds'],
                     'artifacts': [{'path': str(path), 'sha256': digest(path)} for path in sorted(destination.iterdir())]}
            save_json(destination / 'manifest.json', entry)
            results.append(entry)
            print(json.dumps({'run_id': pre_cfg['run_id'], 'export': export, 'query_macro': summary['query_macro']}), flush=True)
    result = {'schema': 1, 'stage': 'exploratory_pre_finetuning_native_development',
              'implementation_sha256': digest(Path(__file__)),
              'native_reference': {'path': str(native_run / 'resolved.json'), 'sha256': digest(native_run / 'resolved.json')},
              'queries': len(queries), 'candidates': len(documents.rows), 'device': 'cpu', 'threads': 4,
              'conditions': results, 'actual_seconds': time.perf_counter() - started,
              'limits': ['No final query table or outcome was accessed.',
                         'Predictive-head export is an existing baseline control, not an unexplored rescue.',
                         'CPU floating-point rankings need not be bitwise identical to GPU evaluation.',
                         'This measures native-space utility before retrieval finetuning, not TOTAL-cost-matched downstream benefit.',
                         'Concurrent GPU training exists; CPU times are not isolated throughput or GPU equivalents.']}
    save_json(output / 'manifest.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pretraining', nargs='+', required=True)
    parser.add_argument('--native-run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.pretraining, args.native_run, args.output), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
