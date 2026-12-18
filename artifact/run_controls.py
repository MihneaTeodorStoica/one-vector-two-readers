"""Run the target assignment and retrieval controls on the same small collection.

python -IB artifact/run_controls.py --example
python -IB artifact/run_controls.py --features collection.npz --screen screen.npz --target-source articles

See docs/inputs.md. The optional --weights DIR uses the four supplied predictors
and a fresh composer instead of the scaled CPU fits. No retrieval training or
model selection. This is a new experiment, never a replay of the study.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import assignment_summary
import catalog_assignment as catalog
import end_pair
import evaluate_prediction as inputs
import mechanism_readers as readers
import run_pair
from target_assignment import windows

SEED = 17
SCHEDULE = (16,) * 6 + (64,) * 2


def example():
    """One query per synthetic document. Content keys hash vectors, not real text."""
    rng = np.random.default_rng(815)
    topics = run_pair.directions(rng.normal(size=(8, 24)))
    arrays, meta = {}, {}
    for split, n in [('train', 24), ('dev', 48)]:
        lengths = np.resize([3, 10, 16, 32, 64, 77], n)
        offsets = np.r_[0, lengths.cumsum()]
        ids = np.array([f'{split}-d{i}' for i in range(n)])
        # A local signal in one randomly located leaf superimposed on a topic
        # shared with distractors. No DEV vector is copied from TRAIN.
        theme = topics[np.arange(n) % len(topics)]
        signal = theme + rng.normal(0, .28, theme.shape)
        leaves = np.repeat(theme, lengths, axis=0) + rng.normal(0, .22, (offsets[-1], 24))
        leaves[offsets[:-1] + rng.integers(lengths)] = signal
        leaves = run_pair.directions(leaves).astype('f4')
        targets = rng.permutation(n)
        queries = run_pair.directions(signal[targets] + rng.normal(0, .12, theme.shape)).astype('f4')
        fields = dict(leaves=leaves, counts=rng.integers(50, 511, len(leaves)), offsets=offsets,
                      document_ids=ids, query_ids=np.array([f'{split}-q{i}' for i in range(n)]),
                      queries=queries, targets=targets)
        arrays.update({split + '_' + k: v for k, v in fields.items()})
        hashes = [hashlib.sha256(leaves[a:b].data).hexdigest()
                  for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
        meta.update({split + '_id': ids, split + '_group': ids, split + '_text_sha256': np.array(hashes)})
    # Synthetic collection strata only; not claims of actual domain transfer.
    meta['sources'] = np.where(arrays['train_targets'] < 12, 'first', 'second')
    return arrays, meta, 'first'


def _eligible(train, dev, meta, target):
    for key, block in (('train_id', train), ('dev_id', dev)):
        if not np.array_equal(block['ids'], meta[key]):
            raise ValueError('screen and feature document order differ')
    lengths = np.array([len(row['leaves']) for row in dev['rows']])
    selected, screen = catalog.sample(meta, lengths)
    if any(screen['nonexclusive']['train_' + key] for key in catalog.KEYS):
        raise ValueError('remove cross-split document, family and content matches before fitting')
    sources = meta['sources']
    if (sources.shape != (len(train['queries']),) or sources.dtype.kind != 'U'
            or any(not s.strip() or s.strip() != s for s in sources)):
        raise ValueError('supply source labels in training query order')
    labels, counts = np.unique(sources, return_counts=True)
    if target not in labels or len(labels) < 2 or counts.min() < 2:
        raise ValueError('need target and other sources with at least two queries each')
    return selected, screen


def _schedule(rows):
    """Draw one eligible TRAIN document and four windows per update, once for all models."""
    rng = np.random.default_rng(SEED)
    lengths = np.array([len(row['leaves']) for row in rows])
    if lengths.max() < max(SCHEDULE):
        raise ValueError('scaled training needs at least one 64-leaf TRAIN document')
    steps = []
    for width in SCHEDULE:
        index = int(rng.choice(np.flatnonzero(lengths >= width)))
        positions, mask = windows(int(lengths[index]), width, rng)
        steps.append((index, positions, mask))
    return steps


def fit(rows, dim):
    """Match every decoder's initial tensors, sampled spans and target masks."""
    schedule = _schedule(rows)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(SEED)
        end = inputs.MaskedChunkModel(dim, end_pair._ARCH, readout='end', objective='root',
                                      decoder_hidden=end_pair._WIDTH).float()
        fresh = deepcopy(end.composer)
        models = {'end': end}
        for name, readout, objective in [('residual', 'residual', 'root'), ('positions', 'end', 'positions')]:
            model = inputs.MaskedChunkModel(dim, end_pair._ARCH, readout=readout, objective=objective,
                                            decoder_hidden=end_pair._WIDTH).float()
            model.load_state_dict(end.state_dict(), strict=True)
            models[name] = model
        last = inputs.LastVisibleDecoder(dim, end_pair._ARCH['hidden'], end_pair._WIDTH).float()
        last.decoder.load_state_dict(end.decoder.state_dict(), strict=True)
        models['trained_last'] = last
        if (not all(end_pair._same_weights(end.decoder, model.decoder) for model in models.values())
                or not all(end_pair._same_weights(end, models[k]) for k in ('residual', 'positions'))):
            raise RuntimeError('unmatched initialization')
        losses = {}
        for key, model in models.items():
            stream = iter(schedule)

            def objective():
                i, indices, mask = next(stream)
                row = rows[i]
                batch = row['leaves'][indices], row['counts'][indices], torch.ones_like(mask)
                return end_pair._masked_loss(model, batch, mask)

            losses[key] = end_pair._train((model,), len(schedule), objective)
            model.eval().requires_grad_(False)
            if key != 'trained_last' and end_pair._same_weights(fresh, model.composer):
                raise RuntimeError('composer unchanged by training')
    details = dict(kind='scaled CPU fits', seed=SEED, widths=list(SCHEDULE), windows_per_update=catalog.REPEATS,
                   hidden_presentations_per_fit=sum(int(mask.sum()) for _, _, mask in schedule),
                   common_initial_decoder=True, common_initial_composer=True, common_windows=True,
                   training_loss=losses, optimizer=dict(name='AdamW', **end_pair._ADAMW, clip=end_pair._CLIP))
    return models, fresh.eval().requires_grad_(False), details


def _frozen(directory, dim):
    width, arch, hidden = inputs._configuration(directory / 'model.json')
    if dim != width:
        raise ValueError('predictor dimension differs from features')
    models = catalog.predictors(directory, dim, arch, hidden)
    fresh = deepcopy(models['end'].composer)
    inputs._load(fresh, directory / 'fresh.npz')
    return models, fresh, {'kind': 'supplied weights; training and initialization not audited'}


@torch.inference_mode()
def _readout(train, dev, sources, target, models, fresh, draws):
    # Use the same array-only evaluator as the report. The temporary view
    # contains private vectors, never document text or model checkpoints.
    dim = train['queries'].shape[1]
    roots = {'weighted': run_pair.build_model('weighted', dim=dim).eval(), 'fresh': fresh,
             **{k: models[k].composer for k in ('end', 'residual', 'positions')}}
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        np.savez(d / 'axes.npz', train_document_ids=train['ids'], document_ids=dev['ids'],
                 query_ids=dev['qids'], queries=dev['queries'].numpy(), targets=dev['targets'].numpy(),
                 train_queries=train['queries'].numpy(), sources=sources,
                 positive_indices=train['targets'].numpy(), positive_offsets=np.arange(len(sources) + 1))
        for name, model in roots.items():
            for split, data in [('train', train), ('dev', dev)]:
                vectors = run_pair.document_vectors(model, data['rows'], 'cpu', batch_size=8)
                np.save(d / f'{split}-{name}.npy', vectors.numpy(), allow_pickle=False)
        return readers.evaluate(d, target, draws=draws)


def experiment(arrays, meta, target, *, weights=None, draws=50_000):
    train, dev = run_pair.collection(arrays)
    selected, screen = _eligible(train, dev, meta, target)
    dim = train['queries'].shape[1]
    models, fresh, details = (fit(train['rows'], dim) if weights is None else _frozen(weights, dim))

    def document(i):
        row = dev['rows'][i]
        return row['leaves'], row['counts']

    costs, exposure = catalog.measure(models, selected, document)
    return dict(schema='small_control_comparison/1', scope='new CPU illustration, not study evidence',
                training=details, target_source=target, assignment=dict(screen=screen, exposure=exposure,
                statistics=assignment_summary.summarize(costs, draws=draws)),
                readers=_readout(train, dev, meta['sources'], target, models, fresh, draws))


def supplied(features, screen):
    with features.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        arrays = inputs._arrays(stream, {f'{s}_{k}' for s in run_pair.SPLITS for k in run_pair.FIELDS})
    fields = {f'{s}_{k}' for s in run_pair.SPLITS for k in catalog.KEYS}
    meta = inputs._arrays(screen, fields | {'sources', 'features_sha256'})
    if not np.array_equal(meta.pop('features_sha256'), np.array(digest)):
        raise ValueError('screen does not identify this feature archive')
    return arrays, meta, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--example', action='store_true')
    mode.add_argument('--features', type=Path)
    parser.add_argument('--screen', type=Path)
    parser.add_argument('--target-source')
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    if args.example and any(v is not None for v in (args.screen, args.target_source, args.weights)):
        parser.error('use --example alone')
    if not args.example and not (args.screen and args.target_source):
        parser.error('--features requires --screen and --target-source')
    torch.set_num_threads(1)
    try:
        if args.example:
            arrays, meta, target = example()
            origin = dict(kind='synthetic topics', data_seed=815)
        else:
            arrays, meta, digest = supplied(args.features, args.screen)
            target = args.target_source
            origin = dict(kind='supplied features', sha256=digest)
        result = experiment(arrays, meta, target, weights=args.weights)
        print(json.dumps(dict(input=origin, **result), allow_nan=False, sort_keys=True, indent=2))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError, RuntimeError, BadZipFile, EOFError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
