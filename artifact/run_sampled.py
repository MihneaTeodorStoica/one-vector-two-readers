"""Fit a small pair with sampled windows, filtered negatives and DEV selection.

python -IB artifact/run_sampled.py --example
python -IB artifact/run_sampled.py --input DIR

DIR contains features.npz, screen.npz, documents.jsonl and queries.jsonl.
The two JSONL files are TRAIN only. This is a new CPU experiment, not a
reproduction of historical scores. Keep supplied data and results private.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from math import cos, pi
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import draw_pools
import draw_spans
import end_pair
import run_controls
import run_pair
import training_exposure as exposure
from training_exposure import require

sys.path[:0] = [str(HERE.parent / 'studies/phase2'), str(HERE.parent / 'src')]
try:
    from train_native import admissibility, loss_for_pool
finally:
    del sys.path[:2]

STEPS, WARMUP, BATCH, MINIMUM, CAPACITY = 40, 2, 4, 12, 510
CHECKS = (1, *range(4, STEPS + 1, 4))
TEMPERATURE = .07


def example():
    """Two invented strata. Source codes exercise the sampler, not real data."""
    arrays, screen, _ = run_controls.example()
    for split in run_pair.SPLITS:
        counts = arrays[split + '_counts']
        tails = arrays[split + '_offsets'][1:] - 1
        last = counts[tails]
        counts.fill(CAPACITY)
        counts[tails] = last
    # The base fixture reuses the document ID array for singleton families.
    screen['train_group'] = screen['train_group'].copy()
    screen['train_group'][3] = screen['train_group'][2]
    docs = [dict(id=d, group=g, source='fiqa' if i < 12 else 'mldr_en',
                 fit_admission=True, eligible=True, split='train')
            for i, (d, g) in enumerate(zip(screen['train_id'].tolist(), screen['train_group'].tolist(), strict=True))]
    queries = []
    for q, target in zip(arrays['train_query_ids'].tolist(), arrays['train_targets'], strict=True):
        d = docs[target]
        queries.append(dict(id=q, text=q, source=d['source'], positive_ids=[d['id']],
                            eligible=True, fit_admission=True, split='train'))
    # Two wordings normalize to one question with two positives. One other
    # document is explicitly unavailable; a sibling is not a negative.
    a, b = np.argsort(arrays['train_targets'])[:2]
    queries[a].update(text='Same question', excluded_ids=[docs[4]['id']])
    queries[b]['text'] = 'SAME   question'
    arrays['train_queries'][b] = arrays['train_queries'][a]
    screen['sources'] = np.array([q['source'] for q in queries])
    return arrays, screen, docs, queries


def inputs(arrays, screen, documents, queries):
    train, dev = run_pair.collection(arrays)
    for split, block in zip(run_pair.SPLITS, (train, dev), strict=True):
        run_controls.catalog._identities(screen, split)
        require(np.array_equal(screen[split + '_id'], block['ids']), 'screen document order differs')
    for key in run_controls.catalog.KEYS:
        require(set(screen['train_' + key]).isdisjoint(screen['dev_' + key]), 'TRAIN/DEV identity overlap')
    require(np.array_equal([d['id'] for d in documents], train['ids'])
            and np.array_equal([d['group'] for d in documents], screen['train_group']), 'TRAIN document axis differs')
    require(np.array_equal([q['id'] for q in queries], train['qids'])
            and np.array_equal([q['source'] for q in queries], screen['sources']), 'TRAIN query axis differs')
    docs = []
    for d, row in zip(documents, train['rows'], strict=True):
        counts = row['counts'].tolist()
        require('counts' not in d or d['counts'] == counts, 'metadata and feature counts differ')
        docs.append(dict(d, counts=counts))
    sources = sorted({d['source'] for d in docs})
    require('ecthr_pcr' not in sources, 'this example has no temporal DEV exclusions')
    ids = train['ids'].tolist()
    for q, t in zip(queries, train['targets'].tolist(), strict=True):
        require(q.get('fit_admission') is True and ids[t] in q['positive_ids'], 'unadmitted or mismatched TRAIN label')
    _, labels, _ = exposure.population(docs, queries, ids, sources)
    require(len(labels) >= BATCH and len(docs) >= MINIMUM and set(screen['sources']) == set(sources),
            'insufficient sampled population')
    return train, dev, docs, labels, sources


def masks(row, docs, questions, labels):
    """Build the actual loss tensors, then check both against the sampler's packed bits."""
    ids, qids = row['document_ids'], row['query_ids']
    positive = np.empty((len(qids), len(ids)), dtype=bool)
    allowed = np.empty_like(positive)
    for i, q in enumerate(qids):
        _, _, known, siblings, *_ = labels[q]
        positive[i] = [d in known for d in ids]
        allowed[i] = admissibility(questions[q], ids, docs)
        allowed[i] &= positive[i] | np.array([docs[d]['group'] not in siblings for d in ids])
    shape = f'[{len(qids)},{len(ids)}]'.encode('ascii')
    for name, value in (('positive', positive), ('allowed', allowed)):
        require(hashlib.sha256(shape + np.packbits(value).tobytes()).hexdigest() == row[name + '_mask_sha256'],
                f'{name} mask differs from sampler')
    require((allowed & ~positive).sum(1).tolist() == row['effective_assumed_negatives_per_query'],
            'effective negative counts differ')
    return torch.from_numpy(positive), torch.from_numpy(allowed)


def rate(index):
    if index < WARMUP:
        return (index + 1) / WARMUP
    return .1 + .9 * (1 + cos(pi * (index - WARMUP) / (STEPS - WARMUP))) / 2


class Fit:
    def __init__(self, *modules):
        self.modules = modules
        self.params = [p for m in modules for p in m.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, **end_pair._ADAMW, foreach=False)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, rate)
        self.losses = []

    def update(self, loss):
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite training loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, end_pair._CLIP, error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()
        self.losses.append(loss.item())


def pretrain(rows, docs, dim, seed):
    torch.default_generator.manual_seed(seed)
    model = end_pair.MaskedChunkModel(dim, end_pair._ARCH, readout='end', objective='root',
                                      decoder_hidden=end_pair._WIDTH).float()
    fresh = deepcopy(model.composer)
    fit = Fit(model)
    plan = dict(seed=seed, batch_size=BATCH, leaf_content_tokens=CAPACITY, mask_span=2, mask_fraction=.3,
                curriculum=[dict(until_step=30, span_leaves=16), dict(until_step=STEPS, span_leaves=64)])

    def update(step, spans):
        windows = []
        for span in spans:
            row = rows[span['document_id']]
            sl = slice(span['start_leaf'], span['end_leaf'])
            windows.append({k: row[k][sl] for k in ('leaves', 'counts')})
        batch = end_pair.collate(windows, 'cpu')
        hidden = torch.zeros_like(batch[2])
        for i, span in enumerate(spans):
            hidden[i, span['masked_positions']] = True
        fit.update(end_pair._masked_loss(model, batch, hidden))

    draws, _ = draw_spans.generate(docs, plan, observe=update)
    require(not end_pair._same_weights(model.composer, fresh), 'unchanged pretrained composer')
    return fresh, model.composer, dict(plan=plan, loss=fit.losses, **draw_spans.analyze(draws))


@torch.inference_mode()
def ranks(dev, composer, document, query):
    roots = run_pair.document_vectors(composer, dev['rows'], 'cpu', batch_size=8)
    scores = (query.eval()(dev['queries']) @ document.eval()(roots).T).numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError('nonfinite ranking scores')
    ids = dev['ids']
    result = np.empty(len(scores), dtype=np.int64)
    for i, (row, t) in enumerate(zip(scores, dev['targets'].tolist(), strict=True)):
        result[i] = 1 + np.count_nonzero(row > row[t]) + np.count_nonzero(ids[row == row[t]] > ids[t])
    return result


def compare(paths, depth):
    curves = {name: {s: run_pair.metrics(r)['nDCG@10'] for s, r in trace.items()} for name, trace in paths.items()}
    winners = {k: max(CHECKS, key=curve.__getitem__) for k, curve in curves.items()}

    def contrast(f, m):
        fresh, masked = curves['fresh'][f], curves['masked'][m]
        return dict(fresh=fresh, masked=masked, masked_minus_fresh=masked - fresh,
                    paired_counts=run_pair.histogram(paths['fresh'][f], paths['masked'][m], depth))

    return dict(ndcg10=curves, selected_steps=winners, selected=contrast(winners['fresh'], winners['masked']),
                final=contrast(STEPS, STEPS))


@torch.autocast('cpu', enabled=False)
def experiment(arrays, screen, documents, queries, *, seed=17):
    require(type(seed) is int and 0 <= seed < 2**32, 'expected a 32-bit unsigned seed')
    train, dev, docs, labels, sources = inputs(arrays, screen, documents, queries)
    catalog = {d['id']: d for d in docs}
    questions = {q['id']: q for q in queries}
    rows = dict(zip(catalog, train['rows'], strict=True))
    indices = {q: i for i, q in enumerate(questions)}
    dim = train['queries'].shape[1]
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        fresh, masked, pre = pretrain(rows, docs, dim, seed)
        head_seed = (seed + 1) % 2**32
        torch.default_generator.manual_seed(head_seed)
        query, document = (end_pair.Projection(dim, end_pair._WIDTH).float() for _ in range(2))
        fits = {'fresh': Fit(fresh, document, query), 'masked': Fit(masked, deepcopy(document), deepcopy(query))}
        require(all(end_pair._same_weights(a, b) for a, b in zip(fits['fresh'].modules[1:], fits['masked'].modules[1:],
                                                                 strict=True)), 'unpaired heads')
        paths = {name: {0: ranks(dev, *fit.modules)} for name, fit in fits.items()}
        baseline = ranks(dev, run_pair.build_model('weighted', dim=dim), torch.nn.Identity(), torch.nn.Identity())

        def update(row, _batch, _required):
            positive, allowed = masks(row, catalog, questions, labels)
            q = train['queries'][[indices[k] for k in row['query_ids']]]
            # As in the native trainer, batch by length, then restore the
            # candidate order before applying either query-by-document mask.
            candidates = [rows[d] for d in row['document_ids']]
            order = sorted(range(len(candidates)), key=lambda i: len(candidates[i]['leaves']))
            x = end_pair.collate([candidates[i] for i in order], 'cpu')
            restore = torch.from_numpy(np.argsort(order))
            for name, fit in fits.items():
                for module in fit.modules:
                    module.train()
                composer, doc, head = fit.modules
                loss = loss_for_pool(head(q), doc(composer(*x))[restore], positive, allowed, TEMPERATURE)
                fit.update(loss)
                if row['step'] in CHECKS:
                    paths[name][row['step']] = ranks(dev, *fit.modules)

        pools, _ = draw_pools.generate(docs, queries, sources=sources, document_ids=list(catalog), seed=seed,
                                       updates=STEPS, batch_size=BATCH, minimum_pool=MINIMUM, observe=update)
    return dict(schema='sampled_pair/1', scope='scaled CPU FP32; reused DEV, not study evidence', seed=seed,
                torch=str(torch.__version__), numpy=np.__version__, head_seed=head_seed,
                model=dict(**end_pair._ARCH, dimension=dim, head_hidden=end_pair._WIDTH, decoder_hidden=end_pair._WIDTH),
                optimizer=dict(name='AdamW', **end_pair._ADAMW, clip=end_pair._CLIP, warmup=WARMUP, cosine_floor=.1),
                pretraining=pre, retrieval=dict(steps_per_arm=STEPS, batch_size=BATCH, minimum_pool=MINIMUM,
                    temperature=TEMPERATURE, loss={k: fit.losses for k, fit in fits.items()}, **draw_pools.analyze(pools)),
                dev_queries=len(dev['qids']), dev_documents=len(dev['ids']), pooling=run_pair.metrics(baseline),
                **compare(paths, len(dev['ids'])))


def supplied(directory):
    arrays, screen, digest = run_controls.supplied(directory / 'features.npz', directory / 'screen.npz')
    return (arrays, screen, list(exposure.records(directory / 'documents.jsonl')),
            list(exposure.records(directory / 'queries.jsonl'))), digest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--example', action='store_true')
    mode.add_argument('--input', type=Path)
    parser.add_argument('--seed', type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.example:
            data, origin = example(), {'kind': 'constructed; source codes denote invented strata', 'data_seed': 815}
        else:
            data, digest = supplied(args.input)
            origin = {'kind': 'supplied', 'features_sha256': digest}
        print(json.dumps(dict(input=origin, **experiment(*data, seed=args.seed)), indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
