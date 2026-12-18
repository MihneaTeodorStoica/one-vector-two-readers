"""Does a decoder prefer a pair of hidden chunks in the original order?

measure DIR uses the catalog_assignment.py input layout but needs only the
end.npz and positions.npz weights. replay JSON requires NumPy, not Torch.
The two widths stay paired by document; no queries or relevance labels enter.
"""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import sys
from zipfile import BadZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reader_replay import same
from reader_tables import counts, delta, number, table

SEED = 20261218
WIDTHS = (16, 64)
METHODS = ('E', 'P', 'N')
TRIALS = (4 * comb(5, 2), 4 * comb(20, 2))
GAPS = ('E-M', 'P-M', 'N-M', 'P-E', 'P-N')


def decisions(predictions, targets):
    """Count original wins and exact ties for [window, method, hidden, dim]."""
    import torch
    from target_assignment import assignment_costs

    costs = assignment_costs(predictions, targets)
    m = targets.shape[1]
    if m < 2:
        raise ValueError('a swap requires at least two targets')
    p, t = predictions.double(), targets.double()
    # GEMM can reduce identical rows differently at a block boundary. Use the
    # same feature-axis reduction for all four dots so exact copies still tie.
    diagonal = (p * t[:, None]).sum(-1)
    wins = torch.zeros(p.shape[1], dtype=torch.int64)
    ties = torch.zeros_like(wins)
    total = torch.zeros(p.shape[:2], dtype=torch.float64)
    # One row of the upper triangle at a time; don't expand to m*m*d.
    for i in range(m - 1):
        rest = slice(i + 1, None)
        dp = p[:, :, i:i + 1] - p[:, :, rest]
        dt = t[:, i:i + 1] - t[:, rest]
        margins = (dp * dt[:, None]).sum(-1)
        original = diagonal[:, :, i:i + 1] + diagonal[:, :, rest]
        swapped = ((p[:, :, i:i + 1] * t[:, None, rest]).sum(-1)
                   + (p[:, :, rest] * t[:, None, i:i + 1]).sum(-1))
        if not torch.equal(margins.sign(), (original - swapped).sign()):
            raise ArithmeticError('pair decision disagrees with the four dot products')
        wins += (margins > 0).sum((0, 2))
        ties += (margins == 0).sum((0, 2))
        total += margins.sum(-1)
    gain = costs[..., 1] - costs[..., 0]
    torch.testing.assert_close(total / m**2, gain, rtol=0, atol=1e-12)
    return torch.stack((wins, ties), dim=1).numpy(), gain.mean(0).numpy()


def _document(models, leaves, counts, width, rng, check_hidden):
    import torch
    import target_assignment as assay

    if (leaves.ndim != 2 or leaves.dtype != torch.float32 or leaves.device.type != 'cpu'
            or len(leaves) < 64 or not bool(torch.isfinite(leaves).all())
            or counts.dtype != torch.int64 or counts.device.type != 'cpu'
            or counts.shape != leaves.shape[:1] or not bool((counts > 0).all())):
        raise ValueError('expected a long document of counted FP32 CPU leaves')
    indices, mask = assay.windows(len(leaves), width, rng)
    x, w = leaves[indices], counts[indices]
    hidden = x[mask]
    targets = assay._unit_fp32(hidden).reshape(assay.REPEATS, -1, x.shape[-1])
    valid = torch.ones_like(mask)

    def predict():
        values = []
        for key in ('end', 'positions'):
            out = models[key](x, w, valid, mask)
            if out['reconstruction_mask'].dtype != torch.bool or not torch.equal(out['reconstruction_mask'], mask):
                raise ValueError('changed reconstruction set')
            values.append(out['predictions'][mask])
        mean, _, nearest = assay.direct(x, w, mask)
        return torch.stack([v.reshape_as(targets) for v in (*values, nearest, mean)], dim=1)

    x[mask] = 0
    predictions = predict()
    if check_hidden:
        x[mask] = torch.where(hidden == 0, 1., -hidden)
        torch.testing.assert_close(predictions, predict(), atol=0, rtol=0)
    votes, gain = decisions(predictions, targets)
    if tuple(votes[-1]) != (0, len(mask) * comb(targets.shape[1], 2)):
        raise ArithmeticError('the repeated mean must tie on every pair')
    return [*votes[:-1].ravel().tolist(), int(np.sign(gain[1] - gain[0]))]


def measure(models, indices, document, *, observe=None, draws=50_000):
    """Use the screened long-document axis, in lexical order, at both widths."""
    import torch
    from target_assignment import MaskedChunkModel

    for name, objective in [('end', 'root'), ('positions', 'positions')]:
        model = models[name]
        if (not isinstance(model, MaskedChunkModel) or model.training or model.objective != objective
                or model.readout != 'end' or model.composer.readout != 'end'
                or any(p.dtype != torch.float32 or p.device.type != 'cpu' for p in model.parameters())):
            raise ValueError('expected frozen END/root and END/positions CPU predictors')
    if not 1 <= len(indices) <= 384 or len(set(indices)) != len(indices):
        raise ValueError('expected unique long-document indices')
    paths = [[] for _ in indices]
    rng = np.random.Generator(np.random.PCG64(SEED))
    with torch.inference_mode(), torch.autocast('cpu', enabled=False):
        for width in WIDTHS:
            for i, index in enumerate(indices):
                paths[i].extend(_document(models, *document(int(index)), width, rng, i < 8))
                if observe is not None:
                    observe(width, i + 1, tuple(paths[i]))
    grouped = Counter(map(tuple, paths))
    histogram = [[count, list(key)] for key, count in sorted(grouped.items())]
    return dict(schema='pair_order/1', seed=SEED, documents=len(paths), histogram=histogram,
                summary=summarize(histogram, len(paths), draws=draws))


def _paths(histogram, documents):
    if type(documents) is not int or not 1 <= documents <= 384 or not isinstance(histogram, list):
        raise ValueError('invalid population')
    previous = []
    for count, path in histogram:
        if (type(count) is not int or not 1 <= count <= documents or not isinstance(path, list)
                or len(path) != 14 or any(type(x) is not int for x in path) or path <= previous):
            raise ValueError('expected sorted, distinct integer profiles and positive counts')
        for offset, trials in zip((0, 7), TRIALS, strict=True):
            if path[offset + 6] not in (-1, 0, 1):
                raise ValueError('invalid gain direction')
            for j in range(offset, offset + 6, 2):
                win, tie = path[j:j + 2]
                if min(win, tie) < 0 or win + tie > trials:
                    raise ValueError('invalid pair counts')
        previous = path
    if sum(c for c, _ in histogram) != documents:
        raise ValueError('histogram does not cover the document axis')
    return np.array([c for c, _ in histogram]), np.array([p for _, p in histogram])


def summarize(histogram, documents, *, draws=50_000):
    """Recover all margins, including exact sign counts, from anonymous integer votes."""
    freq, paths = _paths(histogram, documents)
    rates, directions, contrasts = {}, {}, {}
    for width, offset, trials in zip(WIDTHS, (0, 7), TRIALS, strict=True):
        votes = paths[:, offset:offset + 6].reshape(-1, 3, 2)
        wins, ties = votes.transpose(2, 0, 1)
        for method, w, t in zip(METHODS, freq @ wins, freq @ ties, strict=True):
            n = trials * documents
            rates[f'{width}:{method}'] = dict(correct=int(w), swapped=int(n - w - t), tied=int(t),
                                              accuracy=float((2*w + t) / (2*n)))
        # Integer half-points on the common 64-leaf scale, including for changes.
        e, p, nearest = ((2*wins + ties) * (TRIALS[-1] // trials)).T
        half = TRIALS[-1]
        for key, values in zip(GAPS, (e-half, p-half, nearest-half, p-e, p-nearest), strict=True):
            contrasts[f'{width}:{key}'] = values
        gain, order = paths[:, offset + 6], np.sign(p-e)
        directions[str(width)] = [[int(freq[(gain == a) & (order == b)].sum()) for b in (1, 0, -1)]
                                  for a in (1, 0, -1)]
    contrasts['change:P-E'] = contrasts['64:P-E'] - contrasts['16:P-E']
    points = np.column_stack(list(contrasts.values()))
    values = points / (2*TRIALS[-1])
    estimates = freq @ values / documents
    effects = {}
    for key, estimate, column in zip(contrasts, estimates, points.T, strict=True):
        effects[key] = dict(mean=float(estimate), positive=int(freq[column > 0].sum()),
                            negative=int(freq[column < 0].sum()), equal=int(freq[column == 0].sum()))
    rng = np.random.Generator(np.random.PCG64(SEED))
    errors = np.empty(draws)
    centered = values - estimates
    for start in range(0, draws, 500):
        batch = errors[start:start + 500]
        weights = rng.multinomial(documents, freq / documents, size=len(batch))
        batch[:] = np.max(np.abs(weights @ centered), axis=1) / documents
    return dict(rates=rates, gain_by_order=directions, effects=effects, draws=draws,
                halfwidth=float(np.quantile(errors, .95, method='linear')))


def replay(data):
    if (not isinstance(data, dict) or data.keys() != {'schema', 'seed', 'documents', 'histogram', 'summary'}
            or data['schema'] != 'pair_order/1' or type(data['seed']) is not int or data['seed'] != SEED):
        raise ValueError('wrong pair-order schema or draw seed')
    report = summarize(data['histogram'], data['documents'])
    same(report, data['summary'])
    return report


def render(report, n):
    def gap(key):
        row = report['effects'][key]
        return delta(row['mean']), counts(row['positive'], row['negative'], row['equal'], n)

    rows = []
    for width in WIDTHS:
        for method in METHODS:
            row = report['rates'][f'{width}:{method}']
            rows.append([width, method, row['correct'], row['swapped'], row['tied'], number(row['accuracy']),
                         *gap(f'{width}:{method}-M')])
    rates = table('rlrrrrrr', ['Width', 'Rule', 'Correct', 'Swapped', 'Ties', 'Score', 'vs. M', '$+/-/=$'], rows)
    effects = table('lrrrr', ['Contrast', 'Width 16', '$+/-/=$', 'Width 64', '$+/-/=$'],
                    [[k, *gap('16:'+k), *gap('64:'+k)] for k in ('P-E', 'P-N')])
    change, signs = gap('change:P-E')
    return (rates + '\\par\\medskip\n' + effects + '\\par\\smallskip\n'
            + f'Change in P-E, 64 minus 16: {change} ({signs}). '
            + f'Common half-width: {number(report["halfwidth"])}.\n')


def evaluate(directory):
    import torch
    import catalog_assignment as catalog
    import evaluate_prediction as inputs

    dim, arch, hidden = inputs._configuration(directory / 'model.json')
    fields = {s + '_' + k for s in ('train', 'dev') for k in catalog.KEYS}
    meta = inputs._arrays(directory / 'catalog.npz', fields | {'counts', 'offsets'})
    leaves = np.load(directory / 'leaves.npy', mmap_mode='r', allow_pickle=False)
    offsets, weights = meta['offsets'], meta['counts']
    if (leaves.dtype != np.float32 or leaves.shape != (weights.size, dim) or weights.ndim != 1
            or weights.dtype != np.int64 or (weights <= 0).any() or offsets.dtype != np.int64
            or offsets.shape != (meta['dev_id'].size + 1,) or offsets[0] != 0
            or offsets[-1] != len(leaves) or (offsets[1:] <= offsets[:-1]).any()):
        raise ValueError('invalid catalog offsets or counted leaves')
    selected, _ = catalog.sample(meta, np.diff(offsets))
    models = {}
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        for name, objective in [('end', 'root'), ('positions', 'positions')]:
            model = inputs.MaskedChunkModel(dim, arch, readout='end', objective=objective, decoder_hidden=hidden)
            inputs._load(model.float(), directory / (name + '.npz'))
            models[name] = model

    def document(i):
        sl = slice(offsets[i], offsets[i + 1])
        return torch.tensor(leaves[sl]), torch.from_numpy(weights[sl])

    return measure(models, selected['long'], document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='operation', required=True)
    modes.add_parser('measure').add_argument('directory', type=Path)
    view = modes.add_parser('replay')
    view.add_argument('json', type=Path)
    files = view.add_mutually_exclusive_group()
    files.add_argument('--write', type=Path)
    files.add_argument('--check', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'measure':
            import torch
            torch.set_num_threads(1)
            result = evaluate(args.directory)
        else:
            data = json.loads(args.json.read_bytes())
            result = replay(data)
            if args.check or args.write:
                output = render(result, data['documents']).encode()
                if args.write:
                    with args.write.open('xb') as f:
                        f.write(output)
                elif args.check.read_bytes() != output:
                    raise ValueError('pair-order table differs from counts')
                print(f"Pair order: {data['documents']} documents, {len(result['effects'])} contrasts")
                return
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, ArithmeticError, RuntimeError, AssertionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
