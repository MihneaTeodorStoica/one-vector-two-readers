"""Store one unnormalized mean direction per document and search by dot product.

python -IB artifact/packed_reader.py example
python -IB artifact/packed_reader.py measure {plain,dated} INPUT NEW_OUTPUT
python -IB artifact/packed_reader.py replay SUMMARY.json [--check TABLE | --write TABLE]

INPUT uses the fixed-state reader's axes. Authenticate them separately. The
four files in NEW_OUTPUT are private, aligned to the input document order.
A search needs just one of these files and the corresponding ID/eligibility
metadata, not the original segments, offsets, roots or document lengths.
"""

import argparse
from contextlib import ExitStack
import hashlib
from io import BytesIO
import json
from math import isfinite
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import family_transfer as ft
import state_readout as fixed
from training_exposure import parse, positive, require


SCHEMA = 'packed_direction_reader/1'
FORMATS = {'P32': '<f4', 'P16': '<f2', 'B32': '<f4', 'B16': '<f2'}
READERS = ('R', 'M', *FORMATS)
PAIRS = (('P32', 'B32'), ('P16', 'B16'), ('P32', 'M'), ('P16', 'P32'), ('B32', 'R'), ('B16', 'B32'))
LIMITS = {'P32-M': 2e-6, 'P16-P32': .0006, 'B32-R': 2e-6, 'B16-B32': .0006}
MARGINS = ('ordered10', 'set10', 'ordered1000', 'set1000', 'common_slots', 'positives_moved')


def _header(shape, dtype):
    stream = BytesIO()
    np.lib.format.write_array_header_1_0(stream, dict(descr=dtype, fortran_order=False, shape=shape))
    return stream.getvalue()


def _directions(values):
    rows = values.astype(np.float64, order='C')
    lengths = np.linalg.norm(rows, axis=1)
    require(np.isfinite(lengths).all() and (lengths > 0).all(), 'nonfinite or zero input row')
    rows /= lengths[:, None]
    return rows


def _means(states, offsets):
    unit = _directions(states)
    means = np.add.reduceat(unit, offsets[:-1], axis=0)
    means /= np.diff(offsets)[:, None]
    # Floating normalization can leave residue for an exactly opposing pair.
    # Products of two FP16 coordinates are exact in FP64. Never threshold away
    # a real, small direction just because its length is close to zero.
    for i in np.flatnonzero(np.max(np.abs(means), axis=1) < 1e-12):
        a, b = states[offsets[i]:offsets[i + 1]].astype(np.float64)
        k = np.argmax(abs(a))
        if a[k] * b[k] < 0 and np.array_equal(a * b[k], b * a[k]):
            means[i] = 0
    return means


def _geometry(roots, states, offsets):
    require(roots.ndim == states.ndim == 2 and min(roots.shape) > 0 and roots.shape[1] == states.shape[1]
            and roots.dtype == np.dtype('<f4') and states.dtype == np.dtype('<f2'),
            'expected aligned FP32 roots and FP16 states')
    require(offsets.dtype == np.dtype('<i8') and offsets.shape == (len(roots) + 1,) and offsets[0] == 0
            and offsets[-1] == len(states) and np.isin(np.diff(offsets), (1, 2)).all(), 'invalid offsets')


def pack(directory, roots, states, offsets):
    """Materialize all four profiles in a new directory. Return private file hashes and public counts."""
    _geometry(roots, states, offsets)
    directory.mkdir(mode=0o700)
    outputs, hashes, sizes = {}, {}, {}
    with ExitStack() as stack:
        for name, dtype in FORMATS.items():
            header = _header(roots.shape, dtype)
            outputs[name] = stack.enter_context((directory / (name + '.npy')).open('xb'))
            outputs[name].write(header)
            hashes[name] = hashlib.sha256(header)
            raw = roots.size * np.dtype(dtype).itemsize
            sizes[name] = dict(raw_bytes=raw, file_bytes=raw + len(header), resident_bytes=roots.nbytes,
                               zero_rows=0, rounded_zero_rows=0, rounded_zero_coordinates=0)
        cancelled = 0
        for i in range(0, len(roots), 2048):
            idx = offsets[i:i + 2049]
            mean = _means(states[idx[0]:idx[-1]], idx - idx[0])
            root = _directions(roots[i:i + len(mean)])
            cancelled += int((~mean.any(axis=1)).sum())
            for name, dtype in FORMATS.items():
                values = mean if name.startswith('P') else root
                # Round directly to each target. FP32 followed by FP16 can double-round.
                stored = values.astype(dtype, order='C')
                zero = ~stored.any(axis=1)
                sizes[name]['zero_rows'] += int(zero.sum())
                sizes[name]['rounded_zero_rows'] += int(np.count_nonzero(zero & values.any(axis=1)))
                sizes[name]['rounded_zero_coordinates'] += int(np.count_nonzero(values) - np.count_nonzero(stored))
                words = memoryview(stored).cast('B')
                outputs[name].write(words)
                hashes[name].update(words)
        for out in outputs.values():
            out.flush()
            os.fsync(out.fileno())
    return {k: h.hexdigest() for k, h in hashes.items()}, sizes, cancelled


def load_rows(path, shape, digest):
    """Check every byte on reopen. FP16 rows stay FP32 in memory during the search."""
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, 'packed file digest mismatch')
    rows = np.load(path, mmap_mode='r', allow_pickle=False)
    require(rows.shape == shape and rows.dtype == np.dtype(FORMATS[path.stem]) and rows.flags.c_contiguous
            and rows.offset + rows.nbytes == path.stat().st_size, 'unexpected packed layout')
    return rows.astype(np.float32, copy=False)


def search(rows, unit_query, active, tie):
    """Score one resident matrix. Break equal scores by descending ID rank."""
    scores = rows @ unit_query
    require(np.isfinite(scores).all(), 'nonfinite dot product')
    return scores, ft._order(active, scores, tie)


def _count_changes(changes, scores, ranks, active, gold):
    top = {k: set(r[:10]) for k, r in ranks.items()}
    sets = {k: np.sort(r) for k, r in ranks.items()}
    hits = {k: {d: i for i, d in enumerate(r, 1) if d in gold} for k, r in ranks.items()}
    for a, b in PAIRS:
        rec = changes[a + '-' + b]
        rec['ordered10'] += int(np.array_equal(ranks[a][:10], ranks[b][:10]))
        rec['ordered1000'] += int(np.array_equal(ranks[a], ranks[b]))
        rec['set10'] += int(top[a] == top[b])
        rec['set1000'] += int(np.array_equal(sets[a], sets[b]))
        rec['common_slots'] += len(top[a] & top[b])
        rec['positives_moved'] += sum(hits[a].get(d, 1001) != hits[b].get(d, 1001) for d in gold)
        gap = np.subtract(scores[a][active], scores[b][active], dtype=np.float64)
        rec['max_score_gap'] = max(rec['max_score_gap'], float(np.max(np.abs(gap))))


def _axes(panel, docs, queries, roots, projected):
    positions = ft._index(docs)
    ft._index(queries)
    require(panel in ('plain', 'dated') and all(q.get('split', 'dev') == 'dev' for q in queries), 'expected DEV')
    source = docs[0].get('source')
    require(all(d.get('source') == source for d in docs) and all(q.get('source') == source for q in queries),
            'mixed sources')
    require(len(roots) == len(docs) and projected.dtype == np.dtype('<f4')
            and projected.shape == (len(queries), roots.shape[1]), 'misaligned roots or queries')
    days = None
    if panel == 'dated':
        days = np.array([ft._day(d['date']) for d in docs])
    else:
        require(all(d.get('date') is None for d in docs), 'dated documents need chronological screening')
    groups = [q['group' if days is not None else 'id'] for q in queries]
    require(all(isinstance(g, str) and g for g in groups) and len(set(groups)) >= 2, 'need distinct groups')
    # The common resampler sorts its input. Integer codes preserve first appearance.
    codes = {g: j for j, g in enumerate(dict.fromkeys(groups))}
    tie = np.empty(len(docs), dtype=np.int64)
    tie[np.argsort(list(positions))] = np.arange(len(docs))
    return positions, days, [codes[g] for g in groups], tie


def measure(panel, docs, queries, roots, projected, states, offsets, *, directory, draws=fixed.DRAWS, observe=None):
    """Construct, reopen and compare the four single-row files with the original two score rules."""
    _geometry(roots, states, offsets)
    positions, days, groups, tie = _axes(panel, docs, queries, roots, projected)
    hashes, sizes, cancelled = pack(directory, roots, states, offsets)
    rows = {k: load_rows(directory / (k + '.npy'), roots.shape, digest) for k, digest in hashes.items()}
    full = states.astype(np.float32)
    root_norm, state_norm = fixed._norms(roots), fixed._norms(full)
    left, right = offsets[:-1], offsets[1:] - 1
    totals = {k: np.empty((len(queries), len(ft.METRICS))) for k in READERS}
    changes = {a + '-' + b: dict.fromkeys(MARGINS, 0) | {'max_score_gap': 0.} for a, b in PAIRS}
    pairs = positives = slots = 0
    for i, query in enumerate(queries):
        active, gold = fixed._admissible(query, positions, days)
        pairs += len(active)
        positives += len(gold)
        slots += min(10, len(active))
        q = projected[i]
        norm = np.linalg.norm(q)
        require(np.isfinite(norm) and norm > 0, 'nonfinite or zero query')
        q = q / norm
        raw = fixed._cosines(full, state_norm, q)
        scores = {'R': fixed._cosines(roots, root_norm, q), 'M': np.add(raw[left], raw[right], dtype=np.float64) * .5}
        require(all(np.isfinite(s).all() for s in scores.values()), 'nonfinite reference cosine')
        ranks = {k: ft._order(active, s, tie) for k, s in scores.items()}
        for k, matrix in rows.items():
            scores[k], ranks[k] = search(matrix, q, active, tie)
        for k, order in ranks.items():
            totals[k][i], _ = ft._metrics(order, gold)
        _count_changes(changes, scores, ranks, active, gold)
        if observe is not None:
            observe(i, active, gold, scores, ranks, {k: v[i] for k, v in totals.items()})
    differences = np.column_stack([totals[a][:, 0] - totals[b][:, 0] for a, b in PAIRS])
    for rec, gap in zip(changes.values(), differences.T, strict=True):
        rec.update(gap=float(gap.mean()), wins=int((gap > 0).sum()), losses=int((gap < 0).sum()),
                   ties=int((gap == 0).sum()))
    result = dict(schema=SCHEMA, panel=panel, queries=len(queries), groups=len(set(groups)), positives=positives,
                  documents=len(docs), width=roots.shape[1], states=len(states), singletons=int((left == right).sum()),
                  cancellations=cancelled, eligible_pairs=pairs, top_slots=slots, storage=sizes, draws=draws,
                  seed=fixed.SEED, halfwidth=fixed.simultaneous(differences, groups, draws), contrasts=changes,
                  readers={k: dict(zip(ft.METRICS, v.mean(axis=0).tolist(), strict=True)) for k, v in totals.items()})
    check(result)
    return result


def check(data):
    """Check margins, score tolerances and storage arithmetic; no hidden query reconstruction."""
    def number(x):
        return type(x) in (float, int) and isfinite(x)

    def count(x):
        return type(x) is int and x >= 0

    fields = ('queries', 'groups', 'documents', 'width', 'states', 'positives', 'eligible_pairs', 'top_slots', 'draws')
    require(set(data) == {*fields, 'schema', 'panel', 'singletons', 'cancellations', 'storage', 'seed', 'halfwidth',
                          'readers', 'contrasts'} and all(positive(data[k]) for k in fields), 'invalid summary fields')
    n, g, d, w, states, p, eligible, slots, _ = (data[k] for k in fields)
    single, cancelled = data['singletons'], data['cancellations']
    require(data['schema'] == SCHEMA and data['panel'] in ('plain', 'dated') and data['seed'] == fixed.SEED
            and 2 <= g <= n and (data['panel'] == 'dated' or g == n) and n <= p <= eligible <= n*d
            and n <= slots <= min(10*n, eligible) and (d > 10 or slots == eligible)
            and count(single) and count(cancelled) and single + cancelled <= d and states == 2*d - single
            and number(data['halfwidth']) and 0 <= data['halfwidth'] <= 2, 'invalid population or band')
    require(set(data['storage']) == set(FORMATS), 'incorrect storage profiles')
    for name, dtype in FORMATS.items():
        rec = data['storage'][name]
        raw = d*w*np.dtype(dtype).itemsize
        exact = cancelled if name.startswith('P') else 0
        require(set(rec) == {'raw_bytes', 'file_bytes', 'resident_bytes', 'zero_rows', 'rounded_zero_rows',
                             'rounded_zero_coordinates'} and all(count(v) for v in rec.values())
                and rec['raw_bytes'] == raw and rec['resident_bytes'] == 4*d*w
                and rec['file_bytes'] == raw + len(_header((d, w), dtype))
                and rec['zero_rows'] == exact + rec['rounded_zero_rows'] <= d
                and rec['rounded_zero_rows'] <= rec['rounded_zero_coordinates'] <= (d-exact)*w, 'invalid storage counts')
    readers, effects = data['readers'], data['contrasts']
    require(set(readers) == set(READERS) and set(effects) == {a+'-'+b for a, b in PAIRS}, 'incomplete reader panel')
    for rec in readers.values():
        require(set(rec) == set(ft.METRICS) and all(number(v) and 0 <= v <= 1 + 1e-12 for v in rec.values())
                and rec['R@10'] <= rec['R@100'] <= rec['R@1000'], 'invalid metrics')
    for a, b in PAIRS:
        key = a+'-'+b
        rec = effects[key]
        fields = (*MARGINS, 'wins', 'losses', 'ties')
        require(set(rec) == {*fields, 'gap', 'max_score_gap'} and all(count(rec[k]) for k in fields)
                and number(rec['gap']) and number(rec['max_score_gap'])
                and 0 <= rec['max_score_gap'] <= LIMITS.get(key, 2.002), 'invalid contrast or score tolerance')
        o10, s10, o1k, s1k, shared, moved, wins, losses, ties = (rec[k] for k in fields)
        require(wins + losses + ties == n and o1k <= o10 <= s10 <= n and o1k <= s1k <= n
                and (d > 1000 or s1k == n) and (d > 10 or s10 == n)
                and max(2*slots - eligible, s10, slots - 10*(n-s10)) <= shared <= slots - (n-s10)
                and wins + losses <= min(n-o10, moved) and moved <= p-o1k
                and (rec['max_score_gap'] > 0 or o1k == n), 'inconsistent rank counts')
        require(-losses/n - 1e-12 <= rec['gap'] <= wins/n + 1e-12
                and abs(readers[a]['nDCG@10'] - readers[b]['nDCG@10'] - rec['gap']) <= 1e-12,
                'inconsistent paired gap')
    return effects


def render(summary):
    from reader_tables import delta, interval, number, signs, table
    require(set(summary) == {'plain', 'dated'}, 'expected both cohorts')
    rows = []
    for panel, title in [('plain', 'MLDR'), ('dated', 'ECtHR')]:
        data = summary[panel]
        effects = check(data)
        require(data['panel'] == panel and data['draws'] == fixed.DRAWS, 'panel or draw mismatch')
        width, shown = data['halfwidth'], set()
        for a, b in PAIRS:
            effect = effects[a+'-'+b]
            gap = effect['gap']
            metrics = data['readers'][a]
            score = ['--', '--'] if a in shown else [number(metrics['nDCG@10']), number(metrics['R@1000'])]
            rows.append(['' if shown else title, a+' vs. '+b, *score, delta(gap), interval([gap-width, gap+width]),
                         signs(effect, data['queries']), effect['ordered10'], effect['ordered1000'],
                         effect['positives_moved']])
            shown.add(a)
    return table('llrrrrrrrr', ['Task', 'Contrast', 'nDCG', 'R@1k', 'Gap', 'Joint band', '+/--/=', 'Same 10',
                                 'Same 1k', 'Moved'], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='operation', required=True)
    sub.add_parser('example')
    score = sub.add_parser('measure')
    score.add_argument('panel', choices=('plain', 'dated'))
    score.add_argument('source', type=Path)
    score.add_argument('output', type=Path)
    replay = sub.add_parser('replay')
    replay.add_argument('summary', type=Path)
    output = replay.add_mutually_exclusive_group()
    output.add_argument('--check', type=Path)
    output.add_argument('--write', type=Path)
    args = parser.parse_args()
    try:
        if args.operation == 'replay':
            data = parse(args.summary.read_bytes())
            table = render(data).encode()
            if args.check:
                require(args.check.read_bytes() == table, 'packed table differs')
            elif args.write:
                with args.write.open('xb') as f:
                    f.write(table)
            else:
                print(json.dumps(data, indent=2, allow_nan=False))
                return
            print('Checked packed direction aggregates and table')
            return
        demo = args.operation == 'example'
        if demo:
            with TemporaryDirectory() as tmp:
                result = measure('plain', *fixed.example(), directory=Path(tmp)/'rows')
        else:
            result = measure(args.panel, *fixed.load(args.source), directory=args.output)
        print(json.dumps(dict(constructed=demo, results=result), indent=2, allow_nan=False))
    except (OSError, EOFError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
