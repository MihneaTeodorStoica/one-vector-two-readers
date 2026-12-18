"""Matched acquisition cost for three exact full-score top-ten paths."""
from array import array
from collections import Counter
from hashlib import file_digest
from heapq import nlargest
import json
import mmap
import os
from pathlib import Path
import runpy
import sys
import time
import resource

P = Path('/pins')
PIN = {
    'joint.py': 'a2cfe668a6c0e892d2d5bc08ed8e5c80eea44192f918d3da6753e70123d912cf',
    'joint.json': 'd840969bf38d5604223d62d75cd4669a0a59fb238d442c0271f9b035f47fc839',
    'native-joint.u32': 'd2dfc3c8aaa5ef5cdc10b930228dca01724a0e0db0d56d8d12c2bfd46712c6cf',
    'split-joint.u32': 'e36a66a06164ec46a01e671de2eb5def8cea45af62fa6d6b1fb5d9152095c89a',
    'transport.py': 'b97b5fa5cb01a0572faef75b400baabfbbd06c14fe291b379a0c7d747de14d6c',
    'inline.py': 'aa4a43994668953d6000e6b5434542575074960e042397f6fa8068b4fbb5e109',
    'integer.py': 'a68f6f7ae65f6d9e463b5a688b8daa6595f5fec61355881b859ec8664bf9b2e9',
    'rank_first.py': '283fcb6dd51ea051ab09946a06258ad0967686144fb43554083b7178a2ff41c6',
    'screen.py': '7484d80fc06ae3494dcdffa614c7c76a7fb2aa02c4ff52927c5013c6f7f9b362',
    'scores.py': '2e0eefac79559b4ca2a6ef882e63cdfeeb3c4a8cb5c5255feb5e97d70e087ec8',
}
PAGE, WORDS, DEPTH, PREFIX, TOP = 4096, 1024, 1000, 260, 10
BLOCK, GROUP, REPEATS = 4 * PAGE, 10, 2
SHIFT, MASK, LIMIT = 10, (1 << 10) - 1, 1 << 18
STAGES = (8, 16, 32, 64, 128, PREFIX)
MODES = ('vector', 'threshold', 'protected')
FILES = ('native-joint.u32', 'split-joint.u32')


def digest(path):
    with open(path, 'rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def save(name, value):
    with open(name, 'x') as out:
        json.dump(value, out, sort_keys=True, allow_nan=False)
        out.write('\n')


def driver(name):
    return runpy.run_path(str(P / name))


def scores_exact(source, integer):
    floor, scale = integer['make_params'](*source)
    word = integer['word']
    def contribution(j, r):
        if r and scale[j]:
            return (word(source[j][r - 1]) - floor[j]) * scale[j]
        return 0
    return contribution


def guarded_vector(np, integer):
    l = np.zeros(LIMIT, dtype=np.int16)
    r = np.zeros(LIMIT, dtype=np.int16)
    axis = np.arange(1, DEPTH + 1, dtype=np.int16)
    arrays = np.zeros((2, DEPTH + 1), dtype=np.float64)
    guard = 32 * np.finfo(np.float64).eps
    def run(a, b, sa, sb):
        left, right = np.asarray(a), np.asarray(b)
        pool = np.union1d(left, right)
        l[left] = axis
        r[right] = axis
        i, j = l[pool], r[pool]
        l[left] = 0
        r[right] = 0
        for x, raw in zip(arrays, (sa, sb), strict=True):
            np.subtract(np.asarray(raw), raw[-1], out=x[1:], dtype=np.float64)
            den = x[10] or x[1]
            if den:
                x[1:] /= den
        values = arrays[0][i] + arrays[1][j]
        cut = np.partition(values, len(values) - TOP)[-TOP]
        # Finite FP32 gaps, ratios and nonnegative sums are safely in the
        # normal FP64 range when nonzero. Two differences, division and
        # addition bound relative error below 8 eps, so 32 eps admits all
        # exact competitors for the approximate tenth (including all ties).
        take = np.flatnonzero(values >= cut - cut * guard)
        exact = scores_exact((sa, sb), integer)
        finalists = ((exact(0, i[q].item()) + exact(1, j[q].item()), pool[q].item()) for q in take)
        return tuple(d for _, d in nlargest(TOP, finalists)), len(take)
    return run


def exact_split(words, value):
    scores = {}
    for j in (0, 1):
        base = j * WORDS
        for r, d in enumerate(words[base:base + PREFIX], 1):
            scores[d] = scores.get(d, 0) + value(j, r)
        for w in words[base + PREFIX:base + DEPTH]:
            d = w >> SHIFT
            scores[d] = scores.get(d, 0) + value(j, w & MASK)
    return tuple(nlargest(TOP, scores, key=lambda d: (scores[d], d)))


def score_first(words, sa, sb, integer, lookup):
    heads = words[:PREFIX], words[WORDS:WORDS + PREFIX]
    inv = tuple({d: r for r, d in enumerate(row, 1)} for row in heads)
    exact = scores_exact((sa, sb), integer)
    observed = ({}, {})
    def value(j, r):
        if not r:
            return 0
        row = observed[j]
        if r not in row:
            row[r] = exact(j, r)
        return row[r]
    scores = {}
    prior, pulls = 0, 0
    for depth in STAGES:
        for j, row in enumerate(heads):
            k = 1 - j
            for r in range(prior + 1, depth + 1):
                d = row[r - 1]
                if d in scores:
                    continue
                opposite = inv[k].get(d, 0)
                if not opposite:
                    pulls += 1
                    opposite = lookup(words, k * WORDS + PREFIX, d, DEPTH - PREFIX)
                scores[d] = value(j, r) + value(k, opposite)
        if len(scores) >= TOP:
            best = nlargest(TOP, scores, key=lambda d: (scores[d], d))
            # Unseen IDs have both ranks > depth (or a zero absent term).
            # An equal bound is not enough: a larger unseen ID may win a tie.
            if scores[best[-1]] > value(0, depth + 1) + value(1, depth + 1):
                return tuple(best), depth, pulls, sum(map(len, observed))
        prior = depth
    return exact_split(words, value), 0, pulls, sum(map(len, observed))


def fixtures(np, integer, rank, inline, rational, vector):
    a = np.arange(1, DEPTH + 1, dtype=np.uint32)
    b = a + DEPTH
    zeros = np.zeros(DEPTH, dtype=np.float32)
    ramp = zeros.copy()
    ramp[:18] = np.arange(18, 0, -1, dtype=np.float32)
    tiny = np.nextafter(np.float32(0), np.float32(1))
    wide = np.full(DEPTH, -tiny, dtype=np.float32)
    wide[0], wide[1:12] = np.finfo(np.float32).max, tiny
    identity = range(2 * DEPTH + 1)
    checks = hidden = 0
    for x, y, sa, sb, fallback in ((a, b, zeros, zeros, True), (a, a, ramp, ramp, False),
                                   (a, b, ramp, ramp, False), (a, b, wide, wide, False),
                                   (a, a[::-1], -zeros, zeros, True), (a, a, zeros, ramp, False)):
        pages = array('I')
        for docs in (x, y):
            inline['encode'](docs.tolist(), 0, pages)
        expected = tuple(rational['oracle']((x, y), (sa, sb), 9, identity)[:TOP])
        assert vector(x, y, sa, sb)[0] == expected
        got, depth, _, _ = score_first(pages, sa, sb, integer, rank['lookup'])
        assert got == expected and (depth == 0) == fallback
        hidden += bool(fallback and not set(expected) <= set(x[:PREFIX]) | set(y[:PREFIX]))
        checks += 2
    assert hidden == 1
    return checks


def references(np, integer, rational, joint, n):
    identity = range(LIMIT)
    expected = []
    fraction = 0
    with (P / FILES[0]).open('rb') as file:
        for i in range(n):
            row = file.read(BLOCK)
            assert len(row) == BLOCK
            a, b = [np.frombuffer(row, dtype='<u4', offset=k * PAGE, count=DEPTH).tolist() for k in (0, 1)]
            src = tuple(np.frombuffer(row, dtype='<f4', offset=k * PAGE, count=DEPTH) for k in (2, 3))
            _, top = joint['score_oracle'](a, b, src, (), integer['make_params'], integer['word'])
            if i % 200 % 29 == 0:
                assert top == rational['oracle']((a, b), src, 9, identity)[:TOP]
                fraction += 1
            expected.append(tuple(top))
        assert not file.read(1)
    return expected, fraction


def main():
    start = time.monotonic_ns()
    sys.path.insert(0, '/packages')
    import numpy as np
    assert sys.byteorder == 'little'
    for name, sha in PIN.items():
        assert digest(P / name) == sha, name
    joint, rank, inline, integer, rf, screen, rational = map(driver, ('joint.py','transport.py','inline.py','integer.py','rank_first.py','screen.py','scores.py'))
    with (P / 'joint.json').open() as f:
        ref = json.load(f)
    assert ref['files'] == {name: PIN[name] for name in FILES}
    n = ref['query_profiles']; assert n == 600
    assert all((P / name).stat().st_size == n*BLOCK for name in FILES)
    for k in ('PAGE', 'WORDS', 'DEPTH', 'PREFIX', 'SHIFT', 'MASK', 'LIMIT'):
        assert rank[k] == inline[k] == globals()[k]
    vector = guarded_vector(np, integer)
    count = fixtures(np, integer, rank, inline, rational, vector)
    expected, fraction = references(np, integer, rational, joint, n)
    prove = joint['certifier'](integer, rf, screen, np)
    binding = dict(pins=PIN, design='Same two sealed rank-plus-FP32 score files, 600 archive pairs, matched groups of 10, two repetitions with cyclic/reversed treatment order; ten warm rows per arm separate. One 16KiB O_DIRECT blocking read per pair and arm. Compare exact ordered full-normalized-score top10 alone. Vector: rank-order rows, FP64 union scan with conservative boundary guard, exact integer lattice ranking of every included finalist. Threshold: split rows, exact expanding score prefixes and opposite-rank probes, strict ceiling against next source values, fall back to complete split scan. Protected: existing exact split batched RRF top100 plus score rerank and proof; on proof failure return direct exact full top10. Protected also computes the protected top100, not a pure top10-only algorithm.',
                   scope='All paths operate on materialized pairs and equal physical bytes; scores monotone from authenticated FP32 lists. No native retrieval, index update, transport beyond one read, production implementation or held-out claim. Strict stopping fixed before run; no cutoff tuning.',
                   groups=n//GROUP, group_size=GROUP, stages=STAGES, repeats=REPEATS, bytes_per_pair=BLOCK)
    save('binding.json', binding)
    trace = []
    fds = [os.open(P / name, os.O_RDONLY | os.O_DIRECT) for name in FILES]
    with mmap.mmap(-1, BLOCK) as buf, memoryview(buf) as raw, raw.cast('I') as w, raw.cast('f') as f, \
            w[:2 * WORDS] as words, w[:DEPTH] as x, w[WORDS:WORDS + DEPTH] as y, \
            f[2 * WORDS:2 * WORDS + DEPTH] as a, f[3 * WORDS:3 * WORDS + DEPTH] as b:
        io = [raw]
        def measure(k, indices):
            fd = fds[int(k != 0)]
            answers = []
            t = time.monotonic_ns()
            for i in indices:
                got = os.preadv(fd, io, i * BLOCK)
                if got != BLOCK:
                    raise OSError(f'short direct read: {got} bytes')
                if k == 0:
                    top, exact = vector(x, y, a, b)
                    answers.append((top, exact, 0, 0))
                elif k == 1:
                    answers.append(score_first(words, a, b, integer, rank['lookup']))
                else:
                    acquired, probes = inline['settle'](words, rank['CREDIT'], rank['CAP'], rank['lookup'])
                    top, yes, _, _, _, extra = prove(acquired, a, b)
                    result = top[:TOP] if yes else exact_split(words, scores_exact((a, b), integer))
                    answers.append((result, int(yes), probes, extra))
            ns = time.monotonic_ns() - t
            for i, (found, *_) in zip(indices, answers, strict=True):
                assert found == expected[i], (k, i)
            return [ns, len(answers), len(answers)*BLOCK, [list(a[1:]) for a in answers]]
        warm = {m: measure(k, range(GROUP)) for k, m in enumerate(MODES)}
        for i in range(0, n, GROUP):
            g = i//GROUP
            order = tuple((g+k)%3 for k in range(3))
            for repeat in range(REPEATS):
                trace.append([g, repeat, {MODES[k]: measure(k, range(i, i + GROUP)) for k in (order if repeat == 0 else order[::-1])}])
    for fd in fds:
        os.close(fd)
    sums = {m: [sum(r[2][m][j] for r in trace) for j in (1, 2)] for m in MODES}
    counters = {}
    for m in MODES:
        rows = [v for r in trace for v in r[2][m][3]]
        assert len(rows) == n*REPEATS
        counters[m] = dict(state_counts=dict(Counter(r[0] for r in rows)), opposite=sum(r[1] for r in rows), extra=sum(r[2] for r in rows))
    p = counters['protected']
    assert (p['state_counts'], p['opposite'], p['extra']) == ({1: n*REPEATS}, ref['measured']['inline_batch'][2], ref['measured']['inline_batch'][-1])
    save('trace.json', dict(reads=trace, warm=warm, state='vector: exact finalist count; threshold: certified depth, 0 on fallback; protected: strict proof flag', opposite='inverse-rank probes in both split arms', extra='cached score positions in threshold, additional proof score words in protected'))
    ru = resource.getrusage(resource.RUSAGE_SELF)
    save('result.json', dict(source_sha256=digest('/code/design.py'), binding_sha256=digest('binding.json'), trace_sha256=digest('trace.json'),
                            query_profiles=n, independent_fraction_orders=fraction, fixture_checks=count, measured=sums, counters=counters,
                            authenticated_input_bytes=sum((P / f).stat().st_size for f in PIN),
                            elapsed_s=(time.monotonic_ns()-start)/1e9,user_s=ru.ru_utime,sys_s=ru.ru_stime,peak_rss_kib=ru.ru_maxrss))
    print(f'{len(trace)*GROUP*len(MODES)} matched exact ordered top tens, {fraction} independent Fraction orders, {count} exact method fixtures passed.')


if __name__ == '__main__':
    main()
