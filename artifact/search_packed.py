"""Build and search a mean-direction index without judgments or baseline roots.

python -IB artifact/search_packed.py example
python -IB artifact/search_packed.py build {plain,dated} DOCUMENTS NEW_INDEX [--precision P32|P16]
python -IB artifact/search_packed.py search INDEX SHA256 QUERIES NEW_RESULTS [--depth K]

Build prints the manifest digest. Keep it separately. Search prints counts;
the index and returned rankings contain private IDs. Use trusted, immutable
inputs with one shared feature space. A digest cannot check that correspondence.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import packed_reader as packed
from training_exposure import identifiers, parse, positive, records, require


SCHEMA = 'mean_direction_index/1'
PROFILES = ('P32', 'P16')


def _matrix(path, dtype, ndim):
    values = np.load(path, allow_pickle=False, mmap_mode='r')
    require(isinstance(values, np.memmap) and values.dtype == np.dtype(dtype) and values.ndim == ndim
            and min(values.shape) > 0 and values.offset + values.nbytes == path.stat().st_size,
            'expected a nonempty, single NPY array of the specified precision and dimension')
    return values


def _fields(row, panel, source, *, query=False):
    fields = {'id'}
    if query:
        fields.update(('excluded_ids', 'source_document_id'))
    if panel == 'dated':
        fields.add('date')
    if source is not None:
        fields.add('source')
    require(isinstance(row, dict) and row.keys() == fields and row.get('source') == source
            and isinstance(row['id'], str) and row['id'], 'unexpected fields, source or ID')
    if panel == 'dated':
        return packed.ft._day(row['date'])
    return None


def _catalog(documents, panel):
    require(panel in ('plain', 'dated') and isinstance(documents, list) and documents
            and isinstance(documents[0], dict), 'empty or invalid catalog')
    source = documents[0].get('source')
    require(source is None or isinstance(source, str) and source, 'invalid source')
    days = np.empty(len(documents), dtype=np.int64) if panel == 'dated' else None
    for i, row in enumerate(documents):
        day = _fields(row, panel, source)
        if days is not None:
            days[i] = day
    return packed.ft._index(documents), source, days


def build(panel, directory, index, precision='P32'):
    """Write just the requested matrix. A successful build ends with its manifest."""
    require(precision in PROFILES, 'expected P32 or P16')
    docs = list(records(directory / 'documents.jsonl'))
    _catalog(docs, panel)
    states = _matrix(directory / 'k2-documents.npy', '<f2', 2)
    offsets = _matrix(directory / 'k2-offsets.npy', '<i8', 1)
    require(len(offsets) == len(docs) + 1 and offsets[0] == 0 and offsets[-1] == len(states)
            and np.isin(np.diff(offsets), (1, 2)).all(), 'expected one or two consecutive states per document')
    dtype = packed.FORMATS[precision]
    header = packed._header((len(docs), states.shape[1]), dtype)
    digest = hashlib.sha256(header)
    index.mkdir(mode=0o700)
    with (index / (precision + '.npy')).open('xb') as f:
        f.write(header)
        for start in range(0, len(docs), 2048):
            cuts = offsets[start:start + 2049]
            means = packed._means(states[cuts[0]:cuts[-1]], cuts - cuts[0])
            block = memoryview(means.astype(dtype, order='C')).cast('B')
            f.write(block)
            digest.update(block)
        f.flush()
        os.fsync(f.fileno())
    manifest = dict(schema=SCHEMA, panel=panel, precision=precision, width=states.shape[1],
                    sha256=digest.hexdigest(), documents=docs)
    payload = (json.dumps(manifest, separators=(',', ':'), allow_nan=False) + '\n').encode()
    with (index / 'manifest.json').open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(payload).hexdigest()


def _open(index, digest):
    raw = (index / 'manifest.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, 'manifest digest mismatch')
    data = parse(raw)
    require(set(data) == {'schema', 'panel', 'precision', 'width', 'sha256', 'documents'}
            and data['schema'] == SCHEMA and data['precision'] in PROFILES and positive(data['width']),
            'unrecognized index')
    positions, source, days = _catalog(data['documents'], data['panel'])
    shape = len(positions), data['width']
    rows = packed.load_rows(index / (data['precision'] + '.npy'), shape, data['sha256'])
    tie = np.empty(len(positions), dtype=np.int64)
    for i, key in enumerate(sorted(positions)):
        tie[positions[key]] = i
    return rows, positions, tie, data['panel'], source, days


def _eligible(query, day, positions, days):
    source, bans = query['source_document_id'], query['excluded_ids']
    require((source is None and days is None) or isinstance(source, str) and source, 'invalid source document')
    require(bans == [] or identifiers(bans), 'invalid exclusions')
    allowed = days < day if days is not None else np.ones(len(positions), dtype=bool)
    for key in (query['id'], source, *bans):
        if key in positions:
            allowed[positions[key]] = False
    return np.flatnonzero(allowed)


def search(index, digest, directory, output, depth=10):
    """Publish the private result file only after all query records and vectors agree."""
    require(positive(depth) and depth <= 1000, 'depth must be between 1 and 1000')
    if os.path.lexists(output):
        raise FileExistsError('result path already exists')
    rows, positions, tie, panel, source, days = _open(index, digest)
    ids = list(positions)
    projected = _matrix(directory / 'k1-queries.npy', '<f4', 2)
    require(projected.shape[1] == rows.shape[1], 'query and document widths differ')
    seen = set()
    empty = 0
    queries = records(directory / 'queries.jsonl')
    with NamedTemporaryFile(dir=output.parent, mode='w', encoding='utf-8') as f:
        for query, vector in zip(queries, projected, strict=True):
            day = _fields(query, panel, source, query=True)
            require(query['id'] not in seen, 'duplicate query ID')
            seen.add(query['id'])
            active = _eligible(query, day, positions, days)
            norm = np.linalg.norm(vector)
            require(np.isfinite(norm) and norm > 0, 'nonfinite or zero query')
            hits = []
            if len(active):
                scores, order = packed.search(rows, vector / norm, active, tie)
                hits = [(ids[i], float(scores[i])) for i in order[:depth]]
            else:
                empty += 1
            print(json.dumps(dict(id=query['id'], hits=hits), allow_nan=False), file=f)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, output)
    return dict(queries=len(seen), documents=len(positions), depth=depth, empty=empty)


def example():
    docs, queries, _, vectors, states, offsets = packed.fixed.example()
    with TemporaryDirectory() as root:
        where = Path(root)
        with TemporaryDirectory(dir=root) as source:
            src = Path(source)
            (src / 'documents.jsonl').write_text(''.join(json.dumps(d) + '\n' for d in docs))
            np.save(src / 'k2-documents.npy', states)
            np.save(src / 'k2-offsets.npy', offsets)
            digest = build('plain', src, where / 'index')
        for q in queries:
            del q['positive_ids']
        (where / 'queries.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in queries))
        np.save(where / 'k1-queries.npy', vectors)
        out = where / 'hits.jsonl'
        counts = search(where / 'index', digest, where, out, 3)
        return dict(constructed=True, **counts, results=list(records(out)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('example')
    create = commands.add_parser('build')
    create.add_argument('panel', choices=('plain', 'dated'))
    create.add_argument('documents', type=Path)
    create.add_argument('index', type=Path)
    create.add_argument('--precision', choices=PROFILES, default='P32')
    run = commands.add_parser('search')
    run.add_argument('index', type=Path)
    run.add_argument('sha256')
    run.add_argument('queries', type=Path)
    run.add_argument('output', type=Path)
    run.add_argument('--depth', type=int, default=10)
    args = parser.parse_args()
    try:
        if args.operation == 'build':
            print(build(args.panel, args.documents, args.index, args.precision))
        elif args.operation == 'search':
            print(json.dumps(search(args.index, args.sha256, args.queries, args.output, args.depth)))
        else:
            print(json.dumps(example(), indent=2))
    except (OSError, EOFError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
