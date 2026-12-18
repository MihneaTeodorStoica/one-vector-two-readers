"""Build and query a small private text index, without labels or training.

HF_HUB_OFFLINE=1 python -IB artifact/search_text.py build plain DOCUMENTS.jsonl NEW_INDEX
HF_HUB_OFFLINE=1 python -IB artifact/search_text.py search INDEX SHA256 QUERIES.jsonl NEW_HITS.jsonl

Use the pinned GTE snapshot in a trusted, read-only local cache. Each input
row needs id and text. Dated collections also need date and queries must
identify their source_document_id. Build prints the digest of text.json;
keep this value separately. Search prints counts, never hits. This is the
unfitted weighted control, not the paper's fitted segment representation.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import encode_documents as native
import search_packed as packed
from training_exposure import identifiers, parse, require


SCHEMA = 'offline_gte_mean/1'


def _key(value):
    require(isinstance(value, str) and value and value.isprintable() and value.strip() == value,
            'invalid identifier')
    return unicodedata.normalize('NFKC', value).casefold()


def _read(path, panel, *, queries=False, source=None):
    """Keep the encoder's text inputs separate from the metadata written to disk."""
    seen, meta, bodies = set(), [], []
    with path.open('rb') as stream:
        for raw in stream:
            row = parse(raw.decode('utf-8'))
            require(isinstance(row, dict), 'expected a record')
            text = row.pop('text', None)
            require(isinstance(text, str) and text.strip() and not re.search(r'[\x00\ud800-\udfff]', text),
                    'invalid text')
            if not meta and not queries and 'source' in row:
                source = row['source']
                _key(source)
            if queries:
                linked = row.setdefault('source_document_id', None)
                if linked is not None:
                    _key(linked)
                require(panel == 'plain' or linked is not None, 'dated query needs a source document')
                bans = row.setdefault('excluded_ids', [])
                require(bans == [] or identifiers(bans), 'invalid exclusions')
                for key in bans:
                    _key(key)
            packed._fields(row, panel, source, query=queries)
            normalized = _key(row['id'])
            require(normalized not in seen, 'ambiguous or duplicate ID')
            seen.add(normalized)
            meta.append(row)
            bodies.append({'text': text})
    require(meta, 'empty input')
    return meta, bodies


def _rows(path, metadata):
    with path.open('x', encoding='utf-8') as stream:
        for row in metadata:
            print(json.dumps(row, allow_nan=False), file=stream)


def _documents(directory, metadata, encoded):
    import torch
    from state_controls import compose

    leaves, counts, offsets = native.block_axis(metadata, encoded)
    x, w = torch.from_numpy(leaves), torch.from_numpy(counts)
    docs = [{'leaves': x[a:b], 'counts': w[a:b]} for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    # The released control partitions whole leaves, weighting each by its
    # content count. Packed search will renormalize *after* FP16 rounding.
    states, starts = compose(docs, 2)
    np.save(directory / 'k2-documents.npy', states.astype('<f2'), allow_pickle=False)
    np.save(directory / 'k2-offsets.npy', starts, allow_pickle=False)
    _rows(directory / 'documents.jsonl', metadata)
    return dict(documents=len(docs), tokens=int(counts.sum()), blocks=len(leaves), segments=len(states))


def _queries(directory, metadata, encoded):
    blocks, weights, starts = native.block_axis(metadata, encoded)
    pooled = np.add.reduceat(blocks * weights[:, None], starts[:-1], axis=0)
    lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
    require((lengths > 0).all(), 'a pooled query has no direction')
    pooled /= lengths
    np.save(directory / 'k1-queries.npy', pooled.astype('<f4'), allow_pickle=False)
    _rows(directory / 'queries.jsonl', metadata)
    return dict(tokens=int(weights.sum()), blocks=len(blocks))


def _encoder():
    encoder, files = native.native_encoder()
    binding = dict(model=encoder.spec.model_id, revision=encoder.spec.revision, files=files,
                   dimension=encoder.dimension, document_limit=encoder.leaf_content,
                   query_limit=encoder.spec.max_total - 2 - len(encoder.prefix_ids['query']))
    return encoder, binding


def _seal(index, receipt):
    payload = (json.dumps(receipt, sort_keys=True, allow_nan=False) + '\n').encode()
    with (index / 'text.json').open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(payload).hexdigest()


def _receipt(index, digest):
    payload = (index / 'text.json').read_bytes()
    require(hashlib.sha256(payload).hexdigest() == digest, 'text index digest mismatch')
    item = parse(payload)
    require(isinstance(item, dict) and set(item) == {'schema', 'panel', 'source', 'encoder', 'manifest', 'counts'}
            and item['schema'] == SCHEMA and item['panel'] in ('plain', 'dated'), 'unknown text recipe')
    return item


def build(panel, documents, index, precision='P32'):
    if os.path.lexists(index):
        raise native.InputError('use a new index directory')
    metadata, bodies = _read(documents, panel)
    encoder, binding = _encoder()
    with TemporaryDirectory(dir=index.parent) as tmp:
        directory = Path(tmp)
        counts = _documents(directory, metadata, native.encode_blocks(encoder, bodies, 'document'))
        manifest = packed.build(panel, directory, index, precision)
    return _seal(index, dict(schema=SCHEMA, panel=panel, source=metadata[0].get('source'),
                             encoder=binding, manifest=manifest, counts=counts))


def search(index, digest, queries, output, depth=10):
    if os.path.lexists(output):
        raise native.InputError('use a new result file')
    if type(depth) is not int or not 1 <= depth <= 1000:
        raise native.InputError('depth must be between 1 and 1000')
    receipt = _receipt(index, digest)
    metadata, bodies = _read(queries, receipt['panel'], queries=True, source=receipt['source'])
    encoder, binding = _encoder()
    require(binding == receipt['encoder'], 'different encoder recipe')
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)
        counts = _queries(directory, metadata, native.encode_blocks(encoder, bodies, 'query'))
        return counts | packed.search(index, receipt['manifest'], directory, output, depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='operation', required=True)
    create = commands.add_parser('build')
    create.add_argument('panel', choices=('plain', 'dated'))
    create.add_argument('documents', type=Path)
    create.add_argument('index', type=Path)
    create.add_argument('--precision', choices=packed.PROFILES, default='P32')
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
        else:
            print(json.dumps(search(args.index, args.sha256, args.queries, args.output, args.depth)))
    except native.InputError as error:
        parser.error(str(error))
    except (OSError, EOFError, ValueError, KeyError, TypeError, ArithmeticError, ImportError, RuntimeError):
        # Do not let a path, encoder exception or malformed row disclose text or IDs.
        parser.error('check the offline model, input records, index digest and output locations')


if __name__ == '__main__':
    main()
