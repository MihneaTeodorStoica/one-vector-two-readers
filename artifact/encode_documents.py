"""Encode a small user-supplied collection for the scaled CPU experiment.

HF_HUB_OFFLINE=1 python -IB artifact/encode_documents.py DATA_DIRECTORY OUTPUT.npz
The local GTE snapshot must already include the released safetensors weights.
"""

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np


# The revision name alone does not authenticate a manually populated cache.
_GTE_FILES = {
    'config.json': '8ba54dc3d35d7194f5178a4194b649f146753e02dabd22bdca5c5cbac15069ed',
    'model.safetensors': '3e85899d5728cb7de79781c0c3acfb91ccef9f875f1f7e0b3c9f3dd4b6a724ba',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'tokenizer.json': '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30',
    'tokenizer_config.json': '9654072f7c873161814043cf08cb5ed72f71d0b935abcd4e267935cb34352c21',
}


class InputError(ValueError):
    """Only fixed, non-identifying messages are suitable for the CLI."""


def unique_fields(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise InputError('duplicate JSON key')
    return row


def load_inputs(directory):
    """Keep file order and hash exactly the bytes parsed, including line endings."""
    splits, hashes = {}, {}
    for role in ('documents', 'queries'):
        fields = {'id', 'text'} if role == 'documents' else {'id', 'text', 'positive_id'}
        ids, wording = set(), set()
        for split in ('train', 'dev'):
            name = f'{split}.{role}.jsonl'
            rows = []
            digest = hashlib.sha256()
            with (directory / name).open('rb') as stream:
                for line in stream:
                    digest.update(line)
                    row = json.loads(line.decode('utf-8'), object_pairs_hook=unique_fields)
                    if (not isinstance(row, dict) or row.keys() != fields
                            or not all(isinstance(value, str) for value in row.values())):
                        raise InputError('wrong fields or value types for collection role')
                    key = row['id']
                    canonical = unicodedata.normalize('NFKC', key).casefold()
                    if not key or not key.isprintable() or key.strip() != key or canonical in ids:
                        raise InputError('blank, ambiguous or duplicate ID within or across splits')
                    ids.add(canonical)
                    text = row['text']
                    words = ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))
                    if not words or '\x00' in text or re.search(r'[\ud800-\udfff]', text):
                        raise InputError('empty or invalid text')
                    if words in wording:
                        raise InputError('duplicate normalized wording within or across splits')
                    wording.add(words)
                    rows.append(row)
            if len(rows) < 2:
                raise InputError('each split needs at least two documents and two queries')
            hashes[name] = digest.hexdigest()
            splits.setdefault(split, {})[role] = rows
            if role == 'queries':
                index = {doc['id']: i for i, doc in enumerate(splits[split]['documents'])}
                if any(row['positive_id'] not in index for row in rows):
                    raise InputError('positive ID must exactly match a document in the same split')
                splits[split]['targets'] = np.array([index[row['positive_id']] for row in rows], dtype=np.int64)
    return splits, hashes


def native_encoder():
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        raise InputError('set HF_HUB_OFFLINE=1; this command never downloads a model')
    os.environ.update(TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='', HF_HUB_DISABLE_TELEMETRY='1',
                      HF_HUB_DISABLE_PROGRESS_BARS='1', TRANSFORMERS_VERBOSITY='error')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'studies' / 'phase2'))
    try:
        from encoding import NativeEncoder, SPECS, digest
    finally:
        del sys.path[0]
    from transformers.utils import cached_file, is_safetensors_available

    spec = SPECS['gte']
    if Path(spec.model_id).is_dir() or not is_safetensors_available():
        raise InputError('require cached GTE safetensors, not a local model directory or pickle')
    # NativeEncoder uses the default Transformers cache and prefers safetensors.
    # Require that file before constructing it, so a bin-only snapshot cannot load.
    try:
        weights = cached_file(spec.model_id, 'model.safetensors', revision=spec.revision, local_files_only=True)
    except OSError:
        raise InputError('pinned GTE safetensors are missing from the offline cache') from None
    snapshot = Path(weights).parent
    if snapshot.name != spec.revision or not all((snapshot / name).is_file() for name in _GTE_FILES):
        raise InputError('incomplete or mismatched GTE snapshot')
    files = {name: digest(snapshot / name) for name in _GTE_FILES}
    if files != _GTE_FILES or (snapshot / 'added_tokens.json').exists():
        raise InputError('unexpected GTE snapshot contents')
    return NativeEncoder('gte', device='cpu', precision='fp32'), files


def encode_blocks(encoder, rows, role):
    sequences, sizes = [], []
    for row in rows:
        tokens = encoder.content_ids(row['text'])
        blocks = encoder.sequences(tokens, role, query_length_policy='full_native_blocks')
        counts = list(map(len, blocks))
        if not counts or min(counts) < 1 or sum(counts) != len(tokens):
            raise InputError('empty tokenization or incomplete native blocks')
        sequences.extend(blocks)
        sizes.append(counts)
    return encoder.frozen_vectors(sequences, role, batch_size=1).numpy(), sizes


def block_axis(rows, encoded):
    vectors, sizes = encoded
    counts = np.array([n for group in sizes for n in group], dtype=np.int64)
    if (len(rows) != len(sizes) or not all(sizes) or (counts <= 0).any()
            or vectors.dtype != np.float32 or vectors.ndim != 2 or len(vectors) != len(counts)
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5, rtol=0)):
        raise InputError('invalid native block counts, axes or unit vectors')
    offsets = np.cumsum([0, *map(len, sizes)], dtype=np.int64)
    return vectors, counts, offsets


def pack_split(data, document_blocks, query_blocks):
    leaves, counts, offsets = block_axis(data['documents'], document_blocks)
    blocks, weights, starts = block_axis(data['queries'], query_blocks)
    if leaves.shape[1] != blocks.shape[1]:
        raise InputError('document and query dimensions differ')
    pooled = np.add.reduceat(blocks * weights[:, None], starts[:-1], axis=0)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if (norms == 0).any():
        raise InputError('a pooled query has no direction')
    arrays = {'leaves': leaves, 'counts': counts, 'offsets': offsets,
              'document_ids': np.array([row['id'] for row in data['documents']]),
              'queries': (pooled / norms).astype(np.float32),
              'query_ids': np.array([row['id'] for row in data['queries']]), 'targets': data['targets']}
    stats = {'documents': len(offsets) - 1, 'queries': len(starts) - 1,
             'document_leaves': len(leaves), 'query_blocks': len(blocks),
             'multi_leaf_documents': int((np.diff(offsets) > 1).sum()),
             'multi_block_queries': int((np.diff(starts) > 1).sum()),
             'document_content_tokens': int(counts.sum()), 'query_content_tokens': int(weights.sum()),
             'truncated_tokens': 0}
    return arrays, stats


def run(directory, output):
    if output.suffix != '.npz' or output.exists() or output.is_symlink():
        raise InputError('output must be a new .npz file')
    splits, hashes = load_inputs(directory)
    encoder, files = native_encoder()
    arrays, stats = {}, {}
    for split, data in splits.items():
        docs = encode_blocks(encoder, data['documents'], 'document')
        if split == 'train' and len(docs[0]) == len(data['documents']):
            raise InputError('train needs at least one multi-leaf document')
        queries = encode_blocks(encoder, data['queries'], 'query')
        values, stats[split] = pack_split(data, docs, queries)
        arrays.update({f'{split}_{name}': value for name, value in values.items()})
    # The archive contains private IDs. Create it exclusively and hash the same file.
    with os.fdopen(os.open(output, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600), 'w+b') as stream:
        np.savez(stream, allow_pickle=False, **arrays)
        stream.seek(0)
        output_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'experiment': 'scaled CPU experiment on user-supplied data; not a published result',
            'model': encoder.spec.model_id, 'revision': encoder.spec.revision, 'precision': 'fp32',
            'dimension': encoder.dimension, 'document_content_limit': encoder.leaf_content,
            'query_content_limit': encoder.spec.max_total - 2 - len(encoder.prefix_ids['query']),
            'query_pooling': 'normalized content-count-weighted sum of unit native blocks',
            'splits': stats, 'input_sha256': hashes, 'model_sha256': files, 'output_sha256': output_hash}


if __name__ == '__main__':
    if sys.argv[1:] in (['-h'], ['--help']):
        print(__doc__)
    elif len(sys.argv) != 3:
        sys.exit('usage: python -IB artifact/encode_documents.py DATA_DIRECTORY OUTPUT.npz')
    else:
        try:
            print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True))
        except InputError as error:
            sys.exit(str(error))
        except (json.JSONDecodeError, UnicodeError):
            sys.exit('invalid UTF-8 JSONL input')
        except (ImportError, OSError, RuntimeError, ValueError, FloatingPointError):
            sys.exit('encoding failed; check the files, dependencies and pinned offline GTE snapshot')
