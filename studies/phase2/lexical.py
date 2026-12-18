"""Full-native, scoring-only BM25S baseline; never a fitting input or one-vector index.

API / CLI (paths are relative to the repository root, not the config file)::

    build_index(config_or_json_path, stop_after_chunks=None)
    evaluation_binding(config_or_json_path)  # metadata only; never opens queries
    score(config_or_json_path)
    configuration_schema()
    python studies/phase2/lexical.py {build,binding,score} CONFIG.json
    python studies/phase2/lexical.py build CONFIG.json --stop-after-chunks 2
    python studies/phase2/lexical.py schema

``schema`` describes every accepted config, freeze, and permit field. A build
always resumes its exact authenticated namespace; different inputs/code/config
require another index_directory. Published outputs are immutable and verified on
reuse. ``stop_after_chunks`` counts newly committed tokenization chunks, not rows.
Build/score return the published manifest plus its path/hash and measured current
directory bytes; a deliberately paused build returns its incomplete build state.

Only one bounded chunk of source texts/local token IDs is materialized. Global
vocabulary and document-ID metadata remain in RAM; integer token streams live in
reusable mmap-able chunks. BM25S itself constructs the full global sparse index
(not independent shard indexes): its construction arrays are O(unique document-
term pairs), so peak RAM is measured, NOT claimed to be bounded by chunk size.
BM25S 0.3.16's fixed defaults are k1=1.5, b=.75, lucene TF/IDF (not Lucene's
separate engine default k1=1.2). No tuning, stemming exceptions, query truncation,
query deduplication, ANN, reranking, or training occurs. Repeated query terms
contribute repeatedly, exactly as BM25S get_scores_from_ids implements.

Confirmation requires external, SHA-pinned prospective freeze AND permit files.
Use ``binding`` to obtain their exact binding without reading query bytes. Freeze
shape: {schema_version:1, kind:'phase2_lexical_prospective_freeze',
frozen_at_utc:ISO8601, binding:<binding result>}. Permit shape: {schema_version:1,
kind:'phase2_lexical_confirmation_permit', issued_at_utc:ISO8601, authorized:true,
freeze_sha256:<freeze file hash>, binding_sha256:<canonical binding hash>}.
The binding fixes query/corpus/index/code identities, candidate, full denominator,
output directory, and query-macro primary endpoint. This is a fail-closed local
protocol, not a claim that timestamps or file hashes establish external approval.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import unicodedata

# Import the locked numerical environment BEFORE appending the optional packages.
# local/deps also contains numpy/scipy wheels that must never shadow these imports.
import numpy as np
import scipy

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
DEPS = BASE / 'local/deps'
if str(DEPS) not in sys.path:
    sys.path.append(str(DEPS))
import bm25s
import Stemmer

TOKEN_PATTERN = r'(?u)\b\w\w+\b'
PARAMETERS = {'k1': 1.5, 'b': 0.75, 'delta': 0.5, 'method': 'lucene',
              'idf_method': 'lucene', 'dtype': 'float32', 'int_dtype': 'int32',
              'backend': 'numpy', 'csc_backend': 'scipy', 'auto_compile': False}
DEFAULTS = {'candidate': 'bm25s_lucene_english', 'chunk_documents': 128,
            'chunk_characters': 8 << 20, 'query_role': 'dev',
            'primary_endpoint': 'nDCG@10'}
BUILD_REQUIRED = ('corpus_path', 'corpus_manifest', 'corpus_manifest_sha256', 'index_directory')
SCORE_REQUIRED = ('query_path', 'output_directory')
AUTH_FIELDS = ('freeze_path', 'freeze_sha256', 'permit_path', 'permit_sha256')
CONFIG_KEYS = set(DEFAULTS) | set(BUILD_REQUIRED) | set(SCORE_REQUIRED) | set(AUTH_FIELDS)
BM25_FILES = {'data.csc.index.npy', 'indices.csc.index.npy', 'indptr.csc.index.npy',
              'vocab.index.json', 'params.index.json', 'documents.jsonl'}
CHUNK_FILES = {'tokens.npy', 'offsets.npy', 'documents.jsonl', 'vocabulary.json'}
PRIMARY_ENDPOINTS = ('nDCG@10', 'RR@100', 'R@10', 'R@100', 'R@1000')
CANDIDATE_POLICY = ('complete native axis; same-source, query-ID/self/source-document and explicit exclusions; '
                    'strict candidate.date < query.date for dated tasks; masks BEFORE top1000; every positive retained')


def _sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _object_sha256(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    _fsync_directory(path.parent)


def _load_json(path):
    with Path(path).open(encoding='utf-8') as handle:
        return json.load(handle)


def _path(value, *, output=False):
    if not isinstance(value, str) or not value:
        raise ValueError('Paths must be explicit nonempty strings')
    path = Path(value)
    path = (path if path.is_absolute() else ROOT / path).resolve()
    if output and (not path.is_relative_to(BASE) or path == BASE or path.is_relative_to(DEPS)):
        raise ValueError('Lexical outputs must be isolated under studies/phase2, outside local/deps')
    return path


def _config(value, scoring=False):
    provenance = {'kind': 'callable_config'}
    if isinstance(value, (str, Path)):
        path = _path(str(value))
        provenance = {'path': str(path), 'sha256': _sha256(path)}
        value = _load_json(path)
    if not isinstance(value, dict) or set(value) - CONFIG_KEYS:
        raise ValueError(f'Unknown lexical config fields: {sorted(set(value) - CONFIG_KEYS) if isinstance(value, dict) else value}')
    cfg = DEFAULTS | value
    for key in BUILD_REQUIRED + (SCORE_REQUIRED if scoring else ()):
        if key not in cfg:
            raise ValueError(f'Missing explicit lexical config field: {key}')
    for key in ('corpus_manifest_sha256', 'freeze_sha256', 'permit_sha256'):
        if key in cfg and not _is_sha256(cfg[key]):
            raise ValueError(f'Invalid SHA256 config field: {key}')
    for key in ('chunk_documents', 'chunk_characters'):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if not isinstance(cfg['candidate'], str) or not cfg['candidate'].strip():
        raise ValueError('candidate must be a nonempty fixed candidate name')
    if cfg['query_role'] not in ('dev', 'confirmation') or cfg['primary_endpoint'] not in PRIMARY_ENDPOINTS:
        raise ValueError('Unsupported native query role or primary endpoint')
    for key in ('corpus_path', 'corpus_manifest', 'index_directory', 'query_path', 'output_directory', 'freeze_path', 'permit_path'):
        if key in cfg:
            cfg[key] = str(_path(cfg[key], output=key in ('index_directory', 'output_directory')))
    for key in ('freeze_path', 'permit_path'):
        if key in cfg:
            authorization_path = Path(cfg[key])
            if authorization_path.suffix != '.json':
                raise ValueError('Freeze/permit must be separate JSON authorization artifacts, never query JSONL')
            if 'query_path' in cfg:
                query_path = Path(cfg['query_path'])
                if authorization_path == query_path or (authorization_path.exists() and query_path.exists()
                                                        and authorization_path.samefile(query_path)):
                    raise ValueError('An authorization artifact cannot alias the native query file')
    if 'freeze_path' in cfg and 'permit_path' in cfg and cfg['freeze_path'] == cfg['permit_path']:
        raise ValueError('Freeze and permit must be independently pinned artifacts')
    index = Path(cfg['index_directory'])
    corpus = Path(cfg['corpus_path'])
    manifest = Path(cfg['corpus_manifest'])
    if any(path.is_relative_to(index) or index == path for path in (corpus, manifest)):
        raise ValueError('Index directory cannot contain its source inputs')
    if 'output_directory' in cfg:
        output = Path(cfg['output_directory'])
        protected = [index, corpus, manifest] + [Path(cfg[k]) for k in ('query_path', 'freeze_path', 'permit_path') if k in cfg]
        if any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected):
            raise ValueError('Output directory overlaps an index or immutable input')
    return cfg, provenance


def _runtime_identity():
    for package in (np, scipy):
        if Path(package.__file__).resolve().is_relative_to(DEPS):
            raise RuntimeError('Optional dependency directory shadowed the locked numerical environment')
    if bm25s.__version__ != '0.3.16' or importlib.metadata.version('PyStemmer') != '3.1.0':
        raise RuntimeError('This lexical protocol requires bm25s 0.3.16 and PyStemmer 3.1.0')
    package_root = Path(bm25s.__file__).resolve().parent
    bm25_code = {str(path.relative_to(package_root)): _sha256(path)
                 for path in sorted(package_root.rglob('*.py'))}
    return {'lexical_code_sha256': _sha256(Path(__file__)),
            'native_code_sha256': _sha256(BASE / 'native.py'),
            'bm25s': {'version': bm25s.__version__, 'path': str(package_root), 'python_code_sha256': _object_sha256(bm25_code)},
            'PyStemmer': {'version': importlib.metadata.version('PyStemmer'),
                          'path': str(Path(Stemmer.__file__).resolve()), 'binary_sha256': _sha256(Stemmer.__file__)},
            'numpy': {'version': np.__version__, 'path': str(Path(np.__file__).resolve())},
            'scipy': {'version': scipy.__version__, 'path': str(Path(scipy.__file__).resolve())},
            'ir_measures_version': importlib.metadata.version('ir_measures'),
            'pytrec_eval_terrier_version': importlib.metadata.version('pytrec_eval_terrier'),
            'python': sys.version, 'unicode_version': unicodedata.unidata_version}


def _tokenizer_identity():
    return {'implementation': 'bm25s.tokenize', 'lower': True, 'token_pattern': TOKEN_PATTERN,
            'stopwords': 'bm25s english, removed BEFORE stemming',
            'stopwords_sha256': _object_sha256(sorted(bm25s.tokenization.STOPWORDS_EN)),
            'stemmer': 'PyStemmer Snowball english', 'allow_empty': True,
            'document_policy': 'all ordinary document text; no nested queries, labels or truncation',
            'query_policy': 'all ordinary independent query text; no truncation; repeated terms contribute repeatedly',
            'vocabulary_order': 'sorted new stem strings per source-order chunk',
            'empty_or_oov_query': 'zero scores over the full candidate axis; native exact ties'}


def _artifact(manifest, path):
    matches = [entry for entry in manifest.get('artifacts', [])
               if _path(entry['path']) == path]
    if len(matches) != 1:
        raise ValueError(f'Input is not a unique explicitly bound native manifest artifact: {path}')
    entry = matches[0]
    if not _is_sha256(entry.get('sha256')) or type(entry.get('rows')) is not int or entry['rows'] < 1:
        raise ValueError('Invalid native artifact hash or complete row count')
    if type(entry.get('bytes')) is not int or entry['bytes'] < 1:
        raise ValueError('Invalid native artifact byte count')
    return entry


def _bind_corpus(cfg):
    started = time.perf_counter()
    manifest_path = Path(cfg['corpus_manifest'])
    if _sha256(manifest_path) != cfg['corpus_manifest_sha256']:
        raise ValueError('Native corpus manifest changed from the explicit config binding')
    manifest = _load_json(manifest_path)
    if (manifest.get('role') != 'complete_native_scoring_only' or manifest.get('fit_admission') is not False
            or manifest.get('audit_filtered') is not False or manifest.get('ready_for_native_scoring') is not True):
        raise ValueError('Only complete, scoring-only, ready native corpus exports are admitted')
    for field in ('missing_native_positive_ids', 'embedded_positive_text_conflicts',
                  'cross_split_query_id_overlap', 'nonprior_native_positive_dates'):
        if manifest.get(field):
            raise ValueError(f'Native manifest reports unresolved {field}')
    source = manifest.get('source')
    if not isinstance(source, str) or not source:
        raise ValueError('Native corpus manifest lacks its source')
    corpus = Path(cfg['corpus_path'])
    if corpus.name != 'corpus.documents.jsonl':
        raise ValueError('Explicit native corpus path must select corpus.documents.jsonl')
    artifact = _artifact(manifest, corpus)
    if artifact['rows'] != manifest.get('candidate_corpus_documents'):
        raise ValueError('Native corpus artifact is not the complete candidate axis')
    if corpus.stat().st_size != artifact['bytes'] or _sha256(corpus) != artifact['sha256']:
        raise ValueError('Native corpus bytes changed or are incomplete')
    identity = {'schema_version': 1, 'kind': 'phase2_full_native_bm25s', 'candidate': cfg['candidate'],
                'index_directory': cfg['index_directory'], 'corpus_path': cfg['corpus_path'],
                'corpus_manifest': cfg['corpus_manifest'], 'corpus_manifest_sha256': cfg['corpus_manifest_sha256'],
                'corpus_sha256': artifact['sha256'], 'corpus_bytes': artifact['bytes'],
                'corpus_documents': artifact['rows'], 'source': source,
                'chunk_documents': cfg['chunk_documents'], 'chunk_characters': cfg['chunk_characters'],
                'parameters': PARAMETERS, 'tokenizer': _tokenizer_identity(), 'implementation': _runtime_identity(),
                'candidate_policy': CANDIDATE_POLICY, 'storage_class': 'full sparse lexical higher-storage baseline; NOT one vector'}
    return manifest, identity, time.perf_counter() - started


@contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another lexical writer holds {path}') from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _file_record(directory, name):
    path = directory / name
    return {'file': name, 'bytes': path.stat().st_size, 'sha256': _sha256(path)}


def _verify_files(directory, entries, expected):
    if not isinstance(entries, list) or {e.get('file') for e in entries} != set(expected) or len(entries) != len(expected):
        raise ValueError('Committed lexical artifact set differs from the required complete set')
    for entry in entries:
        name = entry['file']
        path = directory / name
        if Path(name).is_absolute() or '..' in Path(name).parts or path.is_symlink():
            raise ValueError('Unsafe lexical artifact path')
        if path.stat().st_size != entry['bytes'] or _sha256(path) != entry['sha256']:
            raise ValueError(f'Committed lexical artifact changed: {path}')


def _tree_bytes(directory):
    return sum(path.stat().st_size for path in directory.rglob('*') if path.is_file())


def _peak_rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _iso_date(value, label):
    if not isinstance(value, str):
        raise ValueError(f'Missing ISO date: {label}')
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError(f'Noncanonical ISO date: {label}')
    return parsed.toordinal()


def _document_metadata(row, source):
    if (not isinstance(row.get('id'), str) or not row['id'] or row.get('source') != source
            or row.get('role') != 'native_candidate_only' or row.get('fit_admission') is not False
            or row.get('eligible_for_native_candidates') is not True):
        raise ValueError('Invalid or fitting-admitted native candidate record')
    text = row.get('text')
    if not isinstance(text, str) or hashlib.sha256(text.encode('utf-8')).hexdigest() != row.get('text_sha256'):
        raise ValueError(f'Native document text/hash differs: {row["id"]}')
    metadata = {key: row[key] for key in ('id', 'source', 'text_sha256', 'role', 'fit_admission',
                                          'eligible_for_native_candidates')}
    for key in ('upstream_id', 'group', 'split', 'date'):
        if key in row:
            metadata[key] = row[key]
    if source == 'ecthr_pcr' or 'date' in metadata:
        _iso_date(metadata.get('date'), row['id'])
    return metadata


def _tokenize(texts):
    return bm25s.tokenize(texts, lower=True, token_pattern=TOKEN_PATTERN, stopwords='english',
                          stemmer=Stemmer.Stemmer('english'), return_ids=True,
                          show_progress=False, allow_empty=True)


def _chunk_receipt(directory, expected_hash, identity_hash, ordinal, previous, rows, offset, vocab_size):
    if directory.is_symlink():
        raise ValueError('Symlinked lexical checkpoint directory')
    receipt_path = directory / 'receipt.json'
    if expected_hash is not None and _sha256(receipt_path) != expected_hash:
        raise ValueError('Tokenization checkpoint receipt changed')
    receipt = _load_json(receipt_path)
    expected = {'identity_sha256': identity_hash, 'ordinal': ordinal, 'previous_receipt_sha256': previous,
                'start_document': rows, 'source_start': offset, 'vocabulary_start': vocab_size}
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError('Tokenization checkpoint is unbound, reordered, or belongs to another build')
    _verify_files(directory, receipt['artifacts'], CHUNK_FILES)
    return receipt


def _restore_chunks(directory, state, identity):
    vocabulary, seen = {}, set()
    rows, offset, previous = 0, 0, None
    restored = []
    while True:
        ordinal = len(restored)
        chunk = directory / 'chunks' / f'{ordinal:06d}'
        listed = ordinal < len(state['chunks'])
        if not listed and not chunk.exists():
            break
        expected_hash = state['chunks'][ordinal]['receipt_sha256'] if listed else None
        if listed and state['chunks'][ordinal]['directory'] != f'chunks/{ordinal:06d}':
            raise ValueError('Invalid committed tokenization checkpoint order')
        receipt = _chunk_receipt(chunk, expected_hash, state['identity_sha256'], ordinal, previous,
                                 rows, offset, len(vocabulary))
        additions = _load_json(chunk / 'vocabulary.json')
        if not isinstance(additions, list) or not all(isinstance(word, str) and word for word in additions):
            raise ValueError('Invalid checkpoint vocabulary')
        for word in additions:
            if word in vocabulary:
                raise ValueError('Checkpoint vocabulary duplicates an existing stem')
            vocabulary[word] = len(vocabulary)
        offsets = np.load(chunk / 'offsets.npy', mmap_mode='r', allow_pickle=False)
        tokens = np.load(chunk / 'tokens.npy', mmap_mode='r', allow_pickle=False)
        count = receipt['documents']
        if (type(count) is not int or count < 1 or offsets.dtype != np.int64 or tokens.dtype != np.int32
                or offsets.shape != (count + 1,) or tokens.ndim != 1 or offsets[0] != 0
                or offsets[-1] != len(tokens) or np.any(offsets[1:] < offsets[:-1])
                or receipt['tokens'] != len(tokens) or receipt['vocabulary_end'] != len(vocabulary)):
            raise ValueError('Invalid tokenization checkpoint axis')
        if tokens.size and (int(tokens.min()) < 0 or int(tokens.max()) >= len(vocabulary)):
            raise ValueError('Checkpoint token ID is outside its vocabulary')
        observed = 0
        with (chunk / 'documents.jsonl').open(encoding='utf-8') as handle:
            for line in handle:
                metadata = json.loads(line)
                if metadata['id'] in seen or metadata['source'] != identity['source']:
                    raise ValueError('Duplicate or cross-source checkpoint document')
                seen.add(metadata['id'])
                observed += 1
        if observed != count or receipt['source_end'] <= offset or receipt['source_end'] > identity['corpus_bytes']:
            raise ValueError('Invalid checkpoint document count or source byte range')
        rows += count
        if rows > identity['corpus_documents']:
            raise ValueError('Checkpoint exceeds the full native candidate count')
        offset = receipt['source_end']
        previous = _sha256(chunk / 'receipt.json')
        restored.append({'directory': f'chunks/{ordinal:06d}', 'receipt_sha256': previous, 'receipt': receipt})
    state['chunks'] = [{key: value for key, value in entry.items() if key != 'receipt'} for entry in restored]
    return vocabulary, seen, rows, offset, restored


def _write_chunk(directory, texts, metadata, vocabulary, identity_hash, ordinal, previous,
                 start_document, source_start, source_end, source_hash, io_seconds, decode_seconds):
    started = time.perf_counter()
    tokenized = _tokenize(texts)
    vocabulary_start = len(vocabulary)
    additions = sorted(word for word in tokenized.vocab if word not in vocabulary)
    if len(vocabulary) + len(additions) >= np.iinfo(np.int32).max:
        raise ValueError('BM25 vocabulary exceeds the fixed int32 token-ID protocol')
    for word in additions:
        vocabulary[word] = len(vocabulary)
    translation = np.empty(len(tokenized.vocab), dtype=np.int32)
    for word, local_id in tokenized.vocab.items():
        translation[local_id] = vocabulary[word]
    ids = [translation[np.asarray(row, dtype=np.int64)] for row in tokenized.ids]
    token_seconds = time.perf_counter() - started
    save_start = time.perf_counter()
    parent = directory / 'chunks'
    parent.mkdir(exist_ok=True)
    temporary = parent / f'.{ordinal:06d}.partial'
    if temporary.is_symlink():
        raise ValueError('Symlinked partial tokenization checkpoint')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    flat = np.concatenate(ids) if ids else np.empty(0, dtype=np.int32)
    offsets = np.cumsum([0] + [len(row) for row in ids], dtype=np.int64)
    for name, array in (('tokens.npy', flat), ('offsets.npy', offsets)):
        with (temporary / name).open('wb') as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
    with (temporary / 'documents.jsonl').open('w', encoding='utf-8') as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
        handle.flush()
        os.fsync(handle.fileno())
    _save_json(temporary / 'vocabulary.json', additions)
    receipt = {'identity_sha256': identity_hash, 'ordinal': ordinal, 'previous_receipt_sha256': previous,
               'start_document': start_document, 'documents': len(metadata),
               'source_start': source_start, 'source_end': source_end, 'source_range_sha256': source_hash,
               'tokens': len(flat), 'vocabulary_start': vocabulary_start, 'vocabulary_end': len(vocabulary),
               'artifacts': [_file_record(temporary, name) for name in sorted(CHUNK_FILES)],
               'source_io_seconds': io_seconds, 'decode_validate_seconds': decode_seconds,
               'tokenization_seconds': token_seconds, 'chunk_save_seconds': time.perf_counter() - save_start,
               'process_lifetime_peak_rss_bytes': _peak_rss()}
    _save_json(temporary / 'receipt.json', receipt)
    final = parent / f'{ordinal:06d}'
    if final.exists():
        raise ValueError('Refusing to overwrite a committed lexical checkpoint')
    temporary.rename(final)
    _fsync_directory(parent)
    return {'directory': f'chunks/{ordinal:06d}', 'receipt_sha256': _sha256(final / 'receipt.json'), 'receipt': receipt}


class _DiskTokenIds:
    """Reiterable BM25S ID corpus; one read-only token chunk is mapped per pass."""
    def __init__(self, directory, chunks):
        self.directory = directory
        self.chunks = chunks
        self.documents = sum(entry['receipt']['documents'] for entry in chunks)

    def __len__(self):
        return self.documents

    def __iter__(self):
        for entry in self.chunks:
            chunk = self.directory / entry['directory']
            tokens = np.load(chunk / 'tokens.npy', mmap_mode='r', allow_pickle=False)
            offsets = np.load(chunk / 'offsets.npy', mmap_mode='r', allow_pickle=False)
            for start, end in zip(offsets[:-1], offsets[1:]):
                yield tokens[start:end]


def _bm25_receipt(directory, identity_hash):
    path = directory / 'bm25'
    if path.is_symlink():
        raise ValueError('Symlinked committed BM25 index')
    receipt = _load_json(path / 'receipt.json')
    if receipt.get('identity_sha256') != identity_hash:
        raise ValueError('Committed BM25 stage belongs to another corpus/config/code identity')
    _verify_files(path, receipt['artifacts'], BM25_FILES)
    return receipt


def _index_stage(directory, state, vocabulary, chunks):
    if (directory / 'bm25').exists():
        return _bm25_receipt(directory, state['identity_sha256'])
    if not vocabulary or not sum(entry['receipt']['tokens'] for entry in chunks):
        raise ValueError('Native corpus has no indexable English terms')
    temporary = directory / '.bm25.partial'
    if temporary.is_symlink():
        raise ValueError('Symlinked partial BM25 stage')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir()
    started = time.perf_counter()
    retriever = bm25s.BM25(**PARAMETERS)
    retriever.index(bm25s.tokenization.Tokenized(ids=_DiskTokenIds(directory, chunks), vocab=vocabulary),
                    create_empty_token=False, show_progress=False)
    index_seconds = time.perf_counter() - started
    started = time.perf_counter()
    retriever.save(temporary, show_progress=False, allow_pickle=False)
    with (temporary / 'documents.jsonl').open('wb') as output:
        for entry in chunks:
            with (directory / entry['directory'] / 'documents.jsonl').open('rb') as handle:
                shutil.copyfileobj(handle, output, length=8 << 20)
        output.flush()
        os.fsync(output.fileno())
    for name in BM25_FILES:
        with (temporary / name).open('rb') as handle:
            os.fsync(handle.fileno())
    save_seconds = time.perf_counter() - started
    authentication_started = time.perf_counter()
    artifacts = [_file_record(temporary, name) for name in sorted(BM25_FILES)]
    receipt = {'identity_sha256': state['identity_sha256'], 'documents': len(_DiskTokenIds(directory, chunks)),
               'vocabulary_size': len(vocabulary), 'index_seconds': index_seconds,
               'index_save_seconds': save_seconds,
               'index_artifact_authentication_seconds': time.perf_counter() - authentication_started,
               'artifacts': artifacts,
               'process_lifetime_peak_rss_bytes': _peak_rss()}
    _save_json(temporary / 'receipt.json', receipt)
    temporary.rename(directory / 'bm25')
    _fsync_directory(directory)
    return receipt


def _index_key(manifest):
    return _object_sha256({key: manifest[key] for key in ('identity', 'identity_sha256', 'chunks',
                                                         'bm25_receipt_sha256', 'artifacts', 'documents',
                                                         'tokens', 'vocabulary_size')})


def _verify_index(directory, identity):
    manifest = _load_json(directory / 'manifest.json')
    if (manifest.get('complete') is not True or manifest.get('identity') != identity
            or manifest.get('identity_sha256') != _object_sha256(identity)
            or manifest.get('index_sha256') != _index_key(manifest)):
        raise ValueError('Published BM25 index is incomplete or its input/config/code binding differs')
    if _sha256(directory / 'bm25/receipt.json') != manifest['bm25_receipt_sha256']:
        raise ValueError('Published BM25 receipt changed')
    receipt = _bm25_receipt(directory, manifest['identity_sha256'])
    if receipt['artifacts'] != manifest['artifacts'] or receipt['documents'] != identity['corpus_documents']:
        raise ValueError('Published BM25 artifact axis differs from the complete corpus')
    return manifest


def _return_manifest(directory, manifest, reused=False, incomplete=False):
    path = directory / ('build.json' if incomplete else 'manifest.json')
    return manifest | {'manifest_path': str(path), 'manifest_sha256': _sha256(path),
                       'directory_bytes': _tree_bytes(directory), 'reused': reused}


def build_index(config, stop_after_chunks=None):
    """Build/resume the authenticated full-native index; never opens any queries."""
    if stop_after_chunks is not None and (type(stop_after_chunks) is not int or stop_after_chunks < 1):
        raise ValueError('stop_after_chunks must be a positive integer')
    cfg, provenance = _config(config)
    started = time.perf_counter()
    _, identity, authentication_seconds = _bind_corpus(cfg)
    directory = Path(cfg['index_directory'])
    directory.mkdir(parents=True, exist_ok=True)
    with _lock(directory / '.lock'):
        state_path = directory / 'build.json'
        if state_path.exists():
            state = _load_json(state_path)
            if state.get('identity') != identity or state.get('identity_sha256') != _object_sha256(identity):
                raise ValueError('Build resume identity differs; use a new index_directory')
        else:
            if any(path.name != '.lock' for path in directory.iterdir()):
                raise ValueError('Refusing to reuse a nonempty, unbound lexical namespace')
            state = {'schema_version': 1, 'kind': 'phase2_lexical_build', 'identity': identity,
                     'identity_sha256': _object_sha256(identity), 'chunks': [], 'sessions': [], 'complete': False,
                     'config_provenance': provenance}
            _save_json(state_path, state)
        restored_start = time.perf_counter()
        vocabulary, seen, completed, offset, chunks = _restore_chunks(directory, state, identity)
        restore_seconds = time.perf_counter() - restored_start
        if (directory / 'manifest.json').exists():
            verify_started = time.perf_counter()
            manifest = _verify_index(directory, identity)
            if manifest['chunks'] != state['chunks'] or completed != identity['corpus_documents'] or offset != identity['corpus_bytes']:
                raise ValueError('Published index checkpoints do not cover the exact native source')
            return _return_manifest(directory, manifest, reused=True) | {
                'reuse_observation': {'source_authentication_seconds': authentication_seconds,
                                      'checkpoint_restore_seconds': restore_seconds,
                                      'index_authentication_seconds': time.perf_counter() - verify_started,
                                      'seconds': time.perf_counter() - started,
                                      'process_lifetime_peak_rss_bytes': _peak_rss()}}
        # Atomically adopt a bound chunk whose directory commit preceded a crash in build.json publication.
        _save_json(state_path, state)
        new_chunks = 0
        with Path(cfg['corpus_path']).open('rb') as handle:
            handle.seek(offset)
            while offset < identity['corpus_bytes']:
                source_start = offset
                source_hash = hashlib.sha256()
                texts, metadata = [], []
                characters, io_seconds, decode_seconds = 0, 0.0, 0.0
                while len(texts) < cfg['chunk_documents'] and characters < cfg['chunk_characters']:
                    tick = time.perf_counter()
                    line = handle.readline()
                    io_seconds += time.perf_counter() - tick
                    if not line:
                        break
                    source_hash.update(line)
                    tick = time.perf_counter()
                    row = json.loads(line)
                    item = _document_metadata(row, identity['source'])
                    if item['id'] in seen:
                        raise ValueError('Duplicate document ID in complete native corpus')
                    seen.add(item['id'])
                    texts.append(row['text'])
                    metadata.append(item)
                    characters += len(row['text'])
                    decode_seconds += time.perf_counter() - tick
                offset = handle.tell()
                if not texts or completed + len(texts) > identity['corpus_documents']:
                    raise ValueError('Native corpus byte/row count changed during tokenization')
                previous = chunks[-1]['receipt_sha256'] if chunks else None
                entry = _write_chunk(directory, texts, metadata, vocabulary, state['identity_sha256'], len(chunks),
                                     previous, completed, source_start, offset, source_hash.hexdigest(), io_seconds, decode_seconds)
                chunks.append(entry)
                state['chunks'].append({key: value for key, value in entry.items() if key != 'receipt'})
                completed += len(texts)
                new_chunks += 1
                _save_json(state_path, state)
                if stop_after_chunks is not None and new_chunks >= stop_after_chunks:
                    state['sessions'].append({'status': 'paused_after_committed_chunks', 'new_chunks': new_chunks,
                                              'source_authentication_seconds': authentication_seconds,
                                              'checkpoint_restore_seconds': restore_seconds,
                                              'seconds': time.perf_counter() - started,
                                              'process_lifetime_peak_rss_bytes': _peak_rss()})
                    _save_json(state_path, state)
                    return _return_manifest(directory, state, incomplete=True)
        if completed != identity['corpus_documents'] or offset != identity['corpus_bytes']:
            raise ValueError('Tokenization checkpoints do not contain the complete native corpus')
        receipt = _index_stage(directory, state, vocabulary, chunks)
        tick = time.perf_counter()
        if _sha256(cfg['corpus_path']) != identity['corpus_sha256'] or _sha256(cfg['corpus_manifest']) != identity['corpus_manifest_sha256']:
            raise ValueError('Native inputs changed while building; index remains unpublished')
        if _runtime_identity() != identity['implementation']:
            raise ValueError('Implementation changed during the build; index remains unpublished')
        authentication_seconds += time.perf_counter() - tick
        state['sessions'].append({'status': 'complete', 'new_chunks': new_chunks,
                                  'source_authentication_seconds': authentication_seconds,
                                  'checkpoint_restore_seconds': restore_seconds,
                                  'seconds': time.perf_counter() - started, 'process_lifetime_peak_rss_bytes': _peak_rss()})
        state['complete'] = True
        _save_json(state_path, state)
        timings = {name: sum(entry['receipt'][name] for entry in chunks)
                   for name in ('source_io_seconds', 'decode_validate_seconds', 'tokenization_seconds', 'chunk_save_seconds')}
        timings.update({name: receipt[name] for name in ('index_seconds', 'index_save_seconds',
                                                        'index_artifact_authentication_seconds')})
        timings['source_authentication_seconds'] = sum(session['source_authentication_seconds'] for session in state['sessions'])
        manifest = {'schema_version': 1, 'kind': 'phase2_full_native_bm25s_index', 'complete': True,
                    'identity': identity, 'identity_sha256': state['identity_sha256'], 'chunks': state['chunks'],
                    'bm25_receipt_sha256': _sha256(directory / 'bm25/receipt.json'), 'artifacts': receipt['artifacts'],
                    'documents': completed, 'tokens': sum(entry['receipt']['tokens'] for entry in chunks),
                    'vocabulary_size': len(vocabulary), 'timings': timings, 'build_sessions': state['sessions'],
                    'timing_scope': 'successful committed stages and recorded sessions; killed uncommitted work is unknown',
                    'process_lifetime_peak_rss_bytes': _peak_rss(),
                    'storage': {'index_artifact_bytes': sum(entry['bytes'] for entry in receipt['artifacts']),
                                'reusable_tokenization_checkpoint_bytes': _tree_bytes(directory / 'chunks'),
                                'bm25_array_bytes': sum(entry['bytes'] for entry in receipt['artifacts'] if entry['file'].endswith('.npy'))}}
        manifest['index_sha256'] = _index_key(manifest)
        _save_json(directory / 'manifest.json', manifest)
        return _return_manifest(directory, manifest)


def _query_artifact(cfg, corpus_manifest):
    path = Path(cfg['query_path'])
    if path.name != f'{cfg["query_role"]}.queries.jsonl':
        raise ValueError('Query role must match its authoritative native artifact name; no role relabeling')
    artifact = _artifact(corpus_manifest, path)
    if artifact['rows'] != corpus_manifest.get('official_query_counts', {}).get(cfg['query_role']):
        raise ValueError('Query input is not the complete official role-specific query population')
    return artifact


def _prepare_binding(cfg):
    corpus_manifest, identity, auth_seconds = _bind_corpus(cfg)
    directory = Path(cfg['index_directory'])
    tick = time.perf_counter()
    manifest = _verify_index(directory, identity)
    index_auth_seconds = time.perf_counter() - tick
    artifact = _query_artifact(cfg, corpus_manifest)  # manifest metadata only: no query file is opened
    semantic_config = {key: value for key, value in cfg.items() if key not in AUTH_FIELDS}
    binding = {'schema_version': 1, 'candidate': cfg['candidate'], 'source': identity['source'],
               'corpus_sha256': identity['corpus_sha256'], 'corpus_manifest_sha256': cfg['corpus_manifest_sha256'],
               'corpus_documents': identity['corpus_documents'], 'index_sha256': manifest['index_sha256'],
               'index_identity_sha256': manifest['identity_sha256'],
               'index_manifest_sha256': _sha256(directory / 'manifest.json'),
               'query_path': cfg['query_path'], 'query_sha256': artifact['sha256'], 'query_bytes': artifact['bytes'],
               'query_count': artifact['rows'], 'query_role': cfg['query_role'],
               'output_directory': cfg['output_directory'], 'primary_endpoint': cfg['primary_endpoint'],
               'aggregation': 'query_macro', 'top_k': 1000, 'metric_recall_cutoffs': [10, 100, 1000],
               'candidate_policy': CANDIDATE_POLICY, 'semantic_config_sha256': _object_sha256(semantic_config),
               'implementation': identity['implementation']}
    return binding, corpus_manifest, manifest, {'source_authentication_seconds': auth_seconds,
                                               'index_authentication_seconds': index_auth_seconds}


def evaluation_binding(config):
    """Return the exact prospective scoring binding without opening query bytes."""
    cfg, _ = _config(config, scoring=True)
    binding, _, _, _ = _prepare_binding(cfg)
    return binding


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError('Freeze/permit timestamp must be an explicit timezone-aware ISO8601 string')
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('Freeze/permit timestamp lacks a timezone')
    return parsed.astimezone(timezone.utc)


def _authorize(cfg, binding):
    if cfg['query_role'] == 'dev':
        if any(key in cfg for key in AUTH_FIELDS):
            raise ValueError('Confirmation authorization fields cannot be silently ignored for a dev run')
        return None
    if not all(key in cfg for key in AUTH_FIELDS):
        raise ValueError('Confirmation is closed: explicit SHA-pinned prospective freeze AND permit are required')
    for prefix in ('freeze', 'permit'):
        if _sha256(cfg[f'{prefix}_path']) != cfg[f'{prefix}_sha256']:
            raise ValueError(f'Pinned confirmation {prefix} changed')
    freeze = _load_json(cfg['freeze_path'])
    permit = _load_json(cfg['permit_path'])
    if (set(freeze) != {'schema_version', 'kind', 'frozen_at_utc', 'binding'}
            or freeze['schema_version'] != 1 or freeze['kind'] != 'phase2_lexical_prospective_freeze'
            or freeze['binding'] != binding):
        raise ValueError('Prospective confirmation freeze does not bind this exact corpus/query/index/candidate/endpoint/output')
    if (set(permit) != {'schema_version', 'kind', 'issued_at_utc', 'authorized', 'freeze_sha256', 'binding_sha256'}
            or permit['schema_version'] != 1 or permit['kind'] != 'phase2_lexical_confirmation_permit'
            or permit['authorized'] is not True or permit['freeze_sha256'] != cfg['freeze_sha256']
            or permit['binding_sha256'] != _object_sha256(binding)):
        raise ValueError('Confirmation permit does not authorize the exact immutable prospective freeze')
    if not _timestamp(freeze['frozen_at_utc']) <= _timestamp(permit['issued_at_utc']) <= datetime.now(timezone.utc):
        raise ValueError('Freeze must precede the permit and scoring; future timestamps are invalid')
    return {'freeze_sha256': cfg['freeze_sha256'], 'permit_sha256': cfg['permit_sha256'],
            'binding_sha256': _object_sha256(binding)}


def _query_row(row, cfg):
    if (not isinstance(row.get('id'), str) or not row['id'] or row.get('source') is None
            or row.get('split') != cfg['query_role'] or row.get('role') != 'native_official_query_only'
            or row.get('fit_admission') is not False or row.get('eligible', True) is not True):
        raise ValueError('Non-native, wrong-role, ineligible, or fitting-admitted query')
    text = row.get('text')
    if not isinstance(text, str) or hashlib.sha256(text.encode('utf-8')).hexdigest() != row.get('text_sha256'):
        raise ValueError('Native query text/hash differs')
    for field in ('positive_ids', 'excluded_ids'):
        values = row.get(field)
        if (not isinstance(values, list) or not all(isinstance(value, str) and value for value in values)
                or len(set(values)) != len(values) or (field == 'positive_ids' and not values)):
            raise ValueError(f'Invalid native query {field}; no label narrowing is allowed')
    grades = row.get('positive_grades', {identifier: 1 for identifier in row['positive_ids']})
    if not isinstance(grades, dict) or set(grades) != set(row['positive_ids']):
        raise ValueError('Positive grades must preserve every and only the original native positive')
    for grade in grades.values():
        if type(grade) not in (int, float) or not math.isfinite(grade) or grade <= 0 or int(grade) != grade:
            raise ValueError('Native positive relevance grades must be positive integers')
    if 'judged_relevance' in row:
        judgments = row['judged_relevance']
        if not isinstance(judgments, dict) or {key for key, value in judgments.items() if value > 0} != set(row['positive_ids']):
            raise ValueError('Native positive IDs differ from the complete judged qrels')
        if any(float(judgments[identifier]) != float(grades[identifier]) for identifier in row['positive_ids']):
            raise ValueError('Native positive grades differ from released judgments')
    return row


def _read_queries(cfg, binding, destination):
    rows, seen = [], set()
    digest = hashlib.sha256()
    byte_count = 0
    io_seconds, decode_seconds = 0.0, 0.0
    with Path(cfg['query_path']).open('rb') as handle, destination.open('wb') as output:
        while True:
            tick = time.perf_counter()
            line = handle.readline()
            io_seconds += time.perf_counter() - tick
            if not line:
                break
            digest.update(line)
            byte_count += len(line)
            tick = time.perf_counter()
            row = _query_row(json.loads(line), cfg)
            if row['id'] in seen or row['source'] != binding['source']:
                raise ValueError('Duplicate or cross-source query in the authoritative native population')
            seen.add(row['id'])
            rows.append(row)
            decode_seconds += time.perf_counter() - tick
            output.write(line)
        output.flush()
        os.fsync(output.fileno())
    if digest.hexdigest() != binding['query_sha256'] or byte_count != binding['query_bytes'] or len(rows) != binding['query_count']:
        raise ValueError('Native query bytes/count differ from the prospective binding; nothing has been scored')
    return rows, {'query_source_io_seconds': io_seconds, 'query_decode_validate_seconds': decode_seconds}


class _Candidates:
    def __init__(self, metadata):
        self.rows = metadata
        self.ids = [row['id'] for row in metadata]
        self.positions = {identifier: i for i, identifier in enumerate(self.ids)}
        if len(self.positions) != len(metadata):
            raise ValueError('Duplicate committed native candidate IDs')
        self.sources = np.asarray([row['source'] for row in metadata])
        self.dates = np.asarray([_iso_date(row['date'], row['id']) if 'date' in row else 0 for row in metadata], dtype=np.int32)

    def mask(self, query):
        allowed = self.sources == query['source']
        if query['source'] == 'ecthr_pcr' or 'date' in query or 'candidate_filter' in query:
            query_date = _iso_date(query.get('date'), query['id'])
            if np.any(allowed & (self.dates == 0)):
                raise ValueError('Dated native task has a same-source candidate without its official date')
            if 'candidate_filter' in query and query['candidate_filter'] != {'field': 'date', 'operator': 'lt', 'value': query['date']}:
                raise ValueError('Unsupported official native candidate filter')
            allowed &= self.dates < query_date
        for identifier in [query['id'], query.get('source_document_id'), *query['excluded_ids']]:
            position = self.positions.get(identifier)
            if position is not None:
                allowed[position] = False
        if any(identifier not in self.positions or not allowed[self.positions[identifier]] for identifier in query['positive_ids']):
            raise ValueError(f'A native positive is missing or inadmissible for {query["id"]}; never narrow qrels')
        return allowed


def _result_files(confirmation):
    names = {'binding.json', 'configuration.json', 'corpus.manifest.json', 'index.manifest.json',
             'queries.jsonl', 'documents.jsonl', 'raw.npz', 'metrics.json', 'per_query.jsonl'}
    if confirmation:
        names |= {'freeze.json', 'permit.json'}
    return names


def score(config):
    """Score every authoritative query against the full corpus, with native metrics."""
    cfg, provenance = _config(config, scoring=True)
    # Fail before any query access (including hashing) when confirmation is closed.
    if cfg['query_role'] == 'confirmation' and not all(key in cfg for key in AUTH_FIELDS):
        raise ValueError('Confirmation is closed: explicit SHA-pinned prospective freeze AND permit are required')
    started = time.perf_counter()
    binding, corpus_manifest, index_manifest, timings = _prepare_binding(cfg)
    authorization = _authorize(cfg, binding)  # MUST precede opening, copying, tokenizing, or scoring query bytes
    identity = {'schema_version': 1, 'kind': 'phase2_native_lexical_evaluation', 'binding': binding,
                'authorization': authorization, 'config': cfg}
    directory = Path(cfg['output_directory'])
    directory.parent.mkdir(parents=True, exist_ok=True)
    with _lock(directory.parent / f'.{directory.name}.lock'):
        expected_files = _result_files(authorization is not None)
        if directory.exists():
            manifest = _load_json(directory / 'manifest.json')
            if manifest.get('complete') is not True or manifest.get('identity') != identity:
                raise ValueError('Refusing to overwrite an output with different evaluation bindings')
            _verify_files(directory, manifest['artifacts'], expected_files)
            return _return_manifest(directory, manifest, reused=True)
        temporary = directory.parent / f'.{directory.name}.partial'
        if temporary.is_symlink():
            raise ValueError('Symlinked partial lexical evaluation')
        if temporary.exists():
            if _load_json(temporary / 'binding.json') != identity:
                raise ValueError('Partial evaluation belongs to another authorization/config identity')
            shutil.rmtree(temporary)
        temporary.mkdir()
        _save_json(temporary / 'binding.json', identity)
        _save_json(temporary / 'configuration.json', {'config': cfg, 'provenance': provenance})
        _save_json(temporary / 'corpus.manifest.json', corpus_manifest)
        _save_json(temporary / 'index.manifest.json', index_manifest)
        if authorization:
            for prefix in ('freeze', 'permit'):
                shutil.copyfile(cfg[f'{prefix}_path'], temporary / f'{prefix}.json')
                if _sha256(temporary / f'{prefix}.json') != cfg[f'{prefix}_sha256']:
                    raise ValueError('Confirmation authorization changed after validation')
        queries, query_timings = _read_queries(cfg, binding, temporary / 'queries.jsonl')
        timings.update(query_timings)
        tick = time.perf_counter()
        bm25_directory = Path(cfg['index_directory']) / 'bm25'
        retriever = bm25s.BM25.load(bm25_directory, mmap=True, load_corpus=False, allow_pickle=False,
                                   show_progress=False, verbosity=0, override_params={'auto_compile': False, 'backend': 'numpy'})
        with (bm25_directory / 'documents.jsonl').open(encoding='utf-8') as handle:
            candidates = _Candidates([json.loads(line) for line in handle])
        if len(candidates.ids) != binding['corpus_documents'] or retriever.scores['num_docs'] != len(candidates.ids):
            raise ValueError('BM25 score axis and complete native document metadata differ')
        # Validate ALL qrels before scoring the first query, not after a partial run.
        for query in queries:
            candidates.mask(query)
        from native import NativeRanker, native_metrics
        ranker = NativeRanker(candidates.ids)
        timings['index_load_and_all_qrels_validation_seconds'] = time.perf_counter() - tick
        runs, top_indices, top_scores, positive_indices, positive_scores, positive_grades = {}, [], [], [], [], []
        rank_offsets, positive_offsets = [0], [0]
        timings.update({'query_tokenization_seconds': 0.0, 'score_seconds': 0.0,
                        'candidate_mask_seconds': 0.0, 'native_topk_seconds': 0.0})
        with (temporary / 'per_query.jsonl').open('w', encoding='utf-8') as per_query:
            for query in queries:
                tick = time.perf_counter()
                local = _tokenize([query['text']])
                local_to_global = {identifier: retriever.vocab_dict.get(word) for word, identifier in local.vocab.items()}
                token_ids = [local_to_global[identifier] for identifier in local.ids[0]
                             if local_to_global[identifier] is not None]
                token_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                scores = retriever.get_scores_from_ids(token_ids)
                score_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                allowed = candidates.mask(query)
                mask_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                ranked = ranker.top(scores, allowed, cutoff=1000)
                ranking_seconds = time.perf_counter() - tick
                runs[query['id']] = ranked
                indices = np.asarray([candidates.positions[identifier] for identifier, _ in ranked], dtype=np.int32)
                top_indices.append(indices)
                top_scores.append(np.asarray([value for _, value in ranked], dtype=np.float32))
                positive_axis = np.asarray([candidates.positions[identifier] for identifier in query['positive_ids']], dtype=np.int32)
                positive_indices.append(positive_axis)
                positive_scores.append(scores[positive_axis].astype(np.float32, copy=False))
                grades = query.get('positive_grades', {})
                positive_grades.append(np.asarray([int(grades.get(identifier, 1)) for identifier in query['positive_ids']], dtype=np.int32))
                rank_offsets.append(rank_offsets[-1] + len(indices))
                positive_offsets.append(positive_offsets[-1] + len(positive_axis))
                values = {'query_tokenization_seconds': token_seconds, 'score_seconds': score_seconds,
                          'candidate_mask_seconds': mask_seconds, 'native_topk_seconds': ranking_seconds}
                for key, value in values.items():
                    timings[key] += value
                per_query.write(json.dumps({'query_id': query['id'], 'admissible_candidates': int(allowed.sum()),
                                            'tokenized_terms': len(local.ids[0]), 'in_vocabulary_terms': len(token_ids),
                                            'unique_in_vocabulary_terms': len(set(token_ids)),
                                            'positive_count': len(positive_axis), 'timings': values}, sort_keys=True) + '\n')
            per_query.flush()
            os.fsync(per_query.fileno())
        tick = time.perf_counter()
        metrics = native_metrics(queries, runs)
        if cfg['primary_endpoint'] not in metrics['query_macro']:
            raise ValueError('Declared primary endpoint is not produced by the native metric library')
        timings['metric_seconds'] = time.perf_counter() - tick
        tick = time.perf_counter()
        _save_json(temporary / 'metrics.json', metrics)
        with (temporary / 'raw.npz').open('wb') as handle:
            np.savez(handle, document_ids=np.asarray(candidates.ids), query_ids=np.asarray([q['id'] for q in queries]),
                     rank_offsets=np.asarray(rank_offsets, dtype=np.int64), rank_indices=np.concatenate(top_indices),
                     rank_scores=np.concatenate(top_scores), positive_offsets=np.asarray(positive_offsets, dtype=np.int64),
                     positive_indices=np.concatenate(positive_indices), positive_scores=np.concatenate(positive_scores),
                     positive_grades=np.concatenate(positive_grades))
            handle.flush()
            os.fsync(handle.fileno())
        shutil.copyfile(bm25_directory / 'documents.jsonl', temporary / 'documents.jsonl')
        # Reauthenticate scoring assets as well as their receipt: mmap contents can
        # change even when an external writer leaves the manifest untouched.
        _verify_index(Path(cfg['index_directory']), index_manifest['identity'])
        if (_sha256(Path(cfg['index_directory']) / 'manifest.json') != binding['index_manifest_sha256']
                or _sha256(cfg['corpus_manifest']) != cfg['corpus_manifest_sha256']
                or _sha256(cfg['corpus_path']) != binding['corpus_sha256']
                or _runtime_identity() != binding['implementation']):
            raise ValueError('Index, native inputs or implementation changed during scoring; output remains unpublished')
        if authorization:
            _authorize(cfg, binding)
        artifacts = [_file_record(temporary, name) for name in sorted(expected_files)]
        timings['output_save_and_authentication_seconds'] = time.perf_counter() - tick
        timings['total_seconds'] = time.perf_counter() - started
        manifest = {'schema_version': 1, 'kind': 'phase2_native_lexical_evaluation', 'complete': True,
                    'identity': identity, 'artifacts': artifacts, 'timings': timings,
                    'process_lifetime_peak_rss_bytes': _peak_rss(),
                    'candidate_count': len(candidates.ids), 'query_count': len(queries), 'top_k': 1000,
                    'storage_class': 'full sparse lexical higher-storage baseline; NOT one vector',
                    'storage': {'output_artifact_bytes': sum(entry['bytes'] for entry in artifacts),
                                'raw_npz_bytes': (temporary / 'raw.npz').stat().st_size,
                                'index_directory_bytes_at_score': _tree_bytes(Path(cfg['index_directory'])),
                                'index_artifact_bytes': index_manifest['storage']['index_artifact_bytes']},
                    'raw_archive_policy': 'non-object arrays, allow_pickle=False; offsets encode variable pre-topk temporal pools; positive scores include ALL qrels even outside top1000',
                    'tie_policy': metrics['tie_policy'], 'evaluator': metrics['evaluator'],
                    'ir_measures_version': metrics['ir_measures_version']}
        for name in expected_files:
            with (temporary / name).open('rb') as handle:
                os.fsync(handle.fileno())
        _save_json(temporary / 'manifest.json', manifest)
        temporary.rename(directory)
        _fsync_directory(directory.parent)
        return _return_manifest(directory, manifest)


def configuration_schema():
    """Complete JSON schemas; runtime additionally checks native bindings and path isolation."""
    path = {'type': 'string', 'minLength': 1, 'description': 'Absolute or repository-root-relative path'}
    sha = {'type': 'string', 'pattern': '^[0-9a-f]{64}$'}
    properties = {key: dict(path) for key in ('corpus_path', 'corpus_manifest', 'index_directory', 'query_path',
                                             'output_directory', 'freeze_path', 'permit_path')}
    properties.update({key: dict(sha) for key in ('corpus_manifest_sha256', 'freeze_sha256', 'permit_sha256')})
    properties.update({'candidate': {'type': 'string', 'minLength': 1, 'default': DEFAULTS['candidate']},
                       'chunk_documents': {'type': 'integer', 'minimum': 1, 'default': DEFAULTS['chunk_documents']},
                       'chunk_characters': {'type': 'integer', 'minimum': 1, 'default': DEFAULTS['chunk_characters'],
                                            'description': 'Soft source-text chunk bound; never splits or truncates one document'},
                       'query_role': {'enum': ['dev', 'confirmation'], 'default': 'dev'},
                       'primary_endpoint': {'enum': list(PRIMARY_ENDPOINTS), 'default': 'nDCG@10'}})
    build = {'type': 'object', 'additionalProperties': False, 'properties': properties, 'required': list(BUILD_REQUIRED)}
    scoring = dict(build, required=list(BUILD_REQUIRED + SCORE_REQUIRED), allOf=[
        {'if': {'properties': {'query_role': {'const': 'confirmation'}}, 'required': ['query_role']},
         'then': {'required': list(AUTH_FIELDS)}}])
    binding_keys = ('schema_version', 'candidate', 'source', 'corpus_sha256', 'corpus_manifest_sha256',
                    'corpus_documents', 'index_sha256', 'index_identity_sha256', 'index_manifest_sha256',
                    'query_path', 'query_sha256', 'query_bytes', 'query_count', 'query_role', 'output_directory',
                    'primary_endpoint', 'aggregation', 'top_k', 'metric_recall_cutoffs', 'candidate_policy',
                    'semantic_config_sha256', 'implementation')
    binding_properties = {key: {'type': 'string'} for key in binding_keys}
    for key in ('corpus_sha256', 'corpus_manifest_sha256', 'index_sha256', 'index_identity_sha256',
                'index_manifest_sha256', 'query_sha256', 'semantic_config_sha256'):
        binding_properties[key] = dict(sha)
    for key in ('corpus_documents', 'query_bytes', 'query_count'):
        binding_properties[key] = {'type': 'integer', 'minimum': 1}
    binding_properties.update({'schema_version': {'const': 1}, 'query_role': {'enum': ['dev', 'confirmation']},
                               'primary_endpoint': {'enum': list(PRIMARY_ENDPOINTS)}, 'aggregation': {'const': 'query_macro'},
                               'top_k': {'const': 1000}, 'metric_recall_cutoffs': {'const': [10, 100, 1000]},
                               'candidate_policy': {'const': CANDIDATE_POLICY}, 'implementation': {'type': 'object'}})
    binding = {'type': 'object', 'additionalProperties': False, 'required': list(binding_keys), 'properties': binding_properties}
    freeze_properties = {'schema_version': {'const': 1}, 'kind': {'const': 'phase2_lexical_prospective_freeze'},
                         'frozen_at_utc': {'type': 'string', 'format': 'date-time'}, 'binding': binding}
    permit_properties = {'schema_version': {'const': 1}, 'kind': {'const': 'phase2_lexical_confirmation_permit'},
                         'issued_at_utc': {'type': 'string', 'format': 'date-time'}, 'authorized': {'const': True},
                         'freeze_sha256': dict(sha), 'binding_sha256': dict(sha)}
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', 'build_config': build, 'score_config': scoring,
            'binding_config': dict(build, required=list(BUILD_REQUIRED + SCORE_REQUIRED)), 'binding': binding,
            'confirmation_freeze': {'type': 'object', 'additionalProperties': False,
                                    'required': list(freeze_properties), 'properties': freeze_properties},
            'confirmation_permit': {'type': 'object', 'additionalProperties': False,
                                    'required': list(permit_properties), 'properties': permit_properties},
            'fixed_bm25_parameters': PARAMETERS, 'defaults': DEFAULTS,
            'binding_sha256_encoding': 'SHA256 of json.dumps(binding, sort_keys=True, ensure_ascii=False, separators=(comma,colon), allow_nan=False).encode(UTF-8)',
            'binding_command_policy': 'binding needs score-config paths but does not require authorization and NEVER opens any query bytes',
            'authorization_policy': 'score default dev; confirmation requires both SHA-pinned artifacts; freeze.binding must equal binding exactly, permit hashes that freeze and binding; timestamps freeze<=permit<=now',
            'index_policy': 'all configured corpus rows; complete scoring-only native manifest; fixed full text tokenizer; repeated query terms retained; no training',
            'return_policy': 'manifest plus manifest_path, manifest_sha256, directory_bytes and reused; score metrics saved separately, never printed by CLI'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    for name in ('build', 'binding', 'score'):
        command = subparsers.add_parser(name)
        command.add_argument('config')
        if name == 'build':
            command.add_argument('--stop-after-chunks', type=int)
    subparsers.add_parser('schema')
    args = parser.parse_args()
    if args.command == 'schema':
        result = configuration_schema()
    elif args.command == 'build':
        result = build_index(args.config, stop_after_chunks=args.stop_after_chunks)
    elif args.command == 'binding':
        binding = evaluation_binding(args.config)
        result = {'binding': binding, 'binding_sha256': _object_sha256(binding)}
    else:
        result = score(args.config)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
