"""Census/stage a pinned NQ TRAIN shard; no fitting admission or model encoding."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import re
import stat
import time
import unicodedata
from urllib.parse import parse_qs, unquote, urlparse

from acquisition import normalized, sha256, text_hash

BASE = Path(__file__).resolve().parent
REVISION = 'e8103d566bef4154c2c12b17c6095ec5275840cc'
TOKENIZER = 'Alibaba-NLP/gte-modernbert-base'
TOKENIZER_REVISION = 'e7f32e3c00f91d699e8c43b53106206bcc72bb22'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def binding(path):
    path = Path(path).resolve()
    return {'file': str(path), 'sha256': sha256(path), 'bytes': path.stat().st_size}


def _file_state(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _verified_batches(path, declaration, columns):
    """Hash and consume one retained descriptor; a replaced pathname is refused."""
    import pyarrow.parquet as pq

    descriptor = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as handle:
        before = os.fstat(handle.fileno())
        require(stat.S_ISREG(before.st_mode), 'Train shard must be a regular file')
        require(before.st_size == declaration['expected_bytes'] <= declaration['maximum_download_bytes'],
                'Input byte boundary differs')
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        require(digest == declaration['expected_sha256_from_source_LFS'], 'Train shard differs from source LFS pin')
        state = _file_state(before)
        require(state == _file_state(os.fstat(handle.fileno())) == _file_state(path.stat()),
                'Train shard identity changed during authentication')
        source = {'file': str(path.absolute()), 'sha256': digest, 'bytes': before.st_size}
        handle.seek(0)
        parquet = pq.ParquetFile(handle)
        require(state == _file_state(os.fstat(handle.fileno())) == _file_state(path.stat()),
                'Train shard identity changed before consumption')
        for batch in parquet.iter_batches(batch_size=8, columns=columns):
            yield batch, parquet.metadata.num_rows, source, state
        require(state == _file_state(os.fstat(handle.fileno())) == _file_state(path.stat()),
                'Train shard identity changed during consumption')


def sequence_length(value, fields, name):
    require(isinstance(value, dict) and set(value) == set(fields), f'{name}: source fields differ')
    require(all(isinstance(value[key], list) for key in fields), f'{name}: expected source struct of lists')
    sizes = {len(value[key]) for key in fields}
    require(len(sizes) == 1, f'{name}: source arrays disagree')
    return sizes.pop()


def page_key(title):
    require(isinstance(title, str) and bool(title.strip()), 'Missing authoritative source page title')
    return 'enwiki:' + ' '.join(unicodedata.normalize('NFC', html.unescape(title)).replace('_', ' ').casefold().split())


def url_page_key(url):
    require(isinstance(url, str) and bool(url), 'Missing source URL')
    parsed = urlparse(html.unescape(url))
    if parsed.hostname not in {'en.wikipedia.org', 'en.m.wikipedia.org', 'www.wikipedia.org', 'wikipedia.org'}:
        return None, parsed.hostname
    query_title = parse_qs(parsed.query).get('title', [])
    if query_title:
        return page_key(query_title[0]), parsed.hostname
    if parsed.path.startswith('/wiki/'):
        return page_key(unquote(parsed.path[len('/wiki/'):])), parsed.hostname
    return None, parsed.hostname


def visible_text_and_spans(row):
    document = row['document']
    tokens = document['tokens']
    count = sequence_length(tokens, ('token', 'is_html', 'start_byte', 'end_byte'), 'document.tokens')
    require(isinstance(document['html'], str), 'Source HTML must be a complete string')
    require(all(isinstance(token, str) for token in tokens['token']), 'Nonstring source token')
    require(all(type(flag) is bool for flag in tokens['is_html']), 'Invalid source HTML flags')
    text = ' '.join(token for token, is_html in zip(tokens['token'], tokens['is_html'], strict=True) if not is_html)
    require(bool(text.strip()), 'Source page has no visible upstream token text')
    candidates = row['long_answer_candidates']
    candidate_count = sequence_length(candidates, ('end_byte', 'end_token', 'start_byte', 'start_token', 'top_level'), 'long_answer_candidates')
    annotations = row['annotations']
    annotation_count = sequence_length(annotations, ('id', 'long_answer', 'short_answers', 'yes_no_answer'), 'annotations')
    spans = []
    for index in range(annotation_count):
        answer = annotations['long_answer'][index]
        require(isinstance(answer, dict), 'Malformed long answer')
        start, end, candidate = answer['start_token'], answer['end_token'], answer['candidate_index']
        require(all(type(value) is int for value in (start, end, candidate)), 'Noninteger annotation offsets')
        if start == end == candidate == -1:
            continue
        require(0 <= start < end <= count and 0 <= candidate < candidate_count, 'Out-of-range positive source annotation')
        require(candidates['start_token'][candidate] == start and candidates['end_token'][candidate] == end,
                'Positive annotation/candidate span differs')
        require(any(not tokens['is_html'][position] for position in range(start, end)), 'Positive annotation contains no visible source text')
        spans.append({'annotation_id': annotations['id'][index], 'candidate_index': candidate,
                      'start_token': start, 'end_token': end,
                      'start_byte': answer['start_byte'], 'end_byte': answer['end_byte'],
                      'yes_no_answer': annotations['yes_no_answer'][index]})
    return text, sum(not flag for flag in tokens['is_html']), spans, annotation_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration', type=Path, required=True)
    parser.add_argument('--declaration-sha256', required=True)
    parser.add_argument('--shard', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Staging requires an explicitly CUDA-hidden CPU process')
    declaration_bytes = args.declaration.read_bytes()
    require(hashlib.sha256(declaration_bytes).hexdigest() == args.declaration_sha256, 'Declaration identity changed')
    declaration_binding = {'file': str(args.declaration.absolute()),
                           'sha256': args.declaration_sha256, 'bytes': len(declaration_bytes)}
    declaration = json.loads(declaration_bytes)
    require(declaration['source'] == 'google-research-datasets/natural_questions' and declaration['revision'] == REVISION,
            'Wrong source/revision')
    require(re.fullmatch(r'default/train-\d{5}-of-00287\.parquet', declaration['file']) is not None,
            'Only explicitly pinned TRAIN shards are admitted to staging')
    require(args.shard.name == Path(declaration['file']).name, 'Shard filename differs from pinned train selection')
    require(0 < declaration['expected_bytes'] <= declaration['maximum_download_bytes'], 'Invalid prospective input byte cap')
    output = args.output.absolute()
    require(output.resolve() == output and output.is_relative_to(BASE / 'local/data_growth'), 'Use a fresh Phase2 data-growth output')
    require(not output.exists(), 'Staging outputs never overwrite earlier generations')

    import pyarrow
    import tokenizers
    import transformers
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION,
                                               local_files_only=True, trust_remote_code=True)
    require(tokenizer.is_fast, 'Expected the already pinned native fast tokenizer')
    tokenizer_identity = {'model': TOKENIZER, 'revision': TOKENIZER_REVISION,
        'backend_serialization_sha256': text_hash(tokenizer.backend_tokenizer.to_str()),
        'cls_token_id': tokenizer.cls_token_id, 'sep_token_id': tokenizer.sep_token_id,
        'transformers': transformers.__version__, 'tokenizers': tokenizers.__version__,
        'boundary': 'Pure complete content tokenization as encoding.NativeEncoder.content_ids; no model or special-token embeddings.'}

    def native_count(text):
        # Same content-only, no-truncation convention as the frozen encoder reader.
        return len(tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)['input_ids'])

    columns = ['id', 'document', 'question', 'long_answer_candidates', 'annotations']
    documents, queries, census, query_ids = {}, [], [], set()
    totals, hosts = Counter(), Counter()
    declared_rows = shard_binding = shard_state = None
    for batch, declared_rows, shard_binding, shard_state in _verified_batches(args.shard, declaration, columns):
        for row in batch.to_pylist():
            identifier = row['id']
            require(isinstance(identifier, str) and identifier and identifier not in query_ids, 'Duplicate/invalid upstream question ID')
            query_ids.add(identifier)
            require(isinstance(row['question']['text'], str) and row['question']['text'].strip(), 'Empty native human question')
            text, upstream_visible_tokens, spans, annotation_count = visible_text_and_spans(row)
            source = row['document']
            family = page_key(source['title'])
            url_family, host = url_page_key(source['url'])
            hosts[str(host)] += 1
            content_sha = text_hash(text)
            document_id = 'nq:' + text_hash(family + '\0' + content_sha)
            if document_id not in documents:
                content_tokens = native_count(text)
                require(content_tokens > 0, 'No native content tokens for nonempty page')
                documents[document_id] = {'id': document_id, 'source': 'natural_questions', 'split': 'train',
                    'role': 'supply_staging_only', 'eligible': False, 'fit_admission': False,
                    'group': family, 'page_family_candidates': sorted({family, *([url_family] if url_family else [])}),
                    'text': text, 'text_sha256': content_sha, 'normalized_sha256': text_hash(normalized(text)),
                    'native_content_tokens': content_tokens, 'upstream_visible_word_tokens': upstream_visible_tokens,
                    'native_510_content_leaves_if_encoded': (content_tokens + 509) // 510,
                    'upstream': {'dataset': declaration['source'], 'revision': REVISION,
                        'train_shard': declaration['file'], 'url': source['url'], 'title': source['title'],
                        'first_html_sha256': text_hash(source['html'])},
                    'text_transform': 'Join every upstream token flagged non-HTML with one space; no truncation, summary or cross-page concatenation.',
                    'admission_boundary': 'Pending complete exact/title/near-duplicate/source-family/Phase1/heldout-owner/corpus-overlap audit; operational keys are not proven independent pages.',
                    'license': 'CC-BY-SA-3.0 card/Wikipedia source attribution retained; private local use only.'}
            else:
                require(documents[document_id]['text'] == text, 'Document hash collision')
            query_id = 'nq:' + identifier
            census.append({'upstream_query_id': identifier, 'source_row': totals['source_rows'],
                'document_id': document_id, 'page_family': family, 'url_page_family': url_family,
                'url_title_disagreement': url_family is not None and url_family != family,
                'html_sha256': text_hash(source['html']), 'annotation_count': annotation_count,
                'positive_long_answer_annotations': spans, 'has_annotated_positive_page': bool(spans),
                'fit_admission': False})
            totals['source_rows'] += 1
            totals['annotated_positive_query_rows' if spans else 'no_positive_long_answer_query_rows'] += 1
            totals['positive_long_answer_annotations'] += len(spans)
            if spans:
                queries.append({'id': query_id, 'upstream_id': identifier, 'source': 'natural_questions', 'split': 'train',
                    'role': 'supply_staging_only', 'eligible': False, 'fit_admission': False,
                    'text': row['question']['text'], 'native_content_tokens': native_count(row['question']['text']),
                    'positive_ids': [document_id], 'positive_grades': {document_id: 1}, 'negative_ids': [],
                    'query_origin': 'Native NQ human search query; assigned page has a validated nonempty positive long-answer span.',
                    'annotation_provenance': census[-1]})
    require(declared_rows is not None and totals['source_rows'] == declared_rows, 'Did not consume the entire declared shard')
    require(len(query_ids) == totals['source_rows'], 'Native source question denominator differs')
    require(sha256(args.declaration) == declaration_binding['sha256'], 'Declaration changed after authentication')
    output.mkdir(parents=True, exist_ok=False)
    byte_limit = declaration['maximum_new_prepared_output_bytes']
    require(type(byte_limit) is int and 0 < byte_limit <= 536870912, 'Declared output cap must be positive and <=512MiB')
    written = 0
    artifacts = []
    for name, rows in [('documents.staging.jsonl', documents.values()), ('queries.staging.jsonl', queries), ('source_rows.jsonl', census)]:
        path = output / name
        with path.open('xb') as handle:
            for row in rows:
                encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
                require(written + len(encoded) <= byte_limit, 'Staged output exceeds the prospective byte cap')
                handle.write(encoded)
                written += len(encoded)
        artifacts.append(binding(path))
    positive_docs = {query['positive_ids'][0] for query in queries}
    lengths = [document['native_content_tokens'] for document in documents.values()]
    native_leaves = [document['native_510_content_leaves_if_encoded'] for document in documents.values()]
    manifest = {'schema': 'phase2_nq_train_supply_staging/1', 'status': 'complete_staging_not_fitting_admitted',
        'declaration': declaration_binding, 'source_train_shard': shard_binding,
        'tool': binding(Path(__file__)), 'normalization_helper': binding(BASE / 'acquisition.py'),
        'tokenizer': tokenizer_identity, 'pyarrow_version': pyarrow.__version__,
        'actual_counts': {**totals, 'unique_staged_document_IDs': len(documents),
            'operational_page_families': len({document['group'] for document in documents.values()}),
            'unique_normalized_staged_text_hashes': len({document['normalized_sha256'] for document in documents.values()}),
            'positive_page_document_IDs': len(positive_docs), 'candidate_only_document_IDs_not_proven_negative': len(documents) - len(positive_docs),
            'staged_original_positive_edges': len(queries), 'fit_admitted_documents': 0, 'fit_admitted_queries': 0,
            'sum_unique_staged_ID_native_content_tokens': sum(lengths),
            'maximum_actual_tokenized_document_length': max(lengths, default=0),
            'native_510_content_leaves_if_encoded': sum(native_leaves),
            'documents_requiring_at_least_64_native510_leaves_if_encoded': sum(count >= 64 for count in native_leaves),
            'documents_requiring_at_least_128_native510_leaves_if_encoded': sum(count >= 128 for count in native_leaves),
            'url_title_disagreements': sum(row['url_title_disagreement'] for row in census)},
        'URL_hosts': dict(hosts), 'artifacts': artifacts, 'staged_data_bytes': written,
        'limits': ['One source-selected train shard, not a random sample, full NQ acquisition or a 100k survivor claim.',
            'Same Wikipedia source as MLDR is not additional domain diversity; source assignments and operational keys do not prove family independence.',
            'No heldout-owner/corpus/Phase1/near-duplicate admission audit is claimed. All staged documents/queries remain ineligible for fitting.',
            'Unanswerable assigned pages are not automatic positive labels or proven negative documents.',
            'Native leaf counts are arithmetic from actual pure tokenization, not computed embeddings or measured encoder throughput.',
            'Unique staged IDs/token sums are not globally novel/semantically unique information; no model, training, final query or GPU access.'],
        'operations': {'optimizer_updates': 0, 'models_loaded': False, 'encoder_forwards': 0,
                       'encoded_vectors_created': False, 'final_query_access': False, 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']},
        'wall_seconds_before_manifest_serialization': time.perf_counter() - started}
    require(_file_state(args.shard.stat()) == shard_state, 'Train shard identity changed before publication')
    require(sha256(args.declaration) == declaration_binding['sha256'], 'Declaration changed before publication')
    payload = (json.dumps(manifest, indent=2, allow_nan=False) + '\n').encode('utf-8')
    require(written + len(payload) <= byte_limit, 'Manifest exceeds the complete prospective output byte cap')
    with (output / 'manifest.json').open('xb') as handle:
        handle.write(payload)
    print(json.dumps({'output': str(output), 'status': manifest['status'], 'actual_counts': manifest['actual_counts']}))


if __name__ == '__main__':
    main()
