"""Rebuild the TRAIN axes for the five-source frozen-reader comparison.

python -IB artifact/reader_screen.py DIR [--selection NEW.npz]
Use UTF-8 train.documents.jsonl, train.queries.jsonl, dev.documents.jsonl and
dev.queries.jsonl in their authenticated order. See docs/inputs.md. The optional
private selection file contains identifiers and TRAIN links, but no text or DEV
judgments. It is not a permission, an independence test or a model input.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encode_documents import unique_fields

KEYS = ('id', 'group', 'text_sha256')


def _string(value):
    if not isinstance(value, str) or not value or value.strip() != value or '\0' in value:
        raise ValueError('missing or ambiguous identifier')
    return value


def _document(row):
    fields = tuple(_string(row[k]) for k in KEYS)
    if not re.fullmatch('[a-f0-9]{64}', fields[-1]):
        raise ValueError('invalid document text digest')
    return fields


def _wording(row):
    if not isinstance(row['text'], str):
        raise ValueError('expected query text')
    return _string(' '.join(re.findall(r'\w+', row['text'].casefold())))


def _admission(row):
    if row['eligible'] is not True or row['fit_admission'] is not True:
        raise ValueError('expected an already admitted TRAIN population')
    value = row.get('strict_inductive_eligible')
    if value is not None and type(value) is not bool:
        raise ValueError('strict eligibility must be true, false, null or absent')
    return value


def _unique(values):
    if not isinstance(values, list) or len({_string(x) for x in values}) != len(values):
        raise ValueError('expected distinct string identifiers')
    return values


def select(documents, queries, candidates, evaluation):
    """Return the original screened order and a stricter mask on *that* query axis."""
    seen = {key: set() for key in KEYS}
    for row in candidates:
        identity = _document(row)
        if identity[0] in seen['id']:
            raise ValueError('duplicate candidate ID')
        for k, value in zip(KEYS, identity, strict=True):
            seen[k].add(value)
    dev_ids, dev_words = set(), set()
    for row in evaluation:
        name = _string(row['id'])
        if name in dev_ids:
            raise ValueError('duplicate evaluation query ID')
        dev_ids.add(name)
        dev_words.add(_wording(row))
    if not seen['id'] or not dev_ids:
        raise ValueError('empty evaluation input')

    train, restricted, missing = {}, set(), set()
    overlap = {k: set() for k in KEYS}
    document_flags = Counter()
    for row in documents:
        identity = _document(row)
        doc, group, _ = identity
        if doc in train:
            raise ValueError('duplicate TRAIN document ID')
        train[doc] = group, _string(row['source'])
        flag = _admission(row)
        document_flags[str(flag)] += 1
        if flag is False:
            restricted.add(group)
        if flag is None:
            missing.add(group)
        for k, value in zip(KEYS, identity, strict=True):
            if value in seen[k]:
                overlap[k].add(group)

    qids, document_order = set(), {}
    kept, sources, explicit, indices, offsets = [], [], [], [], [0]
    counts, reasons, removed, flags, extra = (Counter() for _ in range(5))
    original_links = 0
    for row in queries:
        source, key = _string(row['source']), _string(row['id'])
        if key in qids:
            raise ValueError('duplicate TRAIN query ID')
        qids.add(key)
        flag, positive = _admission(row), _unique(row['positive_ids'])
        excluded = _unique(row.get('excluded_ids', []))
        if not positive or not set(positive).isdisjoint((key, row.get('source_document_id'), *excluded)):
            raise ValueError('missing or forbidden original positive')
        if any(d not in train or train[d][1] != source for d in positive):
            raise ValueError('positive outside its original training source')
        groups = {train[d][0] for d in positive}
        if 'positive_groups' in row and set(row['positive_groups']) != groups:
            raise ValueError('positive family mismatch')
        counts[source] += 1
        original_links += len(positive)
        failed = {f'family_{k}': not groups.isdisjoint(group) for k, group in overlap.items()}
        failed.update(restricted_family=not groups.isdisjoint(restricted), restricted_query=flag is False,
                      dev_query_id=key in dev_ids, dev_wording=_wording(row) in dev_words)
        if any(failed.values()):
            reasons.update(k for k, v in failed.items() if v)
            removed[source] += 1
            continue
        unknown_family = not groups.isdisjoint(missing)
        extra['query'] += int(flag is None)
        extra['family'] += int(unknown_family)
        flags[str(flag)] += 1
        kept.append(key)
        sources.append(source)
        explicit.append(flag is True and not unknown_family)
        indices.extend(document_order.setdefault(d, len(document_order)) for d in positive)
        offsets.append(len(indices))
    if not kept:
        raise ValueError('no eligible training links')
    eligible = np.asarray(explicit, dtype=bool)
    edges = np.asarray(indices, dtype=np.int64)
    starts = np.asarray(offsets, dtype=np.int64)
    direct = edges[np.repeat(eligible, np.diff(starts))]
    ids = list(document_order)
    complete_docs = [ids[i] for i in np.unique(direct)]

    def families(names):
        return len({train[name][0] for name in names})

    complete_sources = Counter(s for s, yes in zip(sources, explicit, strict=True) if yes)
    complete = dict(retained=complete_sources.total(), remaining=dict(complete_sources),
                    retained_links=len(direct), documents=len(complete_docs), families=families(complete_docs),
                    excluded=len(kept) - complete_sources.total(), missing_nonexclusive=dict(extra))
    summary = dict(population=len(qids), original_links=original_links, queries_by_source=dict(counts),
                   removed=dict(removed), nonexclusive=dict(reasons), spectrum=dict(flags),
                   candidate_collision_families={k: len(v) for k, v in overlap.items()},
                   restricted_families=len(restricted), missing_families=len(missing),
                   document_flags=dict(document_flags), retained=len(kept), retained_links=len(indices),
                   documents=len(ids), families=families(ids), remaining=dict(Counter(sources)), explicit=complete)
    selection = dict(train_document_ids=np.asarray(ids), train_query_ids=np.asarray(kept),
                     sources=np.asarray(sources), positive_indices=edges, positive_offsets=starts, explicit=eligible)
    return selection, summary


def records(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(row, dict):
                raise ValueError('expected JSON records')
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    paths = ('train.documents', 'train.queries', 'dev.documents', 'dev.queries')
    try:
        arrays, report = select(*(records(args.directory / (k + '.jsonl')) for k in paths))
        if args.selection:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            with os.fdopen(os.open(args.selection, flags, 0o600), 'wb') as f:
                np.savez(f, **arrays)
        print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError):
        parser.error('invalid or unadmitted population, inconsistent metadata or inaccessible file')


if __name__ == '__main__':
    main()
