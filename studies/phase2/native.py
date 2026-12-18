"""Phase2 corpus/query/qrels contracts; no legacy source-recovery scorer."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from encoding import BASE, digest

# Phase2-only dependencies; existing locked numerical packages take precedence.
sys.path.append(str(BASE / 'local/deps'))
import ir_measures


class FeatureStore:
    """Read-only memory-mapped frozen features, authenticated before use."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        if not self.manifest.get('complete'):
            raise ValueError('Feature population is incomplete')
        self.rows = []
        self.by_id = {}
        for entry in self.manifest['shards']:
            path = self.directory / entry['file']
            if digest(path) != entry['sha256']:
                raise ValueError('Feature shard changed')
            value = torch.load(path, weights_only=False, mmap=True, map_location='cpu')
            if value['identity'] != self.manifest['identity']:
                raise ValueError('Feature shard belongs to another population')
            for metadata in value['records']:
                start, length = metadata['offset'], metadata['leaves']
                row = {**metadata, 'leaves': value['vectors'][start:start + length],
                       'counts': torch.tensor(metadata['counts'], dtype=torch.float32)}
                if row['id'] in self.by_id:
                    raise ValueError('Duplicate feature document/query ID')
                self.by_id[row['id']] = row
                self.rows.append(row)
        if len(self.rows) != sum(entry['records'] for entry in self.manifest['shards']):
            raise ValueError('Feature record count differs from manifest')

    def query(self, identifier):
        if self.manifest['identity']['role'] != 'query':
            raise ValueError('Document-prefix features cannot serve as native query features')
        row = self.by_id[identifier]
        return F.normalize((row['leaves'] * row['counts'][:, None]).sum(0), dim=0)


def read_queries(path, allowed_sources, split):
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)
            if row['source'] not in allowed_sources or row['split'] != split:
                continue
            native_readonly = (split in {'dev', 'confirmation'} and row.get('role') == 'native_official_query_only'
                               and row.get('fit_admission') is False and row.get('eligible') is None)
            if (row.get('eligible') is not True and not native_readonly) or (split == 'train' and row.get('fit_admission') is False):
                raise ValueError('Query is neither eligible fitting data nor an explicitly readonly native evaluation query')
            if not row['positive_ids']:
                raise ValueError('Native query lacks a judged positive')
            rows.append(row)
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Empty or duplicate-ID query population')
    return rows


class NativeRanker:
    """Reusable exact ranker; canonical tie metadata is built once per corpus."""
    def __init__(self, document_ids):
        self.document_ids = list(document_ids)
        if len(set(document_ids)) != len(document_ids):
            raise ValueError('Duplicate native candidate IDs')
        order = np.argsort(np.asarray(document_ids, dtype=str), kind='stable')
        self.id_rank = np.empty(len(order), dtype=np.int64)
        self.id_rank[order] = np.arange(len(order))

    def top(self, scores, admissible=None, cutoff=1000):
        """Apply official eligibility BEFORE top-k; exact ties use descending ID."""
        scores = np.asarray(scores)
        if scores.ndim != 1 or len(scores) != len(self.document_ids) or not np.isfinite(scores).all():
            raise ValueError('Invalid native score axis or nonfinite score')
        eligible = np.ones(len(scores), dtype=bool) if admissible is None else np.asarray(admissible, dtype=bool)
        if eligible.shape != scores.shape or not eligible.any():
            raise ValueError('Invalid or empty native candidate population')
        positions = np.flatnonzero(eligible)
        order = np.lexsort((-self.id_rank[positions], -scores[positions]))[:cutoff]
        return [(self.document_ids[i], float(scores[i])) for i in positions[order]]


def _minimum_negative_cover(negative, mandatory, capacity, rng):
    """Find feasible per-query negative coverage without order-dependent overflow."""
    missing = np.flatnonzero(~negative[:, list(mandatory)].any(1))
    if not len(missing):
        return []
    available = rng.permutation(np.flatnonzero(negative[missing].any(0)))
    packed = np.packbits(negative[missing][:, available], axis=0, bitorder='little').T
    patterns, positions = np.unique(packed, axis=0, return_index=True)
    bits = [int.from_bytes(pattern.tobytes(), 'little') for pattern in patterns]
    failed = set()

    def cover(uncovered, slots):
        if not uncovered:
            return ()
        if slots < 1 or (uncovered, slots) in failed:
            return None
        options = [i for i, pattern in enumerate(bits) if pattern & uncovered]
        if not options or max((bits[i] & uncovered).bit_count() for i in options) * slots < uncovered.bit_count():
            return None
        needed = [1 << i for i in range(len(missing)) if uncovered & (1 << i)]
        constrained = min(needed, key=lambda bit: sum(bool(pattern & bit) for pattern in bits))
        options = sorted((i for i in options if bits[i] & constrained),
                         key=lambda i: -(bits[i] & uncovered).bit_count())
        for i in options:
            remaining = cover(uncovered & ~bits[i], slots - 1)
            if remaining is not None:
                return (i, *remaining)
        failed.add((uncovered, slots))
        return None

    selected = cover((1 << len(missing)) - 1, capacity)
    if selected is None:
        raise ValueError('No exact-size candidate pool can cover every query with a legal nonpositive after mandatory positives/provided negatives')
    return [int(available[positions[i]]) for i in selected]


def native_metrics(queries, runs, cutoffs=(10, 100, 1000)):
    """Use released trec_eval-backed metrics, preserving all judged positives."""
    measures = [ir_measures.nDCG @ 10, ir_measures.RR @ 100]
    measures.extend(ir_measures.R @ k for k in cutoffs)
    qrels = []
    scored = []
    expected = {q['id'] for q in queries}
    if set(runs) != expected:
        raise ValueError('Run/query population differs')
    for query in queries:
        grades = query.get('positive_grades', {})
        for identifier in query['positive_ids']:
            qrels.append(ir_measures.Qrel(query['id'], identifier, int(grades.get(identifier, 1))))
        for identifier, score in runs[query['id']]:
            scored.append(ir_measures.ScoredDoc(query['id'], identifier, score))
    individual = list(ir_measures.iter_calc(measures, qrels, scored))
    per_query = {qid: {} for qid in expected}
    for value in individual:
        per_query[value.query_id][str(value.measure)] = float(value.value)
    aggregate = {str(measure): float(np.mean([per_query[qid][str(measure)] for qid in sorted(expected)]))
                 for measure in measures}
    return {'query_macro': aggregate, 'per_query': per_query, 'query_count': len(queries),
            'evaluator': 'ir_measures trec_eval-backed', 'ir_measures_version': ir_measures.__version__,
            'tie_policy': 'trec_eval descending document ID for exact score ties; no tolerance for near ties',
            'candidate_policy': 'caller supplies complete native corpus and applies official eligibility before ranking; all qrels retained'}
