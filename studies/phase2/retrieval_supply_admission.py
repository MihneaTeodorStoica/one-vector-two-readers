"""New-supply lexical screening and conservative family propagation.

This is not an independence certificate. Only new candidates are compared;
old reference-reference lexical comparisons and old audits are not rerun.
Publication is staging-only until a separate source-bound review authorizes it.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import replace
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import time

import long_supply_candidates as long_candidates
import scientific_screen as lexical
from confirmation_family import read_pinned_bytes

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
AREA = BASE / 'local/campaign_configs/retrieval_supply_admission_v1'
SCHEMA = 'phase2_expanded_supply_screen/1'
FLOOR = 39752942592


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def forbidden_paths():
    """Use the loader's filename/stat-only boundary before schema or SHA checks."""
    return long_candidates._forbidden_paths()


def read_pin(pin, forbidden):
    path = Path(pin.get('path', pin.get('file', '')))
    if not path.is_absolute():
        path = ROOT / path
    effective = {'path': str(path.absolute()), 'sha256': pin['sha256'], 'bytes': pin['bytes']}
    return read_pinned_bytes(effective, forbidden_paths=forbidden), effective


def load_msqa(pin, forbidden):
    payload, manifest_pin = read_pin(pin, forbidden)
    manifest = json.loads(payload)
    require(manifest['schema'] == 'phase2_retrieval_supply_staging/1'
            and manifest['status'] == 'complete_bounded_interval_not_fitting_admitted',
            'Expected completed quarantined human-selected QA supply')
    tables, bindings = {}, [manifest_pin]
    for name in ('documents.staging.jsonl', 'queries.staging.jsonl'):
        matches = [p for p in manifest['artifacts'] if Path(p['path']).name == name]
        require(len(matches) == 1, 'Ambiguous staged artifact')
        data, bound = read_pin(matches[0], forbidden)
        rows = [json.loads(line) for line in data.splitlines()]
        require(len(rows) == matches[0]['rows'], 'Staged source denominator changed')
        tables[name] = rows
        bindings.append(bound)
    documents, records = [], {}
    for line, row in enumerate(tables['documents.staging.jsonl'], 1):
        require(row['id'] not in records and row['source'] == 'msmarco_qa_v2_1'
                and row['split'] == 'train' and row['eligible'] is False
                and row['fit_admission'] is False and not row['queries'], 'Staged document role changed')
        require(lexical.text_hash(row['text']) == row['text_sha256']
                and lexical.text_hash(lexical.normalized(row['text'])) == row['normalized_sha256'],
                'Staged passage text identity changed')
        pointer = {'path': bindings[1]['path'], 'file_sha256': bindings[1]['sha256'],
                   'jsonl_line': line, 'document_id': row['id'], 'field': 'text'}
        documents.append(lexical.Document(row['id'], 'probe', row['text'], pointer,
                                          group=row['group'], upstream_id=row['upstream_id']))
        keys = {'text_sha256': [row['text_sha256']], 'normalized_sha256': [row['normalized_sha256']],
                'raw_url': sorted({p['url'] for p in row['upstream']['passage_locations'] if p['url']})}
        records[row['id']] = {'source': row['source'], 'group': row['group'],
                              'roles': ['quarantined_train_candidate'], 'keys': keys,
                              'text_available': True, 'protected': False, 'text_required': False,
                              'upstream_id': row['upstream_id'], 'original_row': row}
    queries = tables['queries.staging.jsonl']
    require(len({q['id'] for q in queries}) == len(queries), 'Duplicate original query IDs')
    for query in queries:
        require(query['source'] == 'msmarco_qa_v2_1' and query['split'] == 'train'
                and query['eligible'] is False and query['fit_admission'] is False
                and query['positive_ids'] and set(query['positive_ids']) <= records.keys(),
                'Invalid original human-positive associations')
    return {'documents': documents, 'records': records, 'queries': queries,
            'bindings': bindings, 'coverage': {'source': 'msmarco_qa_v2_1', 'documents': len(documents),
            'queries': len(queries), 'positive_edges': sum(len(q['positive_ids']) for q in queries),
            'natural_long_documents_claimed': False}}


def merge_candidates(parts):
    documents, records, queries, bindings, coverage = [], {}, [], [], []
    for part in parts:
        mapping = {identifier: 'expanded:' + identifier for identifier in part['records']}
        require(not set(mapping.values()) & records.keys(), 'Candidate namespaces overlap')
        for identifier, row in part['records'].items():
            records[mapping[identifier]] = dict(row, id=mapping[identifier], original_id=identifier,
                                               protected=False, text_required=False)
        for doc in part['documents']:
            documents.append(replace(doc, identifier=mapping[doc.identifier], scope='probe'))
        for query in part['queries']:
            require(query['positive_ids'] and set(query['positive_ids']) <= mapping.keys(),
                    'Original candidate positive is not accounted for')
            queries.append(dict(query, id='expanded:' + query['id'], original_query_id=query['id'],
                                positive_ids=[mapping[p] for p in query['positive_ids']],
                                positive_grades={mapping[p]: g for p, g in query.get('positive_grades', {}).items()}))
        bindings.extend(part['bindings'])
        coverage.append(part['coverage'])
    require(len({q['id'] for q in queries}) == len(queries), 'Combined original query identities overlap')
    return {'documents': documents, 'records': records, 'queries': queries,
            'bindings': bindings, 'coverage': coverage}


class Families:
    def __init__(self, identifiers):
        self.parent = {identifier: identifier for identifier in identifiers}
        self.size = dict.fromkeys(self.parent, 1)

    def root(self, identifier):
        while self.parent[identifier] != identifier:
            self.parent[identifier] = self.parent[self.parent[identifier]]
            identifier = self.parent[identifier]
        return identifier

    def join(self, left, right):
        left, right = self.root(left), self.root(right)
        if left != right:
            if self.size[left] < self.size[right]:
                left, right = right, left
            self.parent[right] = left
            self.size[left] += self.size[right]


def reverse_containment_backend():
    """Only candidate units query indexed references; never reference-reference."""
    tree = ast.parse(inspect.getsource(lexical.indexed_containment))
    target = ast.dump(ast.parse('references + probe', mode='eval').body)
    count = 0

    class Adapt(ast.NodeTransformer):
        def visit_For(self, node):
            nonlocal count
            if isinstance(node.target, ast.Name) and node.target.id == 'ref' and ast.dump(node.iter) == target:
                node.iter = ast.copy_location(ast.Name(id='references', ctx=ast.Load()), node.iter)
                count += 1
            return self.generic_visit(node)

    tree = ast.fix_missing_locations(Adapt().visit(tree))
    require(count == 1, 'Immutable containment loop no longer matches explicit reverse adapter')
    namespace = dict(vars(lexical))
    exec(compile(tree, str(lexical.__file__) + ':new_candidate_reverse', 'exec'), namespace)
    return namespace['indexed_containment'], hashlib.sha256(ast.dump(tree).encode()).hexdigest()


def reference_blocks(references, token_budget):
    block, count = [], 0
    for doc in references:
        if block and (count + len(doc.tokens) > token_budget or len(block) == 65535):
            yield block
            block, count = [], 0
        block.append(doc)
        count += len(doc.tokens)
    if block:
        yield block


def screen(candidates, references, *, reverse_block_tokens=2000000):
    probe, refs = candidates['documents'], references['documents']
    candidate_records, reference_records = candidates['records'], references['records']
    require(probe and refs and len(probe) <= 65535, 'Nonempty populations and safe uint16 candidate axis required')
    require(type(reverse_block_tokens) is int and reverse_block_tokens > 0, 'Invalid reverse index budget')
    require(len({d.identifier for d in probe}) == len(probe)
            and len({d.identifier for d in refs}) == len(refs), 'Repeated text identifiers')
    require(not candidate_records.keys() & reference_records.keys(), 'Reference/candidate identifiers overlap')
    require({d.identifier for d in probe} == {k for k,v in candidate_records.items() if v['text_available']},
            'Candidate text availability differs from resolved natural texts')
    require({d.identifier for d in refs} == {k for k,v in reference_records.items() if v['text_available']},
            'Reference text availability differs from resolved natural texts')
    for row in reference_records.values():
        require(type(row.get('protected')) is bool and type(row.get('text_required')) is bool,
                'Explicit reference protection/text requirement required')
    missing_required = [identifier for identifier, row in reference_records.items()
                        if row['text_required'] and not row['text_available']]
    require(not missing_required, f'Required evaluation reference text unresolved: {missing_required[:10]}')
    all_records = reference_records | candidate_records
    families = Families(all_records)
    known_groups = {}
    for identifier, row in reference_records.items():
        if row.get('group'):
            key = row['group']
            if key in known_groups:
                families.join(identifier, known_groups[key])
            else:
                known_groups[key] = identifier
    already_protected_roots = {families.root(identifier) for identifier, row in reference_records.items()
                               if row['protected']}
    initially_blocked_fit = {identifier for identifier, row in reference_records.items()
                             if 'initial_fit' in row['roles'] and families.root(identifier) in already_protected_roots}
    candidate_groups = {}
    for identifier, row in candidate_records.items():
        if row.get('group'):
            key = (row['source'], row['group'])
            if key in candidate_groups:
                families.join(identifier, candidate_groups[key])
            else:
                candidate_groups[key] = identifier
    for query in candidates['queries']:
        require(query['positive_ids'] and set(query['positive_ids']) <= candidate_records.keys(),
                'Missing original candidate positive')
        for identifier in query['positive_ids'][1:]:
            families.join(query['positive_ids'][0], identifier)
    key_index, metadata_edges = defaultdict(list), []
    for identifier, row in reference_records.items():
        for kind, values in row['keys'].items():
            require(isinstance(values, list) and all(isinstance(value, str) for value in values), 'Untyped identity values')
            for value in set(values):
                key_index[kind, value].append(identifier)
    for identifier, row in candidate_records.items():
        for kind, values in row['keys'].items():
            require(isinstance(values, list) and all(isinstance(value, str) for value in values), 'Untyped identity values')
            for value in sorted(set(values)):
                for other in key_index[kind, value]:
                    families.join(identifier, other)
                    metadata_edges.append({'candidate_id': identifier, 'other_id': other,
                                           'key_type': kind, 'key_value': value})
                key_index[kind, value].append(identifier)
    vocabulary = lexical.encode_tokens(probe + refs)
    audit = lexical.Audit(probe)
    methods = {'vocabulary_size': vocabulary,
               'exact_title': lexical.title_and_exact(audit, probe, refs),
               'full_cosine': lexical.full_cosine(audit, probe, refs),
               'reference_unit_in_candidate': lexical.indexed_containment(audit, probe, refs)}
    reverse, reverse_sha = reverse_containment_backend()
    index = {doc.identifier: i for i, doc in enumerate(probe)}
    reverse_stats = Counter()
    for block in reference_blocks(refs, reverse_block_tokens):
        class ReverseAudit:
            def add(self, owner, candidate, reason, evidence):
                audit.add(index[candidate.identifier], block[owner], 'candidate_unit_in_reference:' + reason,
                          {'direction': 'candidate_unit_in_reference',
                           'original_argument_roles': {'probe': 'reference', 'reference': 'candidate'},
                           'original_evidence': evidence})
        reverse_stats.update(reverse(ReverseAudit(), block, probe))
        reverse_stats['blocks'] += 1
    methods['candidate_unit_in_reference'] = dict(reverse_stats, executed_ast_sha256=reverse_sha,
                                                  target_tokens_per_block=reverse_block_tokens)
    witnesses = list(audit.witnesses.values())
    for witness in witnesses:
        families.join(witness['probe_id'], witness['reference_id'])
    components = defaultdict(list)
    for identifier in all_records:
        components[families.root(identifier)].append(identifier)
    group_ids, blocked, protection = {}, set(), {}
    for members in components.values():
        members.sort()
        group = 'expanded-family:' + hashlib.sha256(canonical(members).encode()).hexdigest()
        protected = [identifier for identifier in members if all_records[identifier].get('protected')]
        for identifier in members:
            group_ids[identifier] = group
            if protected:
                blocked.add(identifier)
                protection[identifier] = protected
    admitted_ids = {d.identifier for d in probe} - blocked
    admitted_queries, excluded_queries = [], []
    for query in candidates['queries']:
        if set(query['positive_ids']) <= admitted_ids:
            groups = {group_ids[p] for p in query['positive_ids']}
            require(len(groups) == 1, 'An original multi-positive query straddles exclusion components')
            admitted_queries.append(dict(query, group=next(iter(groups))))
        else:
            excluded_queries.append({'id': query['id'], 'positive_ids': query['positive_ids'],
                                     'reason': 'at_least_one_original_positive_excluded_or_unresolved'})
    return {'schema': SCHEMA, 'methods': methods, 'group_ids': group_ids,
            'candidate_ids_surviving_declared_rules': sorted(admitted_ids),
            'blocked_ids': sorted(blocked), 'protection': protection,
            'metadata_edges': metadata_edges, 'lexical_witnesses': witnesses,
            'candidate_queries_surviving_declared_rules': admitted_queries,
            'excluded_queries': excluded_queries,
            'coverage': {'candidates': candidates['coverage'], 'references': references['coverage'],
                         'candidate_metadata_records': len(candidate_records), 'candidate_texts': len(probe),
                         'reference_metadata_records': len(reference_records), 'reference_texts': len(refs),
                         'metadata_only_protected_references': sum(r['protected'] and not r['text_available'] for r in reference_records.values()),
                         'components': len(components), 'candidate_surviving_documents': len(admitted_ids),
                         'candidate_surviving_queries': len(admitted_queries),
                         'candidate_surviving_original_positive_edges': sum(len(q['positive_ids']) for q in admitted_queries),
                         'already_protected_initial_fit_documents': sorted(initially_blocked_fit),
                         'newly_blocked_initial_fit_documents': sorted(identifier for identifier in blocked
                             if identifier in reference_records and 'initial_fit' in reference_records[identifier]['roles']
                             and identifier not in initially_blocked_fit)},
            'limits': ['Lexical thresholds and known metadata families, not semantic independence or unknown upstream pretraining clearance.',
                       'Unused/unresolved heldout source descriptions receive metadata-key protection only; all required evaluation texts must resolve.',
                       'Same-query positive components are conservative exclusion units, not proven common-content families.',
                       'No positive-label transfer; a query is dropped rather than having any original positive removed.',
                       'No model/encoder/tokenizer/final-query/qrel/score access; no original population or cache mutation.']}


class Writer:
    def __init__(self, output, maximum_bytes):
        self.output, self.maximum_bytes, self.bytes, self.artifacts = output, maximum_bytes, 0, []

    def jsonl(self, name, rows):
        path, count, uncompressed_bytes = self.output / name, 0, 0
        compressed = name.endswith('.gz')
        with path.open('xb') as handle:
            # Charge actual bytes before every physical write, including gzip
            # headers/trailers; compression never relaxes the aggregate cap.
            class BoundedOutput:
                def write(inner, data):
                    require(self.bytes + len(data) + (1 << 20) <= self.maximum_bytes,
                            'Screen output byte budget exhausted')
                    written = handle.write(data)
                    self.bytes += written
                    return written

                def flush(inner):
                    handle.flush()

            bounded = BoundedOutput()
            stream = gzip.GzipFile(filename='', mode='wb', fileobj=bounded,
                                   compresslevel=1, mtime=0) if compressed else bounded
            try:
                for row in rows:
                    data = (canonical(row) + '\n').encode()
                    stream.write(data)
                    uncompressed_bytes += len(data)
                    count += 1
            finally:
                if compressed:
                    stream.close()
        self.artifacts.append({'path': str(path), 'sha256': digest(path), 'bytes': path.stat().st_size,
                               'rows': count, 'compression': 'gzip' if compressed else 'none',
                               'uncompressed_bytes': uncompressed_bytes})


def run(declaration, output):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Screening runs in a fresh CUDA-hidden process')
    require(declaration['schema'] == SCHEMA and declaration['role'] == 'prospective_screen_only',
            'Explicit staging-only screen declaration required')
    require(type(declaration['maximum_output_bytes']) is int and 0 < declaration['maximum_output_bytes'] <= 2 * (1 << 30),
            'Bound screen output to2GiB')
    committed = declaration['other_committed_bytes']
    require(type(committed) is int and committed >= 0, 'Explicit nonnegative outstanding storage commitments required')
    output = Path(output).resolve()
    require(output.is_relative_to(AREA.resolve()) and not output.exists(), 'Exclusive new screen namespace required')
    require(shutil.disk_usage(BASE).free >= FLOOR + committed + declaration['maximum_output_bytes'],
            'Protected storage floor and outstanding commitments would be breached')
    forbidden = forbidden_paths()
    own_sources = {'screen': Path(__file__), 'lexical': Path(lexical.__file__),
                   'references': BASE / 'supply_reference_catalog.py', 'long_candidates': BASE / 'long_supply_candidates.py'}
    for name, path in own_sources.items():
        require(declaration['sources'][name] == digest(path), 'Prospective implementation changed: ' + name)
    started = time.perf_counter()
    from supply_reference_catalog import load as load_references
    from long_supply_candidates import load as load_long
    ref_bytes, ref_pin = read_pin(declaration['reference_declaration'], forbidden)
    long_bytes, long_pin = read_pin(declaration['long_candidate_declaration'], forbidden)
    references = load_references(json.loads(ref_bytes))
    candidates = merge_candidates([load_msqa(declaration['msqa_manifest'], forbidden), load_long(json.loads(long_bytes))])
    result = screen(candidates, references, reverse_block_tokens=declaration['reverse_block_tokens'])
    output.mkdir(parents=True, exist_ok=False)
    writer = Writer(output, declaration['maximum_output_bytes'])
    writer.jsonl('metadata_edges.jsonl', result.pop('metadata_edges'))
    writer.jsonl('lexical_witnesses.jsonl.gz', result.pop('lexical_witnesses'))
    writer.jsonl('family_membership.jsonl', ({'id': identifier, 'group': group,
                  'protected_component': identifier in result['protection'],
                  'protected_reference_ids': result['protection'].get(identifier, [])}
                  for identifier, group in sorted(result['group_ids'].items())))
    survivors = set(result.pop('candidate_ids_surviving_declared_rules'))
    writer.jsonl('candidate.documents.screened.jsonl', ({'id': doc.identifier,
                  'group': result['group_ids'][doc.identifier], 'source': candidates['records'][doc.identifier]['source'],
                  'split': 'train', 'text': doc.text, 'text_sha256': lexical.text_hash(doc.text),
                  'queries': [], 'eligible': False, 'fit_admission': False,
                  'passes_declared_screen': doc.identifier in survivors,
                  'role': 'screened_pending_independent_admission_review',
                  'source_pointer': doc.pointer, 'original_id': candidates['records'][doc.identifier]['original_id']}
                  for doc in candidates['documents']))
    writer.jsonl('candidate.queries.screened.jsonl', (dict(query, eligible=False, fit_admission=False,
                  role='screened_pending_independent_admission_review')
                  for query in result.pop('candidate_queries_surviving_declared_rules')))
    writer.jsonl('excluded_queries.jsonl', result.pop('excluded_queries'))
    writer.jsonl('unresolved_candidates.jsonl', ({'id': identifier, **row, 'eligible': False, 'fit_admission': False}
                  for identifier, row in candidates['records'].items() if not row['text_available']))
    result.pop('group_ids')
    result.pop('protection')
    result['bindings'] = {'declaration': declaration, 'references': references['bindings'],
                          'candidates': candidates['bindings'], 'component_declarations': [ref_pin, long_pin]}
    result.update(status='complete_screen_not_fitting_admitted', artifacts=writer.artifacts,
                  wall_seconds_before_manifest=time.perf_counter() - started,
                  fitting_admission_granted=False, original_datasets_modified=False)
    data = (canonical(result) + '\n').encode()
    require(writer.bytes + len(data) <= writer.maximum_bytes, 'Screen manifest exceeds reserved bytes')
    (output / 'manifest.json').write_bytes(data)
    return {'manifest': str(output / 'manifest.json'), 'sha256': digest(output / 'manifest.json'),
            'coverage': result['coverage'], 'status': result['status']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--declaration', required=True)
    parser.add_argument('--declaration-sha256', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.declaration).absolute()
    data, _ = read_pin({'path': str(path), 'sha256': args.declaration_sha256, 'bytes': path.stat().st_size}, forbidden_paths())
    print(canonical(run(json.loads(data), args.output)), flush=True)


if __name__ == '__main__':
    main()
