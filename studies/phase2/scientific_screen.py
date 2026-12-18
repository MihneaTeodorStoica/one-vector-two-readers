"""CPU-only, private overlap audit of the already acquired 1,000-paper PeS2o probe.

This is NOT an acquisition, fitting admission, encoder inventory or outcome audit.
All text witnesses point into existing private source files; no text is exported.
The JSON report documents the lexical gate and its unresolved identity limits.
V2 retains directed containment evidence and independently proves every exclusion
from the serialized witness graph; the v1 execution and namespace sources remain
immutable. Neither version admits fitting data or proves duplicate-paper identity.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np
import scipy
from scipy.sparse import csr_matrix
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

from acquisition import normalized, sha256

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
LOCAL = BASE / "local"
LEGACY_OUTPUT_ROOT = LOCAL / "scientific_screen_probe_v1"
OUTPUT_ROOT = LOCAL / "scientific_screen_probe_v2"
REPORT = BASE / "scientific_screen_probe_v2.json"
K = 5
NEAR_CONTAINMENT = 0.80
MIN_NEAR_SHINGLES = 32
WINDOW = 128
STRIDE = 64


def text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def jsonl(path):
    with path.open() as handle:
        for number, line in enumerate(handle, 1):
            yield number, json.loads(line)


class Inputs:
    def __init__(self):
        self.items = {}

    def bind(self, path, expected=None, fields=()):
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        # Neither opening nor hashing native final-query/outcome files is needed.
        if path.name.endswith(".queries.jsonl") or "outcomes" in path.parts:
            raise ValueError("Query payload/outcome input is forbidden")
        relative = str(path.relative_to(ROOT))
        if relative not in self.items:
            self.items[relative] = {"path": relative, "sha256": sha256(path),
                                    "bytes": path.stat().st_size, "fields_accessed": []}
        item = self.items[relative]
        if expected is not None and item["sha256"] != expected:
            raise ValueError(f"Immutable input changed: {relative}")
        item["fields_accessed"] = sorted(set(item["fields_accessed"]) | set(fields))
        return path

    def metadata(self, path, expected=None):
        return json.loads(self.bind(path, expected, ["metadata_only"]).read_text())

    def artifact(self, manifest, name, fields=()):
        matches = [item for item in manifest["artifacts"] if Path(item["path"]).name == name]
        if len(matches) != 1:
            raise ValueError(f"Expected one declared artifact: {name}")
        item = matches[0]
        return self.bind(item["path"], item["sha256"], fields)

    def pointer(self, path, **selector):
        return {"path": str(path.relative_to(ROOT)),
                "file_sha256": self.items[str(path.relative_to(ROOT))]["sha256"], **selector}


def qasper_sources(path):
    """Project source fields without decoding QASPER's question/answer values.

    Raw-file hashes necessarily cover all bytes. The scanner skips non-source
    values lexically; json.JSONDecoder is invoked only for object keys and the
    title, abstract and full_text source fields, never for the qas value.
    """
    raw = path.read_text()
    decoder = json.JSONDecoder()

    def whitespace(pos):
        while pos < len(raw) and raw[pos].isspace():
            pos += 1
        return pos

    def skip_value(pos):
        quoted, escaped, depth = False, False, 0
        for cursor in range(pos, len(raw)):
            char = raw[cursor]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
                continue
            if char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
            elif char in "]}":
                if depth == 0:
                    return cursor
                depth -= 1
            elif char == "," and depth == 0:
                return cursor
        raise ValueError("Unterminated QASPER value")

    pos = whitespace(0)
    if raw[pos] != "{":
        raise ValueError("Expected QASPER document map")
    pos = whitespace(pos + 1)
    while raw[pos] != "}":
        identifier, pos = decoder.raw_decode(raw, pos)
        pos = whitespace(pos)
        if raw[pos] != ":":
            raise ValueError("Malformed QASPER document key")
        pos = whitespace(pos + 1)
        if raw[pos] != "{":
            raise ValueError("Expected QASPER source object")
        pos = whitespace(pos + 1)
        paper = {}
        while raw[pos] != "}":
            key, pos = decoder.raw_decode(raw, pos)
            pos = whitespace(pos)
            if raw[pos] != ":":
                raise ValueError("Malformed QASPER field")
            pos = whitespace(pos + 1)
            if key in {"title", "abstract", "full_text"}:
                paper[key], pos = decoder.raw_decode(raw, pos)
            else:
                pos = skip_value(pos)
            pos = whitespace(pos)
            if raw[pos] == ",":
                pos = whitespace(pos + 1)
            elif raw[pos] != "}":
                raise ValueError("Malformed QASPER field delimiter")
        yield identifier, paper
        pos = whitespace(pos + 1)
        if raw[pos] == ",":
            pos = whitespace(pos + 1)
        elif raw[pos] != "}":
            raise ValueError("Malformed QASPER document delimiter")


@dataclass
class Document:
    identifier: str
    scope: str
    text: str
    pointer: dict
    title: str = ""
    group: str | None = None
    upstream_id: str | None = None
    pieces: list = field(default_factory=list)
    normal: str = ""
    tokens: np.ndarray | None = None
    title_pointer: dict | None = None

    def metadata(self):
        return {"id": self.identifier, "scope": self.scope, "group": self.group,
                "upstream_id": self.upstream_id, "text_sha256": text_hash(self.text),
                "normalized_sha256": text_hash(self.normal), "normalized_tokens": len(self.tokens),
                "title_present": bool(self.title), "title_sha256": text_hash(self.title) if self.title else None,
                "private_text_reference": self.pointer, "fit_admission": False}


def load_population(inputs):
    probe_manifest = inputs.metadata(BASE / "pes2o_acquisition_probe.json")
    inputs.metadata(BASE / "reviews/scientific_expansion_initial.json")
    acquisition_path = inputs.artifact(probe_manifest, "raw_sample1000.jsonl", ["id", "source", "text", "added", "created", "version"])
    lengths_path = inputs.artifact(probe_manifest, "lengths1000.jsonl", ["id"])
    probe = []
    for line, row in jsonl(acquisition_path):
        if row["source"] != "s2orc/train" or row["version"] != "v2":
            raise ValueError("Probe source/release differs")
        first = row["text"].split("\n\n", 1)[0].strip()
        # PeS2o has no title field. A short first paragraph is a candidate title,
        # usable for conservative exclusion, never an authoritative identity.
        title = first if 3 <= len(normalized(first).split()) and len(first) <= 500 else ""
        pointer = inputs.pointer(acquisition_path, jsonl_line=line, field="text")
        probe.append(Document("pes2o:v2:" + str(row["id"]), "probe", row["text"], pointer,
                              title, upstream_id=str(row["id"]),
                              title_pointer=pointer | {"derived_field": "first_double_newline_paragraph"}))
    if len(probe) != 1000 or len({d.identifier for d in probe}) != 1000:
        raise ValueError("Expected the exact 1,000 unique acquired records")
    lengths = [row for _, row in jsonl(lengths_path)]
    if {str(r["id"]) for r in lengths} != {d.upstream_id for d in probe}:
        raise ValueError("Length inventory and raw sample IDs differ")
    return probe, probe_manifest, lengths


def load_references(inputs):
    initial = inputs.metadata(BASE / "population_reservation_initial.json")
    prepared = inputs.metadata(initial["data_manifest"]["path"], initial["data_manifest"]["sha256"])
    prior = inputs.metadata(LOCAL / "prepared/overlap.json")
    equivalence = inputs.metadata(LOCAL / "phase1_prepared_text_equivalence.json")
    references, phase1_counts = [], Counter()
    for item in prior["phase1_sources"]:
        path = inputs.bind(item["path"], item["sha256"], item["fields_read"])
        if path.suffix == ".json":
            split = path.name.split("-")[1]
            for identifier, paper in sorted(qasper_sources(path)):
                fields = [("title", paper["title"]), ("abstract", paper["abstract"])]
                for si, section in enumerate(paper["full_text"]):
                    fields.append((f"full_text[{si}].section_name", section.get("section_name") or ""))
                    fields.extend((f"full_text[{si}].paragraphs[{pi}]", paragraph)
                                  for pi, paragraph in enumerate(section["paragraphs"]))
                fields = [(key, value) for key, value in fields if value]
                text = "\n\n".join(value for _, value in fields)
                pieces, offset = [], 0
                for key, value in fields:
                    size = len(normalized(value).split())
                    if key != "title":
                        pieces.append((offset, offset + size, key))
                    offset += size
                pointer = inputs.pointer(path, json_document_key=identifier,
                                         fields=[key for key, _ in fields], split=split)
                references.append(Document("phase1:qasper:" + identifier, "phase1_qasper", text,
                                           pointer, paper["title"], upstream_id=identifier, pieces=pieces,
                                           title_pointer=pointer | {"field": "title"}))
                phase1_counts["qasper_" + split] += 1
        else:
            import pyarrow.parquet as pq
            domain = "biology" if "biology" in path.name else "economics"
            for line, row in enumerate(pq.read_table(path, columns=["id", "content"]).to_pylist()):
                references.append(Document(f"phase1:bright:{domain}:{row['id']}", "phase1_bright_" + domain,
                                           row["content"], inputs.pointer(path, parquet_row_zero_based=line,
                                                                          document_id=row["id"], field="content"),
                                           upstream_id=str(row["id"])))
                phase1_counts["bright_" + domain] += 1
    if sum(phase1_counts.values()) != prior["phase1_documents"] or sum(
            value for key, value in phase1_counts.items() if key.startswith("qasper_")) != equivalence["reconstructed_documents"]:
        raise ValueError("Incomplete all-Phase1 reference population")

    scifact_ref = initial["fresh_confirmation"]["scifact_secondary"]
    scifact = inputs.metadata(scifact_ref["manifest"], scifact_ref["manifest_sha256"])
    path = inputs.artifact(scifact, "corpus.documents.jsonl", ["id", "upstream_id", "text", "text_sha256", "upstream_fields.title", "upstream_fields.text"])
    scifact_ids = set()
    for line, row in jsonl(path):
        title, abstract = row["upstream_fields"]["title"], row["upstream_fields"]["text"]
        if row["text"] != "\n\n".join(value for value in (title, abstract) if value) or text_hash(row["text"]) != row["text_sha256"]:
            raise ValueError("SciFact native/source-field assembly changed")
        start = len(normalized(title).split())
        pointer = inputs.pointer(path, jsonl_line=line, document_id=row["id"], field="text")
        references.append(Document(row["id"], "scifact_all_candidates", row["text"], pointer,
                                   title, upstream_id=row["upstream_id"],
                                   pieces=[(start, start + len(normalized(abstract).split()), "upstream_fields.text_abstract")],
                                   title_pointer=pointer | {"field": "upstream_fields.title"}))
        scifact_ids.add(row["upstream_id"])
    if len(scifact_ids) != 5183 or scifact["candidate_corpus_documents"] != 5183:
        raise ValueError("Incomplete SciFact candidate reference axis")

    mldr_decision = inputs.metadata(BASE / "mldr_population_exposure_v1.json")
    mf = inputs.metadata(mldr_decision["basis"]["family_manifest"], mldr_decision["basis"]["family_manifest_sha256"])
    inputs.bind(mf["prepared_manifest"]["path"], mf["prepared_manifest"]["sha256"], ["metadata_only"])
    mldr = inputs.metadata(mf["native_manifest"]["manifest"], mf["native_manifest"]["manifest_sha256"])
    mcp = inputs.artifact(mf, "confirmation.query_clusters.jsonl", ["id", "group", "source_document_id", "role", "fit_admission"])
    mclusters = [(line, row) for line, row in jsonl(mcp)]
    if len(mclusters) != 800 or len({row["id"] for _, row in mclusters}) != 800:
        raise ValueError("MLDR must include ALL800 official owners, not fresh-only795")
    mgroups = {row["group"] for _, row in mclusters}
    mp = inputs.bind(mf["document_metadata"]["path"], mf["document_metadata"]["sha256"],
                     ["id", "group", "source", "upstream_id", "text_sha256", "normalized_sha256", "query_ids"])
    mmetadata = {row["id"]: (line, row) for line, row in jsonl(mp) if row["group"] in mgroups}
    if len(mgroups) != mf["official_final_groups"] or any(row["source"] != "mldr_en" for _, row in mmetadata.values()):
        raise ValueError("MLDR operational family membership changed or needs another text resolver")
    native_path = inputs.artifact(mldr, "corpus.documents.jsonl", ["id", "upstream_id", "text", "text_sha256"])
    mresolved, native_count = {}, 0
    for line, row in jsonl(native_path):
        native_count += 1
        if row["id"] not in mmetadata:
            continue
        meta_line, meta = mmetadata[row["id"]]
        if (row["upstream_id"] != meta["upstream_id"] or text_hash(row["text"]) != meta["text_sha256"]
                or row["text_sha256"] != meta["text_sha256"]
                or text_hash(normalized(row["text"])) != meta["normalized_sha256"]):
            raise ValueError("MLDR protected metadata/native text mapping conflict")
        pointer = inputs.pointer(native_path, jsonl_line=line, document_id=row["id"], field="text")
        references.append(Document(row["id"], "mldr_all_final_owner_family_members", row["text"], pointer,
                                   group=meta["group"], upstream_id=row["upstream_id"]))
        mresolved[row["id"]] = pointer | {"text_sha256": meta["text_sha256"], "metadata_line": meta_line}
    native_family_members = len(mresolved)
    if native_count != mldr["candidate_corpus_documents"]:
        raise ValueError("Incomplete native MLDR corpus")
    # Some already-audited aliases live only in the fitting preparation, not the
    # official200k candidate corpus. Protected means every known family member,
    # including excluded training aliases; resolving just native owners is not
    # exhaustive. Resolve these through the sealed document-only exports.
    missing = set(mmetadata) - set(mresolved)
    needed_files = {
        f"{mmetadata[identifier][1]['split']}.documents.jsonl"
        if mmetadata[identifier][1]["eligible"] else "excluded.documents.jsonl"
        for identifier in missing
    }
    for name in sorted(needed_files):
        prepared_path = inputs.artifact(prepared, name, ["id", "group", "upstream_id", "text", "text_sha256"])
        for line, row in jsonl(prepared_path):
            if row["id"] not in missing:
                continue
            meta_line, meta = mmetadata[row["id"]]
            if (row["group"] != meta["group"] or row["upstream_id"] != meta["upstream_id"]
                    or row["text_sha256"] != meta["text_sha256"]
                    or text_hash(row["text"]) != meta["text_sha256"]
                    or text_hash(normalized(row["text"])) != meta["normalized_sha256"]):
                raise ValueError("Prepared protected MLDR alias/text mapping conflict")
            pointer = inputs.pointer(prepared_path, jsonl_line=line, document_id=row["id"], field="text")
            references.append(Document(row["id"], "mldr_all_final_owner_family_members", row["text"], pointer,
                                       group=meta["group"], upstream_id=row["upstream_id"]))
            mresolved[row["id"]] = pointer | {"text_sha256": meta["text_sha256"], "metadata_line": meta_line}
            missing.remove(row["id"])
    if missing:
        raise ValueError(f"Protected MLDR aliases lack source text: {sorted(missing)}")
    mappings = []
    for line, row in mclusters:
        _, meta = mmetadata[row["source_document_id"]]
        if (meta["group"] != row["group"] or row["id"] not in meta["query_ids"]
                or row["role"] != "query_cluster_metadata_only" or row["fit_admission"] is not False):
            raise ValueError("MLDR query-owner/group/document metadata mapping conflict")
        mappings.append({"scope": "mldr", "query_id": row["id"], "group": row["group"],
                         "source_document_id": row["source_document_id"],
                         "cluster_metadata": inputs.pointer(mcp, jsonl_line=line),
                         "resolved_private_source_text": mresolved[row["source_document_id"]]})

    legal_permission = inputs.metadata(BASE / "population_reservation_legal_v1.json")
    legal_decision_ref = legal_permission["legal_exposure_decision"]
    legal_decision = inputs.metadata(legal_decision_ref["path"], legal_decision_ref["sha256"])
    lf = inputs.metadata(legal_decision["basis"]["family_manifest"], legal_decision["basis"]["family_manifest_sha256"])
    inputs.bind(legal_permission["legal_prepared_manifest"]["path"], legal_permission["legal_prepared_manifest"]["sha256"], ["metadata_only"])
    inputs.bind(lf["prepared_manifest"], lf["prepared_manifest_sha256"], ["metadata_only"])
    legal = inputs.metadata(lf["native_v2_manifest"], lf["native_v2_manifest_sha256"])
    lcp = inputs.artifact(lf, "confirmation.query_clusters.jsonl", ["id", "group", "source_document_id", "upstream_id", "base_application"])
    lclusters = [(line, row) for line, row in jsonl(lcp)]
    lgroups = {row["group"] for _, row in lclusters}
    if len(lclusters) != 3231 or len({r["id"] for _, r in lclusters}) != 3231 or len(lgroups) != lf["query_summaries"]["confirmation"]["source_families"]:
        raise ValueError("Incomplete legal final query-source family axis")
    lfp = inputs.artifact(lf, "case_families.jsonl", ["id", "group", "upstream_id", "base_application"])
    lcases = {row["id"]: row for _, row in jsonl(lfp) if row["group"] in lgroups}
    audited = inputs.bind(lf["audited_case_metadata"]["path"], lf["audited_case_metadata"]["sha256"],
                          ["id", "group", "upstream_id", "text_sha256", "normalized_sha256"])
    lmetadata = {row["id"]: row for _, row in jsonl(audited) if row["id"] in lcases}
    native_path = inputs.artifact(legal, "corpus.documents.jsonl", ["id", "upstream_id", "text", "text_sha256"])
    lresolved, native_count = {}, 0
    for line, row in jsonl(native_path):
        native_count += 1
        if row["id"] not in lcases:
            continue
        meta, case = lmetadata[row["id"]], lcases[row["id"]]
        if (meta["group"] != case["group"] or meta["upstream_id"] != row["upstream_id"]
                or meta["text_sha256"] != row["text_sha256"] or text_hash(row["text"]) != meta["text_sha256"]
                or text_hash(normalized(row["text"])) != meta["normalized_sha256"]):
            raise ValueError("Legal protected family/native identity conflict")
        pointer = inputs.pointer(native_path, jsonl_line=line, document_id=row["id"], field="text")
        references.append(Document(row["id"], "legal_all_final_source_family_members", row["text"], pointer,
                                   group=case["group"], upstream_id=row["upstream_id"]))
        lresolved[row["id"]] = pointer | {"text_sha256": row["text_sha256"]}
    if native_count != legal["candidate_corpus_documents"] or set(lresolved) != set(lcases):
        raise ValueError("Incomplete legal protected source texts")
    for line, row in lclusters:
        case = lcases[row["source_document_id"]]
        if (row["group"] != case["group"] or row["upstream_id"] != case["upstream_id"]
                or row["base_application"] != case["base_application"]):
            raise ValueError("Legal query-source family identity conflict")
        mappings.append({"scope": "legal", "query_id": row["id"], "group": row["group"],
                         "source_document_id": row["source_document_id"],
                         "cluster_metadata": inputs.pointer(lcp, jsonl_line=line),
                         "resolved_private_source_text": lresolved[row["source_document_id"]]})
    if len({r.identifier for r in references}) != len(references):
        raise ValueError("Duplicate protected reference identities")
    coverage = {"phase1": dict(phase1_counts), "all_known_reference_documents": len(references),
                "scifact": {"candidate_ids_titles_abstracts": len(scifact_ids), "missing_declared_candidates": 0},
                "mldr": {"official_final_queries": len(mclusters), "operational_groups": len(mgroups),
                         "owner_documents": len({r["source_document_id"] for _, r in mclusters}),
                         "all_family_member_documents": len(mresolved), "missing_known_family_texts": 0,
                         "native_family_members_resolved": native_family_members,
                         "protected_aliases_resolved_from_prepared_exports": len(mresolved) - native_family_members,
                         "fresh_only_filter_used": False, "native_corpus_rows_traversed": 200000},
                "legal": {"official_final_queries": len(lclusters), "operational_groups": len(lgroups),
                          "owner_documents": len({r["source_document_id"] for _, r in lclusters}),
                          "all_family_member_documents": len(lresolved), "missing_known_family_texts": 0}}
    return references, mappings, coverage, scifact_ids


def encode_tokens(documents):
    vocabulary = {}
    for doc in documents:
        doc.normal = normalized(doc.text)
        doc.tokens = np.fromiter((vocabulary.setdefault(token, len(vocabulary) + 1)
                                  for token in doc.normal.split()), dtype=np.uint64)
    return len(vocabulary)


def shingles(tokens):
    count = len(tokens) - K + 1
    if count <= 0:
        return np.empty(0, dtype=np.uint64)
    result = np.zeros(count, dtype=np.uint64)
    for offset in range(K):
        result *= np.uint64(1000003)
        result += tokens[offset:offset + count]
    return result


class Audit:
    def __init__(self, probe):
        self.probe = probe
        self.by_id = {doc.identifier: index for index, doc in enumerate(probe)}
        self.parent = list(range(len(probe)))
        self.witnesses = {}

    def root(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def add(self, index, reference, reason, evidence):
        if self.probe[index].identifier == reference.identifier:
            return
        if reference.scope == "probe":
            other = self.by_id[reference.identifier]
            self.parent[self.root(index)] = self.root(other)
            # Containment is directional: either endpoint order needs its own witness.
        key = (index, reference.identifier, reason)
        if key not in self.witnesses:
            self.witnesses[key] = {"probe_id": self.probe[index].identifier,
                                   "reference_id": reference.identifier, "reference_scope": reference.scope,
                                   "reference_group": reference.group, "reason": reason, "detected_units": 0,
                                   "private_probe_text": self.probe[index].pointer,
                                   "private_reference_text": reference.pointer, "evidence": []}
        item = self.witnesses[key]
        item["detected_units"] += 1
        if len(item["evidence"]) < 3:
            item["evidence"].append(evidence)


def title_and_exact(audit, probe, references):
    title_index, exact_index, grams_index = defaultdict(list), defaultdict(list), defaultdict(list)
    title_grams = {}
    for position, ref in enumerate(references + probe):
        exact_index[text_hash(ref.normal)].append(ref)
        title = normalized(ref.title)
        if not title:
            continue
        title_index[title].append(ref)
        if len(title) >= 20:
            grams = {title[i:i + 3] for i in range(len(title) - 2)}
            title_grams[position] = (ref, grams)
            for gram in grams:
                grams_index[gram].append(position)
    compared = 0
    for index, doc in enumerate(probe):
        for ref in exact_index[text_hash(doc.normal)]:
            audit.add(index, ref, "normalized_full_text_exact", {"normalized_text_sha256": text_hash(doc.normal)})
        title = normalized(doc.title)
        for ref in title_index.get(title, []) if title else []:
            audit.add(index, ref, "normalized_title_exact", {
                "normalized_title_sha256": text_hash(title), "derived_probe_title": doc.title_pointer,
                "reference_title": ref.title_pointer or ref.pointer})
        if len(title) < 20:
            continue
        grams = {title[i:i + 3] for i in range(len(title) - 2)}
        candidates = Counter(position for gram in sorted(grams) for position in grams_index.get(gram, []))
        for position, intersection in sorted(candidates.items()):
            ref, target = title_grams[position]
            required = math.ceil(0.85 / 1.85 * (len(grams) + len(target)) - 1e-9)
            if intersection < required or normalized(ref.title) == title:
                continue
            compared += 1
            score = intersection / (len(grams) + len(target) - intersection)
            if score >= 0.85:
                audit.add(index, ref, "near_title_char_trigram_jaccard_ge_0.85", {
                    "jaccard": score, "intersection": intersection, "probe_grams": len(grams),
                    "reference_grams": len(target), "derived_probe_title": doc.title_pointer,
                    "reference_title": ref.title_pointer or ref.pointer})
    return {"near_title_candidates_verified": compared, "indexed_reference_titles": len(title_grams)}


def full_cosine(audit, probe, references):
    """Existing .90 TF-IDF convention and its exact Cauchy-Schwarz filter."""
    options = {"max_features": 100000, "ngram_range": (1, 2), "min_df": 2, "max_df": 0.95}
    vectorizer = TfidfVectorizer(**options, dtype=np.float32)
    matrix = vectorizer.fit_transform(doc.text for doc in probe + references).tocsr()
    targets = matrix.T.tocsr()
    candidate_pairs, hits = 0, 0
    for index, doc in enumerate(probe):
        row = matrix[index]
        order = np.argsort(-row.data, kind="stable")
        squared = row.data[order] ** 2
        keep = min(len(order), int(np.searchsorted(np.cumsum(squared), 0.50)) + 1)
        selected = order[:keep]
        residual = math.sqrt(max(0.0, float(np.sum(squared[keep:]))))
        prefix = csr_matrix((row.data[selected], row.indices[selected], [0, keep]), shape=row.shape)
        partial = (prefix @ targets).tocoo()
        candidates = partial.col[partial.data + residual >= 0.90 - 1e-5]
        candidates = candidates[candidates != index]
        candidate_pairs += len(candidates)
        # Only necessary-bound candidates get a full dot product; never an
        # unbounded dense 1000 x reference matrix or approximate-neighbor sample.
        for start in range(0, len(candidates), 256):
            selection = candidates[start:start + 256]
            scores = (row @ matrix[selection].T).toarray().ravel()
            for position, score in zip(selection, scores):
                if float(score) >= 0.90:
                    ref = probe[position] if position < len(probe) else references[position - len(probe)]
                    audit.add(index, ref, "full_text_tfidf_cosine_ge_0.90", {"cosine": float(score)})
                    hits += 1
    return {"options": options | {"dtype": "float32"}, "shape": list(matrix.shape),
            "nonzero_values": int(matrix.nnz), "vocabulary_size": len(vectorizer.vocabulary_),
            "necessary_bound_candidates_verified": int(candidate_pairs), "directed_hits": hits,
            "filter": "Retain >=0.50 squared L2 mass; partial_dot+residual_L2 >=0.90-1e-5; verify full dot."}


def units(doc):
    """Explicit abstracts/paragraphs plus exhaustive aligned 128-word windows."""
    count = len(doc.tokens)
    candidates = [(0, count, "full_document")]
    candidates.extend(doc.pieces)
    offset = 0
    for paragraph in doc.text.split("\n\n"):
        size = len(normalized(paragraph).split())
        if size >= 12:
            candidates.append((offset, offset + size, "natural_double_newline_paragraph"))
        offset += size
    if offset != count:
        raise ValueError("Paragraph token coordinates differ from normalized full text")
    if count >= WINDOW:
        starts = list(range(0, count - WINDOW + 1, STRIDE))
        if starts[-1] != count - WINDOW:
            starts.append(count - WINDOW)
        candidates.extend((start, start + WINDOW, "overlapping_128_word_window") for start in starts)
    seen = set()
    for start, end, origin in candidates:
        if end - start >= 12 and (start, end) not in seen:
            seen.add((start, end))
            yield start, end, origin


def indexed_containment(audit, probe, references):
    """Indexed exact and local near containment, independent of whole cosine.

    Every acquired five-token shingle is indexed without stop-word/minhash/ANN
    pruning. All reference units are queried. Exact matches are verified on the
    complete normalized string. Near matches require >=80% of distinct reference
    five-grams in a single <=1.25x-length probe span, with >=32 distinct matches.
    Hash collisions cannot become evidence: token sequences are checked before
    any posting is used. This is a stated lexical rule, not paraphrase detection.
    """
    hashes, owners, positions = [], [], []
    for index, doc in enumerate(probe):
        values = shingles(doc.tokens)
        hashes.append(values)
        owners.append(np.full(len(values), index, dtype=np.uint16))
        positions.append(np.arange(len(values), dtype=np.int32))
    values = np.concatenate(hashes)
    order = np.argsort(values, kind="stable")
    values = values[order]
    owners = np.concatenate(owners)[order]
    positions = np.concatenate(positions)[order]
    del hashes, order
    stats = Counter(indexed_probe_shingle_occurrences=len(values))
    for ref in references + probe:
        ref_hashes = shingles(ref.tokens)
        left = np.searchsorted(values, ref_hashes, side="left")
        right = np.searchsorted(values, ref_hashes, side="right")
        frequencies = right - left
        postings, owner_hits = {}, defaultdict(list)
        # Materialize only indexed intersections. Per-reference memory is bounded
        # by this document's actual intersections, not the reference population.
        for offset in np.flatnonzero(frequencies):
            lo, hi = int(left[offset]), int(right[offset])
            matching = []
            for hit in range(lo, hi):
                owner, pos = int(owners[hit]), int(positions[hit])
                if probe[owner].identifier == ref.identifier:
                    continue
                if np.array_equal(probe[owner].tokens[pos:pos + K], ref.tokens[offset:offset + K]):
                    matching.append((owner, pos))
                else:
                    stats["hash_collisions_rejected"] += 1
            if matching:
                postings[int(offset)] = matching
                for owner in sorted({owner for owner, _ in matching}):
                    owner_hits[owner].append(int(offset))
        hit_arrays = {owner: np.asarray(offsets, dtype=np.int32) for owner, offsets in owner_hits.items()}
        words = None
        for start, end, origin in units(ref):
            stats["reference_units_screened"] += 1
            last = end - K + 1
            frequencies_unit = frequencies[start:last]
            if not len(frequencies_unit):
                continue
            anchor = start + int(np.argmin(frequencies_unit))
            anchor_postings = postings.get(anchor, [])
            exact_owners = set()
            if anchor_postings:
                if words is None:
                    words = ref.normal.split()
                unit_normal = " ".join(words[start:end])
                for owner in sorted({owner for owner, _ in anchor_postings}):
                    stats["exact_containment_candidates_verified"] += 1
                    begin = probe[owner].normal.find(unit_normal)
                    # Token boundaries, not arbitrary character substrings.
                    while begin >= 0 and ((begin and probe[owner].normal[begin - 1] != " ")
                                          or (begin + len(unit_normal) < len(probe[owner].normal)
                                              and probe[owner].normal[begin + len(unit_normal)] != " ")):
                        begin = probe[owner].normal.find(unit_normal, begin + 1)
                    if begin < 0:
                        continue
                    probe_start = probe[owner].normal.count(" ", 0, begin)
                    exact_owners.add(owner)
                    audit.add(owner, ref, "nested_normalized_exact_text", {
                        "reference_token_range": [start, end], "reference_unit": origin,
                        "probe_token_range": [probe_start, probe_start + end - start],
                        "normalized_span_sha256": text_hash(unit_normal), "words": end - start})
            unique = np.unique(ref_hashes[start:last])
            required = max(MIN_NEAR_SHINGLES, math.ceil(NEAR_CONTAINMENT * len(unique) - 1e-9))
            if len(unique) < required:
                stats["units_below_near_minimum"] += 1
                continue
            for owner, hits in hit_arrays.items():
                if owner in exact_owners or len(hits) < required:
                    continue
                lo, hi = np.searchsorted(hits, [start, last])
                if hi - lo < required:
                    continue
                # Count distinct, verified reference shingles, then localize.
                offsets = hits[lo:hi]
                actual = np.unique(ref_hashes[offsets])
                if len(actual) < required:
                    continue
                stats["near_containment_candidates_localized"] += 1
                events = []
                for offset in offsets:
                    for matched_owner, pos in postings[int(offset)]:
                        if matched_owner == owner:
                            events.append((pos, int(ref_hashes[offset])))
                events = sorted(set(events))
                counts, first, best, best_span = Counter(), 0, 0, None
                width = math.ceil(1.25 * (end - start))
                for current, (pos, gram) in enumerate(events):
                    counts[gram] += 1
                    while events[first][0] < pos + K - width:
                        key = events[first][1]
                        counts[key] -= 1
                        if not counts[key]:
                            del counts[key]
                        first += 1
                    if len(counts) > best:
                        best, best_span = len(counts), (events[first][0], pos + K)
                if best < required:
                    continue
                if words is None:
                    words = ref.normal.split()
                probe_words = probe[owner].normal.split()
                audit.add(owner, ref, "nested_near_5gram_containment_ge_0.80", {
                    "reference_token_range": [start, end], "reference_unit": origin,
                    "probe_token_range": list(best_span), "distinct_reference_5grams": len(unique),
                    "distinct_matched_5grams_in_local_span": best, "containment": best / len(unique),
                    "reference_normalized_span_sha256": text_hash(" ".join(words[start:end])),
                    "probe_normalized_span_sha256": text_hash(" ".join(probe_words[best_span[0]:best_span[1]]))})
    return dict(stats)


def witness_interpretation(witness, probe_by_id):
    """Annotate notices without removing evidence or weakening exclusions."""
    evidence = witness["evidence"][0]
    if "probe_token_range" not in evidence:
        return "identity_or_whole_document_rule_requires_private_review"
    start, end = evidence["probe_token_range"]
    span = " ".join(probe_by_id[witness["probe_id"]].normal.split()[start:end])
    if any(value in span for value in ("creative commons", "international license", "international licence", "copyright holder")):
        return "shared_licensing_notice_not_paper_identity_proof"
    if "competing financial interests" in span or "conflict of interest" in span:
        return "shared_competing_interest_notice_not_paper_identity_proof"
    if ("corresponding author" in span and any(value in span for value in
                                              ("original contributions", "on reasonable request"))):
        return "shared_data_availability_notice_not_paper_identity_proof"
    if "did not receive any specific grant" in span:
        return "shared_funding_notice_not_paper_identity_proof"
    return "unclassified_passage_requires_private_identity_review"


def write_rows(path, rows):
    count = 0
    with path.open("x") as handle:
        for row in rows:
            handle.write(canonical(row) + "\n")
            count += 1
    return {"path": str(path.relative_to(ROOT)), "rows": count,
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def retained_graph_closure(probe_ids, witnesses):
    """Reconstruct conservative families and protected reachability, without Audit.

    Directed witnesses remain directed evidence. Their probe endpoints are joined
    undirected only for the existing conservative family/exclusion policy.
    """
    neighbors = {identifier: [] for identifier in probe_ids}
    direct, witness_by_id = defaultdict(list), {}
    for witness in witnesses:
        identifier = witness["witness_id"]
        payload = {key: value for key, value in witness.items() if key != "witness_id"}
        if identifier != text_hash(canonical(payload)) or identifier in witness_by_id:
            raise ValueError("Invalid or repeated retained witness identity")
        witness_by_id[identifier] = witness
        probe_id, reference_id = witness["probe_id"], witness["reference_id"]
        if probe_id not in neighbors:
            raise ValueError("Retained witness has an unknown probe endpoint")
        if witness["reference_scope"] == "probe":
            if reference_id not in neighbors:
                raise ValueError("Retained probe witness has an unknown reference endpoint")
            neighbors[probe_id].append((reference_id, identifier))
            neighbors[reference_id].append((probe_id, identifier))
        else:
            direct[probe_id].append(identifier)
    families, propagated = {}, {}
    for seed in sorted(neighbors):
        if seed in families:
            continue
        component, pending = {seed}, [seed]
        for current in pending:
            for other, _ in neighbors[current]:
                if other not in component:
                    component.add(other)
                    pending.append(other)
        family = min(component)
        protected = sorted(identifier for member in component for identifier in direct[member])
        for member in component:
            families[member], propagated[member] = family, protected
    routes = {}
    pending = sorted(identifier for identifier, hits in direct.items() if hits)
    for identifier in pending:
        routes[identifier] = {"id": identifier, "direct_anchor_probe_id": identifier,
                              "protected_witness_id": min(direct[identifier]),
                              "within_probe_witness_path": []}
    for current in pending:
        route = routes[current]
        for other, identifier in sorted(neighbors[current]):
            if other in routes:
                continue
            routes[other] = {
                "id": other, "direct_anchor_probe_id": route["direct_anchor_probe_id"],
                "protected_witness_id": route["protected_witness_id"],
                "within_probe_witness_path": [
                    {"from_probe_id": other, "to_probe_id": current, "retained_witness_id": identifier}
                ] + route["within_probe_witness_path"]}
            pending.append(other)
    return {"families": families, "direct": {key: sorted(value) for key, value in direct.items() if value},
            "propagated": propagated, "exclusion_proofs": [routes[key] for key in sorted(routes)]}


def prove_retained_exclusions(output):
    """Read only persisted metadata/witnesses and require exact record equality."""
    records = [row for _, row in jsonl(output / "records.jsonl")]
    witnesses = [row for _, row in jsonl(output / "overlap_witnesses.jsonl")]
    references = {row["id"]: row for _, row in jsonl(output / "protected_references.jsonl")}
    for witness in witnesses:
        if witness["reference_scope"] != "probe":
            reference = references.get(witness["reference_id"])
            if reference is None or reference["scope"] != witness["reference_scope"]:
                raise ValueError("Retained protected witness lacks its declared reference")
    closure = retained_graph_closure([row["id"] for row in records], witnesses)
    for row in records:
        identifier = row["id"]
        expected = bool(closure["propagated"][identifier])
        if (row["conservative_gate_status"] != ("excluded" if expected else "unknown")
                or row["lexical_screen_status"] != (
                    "excluded_protected_overlap" if expected else "no_detected_known_reference_overlap")
                or sorted(row["direct_witness_ids"]) != closure["direct"].get(identifier, [])
                or row["family_propagated_witness_ids"] != closure["propagated"][identifier]
                or row["operational_probe_family"] != closure["families"][identifier]):
            raise ValueError(f"Persisted record does not equal retained-edge closure: {identifier}")
    proof = write_rows(output / "exclusion_graph_closure.jsonl", closure["exclusion_proofs"])
    return {"source": "Persisted protected/direct and within-probe witnesses only; no Audit parent state or record family/status fields used for reconstruction",
            "probe_records_checked": len(records), "direct_protected_anchors": len(closure["direct"]),
            "reconstructed_excluded": len(closure["exclusion_proofs"]),
            "reconstructed_unknown": len(records) - len(closure["exclusion_proofs"]),
            "excluded_set_equals_records": True, "all_direct_and_propagated_witness_ids_equal_records": True,
            "all_operational_families_equal_retained_edge_components": True,
            "directional_witnesses_traversed_undirected_for_conservative_family_policy_only": True,
            "every_exclusion_has_retained_path_to_protected_witness": True, "artifact": proof}


def compare_previous_screen(inputs, report, output):
    """Bind the immutable v1 execution and measure rule repairs, not new data."""
    published_path = BASE / "scientific_screen_probe.json"
    published = inputs.metadata(published_path)
    execution = published["screening_execution"]
    previous = inputs.metadata(execution["report_path"], execution["report_sha256"])
    snapshot = execution["implementation"]
    inputs.bind(snapshot["path"], snapshot["sha256"], ["prior_executed_screening_code"])
    before_path = inputs.bind(OUTPUT_ROOT / "source_before_repairs.py",
                              published["implementation"]["sha256"], ["unmodified_pre_repair_source"])
    for binding in previous["input_bindings"]:
        current = inputs.items.get(binding["path"])
        if current is None or current["sha256"] != binding["sha256"]:
            raise ValueError(f"V2 changed an original screening input: {binding['path']}")
    previous_paths = {Path(item["path"]).name: inputs.bind(
        item["path"], item["sha256"], ["immutable_prior_screening_metadata"]) for item in previous["artifacts"]}
    for name in ("protected_references.jsonl", "query_source_resolution.jsonl"):
        if sha256(output / name) != sha256(previous_paths[name]):
            raise ValueError(f"V2 changed the known reference/owner/family axis: {name}")
    old_records = [row for _, row in jsonl(previous_paths["records.jsonl"])]
    new_records = [row for _, row in jsonl(output / "records.jsonl")]
    population_fields = ("id", "scope", "group", "upstream_id", "text_sha256", "normalized_sha256",
                         "normalized_tokens", "title_present", "title_sha256", "private_text_reference", "acquired_line")
    if [[row[key] for key in population_fields] for row in old_records] != [
            [row[key] for key in population_fields] for row in new_records]:
        raise ValueError("V2 changed the acquired probe population or source order")
    if report["protected_reference_coverage"] != previous["protected_reference_coverage"]:
        raise ValueError("V2 changed protected reference coverage")
    old_methods, new_methods = previous["methods"], report["methods"]
    containment_parameters = ("five_gram_length", "near_threshold", "minimum_distinct_matched_grams",
                              "maximum_local_probe_span_vs_reference_words", "window_words", "window_stride")
    if (any(old_methods["containment"][key] != new_methods["containment"][key] for key in containment_parameters)
            or canonical(old_methods["whole_text"]["options"]) != canonical(new_methods["whole_text"]["options"])
            or old_methods["title"]["near_rule"] != new_methods["title"]["near_rule"]
            or old_methods["within_probe_family_policy"] != new_methods["within_probe_family_policy"]):
        raise ValueError("V2 changed declared screening thresholds or family propagation")
    old_witnesses = [row for _, row in jsonl(previous_paths["overlap_witnesses.jsonl"])]
    new_witnesses = [row for _, row in jsonl(output / "overlap_witnesses.jsonl")]
    old_closure = retained_graph_closure([row["id"] for row in old_records], old_witnesses)
    old_excluded = {row["id"] for row in old_records if row["conservative_gate_status"] == "excluded"}
    new_excluded = {row["id"] for row in new_records if row["conservative_gate_status"] == "excluded"}
    old_reachable = {row["id"] for row in old_closure["exclusion_proofs"]}
    pair = lambda row: (row["probe_id"], row["reference_id"], row["reason"])
    old_pairs, new_pairs = {pair(row) for row in old_witnesses}, {pair(row) for row in new_witnesses}
    reproductions = {}
    for phase, name in (("before", "reproduction_before.json"), ("after", "reproduction_after_final.json")):
        path = OUTPUT_ROOT / name
        evidence = inputs.metadata(path)
        reproductions[phase] = {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                                "executed_implementation_sha256": evidence["observed"]["implementation_sha256"],
                                "observed": evidence["observed"]}
    return {"prior_published_report": {"path": str(published_path.relative_to(ROOT)), "sha256": sha256(published_path)},
            "prior_executed_report": {"path": execution["report_path"], "sha256": execution["report_sha256"]},
            "prior_executed_source_snapshot": snapshot,
            "exact_source_before_repairs": {"path": str(before_path.relative_to(ROOT)), "sha256": sha256(before_path)},
            "actual_code_path_reproductions": reproductions,
            "old_full_screen_rerun": False, "new_acquisition": False,
            "same_ordered_probe_texts_and_source_pointers": True,
            "same_reference_and_owner_family_artifact_bytes": True,
            "same_original_screening_input_hashes": True, "same_thresholds_and_conservative_family_policy": True,
            "repairs": ["Retain every directed within-probe pair/reason witness, including index > reference index",
                        "Required near matches = max(32, ceil(.80 * distinct reference five-grams - 1e-9)); skip only units unable to supply this many distinct matches"],
            "before_counts": previous["counts"], "after_counts": report["counts"],
            "prior_retained_edge_closure": {"reported_excluded": len(old_excluded),
                                           "reconstructed_excluded": len(old_reachable),
                                           "reported_without_retained_path": sorted(old_excluded - old_reachable),
                                           "reachable_but_not_reported": sorted(old_reachable - old_excluded)},
            "newly_excluded_probe_ids": sorted(new_excluded - old_excluded),
            "no_longer_excluded_probe_ids": sorted(old_excluded - new_excluded),
            "added_pair_reason_witnesses": [list(key) for key in sorted(new_pairs - old_pairs)],
            "removed_pair_reason_witnesses": [list(key) for key in sorted(old_pairs - new_pairs)],
            "interpretation": "Changes measure repaired lexical screening/evidence on the identical acquired data and known references, not new data or fitting admission. The prior conservative notice exclusions were not duplicate-paper proof; neither are the new exclusions."}


def run(output, report_path):
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    cpu_before = resource.getrusage(resource.RUSAGE_SELF)
    code_bytes = Path(__file__).read_bytes()
    code_sha256 = hashlib.sha256(code_bytes).hexdigest()
    if not output.resolve().is_relative_to(OUTPUT_ROOT.resolve()):
        raise ValueError("Outputs must remain in the assigned private screening directory")
    if report_path != REPORT and not report_path.resolve().is_relative_to(output.resolve()):
        raise ValueError("Alternate report must be inside its private output directory")
    if output.exists() or report_path.exists():
        raise FileExistsError("Screening outputs are immutable; use a fresh replay subdirectory")
    inputs = Inputs()
    probe, acquired, lengths = load_population(inputs)
    references, mappings, coverage, scifact_ids = load_references(inputs)
    vocabulary = encode_tokens(probe + references)
    audit = Audit(probe)
    title_stats = title_and_exact(audit, probe, references)
    cosine_stats = full_cosine(audit, probe, references)
    containment_stats = indexed_containment(audit, probe, references)
    if sha256(Path(__file__)) != code_sha256:
        raise ValueError("Screening code changed during execution")
    # Absence of a lexical hit is not safety. Every unmatched item still lacks
    # authoritative cross-release family identity and complete protected-paper
    # full text for abstract-only references, and there is no new fitting seal.
    unknown_limits = [
        "No authoritative PeS2o-SciFact/QASPER/arXiv/DOI/version-family crosswalk is supplied by these bound source fields. Distinct or disjoint numeric IDs do not establish independence.",
        "SciFact releases all5183 benchmark titles/abstracts, not full protected papers; unquoted parts of their full papers are an unknown reference scope.",
        "MLDR797 and legal2509 final operational families are exhaustively resolved as currently audited, not exhaustive external alias/source registries; additional paraphrased/versioned family members remain unknown.",
        "Lexical .90 whole-text cosine, .85 title trigram Jaccard and local .80 five-gram containment do not certify paraphrase, translation, short fragments, heavily edited OCR or semantic independence.",
        "Exact containment covers every explicit >=12-word abstract/paragraph and all overlapping128-word/stride64 windows; arbitrary shorter fragments and near passages below32 matched distinct five-grams are not certified.",
        "PeS2o first paragraphs are derived title candidates, not a released authoritative title field; source identifiers occurring in citations are not treated as this article's identity.",
        "The sequential1000-paper row group is not representative; neither exclusion frequency nor natural-depth supply is certified for100k.",
        "No item is fitting-admitted: existing population reservations/seals are unchanged; a new reviewed seal and acceptable handling of unresolved identity/rights limits are prerequisites.",
        "Shared licensing, competing-interest, data-availability and funding notices can overmerge unrelated papers. Conservative exclusions retain these witnesses, but they are NOT proof of same-paper/source identity or measured substantive contamination.",
    ]
    witnesses = []
    probe_by_id = {doc.identifier: doc for doc in probe}
    for key in sorted(audit.witnesses):
        witness = audit.witnesses[key]
        witness["interpretation"] = witness_interpretation(witness, probe_by_id)
        witness["witness_id"] = text_hash(canonical(witness))
        witnesses.append(witness)
    direct, component_witnesses = defaultdict(list), defaultdict(list)
    for witness in witnesses:
        index = audit.by_id[witness["probe_id"]]
        if witness["reference_scope"] != "probe":
            direct[index].append(witness["witness_id"])
            component_witnesses[audit.root(index)].append(witness["witness_id"])
    results = []
    for index, doc in enumerate(probe):
        evidence = sorted(set(component_witnesses[audit.root(index)]))
        results.append(doc.metadata() | {
            "acquired_line": doc.pointer["jsonl_line"],
            "lexical_screen_status": "excluded_protected_overlap" if evidence else "no_detected_known_reference_overlap",
            "conservative_gate_status": "excluded" if evidence else "unknown",
            "eligible_for_fitting": False, "eligible_for_fitting_counted": False,
            "direct_witness_ids": direct.get(index, []), "family_propagated_witness_ids": evidence,
            "unknown_limit_indices": list(range(len(unknown_limits))),
            "operational_probe_family": min(probe[j].identifier for j in range(len(probe)) if audit.root(j) == audit.root(index)),
        })
    excluded = sum(row["conservative_gate_status"] == "excluded" for row in results)
    costs = inputs.metadata(BASE / "expanded_encoding_builds.json")
    observed = costs["populations"]["expanded_train_documents"]
    native = costs["populations"]["mldr_native_documents"]
    rates = [row["source_tokens"] / row["sum_recorded_construction_segment_seconds"] for row in (observed, native)]
    sample = acquired["sample_inventory"]
    forecast = {"basis": "EXTRAPOLATION of the already measured sequential1000-row-group lengths, not a new encoding measurement",
                "100k_source_tokens": sample["gte_tokens"] * 100,
                "100k_510_content_token_leaves": sample["gte_510_leaves"] * 100,
                "100k_raw_float32_768_coordinate_bytes": sample["gte_510_leaves"] * 100 * 768 * 4,
                "100k_decoded_jsonl_bytes_at_sample_mean": inputs.items[str((LOCAL / 'acquired/pes2o_range_probe_v1/raw_sample1000.jsonl').relative_to(ROOT))]["bytes"] * 100,
                "100k_rowgroup_transfer_bytes_at_sample_mean": acquired["fulltext_probe"]["range_bytes"] * 100,
                "observed_other_source_gte_tokens_per_second": rates,
                "100k_gte_construction_seconds_other_source_rates": [sample["gte_tokens"] * 100 / rate for rate in rates],
                "serialization_metadata_and_screen_index_overhead_excluded_from_vector_bytes": True,
                "pes2o_encoder_or_gpu_run_performed": False}
    output.mkdir(parents=True, exist_ok=False)
    artifacts = [write_rows(output / "records.jsonl", results),
                 write_rows(output / "protected_references.jsonl", (doc.metadata() for doc in references)),
                 write_rows(output / "query_source_resolution.jsonl", mappings),
                 write_rows(output / "overlap_witnesses.jsonl", witnesses)]
    snapshot_path = output / "implementation.py"
    with snapshot_path.open("xb") as handle:
        handle.write(code_bytes)
    artifacts.append({"path": str(snapshot_path.relative_to(ROOT)), "bytes": len(code_bytes), "sha256": code_sha256})
    closure_proof = prove_retained_exclusions(output)
    artifacts.append(closure_proof["artifact"])
    usage = resource.getrusage(resource.RUSAGE_SELF)
    report = {"schema": 1, "stage": "executed_CPU_conservative_overlap_screen_NOT_fitting_admission",
              "implementation": {"path": str(Path(__file__).relative_to(ROOT)), "sha256": code_sha256,
                                 "execution_scope": "fresh_full_CPU_screen_with_retained_edge_closure_proof",
                                 "executed_source_snapshot": artifacts[4]},
              "command": " ".join(sys.argv), "input_bindings": list(inputs.items.values()),
              "protected_reference_coverage": coverage,
              "identifier_mapping": {
                  "probe_ids": {"namespace": "PeS2o V2 upstream Semantic Scholar Corpus ID as described by prior assessment", "unique": 1000},
                  "scifact_ids": {"namespace": "BEIR/scifact opaque upstream _id; preserved without semantic reinterpretation", "unique": 5183},
                  "probe_numeric_strings_intersect_scifact_ids": sorted({doc.upstream_id for doc in probe} & scifact_ids),
                  "numeric_equality_alone_used_as_overlap_evidence": False,
                  "cross_benchmark_identifier_equivalence_proven": False,
                  "mldr_and_legal_query_to_source_group_and_actual_native_text_hash_checked": True,
                  "mapping_artifact": artifacts[2],
                  "derived_probe_title_candidates": sum(bool(doc.title) for doc in probe)},
              "counts": {"acquired_records_screened": len(probe), "excluded": excluded,
                         "eligible": 0, "unknown": len(probe) - excluded,
                         "no_detected_known_lexical_overlap_not_safe": len(probe) - excluded,
                         "fitting_admitted": 0, "direct_overlap_records": len(direct),
                         "overlap_witness_records": len(witnesses),
                         "protected_witness_reasons": dict(Counter(w["reason"] for w in witnesses if w["reference_scope"] != "probe")),
                         "protected_witness_scopes": dict(Counter(w["reference_scope"] for w in witnesses if w["reference_scope"] != "probe"))},
              "retained_witness_graph_closure": closure_proof,
              "witness_interpretation": {
                  "protected_pair_reason_first_span_categories": dict(Counter(
                      w["interpretation"] for w in witnesses if w["reference_scope"] != "probe")),
                  "protected_pair_reason_records": sum(w["reference_scope"] != "probe" for w in witnesses),
                  "sample_pair_reason_records": sum(w["reference_scope"] == "probe" for w in witnesses),
                  "same_paper_identity_proven": False,
                  "rule": "Notice labels describe first retained spans only; no witness/exclusion is suppressed, and shared template passages are not asserted to establish article identity."},
              "methods": {"normalization": "Existing acquisition.normalized: Unicode casefold, re.findall(r'\\w+'), single-space joining",
                          "normalized_exact_hashes": "SHA256 of full normalized text and available/derived titles",
                          "title": title_stats | {"near_rule": "Exact inverted character-trigram set Jaccard >=0.85; titles >=20 characters; necessary intersection bound"},
                          "whole_text": cosine_stats,
                          "containment": containment_stats | {"five_gram_length": K, "near_threshold": NEAR_CONTAINMENT,
                                                              "minimum_distinct_matched_grams": MIN_NEAR_SHINGLES,
                                                              "maximum_local_probe_span_vs_reference_words": 1.25,
                                                              "window_words": WINDOW, "window_stride": STRIDE,
                                                              "hash_postings_verified_on_original_token_ids": True},
                          "unique_token_vocabulary": vocabulary,
                          "within_probe_family_policy": "Union sample exact/title/near/containment edges and propagate protected exclusions transitively; never refill"},
              "unknown_reference_scope_and_limits": unknown_limits,
              "100k_decision": {"unconditional_acquisition_commit_recommended": False,
                                "decision": "No100k commitment now. Prior measured encoding/storage costs are tractable forecasts, not admission or source-independence evidence; direct adaptation/contextual questions have priority. Official SciFact known-text screening is complete without acquiring full papers.",
                                "condition_for_reconsideration": "Parent accepts the operational known-reference-screen results, conservative notice overmerging and residual alias/paraphrase limits, then provides a new prospective fitting/acquisition policy and seal. No absolute no-contamination certificate is possible from these lexical checks.",
                                "prior_cost_forecast": forecast},
              "artifacts": artifacts,
              "resource_usage": {"wall_seconds": time.perf_counter() - started,
                                 "user_cpu_seconds": usage.ru_utime - cpu_before.ru_utime,
                                 "system_cpu_seconds": usage.ru_stime - cpu_before.ru_stime,
                                 "maximum_rss_kib": usage.ru_maxrss},
              "timing_context": {"started_utc": started_utc,
                                 "finished_utc": datetime.now(timezone.utc).isoformat(),
                                 "concurrent_work": "Parent GPU campaign and CPU pretraining were live; wall time is not isolated hardware throughput.",
                                 "thread_environment": {key: os.environ.get(key) for key in
                                                        ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}},
              "libraries": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
              "final_query_payload_fields_decoded_or_accessed": False,
              "final_comparative_outcomes_opened_or_computed": False,
              "qas_question_answer_values_decoded": False,
              "gpu_or_encoder_operations": False, "new_acquisition": False,
              "data_seals_changed": False, "raw_text_redistributed": False,
              "next_replay_command": "PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python studies/phase2/scientific_screen.py --output-directory studies/phase2/local/scientific_screen_probe_v2/replay_2 --report studies/phase2/local/scientific_screen_probe_v2/replay_2/report.json"}
    apply_namespace_review(report, inputs)
    report["repair_comparison"] = compare_previous_screen(inputs, report, output)
    report["input_bindings"] = list(inputs.items.values())
    save_json(report_path, report)
    print(canonical({"report": str(report_path.relative_to(ROOT)), "report_sha256": sha256(report_path),
                     "counts": report["counts"], "resource_usage": report["resource_usage"],
                     "artifacts": artifacts}), flush=True)


def apply_namespace_review(report, inputs):
    documentation_path = LEGACY_OUTPUT_ROOT / "identifier_namespace_documentation.json"
    documentation = inputs.metadata(documentation_path)
    conclusions = documentation["conclusions"]
    for artifact in documentation["retained_primary_source_payloads"]:
        inputs.bind(artifact["path"], artifact["sha256"], ["public_primary_namespace_documentation"])
    report["namespace_documentation"] = {
        "path": str(documentation_path.relative_to(ROOT)), "sha256": sha256(documentation_path),
        "primary_sources": documentation["sources"], "conclusions": conclusions,
        "retained_primary_source_payloads": documentation["retained_primary_source_payloads"]}
    identity = report["identifier_mapping"]
    identity.pop("cross_benchmark_identifier_equivalence_proven", None)
    identity["probe_ids"]["namespace"] = "Semantic Scholar Corpus ID, explicitly documented by pinned PeS2o schema"
    identity["scifact_ids"]["namespace"] = "Original SciFact S2ORC doc_id; primary S2ORC examples resolve paper_id through CorpusID:<same-number>; BEIR preserves upstream string IDs"
    identity["cross_benchmark_identifier_namespace_compatibility_documented"] = True
    identity["cross_release_identity_and_version_equivalence_proven"] = False
    identity["documented_source_id_exact_matches"] = len(identity["probe_numeric_strings_intersect_scifact_ids"])
    identity["concrete_credential_or_access_blocker_established"] = False
    limits = report["unknown_reference_scope_and_limits"]
    limits[0] = "Primary documentation establishes the PeS2o CorpusID / legacy SciFact-S2ORC identifier relationship without credentials. An exhaustive changed/merged-ID and preprint/published-version alias registry was not established; disjoint IDs do not certify independent source families."
    limits[1] = "ALL5183 official SciFact IDs/titles/abstracts were available and screened. Full-paper text is NOT required by that official corpus; unseen portions of source papers are only a beyond-benchmark completeness limit, not a missing official-reference prerequisite or demonstrated access blocker."
    count = report["counts"]["no_detected_known_lexical_overlap_not_safe"]
    report["operational_known_reference_screen"] = {
        "declared_known_reference_text_and_operational_family_coverage_complete": True,
        "known_reference_documents": report["protected_reference_coverage"]["all_known_reference_documents"],
        "records_screened": report["counts"]["acquired_records_screened"],
        "conservative_excluded": report["counts"]["excluded"],
        "passed_observed_known_text_rules_only": count,
        "fitting_eligible": 0, "fitting_admitted": 0,
        "global_independence_status_for_unexcluded_records": "unknown_not_proven_safe",
        "absolute_no_contamination_claim": False,
        "SciFact_full_papers_needed_to_complete_official_known_text_screen": False}
    report["100k_decision"]["decision"] = "No100k commitment now. Encoding/storage forecasts are tractable, but known-text screening is operational evidence, shared notices are not duplicate-paper proof, and no new fitting seal exists. Direct adaptation/contextual questions have priority."
    report["100k_decision"]["condition_for_reconsideration"] = "Parent reviews operational known-reference coverage, conservative notice overmerging and residual alias/version/paraphrase uncertainty, then sets a new prospective acquisition/admission policy and seal. Obtaining full SciFact papers is not an official known-text-screen prerequisite."
    report["100k_decision"]["subsequent_acquisition_recommendation"] = "CONDITIONAL_GO_LATER: the known-reference gate and prior measured cost forecasts support later acquisition after review and a new prospective policy/seal; no100k commitment now while direct/contextual/adaptation evidence has priority."
    report["100k_decision"]["absolute_independence_guarantee_required"] = False
    report["100k_decision"]["concrete_access_blocker_established"] = False
    bindings = {item["path"]: item for item in report["input_bindings"]}
    bindings.update(inputs.items)
    report["input_bindings"] = list(bindings.values())


def publish_existing_report(source, expected_sha256, report_path):
    """Publish documentation-only clarification; do not rerun the CPU screen."""
    if source.resolve() == report_path.resolve():
        raise ValueError("Preserve the immutable source execution report")
    if report_path != REPORT and not report_path.is_relative_to(OUTPUT_ROOT):
        raise ValueError("Publication must remain in assigned report paths")
    inputs = Inputs()
    report = inputs.metadata(source, expected_sha256)
    for artifact in report["artifacts"]:
        inputs.bind(artifact["path"], artifact["sha256"], ["screening_metadata_only"])
    snapshot = source.parent / "implementation.py"
    inputs.bind(snapshot, report["implementation"]["sha256"], ["executed_screening_code_snapshot"])
    report["screening_execution"] = {
        "report_path": str(source.relative_to(ROOT)), "report_sha256": expected_sha256,
        "implementation": {"path": str(snapshot.relative_to(ROOT)), "sha256": report["implementation"]["sha256"]},
        "CPU_screen_repeated_for_documentation_annotation": False}
    report["implementation"] = {
        "path": str(Path(__file__).relative_to(ROOT)), "sha256": sha256(Path(__file__)),
        "execution_scope": "metadata_only_documentation_publication; full CPU screening code is separately bound"}
    apply_namespace_review(report, inputs)
    report["metadata_publication"] = {
        "utc": datetime.now(timezone.utc).isoformat(), "command": " ".join(sys.argv),
        "source_records_witnesses_and_screening_thresholds_unchanged": True,
        "final_queries_outcomes_models_or_GPU_accessed": False}
    save_json(report_path, report)
    print(canonical({"report": str(report_path.relative_to(ROOT)), "report_sha256": sha256(report_path),
                     "implementation": report["implementation"], "screening_execution": report["screening_execution"],
                     "counts": report["counts"], "operational_known_reference_screen": report["operational_known_reference_screen"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--publish-existing-report", type=Path)
    parser.add_argument("--expected-report-sha256")
    args = parser.parse_args()
    if args.publish_existing_report:
        if not args.expected_report_sha256:
            parser.error("--publish-existing-report requires --expected-report-sha256")
        publish_existing_report(args.publish_existing_report.resolve(), args.expected_report_sha256, args.report.resolve())
    else:
        if args.expected_report_sha256:
            parser.error("--expected-report-sha256 requires --publish-existing-report")
        run(args.output_directory.resolve(), args.report.resolve())


if __name__ == "__main__":
    main()
