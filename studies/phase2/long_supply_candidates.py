"""Load the already staged NQ and decoded NarrativeQA TRAIN supply, never admit it.

``load(declaration)`` returns in-memory scientific_screen.Document probes, typed
metadata records, original TRAIN query associations, consumed pins and coverage.
The CLI accepts the checked-in prospective declaration with ``--declaration``
and prints only counts/bindings. It creates no text exports or audit outputs.

NQ's 570 unannotated pages are not negatives. All 215 NarrativeQA descriptors
remain represented; the 11 without supported staged text have no Document or
returned query. Natural-length observations are inherited, never re-tokenized.
NarrativeQA questions are retrospective story-QA associations, not an official
retrieval ranking. Only the parent admission gate can decide safe admission.

The original NarrativeQA ZIP contains multiple splits. Its authenticated bytes
and decompressed CSV bytes pass through the reader; a quote-aware projection
materializes document_id/set first and question strings only for the supported
TRAIN IDs. Every other question/answer field is skipped without decoding it.
"""
from __future__ import annotations

import argparse
from collections import Counter
import io
import json
import os
from pathlib import Path
import re
import zipfile

import acquisition
import confirmation_family as family
from scientific_screen import Document

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
SCHEMA = "phase2.long_supply_candidates.v1"
DEFAULT_DECLARATION_PIN = {
    "path": str(BASE / "local/campaign_configs/retrieval_supply_admission_v1/long_candidates/declaration.json"),
    "sha256": "2f153bfe9bbf0c35fc50d16813c78a9818189e8a1949a5869eea0234e290cedb",
    "bytes": 6568,
}
QUARANTINE = {"eligible": False, "fit_admission": False}
EXPECTED = {
    "nq_documents": 1071, "nq_positive_queries": 501, "nq_page_families": 1054,
    "nq_candidate_only_not_negative": 570, "nq_native_content_tokens": 9466104,
    "nqa_metadata_rows": 215, "nqa_supported_texts": 204, "nqa_unresolved_texts": 11,
    "nqa_classifications": {"supported_lossless_candidate": 204, "strict_decode_failed": 8,
                            "no_authoritative_encoding_evidence": 3},
}
SOURCE_REVISION = "2e643e7363944af1c33a652d1c87320d0871c4e4"
QAPS_HEADER = ["document_id", "set", "question", "answer1", "answer2",
               "question_tokenized", "answer1_tokenized", "answer2_tokenized"]
RAW_FORBIDDEN = (
    "local/raw/Shitao--MLDR/mldr-v1.0-en/test.jsonl.gz",
    "local/raw/BeIR--fiqa/queries/queries-00000-of-00001.parquet",
    "local/raw/BeIR--scifact/queries/queries-00000-of-00001.parquet",
    "local/raw/BeIR--fiqa-qrels/test.tsv", "local/raw/BeIR--scifact-qrels/test.tsv",
)
KEY_TYPES = {
    "canonical_full_text_SHA256_equality": "text_sha256",
    "canonical_normalized_text_SHA256_equality": "normalized_sha256",
    "raw_title_SHA256_equality": "raw_title_sha256",
    "normalized_title_equality": "normalized_title",
    "exact_available_URL_equality": "raw_url",
    "operational_Wikipedia_page_key_from_title_or_URL": "wiki_page",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _pin(value):
    pin = {key: value[key] for key in ("path", "sha256", "bytes")}
    family._pin(pin, "long-supply input")
    return pin


def _forbidden_paths(extra=()):
    """Shared screen/loader denylist, discovered without payload reads or hashes.

    TRAIN/dev query filenames and authenticated ``queries.staging.jsonl`` inputs
    retain their existing permissions; forbidden directories, raw source paths
    and inode aliases always take precedence. The mixed NarrativeQA source ZIP
    is intentionally not denied: its pinned TRAIN-only projection is documented
    above, including the raw mixed-split bytes that necessarily pass through it.
    """
    paths = {str(BASE / value) for value in RAW_FORBIDDEN}
    paths.update(str(Path(value) if Path(value).is_absolute() else ROOT / value) for value in extra)
    payload_name = re.compile(r"(?:^|[._-])(?:scores?|outcomes?|rankings?|metrics?|top[0-9]+)(?:[._-]|$)")
    query_name = re.compile(r"(?:^|[._-])(?:query|queries|qaps)(?:[._-]|$)")
    allowed_query = re.compile(r"(?:^|[._-])(?:train|dev)[._-]queries[._-]")
    for directory, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [name for name in dirs if name not in {".git", ".venv", "__pycache__", "node_modules"}]
        parts = {part.casefold() for part in Path(directory).parts}
        forbidden_directory = bool(parts & {"outcomes", "scores", "rankings", "qrels", "queries"})
        forbidden_directory |= any("qrels" in part for part in parts)
        for name in names:
            lower = name.casefold()
            query = query_name.search(lower) and not (
                allowed_query.search(lower) or lower == "queries.staging.jsonl")
            if forbidden_directory or query or "qrels" in lower or payload_name.search(lower):
                paths.add(str(Path(directory) / name))
    return tuple(sorted(paths))


class _Inputs:
    def __init__(self, declaration):
        self.pins = {name: _pin(pin) for name, pin in declaration["inputs"].items()}
        self.forbidden = _forbidden_paths(declaration.get("forbidden_paths", ()))
        self.bindings = {}

    def read(self, pin):
        pin = _pin(pin)
        previous = self.bindings.get(pin["path"])
        require(previous is None or previous == pin, "Conflicting consumed input pins")
        payload = family.read_pinned_bytes(pin, forbidden_paths=self.forbidden)
        self.bindings[pin["path"]] = pin
        return payload

    def metadata(self, name):
        return family.parse_json(self.read(self.pins[name]), name)

    def rows(self, name):
        # Avoid a second list of all text-bearing JSONL lines.
        with io.BytesIO(self.read(self.pins[name])) as handle:
            for number, line in enumerate(handle, 1):
                require(bool(line.strip()), f"Blank {name} row: {number}")
                yield number, family.parse_json(line, f"{name}:{number}")


def _index(rows, label):
    result = {}
    for row in rows:
        identifier = row["id"]
        require(isinstance(identifier, str) and identifier and identifier not in result,
                f"Invalid or duplicate {label} ID")
        result[identifier] = row
    return result


def _quarantined(row):
    require(row.get("eligible") is False and row.get("fit_admission") is False,
            "Input unexpectedly grants candidate admission")
    require(row.get("split") == "train", "Non-TRAIN candidate input")


def _keys(descriptor, cross):
    """Translate already-computed typed keys, not comparisons or source labels."""
    require(set(cross["keys"]) == set(KEY_TYPES), "Cross-supply key types changed")
    keys = {}
    for old, new in KEY_TYPES.items():
        values = cross["keys"][old]
        require(isinstance(values, list) and all(isinstance(v, str) and v for v in values),
                "Empty or malformed inherited identity key")
        keys[new] = sorted(set(values))
    for field in ("text_sha256", "normalized_sha256"):
        expected = [descriptor[field]] if descriptor.get(field) else []
        require(keys[field] == expected, "Descriptor/cross-supply content identity differs")
    if descriptor["source"] == "narrativeqa":
        keys["normalized_title_sha256"] = sorted({v["sha256"] for v in descriptor["normalized_title_keys"]})
        comparisons = descriptor["comparison_keys"]
        keys["source_document"] = sorted({v["value"] for v in comparisons["source_document_identity_exact"]})
        keys["original_text_sha256"] = sorted({v["value"] for v in comparisons["raw_decoded_to_original_text_sha256"]})
        keys["story_url_exact"] = sorted({v["value"] for v in comparisons["story_url_exact"]})
        keys["source_family"] = sorted(set(descriptor["source_family_keys"]) |
            ({descriptor["existing_operational_family"]} if descriptor["existing_operational_family"] else set()))
    else:
        # The prior NQ descriptor stores normalized title strings, not their hashes.
        keys["normalized_title_sha256"] = sorted({acquisition.text_hash(v) for v in keys["normalized_title"]})
        keys["source_family"] = [descriptor["group"]]
        keys["raw_html_sha256"] = [descriptor["first_html_sha256"]]
    return keys


def _pointer(pin, **selector):
    return {"file": str(Path(pin["path"]).relative_to(ROOT)), "file_sha256": pin["sha256"],
            "input_pin": pin, **selector}


def _load_nq(inputs, manifest, metadata, cross, documents, records):
    require(manifest["schema"] == "phase2_nq_train_supply_staging/1" and
            manifest["status"] == "complete_staging_not_fitting_admitted", "Wrong NQ staging generation")
    artifacts = {p["file"]: {"path": p["file"], "sha256": p["sha256"], "bytes": p["bytes"]}
                 for p in manifest["artifacts"]}
    for name in ("nq_documents", "nq_queries", "nq_source_rows"):
        require(artifacts.get(inputs.pins[name]["path"]) == inputs.pins[name], "NQ manifest/input pin differs")
    require(metadata["source_metadata"] == inputs.pins["nq_documents"], "NQ descriptors bind another staged text input")
    require(metadata["candidate_only_not_proven_negative_global_denominator"] == 570 and
            metadata["no_annotation_labels_changed"] is True, "NQ annotation boundary differs")
    descriptors = _index(metadata["documents"], "NQ descriptor")
    require(len(descriptors) == EXPECTED["nq_documents"], "Incomplete NQ descriptors")
    census = {}
    source_positions = set()
    for _, row in inputs.rows("nq_source_rows"):
        qid = row["upstream_query_id"]
        require(qid not in census and row["fit_admission"] is False, "Repeated/admitted NQ source row")
        require(type(row["source_row"]) is int and row["source_row"] not in source_positions,
                "Repeated/invalid NQ source position")
        require(row["has_annotated_positive_page"] is bool(row["positive_long_answer_annotations"]),
                "NQ source annotation status differs")
        census[qid] = row
        source_positions.add(row["source_row"])
    require(source_positions == set(range(EXPECTED["nq_documents"])), "NQ source-row denominator differs")
    token_sum = 0
    for line, row in inputs.rows("nq_documents"):
        _quarantined(row)
        identifier = row["id"]
        require(identifier in descriptors and identifier not in records, "Unexpected/repeated NQ document")
        descriptor = descriptors[identifier]
        _quarantined(descriptor)
        require(row["source"] == descriptor["source"] == "natural_questions", "Wrong NQ source")
        require(row["group"] == descriptor["group"] and row["normalized_sha256"] == descriptor["normalized_sha256"],
                "NQ staged metadata identity differs")
        require(acquisition.text_hash(row["text"]) == row["text_sha256"] == descriptor["text_sha256"],
                "NQ staged text identity differs")
        require(row["upstream"]["title"] in descriptor["raw_title_keys"], "NQ title provenance differs")
        tokens = row["native_content_tokens"]
        require(type(tokens) is int and tokens > 0, "Missing prior NQ native length observation")
        token_sum += tokens
        pointer = _pointer(inputs.pins["nq_documents"], jsonl_line=line, field="text")
        documents.append(Document(identifier, "probe", row["text"], pointer,
                                  title=row["upstream"]["title"], group=row["group"]))
        records[identifier] = {
            **QUARANTINE, "id": identifier, "source": "natural_questions", "split": "train",
            "group": row["group"], "group_status": "inherited_operational_page_family_not_independence_proof",
            "roles": ["candidate.quarantined_nq_train"], "keys": _keys(descriptor, cross[identifier]),
            "text_available": True, "private_text_reference": pointer,
            "native_content_tokens": tokens, "upstream_visible_word_tokens": row["upstream_visible_word_tokens"],
            "native_510_content_leaves_if_encoded": row["native_510_content_leaves_if_encoded"],
            "natural_lengths_provenance": inputs.pins["nq_documents"],
            "text_sha256": row["text_sha256"], "normalized_sha256": row["normalized_sha256"],
            "source_metadata": descriptor, "positive_query_ids": [],
        }
    require(set(records) == set(descriptors), "NQ text/descriptor population differs")
    for row in census.values():
        require(row["document_id"] in records and records[row["document_id"]]["group"] == row["page_family"],
                "NQ source-row document association does not resolve")
    queries, query_ids, positive_docs, positive_sources = [], set(), set(), set()
    for _, row in inputs.rows("nq_queries"):
        _quarantined(row)
        upstream = row["upstream_id"]
        require(upstream in census and census[upstream]["has_annotated_positive_page"], "Unbacked NQ query")
        require(row["source"] == "natural_questions" and row["id"] == "nq:" + upstream,
                "NQ original query identity differs")
        require(row["id"] not in query_ids and row["annotation_provenance"] == census[upstream],
                "NQ query provenance differs or repeats")
        require(row["positive_ids"] == [census[upstream]["document_id"]] and row["negative_ids"] == [],
                "NQ source positives changed or candidate-only pages became negatives")
        require(row["positive_grades"] == {identifier: 1 for identifier in row["positive_ids"]},
                "NQ original positive grades changed")
        require(isinstance(row["text"], str) and row["text"].strip(), "Empty NQ source query")
        queries.append(row)
        query_ids.add(row["id"])
        positive_sources.add(upstream)
        for identifier in row["positive_ids"]:
            records[identifier]["positive_query_ids"].append(row["id"])
            positive_docs.add(identifier)
    require(positive_sources == {qid for qid, row in census.items() if row["has_annotated_positive_page"]},
            "NQ query table strips source-supported positive associations")
    for identifier, record in records.items():
        positive = identifier in positive_docs
        record["roles"].append("candidate.source_positive_page" if positive else "candidate.unlabeled_page_not_negative")
        record["source_positive_available"] = positive
        record["negative_label"] = False
    counts = {
        "documents": len(descriptors), "source_rows": len(census), "positive_query_rows": len(queries),
        "positive_page_document_ids": len(positive_docs), "candidate_only_not_proven_negative": len(descriptors) - len(positive_docs),
        "operational_page_families": len({row["group"] for row in records.values()}),
        "native_content_tokens_previously_measured": token_sum,
    }
    require(counts["positive_query_rows"] == counts["positive_page_document_ids"] == EXPECTED["nq_positive_queries"],
            "NQ positive denominator differs")
    require(counts["candidate_only_not_proven_negative"] == EXPECTED["nq_candidate_only_not_negative"] and
            counts["operational_page_families"] == EXPECTED["nq_page_families"] and
            token_sum == EXPECTED["nq_native_content_tokens"], "NQ inherited census differs")
    actual = manifest["actual_counts"]
    for observed, inherited in (("documents", "unique_staged_document_IDs"), ("source_rows", "source_rows"),
                                ("positive_query_rows", "annotated_positive_query_rows"),
                                ("candidate_only_not_proven_negative", "candidate_only_document_IDs_not_proven_negative"),
                                ("operational_page_families", "operational_page_families"),
                                ("native_content_tokens_previously_measured", "sum_unique_staged_ID_native_content_tokens")):
        require(counts[observed] == actual[inherited], "NQ staged manifest count differs: " + observed)
    return queries, counts


def _project_qaps(handle, supported):
    """Yield source identity metadata; capture question bytes only after selection.

    CSV framing (including embedded newlines and escaped quotes) is scanned for
    every row. No question, answer or tokenized-field bytes are accumulated for
    unselected rows. The iterator never decodes or returns answer fields.
    """
    header = handle.readline().rstrip(b"\r\n").decode("ascii").split(",")
    require(header == QAPS_HEADER, "Original NarrativeQA QAPS field order differs")
    identities, field_bytes = [], bytearray()
    field_index, row_index, state = 0, 0, 0  # unquoted / quoted / closing quote
    question, selected, at_start, skip_lf = None, False, True, False

    def finish_field():
        nonlocal field_index, question, selected
        if field_index < 2:
            identities.append(field_bytes.decode("ascii"))
            if field_index == 1:
                require(identities[1] in {"train", "valid", "test"}, "Unknown QAPS split metadata")
                selected = identities[1] == "train" and identities[0] in supported
        elif field_index == 2 and selected:
            question = field_bytes.decode("utf-8")
        field_bytes.clear()
        field_index += 1

    for chunk in iter(lambda: handle.read(65536), b""):
        for value in chunk:
            if skip_lf:
                skip_lf = False
                if value == 10:
                    continue
            capture = field_index < 2 or (field_index == 2 and selected)
            if state == 1:
                if value == 34:
                    state = 2
                elif capture:
                    field_bytes.append(value)
                continue
            if state == 2 and value == 34:
                if capture:
                    field_bytes.append(value)
                state = 1
                continue
            if state == 0 and value == 34:
                require(at_start, "Quote inside an unquoted QAPS field")
                state, at_start = 1, False
                continue
            if value in (44, 10, 13):
                finish_field()
                state, at_start = 0, True
                if value == 44:
                    require(field_index < len(QAPS_HEADER), "Too many QAPS fields")
                    continue
                require(field_index == len(QAPS_HEADER), "Incomplete QAPS source row")
                yield row_index, identities[0], identities[1], question
                row_index += 1
                identities, question, selected, field_index = [], None, False, 0
                skip_lf = value == 13
                continue
            require(state == 0, "Invalid characters after a closing QAPS quote")
            if capture:
                field_bytes.append(value)
            at_start = False
    require(state != 1, "Unterminated quoted QAPS field")
    if identities or field_bytes or field_index or not at_start:
        finish_field()
        require(field_index == len(QAPS_HEADER), "Incomplete terminal QAPS row")
        yield row_index, identities[0], identities[1], question


def _load_nqa(inputs, declaration, metadata, cross, documents, records):
    require(metadata["schema"] == "phase2.decoded_nqa_metadata_descriptors.v1" and
            metadata["eligible"] is False and metadata["fit_admission"] is False, "Wrong NQA descriptors")
    descriptors = _index(metadata["candidates"], "NarrativeQA descriptor")
    require(len(descriptors) == metadata["rows"] == EXPECTED["nqa_metadata_rows"], "NQA metadata denominator differs")
    require(Counter(row["audit_classification"] for row in descriptors.values()) == EXPECTED["nqa_classifications"],
            "NQA inherited decoding classifications differ")
    spec = declaration["narrativeqa"]
    require(spec["source"] == "deepmind/narrativeqa" and spec["revision"] == SOURCE_REVISION and
            spec["qaps_header"] == QAPS_HEADER, "NarrativeQA source/revision differs")
    staged_root = Path(spec["staged_text_root"])
    require(staged_root == BASE / "local/narrativeqa_train_decoding/train215_v2/candidates", "Wrong staged TRAIN text root")
    supported, all_ids, unresolved = {}, {}, []
    for identifier, row in descriptors.items():
        _quarantined(row)
        require(row["source"] == "narrativeqa" and identifier == "narrativeqa:" + row["upstream_id"],
                "NarrativeQA source identity differs")
        require(identifier not in records and row["upstream_id"] not in all_ids, "Repeated candidate source identity")
        all_ids[row["upstream_id"]] = identifier
        available = row["audit_classification"] == "supported_lossless_candidate"
        require((row["staged_utf8_pin"] is not None) == available and
                cross[identifier]["content_unresolved"] is (not available), "NQA text-availability metadata differs")
        group = row["existing_operational_family"] or identifier
        pointer = None
        if available:
            pin = _pin(row["staged_utf8_pin"])
            require(Path(pin["path"]) == staged_root / (row["upstream_id"] + ".utf8.txt"), "Unexpected staged TRAIN text path")
            raw = inputs.read(pin).decode("utf-8")
            require(acquisition.text_hash(raw) == row["raw_decoded_text_sha256"], "Staged NQA Unicode identity differs")
            text, transform = acquisition.story_plain_text(raw)
            require(transform == row["canonical_transform"] and acquisition.text_hash(text) == row["text_sha256"] and
                    len(text) == row["canonical_characters"] and bool(text.strip()), "Canonical NQA text binding differs")
            pointer = _pointer(pin, transform="acquisition.story_plain_text", canonical_text_sha256=row["text_sha256"],
                               canonicalization_code=inputs.pins["acquisition"])
            titles = [value["value"] for value in row["raw_title_keys"] if value["field"] == "wiki_title"]
            require(len(titles) <= 1, "Ambiguous NQA source title")
            documents.append(Document(identifier, "probe", text, pointer, title=titles[0] if titles else "",
                                      group=group, upstream_id=row["upstream_id"]))
            supported[row["upstream_id"]] = identifier
        else:
            require(row["text_sha256"] is None and row["normalized_sha256"] is None, "Unresolved NQA row invents text identity")
            unresolved.append({"id": identifier, "reason": row["audit_classification"],
                               "text_available": False, "queries_returned": 0})
        records[identifier] = {
            **QUARANTINE, "id": identifier, "source": "narrativeqa", "split": "train", "group": group,
            "group_status": "inherited_operational_family" if row["existing_operational_family"] else "provisional_source_document_id",
            "roles": ["candidate.quarantined_narrativeqa_train" if available else "candidate.report_only_unresolved_narrativeqa_train"],
            "keys": _keys(row, cross[identifier]), "text_available": available,
            "private_text_reference": pointer, "unresolved_reason": None if available else row["audit_classification"],
            "canonical_characters": row.get("canonical_characters"),
            "canonical_normalized_tokens": row.get("canonical_normalized_tokens"),
            "native_content_tokens": None,
            "natural_lengths_provenance": inputs.pins["nqa_descriptors"],
            "native_length_status": "No native-token observation supplied; prior canonical word/character counts only",
            "text_sha256": row["text_sha256"], "normalized_sha256": row["normalized_sha256"],
            "source_metadata": row, "positive_query_ids": [],
        }
    require(len(supported) == EXPECTED["nqa_supported_texts"] and len(unresolved) == EXPECTED["nqa_unresolved_texts"],
            "NQA supported/unresolved population differs")
    member = spec["qaps_member"]
    require(member["member"] == "narrativeqa-master/qaps.csv", "Unexpected source question member")
    queries, within_document, candidate_counts, split_counts = [], Counter(), Counter(), Counter()
    archive_pin = inputs.pins["nqa_source_archive"]
    with zipfile.ZipFile(io.BytesIO(inputs.read(archive_pin))) as archive:
        info = archive.getinfo(member["member"])
        require(info.file_size == member["bytes"] and info.compress_size == member["compressed_bytes"] and
                f"{info.CRC:08x}" == member["zip_crc32"], "Source QAPS member binding differs")
        with archive.open(info) as handle:
            for source_row, upstream, split, question in _project_qaps(handle, supported):
                index = within_document[upstream]
                within_document[upstream] += 1
                split_counts[split] += 1
                if upstream in all_ids:
                    require(split == "train", "Candidate source has a non-TRAIN question association")
                    candidate_counts[upstream] += 1
                if upstream not in supported:
                    require(question is None, "Unselected QAPS question was materialized")
                    continue
                require(split == "train" and isinstance(question, str) and question.strip(), "Missing supported TRAIN question")
                identifier = supported[upstream]
                qid = f"narrativeqa:{upstream}:q{index}"
                queries.append({
                    **QUARANTINE, "id": qid, "upstream_id": None, "upstream_document_id": upstream,
                    "upstream_question_index": index, "text": question, "positive_ids": [identifier],
                    "source": "narrativeqa", "split": "train", "upstream_split": "train",
                    "role": "supply_staging_only", "negative_ids": [], "excluded_ids": [],
                    "query_origin": "human question written from story summary",
                    "annotation_provenance": {"dataset": spec["source"], "revision": SOURCE_REVISION,
                        "archive": archive_pin, "member": member, "source_row": source_row,
                        "source_row_index_basis": "zero_based_data_row_excluding_CSV_header",
                        "upstream_document_id": upstream, "upstream_question_index": index,
                        "fields_materialized": ["document_id", "set", "question"],
                        "association": "Original QAPS row document_id, not a retrieval-ranking annotation"},
                })
                records[identifier]["positive_query_ids"].append(qid)
    require(set(candidate_counts) == set(all_ids), "Original QAPS does not resolve all 215 TRAIN metadata rows")
    for upstream, identifier in all_ids.items():
        records[identifier]["original_train_query_rows"] = candidate_counts[upstream]
        records[identifier]["query_source_status"] = ("resolved_original_train_associations" if upstream in supported
            else "source_identity_rows_present_question_fields_not_read_unresolved_text")
    return queries, {
        "metadata_rows": len(descriptors), "supported_texts": len(supported), "unresolved_texts": len(unresolved),
        "classifications": dict(EXPECTED["nqa_classifications"]), "original_train_queries_returned": len(queries),
        "supported_train_documents_with_queries": sum(bool(records[identifier]["positive_query_ids"]) for identifier in supported.values()),
        "unsupported_source_query_rows_not_materialized": sum(candidate_counts[upstream] for upstream in all_ids if upstream not in supported),
        "source_row_split_metadata_counts": dict(split_counts), "unresolved": unresolved,
        "canonical_characters_previously_measured": sum(row.get("canonical_characters", 0) for row in descriptors.values()),
        "canonical_normalized_tokens_previously_measured": sum(row.get("canonical_normalized_tokens", 0) for row in descriptors.values()),
        "native_token_lengths_available": False,
        "query_source": {"status": "reachable_original_source_projected", "archive": archive_pin, "member": member,
            "mixed_split_archive_bytes_authenticated": True, "mixed_split_member_raw_bytes_scanned": True,
            "heldout_question_answer_fields_materialized": False, "answer_fields_materialized": False,
            "supported_train_question_fields_only": True, "separate_final_query_payload_access": False},
    }


def load(declaration: dict) -> dict:
    """Consume explicit authenticated pins; return quarantined in-memory inputs."""
    require(declaration.get("schema") == SCHEMA and declaration.get("expected") == EXPECTED,
            "Wrong long-supply declaration or cohort")
    require(declaration.get("fit_admission") is False and declaration.get("eligible") is False,
            "The candidate loader cannot grant admission")
    inputs = _Inputs(declaration)
    inputs.read(inputs.pins["acquisition"])
    require(str(Path(acquisition.__file__).absolute()) == inputs.pins["acquisition"]["path"], "Unexpected canonicalization module")
    manifest = inputs.metadata("nq_manifest")
    nq = inputs.metadata("nq_descriptors")
    nqa = inputs.metadata("nqa_descriptors")
    cross_report = inputs.metadata("cross_supply_report")
    require(cross_report["eligible"] is False and cross_report["fit_admission"] is False, "Cross-supply report grants admission")
    for name in ("nq_descriptors", "nqa_descriptors"):
        inherited = cross_report["input_bindings"][name]
        require({"path": inherited["file"], "sha256": inherited["sha256"], "bytes": inherited["bytes"]} == inputs.pins[name],
                "Cross-supply report binds another candidate descriptor generation")
    cross = _index(cross_report["candidate_keys"], "cross-supply")
    require(set(cross) == {row["id"] for row in nq["documents"]} | {row["id"] for row in nqa["candidates"]},
            "Cross-supply candidate coverage differs")
    documents, records = [], {}
    queries, nq_coverage = _load_nq(inputs, manifest, nq, cross, documents, records)
    nqa_queries, nqa_coverage = _load_nqa(inputs, declaration, nqa, cross, documents, records)
    queries.extend(nqa_queries)
    require(len({row["id"] for row in queries}) == len(queries), "Repeated original TRAIN query ID")
    require(all(row["positive_ids"] and all(identifier in records and records[identifier]["text_available"]
                for identifier in row["positive_ids"]) for row in queries), "Unresolved or stripped returned positive association")
    return {
        "documents": documents, "records": records, "queries": queries,
        "bindings": list(inputs.bindings.values()),
        "coverage": {"nq": nq_coverage, "narrativeqa": nqa_coverage,
            "document_texts": len(documents), "metadata_records": len(records), "original_train_query_rows": len(queries),
            "fit_admitted_documents": 0, "fit_admitted_queries": 0,
            "roles": dict(Counter(role for row in records.values() for role in row["roles"])),
            "source_boundaries": {"documents": "TRAIN staged natural texts only", "queries": "Unmodified source-supported TRAIN associations only",
                "unsupported_metadata": "11 NarrativeQA TRAIN rows retained report-only; no text or queries invented",
                "negative_labels_created": False, "positive_labels_transferred": False, "official_retrieval_ranking_claim": False,
                "tokenization_or_prior_audit_rerun": False, "new_text_exports": False, "parent_admission_required": True}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path, required=True)
    args = parser.parse_args()
    path = str(args.declaration.absolute())
    require(path == DEFAULT_DECLARATION_PIN["path"], "CLI requires its explicitly pinned prospective declaration")
    declaration = family.parse_json(family.read_pinned_bytes(DEFAULT_DECLARATION_PIN,
                                    forbidden_paths=_forbidden_paths()), "long-supply declaration")
    result = load(declaration)
    print(json.dumps({"schema": SCHEMA, **QUARANTINE, "declaration": DEFAULT_DECLARATION_PIN,
                      "coverage": result["coverage"], "bindings": result["bindings"]}, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
