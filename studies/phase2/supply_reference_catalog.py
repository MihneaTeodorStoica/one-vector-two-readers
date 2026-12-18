"""Resolve the pinned retrieval-supply reference axis, without granting admission.

``load(declaration)`` returns reference-scoped scientific_screen.Document objects,
metadata records, no queries, actually consumed bindings, and coverage. This is a
source resolver, not a replay of an overlap audit: it does no pairwise comparison,
tokenization, label propagation, model execution, acquisition, or publication.
The CLI prints only counts/bindings. Its default declaration has an external SHA
pin; another declaration requires --declaration-sha256. Original TRAIN query
lineage is deliberately the admission consumer's responsibility.
Each record exposes protected/text_required/text_available separately. Required
evaluation-family text must resolve; unused heldout metadata descriptions remain
explicit exclusion hints, not a claim of near-text coverage. Role sets and these
separate denominators are returned in coverage; protected roles always win.
Initial DEV text requirements follow eligible prepared DEV, not excluded metadata;
independent owner-family and retrospective requirements still apply. Complete
text counts include excluded nonempty text, unlike eligible-only manifest totals.

Large JSONL sources are authenticated and consumed on the SAME descriptor, with
forbidden-inode checks before the first byte and stability checks after use.
QASPER uses the existing source-only lexical projection, never decoding qas.
Prepared exports also embed queries: only source fields are JSON-decoded.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from acquisition import normalized, text_hash
from confirmation_family import parse_json, read_pinned_bytes
from prepare_nq_train_supply import page_key, url_page_key
from scientific_screen import Document, qasper_sources

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
DEFAULT_DECLARATION = BASE / "local/campaign_configs/retrieval_supply_admission_v1/references/declaration_v2.json"
DEFAULT_DECLARATION_SHA256 = "40fdca53ddf01c8146549726e57a3a6cca583759b9b52c118fff27322ab7c506"
SCHEMA = "phase2.supply_reference_catalog.v1"
EMPTY_SHA = hashlib.sha256(b"").hexdigest()
OWNER_AXES = {
    "mldr_dev": (200, 200, 285), "mldr_confirmation": (800, 797, 925),
    "legal_dev": (2186, 1893, 2791), "legal_confirmation": (3231, 2509, 3471),
}
PHASE1_COUNTS = {"qasper_train": 888, "qasper_dev": 281, "qasper_test": 416,
                 "bright_biology": 524, "bright_economics": 516}
KEY_TYPES = ("text_sha256", "normalized_sha256", "raw_title_sha256", "normalized_title_sha256",
             "normalized_title", "raw_url", "wiki_page", "source_document", "source_family",
             "original_text_sha256", "story_url_exact")
TEXT_REQUIRED_ROLES = frozenset({
    "phase1_reserved", "scifact_reserved", "initial_dev", "retrospective_dev", "retrospective_test",
    "mldr_dev_owner_family", "mldr_final_owner_family", "legal_dev_owner_family", "legal_final_owner_family",
})
PROTECTED_ROLES = TEXT_REQUIRED_ROLES | {"excluded"}
SOURCE_FIELDS = frozenset({"id", "group", "source", "split", "upstream_id", "text", "text_sha256", "upstream_fields"})


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    _require(path == path.resolve(), f"Noncanonical or symlink input path: {path}")
    return path


def _pin(value):
    _require(set(value) == {"path", "sha256", "bytes"}, "Expected explicit path/SHA/bytes pin")
    _require(type(value["bytes"]) is int and value["bytes"] > 0, "Invalid byte denominator")
    _require(isinstance(value["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", value["sha256"]),
             "Invalid SHA256 pin")
    return {**value, "path": str(_path(value["path"]))}


def _forbidden_payloads(extra=()):
    """Directory/stat discovery only; never open/hash a forbidden payload."""
    paths = {str(_path(path)) for path in extra}
    for directory, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [name for name in dirs if name not in {".git", ".venv", "__pycache__", "node_modules"}]
        parts = {part.casefold() for part in Path(directory).parts}
        forbidden_directory = bool(parts & {"outcomes", "scores", "rankings", "qrels", "queries"})
        for name in names:
            lower = name.casefold()
            query = ".queries." in lower and not re.search(r"(?:^|\.)(?:train|dev)\.queries\.", lower)
            if query or forbidden_directory or "qrels" in lower or "qaps" in lower:
                paths.add(str(Path(directory) / name))
    return sorted(paths)


def _state(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class _Inputs:
    def __init__(self, declaration):
        self.pins = {name: _pin(pin) for name, pin in declaration["inputs"].items()}
        self.expected_rows = declaration["expected_rows"]
        self.forbidden = _forbidden_payloads(declaration["forbidden_payload_paths"])
        self.original_forbidden_inodes = set()
        for path in self.forbidden:
            try:
                info = os.stat(path)
            except FileNotFoundError:
                continue
            self.original_forbidden_inodes.add((info.st_dev, info.st_ino))
        self.bindings = {}
        self.row_counts = {}
        _require(len({pin["path"] for pin in self.pins.values()}) == len(self.pins), "Repeated input paths")
        for name, pin in self.pins.items():
            path = Path(pin["path"])
            _require(".queries." not in path.name and "outcomes" not in path.parts,
                     f"The reference catalog never reads query/score payloads: {name}")

    def _consumed(self, name):
        self.bindings[name] = self.pins[name]

    def json(self, name):
        return parse_json(self.bytes(name), name)

    def bytes(self, name):
        with self.retained(name) as handle:
            value = handle.read()
            _require(len(value) == self.pins[name]["bytes"] and
                     hashlib.sha256(value).hexdigest() == self.pins[name]["sha256"], f"Consumed bytes differ: {name}")
        return value

    @contextmanager
    def retained(self, name):
        """Streaming equivalent of read_pinned_bytes; no check/hash/path-reopen."""
        pin = self.pins[name]
        path = _path(pin["path"])
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as handle:
            before = os.fstat(handle.fileno())
            _require(stat.S_ISREG(before.st_mode) and before.st_size == pin["bytes"],
                     f"Input type/size differs: {name}")
            _require((before.st_dev, before.st_ino) not in self.original_forbidden_inodes,
                     f"Original forbidden payload inode alias before read: {name}")
            for forbidden in self.forbidden:
                try:
                    other = os.stat(forbidden)
                except FileNotFoundError:
                    continue
                _require((before.st_dev, before.st_ino) != (other.st_dev, other.st_ino),
                         f"Forbidden payload alias before read: {name}")
            signature = _state(before)
            def stable():
                _require(signature == _state(os.fstat(handle.fileno())) == _state(path.stat(follow_symlinks=False)),
                         f"Input descriptor/path changed: {name}")
            stable()
            _require(hashlib.file_digest(handle, "sha256").hexdigest() == pin["sha256"],
                     f"Input SHA256 differs: {name}")
            stable()
            handle.seek(0)
            yield handle
            stable()
        self._consumed(name)

    def rows(self, name, *, source_only=False):
        count, digest = 0, hashlib.sha256()
        with self.retained(name) as handle:
            for count, line in enumerate(handle, 1):
                digest.update(line)
                _require(line.strip(), f"Blank JSONL row: {name}:{count}")
                yield count, (_source_projection(line) if source_only else parse_json(line, f"{name}:{count}"))
            _require(digest.hexdigest() == self.pins[name]["sha256"], f"Consumed bytes differ: {name}")
            _require(count == self.expected_rows[name], f"Row denominator differs: {name}")
        self.row_counts[name] = count

    def pointer(self, name, **selector):
        pin = self.pins[name]
        return {"path": str(Path(pin["path"]).relative_to(ROOT)), "file_sha256": pin["sha256"], **selector}

    def link(self, name, item):
        path = item.get("path", item.get("file", item.get("manifest")))
        digest = item.get("sha256", item.get("manifest_sha256"))
        pin = self.pins[name]
        _require(str(_path(path)) == pin["path"] and digest == pin["sha256"], f"Authority link differs: {name}")
        if "bytes" in item:
            _require(item["bytes"] == pin["bytes"], f"Authority byte denominator differs: {name}")
        if "rows" in item and name in self.expected_rows:
            _require(item["rows"] == self.expected_rows[name], f"Authority row denominator differs: {name}")

    def artifact(self, name, manifest, filename):
        matches = [item for item in manifest["artifacts"] if Path(item["path"]).name == filename]
        _require(len(matches) == 1, f"Expected one artifact: {filename}")
        self.link(name, matches[0])


def _present(value):
    return isinstance(value, str) and bool(value.strip())


def _add(keys, kind, value):
    if not _present(value) or value == EMPTY_SHA:
        return
    if kind.endswith("sha256"):
        _require(re.fullmatch(r"[0-9a-f]{64}", value), f"Invalid {kind}")
    if value not in keys[kind]:
        keys[kind].append(value)


def _metadata_keys(row):
    """The existing audits' typed fields, not new reference-reference comparisons."""
    keys = {kind: [] for kind in KEY_TYPES}
    if row.get("characters") != 0:
        for kind in ("text_sha256", "normalized_sha256"):
            _add(keys, kind, row.get(kind))
    upstream = row.get("upstream", {})
    _add(keys, "original_text_sha256", upstream.get("original_text_sha256"))
    for container in (row, upstream):
        for name in ("title", "wiki_title"):
            value = container.get(name)
            if _present(value):
                _add(keys, "raw_title_sha256", text_hash(value))
                normal = normalized(value)
                if normal:
                    _add(keys, "normalized_title_sha256", text_hash(normal))
                    _add(keys, "normalized_title", normal)
                if name == "wiki_title":
                    _add(keys, "wiki_page", page_key(value))
        for name in ("story_url", "wiki_url", "url", "page_url", "source_url"):
            value = container.get(name)
            if _present(value):
                _add(keys, "raw_url", value)
                if name == "story_url":
                    _add(keys, "story_url_exact", value)
                _add(keys, "wiki_page", url_page_key(value)[0])
    for value in [row.get("group"), *row.get("source_family_keys", [])]:
        _add(keys, "source_family", value)
        if _present(value) and value.startswith("enwiki:"):
            _add(keys, "wiki_page", value)
    for value in row.get("page_family_candidates", []):
        if _present(value) and value.startswith("enwiki:"):
            _add(keys, "wiki_page", value)
    if _present(row.get("source")) and row.get("upstream_id") is not None:
        _add(keys, "source_document", row["source"] + "\x1f" + str(row["upstream_id"]))
    return keys


def _record(row, pointer, roles):
    return {"id": row["id"], "source": row["source"], "group": row.get("group"),
            "split": row.get("split"), "upstream_id": row.get("upstream_id"),
            "roles": sorted(roles), "keys": _metadata_keys(row), "text_available": False,
            "protected": bool(set(roles) & PROTECTED_ROLES), "text_required": False,
            "text_sha256": row.get("text_sha256"), "normalized_sha256": row.get("normalized_sha256"),
            "original_eligible": row.get("eligible"), "eligible": False, "fit_admission": False,
            "exclusion_reasons": row.get("exclusion_reasons", []), "metadata_reference": pointer,
            "unresolved_reason": "natural_text_not_yet_resolved"}


def _prepared_roles(row, allowed):
    source, split = row["source"], row["split"]
    roles = {"prepared_metadata", f"prepared:{source}:{split}"}
    if row["eligible"] and split == "train" and source in allowed:
        roles.add("initial_fit")
    if not row["eligible"]:
        roles.add("excluded")
    if row["eligible"] and split == "dev":
        roles.add("initial_dev")
    if source == "narrativeqa" and split in {"dev", "confirmation"}:
        roles.add("retrospective_dev" if split == "dev" else "retrospective_test")
    if source == "fiqa" and split == "confirmation":
        roles.add("excluded_fiqa_confirmation_metadata")
    if source == "scifact":
        roles.add("scifact_reserved")
    return roles


def _source_projection(payload):
    """Decode only natural-source fields; lexically skip embedded query values.

    Prepared *.documents.jsonl contain embedded query arrays. The skipped JSON
    values are NEVER passed to json.JSONDecoder, including on final documents.
    """
    raw, decoder = payload.decode("utf-8"), json.JSONDecoder()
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
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
            elif char in "]}":
                if depth == 0:
                    return cursor
                depth -= 1
            elif char == "," and depth == 0:
                return cursor
        raise ValueError("Unterminated skipped document field")
    pos = whitespace(0)
    _require(pos < len(raw) and raw[pos] == "{", "Expected natural-source object")
    pos, result, seen = whitespace(pos + 1), {}, set()
    while raw[pos] != "}":
        key, pos = decoder.raw_decode(raw, pos)
        _require(isinstance(key, str) and key not in seen, "Invalid/duplicate natural-source key")
        seen.add(key)
        pos = whitespace(pos)
        _require(raw[pos] == ":", "Malformed natural-source field")
        pos = whitespace(pos + 1)
        if key in SOURCE_FIELDS:
            result[key], pos = decoder.raw_decode(raw, pos)
        else:
            pos = skip_value(pos)
        pos = whitespace(pos)
        if raw[pos] == ",":
            pos = whitespace(pos + 1)
        else:
            _require(raw[pos] == "}", "Malformed natural-source delimiter")
    _require(whitespace(pos + 1) == len(raw), "Trailing natural-source content")
    return result


class _ProjectionText:
    """Supply authenticated bytes to the existing lexical QASPER projector."""
    def __init__(self, payload):
        self.value = payload.decode("utf-8")

    def read_text(self):
        return self.value


def load(declaration: dict) -> dict:
    """Return the complete pinned reference catalog; all admission flags are false."""
    _require(declaration["schema"] == SCHEMA, "Unknown reference catalog declaration")
    _require(declaration["eligible"] is False and declaration["fit_admission"] is False,
             "A reference component cannot grant admission")
    inputs = _Inputs(declaration)
    authority = inputs.json("metadata_authority")
    for name in ("initial_reservation", "prepared_manifest", "prepared_documents", "legal_prepared_manifest",
                 "legal_documents", "legal_case_families", "mldr_family_manifest", "mldr_dev_clusters",
                 "mldr_confirmation_clusters", "mldr_native_manifest", "legal_family_manifest",
                 "legal_dev_clusters", "legal_confirmation_clusters", "legal_native_manifest",
                 "scifact_native_manifest", "protected_catalog"):
        inputs.link(name, authority["inputs"][name])
    inputs.link("protected_catalog_report", authority["inputs"]["old_catalog_report"])
    initial = inputs.json("initial_reservation")
    prepared = inputs.json("prepared_manifest")
    legal_prepared = inputs.json("legal_prepared_manifest")
    families = {name: inputs.json(name + "_family_manifest") for name in ("mldr", "legal")}
    native = {name: inputs.json(name + "_native_manifest") for name in ("mldr", "legal", "scifact")}
    old = inputs.json("protected_catalog_report")
    decoded = inputs.json("decoded_metadata_summary")
    cross = inputs.json("cross_identity_result")
    inputs.link("prepared_manifest", initial["data_manifest"])
    inputs.artifact("prepared_documents", prepared, "documents.manifest.jsonl")
    inputs.artifact("legal_documents", legal_prepared, "documents.manifest.jsonl")
    inputs.artifact("protected_catalog", old, "protected_references.jsonl")
    inputs.link("prepared_documents", families["mldr"]["document_metadata"])
    inputs.link("legal_documents", families["legal"]["audited_case_metadata"])
    inputs.link("mldr_native_manifest", families["mldr"]["native_manifest"])
    inputs.link("legal_native_manifest", {"path": families["legal"]["native_v2_manifest"],
                                          "sha256": families["legal"]["native_v2_manifest_sha256"]})
    inputs.artifact("legal_case_families", families["legal"], "case_families.jsonl")
    _require(prepared["unique_document_ids"] == 47566 and families["legal"]["cases"] == 15729,
             "Prepared/family document denominator changed")
    for name, count in (("mldr", 200000), ("legal", 15729), ("scifact", 5183)):
        _require(native[name]["candidate_corpus_documents"] == count, f"Native denominator differs: {name}")
    records, metadata, source_tables = {}, {}, {}
    for name, count in (("prepared_documents", 47566), ("legal_documents", 15729)):
        table = {}
        for line, row in inputs.rows(name):
            identifier = row["id"]
            _require(identifier not in records, "Conflicting/duplicate reference identity")
            roles = _prepared_roles(row, initial["permitted_training_sources"]) if name == "prepared_documents" else {"legal_metadata", "legal_metadata_" + row["split"]}
            if name == "legal_documents":
                _require(row["source"] == "ecthr_pcr", "Unexpected legal metadata namespace")
                temporal = row["variant_training_eligible"]["native_temporal"]
                if row["split"] == "train":
                    roles.add("legal_native_temporal_fit" if temporal else "excluded")
            record = _record(row, inputs.pointer(name, jsonl_line=line, document_id=identifier), roles)
            if name == "legal_documents":
                record["original_variant_training_eligible"] = row["variant_training_eligible"]
            records[identifier] = record
            metadata[identifier] = row
            table[identifier] = row
        _require(len(table) == count, "Incomplete metadata identity axis")
        source_tables[name] = table
    _require(sum("initial_fit" in r["roles"] for r in records.values()) == 37841,
             "Original three-source TRAIN denominator differs")
    _require(sum("legal_native_temporal_fit" in r["roles"] for r in records.values()) == 10234,
             "Original primary legal TRAIN denominator differs")
    case_ids = set()
    for _, case in inputs.rows("legal_case_families"):
        identifier = case["id"]
        _require(identifier not in case_ids and identifier in source_tables["legal_documents"], "Invalid legal case identity")
        meta = metadata[identifier]
        _require(all(case[key] == meta[key] for key in ("group", "upstream_id", "source_family_keys")) and
                 case["base_application"] == meta["upstream"]["base_application"], "Legal family identity conflict")
        case_ids.add(identifier)
    _require(case_ids == set(source_tables["legal_documents"]), "Missing legal family members")

    owner_members, owner_coverage = {}, {}
    for axis, (expected_owners, expected_groups, expected_members) in OWNER_AXES.items():
        source, split = axis.split("_", 1)
        name = axis + "_clusters"
        inputs.artifact(name, families[source], split + ".query_clusters.jsonl")
        table = source_tables["prepared_documents" if source == "mldr" else "legal_documents"]
        owners, groups, query_ids = set(), set(), set()
        for _, row in inputs.rows(name):
            _require(row["role"] == "query_cluster_metadata_only" and row["fit_admission"] is False,
                     "Owner metadata cannot contain fitting admission")
            _require(not ({"text", "query", "qrels", "positives", "scores", "answers"} & row.keys()),
                     "Unexpected owner payload fields")
            _require(row["id"] not in query_ids and row["source_document_id"] in table, "Missing/duplicate official owner")
            meta = table[row["source_document_id"]]
            _require(meta["group"] == row["group"] and row["split"] == split, "Owner group/split conflict")
            if source == "mldr":
                _require(meta["source"] == "mldr_en" and row["id"] in meta["query_ids"], "MLDR owner identity conflict")
            else:
                _require(meta["upstream_id"] == row["upstream_id"] and
                         meta["upstream"]["base_application"] == row["base_application"], "Legal owner identity conflict")
            query_ids.add(row["id"])
            owners.add(row["source_document_id"])
            groups.add(row["group"])
        members = {identifier for identifier, row in table.items() if row["group"] in groups}
        _require((len(query_ids), len(groups), len(members)) == (expected_owners, expected_groups, expected_members)
                 and len(owners) == expected_owners and owners <= members, f"Incomplete owner-family denominator: {axis}")
        summary_axis = source + ("_final" if split == "confirmation" else "_dev")
        inherited = decoded["owner_family_coverage"][summary_axis]
        _require((inherited["official_owner_rows"], inherited["operational_groups"], inherited["all_known_member_documents"]) ==
                 (expected_owners, expected_groups, expected_members), "Completed metadata coverage contradicts owners")
        role = source + ("_final_owner_family" if split == "confirmation" else "_dev_owner_family")
        for identifier in members:
            records[identifier]["roles"].append(role)
        owner_members[axis] = members
        owner_coverage[axis] = {"official_owners": len(owners), "groups": len(groups), "family_members": len(members),
                                "fresh_only_filter_used": False, "blanket_native_candidate_protection": False}

    catalog, scopes, phase1_counts = {}, defaultdict(set), Counter()
    old_input_pins = {str(_path(item["path"])): item for item in old["input_bindings"]}
    for line, row in inputs.rows("protected_catalog"):
        identifier, scope = row["id"], row["scope"]
        _require(identifier not in catalog and row["fit_admission"] is False, "Duplicate/admitted protected reference")
        pointer = row["private_text_reference"]
        source_pin = old_input_pins.get(str(_path(pointer["path"])))
        _require(source_pin is not None and source_pin["sha256"] == pointer["file_sha256"], "Old private source pointer changed")
        if scope.startswith("phase1_"):
            _require(identifier not in records, "Phase1/current namespace collision")
            if scope == "phase1_qasper":
                split = pointer["split"]
                _require(split in {"train", "dev", "test"}, "Unknown QASPER source split")
                role = "phase1_qasper_" + split
                phase1_counts["qasper_" + split] += 1
            else:
                _require(scope in {"phase1_bright_biology", "phase1_bright_economics"}, "Unknown Phase1 source")
                split, role = "retrospective", scope
                phase1_counts[scope.removeprefix("phase1_")] += 1
            meta = {**row, "source": scope, "split": split}
            records[identifier] = _record(meta, inputs.pointer("protected_catalog", jsonl_line=line), {role, "phase1_reserved"})
            metadata[identifier] = meta
        else:
            _require(scope in {"scifact_all_candidates", "mldr_all_final_owner_family_members", "legal_all_final_source_family_members"},
                     "Unknown old catalog scope")
            _require(identifier in records, "Old protected identity missing from complete metadata")
            meta = metadata[identifier]
            _require(all(meta[key] == row[key] for key in ("text_sha256", "normalized_sha256")) and
                     (row["group"] is None or meta["group"] == row["group"]), "Old catalog/current identity conflict")
        if row["title_present"]:
            existing = records[identifier]["keys"]["raw_title_sha256"]
            _require(not existing or row["title_sha256"] in existing, "Protected raw title hash conflict")
            _add(records[identifier]["keys"], "raw_title_sha256", row["title_sha256"])
        records[identifier]["prior_private_text_reference"] = pointer
        catalog[identifier] = row
        scopes[scope].add(identifier)
    _require(dict(phase1_counts) == PHASE1_COUNTS == old["protected_reference_coverage"]["phase1"], "Incomplete ALL Phase1 axis")
    _require(scopes["mldr_all_final_owner_family_members"] == owner_members["mldr_confirmation"] and
             scopes["legal_all_final_source_family_members"] == owner_members["legal_confirmation"], "Old protected family closure differs")
    scifact_ids = {identifier for identifier, row in metadata.items() if row["source"] == "scifact"}
    _require(len(scifact_ids) == 5183 and scifact_ids == scopes["scifact_all_candidates"], "ALL5183 SciFact candidates are required")
    _require(len(records) == 65920, "Consolidated existing reference denominator differs")

    documents, resolved = [], set()
    def attach(identifier, text, pointer, *, title="", upstream_id=None, title_pointer=None):
        _require(identifier in records and isinstance(text, str), "Unknown/nontext document")
        meta, record = metadata[identifier], records[identifier]
        digest, normal_digest = text_hash(text), text_hash(normalized(text))
        _require(digest == meta["text_sha256"] and normal_digest == meta["normalized_sha256"],
                 f"Natural text/metadata identity conflict: {identifier}")
        if "characters" in meta:
            _require(len(text) == meta["characters"], f"Natural text character denominator differs: {identifier}")
        if upstream_id is not None:
            _require(str(upstream_id) == str(meta["upstream_id"]), f"Natural text upstream identity differs: {identifier}")
        if title:
            old_title = record["keys"]["raw_title_sha256"]
            _require(not old_title or text_hash(title) in old_title, "Natural title/raw metadata conflict")
            _add(record["keys"], "raw_title_sha256", text_hash(title))
            normal_title = normalized(title)
            if normal_title:
                _add(record["keys"], "normalized_title_sha256", text_hash(normal_title))
                _add(record["keys"], "normalized_title", normal_title)
        record["private_text_reference"] = pointer
        if not text.strip():
            record["unresolved_reason"] = "sealed_prepared_text_empty"
            return
        _require(identifier not in resolved, "Repeated natural-text resolution")
        documents.append(Document(identifier, "reference", text, pointer, title=title,
                                  group=record["group"], upstream_id=record["upstream_id"],
                                  title_pointer=(title_pointer or (pointer | {"field": "title"})) if title else None))
        resolved.add(identifier)
        record["text_available"] = True
        record["unresolved_reason"] = None

    prepared_seen = set()
    expected_exports = {"train.documents.jsonl", "dev.documents.jsonl", "confirmation.documents.jsonl",
                        "retrospective.narrativeqa.test.documents.jsonl", "excluded.documents.jsonl"}
    _require({Path(inputs.pins[name]["path"]).name for name in declaration["prepared_text_inputs"]} == expected_exports and
             len(declaration["prepared_text_inputs"]) == len(expected_exports), "Incomplete primary prepared text exports")
    for name in declaration["prepared_text_inputs"]:
        inputs.artifact(name, prepared, Path(inputs.pins[name]["path"]).name)
        for line, row in inputs.rows(name, source_only=True):
            identifier = row["id"]
            _require(identifier in source_tables["prepared_documents"] and identifier not in prepared_seen,
                     "Prepared text export identity duplicated/missing")
            meta = metadata[identifier]
            _require(all(row[key] == meta[key] for key in ("group", "source", "split", "upstream_id", "text_sha256")),
                     "Prepared export identity/role conflict")
            prepared_seen.add(identifier)
            if row["source"] == "scifact":
                _require(text_hash(row["text"]) == meta["text_sha256"], "Prepared SciFact text identity differs")
                continue
            upstream = meta.get("upstream", {})
            title_field = "title" if upstream.get("title") else "wiki_title"
            title = upstream.get(title_field) or ""
            attach(identifier, row["text"], inputs.pointer(name, jsonl_line=line, document_id=identifier, field="text"),
                   title=title, upstream_id=row["upstream_id"],
                   title_pointer=records[identifier]["metadata_reference"] | {"field": "upstream." + title_field})
    _require(prepared_seen == set(source_tables["prepared_documents"]), "Missing primary prepared document exports")

    for name, source, expected_ids in (("scifact_corpus", "scifact", scifact_ids),
                                        ("legal_corpus", "legal", case_ids)):
        inputs.artifact(name, native[source], "corpus.documents.jsonl")
        seen = set()
        for line, row in inputs.rows(name, source_only=True):
            identifier = row["id"]
            _require(identifier in expected_ids and identifier not in seen, "Native reference identity conflict")
            _require(row["text_sha256"] == metadata[identifier]["text_sha256"], "Native document hash declaration conflict")
            title = ""
            if source == "scifact":
                title, abstract = row["upstream_fields"]["title"], row["upstream_fields"]["text"]
                _require(row["text"] == "\n\n".join(value for value in (title, abstract) if value), "SciFact source assembly changed")
            pointer = inputs.pointer(name, jsonl_line=line, document_id=identifier, field="text")
            attach(identifier, row["text"], pointer, title=title, upstream_id=row["upstream_id"],
                   title_pointer=pointer | {"field": "upstream_fields.title"})
            seen.add(identifier)
        _require(seen == expected_ids, "Native reference text axis incomplete")

    phase1_resolved = set()
    for spec in declaration["phase1_text_inputs"]:
        name, scope = spec["input"], spec["scope"]
        _require(inputs.pins[name]["path"] in old_input_pins, "Unrecognized Phase1 natural source")
        inputs.link(name, old_input_pins[inputs.pins[name]["path"]])
        count = 0
        if scope == "phase1_qasper":
            for upstream, paper in qasper_sources(_ProjectionText(inputs.bytes(name))):
                identifier = "phase1:qasper:" + upstream
                fields = [("title", paper["title"]), ("abstract", paper["abstract"])]
                for si, section in enumerate(paper["full_text"]):
                    fields.append((f"full_text[{si}].section_name", section.get("section_name") or ""))
                    fields.extend((f"full_text[{si}].paragraphs[{pi}]", paragraph) for pi, paragraph in enumerate(section["paragraphs"]))
                fields = [(key, value) for key, value in fields if value]
                pointer = inputs.pointer(name, json_document_key=upstream, fields=[key for key, _ in fields], split=spec["split"])
                _require(identifier in catalog and pointer == catalog[identifier]["private_text_reference"], "QASPER source projection pointer changed")
                attach(identifier, "\n\n".join(value for _, value in fields), pointer, title=paper["title"], upstream_id=upstream)
                phase1_resolved.add(identifier)
                count += 1
        else:
            import pyarrow.parquet as pq
            _require(scope in {"phase1_bright_biology", "phase1_bright_economics"}, "Unknown BRIGHT scope")
            domain = scope.removeprefix("phase1_bright_")
            with inputs.retained(name) as handle:
                for batch in pq.ParquetFile(handle).iter_batches(batch_size=128, columns=["id", "content"]):
                    for row in batch.to_pylist():
                        identifier = f"phase1:bright:{domain}:{row['id']}"
                        pointer = inputs.pointer(name, parquet_row_zero_based=count, document_id=row["id"], field="content")
                        _require(identifier in catalog and pointer == catalog[identifier]["private_text_reference"], "BRIGHT source pointer changed")
                        attach(identifier, row["content"], pointer, upstream_id=str(row["id"]))
                        phase1_resolved.add(identifier)
                        count += 1
        _require(count == spec["rows"], "Phase1 source denominator differs")
    _require(phase1_resolved == set().union(*(ids for scope, ids in scopes.items() if scope.startswith("phase1_"))),
             "Incomplete Phase1 natural text resolution")

    extra_counts, extra_ids = Counter(), set()
    key_map = {"canonical_full_text_SHA256_equality": "text_sha256",
               "canonical_normalized_text_SHA256_equality": "normalized_sha256",
               "raw_title_SHA256_equality": "raw_title_sha256", "exact_available_URL_equality": "raw_url",
               "operational_Wikipedia_page_key_from_title_or_URL": "wiki_page"}
    for index, row in enumerate(cross["additional_reference_metadata"]):
        identifier, split = row["id"], row["source_split"]
        _require(identifier not in records and split in {"valid", "test"} and row["content_status"] == "unavailable_not_read",
                 "Contradictory excluded story metadata")
        _require(row["reference_role"] == "original_excluded_retrospective_" + split, "Excluded story role changed")
        meta = {"id": identifier, "source": "narrativeqa", "split": "dev" if split == "valid" else "confirmation",
                "upstream_id": identifier.removeprefix("narrativeqa:"), "group": None, "eligible": False}
        record = _record(meta, inputs.pointer("cross_identity_result", json_array="additional_reference_metadata", index=index),
                         {"excluded", "retrospective_dev" if split == "valid" else "retrospective_test"})
        record["source_split"] = split
        record["unresolved_reason"] = "excluded_story_natural_text_unavailable_in_staged_sources"
        record["inherited_typed_keys"] = row["keys"]
        for old_kind, kind in key_map.items():
            for value in row["keys"][old_kind]:
                _add(record["keys"], kind, value)
        _require(not record["keys"]["text_sha256"] and not record["keys"]["normalized_sha256"], "Unavailable story has contradictory content keys")
        for value in row["keys"]["normalized_title_equality"]:
            _add(record["keys"], "normalized_title_sha256", text_hash(value))
            _add(record["keys"], "normalized_title", value)
        records[identifier] = record
        extra_ids.add(identifier)
        extra_counts[split] += 1
    _require(dict(extra_counts) == {"valid": 23, "test": 61} == cross["missing_old_reference_counts"],
             "Incomplete excluded VALID/TEST story metadata")

    unresolved = {identifier: record["unresolved_reason"] for identifier, record in records.items() if not record["text_available"]}
    _require(all(reason in {"sealed_prepared_text_empty", "excluded_story_natural_text_unavailable_in_staged_sources"}
                 for reason in unresolved.values()), "Known nonempty reference lacks a natural-text resolver")
    _require(len(records) == 66004 and len(documents) == 65882 and len(unresolved) == 122,
             "Reference/text/unresolved denominator differs")
    for axis, members in owner_members.items():
        _require(members <= resolved, f"Owner-family natural texts missing: {axis}")
        owner_coverage[axis]["resolved_family_members"] = len(members)
    for identifier, record in records.items():
        record["roles"] = sorted(set(record["roles"]))
        record["keys"] = {kind: sorted(values) for kind, values in record["keys"].items()}
        record["protection_roles"] = sorted(set(record["roles"]) & PROTECTED_ROLES)
        record["protected"] = bool(record["protection_roles"])
        record["text_required"] = identifier not in extra_ids and bool(set(record["roles"]) & TEXT_REQUIRED_ROLES)
        record["reference_kind"] = "metadata_only_exclusion_hint" if identifier in unresolved else "natural_text_reference"
        _require(not record["text_required"] or record["text_available"],
                 f"Required evaluated reference lacks natural text: {identifier}")
    coverage = {
        "records": len(records), "documents": len(documents), "queries": 0, "scope": "reference",
        "all_admission_flags_false": True, "prepared_metadata_records": 47566, "original_initial_train_records": 37841,
        "legal_metadata_records": 15729, "original_primary_legal_train_records": 10234,
        "phase1": dict(phase1_counts), "scifact_all_reserved": 5183, "owner_families": owner_coverage,
        "excluded_story_metadata": dict(extra_counts), "unresolved_records": len(unresolved),
        "unresolved_by_source": dict(Counter(records[identifier]["source"] for identifier in unresolved)),
        "unresolved_by_reason": dict(Counter(unresolved.values())),
        "protected_role_policy": sorted(PROTECTED_ROLES), "text_required_role_policy": sorted(TEXT_REQUIRED_ROLES),
        "metadata_only_text_requirement_exception": "unused excluded NarrativeQA VALID23/TEST61 descriptions are hints, not evaluated natural-text references",
        "protected_records": sum(record["protected"] for record in records.values()),
        "required_evaluation_text_records": sum(record["text_required"] for record in records.values()),
        "required_evaluation_text_unresolved": 0,
        "required_evaluation_text_by_source": dict(Counter(record["source"] for record in records.values() if record["text_required"])),
        "metadata_only_exclusion_hint_records": len(unresolved),
        "source_records": dict(Counter(record["source"] for record in records.values())),
        "role_records_overlapping": dict(Counter(role for record in records.values() for role in record["roles"])),
        "input_rows": inputs.row_counts, "consumed_declared_bytes": sum(pin["bytes"] for pin in inputs.bindings.values()),
        "mldr_natural_text_resolver": "complete_primary_prepared_exports_verified_against_all_owner_metadata_and_old_catalog_hashes",
        "native_mldr_corpus_read": False, "native_mldr_corpus_declared_documents": 200000,
        "query_tables_read": False, "embedded_query_values_decoded": False, "qas_values_decoded": False,
        "mixed_source_export_hash_scope": "whole-file bytes authenticated; embedded queries and QASPER qas values lexically skipped, never JSON-decoded",
        "reference_reference_comparisons": False,
        "independence_or_clearance_claim": False, "original_train_query_lineage": "loaded_separately_by_admission_consumer",
    }
    return {"documents": documents, "records": records, "queries": [],
            "bindings": [{"name": name, **pin} for name, pin in sorted(inputs.bindings.items())], "coverage": coverage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--declaration", type=Path, required=True)
    parser.add_argument("--declaration-sha256")
    args = parser.parse_args()
    path = _path(str(args.declaration.absolute()))
    expected = args.declaration_sha256
    if expected is None:
        _require(path == DEFAULT_DECLARATION, "A nondefault declaration requires --declaration-sha256")
        expected = DEFAULT_DECLARATION_SHA256
    pin = {"path": str(path), "sha256": expected, "bytes": path.stat(follow_symlinks=False).st_size}
    declaration = parse_json(read_pinned_bytes(pin, forbidden_paths=_forbidden_payloads()), "reference declaration")
    result = load(declaration)
    print(json.dumps({"schema": SCHEMA, "declaration": pin, "coverage": result["coverage"],
                      "bindings": result["bindings"], "eligible": False, "fit_admission": False}, sort_keys=True))


if __name__ == "__main__":
    main()
