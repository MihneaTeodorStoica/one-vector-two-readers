"""CPU-only, score-free Phase2 source acquisition and content-family preparation.

Run with the existing environment: .venv/bin/python studies/phase2/acquisition.py prepare
All generated data, metadata and reports stay under studies/phase2/local/.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import io
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import time
import zipfile

import requests

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
LOCAL = BASE / "local"
RAW = LOCAL / "raw"
REVISIONS = {
    "Shitao/MLDR": "d67138e705d963e346253a80e59676ddb418810a",
    "deepmind/narrativeqa": "2e643e7363944af1c33a652d1c87320d0871c4e4",
    "BeIR/fiqa": "979c07a7cb5ccc6ca009792241fa1250b98055dd",
    "BeIR/fiqa-qrels": "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
    "BeIR/scifact": "b3b5335604bf5ee3c4447671af975ea25143d4f5",
    "BeIR/scifact-qrels": "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
}
SOURCE_FILES = {
    "Shitao/MLDR": [f"mldr-v1.0-en/{s}.jsonl.gz" for s in ("train", "dev", "test", "corpus")],
    "deepmind/narrativeqa": ["data/narrativeqa-master.zip", "data/narrativeqa_full_text.zip"],
    "BeIR/fiqa": ["corpus/corpus-00000-of-00001.parquet", "queries/queries-00000-of-00001.parquet"],
    "BeIR/fiqa-qrels": ["train.tsv", "dev.tsv", "test.tsv"],
    "BeIR/scifact": ["corpus/corpus-00000-of-00001.parquet", "queries/queries-00000-of-00001.parquet"],
    "BeIR/scifact-qrels": ["train.tsv", "test.tsv"],
}
RANK = {"train": 0, "dev": 1, "confirmation": 2}
SCHEMA_VERSION = 1


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    count = 0
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    temporary.replace(path)
    return {"path": str(path.relative_to(ROOT)), "rows": count,
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def raw_path(repo: str, filename: str) -> Path:
    return RAW / repo.replace("/", "--") / filename


def get_json(url: str):
    response = requests.get(url, timeout=(30, 120))
    response.raise_for_status()
    return response.json()


def source_plan() -> list[dict]:
    """Resolve file sizes and LFS SHA256s only at immutable pinned revisions."""
    plan = []
    for repo, files in SOURCE_FILES.items():
        revision = REVISIONS[repo]
        for directory in sorted({str(Path(f).parent) for f in files}):
            suffix = "" if directory == "." else "/" + directory
            url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}{suffix}"
            cache = LOCAL / "metadata" / (repo.replace("/", "--") + "--" + directory.replace("/", "--") + ".json")
            if cache.exists():
                tree = json.loads(cache.read_text())
            else:
                tree = get_json(url)
                save_json(cache, tree)
            for item in tree:
                filename = item["path"]
                if filename not in files:
                    continue
                plan.append({"repo": repo, "revision": revision, "filename": filename,
                             "bytes": item["size"], "git_blob": item["oid"],
                             "expected_sha256": item.get("lfs", {}).get("oid"),
                             "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{filename}",
                             "metadata_url": url})
        card = raw_path(repo, "README.md")
        if not card.exists():
            response = requests.get(f"https://huggingface.co/datasets/{repo}/raw/{revision}/README.md", timeout=120)
            response.raise_for_status()
            card.parent.mkdir(parents=True, exist_ok=True)
            card.write_bytes(response.content)
    expected = sum(len(v) for v in SOURCE_FILES.values())
    if len(plan) != expected:
        raise ValueError(f"Incomplete pinned metadata: {len(plan)} files, expected {expected}")
    save_json(LOCAL / "download_plan.json", plan)
    return plan


def download_one(item: dict) -> dict:
    path = raw_path(item["repo"], item["filename"])
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    existed = path.exists()
    if not existed:
        if shutil.disk_usage(LOCAL).free < item["bytes"] + 10 * 1024**3:
            raise RuntimeError("Acquisition would breach the 10GiB free-space reserve")
        temporary = path.with_name(path.name + ".partial")
        # A completed artifact is immutable. Failed partial HTTP transfers are never used.
        with requests.get(item["url"], stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for block in response.iter_content(1024 * 1024):
                    handle.write(block)
        if temporary.stat().st_size != item["bytes"]:
            raise ValueError(f"Download size mismatch: {path}")
        if item["expected_sha256"] and sha256(temporary) != item["expected_sha256"]:
            raise ValueError(f"Download SHA256 mismatch: {path}")
        temporary.replace(path)
    actual = sha256(path)
    if path.stat().st_size != item["bytes"] or (item["expected_sha256"] and actual != item["expected_sha256"]):
        raise ValueError(f"Pinned artifact mismatch: {path}")
    result = item | {"path": str(path.relative_to(ROOT)), "sha256": actual,
                     "elapsed_seconds": time.perf_counter() - start, "already_present": existed}
    print(json.dumps({k: result[k] for k in ("repo", "filename", "bytes", "elapsed_seconds", "already_present")}), flush=True)
    return result


def download() -> dict:
    start = time.perf_counter()
    plan = source_plan()
    with ThreadPoolExecutor(max_workers=3) as workers:
        artifacts = list(workers.map(download_one, plan))
    cards = [{"repo": repo, "revision": revision,
              "path": str(raw_path(repo, "README.md").relative_to(ROOT)),
              "sha256": sha256(raw_path(repo, "README.md"))}
             for repo, revision in REVISIONS.items()]
    manifest = {"schema_version": SCHEMA_VERSION, "operation": "CPU HTTP acquisition; no model execution",
                "artifacts": artifacts, "cards": cards, "elapsed_seconds": time.perf_counter() - start,
                "downloaded_bytes": sum(a["bytes"] for a in artifacts),
                "comparative_scoring_performed": False}
    save_json(LOCAL / "downloads.json", manifest)
    return manifest


def iter_mldr(split: str):
    with gzip.open(raw_path("Shitao/MLDR", f"mldr-v1.0-en/{split}.jsonl.gz"), "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def make_doc(identifier: str, text: str, source: str, split: str, upstream_id: str, **metadata) -> dict:
    if not isinstance(text, str):
        raise TypeError(f"Natural document text must be a string: {identifier}")
    return {"id": identifier, "group": identifier, "text": text, "source": source,
            "split": split, "queries": [], "upstream_id": upstream_id,
            "text_sha256": text_hash(text), "normalized_sha256": text_hash(normalized(text)),
            "characters": len(text), "whitespace_words": len(text.split()),
            "eligible": bool(text.strip()), "exclusion_reasons": [] if text.strip() else ["empty_upstream_text"],
            "upstream": metadata}


def read_mldr(max_docs: int):
    """Keep all supervised positives and a bounded round-robin hard-negative pool."""
    docs, queries, exclusions = {}, [], []
    positive_ids = set()
    query_counts = Counter()
    # Held-out memberships are established before any training examples are derived.
    for upstream_split, split in (("test", "confirmation"), ("dev", "dev"), ("train", "train")):
        for row in iter_mldr(upstream_split):
            query_counts[upstream_split] += 1
            positives = ["mldr:" + p["docid"] for p in row["positive_passages"]]
            positive_ids.update(positives)
            query = {"id": "mldr:" + row["query_id"], "upstream_id": row["query_id"],
                     "text": row["query"], "positive_ids": positives, "source": "mldr_en",
                     "split": split, "upstream_split": upstream_split,
                     "query_origin": "GPT-3.5 generated from native Wikipedia paragraphs",
                     "negative_ids": ["mldr:" + p["docid"] for p in row["negative_passages"]],
                     "excluded_ids": []}
            queries.append(query)
            for passage in row["positive_passages"]:
                identifier = "mldr:" + passage["docid"]
                previous = docs.get(identifier)
                if previous:
                    if previous["text_sha256"] != text_hash(passage["text"]):
                        raise ValueError(f"Conflicting MLDR ID/text: {identifier}")
                    previous["upstream"]["positive_splits"] = sorted(set(previous["upstream"]["positive_splits"] + [upstream_split]))
                else:
                    docs[identifier] = make_doc(identifier, passage["text"], "mldr_en", split, passage["docid"],
                                                positive_splits=[upstream_split], selected_role="positive")
    if len(docs) > max_docs:
        raise ValueError("MLDR max-docs cannot exclude official positive documents")
    # One leading hard negative per query in source order, then successive ranks.
    # This bounded distractor pool is not the official 200k-document evaluation corpus.
    negative_rank = 0
    while len(docs) < max_docs:
        added = 0
        for row in iter_mldr("train"):
            negatives = row["negative_passages"]
            if negative_rank >= len(negatives):
                continue
            passage = negatives[negative_rank]
            identifier = "mldr:" + passage["docid"]
            if identifier in docs:
                if docs[identifier]["text_sha256"] != text_hash(passage["text"]):
                    raise ValueError(f"Conflicting MLDR negative ID/text: {identifier}")
                continue
            docs[identifier] = make_doc(identifier, passage["text"], "mldr_en", "train", passage["docid"],
                                        positive_splits=[], selected_role="hard_negative", negative_rank=negative_rank)
            added += 1
            if len(docs) >= max_docs:
                break
        if not added:
            break
        negative_rank += 1
    return list(docs.values()), queries, {"upstream_query_counts": dict(query_counts),
                                         "positive_document_ids": len(positive_ids),
                                         "selected_documents": len(docs), "exclusions": exclusions}


def parquet_rows(repo: str, subset: str):
    import pyarrow.parquet as pq
    path = raw_path(repo, f"{subset}/{subset}-00000-of-00001.parquet")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048):
        yield from batch.to_pylist()


def read_qrels(repo: str, split: str) -> dict[str, list[str]]:
    positives = defaultdict(list)
    with raw_path(repo, f"{split}.tsv").open() as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            qid, did = str(row["query-id"]), str(row["corpus-id"])
            if float(row["score"]) > 0:
                positives[qid].append(did)
    return {qid: sorted(set(ids)) for qid, ids in positives.items()}


def read_beir(name: str, training: bool):
    repo = "BeIR/" + name
    queries_by_id = {r["_id"]: r for r in parquet_rows(repo, "queries")}
    docs_by_id = {r["_id"]: r for r in parquet_rows(repo, "corpus")}
    docs, queries = [], []
    splits = (("train", "train"), ("dev", "dev")) if training else (("test", "confirmation"),)
    memberships = defaultdict(set)
    # FiQA official test positives are quarantined even though no final FiQA scores are planned.
    reserved = set()
    if training:
        reserved = {did for ids in read_qrels(repo + "-qrels", "test").values() for did in ids}
    for upstream_split, split in splits:
        for qid, positives in sorted(read_qrels(repo + "-qrels", upstream_split).items()):
            queries.append({"id": f"{name}:{qid}", "upstream_id": qid,
                            "text": queries_by_id[qid]["text"],
                            "positive_ids": [f"{name}:{did}" for did in positives],
                            "source": name, "split": split, "upstream_split": upstream_split,
                            "query_origin": "native financial question" if training else "human scientific claim",
                            "negative_ids": [], "excluded_ids": []})
            for did in positives:
                memberships[did].add(split)
    for did in reserved:
        # Keep every held-out gold source text in the integrity population, even
        # when its ID was absent from train/dev positives, to detect alias families.
        memberships[did].add("confirmation")
    selected_ids = sorted(memberships) if training else sorted(docs_by_id)
    for did in selected_ids:
        row = docs_by_id[did]
        split = max(memberships[did], key=RANK.get) if training else "confirmation"
        text = "\n\n".join(part for part in (row["title"], row["text"]) if part)
        doc = make_doc(f"{name}:{did}", text, name, split, did, title=row["title"],
                       selected_role="positive" if training else "official_corpus",
                       official_test_positive=did in reserved)
        if training and did in reserved:
            doc["eligible"] = False
            doc["exclusion_reasons"].append("fiqa_official_test_positive")
        docs.append(doc)
    return docs, queries, {"full_corpus_documents": len(docs_by_id), "selected_documents": len(docs),
                           "official_test_positive_ids_reserved": len(reserved),
                           "inductive_warning": "FiQA train/dev/test share a corpus; official FiQA evaluation would be transductive. No FiQA final scores planned." if training else
                           "Entire SciFact official candidate corpus reserved from all training, including unsupervised."}


def story_plain_text(raw: str) -> tuple[str, str]:
    if not re.search(r"<(?:html|!doctype|head|body|pre|br)\b", raw[:8192], flags=re.I):
        return raw, "unchanged_plain_text"

    class StoryParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.parts = []
            self.hidden = 0

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style"):
                self.hidden += 1

        def handle_endtag(self, tag):
            if tag in ("script", "style"):
                self.hidden = max(0, self.hidden - 1)

        def handle_data(self, data):
            if not self.hidden:
                self.parts.append(data)

    parser = StoryParser()
    parser.feed(raw)
    parser.close()
    return "\n".join(parser.parts), "HTMLParser_visible_text_no_scripts_or_styles"


def read_narrativeqa():
    repo = "deepmind/narrativeqa"
    docs, queries = [], []
    with zipfile.ZipFile(raw_path(repo, "data/narrativeqa-master.zip")) as metadata_zip:
        document_member = next(n for n in metadata_zip.namelist() if n.endswith("/documents.csv"))
        question_member = next(n for n in metadata_zip.namelist() if n.endswith("/qaps.csv"))
        with metadata_zip.open(document_member) as handle:
            metadata = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")))
        with metadata_zip.open(question_member) as handle:
            questions = list(csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")))
    missing = []
    with zipfile.ZipFile(raw_path(repo, "data/narrativeqa_full_text.zip")) as text_zip:
        members = {Path(n).stem: n for n in text_zip.namelist() if n.endswith(".content")}
        for row in metadata:
            did = row["document_id"]
            split = {"train": "train", "valid": "dev", "test": "confirmation"}[row["set"]]
            if did not in members:
                missing.append({"id": did, "upstream_split": row["set"], "reason": "not_in_pinned_fulltext_archive"})
                continue
            raw_bytes = text_zip.read(members[did])
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as error:
                missing.append({"id": did, "upstream_split": row["set"],
                                "reason": "non_utf8_pinned_source_not_lossily_decoded",
                                "source_bytes_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                                "decode_error_byte_offset": error.start})
                continue
            text, transform = story_plain_text(raw_text)
            docs.append(make_doc(f"narrativeqa:{did}", text, "narrativeqa", split, did,
                                 upstream_split=row["set"], kind=row["kind"], story_url=row["story_url"],
                                 wiki_title=row["wiki_title"], wiki_url=row["wiki_url"],
                                 upstream_story_word_count=int(row["story_word_count"]),
                                 original_member=members[did], original_text_sha256=text_hash(raw_text), text_transform=transform,
                                 task_status="retrospective native QA source; train/dev support only; never a fresh confirmation claim"))
    question_index = Counter()
    for row in questions:
        did = row["document_id"]
        index = question_index[did]
        question_index[did] += 1
        split = {"train": "train", "valid": "dev", "test": "confirmation"}[row["set"]]
        # Upstream qaps.csv has no question ID. Preserve document ID + within-document source-row index.
        queries.append({"id": f"narrativeqa:{did}:q{index}", "upstream_id": None,
                        "upstream_document_id": did, "upstream_question_index": index,
                        "text": row["question"], "positive_ids": [f"narrativeqa:{did}"],
                        "source": "narrativeqa", "split": split, "upstream_split": row["set"],
                        "query_origin": "human question written from story summary",
                        "negative_ids": [], "excluded_ids": []})
    return docs, queries, {"upstream_documents": len(metadata), "selected_documents": len(docs),
                           "upstream_questions": len(questions), "missing_documents": missing,
                           "task_status": "Retrospective native full-story QA (historically observed through LongEmbed); train/dev natural-depth support only. Test quarantined, not a fresh confirmatory task.",
                           "license_caveat": "Release metadata/code Apache-2.0; individual books/movie scripts retain source rights. Local research only; no redistribution."}


def phase1_reference():
    """Read only natural source texts, never questions, answers or model results."""
    import pyarrow.parquet as pq
    rows, artifacts = [], []
    for split in ("train", "dev", "test"):
        path = ROOT / "data/raw" / f"qasper-{split}-v0.3.json"
        papers = json.loads(path.read_text())
        for did, paper in sorted(papers.items()):
            fields = [paper["title"], paper["abstract"]]
            for section in paper["full_text"]:
                fields.extend([section.get("section_name") or "", *section["paragraphs"]])
            text = "\n\n".join(field for field in fields if field)
            rows.append({"id": f"phase1:qasper:{did}", "text": text, "split": split, "title": paper["title"]})
        artifacts.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "fields_read": ["title", "abstract", "full_text"]})
    for domain in ("biology", "economics"):
        path = ROOT / "data/raw" / f"bright_{domain}_long_documents.parquet"
        for row in pq.read_table(path, columns=["id", "content"]).to_pylist():
            rows.append({"id": f"phase1:bright:{domain}:{row['id']}", "text": row["content"], "split": "test"})
        artifacts.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "fields_read": ["id", "content"]})
    return rows, artifacts


def content_families(docs: list[dict], reference: list[dict]):
    """Exhaustive lexical screen with safe Cauchy-Schwarz candidate pruning."""
    import numpy as np
    import marshal
    import scipy
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from scipy.sparse import csr_matrix
    from scipy.sparse import load_npz, save_npz

    parent = list(range(len(docs)))
    edges, phase1_pairs = [], []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(a)] = find(b)
    source_families = defaultdict(list)
    for i, doc in enumerate(docs):
        for key in doc.get("source_family_keys", []):
            source_families[key].append(i)
    for key, members in source_families.items():
        for i in members[1:]:
            union(i, members[0])
            edges.append({"a": docs[members[0]]["id"], "b": docs[i]["id"],
                          "reason": "upstream_source_family", "source_family_key": key})

    exact = defaultdict(list)
    for i, doc in enumerate(docs):
        exact[doc["normalized_sha256"]].append(i)
    for members in exact.values():
        for i in members[1:]:
            union(i, members[0])
            edges.append({"a": docs[members[0]]["id"], "b": docs[i]["id"], "reason": "normalized_exact"})
    ref_exact = defaultdict(list)
    for row in reference:
        ref_exact[text_hash(normalized(row["text"]))].append(row["id"])
    phase1_hits = set()
    for i, doc in enumerate(docs):
        for other in ref_exact.get(doc["normalized_sha256"], []):
            phase1_hits.add(i)
            phase1_pairs.append({"phase2_id": doc["id"], "phase1_id": other, "reason": "normalized_exact"})
    titles = defaultdict(list)
    ref_titles = defaultdict(list)
    for row in reference:
        title = normalized(row.get("title", ""))
        if title:
            ref_titles[title].append(row["id"])
    for i, doc in enumerate(docs):
        title = normalized(doc["upstream"].get("title") or doc["upstream"].get("wiki_title") or "")
        if title:
            titles[title].append(i)
            for other in ref_titles.get(title, []):
                phase1_hits.add(i)
                phase1_pairs.append({"phase2_id": doc["id"], "phase1_id": other, "reason": "normalized_title"})
    for members in titles.values():
        for i in members[1:]:
            union(i, members[0])
            edges.append({"a": docs[members[0]]["id"], "b": docs[i]["id"], "reason": "normalized_title"})
    feature_options = {"max_features": 100000, "ngram_range": (1, 2), "min_df": 2,
                       "max_df": 0.95, "dtype": "float32"}
    producer_code_sha256 = hashlib.sha256(marshal.dumps(content_families.__code__)).hexdigest()
    libraries = {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}
    feature_key = text_hash(json.dumps({"options": feature_options, "producer_code_sha256": producer_code_sha256,
                                       "libraries": libraries, "texts": [d["text_sha256"] for d in docs] +
                                                                     [text_hash(r["text"]) for r in reference]}, sort_keys=True))
    cache_dir = LOCAL / "overlap_cache" / feature_key
    feature_path, feature_metadata = cache_dir / "features.npz", cache_dir / "features.json"
    if feature_metadata.exists():
        metadata = json.loads(feature_metadata.read_text())
        if metadata["producer_code_sha256"] != producer_code_sha256 or metadata["libraries"] != libraries:
            raise ValueError("Overlap feature-cache code/library binding mismatch")
        if sha256(feature_path) != metadata["sha256"]:
            raise ValueError("Overlap feature-cache SHA256 mismatch")
        features = load_npz(feature_path)
        vocabulary_size = metadata["vocabulary_size"]
    else:
        vectorizer = TfidfVectorizer(**(feature_options | {"dtype": np.float32}))
        features = vectorizer.fit_transform([d["text"] for d in docs] + [r["text"] for r in reference])
        vocabulary_size = len(vectorizer.vocabulary_)
        cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = cache_dir / "features.partial.npz"
        save_npz(temporary, features, compressed=False)
        temporary.replace(feature_path)
        save_json(feature_metadata, {"sha256": sha256(feature_path), "feature_key": feature_key,
                                     "producer_code_sha256": producer_code_sha256, "libraries": libraries,
                                     "vocabulary_size": vocabulary_size, "shape": list(features.shape),
                                     "nonzero_values": int(features.nnz), "options": feature_options})
    n = len(docs)
    threshold = 0.90
    prefix_data, prefix_indices, prefix_indptr = [], [], [0]
    residual_norm = np.zeros(features.shape[0], dtype=np.float32)
    for i in range(features.shape[0]):
        begin, end = features.indptr[i:i + 2]
        values = features.data[begin:end]
        order = np.argsort(-values)
        squared = values[order] ** 2
        keep = min(len(order), int(np.searchsorted(np.cumsum(squared), 0.50)) + 1)
        chosen = order[:keep]
        prefix_data.append(values[chosen])
        prefix_indices.append(features.indices[begin:end][chosen])
        prefix_indptr.append(prefix_indptr[-1] + keep)
        residual_norm[i] = np.sqrt(max(0.0, float(np.sum(squared[keep:]))))
    prefix = csr_matrix((np.concatenate(prefix_data), np.concatenate(prefix_indices), prefix_indptr),
                        shape=features.shape)
    # For normalized y, x.y <= x_prefix.y + ||x_residual||. Thus this
    # pruning cannot omit a >=.90 pair (1e-5 float32 safety margin).
    graph_key = text_hash(json.dumps({
        "algorithm": "exact-family-v1-cosine-0.90", "features": feature_key,
        "documents": [[d["id"], d["split"], d.get("source_family_keys", []),
                       d["upstream"].get("title"), d["upstream"].get("wiki_title")] for d in docs],
        "references": [[r["id"], r.get("title")] for r in reference]}, sort_keys=True))
    checkpoint = cache_dir / (graph_key + ".checkpoint.json")
    first_start, exact_pair_candidates = 0, 0
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["producer_code_sha256"] != producer_code_sha256 or state["input_graph_key"] != graph_key:
            raise ValueError("Overlap graph checkpoint code/input binding mismatch")
        parent, edges, phase1_pairs = state["parent"], state["edges"], state["reference_pairs"]
        phase1_hits, first_start = set(state["reference_hits"]), state["next_start"]
        exact_pair_candidates = state["exact_pair_candidates"]
        if len(parent) != n or not 0 <= first_start <= n:
            raise ValueError("Invalid overlap graph checkpoint")
    features_transposed = features.T
    for start in range(first_start, n, 32):
        stop = min(start + 32, n)
        block = (prefix[start:stop] @ features_transposed).tocoo()
        left, right = [], []
        global_rows = start + block.row
        possible = (block.col != global_rows) & ((block.col >= n) | (block.col < global_rows))
        possible &= block.data + residual_norm[global_rows] + 1e-5 >= threshold
        for raw_i, raw_j in zip(global_rows[possible], block.col[possible]):
            i, j = int(raw_i), int(raw_j)
            if j < n and find(i) == find(j):
                continue
            left.append(i)
            right.append(j)
        exact_pair_candidates += len(left)
        for begin in range(0, len(left), 1024):
            a, b = left[begin:begin + 1024], right[begin:begin + 1024]
            scores = np.asarray(features[a].multiply(features[b]).sum(axis=1)).ravel()
            for i, j, value in zip(a, b, scores):
                if value < threshold:
                    continue
                if j < n:
                    union(i, j)
                    edges.append({"a": docs[j]["id"], "b": docs[i]["id"], "reason": "tfidf_cosine_ge_0.90", "cosine": float(value)})
                else:
                    phase1_hits.add(i)
                    phase1_pairs.append({"phase2_id": docs[i]["id"], "phase1_id": reference[j - n]["id"],
                                         "reason": "tfidf_cosine_ge_0.90", "cosine": float(value)})
        if start % 1024 == 0 or stop == n:
            save_json(checkpoint, {"parent": parent, "edges": edges, "reference_pairs": phase1_pairs,
                                  "producer_code_sha256": producer_code_sha256, "input_graph_key": graph_key,
                                  "reference_hits": sorted(phase1_hits), "next_start": stop,
                                  "exact_pair_candidates": exact_pair_candidates})
            print(json.dumps({"content_family_documents_processed": stop, "total": n}), flush=True)
    families = defaultdict(list)
    for i in range(n):
        families[find(i)].append(i)
    assignments = []
    for members in families.values():
        group = min(docs[i]["id"] for i in members)
        reserved_split = max((docs[i]["split"] for i in members), key=RANK.get)
        has_phase1 = any(i in phase1_hits for i in members)
        for i in members:
            doc = docs[i]
            doc["group"] = group
            if RANK[doc["split"]] < RANK[reserved_split]:
                doc["eligible"] = False
                doc["exclusion_reasons"].append("content_family_in_" + reserved_split)
            if has_phase1:
                doc["phase1_overlap"] = True
                if doc["split"] != "confirmation":
                    doc["eligible"] = False
                    doc["exclusion_reasons"].append("content_family_overlaps_phase1")
        if len(members) > 1:
            assignments.append({"group": group, "ids": [docs[i]["id"] for i in members], "reserved_split": reserved_split})
    return {"method": "normalized content SHA256 and nonempty source title; joint word unigram/bigram TFIDF cosine >=0.90; max_features=100000, min_df=2, max_df=0.95, float32; transitive families; confirmation>dev>train",
            "fitted_vocabulary_size": vocabulary_size, "families": assignments,
            "overlap_feature_cache": str(cache_dir.relative_to(ROOT)),
            "overlap_producer_code_sha256": producer_code_sha256, "overlap_libraries": libraries,
            "exact_tfidf_candidate_pairs": exact_pair_candidates,
            "candidate_pruning": "Retain >=0.50 squared L2 mass per row; partial_dot + residual_L2 bounds full cosine; verify candidates on full vectors; no approximate nearest-neighbor sampling.",
            "within_phase2_pairs": edges, "phase1_pairs": phase1_pairs,
            "phase1_hit_documents": len(phase1_hits),
            "limitations": ["Lexical screen is not proof of semantic independence, containment independence, shared-source independence or encoder pretraining cleanliness.",
                            "Full MLDR corpus membership is audited separately; same candidate-corpus exposure is not described as inductive."]}


def audit_mldr_corpus(docs: list[dict]) -> dict:
    selected_mldr = {d["upstream_id"]: d for d in docs if d["source"] == "mldr_en"}
    selected_hashes = defaultdict(list)
    for doc in docs:
        selected_hashes[doc["normalized_sha256"]].append(doc)
    count, seen, membership = 0, set(), []
    for row in iter_mldr("corpus"):
        count += 1
        did = row["docid"]
        if did in seen:
            raise ValueError(f"Duplicate ID in official MLDR corpus: {did}")
        seen.add(did)
        matched = selected_mldr.get(did)
        normalized_hash = text_hash(normalized(row["text"]))
        for doc in selected_hashes.get(normalized_hash, []):
            if matched is None or matched["id"] != doc["id"]:
                membership.append({"selected_id": doc["id"], "corpus_id": did, "reason": "normalized_exact"})
                doc["upstream"]["official_corpus_text_present"] = True
        if matched:
            if matched["text_sha256"] != text_hash(row["text"]):
                raise ValueError(f"MLDR corpus and passage text conflict: {did}")
            matched["upstream"]["official_corpus_text_present"] = True
            membership.append({"selected_id": matched["id"], "corpus_id": did, "reason": "same_id"})
    by_split, by_source = Counter(), Counter()
    exposed_groups = {d["group"] for d in docs if d["upstream"].get("official_corpus_text_present", False)}
    for doc in docs:
        present = doc["upstream"].setdefault("official_corpus_text_present", False)
        if present:
            by_split[doc["split"]] += 1
            by_source[doc["source"]] += 1
        doc["strict_inductive_eligible"] = doc["eligible"] and doc["group"] not in exposed_groups
        doc["upstream"]["official_corpus_family_present"] = doc["group"] in exposed_groups
    return {"official_corpus_documents": count, "selected_memberships": membership,
            "selected_membership_counts_by_split": dict(by_split),
            "selected_membership_counts_by_source": dict(by_source),
            "family_exposed_groups": len(exposed_groups),
            "warning": "Default train/dev files are corpus-shared: held-out positive/source families are quarantined, but training texts may remain official-final-corpus distractors. This is not wholly unseen-corpus induction. Separate strict_inductive files exclude every selected text present in the full official test corpus, including unsupervised exposure."}


def finalize_queries(docs: list[dict], queries: list[dict]):
    by_id = {d["id"]: d for d in docs}
    if len(by_id) != len(docs):
        raise ValueError("Duplicate canonical document IDs")
    query_ids = set()
    for query in queries:
        if query["id"] in query_ids:
            raise ValueError(f"Duplicate query ID: {query['id']}")
        query_ids.add(query["id"])
        query["eligible"] = True
        query["exclusion_reasons"] = []
        for positive in query["positive_ids"]:
            doc = by_id.get(positive)
            if doc is None:
                query["eligible"] = False
                query["exclusion_reasons"].append("positive_not_in_pinned_document_population")
            elif not doc["eligible"] or doc["split"] != query["split"]:
                query["eligible"] = False
                query["exclusion_reasons"].append("positive_document_quarantined_or_split_mismatch")
        query["strict_inductive_eligible"] = query["eligible"] and all(
            by_id[did].get("strict_inductive_eligible", True) for did in query["positive_ids"])
        query["positive_groups"] = sorted({by_id[did]["group"] for did in query["positive_ids"] if did in by_id})
        query["selected_negative_ids"] = [did for did in query["negative_ids"]
                                           if did in by_id and by_id[did]["eligible"]
                                           and by_id[did]["split"] == query["split"]
                                           and did not in query["positive_ids"]
                                           and did not in query["excluded_ids"]
                                           and by_id[did]["group"] not in query["positive_groups"]]
        query["negative_family_exclusions"] = [did for did in query["negative_ids"]
                                               if did in by_id and by_id[did]["group"] in query["positive_groups"]]
        # Preserve every upstream positive. A query is not silently narrowed when one
        # positive is quarantined. Canonical docs repeat queries only on positives.
        for positive in query["positive_ids"]:
            if positive in by_id:
                by_id[positive]["queries"].append(query)


def prepare(max_mldr_docs: int = 24000) -> dict:
    start = time.perf_counter()
    run_code_sha256 = sha256(Path(__file__))
    if (LOCAL / "prepared" / "manifest.json").exists():
        raise FileExistsError("Prepared population is immutable; do not overwrite an already prepared population")
    downloads_path = LOCAL / "downloads.json"
    if not downloads_path.exists():
        download()
    datasets = {}
    docs, queries, datasets["mldr_en"] = read_mldr(max_mldr_docs)
    for name, training in (("fiqa", True), ("scifact", False)):
        more_docs, more_queries, datasets[name] = read_beir(name, training)
        docs.extend(more_docs)
        queries.extend(more_queries)
    more_docs, more_queries, datasets["narrativeqa"] = read_narrativeqa()
    docs.extend(more_docs)
    queries.extend(more_queries)
    print(json.dumps({"selected_documents": len(docs), "queries_before_quarantine": len(queries)}), flush=True)
    references, reference_artifacts = phase1_reference()
    reference_count = len(references)
    overlap = content_families(docs, references)
    del references
    mldr_corpus = audit_mldr_corpus(docs)
    finalize_queries(docs, queries)
    output_dir = LOCAL / "prepared"
    artifacts = []
    strict_ids = {d["id"] for d in docs if d["eligible"] and d.get("strict_inductive_eligible", True)}
    for split in ("train", "dev"):
        strict_queries = [q | {"selected_negative_ids": [did for did in q["selected_negative_ids"] if did in strict_ids]}
                          for q in queries if q["split"] == split and q["strict_inductive_eligible"]]
        strict_query_by_id = {q["id"]: q for q in strict_queries}
        strict_docs = (d | {"queries": [strict_query_by_id[q["id"]] for q in d["queries"] if q["id"] in strict_query_by_id]}
                       for d in docs if d["split"] == split and d["id"] in strict_ids)
        artifacts.append(write_jsonl(output_dir / f"strict_inductive.{split}.documents.jsonl", strict_docs))
        artifacts.append(write_jsonl(output_dir / f"strict_inductive.{split}.queries.jsonl", strict_queries))
    for split in ("train", "dev", "confirmation"):
        final_sources = {"mldr_en", "scifact"} if split == "confirmation" else {d["source"] for d in docs}
        artifacts.append(write_jsonl(output_dir / f"{split}.documents.jsonl", (d for d in docs if d["split"] == split and d["eligible"] and d["source"] in final_sources)))
        artifacts.append(write_jsonl(output_dir / f"{split}.queries.jsonl", (q for q in queries if q["split"] == split and q["eligible"] and q["source"] in final_sources)))
    artifacts.append(write_jsonl(output_dir / "retrospective.narrativeqa.test.documents.jsonl",
                                 (d for d in docs if d["split"] == "confirmation" and d["source"] == "narrativeqa" and d["eligible"])))
    artifacts.append(write_jsonl(output_dir / "retrospective.narrativeqa.test.queries.jsonl",
                                 (q for q in queries if q["split"] == "confirmation" and q["source"] == "narrativeqa" and q["eligible"])))
    artifacts.append(write_jsonl(output_dir / "excluded.documents.jsonl", (d for d in docs if not d["eligible"])))
    artifacts.append(write_jsonl(output_dir / "excluded.queries.jsonl", (q for q in queries if not q["eligible"])))
    document_manifest = [{k: v for k, v in d.items() if k not in ("text", "queries")} |
                         {"query_ids": [q["id"] for q in d["queries"]]} for d in docs]
    artifacts.append(write_jsonl(output_dir / "documents.manifest.jsonl", document_manifest))
    save_json(output_dir / "overlap.json", overlap | {"phase1_sources": reference_artifacts, "phase1_documents": reference_count})
    save_json(output_dir / "mldr_corpus_membership.json", mldr_corpus)
    by_source_split = {}
    for source in sorted({d["source"] for d in docs}):
        by_source_split[source] = {}
        for split in ("train", "dev", "confirmation"):
            population = [d for d in docs if d["source"] == source and d["split"] == split]
            eligible = [d for d in population if d["eligible"]]
            by_source_split[source][split] = {"documents": len(population), "eligible_documents": len(eligible),
                                             "eligible_queries": sum(q["source"] == source and q["split"] == split and q["eligible"] for q in queries),
                                             "characters": sum(d["characters"] for d in eligible),
                                             "whitespace_words": sum(d["whitespace_words"] for d in eligible),
                                             "max_whitespace_words": max((d["whitespace_words"] for d in eligible), default=0),
                                             "words_ge_32640": sum(d["whitespace_words"] >= 32640 for d in eligible),
                                             "words_ge_65280": sum(d["whitespace_words"] >= 65280 for d in eligible)}
    manifest = {"schema_version": SCHEMA_VERSION, "datasets": datasets,
                "artifacts": artifacts, "by_source_split": by_source_split,
                "unique_document_ids": len(docs), "unique_normalized_texts": len({d["normalized_sha256"] for d in docs}),
                "eligible_documents": sum(d["eligible"] for d in docs), "query_records": len(queries),
                "eligible_queries": sum(q["eligible"] for q in queries),
                "exclusion_reasons": dict(Counter(reason for d in docs for reason in d["exclusion_reasons"])),
                "mldr_selected_documents_limit": max_mldr_docs,
                "downloads_sha256": sha256(downloads_path), "acquisition_code_sha256": run_code_sha256,
                "elapsed_seconds": time.perf_counter() - start,
                "model_tokenization_performed": False, "comparative_scoring_performed": False,
                "length_warning": "Whitespace-word counts are audit metadata, NOT encoder tokens or leaf counts. Tokenize all texts later without truncation; 510 ordinary tokens/leaf must be bound by the encoder manifest.",
                "confirmation_policy": "Held-out positive/source families are excluded from all fitting, including unsupervised. Corpus-shared train files may expose final distractor texts; strict_inductive train files exclude exact final-corpus exposure. Confirmation queries are integrity-only; no comparative scoring or selection.",
                "official_corpus_warning": mldr_corpus["warning"],
                "confirmation_source_allowlist": ["mldr_en", "scifact"],
                "retrospective_sources": ["narrativeqa"],
                "variants": {"train_and_dev_files": "corpus-shared supervised variant, not wholly unseen-corpus induction",
                             "strict_inductive_files": "All selected MLDR official final-corpus texts excluded; other complete final source populations reserved by split. Lexical near-overlap screen remains an imperfect independence guarantee.",
                             "strict_inductive_counts": {s: {"documents": sum(d["split"] == s and d["id"] in strict_ids for d in docs),
                                                             "queries": sum(q["split"] == s and q["strict_inductive_eligible"] for q in queries)}
                                                        for s in ("train", "dev")}},
                "encoding_contract": {"document_fields": ["id", "group", "text", "source", "split", "queries"],
                                      "query_fields": ["id", "text", "positive_ids"],
                                      "do_not_encode_fields": ["queries", "upstream", "positive_ids", "negative_ids", "excluded_ids"],
                                      "ordinary_tokenization": "All document text only, no truncation; query text independently; pinned tokenizer/revision. Record exact total tokens and leaf_count, preserve original full text.",
                                      "split_first": "Use only eligible split-specific prepared files. Never create derived examples before group assignment. Confirmation is reserved; excluded files are audit-only.",
                                      "single_document": "One source article/story/abstract/answer per document. Never concatenate independent documents to manufacture natural length."}}
    save_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def download_ecthr() -> dict:
    repo, revision = "RashidHaddad/ECTHR-PCR", "8062cc93b20c50cd3fa17e6dd7cf2e81baa187e7"
    manifest_path = LOCAL / "legal_download.json"
    if manifest_path.exists():
        result = json.loads(manifest_path.read_text())
        if result.get("notices") and result.get("license_status"):
            return result
    else:
        url = f"https://huggingface.co/api/datasets/{repo}/tree/{revision}"
        tree = get_json(url)
        save_json(LOCAL / "metadata" / "RashidHaddad--ECTHR-PCR--tree.json", tree)
        item = next(row for row in tree if row["path"] == "echr_pcr_dataset.csv")
        result = {"artifacts": [download_one({
            "repo": repo, "revision": revision, "filename": item["path"], "bytes": item["size"],
            "git_blob": item["oid"], "expected_sha256": item["lfs"]["oid"],
            "url": f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{item['path']}",
            "metadata_url": url})]}
    notices = []
    for filename, url in {
        "README.md": f"https://huggingface.co/datasets/{repo}/raw/{revision}/README.md",
        "copyright_and_disclaimer.html": "https://www.echr.coe.int/en/copyright-and-disclaimer",
        "primary_paper.pdf": "https://aclanthology.org/2024.lrec-main.486.pdf",
    }.items():
        path = raw_path(repo, filename)
        if not path.exists():
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        notices.append({"url": url, "path": str(path.relative_to(ROOT)),
                        "sha256": sha256(path), "bytes": path.stat().st_size})
    result["notices"] = notices
    result["license_status"] = (
        "Derived dataset has no stated license. Court source text may be reproduced free of charge "
        "for private use with acknowledgement © ECHR-CEDH. Applicability to this scoped private "
        "research is an inference, not a blanket open license. No redistribution, commercial use, "
        "publication, contact or payment authorized.")
    save_json(manifest_path, result)
    return result


def iter_ecthr_records():
    import ast
    from datetime import date as calendar_date
    csv.field_size_limit(16 * 1024 * 1024)
    seen = set()
    with raw_path("RashidHaddad/ECTHR-PCR", "echr_pcr_dataset.csv").open() as handle:
        for row in csv.DictReader(handle):
            did, upstream_date = row["appno"], row["date"]
            date = calendar_date.fromisoformat(upstream_date[:10]).isoformat()
            if did in seen or not re.fullmatch(r"\d+/\d{2}[A-Z]*", did):
                raise ValueError(f"Duplicate/unrecognized application ID: {did}")
            seen.add(did)
            facts, law, citations = (ast.literal_eval(row[key]) for key in ("facts", "law", "citations"))
            if not all(isinstance(value, list) and all(isinstance(s, str) for s in value)
                       for value in (facts, law, citations)):
                raise ValueError(f"Unexpected native sentence/citation schema: {did}")
            yield {"id": did, "date": date, "upstream_date": upstream_date,
                   "facts": "\n\n".join(facts), "law": "\n\n".join(law), "citations": citations,
                   "period": "train" if date[:4] <= "2014" else "dev" if date[:4] <= "2017" else "confirmation"}


def prepare_ecthr() -> dict:
    """Prepare native chronological PCR without mutating the initial population."""
    start = time.perf_counter()
    run_code_sha256 = sha256(Path(__file__))
    output_dir = LOCAL / "ecthr_prepared"
    if (output_dir / "manifest.json").exists():
        raise FileExistsError("Prepared ECtHR population is immutable")
    initial_manifest = LOCAL / "prepared" / "manifest.json"
    if not initial_manifest.exists():
        raise RuntimeError("Prepare the initial cross-source reference population first")
    acquisition = download_ecthr()
    native_manifest = publish_native("ecthr_pcr")
    native_manifest_path = LOCAL / "native" / "ecthr_pcr_v2" / "manifest.json"
    for item in acquisition["artifacts"]:
        if sha256(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Pinned legal fitting input changed: {item['path']}")
    docs, records = [], {}
    for row in iter_ecthr_records():
        did, date, facts_text, law_text, citations = (row[key] for key in ("id", "date", "facts", "law", "citations"))
        split, base_application = row["period"], re.sub(r"[A-Z]+$", "", did)
        doc = make_doc("ecthr:" + did, facts_text + "\n\n" + law_text, "ecthr_pcr", split, did,
                       date=date, base_application=base_application, facts_sha256=text_hash(facts_text),
                       law_sha256=text_hash(law_text), facts_characters=len(facts_text),
                       law_characters=len(law_text), attribution="© ECHR-CEDH")
        doc["date"] = date
        doc["upstream_date"] = row["upstream_date"]
        doc["source_family_keys"] = ["ecthr:application:" + base_application,
                                    "ecthr:dated_facts:" + date + ":" + text_hash(normalized(facts_text))]
        docs.append(doc)
        records[did] = {"doc": doc, "facts": facts_text, "citations": citations, "date": date,
                        "upstream_date": row["upstream_date"]}
    if len(docs) != 15729:
        raise ValueError(f"Unexpected pinned corpus size: {len(docs)}")
    references, phase1_artifacts = phase1_reference()
    reference_splits = {row["id"]: row["split"] for row in references}
    reference_groups = {row["id"]: row["id"] for row in references}
    initial_artifacts = []
    for filename in ("train.documents.jsonl", "dev.documents.jsonl", "confirmation.documents.jsonl",
                     "excluded.documents.jsonl", "retrospective.narrativeqa.test.documents.jsonl"):
        path = LOCAL / "prepared" / filename
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                reference_splits[row["id"]] = row["split"]
                reference_groups[row["id"]] = row["group"]
                references.append({"id": row["id"], "text": row["text"], "split": row["split"],
                                   "title": row["upstream"].get("title", "")})
        initial_artifacts.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
    overlap = content_families(docs, references)
    del references
    by_id = {doc["id"]: doc for doc in docs}
    queries, temporal_anomalies = [], []
    for did, record in records.items():
        if not record["citations"]:
            continue
        positives = ["ecthr:" + citation for citation in record["citations"]]
        invalid = [pid for pid in positives if pid not in by_id or by_id[pid]["upstream"]["date"] >= record["date"]]
        temporal_anomalies.extend({"query_id": "ecthr:" + did, "positive_id": pid} for pid in invalid)
        queries.append({"id": "ecthr:q:" + did, "upstream_id": did,
                        "source_document_id": "ecthr:" + did, "text": record["facts"],
                        "text_sha256": text_hash(record["facts"]), "source": "ecthr_pcr",
                        "split": record["doc"]["split"], "date": record["date"],
                        "upstream_date": record["upstream_date"],
                        "group": record["doc"]["group"], "positive_ids": positives,
                        "upstream_positive_ids": record["citations"],
                        "negative_ids": [], "selected_negative_ids": [], "excluded_ids": ["ecthr:" + did],
                        "temporal_invalid_positive_ids": invalid,
                        "candidate_filter": {"field": "date", "operator": "lt", "value": record["date"]},
                        "query_origin": "Native facts ONLY; law and citations are never encoder text"})
    dev_gold, final_gold, final_source = set(), set(), set()
    for query in queries:
        if query["split"] in ("dev", "confirmation"):
            target = final_gold if query["split"] == "confirmation" else dev_gold
            target.update(by_id[pid]["group"] for pid in query["positive_ids"] if pid in by_id)
        if query["split"] == "confirmation":
            final_source.add(query["group"])
    cross_final_groups = {reference_groups[pair["phase1_id"]] for pair in overlap["phase1_pairs"]
                          if by_id[pair["phase2_id"]]["group"] in final_source}
    cross_source_quarantine = {
        "reserved_initial_train_ids": sorted(did for did, split in reference_splits.items()
                                             if split == "train" and not did.startswith("phase1:")
                                             and reference_groups[did] in cross_final_groups),
        "phase1_training_ids_overlapping_final_source": sorted(did for did, split in reference_splits.items()
                                                              if split == "train" and did.startswith("phase1:")
                                                              and reference_groups[did] in cross_final_groups),
        "contract": "Remove listed initial training families from every legal-confirmatory fitting run, including unsupervised. Prior Phase1 overlap is immutable and must be disclosed, not silently called fresh."}
    source_fit_flags = {doc["id"]: doc["eligible"] for doc in docs}
    fit_ids = {"native_temporal": set(), "gold_quarantined": set()}
    for doc in docs:
        native_reasons = list(doc["exclusion_reasons"])
        if doc["group"] in final_source:
            native_reasons.append("native_confirmation_query_source_family_reserved")
        gold_reasons = list(native_reasons)
        for groups, reason in ((dev_gold, "native_dev_gold_family_reserved"),
                               (final_gold, "native_confirmation_gold_family_reserved")):
            if doc["group"] in groups:
                gold_reasons.append(reason)
        doc["variant_fit_exclusion_reasons"] = {"native_temporal": sorted(set(native_reasons)),
                                               "gold_quarantined": sorted(set(gold_reasons))}
        for variant, reasons in (("native_temporal", native_reasons), ("gold_quarantined", gold_reasons)):
            if doc["split"] == "train" and source_fit_flags[doc["id"]] and not reasons:
                fit_ids[variant].add(doc["id"])
        doc["variant_training_eligible"] = {variant: doc["id"] in ids for variant, ids in fit_ids.items()}
        doc["strict_inductive_eligible"] = False
        doc["eligible"], doc["exclusion_reasons"], doc["queries"] = True, [], []
    for query in queries:
        query["variant_eligibility"], query["variant_exclusion_reasons"] = {}, {}
        for variant, training_ids in fit_ids.items():
            reasons = []
            if query["temporal_invalid_positive_ids"]:
                reasons.append("upstream_positive_outside_strict_temporal_pool")
            if query["split"] == "train":
                if query["source_document_id"] not in training_ids:
                    reasons.append("query_source_family_not_fit_eligible")
                if any(pid not in training_ids for pid in query["positive_ids"]):
                    reasons.append("positive_source_family_reserved_no_silent_label_narrowing")
            elif query["split"] == "dev" and query["group"] in final_source:
                reasons.append("query_source_family_in_confirmation")
            query["variant_eligibility"][variant] = not reasons
            query["variant_exclusion_reasons"][variant] = reasons
        query["eligible"] = query["variant_eligibility"]["native_temporal"]
        query["exclusion_reasons"] = query["variant_exclusion_reasons"]["native_temporal"]
        query["strict_inductive_eligible"] = False
        if query["eligible"] and query["split"] == "train":
            for pid in query["positive_ids"]:
                by_id[pid]["queries"].append(query)
    artifacts = [write_jsonl(output_dir / "corpus.documents.jsonl",
                             (d | {"queries": [], "role": "audited_native_candidate_metadata",
                                   "fit_admission": False} for d in docs))]
    for variant, training_ids in fit_ids.items():
        selected_queries = [q | {"eligible": True, "exclusion_reasons": [], "training_variant": variant,
                                 "role": "approved_fitting_query", "fit_admission": True}
                            for q in queries if q["split"] == "train" and q["variant_eligibility"][variant]]
        selected_ids = {q["id"] for q in selected_queries}
        selected_documents = (d | {"training_variant": variant, "role": "approved_fitting_document",
                                   "fit_admission": True,
                                   "queries": [q for q in d["queries"] if q["id"] in selected_ids]}
                              for d in docs if d["id"] in training_ids)
        artifacts.append(write_jsonl(output_dir / f"{variant}.train.documents.jsonl", selected_documents))
        artifacts.append(write_jsonl(output_dir / f"{variant}.train.queries.jsonl", selected_queries))
        artifacts.append(write_jsonl(output_dir / f"excluded.{variant}.queries.jsonl",
                                     (q for q in queries if not q["variant_eligibility"][variant])))
    for split in ("dev", "confirmation"):
        artifacts.append(write_jsonl(output_dir / f"{split}.queries.jsonl",
                                     (q for q in queries if q["split"] == split and q["eligible"])))
    artifacts.append(write_jsonl(output_dir / "strict_inductive.train.documents.jsonl", ()))
    artifacts.append(write_jsonl(output_dir / "strict_inductive.train.queries.jsonl", ()))
    artifacts.append(write_jsonl(output_dir / "documents.manifest.jsonl",
                                 ({k: v for k, v in d.items() if k not in ("text", "queries")} for d in docs)))
    save_json(output_dir / "overlap.json", overlap | {"phase1_sources": phase1_artifacts, "initial_sources": initial_artifacts})
    by_period = {}
    for split in ("train", "dev", "confirmation"):
        selected = [d for d in docs if d["split"] == split]
        by_period[split] = {"corpus_documents": len(selected),
                            "official_queries": sum(q["split"] == split for q in queries),
                            "retained_queries": sum(q["split"] == split and q["eligible"] for q in queries),
                            "fit_eligible_documents_by_variant": {v: sum(d["id"] in ids for d in selected) for v, ids in fit_ids.items()},
                            "whitespace_words": sum(d["whitespace_words"] for d in selected),
                            "max_whitespace_words": max(d["whitespace_words"] for d in selected),
                            "words_ge_32640": sum(d["whitespace_words"] >= 32640 for d in selected),
                            "words_ge_65280": sum(d["whitespace_words"] >= 65280 for d in selected)}
    final_gold_ids = {pid for q in queries if q["split"] == "confirmation" for pid in q["positive_ids"]}
    final_max_date = max(q["date"] for q in queries if q["split"] == "confirmation")
    final_candidate_ids = {d["id"] for d in docs if d["date"] < final_max_date}
    variants = {variant: {"documents": len(ids),
                          "queries": sum(q["split"] == "train" and q["variant_eligibility"][variant] for q in queries),
                          "documents_path": str((output_dir / f"{variant}.train.documents.jsonl").relative_to(ROOT)),
                          "queries_path": str((output_dir / f"{variant}.train.queries.jsonl").relative_to(ROOT)),
                          "final_candidate_document_intersection": len(ids & final_candidate_ids),
                          "final_gold_document_intersection": len(ids & final_gold_ids),
                          "final_query_source_family_intersection": sum(by_id[did]["group"] in final_source for did in ids)}
                for variant, ids in fit_ids.items()}
    manifest = {"schema_version": SCHEMA_VERSION, "dataset": "ECtHR-PCR", "source": "ecthr_pcr",
                "download_manifest_sha256": sha256(LOCAL / "legal_download.json"),
                "initial_manifest_sha256": sha256(initial_manifest), "acquisition_code_sha256": run_code_sha256,
                "native_scoring_manifest": str(native_manifest_path.relative_to(ROOT)),
                "native_scoring_manifest_sha256": sha256(native_manifest_path),
                "native_official_query_counts": native_manifest["official_query_counts"],
                "corpus_documents": len(docs), "by_period": by_period, "artifacts": artifacts,
                "cross_source_final_source_quarantine": cross_source_quarantine,
                "temporal_anomalies": temporal_anomalies, "attribution": "© ECHR-CEDH",
                "license_status": acquisition["license_status"],
                "privacy": "Public judgments include real names and sensitive facts. Private local research only; do not redistribute.",
                "query_contract": "Facts ONLY; no law, citations, date or application ID in encoder text. Original positive IDs unchanged.",
                "document_contract": "All 15,729 native candidates retained; one judgment facts + law per text.",
                "candidate_contract": "For EACH query require document.date < query.date before loss/ranking/top-k. All earlier cases are candidates, including those without outgoing citations. Never rank future/same-day cases or self.",
                "negative_contract": "Uncited candidates are unjudged, not proven irrelevant. Sampling must obey date and training-eligible-ID filters.",
                "source_family_contract": "Union base application IDs after stripping trailing A/B/etc version letters; union same-date identical facts, normalized exact text and lexical near families. Native-temporal fitting quarantines final query-SOURCE families, not earlier cases merely because final cases cite them. Gold-quarantined sensitivity also reserves dev/final positive families. Original citations are never narrowed.",
                "gold_quarantine": {"dev_gold_families": len(dev_gold), "confirmation_gold_families": len(final_gold),
                                    "confirmation_query_source_families": len(final_source)},
                "primary_training_variant": "native_temporal", "training_variants": variants,
                "variant_contract": "Explicit native_temporal primary permits earlier prior cases as trained candidates/positives even when cited as final gold, but never fits final query-source application families. gold_quarantined is the separately named stricter sensitivity. Neither is wholly unseen-corpus induction. strict_inductive excludes all final candidates, leaving zero chronological train/dev fitting data.",
                "strict_inductive_counts": {"train_documents": 0, "train_queries": 0, "dev_documents": 0, "dev_queries": 0},
                "confirmation_policy": "Official 2018–2022 query cases/labels remain unseen for fitting or model comparisons. No final query-SOURCE application family enters fitting, including unsupervised. Earlier prior-case candidate/gold reuse is explicit in native_temporal and measured in exposure intersections.",
                "model_tokenization_performed": False, "comparative_scoring_performed": False,
                "length_warning": "Whitespace words are not encoder tokens or leaf counts. Full pinned-tokenizer audit belongs to the parent stage; no truncation or synthetic concatenation.",
                "elapsed_seconds": time.perf_counter() - start}
    save_json(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def publish_native(source: str) -> dict:
    """Publish complete scoring-only native inputs independently of fitting audits."""
    start = time.perf_counter()
    namespace = "ecthr_pcr_v2" if source == "ecthr_pcr" else source
    output_dir = LOCAL / "native" / namespace
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    repo = {"mldr_en": "Shitao/MLDR", "scifact": "BeIR/scifact",
            "ecthr_pcr": "RashidHaddad/ECTHR-PCR"}[source]
    if source == "ecthr_pcr":
        legal_acquisition = download_ecthr()
        files = legal_acquisition["artifacts"]
    else:
        downloads = json.loads((LOCAL / "downloads.json").read_text())
        files = [item for item in downloads["artifacts"] if item["repo"] in (repo, repo + "-qrels")]
    revision = next(item["revision"] for item in files if item["repo"] == repo)
    for item in files:
        if sha256(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Pinned native input changed: {item['path']}")
    native_text_hashes, native_dates, native_legal_queries = {}, {}, []

    def corpus():
        rows = iter_mldr("corpus") if source == "mldr_en" else (
            iter_ecthr_records() if source == "ecthr_pcr" else parquet_rows(repo, "corpus"))
        for row in rows:
            upstream_id = row["docid"] if source == "mldr_en" else row["id"] if source == "ecthr_pcr" else row["_id"]
            identifier = {"mldr_en": "mldr:", "scifact": "scifact:", "ecthr_pcr": "ecthr:"}[source] + upstream_id
            if identifier in native_text_hashes:
                raise ValueError(f"Duplicate official native document ID: {identifier}")
            text = row["text"] if source == "mldr_en" else (
                row["facts"] + "\n\n" + row["law"] if source == "ecthr_pcr"
                else "\n\n".join(x for x in (row["title"], row["text"]) if x))
            digest = text_hash(text)
            native_text_hashes[identifier] = digest
            document = {"id": identifier, "upstream_id": upstream_id, "group": identifier,
                        "group_status": "upstream_identity_only_not_a_fitting_content_family",
                        "text": text, "text_sha256": digest, "source": source,
                        "split": "confirmation", "queries": [], "role": "native_candidate_only",
                        "fit_admission": False, "eligible_for_native_candidates": True,
                        "upstream": {"dataset": repo, "revision": revision, "split": "corpus"}}
            if source == "scifact":
                document["upstream_fields"] = {"title": row["title"], "text": row["text"]}
                document["text_assembly"] = "nonempty title + two newlines + body from one native abstract"
            elif source == "ecthr_pcr":
                document["date"] = row["date"]
                document["upstream_date"] = row["upstream_date"]
                document["attribution"] = "© ECHR-CEDH"
                document["upstream"]["period_split"] = row["period"]
                document["text_assembly"] = "native facts + two newlines + native law of one judgment"
                native_dates[identifier] = row["date"]
                if row["citations"]:
                    native_legal_queries.append({"id": upstream_id, "date": row["date"],
                                                 "upstream_date": row["upstream_date"],
                                                 "facts": row["facts"], "citations": row["citations"],
                                                 "period": row["period"]})
            yield document

    artifacts = [write_jsonl(output_dir / "corpus.documents.jsonl", corpus())]
    expected = {"mldr_en": 200000, "scifact": 5183, "ecthr_pcr": 15729}[source]
    if artifacts[0]["rows"] != expected:
        raise ValueError(f"Incomplete official native {source} corpus: {artifacts[0]['rows']}")
    missing, conflicts, query_counts, temporal_anomalies = set(), [], {}, []
    cross_split_query_ids, seen_query_ids = [], set()
    if source == "mldr_en":
        for upstream_split, split in (("dev", "dev"), ("test", "confirmation")):
            queries = []
            for row in iter_mldr(upstream_split):
                positives = ["mldr:" + passage["docid"] for passage in row["positive_passages"]]
                missing.update(pid for pid in positives if pid not in native_text_hashes)
                for passage, identifier in zip(row["positive_passages"], positives):
                    if identifier in native_text_hashes and text_hash(passage["text"]) != native_text_hashes[identifier]:
                        conflicts.append({"query_id": row["query_id"], "document_id": identifier})
                identifier = "mldr:" + row["query_id"]
                if identifier in seen_query_ids:
                    cross_split_query_ids.append(identifier)
                seen_query_ids.add(identifier)
                queries.append({"id": identifier, "upstream_id": row["query_id"], "text": row["query"],
                                "text_sha256": text_hash(row["query"]), "positive_ids": positives,
                                "positive_grades": {pid: 1 for pid in positives},
                                "negative_ids": ["mldr:" + p["docid"] for p in row["negative_passages"]],
                                "excluded_ids": [], "source": source, "split": split,
                                "role": "native_official_query_only", "fit_admission": False,
                                "audit_status": "complete_official_qrels_not_fit_eligibility_filtered",
                                "query_origin": "GPT-3.5 generated from native Wikipedia article paragraphs",
                                "upstream_split": upstream_split,
                                "upstream": {"dataset": repo, "revision": REVISIONS[repo], "split": upstream_split}})
            artifacts.append(write_jsonl(output_dir / f"{split}.queries.jsonl", queries))
            query_counts[split] = len(queries)
    elif source == "scifact":
        all_queries = {row["_id"]: row for row in parquet_rows(repo, "queries")}
        qrels = defaultdict(dict)
        with raw_path(repo + "-qrels", "test.tsv").open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                qrels[row["query-id"]]["scifact:" + row["corpus-id"]] = float(row["score"])
        queries = []
        for qid, grades in sorted(qrels.items()):
            positives = [pid for pid, grade in grades.items() if grade > 0]
            missing.update(pid for pid in grades if pid not in native_text_hashes)
            queries.append({"id": "scifact:" + qid, "upstream_id": qid, "text": all_queries[qid]["text"],
                            "text_sha256": text_hash(all_queries[qid]["text"]), "positive_ids": positives,
                            "positive_grades": {pid: grade for pid, grade in grades.items() if grade > 0},
                            "judged_relevance": grades, "negative_ids": [], "excluded_ids": [],
                            "source": source, "split": "confirmation", "role": "native_official_query_only",
                            "fit_admission": False, "query_origin": "human scientific claim",
                            "audit_status": "complete_official_qrels_not_fit_eligibility_filtered",
                            "upstream_split": "test", "upstream": {"dataset": repo, "revision": REVISIONS[repo],
                                                                 "qrels_revision": REVISIONS[repo + "-qrels"], "split": "test"}})
        artifacts.append(write_jsonl(output_dir / "confirmation.queries.jsonl", queries))
        query_counts["confirmation"] = len(queries)
    else:
        for split in ("dev", "confirmation"):
            queries = []
            for row in native_legal_queries:
                if row["period"] != split:
                    continue
                source_id = "ecthr:" + row["id"]
                positives = ["ecthr:" + did for did in row["citations"]]
                missing.update(pid for pid in positives if pid not in native_text_hashes)
                invalid = [pid for pid in positives if pid in native_dates and native_dates[pid] >= row["date"]]
                temporal_anomalies.extend({"query_id": source_id, "positive_id": pid} for pid in invalid)
                queries.append({"id": "ecthr:q:" + row["id"], "upstream_id": row["id"],
                                "source_document_id": source_id, "date": row["date"],
                                "upstream_date": row["upstream_date"],
                                "text": row["facts"], "text_sha256": text_hash(row["facts"]),
                                "positive_ids": positives, "positive_grades": {pid: 1 for pid in positives},
                                "upstream_positive_ids": row["citations"], "negative_ids": [],
                                "excluded_ids": [source_id], "source": source, "split": split,
                                "role": "native_official_query_only", "fit_admission": False,
                                "query_origin": "native judgment facts ONLY; citation-based prior-case retrieval",
                                "audit_status": "complete_official_qrels_not_fit_eligibility_filtered",
                                "candidate_filter": {"field": "date", "operator": "lt", "value": row["date"]},
                                "upstream_split": split,
                                "upstream": {"dataset": repo, "revision": revision,
                                             "period_rule": "primary-paper chronological publication-year split"}})
            artifacts.append(write_jsonl(output_dir / f"{split}.queries.jsonl", queries))
            query_counts[split] = len(queries)
    manifest = {"schema_version": SCHEMA_VERSION, "source": source, "dataset": repo,
                "revision": revision, "role": "complete_native_scoring_only",
                "task_role": "secondary_short_confirmation" if source == "scifact" else "primary_fresh_confirmation",
                "fit_admission": False, "audit_filtered": False,
                "candidate_corpus_documents": artifacts[0]["rows"], "official_query_counts": query_counts,
                "artifacts": artifacts, "pinned_raw_inputs": files,
                "missing_native_positive_ids": sorted(missing), "embedded_positive_text_conflicts": conflicts,
                "cross_split_query_id_overlap": cross_split_query_ids,
                "nonprior_native_positive_dates": temporal_anomalies,
                "ready_for_native_scoring": not missing and not conflicts and not cross_split_query_ids and not temporal_anomalies,
                "comparative_scoring_performed": False, "model_execution_performed": False,
                "encoding_contract": "Frozen query-independent document features may be encoded from this exact complete corpus. Do not admit any record to fitting/mining by its generic split label; fit admission is FALSE. Query tables retain ALL official qrels regardless of separate fitting-audit convenience exports.",
                "id_contract": "Canonical namespace prefixes preserve exact upstream IDs in upstream_id; every document and qrel retained. No corpus eligibility filtering, truncation or synthetic concatenation.",
                "acquisition_code_sha256": sha256(Path(__file__)), "elapsed_seconds": time.perf_counter() - start}
    if source == "ecthr_pcr":
        manifest["attribution"] = "© ECHR-CEDH"
        manifest["native_format_version"] = 2
        manifest["data_namespace"] = namespace
        manifest["date_format"] = "YYYY-MM-DD"
        manifest["upstream_date_field"] = "upstream_date preserves the exact released timestamp"
        manifest["license_status"] = legal_acquisition["license_status"]
        manifest["candidate_contract"] = "All 15,729 cases retained; require candidate.date < query.date and exclude self before every loss/ranking/top-k. Native query text is facts ONLY, document text facts+law. No fitting admission from this scoring-only export."
        identity = hashlib.sha256()
        for identifier, digest in native_text_hashes.items():
            identity.update((json.dumps([identifier, digest], ensure_ascii=False,
                                        separators=(",", ":")) + "\n").encode("utf-8"))
        manifest["source_ordered_text_identity_sha256"] = identity.hexdigest()
        manifest["text_identity_method"] = "SHA256 of source-ordered UTF8 JSON [id,SHA256(exact text)] lines, compact separators, trailing newline per row"
        predecessor_path = LOCAL / "native" / "ecthr_pcr" / "manifest.json"
        if predecessor_path.exists():
            from itertools import zip_longest
            predecessor = json.loads(predecessor_path.read_text())
            derived_by_name = {Path(item["path"]).name: item for item in artifacts}
            proofs = []
            for previous in predecessor["artifacts"]:
                name = Path(previous["path"]).name
                derived = derived_by_name[name]
                previous_path, derived_path = ROOT / previous["path"], ROOT / derived["path"]
                if sha256(previous_path) != previous["sha256"]:
                    raise ValueError(f"Immutable native v1 artifact changed: {previous_path}")
                before_identity, after_identity, rows = hashlib.sha256(), hashlib.sha256(), 0
                with previous_path.open() as old_handle, derived_path.open() as new_handle:
                    for old_line, new_line in zip_longest(old_handle, new_handle):
                        if old_line is None or new_line is None:
                            raise ValueError(f"Native v2 changed row count: {name}")
                        before, after = json.loads(old_line), json.loads(new_line)
                        expected = before | {"date": before["date"][:10], "upstream_date": before["date"]}
                        if "candidate_filter" in before:
                            expected["candidate_filter"] = before["candidate_filter"] | {"value": before["date"][:10]}
                        if expected != after:
                            raise ValueError(f"Native v2 changed more than permitted date metadata: {name}:{before['id']}")
                        for record, target in ((before, before_identity), (after, after_identity)):
                            target.update((json.dumps([record["id"], text_hash(record["text"])],
                                                      ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                        rows += 1
                if before_identity.hexdigest() != after_identity.hexdigest():
                    raise ValueError(f"Native v2 changed exact IDs/texts/order: {name}")
                proofs.append({"name": name, "rows": rows, "parent_file_sha256": previous["sha256"],
                               "derived_file_sha256": derived["sha256"],
                               "parent_text_identity_sha256": before_identity.hexdigest(),
                               "derived_text_identity_sha256": after_identity.hexdigest(),
                               "exact_other_fields_equal_after_date_derivation": True})
            manifest["metadata_derivation"] = {
                "parent_manifest": str(predecessor_path.relative_to(ROOT)),
                "parent_manifest_sha256": sha256(predecessor_path), "artifact_proofs": proofs,
                "changes": ["date -> exact YYYY-MM-DD", "upstream_date -> original timestamp",
                            "query candidate_filter.value -> exact YYYY-MM-DD"],
                "document_and_query_ids_texts_qrels_roles_and_order_preserved": True,
                "tokenization_or_model_execution_performed": False}
            inventory = LOCAL / "native_lengths" / "ecthr_pcr" / "manifest.json"
            if inventory.exists():
                manifest["metadata_derivation"]["retained_v1_length_inventory"] = {
                    "path": str(inventory.relative_to(ROOT)), "sha256": sha256(inventory),
                    "basis": "Exact ordered IDs/texts preserved; inventory retains its original immutable v1 input binding. No retokenization performed."}
    manifest["elapsed_seconds"] = time.perf_counter() - start
    save_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def publish_case_families() -> dict:
    """Publish score-free clustering metadata without changing native v2 rows."""
    start = time.perf_counter()
    output_dir = LOCAL / "ecthr_families"
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    audit_dir = LOCAL / "ecthr_prepared"
    audit_manifest_path = audit_dir / "manifest.json"
    native_manifest_path = LOCAL / "native" / "ecthr_pcr_v2" / "manifest.json"
    audit = json.loads(audit_manifest_path.read_text())
    native = json.loads(native_manifest_path.read_text())
    if audit["native_scoring_manifest_sha256"] != sha256(native_manifest_path):
        raise ValueError("Audited families are not bound to the current immutable native v2 manifest")
    metadata_path = audit_dir / "documents.manifest.jsonl"
    metadata_artifact = next(a for a in audit["artifacts"] if a["path"] == str(metadata_path.relative_to(ROOT)))
    if sha256(metadata_path) != metadata_artifact["sha256"]:
        raise ValueError("Audited case metadata changed")
    with metadata_path.open() as handle:
        docs = [json.loads(line) for line in handle]
    by_id = {doc["id"]: doc for doc in docs}
    identity = hashlib.sha256()
    for doc in docs:
        identity.update((json.dumps([doc["id"], doc["text_sha256"]], ensure_ascii=False,
                                    separators=(",", ":")) + "\n").encode("utf-8"))
    if len(by_id) != len(docs) or len(docs) != native["candidate_corpus_documents"]:
        raise ValueError("Family map does not cover every native case exactly once")
    if identity.hexdigest() != native["source_ordered_text_identity_sha256"]:
        raise ValueError("Audited/native case IDs, exact text digests or order differ")
    overlap_path = audit_dir / "overlap.json"
    overlap = json.loads(overlap_path.read_text())
    group_sizes = Counter(doc["group"] for doc in docs)
    basis = defaultdict(set)
    for edge in overlap["within_phase2_pairs"]:
        a, b = by_id[edge["a"]], by_id[edge["b"]]
        if a["group"] != b["group"]:
            raise ValueError("Family edge crosses audited groups")
        reason = edge["reason"]
        if reason == "upstream_source_family":
            key = edge["source_family_key"]
            reason = "same_base_application" if key.startswith("ecthr:application:") else "same_date_normalized_exact_facts"
        basis[a["group"]].add(reason)
    artifacts = [write_jsonl(output_dir / "case_families.jsonl", (
        {"id": doc["id"], "upstream_id": doc["upstream_id"],
         "base_application": doc["upstream"]["base_application"], "group": doc["group"],
         "group_cases": group_sizes[doc["group"]],
         "group_basis": sorted(basis[doc["group"]]) or ["singleton_under_available_audit"],
         "source_family_keys": doc["source_family_keys"], "date": doc["date"],
         "upstream_date": doc["upstream_date"], "source": "ecthr_pcr", "split": doc["split"],
         "role": "audited_family_metadata_only", "fit_admission": False,
         "group_status": "operational_source_content_family_not_proven_independence",
         "lexical_overmerge_possible": "tfidf_cosine_ge_0.90" in basis[doc["group"]],
         "singleton_independence_not_proven": group_sizes[doc["group"]] == 1}
        for doc in docs))]
    query_summary = {}
    seen_queries = set()
    for split in ("dev", "confirmation"):
        native_queries = next(a for a in native["artifacts"] if Path(a["path"]).name == f"{split}.queries.jsonl")
        query_path = ROOT / native_queries["path"]
        if sha256(query_path) != native_queries["sha256"]:
            raise ValueError(f"Immutable native queries changed: {split}")
        rows = []
        with query_path.open() as handle:
            for line in handle:
                query = json.loads(line)
                source = by_id[query["source_document_id"]]
                if query["id"] in seen_queries or source["upstream_id"] != query["upstream_id"]:
                    raise ValueError("Duplicate query or raw application ID/source mapping conflict")
                seen_queries.add(query["id"])
                rows.append({"id": query["id"], "group": source["group"],
                             "source_document_id": source["id"], "upstream_id": query["upstream_id"],
                             "base_application": source["upstream"]["base_application"],
                             "source": "ecthr_pcr", "split": split, "date": query["date"],
                             "role": "query_cluster_metadata_only", "fit_admission": False,
                             "group_status": "operational_source_content_family_not_proven_independence"})
        if len(rows) != native["official_query_counts"][split]:
            raise ValueError(f"Query cluster map silently lost official {split} queries")
        artifacts.append(write_jsonl(output_dir / f"{split}.query_clusters.jsonl", rows))
        query_summary[split] = {"queries": len(rows), "source_families": len({row["group"] for row in rows}),
                                "native_query_sha256": native_queries["sha256"]}
    manifest = {
        "schema_version": SCHEMA_VERSION, "source": "ecthr_pcr",
        "role": "audited_source_family_and_query_cluster_metadata_only", "fit_admission": False,
        "native_v2_manifest": str(native_manifest_path.relative_to(ROOT)),
        "native_v2_manifest_sha256": sha256(native_manifest_path),
        "prepared_manifest": str(audit_manifest_path.relative_to(ROOT)),
        "prepared_manifest_sha256": sha256(audit_manifest_path),
        "audited_case_metadata": metadata_artifact,
        "family_audit": {"path": str(overlap_path.relative_to(ROOT)), "sha256": sha256(overlap_path)},
        "overlap_producer_code_sha256": overlap["overlap_producer_code_sha256"],
        "source_ordered_text_identity_sha256": identity.hexdigest(),
        "exact_native_case_ids_text_digests_and_order_preserved": True,
        "scope": "ALL native cases, including readonly reserved query sources and cases without outgoing citations. Full official dev/confirmation query IDs; no fitting-eligibility filtering.",
        "case_identity_field": "id", "family_field": "group", "query_identity_field": "id",
        "query_cluster_field": "group", "query_source_case_field": "source_document_id",
        "cases": len(docs), "families": len(group_sizes),
        "singleton_families": sum(size == 1 for size in group_sizes.values()),
        "query_summaries": query_summary, "artifacts": artifacts,
        "grouping_contract": audit["source_family_contract"],
        "uncertainty": [
            "Operational union, not an authoritative judicial merged-application registry. Exact raw application/version IDs and base IDs remain available for every row.",
            "Same-base application versions are linked; same-date exact normalized facts, exact normalized whole judgments and lexical cosine >=0.90 also link cases transitively.",
            "Shared legal templates or shared facts can overmerge distinct applications; lexical similarity is not proof they are the same native case.",
            "The release has no exhaustive authoritative merged-source registry; paraphrased shared-source cases may remain unlinked.",
            "Singleton raw application IDs are NOT asserted independent. Bootstrap intervals conditional on these operational clusters do not prove independence."],
        "native_v2_rows_modified": False, "comparative_scores_read_or_computed": False,
        "model_execution_performed": False, "gpu_operations": False,
        "attribution": "© ECHR-CEDH", "acquisition_code_sha256": sha256(Path(__file__)),
        "elapsed_seconds": time.perf_counter() - start}
    save_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "prepare", "prepare-ecthr", "publish-native", "publish-case-families"))
    parser.add_argument("--mldr-max-docs", type=int, default=24000)
    parser.add_argument("--native-source", choices=("mldr_en", "scifact", "ecthr_pcr", "all"), default="all")
    args = parser.parse_args()
    import resource
    run_id = str(time.time_ns())
    ledger = LOCAL / "preparation_ledger.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    event = {"run_id": run_id, "command": args.command, "status": "started",
             "start_unix_seconds": time.time(), "acquisition_code_sha256": sha256(Path(__file__)),
             "native_source": args.native_source,
             "device": "CPU", "gpu_operations": False, "comparative_scoring": False}
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")
    start = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_SELF)
    try:
        if args.command == "download":
            download()
        elif args.command == "prepare":
            prepare(args.mldr_max_docs)
        elif args.command == "prepare-ecthr":
            prepare_ecthr()
        elif args.command == "publish-case-families":
            publish_case_families()
        else:
            for source in (("scifact", "ecthr_pcr", "mldr_en") if args.native_source == "all" else (args.native_source,)):
                publish_native(source)
        event["status"] = "completed"
        if args.command in ("prepare", "prepare-ecthr", "publish-case-families"):
            output_name = {"prepare": "prepared", "prepare-ecthr": "ecthr_prepared",
                           "publish-case-families": "ecthr_families"}[args.command]
            output_path = LOCAL / output_name / "manifest.json"
            event["output_manifest"] = str(output_path.relative_to(ROOT))
            event["output_manifest_sha256"] = sha256(output_path)
    except BaseException as error:
        event["status"] = "failed"
        event["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        after = resource.getrusage(resource.RUSAGE_SELF)
        event.update({"elapsed_seconds": time.perf_counter() - start,
                      "cpu_user_seconds": after.ru_utime - before.ru_utime,
                      "cpu_system_seconds": after.ru_stime - before.ru_stime,
                      "max_rss_kib_linux": after.ru_maxrss, "end_unix_seconds": time.time()})
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")


if __name__ == "__main__":
    main()
