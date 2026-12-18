# Which starting point do you have?

Run commands from the repository root. Start in an isolated CPU environment; keep private inputs and outputs **outside the checkout**. Authenticate the dataset version, split, row order and model states before using an adapter. Shape checks cannot establish provenance. Use only inputs you have permission to process. The [saved results](evidence.md) support replay. No raw benchmark records, fitted weights or feature caches are included.

## No inputs: fit a pair end to end

```sh
python -IB artifact/run_pair.py --example
```

This produces JSON on stdout. `input` identifies the constructed collection; `training` includes loss trajectories, exposure counters and initial weight checks. `full_catalog` evaluates a weighted-mean baseline and both END fits. `masked_minus_fresh` compares them directly and after reordering each actual shortlist by the **unfitted** weighted mean. `paired_counts` uses `[frequency, fresh_rank, masked_rank]`, with zero for a missing positive.

This is a small experiment, not a way to reproduce the scores in the paper. Seed 814 generates 24 training and 48 development documents, their 24-dimensional vectors and one query per document. Model seed 17 starts a two-layer, width-32 END composer. We keep a fresh copy, mask one real leaf of each multi-leaf training document per update for ten updates, and transfer the fitted composer without the decoder or optimizer state. The two arms then start with identical document and query heads and each receive 12 retrieval updates. AdamW uses a constant 0.0003 rate, 0.01 decay and gradient norm cap 1. Every training query competes against the whole training catalog at temperature 0.05. Only the stated positive counts; this assumption can mislabel other relevant items. Final weights are used without selection. The paper uses larger models, separate training populations, different masking, sampling and schedules, and a fitted K1 reranker. Never interpret the example's scores or times as paper results.

## Search your own text

Use this route if you have documents and questions, but no labels, splits or vectors. It runs on CPU and scans every eligible row. Start with a small collection: encoding holds the input and block vectors in memory. This example uses a frozen encoder **without** a fitted head. It returns hits, not a measure of retrieval quality or a replay of the fitted systems.

Install the [locked CPU environment](../README.md#start-without-the-original-datasets). Obtain `Alibaba-NLP/gte-modernbert-base` at revision `e7f32e3c00f91d699e8c43b53106206bcc72bb22` separately, subject to its terms. Keep the snapshot in a trusted, read-only Hugging Face cache. Set `HF_HUB_CACHE` to the cache root if needed. Both commands check the five pinned files including the safetensors weights; neither downloads them.

With `RUN` set as in the README, try these two documents and one question:

```sh
(
  set -eu
  umask 077
  export HF_HUB_OFFLINE=1
  d="${RUN:?Set RUN outside the checkout}/text-demo"
  mkdir "$d"
  cat > "$d/docs.jsonl" <<'DOCS'
{"id":"pine","text":"Pine needles fell beside the path."}
{"id":"shelf","text":"A note on the library shelves."}
DOCS
  cat > "$d/queries.jsonl" <<'QUERIES'
{"id":"walk","text":"Where did the pine needles fall?"}
QUERIES
  python -IB artifact/search_text.py build plain "$d/docs.jsonl" "$d/index" > "$d/digest"
  python -IB artifact/search_text.py search "$d/index" "$(cat "$d/digest")" "$d/queries.jsonl" "$d/hits.jsonl" --depth 2
  cat "$d/hits.jsonl"
)
```

Read `hits` as `[document ID, score]` pairs, best first. For another batch, supply new queries and a **new** result path. Search needs the same encoder, the index and the separate digest, not `docs.jsonl`. Keep the digest of `text.json` somewhere trusted; the file identifies the encoder recipe and binds the catalog and matrix through `manifest.json`. Do not reuse a directory from an interrupted build. The index omits document text but contains IDs, metadata and embeddings. Treat it and the inputs, digest and rankings as private.

- Use one UTF-8 JSON object per line. Supply nonblank `text` and a unique printable string `id` without surrounding spaces. Use distinct IDs even after Unicode NFKC normalization and case folding. Repeated wording is allowed. Do not include judgments or split fields.
- Optionally give a query `source_document_id` and a list `excluded_ids`. Use exact document IDs. The query's own ID, its source document and the exclusions are filtered before ranking. To restrict by time, build with `dated` instead of `plain`, give **every** row a `date` in `YYYY-MM-DD` form and every query a `source_document_id`. Only earlier documents qualify. If using a `source` tag, give every row on both sides the same tag.
- Ties favor the larger string ID. `--depth` defaults to 10 and accepts 1 through 1,000. A query can have no eligible hits. Use fresh private destinations on a filesystem that supports hard links. The search command prints aggregate counts; the last `cat` above prints private rankings.

The encoder uses every block (up to 510 content tokens per document block and 8,190 per query block). A one-block document has one segment. Otherwise, split at the block boundary closest to half the token count, taking the earlier boundary on a tie. Within each segment, sum unit block vectors weighted by their token counts, normalize, round to FP16 and normalize again. Average the segment directions **without** normalizing the mean. This gives one 768-coordinate row per document. `--precision P16` on `build` rounds this row again; the default is `P32`. The query is a single normalized, token-weighted sum of its block vectors. Rank by dot product, not cosine against the stored mean. For precomputed segments, use [vector search](#search-without-judgments) instead.

## Compare three readers without fitting

Use this route if you have **binary development judgments**, but no training data or retrieval heads. Try `make unfitted` in the full CPU environment. It uses invented vectors, with no model or downloads. For the first query, the three rules put different documents first. One document's two segment directions cancel: its packed score is zero even though one segment is a perfect match.

| Key | Document representation | Search score |
|---|---|---|
| `B` | One content-weighted root, unit length, FP32 | Inner product |
| `P` | One FP32 mean of the stored segment directions | Inner product, **without** normalizing this mean |
| `X` | One or two segment vectors, FP16 | Larger cosine after rounding |

`P` uses the scoring rule of the [plain-text search command](#search-your-own-text) at its default precision. The comparison also computes `B` and `X`, so it needs the original documents or their blocks, not just the packed index. The block encoder was pretrained. No reader is fitted to your collection.

### From text and judgments

Use the same offline GTE snapshot and setup as for unlabelled search. This example has two questions, each with one relevant document. It checks the input contract; both documents fit in a single segment. Use multi-block documents to study the effect of segmenting.

```sh
(
  set -eu
  umask 077
  d="${RUN:?Set RUN outside the checkout}/judged-demo"
  mkdir "$d"
  cat > "$d/documents.jsonl" <<'DOCS'
{"id":"pine","text":"Pine needles fell beside the path."}
{"id":"shelf","text":"A note on the library shelves."}
DOCS
  cat > "$d/queries.jsonl" <<'QUERIES'
{"id":"walk","split":"dev","text":"Where did the pine needles fall?","positive_ids":["pine"],"source_document_id":null,"excluded_ids":[]}
{"id":"place","split":"dev","text":"Where is the note?","positive_ids":["shelf"],"source_document_id":null,"excluded_ids":[]}
QUERIES
  HF_HUB_OFFLINE=1 python -IB artifact/unfitted.py measure plain text "$d"
)
```

Use one UTF-8 JSON object per line. IDs must be unique nonempty strings within each file. If you give `source`, use the same value throughout. Every query must list one or more distinct eligible documents in `positive_ids` and give `source_document_id` (possibly `null` for `plain`) and `excluded_ids` (possibly empty). Use exact document IDs. Every listed positive has unit gain; all other documents count as non-hits. The query's own ID, its source document and the exclusions are removed before ranking. Ties favor the larger string ID. Keep inputs and results private.

- `plain` omits dates and resamples queries by ID. It does **not** cluster repeated `group` labels. Supply at least two queries.
- `dated` needs a `date` (`YYYY-MM-DD`) on every row. Each query also needs a nonempty `source_document_id` and a string `group` for its family. Only strictly earlier documents qualify. Use at least two families. Resampling keeps the cases of a family together and divides by the number of cases in each draw.

### From cached block vectors

Replace `text` in the command with `blocks`. Omit text fields and keep each JSON file in the exact row order of your arrays. For **each** prefix `document` and `query`, provide four files, e.g. `document-blocks.npy`:

| Suffix | Required array |
|---|---|
| `-ids.npy` | Unicode IDs matching the corresponding JSON lines, in order |
| `-blocks.npy` | Unit FP32 rows, one per block; a common width on both sides |
| `-counts.npy` | Positive int64 content counts, at most 510 per document block or 8,190 per query block |
| `-offsets.npy` | int64 row boundaries, starting at 0, strictly increasing to the block count; one more boundary than IDs |

Use trusted little-endian arrays without pickle. Authenticate the encoder, splits and vector-to-ID mapping separately. Shape and identity checks do not establish that the collection matches the paper.

### Read the output

`readers` reports query averages of nDCG@10 and Recall@1,000. `contrasts` compares `P-B` and `X-P` in nDCG@10. Positive values favor the first rule. For either difference, subtract and add `halfwidth` to its `gap` to read the joint descriptive 95% band. Both differences use the same 50,000 paired resamples per panel, not separate draws for each reader.

`ordered10` and `set10` count queries with the same ordered list and the same set respectively. `common_slots` counts shared documents across queries, out of `top_slots`. `coordinate_bytes` counts stored numbers, not IDs, metadata, runtime memory or latency. Use `replay` to check a table against both existing aggregates, not to regenerate ranks or assess a new collection.

## Small text collection: encode, fit, score

Set `DATA` to a trusted directory and `OUT` to a new `.npz` path. Supply four UTF-8 JSON Lines files, with no blank lines or extra fields. One row per document or query:

| Files | String fields |
|---|---|
| `train.documents.jsonl`, `dev.documents.jsonl` | `id`, `text` |
| `train.queries.jsonl`, `dev.queries.jsonl` | `id`, `text`, `positive_id` |

Use at least two documents and two queries in each split. A positive ID must exactly match a document in that split. Separate related families **before** splitting. IDs and normalized wording must not repeat within or across splits for a given role. At least one training document must have more than 510 content tokens after tokenization. This runner materializes full training batches and the development score matrices; use a small collection.

Obtain the authorized Hugging Face snapshot of `Alibaba-NLP/gte-modernbert-base` at `e7f32e3c00f91d699e8c43b53106206bcc72bb22` separately. Use the normal local Hub cache or set `HF_HUB_CACHE` to its root. The command checks the five pinned files including safetensors, refuses a missing or mismatched snapshot, and does not fetch it. Encoding uses FP32 CPU inference, non-overlapping native blocks, and unit CLS directions. Query blocks are pooled by content count. IDs are stored in the new archive, which must stay private.

```sh
HF_HUB_OFFLINE=1 python -IB artifact/encode_documents.py "$DATA" "$OUT"
python -IB artifact/run_pair.py --features "$OUT" --depth 2
```

To bypass encoding, supply the same NPZ with exactly seven fields per split, each prefixed `train_` or `dev_`. Use unit FP32 `leaves[L,H]` and `queries[Q,H]` of common width `H >= 4`, positive int64 content `counts[L]`, int64 `offsets[D+1]` partitioning all leaves into nonempty documents, Unicode `document_ids[D]` and `query_ids[Q]`, and int64 `targets[Q]` indexing the documents from zero. Do not pad the stored slices. IDs on each axis must be unique and separate across splits. Use `--depth` between 1 and the development catalog size. The default is the smaller of 20 and that size.

## Separate prediction quality from ranking

```sh
python -IB artifact/run_controls.py --example
```

This second experiment trains four predictors **without using query judgments**. It then freezes the document encoders, fits readers to TRAIN links and evaluates them against the same DEV catalog. The two outputs answer different questions:

- `assignment` compares each prediction with the correct hidden chunk and with a random reassignment of those same chunks within the window. A constant prediction has zero assignment gain, even if it is close to every target.
- `readers` evaluates the weighted mean, the fresh END encoder and the three trained encoders under each of seven readers. The predictor trained on contextual positions exports only its unmasked END state for ranking. The trained last-visible decoder has no learned document encoder to export.

The example creates 24 TRAIN and 48 DEV documents and one query per document from latent topics (data seed 815). Two synthetic strata stand in for source labels. Seed 17 initializes the models. All four decoders start with the same weights, as do the three composers. Six updates use width 16 and two use width 64. Each draws one eligible TRAIN document and four windows, hiding 5 or 20 chunks per window. All four predictors see the same 280 target presentations. The example uses the small END architecture and AdamW settings above. It does not fine-tune for retrieval, select a checkpoint, reproduce the paper's training schedule or test actual domain transfer.

### Use the same comparison on a small authorized collection

```sh
python -IB artifact/run_controls.py --features "$OUT" --screen "$SCREEN" --target-source articles
```

Use the seven fields per split above. Here you need at least one TRAIN document with **64 or more leaves**. DEV needs usable documents in each length range: 2–15, 16–63 and 64 or more. Provide at least two TRAIN sources with at least two questions each. Replace `articles` with the exact source to omit in the other-source control. `TMPDIR` must be a private scratch location: fitting the readers creates temporary feature matrices there.

`SCREEN` is a separate NPZ. Use Unicode strings, not object arrays. Include exactly:

- `features_sha256`: a scalar string equal to `output_sha256` from the encoding command, or the SHA-256 of your completed feature archive.
- `train_id`, `train_group`, `train_text_sha256`, and the corresponding three `dev_` arrays, one entry per document in **feature order**. Use the actual document IDs, the same family keys across both splits and lowercase SHA-256 digests of the source texts as UTF-8 bytes.
- `sources`: one label per TRAIN **query** in feature order, not one per document.

Remove overlaps before encoding. The command refuses cross-split document, family and text matches. Repeated families or texts within DEV are not sampled for prediction, but remain in the ranking catalog. A checksum cannot detect an incorrect family definition or a data leak in the supplied embeddings. Check question overlap, including paraphrases, yourself. Do not expose source labels containing confidential information: the output includes counts by source.

To skip scaled training, add `--weights "$WEIGHTS"`. Supply the [predictor configuration and state arrays](../artifact/catalog_assignment.py) and `fresh.npz` with the FP32 state of the fresh composer alone. Use matching feature and position dimensions. No optimizer, initialization or exposure history can be inferred from those arrays.

## Fit a pair with sampled windows and candidate pools

```sh
python -IB artifact/run_sampled.py --example
python -IB artifact/run_sampled.py --input "$COLLECTION"
```

The first command needs no data. It uses the latent-topic vectors from `run_controls.py`, full 510-token chunks except at document ends, two invented strata, a shared family, two queries with the same normalized wording and an explicit exclusion. The source codes exercise the sampler; no examples come from those datasets.

For the second command, supply these four files in a private directory:

- `features.npz` and `screen.npz`: the feature and identity archives above. Use one non-temporal DEV catalog, one positive per query and no candidate exclusions on DEV. Screen for family, ID and content matches between splits. The program does not require separate DEV length strata.
- `documents.jsonl`: the TRAIN documents in feature order, one object per line. Include `id`, `group`, `source`, `split` equal to `train`, `eligible` true and `fit_admission` true. Chunk counts come from the feature archive. Use one or more of `mldr_en`, `fiqa`, `natural_questions`, `narrativeqa` and `msmarco_qa_v2_1` for the corresponding authorized collections.
- `queries.jsonl`: all TRAIN queries in feature order, with the same source labels as `screen.npz`. Give each `id`, `source`, `text`, `split` equal to `train`, `eligible` true, `fit_admission` true and all original `positive_ids`. Include the target indexed by the feature archive. Supply `excluded_ids` and `source_document_id` where applicable. Every original positive must be available and admissible.

Use a small collection with at least 12 training documents, four training queries and at least one source with four distinct families that each contain a document of 64 or more chunks. Every source needs queries. Each sampled query needs an admissible negative. No short document is extended to reach a window width. Check query duplicates and split provenance yourself.

**What changes from `make example`?** The [sampled fit](../artifact/run_sampled.py) uses the small END model, but pretrains on four windows per update: 30 updates at width 16, then 10 at width 64. One arm inherits only the fitted composer. The other starts at its original initialization. Both get identical fresh heads and 40 retrieval updates on the same four-query batches, with at least 12 candidates and temperature 0.07. Before each update the code compares the actual loss masks with both sampler digests. It uses AdamW with two warmup steps, cosine decay toward 10% of the peak rate, and the same peak, decay and clipping settings as `make example`. The default seed is 17. `--seed` changes the models and draws, not the constructed collection.

Read `ndcg10` by arm and step. Step zero is diagnostic. `selected_steps` takes the earliest maximum at step 1 or a multiple of 4 through 40, independently for each arm. `selected` uses those two choices; `final` uses step 40 for both. In each, `paired_counts` gives `[frequency, fresh_rank, masked_rank]` on the entire catalog. `pooling` is an unfitted baseline. The same DEV labels choose and evaluate the checkpoints. This small FP32 CPU run demonstrates the procedure; it does not recover the larger models, execution history or reported effects.

## Score the same stored segments three ways

Run `make readout` for a constructed example with a singleton, exact ties and two opposing directions. For your own collection, create a directory with the following six files. Do not mix sources or provide a second query encoder. Each JSONL row must end in a newline. Use distinct string IDs in each file and the same row order in the corresponding arrays.

| File | Contents |
|---|---|
| `documents.jsonl` | One `id` per document. Add `date` for dated retrieval. |
| `queries.jsonl` | `id`, `source_document_id` (may be `null` for plain retrieval), `excluded_ids` and nonempty `positive_ids`. The latter two are lists of distinct IDs. Optional `positive_grades` maps positive IDs to 1. Add `date` and a string `group` for dated retrieval. |
| `k1-documents.npy` | One FP32 root per document. |
| `k1-queries.npy` | One FP32 projected vector per query, common to all scores. |
| `k2-documents.npy` | One or two consecutive FP16 states per document. |
| `k2-offsets.npy` | Int64 boundaries, from 0 to the total number of states, with one more element than documents. |

Use little-endian arrays without pickles. The three vector matrices must have the same width, with finite, nonzero rows. If present, `source` must agree throughout and query `split` must be `dev`. Plain retrieval uses no dates and resamples queries. Dated retrieval uses ISO `YYYY-MM-DD` dates, keeps only strictly earlier documents and resamples entire query groups. Supply at least two resampling units. Both modes exclude the query ID, its source document and every explicit exclusion. An absent or ineligible positive stops the run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -IB artifact/state_readout.py measure plain "$PLAIN"
python -IB artifact/state_readout.py measure dated "$DATED"
```

The [scorer](../artifact/state_readout.py) converts stored states to FP32 before computing cosine. `max` and `mean` take the larger or the average of these scores. `unit` takes the cosine against the average of the **directions**, not the raw vectors. It assigns zero to exact cancellation. A singleton has the same score under all three rules. `root` is a separate baseline, not a way of combining the two states. Outputs are aggregate; verify the input provenance and population separately. The [evidence guide](evidence.md) distinguishes scoring from checking the reported table.

For exact replay, keep the projected query file, not just the head weights. Record the order, batch size, software and thread settings used to produce it. The commands above limit threads **during scoring**; they cannot undo rounding in an earlier projection. Compare scores as well as ranks against both reference profiles before interpreting a change of reader.

## Stress-test the judgments

`make judgments` prints two constructed examples. In `results`, the maximum ranks the positive first and the root ranks it second. In `reversal`, add a second query where only the root retrieves the positive, at rank eight. The following prints the mean maximum-minus-root bounds with a budget of one extra positive:

```sh
make -s judgments | python -c '
import json, sys
gap = json.load(sys.stdin)["reversal"]
for scope in ("union", "all"):
    low, high = gap[scope]["pairs"]["bounds"][1]
    print(f"{scope}: {low:+.3f} to {high:+.3f}")'
```

The top tens are fully judged, so `union` stays at +0.027. Under `all` the lower bound is −0.045. The additional positive changes only the ideal score on the first query. It does not improve the rank of a single hit.

To use your own DEV data, add a `negative_ids` array to every query, even if it is empty. List the distinct IDs of all explicit negatives; do not put unjudged documents here. Keep all known positives, including those outside the returned lists. Use binary judgments only, not a second `judged_relevance` map. A positive takes precedence over a conflicting negative. Neither is available for reassignment.

Choose **one** route. Set `PLAIN` or `DATED` as above, and use the same thread settings for scoring.

```sh
# Six files as for state_readout, including the four arrays. No rankings file.
python -IB artifact/label_scope.py score plain "$PLAIN"

# Or just documents.jsonl, queries.jsonl and rankings.jsonl. No vectors.
python -IB artifact/label_scope.py measure dated "$DATED"
```

Either command accepts `plain` or `dated`. `score` returns a `readout` summary and a `sensitivity` summary in one JSON object. The first includes the usual resampling check and needs at least two queries or dated groups. `measure` returns only the sensitivity summary and works even for one query. It does **not** check the scores or establish the provenance of the lists.

For `measure`, write one object per line of `rankings.jsonl`, in query order. Each object has `id` equal to the query ID and four arrays `root`, `mean`, `unit`, `max`. Use the first ten distinct eligible document IDs per rule, best first, or all eligible documents if fewer. Do not remove negatives from these lists. Apply the date, source and exclusion rules **before** ranking. Resolve ties by descending string ID to match the study. For example, with just three eligible documents a line could be:

```json
{"id":"q1","root":["a","c","b"],"mean":["a","b","c"],"unit":["b","a","c"],"max":["b","c","a"]}
```

Look up `contrasts` → `max-mean` → `all` → `pairs` → `bounds`. Entry 0 is the original difference; entry 1 shows what one additional positive could change. A null `min_labels_to_erase_lead` means no crossing through the last tested budget. Keep inputs private. The [evidence notes](evidence.md#what-if-a-positive-is-missing) explain the allowed changes and what the aggregate checks cannot establish.

## Store the mean as one vector

`make packed` writes and reopens four temporary matrices for the constructed example. To keep the files for your own data, use the same six input files and eligibility rules as above. Supply a **new** output directory under an existing, private parent. Each command creates its own directory and refuses to replace one.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -IB artifact/packed_reader.py measure plain "$PLAIN" "$PLAIN_ROWS"
python -IB artifact/packed_reader.py measure dated "$DATED" "$DATED_ROWS"
```

`P32.npy` and `P16.npy` hold means of unit segment vectors. `B32.npy` and `B16.npy` hold unit roots. Each row corresponds to the same line in `documents.jsonl`. Keep this order and the exclusion and date metadata with the arrays. The comparison needs all four outputs and the original vectors. A search needs only **one** output and the row metadata. The files are derived from your inputs; treat them as private.

For a new query, project it as before and normalize the query in FP32. Load the chosen matrix with `np.load(path, allow_pickle=False)` and convert it once with `.astype(np.float32, copy=False)`. Compute `rows @ query` and rank only eligible rows by descending score, then descending string ID. Do not normalize the document rows again. A pair of exactly opposite segment directions gives a zero vector and score zero. Using cosine instead can change the ranking and leaves the zero vector undefined.

The command prints aggregate effects and array sizes. A small score discrepancy need not imply the same order near a tie. Inspect `ordered10`, `set10` and `positives_moved` alongside the nDCG difference. No document text, original rankings or study vectors are included here.

## Search without judgments

If you want ranked hits rather than an evaluation, use [the search command](../artifact/search_packed.py). It does not need a baseline, targets or groups. `make search` demonstrates the complete round trip on five invented documents. It removes the segment files before searching.

For your own data, set `DOCS` and `QUERIES` to private directories. Use the same feature space and projection on both sides. The commands do not encode text or check that a vector describes the ID next to it.

- In `DOCS`, supply `documents.jsonl`, `k2-documents.npy` and `k2-offsets.npy` as above. Each row has an `id`, for example `{"id":"D"}`. Use one or two consecutive nonzero FP16 states per document and little-endian int64 offsets.
- In `QUERIES`, supply `k1-queries.npy` (one nonzero FP32 vector per row) and `queries.jsonl`, for example `{"id":"Q","source_document_id":null,"excluded_ids":["D"]}`. Do not include judgments, split or group fields. Each ID must be unique within its file.
- For `dated` instead of `plain`, add `date` in `YYYY-MM-DD` form on both sides and give each query a nonempty `source_document_id`. Only earlier documents are eligible. In either mode, optionally add the same nonempty `source` string to **every** row in both files.

Set `INDEX` and `HITS` to two **new** paths under existing private directories, outside the checkout. Use a filesystem that supports hard links for the output. Build once. Keep the printed digest separately from the index. You can run the second command later in a different process.

```sh
DIGEST=$(python -IB artifact/search_packed.py build plain "$DOCS" "$INDEX" --precision P32)
python -IB artifact/search_packed.py search "$INDEX" "$DIGEST" "$QUERIES" "$HITS" --depth 10
```

The index holds `manifest.json` and one matrix, `P32.npy` or `P16.npy`. The manifest includes document IDs, filter metadata and the matrix digest. Use trusted, immutable files. An interrupted build can leave an incomplete directory; never use it as an index. Search verifies both digests before scoring. P16 reduces coordinate bytes on disk but search converts the rows to FP32.

Each output line gives the query `id` and `hits`, a list of `[document_id, score]` pairs. The query ID, its source document and the explicit exclusions cannot be returned. Exact ties favor the larger string ID. `--depth` accepts 1 through 1,000. Fewer results, including an empty list, are possible. Search publishes the file only after the whole batch succeeds and prints counts, not private hits. Keep the index, query files and results private. Unlike `make packed`, this command does not compute retrieval quality.

## Fuse two saved rankings

Use [rank fusion](../artifact/rank_fusion.py) when you have two search results, not vectors. This example uses invented lists, no model and no judgments. Start in the repository root with a private scratch directory on a filesystem that supports hard links.

```sh
set -eu
umask 077
d=$(mktemp -d)
printf '%s\n' '{"id":"q","hits":[["a",9],["b",8]]}' > "$d/left.jsonl"
printf '%s\n' '{"id":"q","hits":[["b",0.2],["a",0.1]]}' > "$d/right.jsonl"
python -IB artifact/rank_fusion.py fuse "$d/left.jsonl" "$d/right.jsonl" "$d/fused.jsonl"
cat "$d/fused.jsonl"
```

Both documents get a first-place and a second-place vote, so the tie rule puts `b` first. The list order is authoritative. Each list gives a document at rank `r` (starting at 1) a vote of `1/(60+r)`; absence adds zero. Sort the union by the exact sum, then descending document ID. The displayed score is rounded for output, not used for sorting. The command prints only counts. The JSONL file contains private IDs. Do not publish it.

Supply two [search outputs](#search-without-judgments) with the same unique query IDs in the same order. Each input must have one row per query, up to 1,000 distinct hits with finite scores, and no judgments. Choose an output path that does not yet exist. Empty lists are allowed. The union can contain up to 2,000 hits. Before calling `fuse`, check your permission to process both lists and verify that the queries, candidate catalog, eligibility rules and split match. List IDs alone cannot establish that.

For a paired comparison, run `python -IB artifact/rank_fusion.py measure DIRECTORY` with these six newline-terminated JSONL files:

- `documents.jsonl`: one unique `{"id":"a"}` per candidate.
- `queries.jsonl`: one `{"id":"q","split":"dev","positive_ids":["a"],"source_document_id":null,"excluded_ids":[]}` per query. Supply exactly one judged positive. The query ID, source document (if present) and excluded IDs cannot be candidates for that query.
- `bm25.jsonl`, `k2.jsonl`, `frozen.jsonl`, `last.jsonl`: four sets of ranked hits in query order, each with the first 1,000 eligible documents or all eligible documents if fewer. These names denote the lexical reference, the two-segment model and two matched dense variants. The evaluator does not implement dated eligibility or multiple positives.

Redirect `measure` output to a new private file. The result groups identical paths across the seven systems. Codes 1 through 10 are ranks; 11 means 11–1,000; 0 means no hit in the first 1,000. Paths contain no query IDs, but rare combinations can be identifying. Review them before sharing. `python -IB artifact/rank_fusion.py replay results/fusion.json` uses the supplied count table, not a corpus, to recompute four contrasts, sign counts and a joint sensitivity band. Replace the path to replay your own table. `make fusion` uses invented inputs. None of these commands trains a model or runs live lexical search.

## Time exact search

Use `make resident` to exercise the four rules on a small example. For a measurement, use the [six plain files](inputs.md#score-the-same-stored-segments-three-ways), including judgments for the untimed checks. Use row-major arrays and keep the query order, vectors, exclusions, thread settings, machine and runtime fixed. Have enough RAM for **all four** representations together, input arrays, row maps and working memory. `common.bytes` reports each rule's own document arrays, not peak memory. This comparison does not support dates, approximate search or concurrent requests.

Set `PLAIN` to the input directory and `TRIAL` to a new private directory name under an existing parent. Run the four passes as separate processes. Stop on failure and retain the files. Do not select fast passes, edit traces or mix collections.

```sh
set -eu
umask 077
mkdir -- "${TRIAL:?Choose a new private directory}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -IB artifact/resident_cost.py measure "$PLAIN" 0 "$TRIAL/0.json"
python -IB artifact/resident_cost.py measure "$PLAIN" 1 "$TRIAL/1.json"
python -IB artifact/resident_cost.py measure "$PLAIN" 2 "$TRIAL/2.json"
python -IB artifact/resident_cost.py measure "$PLAIN" 3 "$TRIAL/3.json"
python -IB artifact/resident_cost.py summarize "$TRIAL/0.json" "$TRIAL/1.json" "$TRIAL/2.json" "$TRIAL/3.json"
```

The [program](../artifact/resident_cost.py) checks matching input and rank digests, the four schedules, denominators and clock values. Keep the traces private: times are aligned to the original query order. The checks cannot authenticate a host, detect every modification or prove four fresh processes ran. Record the machine, BLAS implementation, software versions and competing activity separately. Inspect page faults, all four passes and rank agreement before comparing paired times. See [how to read the ratios](evidence.md#resident-search).

## Compare storage and precision without training

```sh
python -IB artifact/state_controls.py --example
python -IB artifact/state_controls.py --features "$OUT"
```

The example uses the same constructed vectors as `run_pair.py`. For your own collection, pass the complete small feature archive described above. The loader checks both splits, but the comparison uses **only DEV**. Each query has one positive and every document is admissible. Do not use this command for a date-filtered corpus or multiple positives.

The [state experiment](../artifact/state_controls.py) uses the study's contiguous token-mass partitioner and weighted composer, without learned heads. K1, K2, K4 and K8 store up to that many segments in FP32. We also evaluate K1 and K2 in FP16, and all individual chunks in FP32. Cuts never split a chunk. A document with one chunk needs one vector under all profiles. We promote rounded coordinates to FP32, measure their actual norms and take the largest cosine per document. A zero resultant scores zero. Exactly tied documents use descending ID.

`profiles` gives metrics, stored vector counts, coordinate bytes and int64 offset bytes. These are array payloads, **not** whole-index bytes, peak memory or latency. K2 FP16 uses at most the coordinate bytes of K1 FP32, and strictly fewer if any document has only one chunk. In `differences`, `A-B` means A minus B. Each `positive_rank_counts` row is `[count, rank_in_B, rank_in_A]`, with full one-based ranks. `changed_top10_orders` also counts changed competitors when the positive stays in place. Compare K2 with K1 at each precision before attributing the joint difference to rounding. Changing K also changes the scoring rule.

## Study-scale checks on authorized inputs

All row indices are zero-based; reported ranks start at one. Exact score ties use descending document ID. A change in model, order, precision, corpus, missing judgment convention or selection produces a different experiment. CLI output is not itself a release permission.

For the dated comparison use `OPENBLAS_NUM_THREADS=1` **before** starting Python, as in the original K1 run. With two threads on the author machine, one of 1,960,000 saved FP32 scores changed by about 0.000000060 even though all retained positions matched. The one-thread check matched every score exactly. The paper's ranking rule uses no near-tie tolerance.

| Question | Command and input |
|---|---|
| Does a predictor match each hidden position? | `python -IB artifact/catalog_assignment.py "$CATALOG"` reads all candidate document lengths and identities before sampling. The [input contract](../artifact/catalog_assignment.py) separates `leaves.npy`, `catalog.npz`, the four state archives and `model.json`. Neither relevance labels nor queries are arguments. |
| How often does the correct pairing beat a swap? | `python -IB artifact/pair_order.py measure "$CATALOG"` uses the same full screening and feature files, but only `end.npz` and `positions.npz`. The two widths use the same selected documents of at least 64 leaves. This is a separate draw of masks, not a way to infer pair counts from mean loss. Redirect the JSON to a new private file, then pass it to `python -IB artifact/pair_order.py replay FILE`. |
| How do alternative masked predictors rank as document encoders? | `python -IB artifact/mechanism_readers.py "$FIVE" --target-source mldr_en` uses the common `axes.npz` format below with ten FP32 matrices for `weighted`, `fresh`, `end`, `residual` and `positions`. All maps are fitted anew. Use the screened five-source axes, **not** the three-source grid. |
| What can a fixed linear reader recover? | `python -IB artifact/evaluate_grid.py "$ROOTS" --target-source mldr_en` reads `axes.npz` and ten FP32 matrices. See the [complete field contract](../artifact/evaluate_grid.py). The five roots are count-weighted pooling, future tree and flat, and the fresh and masked END **before retrieval fitting**. The first-stage overlap filter must already have been applied. For just one representation use [frozen_reader.py](../artifact/frozen_reader.py). |
| Does the ranking comparison depend on the fit? | `python -IB artifact/reader_stability.py fit "$ROOTS"` uses the same axes and the weighted, fresh and masked matrices. It fits at the original and TRAIN-centered origins, reverses the weakest direction in the orthogonal fit, and varies the ridge penalty. All 30 conditions share the same queries. No winner is selected. |
| Does the prediction decoder use the root on other documents? | `python -IB artifact/evaluate_prediction.py "$PREDICTION"` takes `model.json`, `end.npz`, `last.npz`, `documents.npz`. See [model and screen fields](../artifact/evaluate_prediction.py). Training metadata are needed to exclude ID, family and exact-text matches. The retrieval margins must be aligned separately. To start at losses use [prediction_audit.py](../artifact/prediction_audit.py). |
| Does a gap depend on depth or ranker? | `python -IB artifact/evaluate_shortlists.py "$SHORTLISTS"` takes one [aligned NPZ](../artifact/evaluate_shortlists.py) with the nine original lists, explicit negatives and fixed K1/BM25 scores on every listed document. It computes the MLDR rank paths and three selected-pair judgment tables. The two separate K2 tables require their own original top tens. |
| Does removing training matches change the ordering? | `python -IB artifact/catalog_overlap.py measure "$LISTS"` takes only the selected pair. Supply `document_ids`, `query_ids` and `targets` as above, one boolean `excluded` per catalog document, and `fresh_indices`, `fresh_k1`, `fresh_bm25` and matching `masked_` fields. See the [score contract](../artifact/catalog_overlap.py). For the reported check, set the mask by exact TRAIN ID membership and independently verify the text-hash match set. Any excluded positive or list with fewer than 500 survivors stops the comparison. |
| Does the selected comparison transfer? | `python -IB artifact/family_transfer.py "$DATED"` reads `documents.jsonl` (`id`, `date`), `queries.jsonl` (`id`, `date`, `source_document_id`, `excluded_ids`, `positive_ids`, `group`) and six unit FP32 matrices named `{fresh,masked,k1}-{documents,queries}.npy`, one combination per file. Use ISO dates `YYYY-MM-DD`, string IDs and family keys, and lists of IDs for exclusions and positives. The optional `positive_grades` mapping must assign only grade one to positives. Rows must follow the matching JSONL order. Eligibility precedes top-1,000 selection. The code evaluates fixed vectors; it does not fit on the legal corpus. |

The original three-source map fit used 38,033 of 40,706 TRAIN queries, 46,539 links and 22,085 unique positive documents. The five-source fit used 38,614 of 41,372 TRAIN queries, 47,832 links and 32,825 documents. The latter is not simply an extension of the former: the admissible populations and families differ. Both score 200 English MLDR DEV queries against 200,000 documents. The legal evaluation uses **a previously examined subset** of 1,960 development cases, not the full official split.

### Score six systems on earlier decisions

Start with `make citations` for four invented cases. Two belong to the same family. A document ranked below the cutoff by the first stage cannot enter its reranked list, even if K1 scores it highly. No weights or real decisions are needed.

For your own authorized arrays, use the `family_transfer.py` files above. Add `k2-documents.npy`, a finite two-dimensional little-endian FP16 array of nonzero states, and `k2-offsets.npy`, a little-endian int64 vector of length `number of documents + 1`. The boundaries start at zero and end at the row count. The slice between adjacent boundaries holds one or two consecutive states for that document in catalog order. State width must match `k1-queries.npy`. The study used 31,420 states for 15,729 documents. Do not supply a second query encoder.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 -IB artifact/run_citations.py --directory "$DATED"
```

The scorer promotes K2 states to FP32 and takes the maximum cosine over each document's states. It compares fresh and masked END, both lists reordered by K1, and direct K1 and K2 searches. Exclude the query, its source, banned IDs and decisions on or after the query date. All positives must survive. Rank by descending score, then descending string ID. Keep at most 1,000 per query. Supply at least two query families. Verify row identities, label provenance and model choices separately; equal shapes cannot establish them.

If you already have authenticated rankings, use `python3 -IB artifact/precedent_impact.py measure "$HITS"` instead. Each UTF-8 JSON Lines row needs a unique query `id`, family `group`, distinct nonempty `positive_ids` and a `hits` object. Give `fresh`, `masked`, `fresh_k1`, `masked_k1`, `k1` and `k2` the increasing one-based ranks of their positives in the top ten, or `[]` for no hits. Supply **all** eligible positives in `positive_ids`, including those never retrieved. This route cannot check eligibility, tie order or the scores. Both routes print aggregate JSON and require private inputs. Never publish the case rows.

### Recreate the five-source TRAIN screen

```sh
python -IB artifact/reader_screen.py "$METADATA" --selection "$PRIVATE/selection.npz"
```

Use these four UTF-8 JSON Lines files in their original order. They are **not** the small encoding example. Apply upstream training permissions first. Check that the corpus version, family definitions and document text digests agree across sources.

| File | Required fields per row |
|---|---|
| `dev.documents.jsonl` | `id`, `group`, `text_sha256` (lowercase hex digest of the original UTF-8 text) |
| `dev.queries.jsonl` | `id`, `text` — no judgments needed |
| `train.documents.jsonl` | The document fields above and `source`, `eligible`, `fit_admission` |
| `train.queries.jsonl` | The query fields above and `source`, `eligible`, `fit_admission`, `positive_ids` (complete nonempty list) |

Include `strict_inductive_eligible` for both TRAIN roles when recorded. Use JSON booleans; missing and `null` mean unspecified. `eligible` and `fit_admission` must both be true. Preserve `source_document_id`, `excluded_ids` and `positive_groups` when defined. The screen does not invent a missing exclusion list. A forbidden, unknown or wrong-source positive invalidates the input; never shorten a list to rescue the query.

The first screen drops an entire TRAIN query on an exact ID or normalized-wording match to a DEV query, an explicit restriction, or any restriction or candidate collision in any original positive family. A collision on **any** family member counts, by ID, group or exact text hash. The second screen also requires affirmative eligibility for the query and every member of every such family. Neither proves independence from pretraining.

The optional private output keeps `train_query_ids` in retained order and `train_document_ids` in first-positive order, `sources`, zero-based `positive_indices`, `positive_offsets`, and the boolean query mask `explicit` for the stricter rule. Match these IDs to the corresponding matrix rows before scoring. The screen cannot authenticate your embeddings, answer permissions questions or rule out semantic duplicates.

### Assess the effect of unspecified eligibility

Save the independently authenticated Unicode TRAIN query IDs in feature order as `train_query_ids.npy` in `$FIVE`. The IDs, source, document order, offsets and edges must agree with the selection above. Do not copy IDs out of the selection to simulate this check.

```sh
python -IB artifact/reader_eligibility.py fit "$FIVE" "$PRIVATE/selection.npz"
```

This fits the two paired maps under each rule, without changing DEV. In the study, 10,401 of 38,614 retained queries had unspecified eligibility. Checking every original positive's family removed those queries and 19 more. The remaining 28,194 queries came from three sources. That subset is **not** the earlier 38,033-query fit. Both the sample size and the source mix change. A positive `change` means the first system gained relative to the second under the additional restriction.

### Audit the training pools

These commands read authorized exports, not the constructed experiments. Use a private directory. Verify the source records, split assignments, completed attempts, step sequence and schedule **before** preparing the exports. Do not combine retries or fill missing steps. Preserve the exact string IDs and order from the original records. No embeddings, scores or model files are needed.

```sh
python3 -IB artifact/training_exposure.py measure "$PRIVATE" > "$RUN/exposure.json"
python3 -IB artifact/catalog_contact.py measure "$PRIVATE" > "$RUN/contact.json"
```

For the first command supply four UTF-8 JSON Lines files, each with a newline after every record, and one JSON object. The second command uses the same files plus the last two entries below.

| File | Required contents |
|---|---|
| `documents.jsonl` | Complete admitted TRAIN metadata. Unique `id`, `source`, `group`, `split` equal to `train`. No document text. |
| `queries.jsonl` | Complete admitted TRAIN queries before the document-subset filter: unique `id`, `source`, `split` equal to `train`, `text`, `eligible` true, nonempty distinct `positive_ids`. Retain `fit_admission`, `source_document_id` and `excluded_ids` where recorded. Never include a denied query. |
| `masked.jsonl`, `fresh.jsonl` | One completed retrieval update per line in each arm, in step order. See below. |
| `schedule.json` | `document_ids` (distinct training catalog, no split family), `sources` (source codes), `updates`, `batch_size` and `minimum_pool`. The seed-17 values are 49,147 IDs in five sources, 10,000 steps, 32 queries and at least 128 distinct documents per pool. |
| `spans.jsonl` | One row per completed masked pretraining update: `step` and its `document_ids` in span order. Project from the work journal only after checking each intent against completed work. Do not include an interrupted draw. |
| `catalog.json` | Distinct `candidate_ids`, distinct `target_ids` (one judged document per query in this catalog), `prefix` (9,000), `pretrain_updates` (10,000) and `spans_per_update` (32). `prefix` must precede the retrieval endpoint. The audit refuses a missing or shared judged target. |

Each retrieval update contains `step` (starting at 1), `query_ids` in row order, `document_ids` in column order, `candidate_count`, `effective_assumed_negatives_per_query` in row order, their mean `effective_assumed_negatives`, `positive_mask_sha256`, `allowed_mask_sha256`, `document_token_presentations`, `query_token_presentations`, `leaf_presentations` and `next_update_lr`. The two streams must match on those fields. This audit applies to batches with at least one assumed negative per query. Do not substitute regenerated hashes for missing log fields.

The positive union groups queries within source by Unicode case folding and collapsing whitespace. The program builds this union **before** filtering on complete positive coverage. It retains original positives and checks all in-pool members of the admissible union. It excludes other sources, self, the linked source document, explicit exclusions and unjudged siblings of a known positive family. For `ecthr_pcr` only, supply ISO `date` values on both roles; candidates must precede the query. The seed-17 comparison did not train on this source.

Each mask digest covers the ASCII shape (for example `[32,128]`, with no spaces or newline) followed by the flattened row-major Boolean matrix, most significant bit first. Zero-pad only the end of the last byte. Count assumed negatives **before** combining rows: the same document may be positive for one query and negative for another.

The measurement commands write aggregate JSON to standard output. Keep the results private until cleared. For the study, `replay` reads the supplied counts, not these exports. For a different collection, do not mix study margins with your outputs: the contact replay also expects `overlap.json` from the same population and judgment screen. See [the evidence guide](evidence.md).

### Regenerate the retrieval pools without logs

`make pools` illustrates the sampler on two invented sources. For the original zero-hard-negative policy, prepare **only** `documents.jsonl`, `queries.jsonl` and `schedule.json` from the table above in a separate directory. Keep the original query order and the original order of `document_ids` within each family. Use the complete admitted population, not the later screen for linear fits. No histories, spans, tokens or embeddings are inputs.

```sh
python3 -IB artifact/draw_pools.py generate "$POPULATION" --seed 17
```

The generator uses NumPy 2.2.6 PCG64. It sorts documents by the SHA-256 digest of the UTF-8 family key, stably within families. At each step it draws distinct queries with inverse source-frequency weights. It inserts their required positives first, in query order and sorted by ID within a query, skipping duplicates. For any row still lacking a negative, a coverage step chooses eligible columns, preferring those that cover more uncovered rows. The [sampler](../artifact/draw_pools.py) specifies the permutation and tie order. If necessary it draws the full nominal width without replacement, appends unseen columns and stops at the requested width. Do not shorten this draw to the number of open slots: doing so also changes subsequent batches.

The CLI prints counts, not private IDs. For an authorized comparison, `generate(..., observe=callback)` calls `callback(row, batch, required)` after each step. `row` holds the orders, mask digests and effective negative counts. The first `batch` columns came from required positives, the next `required - batch` from coverage and the rest from random fill. Keep those rows private. Regeneration is a check on the recipe, not a way to reconstruct missing evidence of execution. To check a new collection's margins, use its own `origins.json` and `exposure.json` together with `draw_pools.py replay DIRECTORY`.

### Regenerate masked windows without logs

`make masks` uses invented document lengths. For an authorized collection, put two files in a new directory. This is a separate schedule from the retrieval sampler. No text, query labels, token IDs, vectors, weights or training logs are needed.

- `documents.jsonl`: one admitted document per line, in the order encountered in the feature cache. Give each a unique string `id`, string `source` and family `group`, `split` equal to `train`, and `eligible` and `fit_admission` both true. Supply `counts`, a nonempty array of content-token counts for consecutive chunks. Each is `leaf_content_tokens` except the last, which can contain one to that many tokens.
- `schedule.json`: `seed`, `batch_size`, `leaf_content_tokens`, `mask_span`, `mask_fraction` and `curriculum`. The curriculum is a list of objects with inclusive `until_step` and `span_leaves`, both strictly increasing. Use a width of at least two. Set the chunk capacity from the cache manifest; do not include special tokens.

```sh
python3 -IB artifact/draw_spans.py generate "$LENGTHS" > counts.json
python3 -IB artifact/draw_spans.py replay counts.json
```

For the historical recipe, use NumPy 2.2.6, seed 17, batch size 32, mask span 2 and fraction 0.3. Use width 16 through step 7,500, then 64 through step 10,000. The generator samples one supported source, then distinct families within it. It draws one eligible document per family and a starting chunk that leaves room for the whole window. Sorting the input by ID can change which document is selected. The two phases share one random stream.

The [sampler](../artifact/draw_spans.py) draws mask starts until it has enough distinct targets. Overlaps and the end of the window can shorten a run. `generate(documents, schedule, observe=callback)` calls `callback(step, spans)` with private identifiers, token offsets and masked indices. Do not publish those records. The CLI writes aggregates, not checkpoints or evidence that training executed. Keep new counts separate from `results/reuse.json`.

### Obtaining study inputs

Check [source revisions and access limits](sources.md) before obtaining any inputs. An ordinary download is insufficient to reconstruct the author-held family assignments, training stream, model selections or case exclusions. See [the historical inventory](../experiments/README.md) for what can and cannot be rerun.
