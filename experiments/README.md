# Controlled experiment inventory

For a runnable training example and the fixed-input evaluators, start with [the input guide](../docs/inputs.md). This page describes the **historical** producers. A command shown here identifies an original invocation or a stock interface; it does not supply the private inputs or prove that the historical runtime can be recreated. The [claim register](../results/original-claims.tsv) identifies archived aggregates. Incomplete invocation records are marked below.

Use a disposable checkout under authorized scratch. Set `PYTHON` to the author-supplied interpreter in the matched read-only runtime and set `PYTHONPATH` to the checkout's `src` and `studies/phase2` roots, plus the applicable evaluator dependency overlay. Preserve exact config and archived input bytes; meet any path bindings with process-private read-only mounts and a fresh scratch output tree. Do not write to old run roots. A changed path, runtime, fresh index, or resumed state can change output identities. Do not bypass identity or authorization checks. New training, native DEV scoring and timing on the original inputs require separate authorization.

| Receipt anchors | Included producer or component | Bound scope and access limit |
|---|---|---|
| `COHORT.*` | `modern_cli.py`, `analyze_modern_curve.py`, `analyze_modern_cohort.py` | Eight frozen GTE arms at 50,000 updates. Child argv and saved curve/cohort argv bound; original host controller and predecessor state author-held. |
| `MASK.FIT/DOSE`, `ROOT.*`, `MASK.NEW_FIT/STATUS/WALL` | Masked END/last-visible trainers, root-use and comparison sources | Last-visible child and root-use invocation bound. The END launcher lacks a historical self-hash; the END/last-visible comparison lacks argv. Later SCI comparators and the partial pooled-root run remain host-bound TRAIN evidence. |
| `MASK.TRANSFER/STEP/MATCH/CLOCK` | Transfer dispatchers and `compare_masked_fresh_end.py` | Masked arm and selected paired-analysis argv bound. Fresh END trainer argv is missing; sealed config and dispatcher bytes are bound. The retrospective same-step wrapper and runtime archives remain author-held. |
| `FUTURE.*` | `pretrained_native.py` and its source closure | Fixed flat/tree DEV diagnostic source matched; successful original argv not captured. The later linear fits are a different experiment; see [evaluate_grid.py](../artifact/evaluate_grid.py). |
| `E5.1`–`E5.5` | Compact, batched, scientific-storage, and released native producers | Frozen/last-layer training and native commands bound. Full weighted/flat service commands were host-bound; bare stock parsers are not replacements. Released producer and visible runtime match; successful original argv missing. |
| `E5.CI.*`, `E5.EXPOSURE.*`, `E5.FUSION.*` | Endpoint and pool analysis components; [paired fusion replay](#saved-rankings-and-lexical-fusion) | Historical paired resampling commands are bound but their fixed-layout scripts and lists are author-held. Exposure and matched-fusion original argv/runtime bindings are incomplete. The new joint bands use the same rankings. |
| `LEGAL.*` | `train_native.py`, legal preparation and analysis sources | Original child argv bound for seeds 17/29/43 on reserved legal DEV. Separate custody and historical runtime required. Three-seed synthesis outer argv and additional runtime pins are missing; analysis source alone is not a replay. |
| `STATE.0`–`STATE.6`, `NOHEAD.*`, `CROSS`, `LENGTH` | `state_budget.py` | Exact state builder and DEV evaluator, including no-head scoring components. Paired no-head report, rank comparisons, and length analyzer remain author-held fixed-layout programs. |
| `SERVE` | `experiments/serving/dev-latency.py` | Exact timing worker; original host wrappers and timing assets author-held. No query encoding or authentication/mmap time is counted as search. |
| `BM25`, `BM25.SEARCH`, `FUSION` | `lexical.py`; source-only `experiments/serving/stock-design/`; `rank_fusion.py` | Exact BM25 build/DEV score. Live lexical comparison needs its author-held input mount map and launcher. The portable tool implements the saved-list BM25+K2 rule, not a live hybrid. |

For the storage comparison on a new small collection, [state_controls.py](../artifact/state_controls.py) reproduces the partition and maximum-cosine rules without the historical loaders, fitted heads or index files. [The input guide](../docs/inputs.md) distinguishes actual coordinate use from total storage. This command does not estimate the timing of the historical search implementation.

To search new documents without labels or fitting, [start with plain text](../docs/inputs.md#search-your-own-text). [The text adapter](../artifact/search_text.py) uses the frozen GTE encoder and token-weighted whole blocks, then averages one or two segment directions. It does not use a historical checkpoint. This is a working example of the mean score, not a reproduction of historical effectiveness, index size or latency.

### Seed-17 END comparison

[The machine-readable recipe](seed17.json) contains the numerical settings from the completed masked pretraining run and the two retrieval runs. The supplement explains the three schedules. Each `resolved_sha256` identifies an author-held record, **not** a bundled configuration to execute. The recipe drops local paths, private row identities, output locations, authorization and recovery state. Its source hashes identify the corresponding included producers. The two retrieval arms have matching initial heads and recorded input streams; the masked arm also pays for pretraining. The 38,033-query fit of a linear reader is a later analysis, not the training population for this pair.

To follow one paired fit through both samplers, run `make sampled`. The [scaled runner](../artifact/run_sampled.py) fits a masked predictor, transfers its composer, and trains both retrieval models with the same ordered pools and actual positive and allowed masks. It reports separately the first best checkpoint for each model and the common final update. The [input guide](../docs/inputs.md) gives the smaller architecture, shortened schedules and optional input files. This is a new CPU demonstration, not a reconstruction of a missing command or historical score.

### What the two runs saw

The [label audit](../artifact/training_exposure.py) reconstructs the recorded query-by-document masks. The [catalog audit](../artifact/catalog_contact.py) follows documents shared with DEV through the completed pretraining spans and paired retrieval batches. Both consume authenticated exports, not model weights or scores. The [input guide](../docs/inputs.md) gives their file contracts. The included counts can reproduce the summaries but cannot authenticate historical training. The original recipe still describes exactly the earlier, narrower stream comparison.

The [sampler](../artifact/draw_pools.py) starts one step earlier. With authorized TRAIN metadata and seed 17 it generates the intended 10,000 retrieval batches **without** reading either history. We fixed the generated orders before comparing them with both saved runs. The pool contents, labels and effective negative counts agreed at every step. This retrospective comparison neither executes training nor establishes that any unjudged document is irrelevant. `make pools` illustrates the rule with invented data.

For masked pretraining, the [window sampler](../artifact/draw_spans.py) needs document lengths, source and family membership, the admitted order and the schedule. It does not need vectors or retrieval labels. We generated the seed-17 END/root sequence without reading the log, then matched all 320,000 windows, including target locations and token boundaries. `make masks` demonstrates it on invented inputs. The [aggregate replay](../docs/evidence.md) distinguishes a new target from a new position: at width 64, just 686 of 18,109 first-time targets had never been sampled as context.

### Fixed segments, different readers

`make readout` and `make states` answer different questions. The [fixed-state scorer](../artifact/state_readout.py) starts **after** indexing. It keeps both stored states and the query projection unchanged while replacing maximum similarity with a mean or a cosine against the mean direction. It also scores the separate single-root baseline. The [input guide](../docs/inputs.md) gives the six required files. Neither the three scoring rules nor their query and family resampling require a new fit. This diagnostic is not a storage or serving benchmark.

`make packed` then asks whether a search engine must keep both segments. The [one-row comparison](../artifact/packed_reader.py) writes the mean of the segment directions and a matched unit-root control at two precisions. It reopens each file and uses an inner product. The example includes exact cancellation. Compare `P32-M` to check precomputation, `P16-P32` to check rounding and `P16-B16` to compare equal-size outputs. The [saved aggregates](../results/packed.json) describe a separate post hoc check on the earlier DEV panels, not performance on new queries.

To retrieve documents rather than evaluate a labeled collection, use `make search` and [the separate build and search steps](../docs/inputs.md#search-without-judgments). The [search tool](../artifact/search_packed.py) reuses the mean and inner product above with just one file of coordinates. It does not supply a text encoder or reproduce the comparison without judgments.

For a paired cost comparison, `make resident` uses the same queries and tie rule for a single root, the precomputed mean and two implementations of the maximum. [The measurement commands](../docs/inputs.md#time-exact-search) separate setup from scoring, sorting and returning up to 1,000 row positions. Compare `P/H` with `P/X`: only the latter includes division by stored segment lengths at query time. Check `H_minus_X` for the effect on ranks. This is a separate full scan, not a repeat of `SERVE` or a measurement of a running service.

### No retrieval training

`make unfitted` starts from block vectors, before pooling or projection. A root weights each block by its token count. A mean first pools **within** each segment, then gives the segment directions equal weight. A maximum instead picks the best segment for each query. A long and a short segment can point in opposite directions: the root can favor the long segment, the mean can cancel, and the maximum can favor either one.

The [comparison](../artifact/unfitted.py) uses one query vector and one eligible set for all three rules. [Run it on your own text or cached blocks](../docs/inputs.md#compare-three-readers-without-fitting) with binary development judgments. This route needs no retrieval heads or training labels. It does not isolate a training effect: the encoder itself was pretrained, and the root and segment calculations also differ in precision and arithmetic.

### Missing positives at fixed ranks

`make judgments` reproduces the supplement's two-query counterexample: changing the ideal score for one query can reverse the mean difference without changing either ranking. The [sensitivity calculation](../artifact/label_scope.py) can use [existing lists or the original vector scorer](../docs/inputs.md#stress-test-the-judgments). It optimizes the placement of additional positives separately for each pair of readers. No vector, rank, existing label or selected checkpoint changes. This is a stress test, not a new annotation study. An uncited decision assigned a positive label in this calculation does not become an observed citation.

### Dated retrieval and shared citations

`make citations` scores six systems on constructed cases. The [dated scorer](../artifact/run_citations.py) also accepts authorized arrays from fixed END systems and single- and two-state indexes. The first stage restricts each reranker to its own eligible shortlist. The [influence analysis](../artifact/precedent_impact.py) compares the reader gaps on the same queries, then drops whole families citing each precedent in turn. It can start from authenticated hit positions instead of vectors. See the [input guide](../docs/inputs.md) for both routes. Neither reconstructs the original encoder, selects new checkpoints or supplies previously unseen cases.

### Additional frozen controls

The [catalog prediction](../artifact/catalog_assignment.py) and [reader comparison](../artifact/mechanism_readers.py) use the completed seed-17 END/root, residual/root and END/positions predictors. The last-visible decoder only participates in prediction. The contextual predictor reconstructs from per-position states; its ranking representation is still a **single END vector**, not the set of hidden states. No pooled/root partial, retrieval-trained weights or second seed are substituted. The controls use the same original evaluation axes. They do not form a new independent test.

The [population screen](../artifact/reader_screen.py) reconstructs the five-source TRAIN link order. [Eligibility sensitivity](../artifact/reader_eligibility.py) compares paired-map fits on that population and the subset with affirmative flags. This restriction applies only to fitting a new map. It cannot change which articles a frozen model has already seen. The [source inventory](../docs/sources.md) gives input revisions and terms; the [input guide](../docs/inputs.md) gives the array and metadata contracts.

## Saved-run analysis, not new training or DEV search

From the isolated checkout root, with the frozen GTE run reports, exact predecessor and archive bindings, and ordered cohort plan supplied by the author:

```sh
"$PYTHON" studies/phase2/analyze_modern_curve.py \
  --run "$AUTHORIZED_RUN" --expected-step 50000 --output "$SCRATCH_CURVE" \
  --tool-sha256 e93558bfdedd367b9f5c08429dd8896d68a54a51baca8aa8d17da2c516b2c34e
"$PYTHON" -B studies/phase2/analyze_modern_cohort.py \
  --science-plan "$AUTHORIZED_PLAN" \
  --science-plan-sha256 6dcc14066e03f3e1df015bdc673d6bc9c32ab9918a3e4c831173ab8ec8b8e477 \
  --tool-sha256 34276ebf3b827b846c357177248b58bd3b1d77a4c9818bafc166438963c09336 \
  --output "$SCRATCH_COHORT" "${CURVE_ARGS[@]}"
```

Run the curve analyzer separately for each authorized arm. `CURVE_ARGS` is eight ordered `--curve`/path pairs from the exact cohort plan. Use CUDA-hidden single-thread settings from the receipt. Each call writes a fresh JSON report. `compare_masked_fresh_end.py --declaration-pin` takes the original JSON pin for two selected run records, their exposure streams and initial heads; it writes the report at the declaration-bound scratch path. It does not make the arms clock-matched. With separately authorized TRAIN tensors and a fixed checkpoint, `analyze_masked_root_use.py --declaration-pin` writes the declaration-bound root diagnostic and cell reports. This computes a TRAIN diagnostic, not retrieval.

### Saved rankings and lexical fusion

[The fusion tool](../artifact/rank_fusion.py) works without training. Use `make fusion` for a constructed example. To regenerate the four contrasts, paired sign counts and simultaneous bands from the [saved count table](../results/fusion.json), run `python -IB artifact/rank_fusion.py replay results/fusion.json` in the repository root. Add `--check paper/fusion/fusion.tex` to compare the typeset numbers. For two unlabelled rankings or a complete matched analysis on your own DEV lists see the [input formats](../docs/inputs.md#fuse-two-saved-rankings).

The archived BM25, K2 FP16 and E5 lists are not distributed. The new comparison uses those same rankings, not new scores or judgments. Neither the portable command nor an aggregate replay supplies missing historical commands, rebuilds a lexical index or measures a live two-retriever service. No deployment rule was chosen on this evidence.

## CPU index build and native DEV scoring

With the original material authorized, use these stock entry points from a scratch checkout. Configs must name fresh scratch outputs under the producer's accepted tree. A fresh index manifest is a new artifact; score against its own identity, not the archived manifest hash.

```sh
"$PYTHON" -B studies/phase2/state_budget.py index --config "$AUTHORIZED_STATE_INDEX_CONFIG"
"$PYTHON" -B studies/phase2/state_budget.py evaluate --config "$AUTHORIZED_STATE_DEV_CONFIG"
"$PYTHON" -B studies/phase2/lexical.py build "$AUTHORIZED_BM25_BUILD_CONFIG"
"$PYTHON" -B studies/phase2/lexical.py score "$AUTHORIZED_BM25_DEV_CONFIG"
```

State `index` takes one resolved profile, the selected checkpoint, and exact native document features; it writes an index manifest and its bound files. State `evaluate` uses an existing authenticated index, exact DEV queries, judgments and query features; it writes DEV metrics and rankings. It does not need to rebuild the index. The no-head arms use the corresponding distinct configs, not the learned-head config with guessed flags. BM25 `build` uses the full authorized English MLDR candidate table and writes a sparse index and manifest; `score` uses that identity and the native DEV axis and writes ranks, scores, metrics and a receipt. The historical state sweep used stock APIs in a recorded batch, not the literal CLI calls above. The original BM25 commands used `build` and `score` as shown.

The state/lexical runtime records CPython 3.12.14, NumPy 2.2.6, Torch 2.7.1+cu126, ir_measures 0.4.3 and pytrec_eval_terrier 0.5.11. BM25 additionally needs SciPy 1.15.3, BM25s 0.3.16 (code-map SHA-256 `a9cff6779ad1431dc9a5ebb992f061734c0d2dac2a286d9c5fe10e3c54145481`), and PyStemmer 3.1.0 (extension SHA-256 `8505cd32edc643a5a9947a233e810a2b6b245d36cc5411f52345372958b2fb3e`). The lexical overlay must not shadow the pinned numerical runtime. These are existing runtime identities, not an install prescription.

## New training and E5 endpoint evaluation: command identities only

The command forms below are not admission. `*_PIN` arguments are exact author-supplied pin JSON strings, not unverified paths or fabricated grants. Configs, declarations, masks, split reports, caches, model snapshots, recovery/selection objects and output roots are author-held.

| Original child entry point and arguments (after `"$PYTHON"`) | Role and output |
|---|---|
| `studies/phase2/modern_cli.py --config "$AUTHORIZED_CONFIG" --stop-after 50000 --resume` | Last phase of the original frozen GTE schedule; requires the exact durable predecessor for each arm. Writes the child's checkpoint/selection/exit artifacts under admitted scratch. Not eight fresh starts. |
| `-B studies/phase2/masked_last_decoder.py --config-pin "$CONFIG_PIN" --grant-pin "$GRANT_PIN" --attempt-id "$ATTEMPT_ID"` | Last-visible TRAIN producer; writes the admitted TRAIN run artifacts and selection. |
| `-B studies/phase2/local/campaign_configs/masked_chunk_v1/native_transfer_v1/dispatch.py train --config-pin "$CONFIG_PIN"` | Masked-to-native training worker; output is the distinct native training run and its DEV selection. Keep the original module-relative entry path and Phase2 import root. |
| `-B studies/phase2/encoder_compact.py train --config "$AUTHORIZED_CONFIG" --grant "$GRANT" --grant-sha256 "$GRANT_SHA256"` | Frozen (distinct `--stop-after 200` then `--resume`) or last-layer (own config) E5 adaptation. Writes checkpoints, selection and training receipts. The two arms have distinct authorized input bindings. |
| `-B studies/phase2/encoder_compact.py native-dev --config "$AUTHORIZED_CONFIG" --grant "$GRANT" --grant-sha256 "$GRANT_SHA256"` | Frozen E5 native DEV evaluator. The admitted successful continuation used the exact prior partial index. Writes the index/evaluation and its summary. |
| `-B studies/phase2/encoder_compact_native_batched.py native-dev --config "$AUTHORIZED_CONFIG" --grant "$GRANT" --grant-sha256 "$GRANT_SHA256"` | Last-layer E5 batched native DEV scoring with the exact wrapper and bound inner config. Not the host-service command for the two full arms. |
| `studies/phase2/train_native.py --config "$AUTHORIZED_LEGAL_CONFIG"` | One separately authorized legal DEV training seed, with the original eligible precedents, weighted configuration and native selection contract. Writes the training run and its DEV selection. |

Frozen GTE records NumPy 2.2.6 and Torch 2.7.1+cu126 with additional installed-file pins. The masked, E5 and legal receipts require their own runtime and guard bindings; the smoke runtime is not a replacement. Full E5 retains scientific host guards by design. The successful released reference, E5 exposure/fusion and legal synthesis do not get inferred command lines. The legal population is distinct from MLDR: only explicitly dated precedents strictly earlier than the query are eligible. Case texts, model weights, raw predictions, and real training scratch are not in this checkout.

## Hardware-dependent timing

`"$PYTHON" -B experiments/serving/dev-latency.py "$PROFILE" "$REPEAT"` uses the stock profiles `k1_fp32` and `k2_fp16` and repeat identifiers `1`, `2`, `3`. It requires an authorized scratch copy and exact author-held summary at the stock relative location, authenticated prebuilt state indexes, DEV receipts and query features, an admitted CUDA-hidden two-CPU process, and the bound Torch/NumPy runtime. It emits one JSON timing record to stdout; preserve the distinction between load, projection and search. A different machine does not reproduce the archived durations. No portable launcher is supplied for the live lexical comparator or the historical fixed-layout rank analyses. Source snapshots with no safe help branch were parsed statically, not executed.

This inventory covers the experiments reported in the paper. It excludes later training blocks, private launch and recovery tooling, confirmation data and the earlier QASPER/BRIGHT cohorts. Neither the new fixed-input analyses nor the scaled example replaces a missing historical command.
