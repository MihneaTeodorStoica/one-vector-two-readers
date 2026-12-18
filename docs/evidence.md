# From reported effects to saved evidence

All scientific outcomes in this snapshot are exploratory. Each comparison is conditional on its supplied documents, queries, judgments and checkpoints. The two retrieval tasks have different targets and are not pooled. A resampled query is not a new training seed. The prospective untouched-test evaluation is specified in [docs/protocol.md](protocol.md); it has not been run.

## Reproduce the three retrieval comparisons

Run this command from the repository root with CPython 3.12. It uses only the standard library and files in this checkout. It works offline and writes nothing to disk.

```sh
python -IB artifact/reproduce.py
```

The [command](../artifact/reproduce.py) prints nDCG@10 scores for each task separately. Higher scores are better. The gap is the first score minus the second, calculated **before** rounding. Counts show how often the first system scores higher, lower or the same. A tie in nDCG@10 does not imply identical lists.

1. **Does masked pretraining help native retrieval?** Compare masked END with fresh END. Both use training seed 17. The command selects each arm's earliest best English MLDR DEV score from the eleven checks in [figures.json](../results/figures.json). It checks that [transfer.json](../results/transfer.json) uses those selections on ECtHR-PCR.
2. **Does the ordering change with the reader?** K1 uses the same single-vector scorer to reorder each arm's own top 1,000. The gap change is the reranked gap minus the native gap. The sign reverses on English MLDR, but not on ECtHR-PCR.
3. **Which segment rule scores higher?** Compare the maximum with the arithmetic mean of the same segment cosines. This is not a comparison with the single root or with a renormalized mean. The maximum scores higher on MLDR and lower on ECtHR-PCR.

**What is recalculated?** For questions 1 and 2 on MLDR, the command uses the first three fields of each `native` and `k1` row in [labels.json](../results/labels.json): frequency, fresh rank and masked rank. It scores the one known positive per query, weights by frequency and recomputes both means, the gap and the three outcome counts. It ignores hypothetical additions to the judgments. The command checks these results against the label audit and the selected depth-1,000 summaries in [prefix.json](../results/prefix.json). It also checks the native means against the selected trajectory points.

**What is archived?** For questions 1 and 2 on ECtHR-PCR, the individual case scores are unavailable. For question 3, [readout.json](../results/readout.json) contains aggregate scores for both tasks. In these comparisons the command subtracts the archived means and checks each gap against the saved difference and the sum of the signed contributions. It checks the outcome counts against the population; it cannot reconstruct them from means. An inconsistent comparison stops the command with a nonzero exit status.

These are development-set point estimates. The command does not train models, run search, reproduce confidence intervals or authenticate the source rankings. Use the detailed replays below to check more of the supplied evidence.

## Replay the detailed analyses

`make verify` compares the supplied TeX table bodies with regenerated ones, including recalculation from the count tables below. The commands below print JSON, except for the table checker, which prints a match summary. Run them from the repository root. Use NumPy 2.2.6 and one BLAS thread for the reference resampling path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -IB artifact/reader_replay.py results/grid.json
python3 -IB artifact/reader_stability.py check results/stability.json
python3 -IB artifact/reader_replay.py results/prefix.json
python3 -IB artifact/prefix_effects.py results/prefix.json
python3 -IB artifact/reader_replay.py results/labels.json
python3 -IB artifact/mechanism_tables.py results paper/mechanism --check
python3 -IB artifact/reader_eligibility.py check results/completeness.json
python3 -IB artifact/pair_order.py replay results/order.json
python3 -IB artifact/checkpoint_choice.py results
python3 -IB artifact/catalog_overlap.py replay results
python3 -IB artifact/training_exposure.py replay results/exposure.json
python3 -IB artifact/catalog_contact.py replay results
python3 -IB artifact/draw_pools.py replay results
python3 -IB artifact/draw_spans.py replay results/reuse.json
python3 -IB artifact/precedent_impact.py replay results
python3 -IB artifact/state_readout.py replay results/readout.json
python3 -IB artifact/packed_reader.py replay results/packed.json
python3 -IB artifact/rank_fusion.py replay results/fusion.json
python3 -IB artifact/resident_cost.py replay results/resident.json
python3 -IB artifact/label_scope.py replay results/label_scope.json --reference results
```

## Count tables

MLDR has one judged positive per query. Rank 1 contributes one to nDCG@10, ranks 2 through 10 contribute `1 / log2(rank + 1)` and all other ranks contribute zero. A count row represents the frequency of a rank pattern, **not** a query ID. The order of patterns in one file does not link them to another file.

| File in `results/` | What the counts preserve |
|---|---|
| `fusion.json` | Each `[count, path]` gives the judged positive's rank for BM25, K2 FP16, their fusion, frozen E5, last-layer E5, and the two E5 lists fused separately with BM25, in that order. Ranks 1–10 remain exact, 11 represents ranks 11–1,000 and 0 means no hit through 1,000. Replaying all seven outcomes together preserves the paired change in the E5 gap. |
| `order.json` | One joint histogram over long documents, **not** over target pairs. Read each `[count, path]` in two blocks: width 16 then 64. Each block gives wins and exact ties for END/root, END/positions and nearest in that order, then the sign of the difference in assignment gain (positions minus root) on the same fresh masks. Each method faces 40 or 760 choices per document. `gain_by_order` counts documents, with gain sign down the rows and order-score sign across columns, both positive, zero, negative. Replay recomputes 11 paired effects and their common band. It cannot reconstruct predicted vectors or the magnitude of the original gains. |
| `completeness.json` | The paired fits only. Each `[count, path]` gives ten original ranks followed by ten from the affirmative-only subset, in the same root order as `mechanism.json`, orthogonal before ridge. Rank bins match that file. All 28 gap and gap-change estimates use the same queries. `mechanism_tables.py` checks the whole shared path distribution against the earlier 35-cell file, not just mean agreement. |
| `mechanism.json` | Five-source reader comparison. A complete row is `[count, path]`, ordered by root (weighted, fresh, END/root, residual/root, END/positions) then reader (direct; paired orthogonal and ridge; shuffled orthogonal and ridge; other-source orthogonal and ridge). Bins 1–100 are exact, 101 denotes 101–1,000, zero denotes deeper. Joint paths retain dependence across all 35 cells. The replay recalculates five metrics per cell, all 49 signed nDCG differences and their common 50,000-draw band. |
| `grid.json` | Five representations × seven readers or controls. Each marginal uses `[rank_bin, count]` with 1–100 exact, 101 for 101–1,000 and zero for absent. The 36 paired tables use `[count, base, challenger]`, retaining 1–10 exactly and merging ranks 11–1,000 into bin 11. The replay checks the marginals against both sides of each pairing. |
| `stability.json` | `[count, path]` across weighted, fresh and masked roots; original then centered coordinates; polar, flipped and three ridge maps in order of increasing penalty. Each path has 30 ranks in the coarser bins. The resampling unit is the whole path, including every reader. The common band covers ten masked-minus-fresh gaps and six differences of those gaps. |
| `prefix.json` | `[count, path]` across the four common checkpoints (1, 1,000, 5,000, 9,000) then the selected pair; native, K1 and BM25; depths 10, 20, 50, 100, 200, 500, 1,000; fresh then masked. Zero means absent from that prefix; 11 means present below rank ten. The 210 entries preserve overlap across all 105 comparisons. The simultaneous band covers the 70 reranked comparisons, not the native gaps. `prefix_effects.py` separates gains from newly covered positives and losses from displacement. |
| `labels.json` | For each of five comparisons: `[count, base_rank, challenger_rank, eligible_rank_pairs]` in the top ten, with zero for absent. Each pair is a single possible additional judgment, even if the same document appears on both sides. Supplied judgments stay fixed. A dynamic program recomputes worst-case bounds under budgets up to 20; the second check permits at most one addition per query. These are hypothetical labels, not human assessments. |

The code checks the reported summaries against these counts. It cannot authenticate the original lists, recover a document or decide whether it was relevant. Fitted-map diagnostics such as singular values require the original vectors.

### Let the other queries choose the checkpoint

[The choice check](../artifact/checkpoint_choice.py) uses the eleven unrounded means in `figures.json` and the joint ranks in `prefix.json`. A checkpoint more than one point behind in **total** native score cannot win on any set of 199. The code keeps an additional 1e-10 guard in total-score units and refuses to proceed if a possible winner lacks ranks. For repeated paths it removes one query, not the whole group. It resolves exact ties in favor of the earlier step and stops on an uncertified near tie.

The `selection` fields give the surviving steps, selection frequencies and smallest excluded deficit. For each reader `full` scores the original selections; `omitted` scores each query with the choices made without it. Neither K1 nor BM25 chooses a checkpoint. Unlike dropping one observation from a fixed-checkpoint mean, this uses all 200 queries in the final average. The folds overlap and the study design already used DEV. This is not a new held-out result or a general correction for selection.

Removing IDs is not a guarantee of anonymity. All 350 joint profiles in `order.json` occur once. They preserve enough information to replay the paired comparisons but carry no document key, text, span offsets or original ordering. Such profiles may still be linkable to other records.

### Remove training matches without dropping a query

[The overlap check](../artifact/catalog_overlap.py) starts from the original selected pair, not from the one-query omissions. The full catalog shares 15,523 IDs with the training pool. The text-hash screen found the same matches. All 200 judged positives remain after removal. The analysis asks what happens when these competitors disappear, not what would happen if the models were retrained.

In `overlap.json`, each reader has separate `[count, path]` rows. The four pairs of rank bins in a path are fresh then masked for the original 1,000, survivors without refill, original 500, and first 500 survivors in native order. Zero means absent; 11 means present below ten. Replay checks the original paired bins against `prefix.json`. These rows are not aligned across readers.

For each arm and reader, `uniform` stores `[count, m, r]`. Delete `m` items uniformly from the 999 alternatives to the positive at rank `r`; zero is absent. Ranks too deep to reach ten are pooled at `m + 11`. Replay computes the exact expected score, not a random draw or a significance test. These margins do not identify which real documents were removed. The [input guide](inputs.md) gives the measurement contract.

### Which training documents count?

The two seed-17 retrieval runs used the same logged pools at the same steps. Count the paired exposure once, **per arm**. The selected steps differ: transfer at 9,000 and fresh END at 10,000. Only the transferred arm also used the masked pretraining spans. The checks below use the original 49,147 training documents, not the smaller population for fitting a linear reader.

[Loss inputs](../artifact/training_exposure.py) reconstructs the positive and allowed matrices in private measurement mode. Two implementations matched both digests for every step and arm, all 40,000 comparisons. This is stronger than comparing mean counts, but cannot prove what the GPU executed. No raw matrices are bundled. `exposure.json` contains candidate-pool and negative-count histograms as `[value, frequency]` and the six disjoint cell counts per source. It counts repeated draws. Percentiles use the first bin whose cumulative frequency reaches the requested fraction. Of 41,372 eligible queries, 254 never appeared. A document with no recorded positive link is **not** known to be irrelevant.

[Catalog contact](../artifact/catalog_contact.py) counts **distinct documents**, not query draws. `contact.json` stores `[count, linked, pretrained, earlier, later]` for documents common to TRAIN and the DEV candidate catalog. The flags record a positive link anywhere in the original TRAIN table and at least one masked span, respectively. Roles accumulate over the first 9,000 and all 10,000 retrieval steps: `absent`, `pool_only`, `positive`, `negative` or `both`. A positive for one query can be an assumed negative for another. Only membership in the final three classes counts as eligible for the loss. `pretrained_only` and `neither` are relative to that criterion, not to entry into a batch. For fresh END ignore pretraining. The replay checks monotonicity and the earlier catalog and label margins; it cannot re-identify which documents appeared or establish how much they influenced the models.

By update 9,000, all 15,523 shared documents had at least one assumed-negative entry in each run. Of the 2,609 linked to a TRAIN query, three never appeared as positives. Thus 12,917 were negative only (12,914 unlinked plus three linked) and 2,606 had both roles. No document changed class by update 10,000. The separate pretraining history contains spans from 1,468 of the matches: 1,173 negative only and 295 in both roles. None of the 200 judged DEV positives matched. These counts describe the recorded inputs, not how the rankings would change under retraining.

### Was a masked target new?

In the seed-17 END/root pretraining run, a position means a document ID and an absolute chunk index. The [window sampler](../artifact/draw_spans.py) counts a window once for each distinct document, start and width, even if its mask changes. `reuse.json` gives the schedule, eligible family counts and totals by source and phase. A source must supply 32 distinct families at that width. At width 64, Natural Questions had only 12. Even among eligible sources, drawing a source uniformly is not the same as drawing a document uniformly.

Read each prediction against **earlier updates**, including those at the previous width. `unseen` means the position never appeared. `context_first` means it appeared but was never hidden. `repeat` means it was already a target, whether or not it was ever visible. The first two counts sum to 186,218 first predictions; 2,613,782 predictions were repeats. Do not sum `phase_targets` across widths: the same position can be a target in both. The 5,661 positions that appeared only as context are not predictions.

The earlier exposure audit counted distinct positions. To check their history, we first generated all draws without the log. We then compared every recorded field and counted earlier uses directly from the saved coordinates. The bundled replay checks aggregate consistency, not individual draws, GPU execution, memorization or relevance. Neither IDs nor coordinates are bundled.

### Where did the assumed negatives come from?

[Pool generation](../artifact/draw_pools.py) uses the seed, admitted TRAIN population and schedule, not the training histories. In a retrospective check we fixed a digest of the generated orders before comparing them to both histories. All 10,000 batches agreed: 320,000 query presentations and 1,280,000 candidate positions per arm. A second implementation using the original coverage procedure also matched the insertion boundaries and final random-generator state. This is one shared stream, not two samples.

`origins.json` distinguishes **columns** from **cells**. The batch's positives supplied 426,100 document columns; explicit coverage added 310 and random fill added 853,590. After masking, those columns supplied 2,643,919, 310 and 5,463,122 assumed-negative query–document cells, respectively. A column can contribute to several queries. `without_fill` counts presentations with no negative from the fill stage, not empty candidate sets. The replay reconciles these counts with `exposure.json` by source. It cannot recover a particular draw or check what the optimizer used.

### How much does a shared precedent matter?

[Precedent influence](../artifact/precedent_impact.py) compares masked minus fresh before and after K1 reranking. `change` subtracts the native gap from the reranked gap **on the same queries**. The gap moves by +0.007884, from −0.011534 to −0.003650. `storage` compares K2 FP16 with K1 FP32 on the entire eligible catalog. It changes precision, aggregation and the number of states together. The original storage interval uses its own draws; it is not one of the three reader intervals.

`precedents.json` records results from 1,960 cases in 1,865 families. For each of 5,087 cited decisions, omit every family with a case citing it and average over the remaining queries. Do not remove the cited decision from the index. `after` is the range of those means; `erased` counts ties or sign changes. No single omission erased any of the four signs. By contrast, `minimum_families` permits a different, outcome-chosen set for each contrast. For the gap change, 21 deliberately chosen families suffice. This is not a probability or a statement about errors in those families.

The [six-system scorer](../artifact/run_citations.py) reproduced all 11,760,000 retained positions, including K2 scored from stored FP16 states. In the earlier five-system check, changing the BLAS thread count changed one FP32 score without changing the order. The external evaluator broke one exact tie differently for reciprocal rank. Neither affected nDCG. The aggregate replay checks the reader margins against `transfer.json`, the paired arithmetic and summary bounds. It cannot rerank cases, infer the network, regenerate the family draws or verify the omission extrema. Shared citations can link almost the entire sample; the family intervals do not resolve this dependence.

### What does the maximum add?

If the segment cosines are 0.8 and 0.2, the mean is 0.5. Taking the maximum adds half their absolute difference, 0.3. A competitor scoring 0.6 on both segments gets no increase. One rule therefore puts the competitor first; the other puts it second. Neither rule knows which document is relevant.

The [readout check](../artifact/state_readout.py) distinguishes the original FP32 root (`root`) from three ways to score the same FP16 states. In `readout.json`, `max-mean` compares the stronger segment with equal averaging. `unit-mean` examines the effect of normalizing the mean of the segment directions. The original root is not necessarily either mean: it pools before the fitted document head.

The first check stopped on a score mismatch. The English shortlist cache used one PyTorch CPU thread for query projection; the earlier exact full-index replay used two. With the same head and batches of 32 (last batch: eight), 19 of 153,600 projected coordinates differed. The one-thread projection changed one of 400,000 saved top-1,000 scores by about 0.00000006. No saved rank or positive score changed. The two-thread projection restored every saved score. That file, rather than an adjusted tolerance, supplies the common English queries. This comparison checks the exposed inputs, not numerical invariance on other machines.

`shared` is the change in normalized discounted gain for positive documents in both top tens. `gained` and `lost` are signed contributions for positives entering and leaving. Their sum with `shared` is the nDCG@10 difference. `common_slots` counts documents, not matching rank numbers, and includes unjudged documents. Wins, losses and ties use unrounded query scores.

Within each task, the same 50,000 resamples apply to all five differences. `halfwidth` is the 95th percentile of the largest absolute departure from the five observed means in a draw. Add and subtract it without clipping. Resample queries for MLDR and whole families for ECtHR-PCR, dividing by the number of cases drawn. This post hoc band does not cover earlier analyses or checkpoint selection. Citation links can still connect groups. Replay checks the margins and arithmetic and regenerates the table; it cannot recover per-query rankings or the resampling distribution from aggregate means.

### What if a positive is missing?

`labels.json` contains rank counts without query IDs for five earlier English comparisons. `label_scope.json` instead contains aggregate **bounds** for five reader differences on each task. The new comparison uses the original M, U, X and R scores above, not the later packed files or timing implementations. Only the English `max-root` contrast is shared with the earlier set.

Each entry in `bounds` is the smallest and largest possible difference in mean nDCG@10 after adding **at most** that many positives to the existing labels. Entry zero is the observed gap. A shared document counts once and affects both rankings. `union` restricts choices to either top ten. `all` also permits eligible pairs outside both lists: these can raise the ideal score even when neither list gains a hit. `pairs` permits multiple additions on a query. `one_per_query` does not. No original positive or explicit negative can be added. In the one English conflict the supplied positive wins.

`min_labels_to_erase_lead` is the first integer budget that allows a tie or reversal, using a tolerance of 1e-12 on the **sum** over queries. It is zero for an original tie. A null value means no crossing by 200. Different extrema and rows can require different assignments. The endpoints are attainable; the numbers in between need not be. These bounds neither estimate annotation error nor give confidence intervals. On ECtHR-PCR a new positive would change the target beyond recorded citations.

With `--reference`, [replay](../artifact/label_scope.py) links all original gaps, populations and overlaps to `readout.json` and recovers the first 21 English maximum-minus-root budgets under both union rules from `labels.json`. It also checks nesting, availability, per-step changes, additivity and the reported first crossings. The aggregates do not suffice to recompute the new optima. That requires [authorized lists or vectors](inputs.md#stress-test-the-judgments) and the original judgments. `D18` and `D19` identify the post hoc calculation and reporting plans. The four `V26` entries distinguish constructed checks, the first calculation, the independent ranking and allocation replay, and the final table check.

### One row per document

The [packing experiment](../artifact/packed_reader.py) asks how much of the previous result survives when search sees only one vector. `M` averages segment cosine scores at query time. `P32` and `P16` average **unit directions** before search, without renormalizing their mean. `R` is the original root cosine. `B32` and `B16` are its pre-normalized controls. The number gives the file precision. The sources differ: the root began in FP32 and the segments in FP16.

In [the results](../results/packed.json), compare `P32-M` first. Every query ties on nDCG@10, yet on the legal task only 210 of 1,960 top-1,000 lists agree in order. `ordered10` requires identical order; `set10` ignores order. `positives_moved` counts judged pairs whose rank changed, assigning rank 1,001 to an absent positive. `max_score_gap` is the largest absolute difference over **all eligible pairs**, not just the returned items.

`P32-B32` and `P16-B16` compare equal output formats. `B32-R` checks the change in root arithmetic. `P16-P32` and `B16-B32` isolate rounding the output row. Raw and file bytes differ by the NumPy header; both precisions use FP32 resident coordinates for scoring. These counts do not measure complete indexes or query time.

The six gaps share a new within-task band, not the earlier five-gap band. We sampled queries or whole families in first-appearance order, weighting cases equally within each draw. We chose this follow-up after seeing the earlier results. Replay checks storage, counts, score tolerances and gap arithmetic and reproduces the [table](../paper/packed/packed.tex). It cannot reconstruct private vectors, rank lists or resamples. See the [input guide](inputs.md#store-the-mean-as-one-vector) for a fresh comparison.

### Without fitted heads

Do you need the trained retrieval projections to see the same ordering? [The comparison](../results/unfitted.json) starts from pretrained GTE features, without retrieval training. `B` is the unit root, `P` the stored mean of segment directions and `X` the maximum segment cosine. Compare `P-B` first and `X-P` second. On English MLDR both differences are positive but the bands include zero. On the selected legal cases the mean beats both alternatives. These are the same directions as with the fitted heads, not a demonstration that the pipelines are equivalent or that fitting cannot help.

`plain` covers the 200 English development queries. `dated` covers 1,960 development cases in 1,865 families, with citation rather than general relevance as the target. Each `gap` is the difference of query-mean nDCG@10 values. Add and subtract `halfwidth` for the simultaneous descriptive band over **these two** differences in each panel. `common_slots` counts documents common to the two top tens, not necessarily at the same rank. `ordered10` and `set10` count queries. The earlier label stress test used fitted rankings; its reversal budgets do not automatically apply here.

We knew the earlier results before fixing this comparison (`D20`) and its reporting rules (`D21`). The six `V27` records cover constructed tests, invented text with the real encoder, historical recovery, new rankings, a second implementation and [table](../paper/unfitted/unfitted.tex) replay. We first recovered all 400,000 original English positions and scores for root cosine and maximum. Changing query arithmetic then changed 188 of 200 search vectors. Even with no top-ten changes from this arithmetic check, the packed root changed 198 top-1,000 positions relative to the original cosine. The two calculations of the **new** rules agreed on all 6,480,000 returned positions and score words. No study text was re-encoded.

The verifier recovered the display and refused both a changed table and an overwrite. It cannot reconstruct private vectors, rankings or the group draws from the aggregate. To measure a fresh collection, [supply authorized judgments and text or blocks](inputs.md#compare-three-readers-without-fitting). The fitted timing experiment below is separate.

### Resident search

[The timing summary](../results/resident.json) covers a full scan for each of the same 200 English development queries, not the earlier 160-query comparison of routing budgets. `B` and `P` use the unit root and the unnormalized mean from `B32` and `P32`. `X` takes the maximum after dividing by segment lengths at search time. `H` takes the maximum after normalizing the segments before search. Compare both: scanning twice as many rows and dividing by lengths are separate costs. Precomputing directions also changes rounding, so `H_minus_X` checks the orders and scores rather than assuming they agree.

`timed` and `warmups` are **per rule**, summed over the four passes. Each `latency` vector gives one value per pass in milliseconds. For `query_median_ms`, take the median across passes for each query, then the median across queries. For a ratio, divide the two per-query medians **before** taking the median over queries. Below one means the first rule was faster by this measure. `passes` inside a ratio gives the median of the 200 paired ratios separately in each process. Do not divide table medians to recover these ratios, treat four passes as 800 independent queries or interpret their range as a confidence interval.

`make verify` checks dimensions, denominators, array accounting, metric and timing constraints, and regenerates the [table](../paper/resident/resident.tex). The exact private clocks, query order and rank lists are not distributed. Checking those observations or reproducing their aggregation requires separate access. [Run a fresh comparison](inputs.md#time-exact-search) to measure a different machine or collection.

**Why the first pass has a review record instead of a success record.** We fixed the four schedules and summaries before timing (`D15` in [the evidence index](evidence.tsv)). The first process wrote the complete timing trace and a separate query-by-query log, then stopped with exit status 1. Its log checker expected a JSON object where the writer used an array. The earlier tests had not exercised this private readback step. We kept both files, the failure and the original code. No timing was replaced.

Before examining the timing results we specified a separate validation (`D16`). A first attempt stopped before analysis because the system journal and kernel formatted the same boot identifier differently. The corrected check requires both canonical spellings of the same identifier. We tested the two readback paths on constructed data, including 108 invalid cases. The review matched all 800 original times, the order and the saved input identities. An untimed calculation reconstructed the rankings. The first process never saved its final host record: we inferred its environment from its command, system log, original qualification run and same-boot recovery. We then ran the remaining three schedules once each. Separate calculations checked the ranks and recomputed all summaries from the four logs and traces.

The original editorial rule required four successful processes. It was **not** met. Before seeing the summaries, we allowed only a complete sweep with a demonstrably later recording failure and independent recovery (`D17`). The nine `V25` entries identify the original files, the rejected check, the incident record, the untimed review, the three later processes, the independent calculation and the table replay. The first four entries do not represent four new measurements. All three plans and the private observations require separate access; the archive includes only the aggregate `N25`. This is a retrospective engineering comparison, not an independent replication or a serving benchmark.

## Summaries and source identities

- [Seed-17 training settings](../experiments/seed17.json) link the completed pretraining parent to the transfer and fresh retrieval runs. The original pairing check compared nine logged fields for 10,000 updates. Its `mask_tensors_reconstructed: false` describes that check, not the later reconstruction above. The CPU example uses a different schedule and different inputs.
- `prediction.json` summarizes eight windows per judged positive and the relation between prediction errors and ranking changes. The analysis averages within each document before comparing documents. The saved stratum sizes, directions and overall averages can be checked; the individual targets and windows are withheld.
- `assignment.json` summarizes a separate label-free sample from the catalog. At each width it stores actual cosine loss, the exact expectation under random target permutation, and their difference. Component identities, exposure, sign counts, paired width changes and band arithmetic can be checked. The bootstrap itself needs the private document-level observations. The long groups reuse documents, not the same masks. The simultaneous bands for this study and for `mechanism.json` are separate and do not adjust for the choice to investigate these questions.
- `transfer.json` reports the two fixed English-trained systems on the previously used ECtHR-PCR development subset. Family resampling needs the original grouped observations. No case-level rows are supplied. The tables check denominators and the contributions of shared and exclusive positives.
- `original-claims.tsv` preserves the earlier receipt field, digest and value for 219 entries. Only 180 matched the six displays addressed by that check; the other 39 are marked outside its scope. `figures.json` contains aggregate trajectories and diagram inputs. `paired-sensitivity.json` holds the earlier fixed-system estimates and intervals. These summaries do not replace the input receipts.
- [Evidence identities](evidence.tsv) map claims to source digests. A repeated identifier means multiple inputs support one analysis. The earlier locators describe the earlier revision; the new table labels are in the current TeX. The final two columns record the author’s verification of all 162 entries on 18 December 2026. This is not an independent audit. [SHA256SUMS](../SHA256SUMS) checks the files actually present here; absent source inputs cannot be checked by this command.

### The other 39 historical entries

`python3 -IB artifact/supplementary_claims.py results` checks the other 39 statements against [separate numeric inputs](../results/supplementary.json) and the original crosswalk. It keeps both timing series distinct: `times` contains `[warmup count, timed count, p50 ms, p95 ms]` for the first three successful processes per dense profile. `lexical` gives wall nanoseconds for each of two visits to each five-query group, not just scoring time. Take the median of the eight group means after averaging visits. Neither series is the later repeat in the main storage table. `cross` gives higher, lower, equal, changed top-ten orders and mean nDCG change. `rank_check` counts matched metric rows and changed top-1,000 orders. For the historical capacity figure we check the ordering of the archived numeric triples, not the location of ink in a PDF.

The first check stopped on a difference between two archived reductions of dense E5 nDCG@10. For the frozen encoder, the fusion record stores `0.5659878691075902`; the original dense record stores `0.5659878691075904`. Both display as `0.565988`. The last-layer scores match exactly. The checker now reports both signed differences and requires equal six-decimal displays **and** absolute differences at most `1e-14` for this cross-run comparison. It still checks original file hashes, re-extracted aggregates and the 39 historical display strings exactly. We did not change either source value.

With separate permission, mount the 21 additional source files read-only, each named by the SHA-256 in `original-claims.tsv` for entries marked `outside six displays; not rendered`. Add `--receipts "$RECEIPTS"` to authenticate those inputs and repeat extraction. Without them the command cannot authenticate the original measurements. The two checks together cover the 219 entries of this particular crosswalk, **not** every claim in the revised paper. Matching a historical estimate does not rerun training or verify its interpretation.

### What changes when a lexical list is added?

The [fusion replay](../artifact/rank_fusion.py) uses the [grouped positive ranks](../results/fusion.json) in N28. D22 fixes the analysis and D23 the reporting scope. Both came after the original English MLDR DEV means were known, before the new paired analysis. The four V28 checks cover the constructed interface, the reconstruction on the original lists, separate arithmetic with exact fractions, and a replay from counts alone. Two earlier disk checks stopped before tests or study access: a directory listing could not prove that the protected caches were empty, and a host wrapper could not perform the mapped check. The accepted check ran in a separate user service and counted all three directories.

We used the same 200 queries, 200,000 candidates and one judged positive per query. The two calculations agreed on all 1,400 positive-rank outcomes from 800,000 source positions. Every original comparison matched its own archive. This does not erase the earlier frozen-E5 difference between archives described above. No encoder, lexical index or relevance assessment was regenerated.

For each query we take four nDCG@10 contrasts: (1) BM25 with K2 FP16 minus BM25, (2) last-layer minus frozen E5, (3) the same gap after fusing each with BM25 and (4) contrast 3 minus contrast 2. A zero in the last row means the *gap* is unchanged; neither list has to be unchanged. The change is positive on 18 queries, negative on 14 and zero on 168. It is not a comparison of the last-layer fusion with BM25 alone. Both E5 fusions score below BM25.

The program orders distinct paths lexicographically and samples their counts from a multinomial with 200 trials and probabilities equal to the observed frequencies divided by 200 (NumPy 2.2.6, PCG64 seed 20261218). All four contrasts share each draw. Among 50,000 draws the linearly interpolated 95th percentile of the maximum absolute centered deviation gives a common half-width of 0.039312. The bands are not clipped. Separate numerical reductions differed in the width and all eight endpoints by at most 2.1 × 10⁻¹⁷, below the specified 10⁻¹² tolerance. All rank codes and sign counts agreed. Regenerating a table or checking its bytes repeats the same stream; it does not add observations.

The [input guide](inputs.md#fuse-two-saved-rankings) distinguishes unlabelled fusion, a paired analysis of lists you supply and replay of the [table](../paper/fusion/fusion.tex). The 101 distinct paths do not retain query order or IDs, but 85 occur just once. The author reviewed these counts for release. Removing query identifiers does not rule out linkage to other records. They can reproduce the contrast table, not the original lists, tie decisions, eligibility checks or general-purpose rank metrics. The bands condition on these selected systems. They do not address reuse of DEV, alternative fusion rules, training seeds, incomplete judgments or costs of running both systems.

The [supplement](../paper/supplement.pdf) specifies selection, uncertainty, numerical controls, failed or incomplete comparisons and the limits of the prior replay. The [input guide](inputs.md) describes the separate operations that require data or trained weights.
