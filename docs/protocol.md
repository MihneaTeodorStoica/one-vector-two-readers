# Prospective confirmatory evaluation protocol

**Version:** 1.0  
**Frozen:** 18 December 2026  
**Status:** prospective plan; not preregistered with an independent registry; no test evaluation has been run.

This protocol fixes the primary confirmatory evaluation for the three-reader result. It does not convert the development-set analyses in the paper into confirmatory evidence. Any change after this date must be recorded in a dated amendment before test judgments are accessed. Report the original and amended plans together.

## Question and estimand

On the official English MLDR test queries and full English candidate corpus at the pinned revision in [`docs/sources.md`](sources.md), does scoring each document by the maximum of its two segment inner products produce higher nDCG@10 than scoring it by their arithmetic mean?

The estimand is the mean paired, per-query difference `nDCG@10(max) − nDCG@10(mean)` over every eligible official test query. Use binary relevance, the source qrels, and the same complete candidate corpus for both readers. The unit of inference is the query. The primary contrast is two-sided; report its point estimate and paired 95% confidence interval. A result is evidence for a positive difference only if the interval is wholly above zero. Do not select a threshold or change the endpoint after seeing test results.

The whole-document unit root versus the segment-mean reader is the sole secondary contrast. Report it with a paired interval and Holm-adjusted p-value together with the primary contrast; do not promote it to primary if the primary result is inconclusive. Other outcomes, including ranking turnover, latency, approximate retrieval and decoder transfer, are descriptive unless covered by a separately frozen protocol.

## Data and access gate

1. Use only the English MLDR official test split, official test qrels, and the full English candidate corpus from the exact pinned revision recorded in `docs/sources.md`. Do not substitute a mirror, rebuild the split, combine split files, or use development judgments as test labels.
2. Before opening test qrels, record SHA-256 digests for every input file, exact split identifiers, query/document counts, unique IDs, missing qrel targets, and the deterministic query/document ordering. Make this inventory public without query text or judgments. A second person should hold the qrels and release them only after the code, model revision, and input inventory are frozen. If independent custody is unavailable, state that fact and treat the analysis as unblinded.
3. Check exact normalized-text and identifier overlap between test queries and every training/evaluation source actually used for the selected model or checkpoint. Record overlap counts before evaluation. Do not remove rows based on scores, ranks, or relevance outcomes. If test judgments, test-derived labels, or test queries entered training or checkpoint selection, stop and do not call the result confirmatory.
4. Review the current source-provider terms and the ECHR and dataset access limits in `docs/inputs.md` before obtaining files. A public revision does not grant permission to download or redistribute restricted material. Keep private data, judgments, vectors, and model files outside the public checkout. If the official test split or lawful access is unavailable, do not replace it with a development split.

## Frozen readers and scoring

Use the pinned GTE-ModernBERT-base checkpoint and the existing document/query encoding and segmentation rules described in the paper and `docs/inputs.md`. Record the checkpoint and tokenizer file digests, software versions, hardware, precision, and every inference option. No retraining, fine-tuning, query-specific fitting, or test-time adaptation is permitted.

For each test query, encode it once. For each candidate document, use the same two unit-length segment vectors for both readers. Apply the same query vector and inner-product implementation:

- **Root:** unit-normalized whole-document vector, scored by inner product.
- **Mean:** arithmetic mean of the two segment inner products. Implement it with one unnormalized stored mean vector and one inner product; do not normalize that mean.
- **Maximum:** the larger of the two segment inner products.

The primary contrast is maximum minus mean. The secondary contrast is mean minus root. Do not alter segmentation, add a segment bypass, normalize the mean, change candidates, or tune a scorer after test access. Missing, invalid, or zero-length inputs follow the existing documented eligibility rules; publish all exclusions and reasons before unblinding.

## Evaluation and uncertainty

Evaluate every eligible test query against the complete candidate set with exact scoring. Sort by descending score and break exact ties by ascending document ID. Compute binary nDCG@10 using the standard logarithmic discounts and an ideal ranking from the supplied qrels. Unjudged documents have zero gain under this binary-qrel metric. Queries with no judged relevant candidate remain in the denominator and score zero; report their count.

Use a paired nonparametric bootstrap over queries with replacement, 10,000 replicates, and NumPy PCG64 seed `20261218`. In each replicate, use the same sampled query indices for both readers and recompute the mean paired difference. Report the percentile 95% interval, the observed mean difference, median paired difference, win/loss/tie counts before rounding, and the complete per-query paired metric file in a lawful, access-controlled location. For inferential p-values, use a two-sided paired sign-flip randomization test on the per-query differences with 100,000 random sign assignments, PCG64 seed `20261219`, and the plus-one correction; this tests the sharp null that reader labels are exchangeable within queries. Holm-adjust the two p-values. Give unrounded values to the analysis code; round only for display. If a bootstrap replicate has an invalid denominator or metric, fail rather than silently dropping it.

Publish the code and a test-independent smoke test before unblinding. After a successful run, publish permitted aggregate outputs, the input digests, an amendment log, and the exact command. Do not publish restricted queries, qrels, case text, case-level judgments, or embeddings.

## Interpretation limits

The primary result is one model, one language, one benchmark, and a synthetic-question test set with sparse judgments. It does not establish performance on natural search logs, other languages, other encoders, legal retrieval, or future queries. Test-set reuse after release ends its confirmatory status for subsequent analyses. The current development-set results remain exploratory, irrespective of this protocol.
