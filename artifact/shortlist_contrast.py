"""Compare two shortlists with one binary positive per query, using only rank counts.

Input JSON: {"depth": 20, "rows": [[2, 0, 3], [1, 1, 12]]}. Each row is
[count, base rank, challenger rank]; zero means absent from that shortlist.
"""

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from math import fsum, log2
from pathlib import Path


_DRAWS = 50_000
_SEED = 20261216
_DISCOUNTS = (0.0, *(1.0 / log2(rank + 1) for rank in range(1, 11)))
_STRATA = {
    (True, True): "both",
    (True, False): "base_only",
    (False, True): "challenger_only",
    (False, False): "neither",
}


def _histogram(rows, depth):
    """Fold duplicate cells and order them lexicographically by (base, challenger)."""
    if not isinstance(rows, Iterable):
        raise ValueError("rows must be an iterable of rank-count triples")
    counts = Counter()
    for i, row in enumerate(rows):
        if not isinstance(row, Sequence) or len(row) != 3:
            raise ValueError(f"row {i}: expected [count, base_rank, challenger_rank]")
        count, base, challenger = row
        if type(count) is not int or count < 1:
            raise ValueError(f"row {i}: count must be a positive integer")
        for rank in (base, challenger):
            if type(rank) is not int or not 0 <= rank <= depth:
                raise ValueError(f"row {i}: ranks must be integers in [0, {depth}]")
        counts[base, challenger] += count
    if not counts:
        raise ValueError("rows must contain at least one query")
    return sorted(counts.items())


def _ndcg(rank):
    return _DISCOUNTS[rank] if rank <= 10 else 0.0


def _arm(cells, axis, n):
    return {
        "ndcg10": fsum(k * _ndcg(ranks[axis]) for ranks, k in cells) / n,
        "recall": sum(k for ranks, k in cells if ranks[axis]) / n,
    }


def _totals(pairs):
    return (
        fsum(k * ndcg for k, ndcg, _ in pairs),
        sum(k * recall for k, _, recall in pairs),
    )


def _bootstrap(pairs, n, draws, seed):
    """Resample queries at fixed ranks, sharing each multinomial draw across metrics."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(seed))
    probabilities = np.array([k / n for k, _, _ in pairs])
    effects = np.array([(ndcg, recall) for _, ndcg, recall in pairs])
    samples = np.empty((draws, 2))
    # Bound temporary count matrices even when nearly every rank pair is unique.
    batch = max(1, min(1024, 1_000_000 // len(pairs)))
    for start in range(0, draws, batch):
        block = samples[start : start + batch]
        weights = rng.multinomial(n, probabilities, size=len(block))
        np.einsum("ij,jk->ik", weights, effects, out=block)
    samples /= n
    bounds = np.quantile(samples, [0.025, 0.975], axis=0, method="linear", overwrite_input=True)
    return {
        "draws": draws,
        "seed": seed,
        "ndcg10_ci95": bounds[:, 0].tolist(),
        "recall_ci95": bounds[:, 1].tolist(),
    }


def analyze(rows: Iterable[Sequence[int]], depth: int, *, draws: int = _DRAWS, seed: int = _SEED) -> dict:
    """Report challenger minus base on paired [count, base_rank, challenger_rank] rows.

    Recall uses the supplied depth; nDCG@10 scores absent and below-cutoff hits
    as zero. Each stratum contributes its sum divided by the *full* query count.
    Bootstrap intervals are paired empirical percentiles, conditional on the
    rankings. The nDCG leave-one-query-out range is null for a single query.
    """
    for name, value in (("depth", depth), ("draws", draws)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    cells = _histogram(rows, depth)
    n = sum(k for _, k in cells)
    pairs = []
    groups = {name: [] for name in _STRATA.values()}
    outcomes = {"wins": 0, "losses": 0, "ties": 0}
    for (base, challenger), count in cells:
        ndcg = _ndcg(challenger) - _ndcg(base)
        recall = int(challenger > 0) - int(base > 0)
        pair = (count, ndcg, recall)
        pairs.append(pair)
        groups[_STRATA[bool(base), bool(challenger)]].append(pair)
        outcome = "wins" if ndcg > 0 else "losses" if ndcg < 0 else "ties"
        outcomes[outcome] += count

    strata = {}
    for name, group in groups.items():
        ndcg_sum, recall_sum = _totals(group)
        strata[name] = {
            "n": sum(k for k, _, _ in group),
            "ndcg10_contribution": ndcg_sum / n,
            "recall_contribution": recall_sum / n,
        }

    ndcg_sum, recall_sum = _totals(pairs)
    loo = None
    if n > 1:
        # Removing the largest single-query effect gives the smallest mean.
        largest = max(d for _, d, _ in pairs)
        smallest = min(d for _, d, _ in pairs)
        loo = [(ndcg_sum - largest) / (n - 1), (ndcg_sum - smallest) / (n - 1)]
    return {
        "n": n,
        "depth": depth,
        "base": _arm(cells, 0, n),
        "challenger": _arm(cells, 1, n),
        "delta": {"ndcg10": ndcg_sum / n, "recall": recall_sum / n},
        "ndcg10_outcomes": outcomes,
        "strata": strata,
        "bootstrap": _bootstrap(pairs, n, draws, seed),
        "ndcg10_loo": loo,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", metavar="FILE", type=Path)
    parser.add_argument("--draws", type=int, default=_DRAWS)
    parser.add_argument("--seed", type=int, default=_SEED)
    args = parser.parse_args()
    try:
        with args.file.open(encoding="utf-8") as source:
            data = json.load(source)
        if not isinstance(data, dict) or not {"depth", "rows"} <= data.keys():
            raise ValueError("expected a JSON object with depth and rows")
        result = analyze(data["rows"], data["depth"], draws=args.draws, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
