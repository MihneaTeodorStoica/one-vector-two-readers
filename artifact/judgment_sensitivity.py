"""Stress-test a paired nDCG@10 difference against missing binary positives."""

import argparse
import json
from math import fsum, isfinite, log2
import os
from pathlib import Path


DISCOUNTS = tuple(1 / log2(r + 1) for r in range(1, 11))
MAX_LABEL_BUDGET = 1000
SUM_TOLERANCE = 1e-12


def _ideal(count):
    return fsum(DISCOUNTS[:count])


def _check_budget(budget):
    if type(budget) is not int or not 0 <= budget <= MAX_LABEL_BUDGET:
        raise ValueError(f"label budget must be an integer from 0 to {MAX_LABEL_BUDGET}")


def label_bounds(rows, budget):
    """Sharp macro nDCG@10 difference bounds for at most 0..budget new labels.

    Each row gives the known positive count (including off-list positives),
    known challenger minus baseline DCG, and one discount difference per
    eligible document in the top-ten union. A missing rank contributes zero.
    The budget cap limits the O(20 * queries * budget) allocation work.
    """
    _check_budget(budget)
    down, up = [0.] * (budget + 1), [0.] * (budget + 1)
    original = []
    for count, known, unknown in rows:
        if type(count) is not int or count < 1:
            raise ValueError("need a positive integer number of known positives")
        if type(known) not in (int, float) or not isfinite(known):
            raise ValueError("known DCG difference must be finite")
        gains = list(unknown)
        if len(gains) > 20 or any(type(g) not in (int, float) or not -1 <= g <= 1 for g in gains):
            raise ValueError("expected at most 20 discount differences in [-1, 1]")
        delta = known / _ideal(count)
        original.append(delta)
        if not gains or not budget:
            continue

        # At fixed count j the denominator is common to every subset. Take
        # the j smallest or largest gains, including both ranks of shared hits.
        gains.sort()
        changes = []
        for j in range(1, min(len(gains), budget) + 1):
            ideal = _ideal(count + j)
            changes.append((fsum([known, *gains[:j]]) / ideal - delta,
                            fsum([known, *gains[-j:]]) / ideal - delta))

        # Entries already allow unused labels. Descending capacity keeps
        # every predecessor on the previous query, including the zero option.
        for k in range(budget, 0, -1):
            for j, (low, high) in enumerate(changes, 1):
                if j > k:
                    break
                down[k] = min(down[k], down[k - j] + low)
                up[k] = max(up[k], up[k - j] + high)

    n = len(original)
    if not n:
        raise ValueError("need at least one query")
    total = fsum(original)
    bounds, erase = [], None
    for k, (low, high) in enumerate(zip(down, up, strict=True)):
        lo, hi = total + low, total + high
        if erase is None and lo <= SUM_TOLERANCE and hi >= -SUM_TOLERANCE:
            erase = k
        bounds.append([lo / n, hi / n])
    return dict(budget=budget, bounds=bounds, min_labels_to_erase_lead=erase)


def records(path, key):
    seen = set()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            record = json.loads(line)
            query = record.get(key) if isinstance(record, dict) else None
            if not isinstance(query, str) or not query or query in seen:
                raise ValueError(f"{path.name}:{number}: missing or duplicate query ID")
            seen.add(query)
            yield query, record


def ids(values):
    if (not isinstance(values, list) or not all(isinstance(v, str) and v for v in values)
            or len(values) != len(set(values))):
        raise ValueError("expected a list of distinct nonempty document IDs")
    return set(values)


def rankings(path):
    runs = {}
    for query, row in records(path, "query_id"):
        pairs = row.get("ranked")
        if not isinstance(pairs, list) or len(pairs) < 10:
            raise ValueError("each run must supply at least ten hits per query")
        top = []
        previous = float("inf")
        for pair in pairs[:10]:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("expected [document ID, score] pairs")
            doc, score = pair
            if type(score) not in (int, float) or not isfinite(score) or score > previous:
                raise ValueError("scores must be finite and in descending order")
            top.append(doc)
            previous = score
        ids(top)
        runs[query] = dict(zip(top, DISCOUNTS, strict=True))
    return runs


def audit(queries, baseline, challenger, *, label_budget=None):
    """Audit single additions per query, optionally also a global label budget."""
    if label_budget is not None:
        _check_budget(label_budget)
    label_rows = [] if label_budget is not None else None
    left, right = rankings(baseline), rankings(challenger)
    if not left or left.keys() != right.keys():
        raise ValueError("both runs must cover the same nonempty query set")
    scores, changes, review = [], [], []
    overlap = eligible = conflicts = 0
    uncontested = []
    for query, row in records(queries, "id"):
        if query not in left:
            raise ValueError("query table and run axes differ")
        a, b = left[query], right[query]
        positive, negative = ids(row.get("positive_ids")), ids(row.get("negative_ids", []))
        grades = row.get("positive_grades", {})
        if not positive or not isinstance(grades, dict) or any(
            doc not in positive or grade != 1 for doc, grade in grades.items()
        ):
            raise ValueError("need nonempty binary positives")
        ideal = _ideal(len(positive))
        next_ideal = _ideal(len(positive) + 1)
        dcg_a = fsum(a[d] for d in a.keys() & positive)
        dcg_b = fsum(b[d] for d in b.keys() & positive)
        known = dcg_b - dcg_a
        delta = known / ideal
        scores.append((dcg_a / ideal, dcg_b / ideal, delta))
        # The native evaluator uses positive_ids, not negative_passages, as
        # qrels. Preserve that rule and expose conflicts rather than dropping rows.
        if positive & negative:
            conflicts += 1
        else:
            uncontested.append(delta)
        overlap += len(a.keys() & b.keys())
        unknown = (a.keys() | b.keys()) - positive - negative
        eligible += len(unknown)
        # One document can occur in BOTH lists. Change its gain in both and
        # recompute the ideal DCG even when it is below rank ten in one run.
        options = []
        gains = [] if label_rows is not None else None
        for d in unknown:
            gain_b, gain_a = b.get(d, 0), a.get(d, 0)
            options.append((fsum((dcg_b, -dcg_a, gain_b, -gain_a)) / next_ideal, d))
            if gains is not None:
                gains.append(gain_b - gain_a)
        if label_rows is not None:
            label_rows.append((len(positive), known, gains))
        low, low_doc = min(options, default=(delta, None))
        high, high_doc = max(options, default=(delta, None))
        changes.append((min(0., low - delta), max(0., high - delta)))
        for direction, new, doc in (("lower", low, low_doc), ("raise", high, high_doc)):
            if (new < delta if direction == "lower" else new > delta):
                review.append(dict(query_id=query, document_id=doc, direction=direction,
                                   delta_before=delta, delta_if_positive=new))
    n = len(scores)
    if n != len(left):
        raise ValueError("query table and run axes differ")
    total = fsum(d for _, _, d in scores)
    # The per-query choices are independent for a macro average. The largest
    # adverse changes give the exact extremum for any fixed query budget.
    down = sorted(lo for lo, _ in changes)
    up = sorted((hi for _, hi in changes), reverse=True)
    adverse = down if total > 0 else up
    # Binary search avoids repeated summation over every possible prefix.
    lo, hi = 0, n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        remaining = fsum([total, *adverse[:mid]])
        if (total > 0 and remaining > SUM_TOLERANCE) or (total < 0 and remaining < -SUM_TOLERANCE):
            lo = mid + 1
        else:
            hi = mid
    report = dict(queries=n, baseline_ndcg10=fsum(x for x, _, _ in scores) / n,
                  challenger_ndcg10=fsum(y for _, y, _ in scores) / n,
                  delta_ndcg10=total / n, wins=sum(d > 0 for _, _, d in scores),
                  losses=sum(d < 0 for _, _, d in scores), ties=sum(d == 0 for _, _, d in scores),
                  shared_top10_pairs=overlap, union_pairs=20*n-overlap, eligible_pairs=eligible,
                  positive_negative_overlap_queries=conflicts,
                  delta_excluding_overlap_queries=fsum(uncontested) / len(uncontested) if uncontested else None,
                  min_queries_to_erase_lead=lo if lo <= n else None,
                  bounds={str(k): [fsum([total, *down[:k]]) / n, fsum([total, *up[:k]]) / n]
                          for k in sorted({min(n, k) for k in (1, 5, 10, 20, n)})})
    if label_rows is not None:
        report["label_sensitivity"] = label_bounds(label_rows, label_budget)
    review.sort(key=lambda r: (-abs(r['delta_if_positive'] - r['delta_before']), r['query_id']))
    return report, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("queries", "baseline", "challenger"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--review", type=Path, help="write sensitive candidate IDs to a new local JSONL file")
    parser.add_argument("--label-budget", type=int, metavar="K",
                        help="bound at most 0..K extra positive pairs across queries "
                             f"(0 <= K <= {MAX_LABEL_BUDGET}; multiple per query allowed)")
    args = parser.parse_args()
    try:
        result, review = audit(args.queries, args.baseline, args.challenger,
                               label_budget=args.label_budget)
        if args.review:
            with open(args.review, "x", encoding="utf-8",
                      opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
                for row in review:
                    print(json.dumps(row), file=out)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
