import math
from bisect import bisect_right
from collections import Counter

from .evaluate import score_predictions
from .io import HOUR, percentile, utc

MISSING_REASONS = {"unknown_warehouse", "warehouse_snapshot_missing", "feature_timeout"}


def describe_window(rows):
    successful = [row for row in rows if row["status"] == 200]
    return {
        "n": len(rows),
        "errors": len(rows) - len(successful),
        "invalid_requests": sum(row["status"] == 422 for row in rows),
        "feature_failures": sum(row["reason"] in MISSING_REASONS for row in rows),
        "p95_dispatch_ms": percentile([row["dispatch_ms"] for row in rows], 0.95) if rows else None,
        "reasons": dict(Counter(row["reason"] for row in rows if row["reason"])),
        "success_by_version": dict(Counter(row["version"] for row in successful)),
    }


def distance_histogram(values, edges):
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_right(edges, value)] += 1
    return counts


def population_stability(reference, observed, pseudocount):
    def fractions(counts):
        size = sum(counts) + len(counts) * pseudocount
        return [(count + pseudocount) / size for count in counts]

    return sum((p - q) * math.log(p / q) for p, q in zip(fractions(observed), fractions(reference)))


def cohort_quality(rows, labels, begin, end, as_of, safety_hours):
    cohort = [row for row in rows if begin <= row["decision_at"] < end]
    closed_at = end + safety_hours * HOUR
    ready = [row for row in cohort if labels[row["order_id"]]["label_ready_at"] <= as_of]
    predictions = {}
    if as_of >= closed_at:
        for row in ready:
            if row["status"] == 200:
                predictions.setdefault(row["version"], []).append(
                    (labels[row["order_id"]]["delivery_hours"], row["eta_hours"],
                     row["interval_low_hours"], row["interval_high_hours"])
                )
    return {
        "begin_utc_inclusive": utc(begin), "end_utc_exclusive": utc(end),
        "as_of_utc": utc(as_of), "closes_utc": utc(closed_at), "closed": as_of >= closed_at,
        "orders": len(cohort), "ready_labels": len(ready),
        "ready_fraction": len(ready) / len(cohort) if cohort else 0,
        "served_successfully": sum(row["status"] == 200 for row in cohort),
        "scored_predictions": sum(map(len, predictions.values())),
        "quality_by_version": {version: score_predictions(values) for version, values in predictions.items()},
    }
