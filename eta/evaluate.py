import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from .features import FeatureUnavailable, assemble, request_from_order
from .io import DAY, HOUR, percentile, start_time, utc
from .model import Predictor, calibrate, fit


@dataclass(frozen=True)
class Example:
    order_id: str
    customer_id: str
    decision_at: int
    features: dict
    actual: float


def collect(config, orders, store, period):
    begin, end = config["periods_days"][period]
    origin = start_time(config)
    lower, upper = origin + begin * DAY, origin + end * DAY
    freeze = (origin + config["periods_days"]["replay"][1] * DAY
              + config["target"]["report_safety_hours"] * HOUR if period.startswith("refresh_") else upper)
    rows = []
    counts = dict(total=0, immature=0, unavailable=0, invalid_order_clock=0)
    for order in orders:
        if not lower <= order["decision_at"] < upper:
            continue
        counts["total"] += 1
        if order["label_ready_at"] > freeze:
            counts["immature"] += 1
            continue
        if not order["event_at"] <= order["received_at"] <= order["decision_at"]:
            counts["invalid_order_clock"] += 1
            continue
        try:
            features, _ = assemble(request_from_order(order), store, config["service"])
        except (FeatureUnavailable, TimeoutError):
            counts["unavailable"] += 1
            continue
        rows.append(Example(order["order_id"], order["customer_id"], order["decision_at"],
                            features, order["delivery_hours"]))
    fingerprint = hashlib.sha256("\n".join(row.order_id for row in rows).encode()).hexdigest()
    return rows, {
        "begin_utc_inclusive": utc(lower), "end_utc_exclusive": utc(upper),
        "label_freeze_utc": utc(freeze), **counts, "usable": len(rows),
        "customer_groups": len({row.customer_id for row in rows}), "order_ids_sha256": fingerprint,
    }


def verify_disjoint(splits):
    seen = set()
    for rows in splits:
        customers = {row.customer_id for row in rows}
        if seen.intersection(customers):
            raise ValueError("Клиент встретился в нескольких частях сравнения")
        seen.update(customers)


def score_predictions(predictions):
    if not predictions:
        return None
    errors = [actual - estimate for actual, estimate, _, _ in predictions]
    late = [error for error in errors if error > 0]
    return {
        "n": len(errors),
        "mae_hours": mean(abs(error) for error in errors),
        "mean_underestimate_hours": sum(late) / len(errors),
        "underestimated_count": len(late),
        "underestimated_fraction": len(late) / len(errors),
        "conditional_underestimate_hours": mean(late) if late else 0,
        "interval_coverage": mean(low <= actual <= high for actual, _, low, high in predictions),
        "interval_width_hours": mean(high - low for _, _, low, high in predictions),
    }


def predict_rows(predictor, examples):
    return [(ex.actual, estimate, *predictor.band(estimate)) for ex in examples
            for estimate in [predictor.predict(ex.features)]]


def slices(predictor, rows, far_km):
    return {
        key: score_predictions(predict_rows(predictor, subset))
        for key, subset in {
            "all": rows,
            "far": [row for row in rows if row.features["distance_km"] >= far_km],
            "near": [row for row in rows if row.features["distance_km"] < far_km],
            "rain": [row for row in rows if row.features["rain"]],
            "dry": [row for row in rows if not row.features["rain"]],
        }.items()
    }


def paired_daily_bootstrap(baseline, candidate, examples, repetitions, seed):
    blocks = defaultdict(list)
    for row in examples:
        blocks[row.decision_at // DAY].append(
            abs(row.actual - baseline.predict(row.features)) - abs(row.actual - candidate.predict(row.features))
        )
    summaries = [(sum(values), len(values)) for values in blocks.values()]
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(repetitions):
        selected = rng.choices(summaries, k=len(summaries))
        bootstrap.append(sum(value for value, _ in selected) / sum(n for _, n in selected))
    return {
        "definition": "MAE median − MAE candidate",
        "unit": "UTC decision day",
        "n_blocks": len(summaries),
        "repetitions": repetitions,
        "gain_hours": sum(value for value, _ in summaries) / len(examples),
        "ci95_low_hours": percentile(bootstrap, 0.025),
        "ci95_high_hours": percentile(bootstrap, 0.975),
    }


def training_fingerprint(examples):
    rows = (f"{row.order_id}|{row.features}|{row.actual}" for row in examples)
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def train_and_evaluate(config, orders, store):
    splits = {}
    boundaries = {}
    for name in ("train", "selection", "calibration", "test"):
        splits[name], boundaries[name] = collect(config, orders, store, name)
    verify_disjoint(splits.values())
    evaluation = config["evaluation"]
    specs = {kind: fit(kind, splits["train"], evaluation["quadratic_ridge_per_order"],
                       config["target"]["clip_hours"]) for kind in ("median", "linear", "quadratic")}
    selection = {}
    for kind, spec in specs.items():
        predictor = Predictor(spec)
        selection[kind] = {"n": len(splits["selection"]), "mae_hours": mean(
            abs(row.actual - predictor.predict(row.features)) for row in splits["selection"]
        )}
    gain = selection["linear"]["mae_hours"] - selection["quadratic"]["mae_hours"]
    selected = "quadratic" if gain >= evaluation["quadratic_minimum_gain_hours"] else "linear"
    if selection["median"]["mae_hours"] <= selection[selected]["mae_hours"]:
        raise ValueError("Кандидат проиграл медиане на валидации, выпуск остановлен")
    baseline, candidate = [calibrate(specs[kind], splits["calibration"], evaluation["interval_coverage"])
                           for kind in ("median", selected)]
    baseline_predictor, candidate_predictor = Predictor(baseline), Predictor(candidate)
    test = splits["test"]
    report = {
        "periods": boundaries, "selection": selection, "selected": selected,
        "quadratic_gain_hours": gain, "calibration_n": len(splits["calibration"]),
        "radii_hours": {"median": baseline["radius_hours"], selected: candidate["radius_hours"]},
        "test": {"median": slices(baseline_predictor, test, evaluation["far_km"]),
                 selected: slices(candidate_predictor, test, evaluation["far_km"])},
        "bootstrap": paired_daily_bootstrap(baseline_predictor, candidate_predictor, test,
                                            evaluation["bootstrap_repetitions"], config["seed"]),
    }
    provenance = {
        "train_features_sha256": training_fingerprint(splits["train"]),
        "train_period": boundaries["train"], "calibration_period": boundaries["calibration"],
    }
    return baseline, candidate, provenance, report, splits
