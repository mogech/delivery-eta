from .benchmark import benchmark, passes_service
from .bundle import load_bundle, save_bundle
from .evaluate import collect, slices, training_fingerprint, verify_disjoint
from .model import calibrate, compile_spec, fit


def refresh(config, orders, store, initial_training, current, baseline, out, source_version):
    split_names = ("refresh_train", "refresh_calibration", "refresh_gate")
    partitions = {name: collect(config, orders, store, name) for name in split_names}
    recent, calibration, gate = [partitions[name][0] for name in split_names]
    verify_disjoint((initial_training, recent, calibration, gate))
    combined = initial_training + recent
    settings = config["evaluation"]
    kind = current.predictor.spec["kind"]
    # Если выпуск после инцидента остался на резервной медиане, проверяем
    # обновлённую линейную модель как кандидата на повторный выпуск.
    kind = "linear" if kind == "median" else kind
    spec = fit(kind, combined, settings["quadratic_ridge_per_order"], config["target"]["clip_hours"])
    spec = calibrate(spec, calibration, settings["interval_coverage"])
    if current.predictor.spec["format"] == "compiled":
        spec = compile_spec(spec)
    path = save_bundle(out, "v3-refresh", spec, config, {
        "train_features_sha256": training_fingerprint(combined), "train_n": len(combined),
        "recent_train_period": partitions["refresh_train"][1],
        "calibration_period": partitions["refresh_calibration"][1],
    }, source_version)
    proposed = load_bundle(path)
    current_metrics = slices(current.predictor, gate, settings["far_km"])
    challenger_metrics = slices(proposed.predictor, gate, settings["far_km"])
    baseline_metrics = slices(baseline.predictor, gate, settings["far_km"])
    incumbent, challenger = current_metrics["all"], challenger_metrics["all"]
    by_id = {row.order_id for row in gate}
    raw, latency = benchmark(config, (current, proposed), [row for row in orders if row["order_id"] in by_id],
                             config["load"]["refresh_repetitions"])
    admission = {
        "beats_baseline": challenger["mae_hours"] < baseline_metrics["all"]["mae_hours"],
        "mae_against_active": challenger["mae_hours"] <=
        incumbent["mae_hours"] + settings["refresh_max_mae_regression_hours"],
        "underestimate_against_active": challenger["mean_underestimate_hours"] <=
        incumbent["mean_underestimate_hours"] + settings["refresh_max_underestimate_regression_hours"],
        "far_slice_against_active": challenger_metrics["far"]["mae_hours"] <=
        current_metrics["far"]["mae_hours"] + settings["refresh_max_far_mae_regression_hours"],
        "coverage": challenger["interval_coverage"] >= settings["refresh_min_interval_coverage"],
        "width": challenger["interval_width_hours"] <= settings["refresh_max_interval_width_hours"],
        "service": passes_service(latency[proposed.version], config),
    }
    return raw, {
        "periods": {name: partitions[name][1] for name in split_names},
        "active": current.version, "candidate": proposed.version, "train_n": len(combined),
        "gate_metrics": {"median": baseline_metrics, "active": current_metrics, "candidate": challenger_metrics},
        "quality_and_service_checks": admission, "latency": latency,
        "decision": "eligible_for_shadow" if all(admission.values()) else "rejected_keep_active",
        "serving_after_gate": current.version,
    }
