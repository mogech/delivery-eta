import argparse
import platform
from pathlib import Path
from time import perf_counter

from .benchmark import benchmark, environment, loaded_predictor_memory, model_trials, passes_service
from .bundle import load_bundle, save_bundle
from .evaluate import train_and_evaluate
from .features import WarehouseStore, request_from_order
from .generate import generate, load_orders
from .io import CONFIG, code_version, load_config, read_json, sha256, write_csv, write_json
from .model import compile_spec
from .refresh import refresh
from .replay import run_replay
from .report import write_summary, write_test_predictions
from .service import make_server


def optimize(config, out, generic, compiled, test_examples, test_orders):
    models = (generic, compiled)
    maximum = max(abs(generic.predictor.predict(row.features) - compiled.predictor.predict(row.features))
                  for row in test_examples)
    resources = {}
    for model in models:
        directory = out / "artifacts" / model.version
        measurement = loaded_predictor_memory(directory / "predictor.json")
        resources[model.version] = {
            **measurement, "bundle_bytes": sum(file.stat().st_size for file in directory.glob("*.json")),
            "model_trials": model_trials(model.predictor, test_examples),
        }
    raw, latency = benchmark(config, models, test_orders, config["load"]["repetitions"])
    load = config["load"]
    checks = {
        "prediction_parity": maximum <= load["optimization_max_prediction_difference_hours"],
        "service_slo": passes_service(latency[compiled.version], config),
        "p95_regression_allowed": max(row["http_ms_p95"] for row in latency[compiled.version])
        <= max(row["http_ms_p95"] for row in latency[generic.version])
        + load["optimization_max_http_p95_regression_ms"],
        "smaller_predictor_json": resources[compiled.version]["artifact_bytes"]
        < resources[generic.version]["artifact_bytes"],
    }
    winner = compiled if all(checks.values()) else generic
    return raw, {
        "host": environment(), "load": load, "latency": latency, "resources": resources,
        "max_prediction_difference_hours": maximum, "checks": checks, "selected_bundle": winner.version,
    }, winner


def replay_experiment(config, report_dir, orders, reference, incumbent, candidate):
    events, result, active = run_replay(config, orders, reference, incumbent, candidate)
    write_csv(report_dir / "replay_events.csv", events)
    write_json(report_dir / "replay.json", result)
    return result, active


def full(out):
    config = load_config()
    source_version = code_version()
    reports = out / "reports"
    begin = perf_counter()
    generate(config, out)
    orders = list(load_orders(out / "data" / "orders.csv"))
    store = WarehouseStore.from_csv(out / "data" / "warehouse.csv")
    generated = perf_counter()
    baseline, candidate, provenance, offline, splits = train_and_evaluate(config, orders, store)
    incumbent = load_bundle(save_bundle(out, "v1-median", compile_spec(baseline),
                                       config, provenance, source_version))
    generic = load_bundle(save_bundle(out, "v2-generic", candidate, config, provenance, source_version))
    compiled = load_bundle(save_bundle(out, "v2-compiled", compile_spec(candidate),
                                       config, provenance, source_version))
    trained = perf_counter()
    write_json(reports / "offline.json", offline)
    write_test_predictions(reports, offline, splits["test"], incumbent.predictor, generic.predictor)
    write_json(out / "sample_request.json", request_from_order(orders[
        config["periods_days"]["test"][0] * config["orders_per_day"]
    ]))
    print(f"Данные и офлайн-оценка готовы. Модель: {offline['selected']}.", flush=True)

    test_ids = {row.order_id for row in splits["test"]}
    test_orders = [order for order in orders if order["order_id"] in test_ids]
    benchmark_raw, speed, winner = optimize(config, out, generic, compiled, splits["test"], test_orders)
    write_csv(reports / "http_raw.csv", benchmark_raw)
    write_json(reports / "benchmark.json", speed)
    if not passes_service(speed["latency"][winner.version], config):
        raise RuntimeError("Ни один допустимый комплект не выдержал нагрузку на стенде")
    print(f"HTTP-замеры завершены. Выбран комплект {winner.version}.", flush=True)

    reference = [row.features["distance_km"] for row in splits["train"]]
    write_json(reports / "replay_reference.json", reference)
    replay, active = replay_experiment(config, reports, orders, reference, incumbent, winner)
    required = {"contract_alert", "distance_drift_alert", "recovery_verified"}
    if not required.issubset({row["action"] for row in replay["journal"]}):
        raise RuntimeError("Учебный сценарий не воспроизвёл все сигналы")
    print(f"Сценарий выпуска завершён. Активная версия {active.version}.", flush=True)

    refresh_raw, refresh_report = refresh(config, orders, store, splits["train"], active,
                                          incumbent, out, source_version)
    write_csv(reports / "refresh_http_raw.csv", refresh_raw)
    write_json(reports / "refresh.json", refresh_report)
    write_summary(reports, offline, speed, replay, refresh_report)
    write_json(out / "run_manifest.json", {
        "code_sha256": source_version, "config_sha256": sha256(CONFIG),
        "python": platform.python_version(), "seed": config["seed"],
        "generation_and_read_seconds": generated - begin,
        "offline_pipeline_seconds": trained - generated,
        "end_to_end_seconds": perf_counter() - begin,
        "active_model": active.version,
    })
    print(reports / "report.md", flush=True)


def verify(out):
    manifest = read_json(out / "run_manifest.json")
    if manifest["code_sha256"] != code_version() or manifest["config_sha256"] != sha256(CONFIG):
        raise ValueError("Исходники или конфигурация отличаются от версии прогона")
    data = read_json(out / "data" / "manifest.json")
    for name, metadata in data["files"].items():
        if sha256(out / "data" / name) != metadata["sha256"]:
            raise ValueError(f"Контрольная сумма данных: {name}")
    for name in ("v1-median", "v2-generic", "v2-compiled", "v3-refresh"):
        load_bundle(out / "artifacts" / name)
    print(f"Контрольные суммы исходников, данных и четырёх комплектов совпадают. {manifest['code_sha256']}")


def main():
    parser = argparse.ArgumentParser(description="Сквозной эксперимент прогноза доставки")
    action = parser.add_subparsers(dest="action", required=True)
    run = action.add_parser("full", help="генерация, обучение, HTTP-замеры, выпуск и обновление")
    run.add_argument("--out", type=Path, default=Path("build/full"))
    for command in ("replay", "verify"):
        sub = action.add_parser(command)
        sub.add_argument("--run", type=Path, default=Path("results"))
        if command == "replay":
            sub.add_argument("--out", type=Path, default=Path("build/replay"))
    serve = action.add_parser("serve")
    serve.add_argument("--run", type=Path, default=Path("results"))
    serve.add_argument("--model")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if args.action == "full":
        full(args.out)
    elif args.action == "verify":
        verify(args.run)
    elif args.action == "replay":
        reports = args.run / "reports"
        selected = read_json(reports / "benchmark.json")["selected_bundle"]
        _, active = replay_experiment(
            load_config(), args.out, list(load_orders(args.run / "data" / "orders.csv")),
            read_json(reports / "replay_reference.json"),
            load_bundle(args.run / "artifacts" / "v1-median"),
            load_bundle(args.run / "artifacts" / selected),
        )
        print(f"Активная версия {active.version}. Журнал: {args.out / 'replay.json'}")
    else:
        model = args.model or read_json(args.run / "run_manifest.json")["active_model"]
        with make_server(load_bundle(args.run / "artifacts" / model), args.host, args.port) as server:
            print(f"http://{args.host}:{server.server_port} | {model}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
