import gc
import http.client
import json
import os
import platform
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from .features import request_from_order
from .io import percentile
from .model import Predictor
from .service import make_server


def loaded_predictor_memory(path):
    data = path.read_bytes()
    samples = []
    for _ in range(3):
        gc.collect()
        tracemalloc.start()
        predictor = Predictor(json.loads(data))
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        samples.append({"resident_bytes": current, "peak_bytes": peak})
        del predictor
    return {"artifact_bytes": len(data), "memory_samples": samples,
            "resident_bytes": median(row["resident_bytes"] for row in samples),
            "peak_bytes": median(row["peak_bytes"] for row in samples)}


def sample_orders(orders, count):
    if count > len(orders):
        raise ValueError("В потоке недостаточно запросов для замера")
    return [orders[index * len(orders) // count] for index in range(count)]


def http_trial(bundle, orders, trial, load):
    bodies = [(order["order_id"], json.dumps(request_from_order(order)).encode()) for order in orders]
    with make_server(bundle) as server, ThreadPoolExecutor(max_workers=load["workers"]) as pool:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        host, port = server.server_address

        def request(index, schedule, order_id, body):
            begin = time.perf_counter()
            connection = http.client.HTTPConnection(host, port, timeout=1)
            try:
                connection.request("POST", "/predict", body, {"Content-Type": "application/json"})
                response = connection.getresponse()
                response.read()
                status = response.status
                internal = response.getheader("X-Service-Ms")
            except (OSError, http.client.HTTPException):
                status, internal = 0, None
            finally:
                connection.close()
            end = time.perf_counter()
            return {
                "version": bundle.version, "trial": trial, "index": index, "order_id": order_id,
                "status": status, "planned_offset_ms": index * 1000 / load["requests_per_second"],
                "queue_ms": (begin - schedule) * 1000, "http_ms": (end - begin) * 1000,
                "slot_to_end_ms": (end - schedule) * 1000,
                "service_ms": float(internal) if internal is not None else "",
            }

        try:
            for index in range(load["warmup"]):
                order_id, body = bodies[index % len(bodies)]
                warmup = request(index, time.perf_counter(), order_id, body)
                if warmup["status"] != 200:
                    raise RuntimeError(f"Прогрев завершился статусом {warmup['status']}")
            futures = []
            began = time.perf_counter()
            for index, (order_id, body) in enumerate(bodies):
                schedule = began + index / load["requests_per_second"]
                remaining = schedule - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                futures.append(pool.submit(request, index, schedule, order_id, body))
            return [future.result() for future in futures]
        finally:
            server.shutdown()
            thread.join()


def summarize_trial(rows, rate):
    success = [row for row in rows if row["status"] == 200]
    duration_ms = max(max(row["planned_offset_ms"] + row["slot_to_end_ms"] for row in rows),
                      len(rows) * 1000 / rate)
    result = {
        "trial": rows[0]["trial"], "requests": len(rows), "errors": len(rows) - len(success),
        "configured_rps": rate, "completed_rps": len(rows) * 1000 / duration_ms,
    }
    for metric in ("http_ms", "service_ms", "slot_to_end_ms", "queue_ms"):
        values = [row[metric] for row in success]
        result[f"{metric}_p50"] = median(values) if values else None
        result[f"{metric}_p95"] = percentile(values, 0.95) if values else None
    return result


def benchmark(config, bundles, orders, repetitions):
    load = config["load"]
    sample = sample_orders(orders, load["requests_per_repeat"])
    raw = []
    summaries = {bundle.version: [] for bundle in bundles}
    for trial in range(1, repetitions + 1):
        for bundle in (bundles if trial % 2 else tuple(reversed(bundles))):
            rows = http_trial(bundle, sample, trial, load)
            raw.extend(rows)
            summaries[bundle.version].append(summarize_trial(rows, load["requests_per_second"]))
    return raw, summaries


def model_trials(predictor, examples, repetitions=3):
    features = [row.features for row in examples]
    for values in features[:100]:
        predictor.predict(values)
    result = []
    for trial in range(1, repetitions + 1):
        start = time.perf_counter_ns()
        for _ in range(10):
            for values in features:
                predictor.predict(values)
        elapsed = time.perf_counter_ns() - start
        result.append({"trial": trial, "calls": len(features) * 10, "elapsed_ns": elapsed,
                       "mean_ns_per_call": elapsed / (len(features) * 10)})
    return result


def passes_service(trials, config):
    return all(
        row["errors"] == 0 and row["http_ms_p95"] <= config["service"]["p95_budget_ms"]
        and row["slot_to_end_ms_p95"] <= config["service"]["p95_budget_ms"]
        and row["completed_rps"] >= 0.99 * config["load"]["requests_per_second"]
        for row in trials
    )


def environment():
    return {"os": platform.platform(), "architecture": platform.machine(),
            "processor": platform.processor(), "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "transport": "HTTP/1.1 IPv4 loopback"}
