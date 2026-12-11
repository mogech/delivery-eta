import csv
import math
import random
from bisect import bisect_right

from .io import DAY, HOUR, sha256, start_time, write_csv, write_json


def generate(config, out):
    rng = random.Random(config["seed"])
    origin = start_time(config)
    days = config["periods_days"]["replay"][1]
    warehouse_ids = [f"wh-{i}" for i in range(1, config["warehouse_count"] + 1)]
    warehouse_rows = []
    warehouse_history = {}
    step = config["warehouse_period_hours"] * HOUR
    for warehouse in warehouse_ids:
        timestamps = list(range(origin - 2 * step, origin + days * DAY, step))
        loads = [round(rng.uniform(*config["warehouse_load_uniform"]), 6) for _ in timestamps]
        warehouse_history[warehouse] = (timestamps, loads)
        for index, (event_at, load) in enumerate(zip(timestamps, loads)):
            warehouse_rows.append({
                "event_id": f"{warehouse}-{index}", "warehouse_id": warehouse,
                "event_at": event_at,
                "received_at": event_at + rng.randint(0, config["warehouse_ingest_delay_max_seconds"]),
                "load": load,
            })
    warehouse_rows.sort(key=lambda row: (row["event_at"], row["warehouse_id"]))

    # Клиенты повторяются внутри группы. Внешние периоды и окна обновления
    # используют разные пулы для исключения пересечения клиентских групп.
    groups = ("train", "selection", "calibration", "test",
              "refresh_train", "refresh_calibration", "refresh_gate")
    drift_day = config["periods_days"]["replay"][0] + config["release"]["drift_start_replay_day"]
    target = config["target"]
    order_rows = []
    for day in range(days):
        group = next(
            name for name in groups
            if config["periods_days"][name][0] <= day < config["periods_days"][name][1]
        )
        decision_seconds = sorted(rng.sample(range(DAY), config["orders_per_day"]))
        for index, second in enumerate(decision_seconds):
            decision_at = origin + day * DAY + second
            warehouse = rng.choice(warehouse_ids)
            route_range = (config["release"]["drift_distance_uniform_km"]
                           if day >= drift_day else config["distance_uniform_km"])
            distance = round(rng.uniform(*route_range), 4)
            rain = rng.random() < config["rain_probability"]
            user = rng.randrange(config["customers_per_group"])
            received_at = decision_at - rng.randint(0, config["order_ingest_delay_max_seconds"])
            event_at = received_at - rng.randint(0, config["order_ingest_delay_max_seconds"])
            times, loads = warehouse_history[warehouse]
            true_load = loads[bisect_right(times, decision_at) - 1]
            noise = rng.gauss(0, target["noise_sigma_hours"])
            duration = (target["intercept_hours"] + target["distance_coefficient"] * distance
                        + target["load_coefficient"] * true_load + target["rain_hours"] * rain + noise)
            lower, upper = target["clip_hours"]
            hours = round(min(upper, max(lower, duration)), 6)
            completion_at = decision_at + math.ceil(hours * HOUR)
            order_rows.append({
                "order_id": f"d{day:02d}-{index:03d}", "customer_id": f"{group}-{user:03d}",
                "warehouse_id": warehouse, "event_at": event_at, "received_at": received_at,
                "decision_at": decision_at, "distance_km": distance,
                "weather": "rain" if rain else "dry", "label_event_at": completion_at,
                "label_ready_at": completion_at + rng.randint(0, target["label_ingest_delay_max_seconds"]),
                "delivery_hours": hours, "audit_true_load": true_load, "audit_noise_hours": round(noise, 6),
            })
    path = out / "data"
    write_csv(path / "orders.csv", order_rows)
    write_csv(path / "warehouse.csv", warehouse_rows)
    write_json(path / "manifest.json", {
        "seed": config["seed"],
        "files": {
            "orders.csv": {"rows": len(order_rows), "sha256": sha256(path / "orders.csv")},
            "warehouse.csv": {"rows": len(warehouse_rows), "sha256": sha256(path / "warehouse.csv")},
        },
    })


def load_orders(path):
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            for name in ("event_at", "received_at", "decision_at", "label_event_at", "label_ready_at"):
                row[name] = int(row[name])
            for name in ("distance_km", "delivery_hours"):
                row[name] = float(row[name])
            yield row
