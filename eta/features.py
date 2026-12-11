import csv
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from time import monotonic

from .io import HOUR

FEATURES = ("distance_km", "warehouse_load", "rain")
REQUEST_FIELDS = ("order_id", "customer_id", "warehouse_id", "event_at", "received_at",
                  "decision_at", "distance_km", "weather")


class FeatureUnavailable(Exception):
    pass


@dataclass(frozen=True)
class WarehouseEvent:
    event_id: str
    warehouse_id: str
    event_at: int
    received_at: int
    load: float


class WarehouseStore:
    def __init__(self, events):
        grouped = defaultdict(list)
        for event in events:
            grouped[event.warehouse_id].append(event)
        self.events = {}
        self.event_times = {}
        for warehouse, history in grouped.items():
            history = tuple(sorted(history, key=lambda e: (e.event_at, e.received_at, e.event_id)))
            self.events[warehouse] = history
            self.event_times[warehouse] = tuple(event.event_at for event in history)

    @classmethod
    def from_csv(cls, path):
        with path.open(encoding="utf-8", newline="") as file:
            return cls(WarehouseEvent(row["event_id"], row["warehouse_id"], int(row["event_at"]),
                                      int(row["received_at"]), float(row["load"]))
                       for row in csv.DictReader(file))

    def lookup(self, warehouse, cutoff, deadline, max_age_hours):
        history = self.events.get(warehouse)
        if history is None:
            raise FeatureUnavailable("unknown_warehouse")
        index = bisect_right(self.event_times[warehouse], cutoff) - 1
        while index >= 0:
            if monotonic() >= deadline:
                raise TimeoutError("feature_timeout")
            event = history[index]
            if cutoff - event.event_at > max_age_hours * HOUR:
                break
            if event.received_at <= cutoff:
                return event
            index -= 1
        raise FeatureUnavailable("warehouse_snapshot_missing")


def request_from_order(order):
    return {name: order[name] for name in REQUEST_FIELDS}


def assemble(request, store, policy):
    deadline = monotonic() + policy["feature_timeout_ms"] / 1000
    event = store.lookup(
        request["warehouse_id"], request["decision_at"], deadline, policy["feature_max_age_hours"]
    )
    if monotonic() >= deadline:
        raise TimeoutError("feature_timeout")
    return {
        "distance_km": request["distance_km"],
        "warehouse_load": event.load,
        "rain": int(request["weather"] == "rain"),
    }, event
