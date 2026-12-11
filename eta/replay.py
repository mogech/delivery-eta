import hashlib
import json

from .features import request_from_order
from .io import DAY, HOUR, start_time, utc
from .monitor import cohort_quality, describe_window, distance_histogram, population_stability
from .service import dispatch


class Release:
    def __init__(self, incumbent, candidate, config):
        self.incumbent = incumbent
        self.candidate = candidate
        self.active = incumbent
        self.mode = "shadow"
        self.config = config
        self.streaks = {"errors": 0, "latency": 0, "features": 0, "healthy": 0}
        self.journal = []

    def log(self, timestamp, action, **details):
        self.journal.append({
            "utc": utc(timestamp), "action": action, "mode": self.mode,
            "active": self.active.version, **details,
        })

    def assigned(self, customer_id):
        release = self.config["release"]
        key = f"{release['assignment_salt']}:{customer_id}".encode()
        bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        return bucket < release["canary_fraction"]

    def routes(self, customer_id):
        if self.mode == "canary" and self.assigned(customer_id):
            return self.candidate, None
        return self.active, self.candidate if self.mode == "shadow" else None

    def transition(self, timestamp, mode, reason):
        previous = self.mode
        self.mode = mode
        self.active = self.candidate if mode == "promoted" else self.incumbent
        self.streaks = dict.fromkeys(self.streaks, 0)
        self.log(timestamp, "transition", previous_mode=previous, reason=reason,
                 active_data_sha256=self.active.manifest["data"]["sha256"],
                 active_files=self.active.manifest["files"])

    def observe(self, timestamp, candidate_results):
        if self.mode not in ("shadow", "canary"):
            return
        policy = self.config["release"]
        summary = describe_window(candidate_results)
        n = summary["n"]
        if n < policy["minimum_candidate_requests"]:
            self.streaks = dict.fromkeys(self.streaks, 0)
            self.log(timestamp, "guard_window", outcome="insufficient_data", **summary)
            return
        breaches = {
            "errors": summary["errors"] / n > policy["error_fraction_limit"],
            "latency": summary["p95_dispatch_ms"] > self.config["service"]["p95_budget_ms"],
            "features": summary["feature_failures"] / n > policy["missing_fraction_limit"],
        }
        breaches["healthy"] = not any(breaches.values())
        self.streaks = {key: self.streaks[key] + 1 if breached else 0 for key, breached in breaches.items()}
        self.log(timestamp, "guard_window", outcome="healthy" if breaches["healthy"] else "breach",
                 error_fraction=summary["errors"] / n, streaks=self.streaks.copy(), **summary)
        for guard in ("errors", "latency", "features"):
            if self.streaks[guard] >= policy["consecutive_windows"]:
                self.transition(timestamp, "rolled_back", guard)
                return
        if self.streaks["healthy"] >= policy["consecutive_windows"]:
            self.transition(timestamp, "canary" if self.mode == "shadow" else "promoted",
                            "consecutive_healthy_windows")


def record(order, bundle, lane, break_contract):
    request = request_from_order(order)
    if break_contract and request["weather"] == "rain":
        request["weather"] = "rain_v2"
    reply = dispatch(bundle, json.dumps(request).encode())
    low, high = reply.payload.get("interval90_hours", ("", ""))
    return {
        "order_id": order["order_id"], "customer_id": order["customer_id"],
        "decision_at": order["decision_at"], "lane": lane,
        "version": bundle.version, "status": reply.status, "dispatch_ms": reply.elapsed_ms,
        "distance_km": request["distance_km"], "weather_sent": request["weather"],
        "reason": reply.payload.get("reason", ""), "eta_hours": reply.payload.get("eta_hours", ""),
        "interval_low_hours": low, "interval_high_hours": high,
        "feature_event_id": reply.payload.get("feature_event_id", ""),
    }


def run_replay(config, orders, reference, incumbent, candidate):
    begin_day, end_day = config["periods_days"]["replay"]
    begin = start_time(config) + begin_day * DAY
    policy = config["release"]
    reference_bins = distance_histogram(reference, policy["distance_psi_edges"])
    release = Release(incumbent, candidate, config)
    release.log(begin, "shadow_started", candidate=candidate.version)
    events, windows = [], []
    drift_open, recovered = False, False
    for day in range(end_day - begin_day):
        window_start = begin + day * DAY
        window_end = window_start + DAY
        if day == policy["restart_shadow_replay_day"] and release.mode == "rolled_back":
            release.transition(window_start, "shadow", "weather_mapping_fixed")
        window_orders = [order for order in orders if window_start <= order["decision_at"] < window_end]
        served, observed_candidate = [], []
        mode = release.mode
        for order in window_orders:
            primary, shadow = release.routes(order["customer_id"])
            fault = day in policy["fault_replay_days"]
            primary_row = record(order, primary, "served", fault and primary is candidate)
            served.append(primary_row)
            events.append(primary_row)
            if primary is candidate:
                observed_candidate.append(primary_row)
            if shadow is not None:
                shadow_row = record(order, shadow, "shadow", fault)
                events.append(shadow_row)
                observed_candidate.append(shadow_row)
        summary = describe_window(served)
        if mode == "rolled_back" and not recovered and summary["n"] and not summary["errors"]:
            recovered = True
            release.log(window_end, "recovery_verified", observations=summary["n"],
                        probe_order=served[0]["order_id"], probe_version=served[0]["version"],
                        probe_status=served[0]["status"], probe_eta_hours=served[0]["eta_hours"],
                        all_requests_on_incumbent=all(row["version"] == incumbent.version for row in served))
        observed_bins = distance_histogram([row["distance_km"] for row in served],
                                          policy["distance_psi_edges"])
        psi = population_stability(reference_bins, observed_bins, policy["distance_psi_pseudocount"])
        if summary["invalid_requests"]:
            release.log(window_end, "contract_alert", observations=summary["n"],
                        invalid_requests=summary["invalid_requests"], reasons=summary["reasons"],
                        next_action="validate producer mapping; allow automated guard to act")
        if psi > policy["distance_psi_limit"] and not drift_open:
            drift_open = True
            release.log(window_end, "distance_drift_alert", observations=summary["n"],
                        psi=psi, next_action="check data contract and wait for mature labels",
                        invalid_requests=summary["invalid_requests"],
                        feature_failures=summary["feature_failures"])
        windows.append({
            "replay_day": day, "start_utc": utc(window_start), "routing_mode": mode, **summary,
            "candidate_observations": len(observed_candidate), "distance_counts": observed_bins,
            "distance_psi": psi,
        })
        release.observe(window_end, observed_candidate)
    served = [row for row in events if row["lane"] == "served"]
    labels = {row["order_id"]: row for row in orders}
    safety = config["target"]["report_safety_hours"]
    cohorts = []
    for offset in range(0, end_day - begin_day, 7):
        lower = begin + offset * DAY
        upper = lower + 7 * DAY
        for as_of in (upper, upper + safety * HOUR):
            cohorts.append(cohort_quality(served, labels, lower, upper, as_of, safety))
    return events, {
        "state_at_end": release.mode, "active_at_end": release.active.version,
        "windows": windows, "journal": release.journal, "cohorts": cohorts,
        "distance_reference_counts": reference_bins, "reference_period": "train",
    }, release.active
