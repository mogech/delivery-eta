import http.client
import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from time import monotonic

from eta.bundle import load_bundle, save_bundle
from eta.evaluate import collect
from eta.features import WarehouseEvent, WarehouseStore, assemble
from eta.io import DAY, HOUR, load_config, start_time
from eta.model import Predictor, compile_spec
from eta.monitor import cohort_quality, distance_histogram, population_stability
from eta.replay import Release
from eta.service import dispatch, make_server


SPEC = {
    "format": "generic", "kind": "linear", "clip_hours": [1, 168], "radius_hours": 5,
    "scales": {"distance_km": 0.001, "warehouse_load": 1.0, "rain": 1.0},
    "terms": [
        {"factors": [], "weight": 12}, {"factors": ["distance_km"], "weight": 40},
        {"factors": ["warehouse_load"], "weight": 18}, {"factors": ["rain"], "weight": 6},
    ],
}


def guard_rows(status=200, elapsed=4, count=35):
    return [{"status": status, "dispatch_ms": elapsed, "reason": "unknown_weather" if status != 200 else "",
             "version": "candidate"} for _ in range(count)]


class ProjectTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.t0 = start_time(self.config)
        self.request = {
            "order_id": "test", "customer_id": "customer", "warehouse_id": "wh-1",
            "event_at": self.t0 - 20, "received_at": self.t0 - 10, "decision_at": self.t0,
            "distance_km": 100, "weather": "dry",
        }
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        data = self.out / "data"
        data.mkdir()
        (data / "warehouse.csv").write_text(
            "event_id,warehouse_id,event_at,received_at,load\n"
            f"old,wh-1,{self.t0 - 60},{self.t0 - 40},0.5\n",
            encoding="utf-8",
        )
        self.incumbent_path = save_bundle(self.out, "incumbent", SPEC, self.config, {}, "test")
        self.incumbent = load_bundle(self.incumbent_path)
        candidate_path = save_bundle(self.out, "candidate", compile_spec(SPEC), self.config, {}, "test")
        self.candidate = load_bundle(candidate_path)

    def send(self, request=None, bundle=None):
        return dispatch(bundle or self.incumbent, json.dumps(self.request if request is None else request).encode())

    def test_feature_parity_and_json_key_order(self):
        features, event = assemble(self.request, self.incumbent.store, self.config["service"])
        expected = self.incumbent.predictor.predict(features)
        shuffled = dict(reversed(list(self.request.items())))
        self.assertEqual(self.send().payload, self.send(shuffled).payload)
        self.assertEqual(self.send().payload["feature_event_id"], event.event_id)
        self.assertEqual(self.send().payload["eta_hours"], expected)
        self.assertEqual(expected, 25.0)
        self.assertEqual(self.send(dict(self.request, weather="rain")).payload["eta_hours"], 31.0)

    def test_late_event_and_future_event_are_ignored_at_historical_cutoff(self):
        old = self.incumbent.store.events["wh-1"][0]
        late = WarehouseEvent("late", "wh-1", self.t0 - 5, self.t0 + 1, 1)
        future = WarehouseEvent("future", "wh-1", self.t0 + 2, self.t0 + 3, 0)
        changed = replace(self.incumbent, store=WarehouseStore([late, future, old]))
        self.assertEqual(self.send(bundle=changed).payload, self.send().payload)
        after = self.send(dict(self.request, decision_at=self.t0 + 1), changed)
        self.assertEqual(after.payload["feature_event_id"], "late")

    def test_missing_field_unknown_category_and_hidden_feature(self):
        for request, reason in (
            ({key: value for key, value in self.request.items() if key != "distance_km"}, "missing_distance_km"),
            (dict(self.request, weather="rain_v2"), "unknown_weather"),
            (dict(self.request, audit_noise_hours=1), "unexpected_field"),
            (dict(self.request, distance_km=float("nan")), "invalid_distance_km"),
            (dict(self.request, received_at=self.t0 + 1), "order_not_available_at_decision"),
        ):
            with self.subTest(reason=reason):
                reply = self.send(request)
                self.assertEqual(reply.status, 422)
                self.assertEqual(reply.payload["reason"], reason)

    def test_unknown_warehouse_and_stale_snapshot(self):
        reply = self.send(dict(self.request, warehouse_id="unknown"))
        self.assertEqual((reply.status, reply.payload["reason"]), (503, "unknown_warehouse"))
        stale = self.send(dict(self.request, decision_at=self.t0 + 7 * HOUR))
        self.assertEqual((stale.status, stale.payload["reason"]), (503, "warehouse_snapshot_missing"))

    def test_dependency_timeout(self):
        class BlockedStore:
            def lookup(self, warehouse, cutoff, deadline, max_age_hours):
                threading.Event().wait(max(0, deadline - monotonic()))
                raise TimeoutError

        reply = self.send(bundle=replace(self.incumbent, store=BlockedStore()))
        self.assertEqual((reply.status, reply.payload["reason"]), (503, "feature_timeout"))
        self.assertNotIn("eta_hours", reply.payload)

    def test_http_endpoint(self):
        with make_server(self.candidate) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            connection = http.client.HTTPConnection(*server.server_address, timeout=2)
            try:
                connection.request("GET", "/health")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["version"], "candidate")
                connection.request("POST", "/predict", json.dumps(self.request),
                                   {"Content-Type": "application/json"})
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertGreater(float(response.getheader("X-Service-Ms")), 0)
                self.assertEqual(json.loads(response.read())["eta_hours"], 25)
            finally:
                connection.close()
                server.shutdown()
                thread.join()

    def test_split_maturity_and_cutoff(self):
        freeze = self.t0 + 28 * DAY
        orders = [
            dict(self.request, order_id="ready", label_ready_at=freeze, delivery_hours=25),
            dict(self.request, order_id="immature", label_ready_at=freeze + 1, delivery_hours=25),
            dict(self.request, order_id="next", decision_at=freeze, label_ready_at=freeze, delivery_hours=25),
        ]
        examples, info = collect(self.config, orders, self.incumbent.store, "train")
        self.assertEqual([row.order_id for row in examples], ["ready"])
        self.assertEqual((info["total"], info["immature"], info["usable"]), (2, 1, 1))

    def test_cohort_quality_requires_allotted_wait(self):
        order = {"order_id": "test", "label_ready_at": self.t0 + 30 * HOUR, "delivery_hours": 25}
        row = dict(order, version="candidate", decision_at=self.t0 + 1, status=200, eta_hours=24,
                   interval_low_hours=20, interval_high_hours=28)
        end = self.t0 + 7 * DAY
        cutoff = end + 169 * HOUR
        premature = cohort_quality([row], {"test": order}, self.t0, end, cutoff - 1, 169)
        self.assertEqual(premature["ready_labels"], 1)
        self.assertEqual(premature["quality_by_version"], {})
        mature = cohort_quality([row], {"test": order}, self.t0, end, cutoff, 169)
        self.assertEqual(mature["quality_by_version"]["candidate"]["mae_hours"], 1)

    def test_compiled_predictor_matches_at_boundaries(self):
        a = Predictor(SPEC)
        b = Predictor(compile_spec(SPEC))
        for weather in (0, 1):
            for distance, load in ((0, 0), (1000, 1), (685.908, 0.32345)):
                features = dict(distance_km=distance, warehouse_load=load, rain=weather)
                self.assertAlmostEqual(a.predict(features), b.predict(features), places=11)

    def test_shadow_then_automatic_rollback_restores_entire_bundle(self):
        controller = Release(self.incumbent, self.candidate, self.config)
        user = next(f"customer-{i}" for i in range(100) if controller.assigned(f"customer-{i}"))
        self.assertEqual(controller.routes(user), (self.incumbent, self.candidate))
        for n in range(2):
            controller.observe(self.t0 + n * DAY, guard_rows())
        self.assertEqual(controller.routes(user), (self.candidate, None))
        self.assertEqual(Release(self.incumbent, self.candidate, self.config).assigned(user), True)
        controller.observe(self.t0 + 2 * DAY, guard_rows(status=422))
        self.assertEqual(controller.mode, "canary")
        controller.observe(self.t0 + 3 * DAY, guard_rows(status=422))
        restored, shadow = controller.routes(user)
        self.assertIsNone(shadow)
        self.assertIs(restored, self.incumbent)
        self.assertEqual(restored.manifest, load_bundle(self.incumbent_path).manifest)
        self.assertEqual(self.send(bundle=restored).payload, self.send().payload)
        self.assertEqual(controller.journal[-1]["reason"], "errors")

    def test_latency_rollback_and_insufficient_windows(self):
        controller = Release(self.incumbent, self.candidate, self.config)
        controller.transition(self.t0, "canary", "test")
        controller.observe(self.t0 + DAY, guard_rows(elapsed=101))
        controller.observe(self.t0 + 2 * DAY, guard_rows(elapsed=120, count=29))
        self.assertEqual(controller.journal[-1]["outcome"], "insufficient_data")
        controller.observe(self.t0 + 3 * DAY, guard_rows(elapsed=110))
        self.assertEqual(controller.mode, "canary")
        controller.observe(self.t0 + 4 * DAY, guard_rows(elapsed=115))
        self.assertEqual(controller.mode, "rolled_back")
        self.assertEqual(controller.journal[-1]["reason"], "latency")

    def test_incompatible_bundle_rejected(self):
        with (self.incumbent_path / "transform.json").open("a", encoding="utf-8") as file:
            file.write(" ")
        with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
            load_bundle(self.incumbent_path)

    def test_drift_has_no_label_dependency(self):
        expected = distance_histogram([10, 260, 600, 900] * 100, [250, 500, 750])
        observed = distance_histogram([670, 700, 840, 990] * 100, [250, 500, 750])
        self.assertEqual(population_stability(expected, expected, 0.5), 0)
        self.assertGreater(population_stability(expected, observed, 0.5), 0.25)
