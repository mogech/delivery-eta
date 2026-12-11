import json
import socket
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import perf_counter_ns

from .features import REQUEST_FIELDS, FeatureUnavailable, assemble

MAX_BODY = 8192


def validate(request):
    if not isinstance(request, dict):
        return "expected_object"
    for name in REQUEST_FIELDS:
        if name not in request:
            return f"missing_{name}"
    if request.keys() - set(REQUEST_FIELDS):
        return "unexpected_field"
    for name in ("order_id", "customer_id", "warehouse_id"):
        if not isinstance(request[name], str) or not 1 <= len(request[name]) <= 128:
            return f"invalid_{name}"
    for name in ("event_at", "received_at", "decision_at"):
        if type(request[name]) is not int or request[name] < 0:
            return f"invalid_{name}"
    if not request["event_at"] <= request["received_at"] <= request["decision_at"]:
        return "order_not_available_at_decision"
    if request["weather"] not in ("dry", "rain"):
        return "unknown_weather"
    distance = request["distance_km"]
    if type(distance) not in (int, float) or not 0 <= distance <= 1000:
        return "invalid_distance_km"
    return None


@dataclass(frozen=True)
class Reply:
    status: int
    payload: dict
    encoded: bytes
    elapsed_ms: float


def dispatch(bundle, body):
    """Граница замера сервиса: декодирование JSON → сериализованное тело."""
    begin = perf_counter_ns()
    payload = {"version": bundle.version}
    try:
        request = json.loads(body)
    except (ValueError, RecursionError):
        request = None
    reason = validate(request)
    status = 422 if reason else 200
    if reason:
        payload.update(reason=reason)
    else:
        try:
            features, event = assemble(request, bundle.store, bundle.policy)
        except FeatureUnavailable as exc:
            status = 503
            payload.update(reason=str(exc))
        except TimeoutError:
            status = 503
            payload.update(reason="feature_timeout")
        else:
            estimate = bundle.predictor.predict(features)
            low, high = bundle.predictor.band(estimate)
            payload.update(
                order_id=request["order_id"], eta_hours=estimate, interval90_hours=[low, high],
                feature_event_id=event.event_id,
            )
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    return Reply(status, payload, encoded, (perf_counter_ns() - begin) / 1e6)


def make_server(bundle, host="127.0.0.1", port=0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(3)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, fmt, *args):
            pass

        def send_json(self, status, encoded, elapsed_ms=None):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            if elapsed_ms is not None:
                self.send_header("X-Service-Ms", f"{elapsed_ms:.6f}")
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path == "/health":
                encoded = json.dumps({"status": "ready", "version": bundle.version}).encode()
                self.send_json(200, encoded)
            else:
                self.send_json(404, b'{"reason":"unknown_endpoint"}')

        def do_POST(self):
            if self.path != "/predict":
                self.send_json(404, b'{"reason":"unknown_endpoint"}')
                self.close_connection = True
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_BODY:
                self.send_json(413 if length > MAX_BODY else 400, b'{"reason":"invalid_body_size"}')
                self.close_connection = True
                return
            try:
                body = self.rfile.read(length)
            except TimeoutError:
                self.send_json(408, b'{"reason":"body_timeout"}')
                self.close_connection = True
                return
            reply = dispatch(bundle, body)
            self.send_json(reply.status, reply.encoded, reply.elapsed_ms)

    return ThreadingHTTPServer((host, port), Handler)
