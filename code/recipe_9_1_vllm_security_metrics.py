"""
Recipe 9.1: Hooking Inference-Server Metrics into a SIEM

Dependency-free (stdlib only). Provides:
  * MetricsRegistry / Counter / Gauge / Histogram  -> Prometheus text exposition format 0.0.4
  * SecurityMetrics   the metric set from the monograph, incl. weight_hash_verified gauge and
                      routing_entropy histogram, plus the fast_weight_integrity gauge (Recipe 10.1)
  * serve_metrics     /metrics HTTP endpoint (binds 127.0.0.1 by default)
  * SyslogAdapter     RFC 5424 structured-data forwarder (UDP or TCP) for any SIEM
  * AlertEvaluator    edge-triggered alert rules, including the required
                      "weight_hash_verified drops to zero on any replica" rule; also renders an
                      equivalent Prometheus rule file

Integration with vLLM: vLLM exposes its own /metrics; scrape both, or call SecurityMetrics from a
custom stat logger / the init-container verification step. Nothing here imports vLLM.
"""

from __future__ import annotations

import http.server
import math
import socket
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

LabelKey = Tuple[Tuple[str, str], ...]


def _lk(labels: Dict[str, str]) -> LabelKey:
    return tuple(sorted(labels.items()))


def _fmt_labels(key: LabelKey, extra: Sequence[Tuple[str, str]] = ()) -> str:
    items = list(key) + list(extra)
    if not items:
        return ""
    esc = lambda v: str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
    return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in items) + "}"


def _fmt_val(v: float) -> str:
    if math.isinf(v):
        return "+Inf" if v > 0 else "-Inf"
    return repr(float(v))


class _Metric:
    kind = "untyped"

    def __init__(self, name: str, help_: str):
        self.name, self.help = name, help_
        self._lock = threading.Lock()

    def render(self) -> List[str]:
        raise NotImplementedError


class Counter(_Metric):
    kind = "counter"

    def __init__(self, name, help_):
        super().__init__(name, help_); self._v: Dict[LabelKey, float] = {}

    def inc(self, amount: float = 1.0, **labels):
        if amount < 0:
            raise ValueError("counters only go up")
        with self._lock:
            k = _lk(labels); self._v[k] = self._v.get(k, 0.0) + amount

    def render(self):
        with self._lock:
            return [f"{self.name}{_fmt_labels(k)} {_fmt_val(v)}" for k, v in sorted(self._v.items())]


class Gauge(_Metric):
    kind = "gauge"

    def __init__(self, name, help_):
        super().__init__(name, help_); self._v: Dict[LabelKey, float] = {}

    def set(self, value: float, **labels):
        with self._lock:
            self._v[_lk(labels)] = float(value)

    def get(self, **labels) -> Optional[float]:
        return self._v.get(_lk(labels))

    def items(self) -> List[Tuple[Dict[str, str], float]]:
        with self._lock:
            return [(dict(k), v) for k, v in self._v.items()]

    def render(self):
        with self._lock:
            return [f"{self.name}{_fmt_labels(k)} {_fmt_val(v)}" for k, v in sorted(self._v.items())]


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, name, help_, buckets: Sequence[float]):
        super().__init__(name, help_)
        self.buckets = sorted(buckets)
        self._d: Dict[LabelKey, dict] = {}

    def observe(self, value: float, **labels):
        with self._lock:
            d = self._d.setdefault(_lk(labels), {"b": [0] * len(self.buckets), "sum": 0.0, "n": 0})
            for i, ub in enumerate(self.buckets):
                if value <= ub:
                    d["b"][i] += 1
            d["sum"] += value; d["n"] += 1

    def render(self):
        out = []
        with self._lock:
            for k, d in sorted(self._d.items()):
                for ub, c in zip(self.buckets, d["b"]):
                    out.append(f"{self.name}_bucket{_fmt_labels(k, [('le', _fmt_val(ub))])} {c}")
                out.append(f"{self.name}_bucket{_fmt_labels(k, [('le', '+Inf')])} {d['n']}")
                out.append(f"{self.name}_sum{_fmt_labels(k)} {_fmt_val(d['sum'])}")
                out.append(f"{self.name}_count{_fmt_labels(k)} {d['n']}")
        return out


class MetricsRegistry:
    def __init__(self):
        self._m: Dict[str, _Metric] = {}

    def register(self, m: _Metric) -> _Metric:
        if m.name in self._m:
            raise ValueError(f"duplicate metric {m.name}")
        self._m[m.name] = m
        return m

    def render(self) -> str:
        lines = []
        for m in self._m.values():
            lines += [f"# HELP {m.name} {m.help}", f"# TYPE {m.name} {m.kind}"] + m.render()
        return "\n".join(lines) + "\n"


class SecurityMetrics:
    """The metric set required by the Plane 3/4 smoke tests (see execution-notes.md)."""

    LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)
    ENTROPY_BUCKETS = (0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6)

    def __init__(self, replica: str = "replica-0", registry: Optional[MetricsRegistry] = None):
        self.replica = replica
        self.registry = registry or MetricsRegistry()
        r = self.registry.register
        self.requests_total = r(Counter("vllm:requests_total", "Inference requests served."))
        self.latency_seconds = r(Histogram("vllm:latency_seconds", "End-to-end request latency.", self.LATENCY_BUCKETS))
        self.weight_hash_verified = r(Gauge("vllm:weight_hash_verified", "1 if loaded weights match the pinned hash, else 0."))
        self.fast_weight_integrity = r(Gauge("vllm:fast_weight_integrity", "1 if fast-weight MAC chain verified, else 0."))
        self.routing_entropy = r(Histogram("vllm:routing_entropy_bits", "Expert-routing entropy per step (bits).", self.ENTROPY_BUCKETS))
        self.integrity_failures_total = r(Counter("vllm:integrity_failures_total", "Integrity check failures by kind."))

    def observe_request(self, latency_s: float, routing_entropy_bits: Optional[float] = None) -> None:
        self.requests_total.inc(replica=self.replica)
        self.latency_seconds.observe(latency_s, replica=self.replica)
        if routing_entropy_bits is not None:
            self.routing_entropy.observe(routing_entropy_bits, replica=self.replica)

    def set_weight_hash_verified(self, ok: bool) -> None:
        self.weight_hash_verified.set(1.0 if ok else 0.0, replica=self.replica)
        if not ok:
            self.integrity_failures_total.inc(kind="weight_hash", replica=self.replica)

    def set_fast_weight_integrity(self, ok: bool) -> None:
        self.fast_weight_integrity.set(1.0 if ok else 0.0, replica=self.replica)
        if not ok:
            self.integrity_failures_total.inc(kind="fast_weight", replica=self.replica)


def serve_metrics(registry: MetricsRegistry, host: str = "127.0.0.1", port: int = 0):
    """Start a /metrics endpoint in a daemon thread. Returns (server, (host, port))."""
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/metrics":
                self.send_error(404); return
            body = registry.render().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):  # keep stdout clean
            pass

    srv = http.server.ThreadingHTTPServer((host, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address


# ----------------------------------------------------------------------------- syslog / SIEM
class SyslogAdapter:
    """RFC 5424 forwarder. SD-ID uses the documentation enterprise number 32473 (RFC 5612):
    replace `sd_id` with your own registered `name@<PEN>` before production use."""

    FACILITY_AUTH = 4
    SEV = {"emerg": 0, "alert": 1, "crit": 2, "err": 3, "warning": 4, "notice": 5, "info": 6, "debug": 7}

    def __init__(self, address: Tuple[str, int], proto: str = "udp", app: str = "llm-security",
                 hostname: Optional[str] = None, sd_id: str = "sec@32473"):
        self.address, self.proto, self.app = address, proto, app
        self.hostname = hostname or socket.gethostname() or "-"
        self.sd_id = sd_id
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM if proto == "udp" else socket.SOCK_STREAM)
        if proto == "tcp":
            self._sock.connect(address)

    @staticmethod
    def _sd_escape(v: str) -> str:
        return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("]", "\\]")

    def format(self, severity: str, msgid: str, message: str, data: Dict[str, str]) -> str:
        pri = self.FACILITY_AUTH * 8 + self.SEV[severity]
        ts = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time() * 1000) % 1000:03d}Z"
        sd = "[" + self.sd_id + "".join(f' {k}="{self._sd_escape(v)}"' for k, v in sorted(data.items())) + "]" if data else "-"
        return f"<{pri}>1 {ts} {self.hostname} {self.app} {_pid()} {msgid} {sd} {message}"

    def send(self, severity: str, msgid: str, message: str, data: Dict[str, str]) -> str:
        line = self.format(severity, msgid, message, data)
        payload = line.encode("utf-8")
        if self.proto == "udp":
            self._sock.sendto(payload, self.address)
        else:  # RFC 6587 octet-counting framing
            self._sock.sendall(f"{len(payload)} ".encode() + payload)
        return line

    def close(self):
        self._sock.close()


def _pid() -> str:
    import os
    return str(os.getpid())


# ----------------------------------------------------------------------------- alerting
class AlertRule:
    def __init__(self, name: str, gauge: Gauge, predicate: Callable[[float], bool], expr: str,
                 severity: str = "crit", summary: str = ""):
        self.name, self.gauge, self.predicate, self.expr, self.severity, self.summary = name, gauge, predicate, expr, severity, summary


class AlertEvaluator:
    """Edge-triggered: sends one SIEM event when a (rule, replica) starts firing and one on recovery."""

    def __init__(self, metrics: SecurityMetrics, syslog: Optional[SyslogAdapter] = None):
        g = metrics
        self.rules = [
            AlertRule("WeightHashVerificationFailed", g.weight_hash_verified, lambda v: v == 0.0,
                      "vllm:weight_hash_verified == 0", "crit", "Loaded weights do not match the pinned hash"),
            AlertRule("FastWeightIntegrityFailed", g.fast_weight_integrity, lambda v: v < 1.0,
                      "vllm:fast_weight_integrity < 1", "crit", "Fast-weight MAC chain failed verification"),
        ]
        self.syslog = syslog
        self._firing: set = set()
        self.log: List[dict] = []

    def evaluate(self) -> List[dict]:
        events = []
        for rule in self.rules:
            for labels, v in rule.gauge.items():
                key = (rule.name, tuple(sorted(labels.items())))
                bad = rule.predicate(v)
                if bad and key not in self._firing:
                    self._firing.add(key); events.append(self._event(rule, labels, "firing"))
                elif not bad and key in self._firing:
                    self._firing.discard(key); events.append(self._event(rule, labels, "resolved"))
        return events

    def _event(self, rule: AlertRule, labels: Dict[str, str], state: str) -> dict:
        ev = {"alert": rule.name, "state": state, "severity": rule.severity, **labels, "summary": rule.summary}
        self.log.append(ev)
        if self.syslog:
            self.syslog.send("crit" if state == "firing" else "notice", rule.name,
                             f"{rule.name} {state}: {rule.summary}",
                             {"alert": rule.name, "state": state, **labels})
        return ev

    def prometheus_rules_yaml(self) -> str:
        out = ["groups:", "  - name: llm-security", "    rules:"]
        for r in self.rules:
            out += [f"      - alert: {r.name}", f"        expr: {r.expr}", "        for: 0m",
                    f"        labels: {{severity: critical}}",
                    f"        annotations: {{summary: \"{r.summary}\"}}"]
        return "\n".join(out) + "\n"


def selftest() -> None:
    import urllib.request

    m = SecurityMetrics("r1")
    m.observe_request(0.03, 2.1); m.observe_request(0.4, 1.2)
    m.set_weight_hash_verified(True); m.set_fast_weight_integrity(True)

    srv, (host, port) = serve_metrics(m.registry)
    body = urllib.request.urlopen(f"http://{host}:{port}/metrics", timeout=3).read().decode()
    srv.shutdown()
    for needle in ('vllm:requests_total{replica="r1"} 2.0',
                   'vllm:fast_weight_integrity{replica="r1"} 1.0',
                   'vllm:weight_hash_verified{replica="r1"} 1.0',
                   'vllm:latency_seconds_count{replica="r1"} 2',
                   'vllm:latency_seconds_bucket{replica="r1",le="+Inf"} 2',
                   'vllm:routing_entropy_bits_bucket{replica="r1",le="2.0"} 1',
                   "# TYPE vllm:latency_seconds histogram"):
        assert needle in body, f"missing: {needle}\n{body}"
    print("[ok] /metrics exposition contains required counters, gauges, histograms")

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(2)
    sl = SyslogAdapter(rx.getsockname(), hostname="host1")
    ev = AlertEvaluator(m, sl)
    assert ev.evaluate() == []
    print("[ok] healthy replica: no alerts")

    m.set_weight_hash_verified(False)
    events = ev.evaluate()
    assert [e["alert"] for e in events] == ["WeightHashVerificationFailed"] and events[0]["state"] == "firing"
    msg = rx.recv(4096).decode()
    assert msg.startswith("<34>1 ") and 'alert="WeightHashVerificationFailed"' in msg and 'replica="r1"' in msg, msg
    print("[ok] weight_hash_verified -> 0 fires alert; RFC 5424 message delivered:", msg[:60] + "...")

    assert ev.evaluate() == []
    print("[ok] edge-triggered: no duplicate event while still firing")

    m.set_weight_hash_verified(True)
    assert ev.evaluate()[0]["state"] == "resolved"
    rx.recv(4096)
    m.set_fast_weight_integrity(False)
    assert ev.evaluate()[0]["alert"] == "FastWeightIntegrityFailed"
    print("[ok] recovery and fast-weight alert paths")

    assert SyslogAdapter._sd_escape('a"b]c\\d') == 'a\\"b\\]c\\\\d'
    yaml_text = ev.prometheus_rules_yaml()
    assert "alert: WeightHashVerificationFailed" in yaml_text and "vllm:weight_hash_verified == 0" in yaml_text
    print("[ok] SD escaping; Prometheus rule file rendered")
    rx.close(); sl.close()


if __name__ == "__main__":
    selftest()
