"""
Recipe 11.1 (sidecar): Planes 4 + 5 of the reference architecture in one small process.

  * ControllerReceiver (Recipe 4.1) on TELEMETRY_LISTEN  -> validated line-protocol samples
  * /metrics (Recipe 9.1) on METRICS_LISTEN              -> Prometheus scrape target
  * status-file bridge: STATUS_DIR/weights_verified (JSON {"ok": bool}) written by the init
    container, STATUS_DIR/fwg_status.json (JSON {"fast_weight_integrity": bool}) written by the
    engine's FastWeightGuard integration, become the two security gauges
  * AlertEvaluator -> RFC 5424 syslog to SIEM_HOST:SIEM_PORT (if configured)

A missing status file means "not yet known": the gauge is left unset (no series) rather than
reported as 0, so a pod that is still starting does not page anyone.

Environment: STATUS_DIR, TELEMETRY_LISTEN, METRICS_LISTEN, REPLICA_NAME, SIEM_HOST, SIEM_PORT, SIEM_PROTO
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from typing import Optional, Tuple

from recipe_4_1_telemetry_collector import ControllerReceiver
from recipe_9_1_vllm_security_metrics import (AlertEvaluator, Counter, SecurityMetrics, SyslogAdapter,
                                              serve_metrics)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _hostport(s: str) -> Tuple[str, int]:
    h, _, p = s.rpartition(":")
    return h, int(p)


class Sidecar:
    def __init__(self, status_dir: str, telemetry_listen=("127.0.0.1", 0), metrics_listen=("127.0.0.1", 0),
                 replica: str = "replica-0", syslog: Optional[SyslogAdapter] = None, log_dir: Optional[str] = None):
        self.status_dir = status_dir
        self.metrics = SecurityMetrics(replica)
        self.samples = self.metrics.registry.register(Counter("llm_telemetry_samples_total", "Samples accepted by the controller."))
        self.rejects = self.metrics.registry.register(Counter("llm_telemetry_rejected_total", "Samples refused by the quality gate."))
        self.alerts = AlertEvaluator(self.metrics, syslog)
        self._log_dir = log_dir or tempfile.mkdtemp(prefix="telemetry-")
        self.controller = ControllerReceiver(os.path.join(self._log_dir, "telemetry.log"), *telemetry_listen)
        self.http, self.metrics_address = serve_metrics(self.metrics.registry, *metrics_listen)
        self._seen_samples = 0
        self._seen_rejects = 0

    def poll_once(self) -> list:
        w = _read_json(os.path.join(self.status_dir, "weights_verified"))
        if w is not None and "ok" in w:
            self.metrics.set_weight_hash_verified(bool(w["ok"]))
        f = _read_json(os.path.join(self.status_dir, "fwg_status.json"))
        if f is not None and "fast_weight_integrity" in f:
            self.metrics.set_fast_weight_integrity(bool(f["fast_weight_integrity"]))
        n, r = self.controller.received, sum(self.controller.gate.rejects.values()) + self.controller.malformed
        if n > self._seen_samples:
            self.samples.inc(n - self._seen_samples, replica=self.metrics.replica)
            self._seen_samples = n
        if r > self._seen_rejects:
            self.rejects.inc(r - self._seen_rejects, replica=self.metrics.replica)
            self._seen_rejects = r
        return self.alerts.evaluate()

    def close(self) -> None:
        self.http.shutdown(); self.controller.close()


def main() -> None:
    env = os.environ.get
    syslog = None
    if env("SIEM_HOST"):
        syslog = SyslogAdapter((env("SIEM_HOST"), int(env("SIEM_PORT", "514"))), proto=env("SIEM_PROTO", "udp"))
    sc = Sidecar(env("STATUS_DIR", "/run/secure"),
                 _hostport(env("TELEMETRY_LISTEN", "127.0.0.1:9109")),
                 _hostport(env("METRICS_LISTEN", "0.0.0.0:9100")),
                 env("REPLICA_NAME", "replica-0"), syslog)
    print(f"sidecar up: telemetry {sc.controller.address}, metrics {sc.metrics_address}", flush=True)
    while True:
        for ev in sc.poll_once():
            print("ALERT", json.dumps(ev), flush=True)
        time.sleep(5)


def selftest() -> None:
    import socket
    import urllib.request
    with tempfile.TemporaryDirectory() as d:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(2)
        sc = Sidecar(d, replica="t0", syslog=SyslogAdapter(rx.getsockname(), hostname="h"))
        assert sc.poll_once() == []
        body = urllib.request.urlopen("http://%s:%d/metrics" % sc.metrics_address, timeout=3).read().decode()
        assert "vllm:weight_hash_verified{" not in body
        print("[ok] no status files yet: gauges unset, no alerts (a starting pod does not page)")

        json.dump({"ok": True}, open(os.path.join(d, "weights_verified"), "w"))
        json.dump({"fast_weight_integrity": True}, open(os.path.join(d, "fwg_status.json"), "w"))
        assert sc.poll_once() == []
        body = urllib.request.urlopen("http://%s:%d/metrics" % sc.metrics_address, timeout=3).read().decode()
        assert 'vllm:fast_weight_integrity{replica="t0"} 1.0' in body
        print("[ok] status files become gauges (fast_weight_integrity 1.0)")

        json.dump({"fast_weight_integrity": False}, open(os.path.join(d, "fwg_status.json"), "w"))
        ev = sc.poll_once()
        assert ev and ev[0]["alert"] == "FastWeightIntegrityFailed"
        assert b"FastWeightIntegrityFailed" in rx.recv(4096)
        print("[ok] integrity failure -> alert event -> RFC 5424 message at the SIEM socket")

        from recipe_4_1_telemetry_collector import TelemetryCollector
        col = TelemetryCollector(sc.controller.address)
        col.record_kv_cache(10, 100); col.record_kv_cache(500, 100)   # second is implausible: dropped at source
        col.close(); time.sleep(0.3); sc.poll_once()
        body = urllib.request.urlopen("http://%s:%d/metrics" % sc.metrics_address, timeout=3).read().decode()
        assert 'llm_telemetry_samples_total{replica="t0"} 1.0' in body
        print("[ok] controller samples counted on /metrics")
        sc.close(); rx.close()


if __name__ == "__main__":
    import sys
    selftest() if "--selftest" in sys.argv else main()
