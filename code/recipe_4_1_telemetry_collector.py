"""
Recipe 4.1: Lightweight Telemetry Collector for Inference Servers (Apple-II inspired)

Mirrors the 1988 Apple II collector architecture:
  * remote acquisition over one "wire"  -> in-process collector, one line-protocol socket
  * in-line data-quality gating         -> QualityGate drops bad samples at the source
  * field-reprogrammable logic          -> gate rules are JSON, reloadable without a restart
  * controller + floppy                 -> ControllerReceiver re-validates and appends to a log

The collector is engine-agnostic (stdlib only): call record_token_latency / record_routing /
record_kv_cache from your engine's step callback (vLLM, SGLang, ...). The inference path never
blocks: samples go to a bounded queue and are dropped (and counted) on overflow.

Wire format (InfluxDB-style line protocol):
    measurement,tag=value field=1.5,count=3i <unix-nanoseconds>
"""

from __future__ import annotations

import json
import math
import queue
import socket
import socketserver
import threading
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------------- line protocol
def _esc(s: str) -> str:
    return str(s).replace("\\", "\\\\").replace(",", "\\,").replace(" ", "\\ ").replace("=", "\\=")


def encode_line(measurement: str, tags: Dict[str, str], fields: Dict[str, float], ts_ns: Optional[int]) -> str:
    tag_s = "".join(f",{_esc(k)}={_esc(v)}" for k, v in sorted(tags.items()))
    parts = []
    for k, v in sorted(fields.items()):
        parts.append(f"{_esc(k)}={int(v)}i" if isinstance(v, int) and not isinstance(v, bool) else f"{_esc(k)}={float(v)!r}")
    line = f"{_esc(measurement)}{tag_s} {','.join(parts)}"
    return line + (f" {ts_ns}" if ts_ns is not None else "")


def _split_unescaped(s: str, sep: str) -> List[str]:
    out, cur, i = [], "", 0
    while i < len(s):
        if s[i] == "\\" and i + 1 < len(s):
            cur += s[i:i + 2]; i += 2; continue
        if s[i] == sep:
            out.append(cur); cur = ""
        else:
            cur += s[i]
        i += 1
    out.append(cur)
    return out


def _unesc(s: str) -> str:
    return s.replace("\\,", ",").replace("\\ ", " ").replace("\\=", "=").replace("\\\\", "\\")


def parse_line(line: str) -> Tuple[str, Dict[str, str], Dict[str, float], Optional[int]]:
    """Inverse of encode_line. Raises ValueError on malformed input."""
    sections = _split_unescaped(line.strip(), " ")
    if len(sections) not in (2, 3):
        raise ValueError("expected 'measurement[,tags] fields [timestamp]'")
    head = _split_unescaped(sections[0], ",")
    measurement, tags = _unesc(head[0]), {}
    for t in head[1:]:
        k, _, v = t.partition("=")
        if not k or not _:
            raise ValueError("bad tag")
        tags[_unesc(k)] = _unesc(v)
    fields = {}
    for f in _split_unescaped(sections[1], ","):
        k, eq, v = f.partition("=")
        if not eq:
            raise ValueError("bad field")
        fields[_unesc(k)] = float(v[:-1]) if v.endswith("i") else float(v)
    ts = int(sections[2]) if len(sections) == 3 else None
    return measurement, tags, fields, ts


# ----------------------------------------------------------------------------- quality gate
DEFAULT_RULES = {
    "require_timestamp": True,
    "max_future_skew_s": 300,
    "max_age_s": 3600,
    "latency_seconds": {"min_exclusive": 0.0, "max": 120.0},
    "kv_cache_utilisation": {"min": 0.0, "max": 1.0},
    "routing_entropy_bits": {"min": 0.0, "max": 16.0},
}


class QualityGate:
    """Drops samples with missing timestamps or implausible values; counts rejects by reason."""

    def __init__(self, rules: Optional[dict] = None):
        self.rules = dict(DEFAULT_RULES, **(rules or {}))
        self.rejects: Counter = Counter()
        self.accepted = 0
        self._lock = threading.Lock()

    def load_rules(self, json_text: str) -> None:
        """Field-reprogrammable: swap rules at runtime (Principle 4.3)."""
        new = json.loads(json_text)
        with self._lock:
            self.rules = dict(DEFAULT_RULES, **new)

    def check(self, fields: Dict[str, float], ts_ns: Optional[int], now: Optional[float] = None) -> Optional[str]:
        """Return a reject reason, or None if the sample is acceptable."""
        with self._lock:
            r = self.rules
        now = time.time() if now is None else now
        if ts_ns is None:
            if r["require_timestamp"]:
                return "missing_timestamp"
        else:
            t = ts_ns / 1e9
            if t - now > r["max_future_skew_s"]:
                return "timestamp_in_future"
            if now - t > r["max_age_s"]:
                return "timestamp_too_old"
        for name, v in fields.items():
            if not math.isfinite(v):
                return f"non_finite:{name}"
            b = r.get(name)
            if b:
                if "min" in b and v < b["min"]:
                    return f"below_min:{name}"
                if "min_exclusive" in b and v <= b["min_exclusive"]:
                    return f"below_min:{name}"
                if "max" in b and v > b["max"]:
                    return f"above_max:{name}"
        return None

    def admit(self, fields, ts_ns, now=None) -> bool:
        reason = self.check(fields, ts_ns, now)
        with self._lock:
            if reason:
                self.rejects[reason] += 1
            else:
                self.accepted += 1
        return reason is None


def routing_entropy_bits(expert_counts: List[int]) -> float:
    """Shannon entropy (bits) of the expert-selection distribution for a batch/step."""
    total = sum(expert_counts)
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in expert_counts if c > 0)


# ----------------------------------------------------------------------------- collector
class TelemetryCollector:
    """In-process, non-blocking collector. Address: (host, port) TCP or a str path for a Unix socket."""

    def __init__(self, address, gate: Optional[QualityGate] = None, queue_size: int = 10_000,
                 source: str = "worker0", reconnect_s: float = 1.0):
        self.address, self.gate, self.source = address, gate or QualityGate(), source
        self._q: "queue.Queue[str]" = queue.Queue(maxsize=queue_size)
        self.dropped_overflow = 0
        self.sent = 0
        self._reconnect_s = reconnect_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="telemetry-sender", daemon=True)
        self._thread.start()

    # --- recording API (called from the inference path; never blocks) ---
    def _emit(self, measurement: str, tags: Dict[str, str], fields: Dict[str, float], ts_ns: Optional[int]) -> bool:
        if not self.gate.admit(fields, ts_ns):
            return False
        line = encode_line(measurement, dict(tags, source=self.source), fields, ts_ns)
        try:
            self._q.put_nowait(line)
            return True
        except queue.Full:
            self.dropped_overflow += 1
            return False

    def record_token_latency(self, request_id: str, token_index: int, seconds: float, ts_ns: Optional[int] = None):
        return self._emit("token_latency", {"request": request_id},
                          {"latency_seconds": seconds, "token_index": int(token_index)},
                          time.time_ns() if ts_ns is None else ts_ns)

    def record_routing(self, layer: int, expert_counts: List[int], ts_ns: Optional[int] = None):
        return self._emit("routing", {"layer": str(layer)},
                          {"routing_entropy_bits": routing_entropy_bits(expert_counts)},
                          time.time_ns() if ts_ns is None else ts_ns)

    def record_kv_cache(self, used_blocks: int, total_blocks: int, ts_ns: Optional[int] = None):
        util = used_blocks / total_blocks if total_blocks else float("nan")
        return self._emit("kv_cache", {}, {"kv_cache_utilisation": util},
                          time.time_ns() if ts_ns is None else ts_ns)

    # --- sender thread ---
    def _connect(self) -> socket.socket:
        fam = socket.AF_UNIX if isinstance(self.address, str) else socket.AF_INET
        s = socket.socket(fam, socket.SOCK_STREAM)
        s.settimeout(2.0)
        s.connect(self.address)
        return s

    def _run(self) -> None:
        sock = None
        while not (self._stop.is_set() and self._q.empty()):
            try:
                line = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            while sock is None and not self._stop.is_set():
                try:
                    sock = self._connect()
                except OSError:
                    time.sleep(self._reconnect_s)
            if sock is None:
                return
            try:
                sock.sendall((line + "\n").encode())
                self.sent += 1
            except OSError:
                sock.close(); sock = None
                try:
                    self._q.put_nowait(line)
                except queue.Full:
                    self.dropped_overflow += 1
        if sock:
            sock.close()

    def close(self, drain_timeout: float = 3.0) -> None:
        end = time.time() + drain_timeout
        while not self._q.empty() and time.time() < end:
            time.sleep(0.02)
        self._stop.set()
        self._thread.join(timeout=2.0)

    def stats(self) -> dict:
        return {"sent": self.sent, "dropped_overflow": self.dropped_overflow,
                "accepted": self.gate.accepted, "rejected": dict(self.gate.rejects)}


# ----------------------------------------------------------------------------- controller
class ControllerReceiver:
    """The 'Apple II controller': accepts lines, re-validates quality, appends to a log ('floppy')."""

    def __init__(self, log_path: str, host: str = "127.0.0.1", port: int = 0, gate: Optional[QualityGate] = None):
        self.gate, self.log_path = gate or QualityGate(), log_path
        self.received = 0
        self.malformed = 0
        self._log_lock = threading.Lock()
        outer = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                for raw in self.rfile:
                    if len(raw) > 8192:
                        outer.malformed += 1; continue
                    line = raw.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    try:
                        _, _, fields, ts = parse_line(line)
                    except ValueError:
                        outer.malformed += 1; continue
                    if outer.gate.admit(fields, ts):
                        with outer._log_lock, open(outer.log_path, "a") as f:
                            f.write(line + "\n")
                        outer.received += 1

        self._srv = socketserver.ThreadingTCPServer((host, port), Handler)
        self._srv.daemon_threads = True
        self.address = self._srv.server_address
        self._t = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._t.start()

    def close(self) -> None:
        self._srv.shutdown(); self._srv.server_close()


def selftest() -> None:
    import tempfile, os
    # encode/parse round trip incl. escaping
    line = encode_line("kv cache", {"src,a": "x y"}, {"u": 0.5, "n": 3}, 1700000000000000000)
    m, tags, fields, ts = parse_line(line)
    assert (m, tags, fields, ts) == ("kv cache", {"src,a": "x y"}, {"u": 0.5, "n": 3.0}, 1700000000000000000), (m, tags, fields, ts)
    print("[ok] line-protocol round trip (with escaping)")

    assert abs(routing_entropy_bits([1, 1, 1, 1]) - 2.0) < 1e-12 and routing_entropy_bits([5, 0, 0]) == 0.0
    print("[ok] routing entropy: uniform over 4 experts = 2 bits, collapsed = 0 bits")

    g = QualityGate(); now = time.time()
    assert g.check({"latency_seconds": 0.02}, int(now * 1e9), now) is None
    assert g.check({"latency_seconds": 0.02}, None, now) == "missing_timestamp"
    assert g.check({"latency_seconds": 9999.0}, int(now * 1e9), now) == "above_max:latency_seconds"
    assert g.check({"latency_seconds": -1.0}, int(now * 1e9), now) == "below_min:latency_seconds"
    assert g.check({"kv_cache_utilisation": 1.4}, int(now * 1e9), now) == "above_max:kv_cache_utilisation"
    assert g.check({"latency_seconds": float("nan")}, int(now * 1e9), now) == "non_finite:latency_seconds"
    assert g.check({"latency_seconds": 0.1}, int((now + 4000) * 1e9), now) == "timestamp_in_future"
    print("[ok] quality gate rejects missing/implausible/non-finite/skewed samples")

    g.load_rules(json.dumps({"latency_seconds": {"min_exclusive": 0.0, "max": 0.5}}))
    assert g.check({"latency_seconds": 1.0}, int(now * 1e9), now) == "above_max:latency_seconds"
    print("[ok] gate rules reprogrammed at runtime")

    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "telemetry.log")
        ctl = ControllerReceiver(log)
        col = TelemetryCollector(ctl.address, source="selftest")
        for i in range(50):
            col.record_token_latency("req1", i, 0.01 + i * 1e-4)
        col.record_token_latency("req1", 99, 500.0)                   # implausible -> dropped at source
        col.record_routing(3, [10, 10, 10, 10])
        col.record_kv_cache(40, 100)
        col.record_kv_cache(1, 0)                                      # NaN utilisation -> dropped
        col.close()
        time.sleep(0.3)
        ctl.close()
        assert col.stats()["sent"] == 52 and col.stats()["accepted"] == 52, col.stats()
        assert col.stats()["rejected"] == {"above_max:latency_seconds": 1, "non_finite:kv_cache_utilisation": 1}, col.stats()
        assert ctl.received == 52 and ctl.malformed == 0, (ctl.received, ctl.malformed)
        assert len(open(log).read().splitlines()) == 52
        print(f"[ok] end-to-end over TCP: 52 samples logged, 2 dropped at source ({col.stats()['rejected']})")

        ctl2 = ControllerReceiver(os.path.join(d, "t2.log"))
        s = socket.create_connection(ctl2.address)
        s.sendall(b"garbage line\n" + encode_line("m", {}, {"latency_seconds": 0.1}, None).encode() + b"\n")
        s.close(); time.sleep(0.2); ctl2.close()
        assert ctl2.malformed == 1 and ctl2.gate.rejects["missing_timestamp"] == 1 and ctl2.received == 0
        print("[ok] controller re-validates independently (malformed + untimestamped lines refused)")

    c = TelemetryCollector(("127.0.0.1", 9), queue_size=3, reconnect_s=0.05)   # nothing listening
    for i in range(20):
        c.record_kv_cache(1, 2)
    assert c.dropped_overflow > 0
    c._stop.set()
    print(f"[ok] bounded queue: inference path never blocked, {c.dropped_overflow} samples dropped on overflow")


if __name__ == "__main__":
    selftest()
