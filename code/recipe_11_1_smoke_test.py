"""
Recipe 11.1 (smoke test): the five-plane readiness gate.

Runs the Plane 1-5 checks from logs/execution-notes.md and writes the ready file only if every
check passes, so the pod's readinessProbe keeps the replica out of the Service until then.

  Plane 1  signed manifest: epoch >= 1, plaintext/ciphertext hashes present, Ed25519 signature valid;
           artifact auditor (Recipe 3.1) accepts the weight file; AES-GCM round trip (Recipe 7.1)
  Plane 2  attestation evidence (Recipe 5.1 verifier interface): hardware-rooted unless --dev
  Plane 3  fast-weight MAC chain runs clean AND an injected tamper is caught (negative control)
  Plane 4  telemetry emitted end to end through the quality gate; required metrics present
  Plane 5  required alerts registered and a simulated failure fires one

Usage:
    python recipe_11_1_smoke_test.py --dev [--ready-file /run/secure/ready] [--json]
Without --dev, plane 2 fails unless the verifier reports hardware-rooted evidence (the bundled
SoftwareAttestation never does: wire in a real TDX / NVIDIA CC verifier for production).
Self-contained demo mode builds its own tiny encrypted artifact; in a pod, point --artifact /
--manifest at the real files instead.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
import time
import urllib.request
from typing import Callable, List, Tuple

import numpy as np

from recipe_3_1_artifact_auditor import audit_path, sha256_file
from recipe_4_1_telemetry_collector import ControllerReceiver, TelemetryCollector
from recipe_5_1_secure_diagnostic_agent import AttestationVerifier, SoftwareAttestation
from recipe_7_1_safetensors_encryption import SafetensorsEncryptor
from recipe_9_1_vllm_security_metrics import AlertEvaluator, SecurityMetrics, SyslogAdapter, serve_metrics
from recipe_10_1_integrity_checked_deltanet import IntegrityError, IntegrityMonitor, MACChain
from recipe_12_1_integrity_benchmark import run_guarded, _inputs

REQUIRED_METRICS = ("vllm:requests_total", "vllm:latency_seconds_count", "vllm:weight_hash_verified",
                    "vllm:fast_weight_integrity", "vllm:routing_entropy_bits_count")
REQUIRED_ALERTS = {"WeightHashVerificationFailed", "FastWeightIntegrityFailed"}


# ----------------------------------------------------------------------------- manifest signing
def canonical(manifest: dict) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def sign_manifest(manifest: dict, private_key) -> dict:
    return dict(manifest, signature=private_key.sign(canonical(manifest)).hex())


def verify_manifest(manifest: dict, public_key) -> bool:
    from cryptography.exceptions import InvalidSignature
    try:
        public_key.verify(bytes.fromhex(manifest.get("signature", "")), canonical(manifest))
        return True
    except (InvalidSignature, ValueError):
        return False


# ----------------------------------------------------------------------------- planes
def plane1(workdir: str) -> List[Tuple[str, bool, str]]:
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):  # recipe 7.1 prints progress; keep the report clean
        return _plane1(workdir)


def _plane1(workdir: str) -> List[Tuple[str, bool, str]]:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    import struct
    out = []
    st = os.path.join(workdir, "model.safetensors")
    payload = np.arange(64, dtype=np.float32).tobytes()
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [64], "data_offsets": [0, len(payload)]}}).encode()
    open(st, "wb").write(struct.pack("<Q", len(hdr)) + hdr + payload)

    enc = SafetensorsEncryptor(os.urandom(32))
    em = enc.encrypt(st, st + ".enc")
    manifest = sign_manifest({"epoch": em.epoch, "plaintext_hash": em.plaintext_hash,
                              "ciphertext_hash": em.ciphertext_hash}, (sk := Ed25519PrivateKey.generate()))
    ok = manifest["epoch"] >= 1 and manifest["plaintext_hash"] and manifest["ciphertext_hash"] and manifest.get("signature")
    out.append(("manifest epoch>=1, hashes and signature present", bool(ok), ""))
    out.append(("manifest signature verifies", verify_manifest(manifest, sk.public_key()), ""))
    forged = dict(manifest, epoch=manifest["epoch"] + 1)
    out.append(("forged manifest rejected", not verify_manifest(forged, sk.public_key()), ""))

    pins = {"artifacts": {"model.safetensors": sha256_file(st)}}
    rep = audit_path(st, pins)
    out.append(("artifact auditor passes the weight file", rep.passed, str([f.code for f in rep.findings])))
    enc2 = SafetensorsEncryptor(enc.master_secret, enc.nvram)
    plain = enc2.decrypt(st + ".enc", st + ".dec")
    out.append(("encrypted weights decrypt to the pinned plaintext", sha256_file(st + ".dec") == pins["artifacts"]["model.safetensors"], ""))
    enc3 = SafetensorsEncryptor(enc.master_secret, (enc._current_epoch + 5).to_bytes(8, "little"))  # NVRAM already at a newer epoch
    try:
        enc3.decrypt(st + ".enc", st + ".dec2"); rolled = False
    except ValueError:
        rolled = True
    out.append(("rollback to an older epoch rejected", rolled, ""))
    return out


def plane2(dev: bool, verifier: AttestationVerifier) -> List[Tuple[str, bool, str]]:
    ev = verifier.attest()
    hw = bool(ev.get("hardware_rooted"))
    ok = hw or dev
    note = "DEV MODE: evidence is software-only, not hardware-rooted" if (dev and not hw) else ev.get("mode", "")
    return [("attestation evidence acceptable", ok, note)]


def plane3(status_file: str = "") -> List[Tuple[str, bool, str]]:
    key = os.urandom(32)
    K, V, B = _inputs(64, 8, 8, 11)
    mon = IntegrityMonitor(key, 1.0)
    run_guarded(K, V, B, mon)
    clean = mon.ok and mon.coverage() == 1.0 and MACChain.replay(key, mon.macs) == mon.chain._chain_hash
    neg = IntegrityMonitor(key, 1.0)
    try:
        run_guarded(K, V, B, neg, tamper_steps=[20]); caught = False
    except IntegrityError:
        caught = True
    if status_file:
        json.dump({"fast_weight_integrity": bool(clean and caught)}, open(status_file, "w"))
    return [("MAC chain clean over a 64-step run, chain replays", clean, mon.chain.backend),
            ("injected tamper is caught (negative control)", caught, "")]


def plane4_5() -> List[Tuple[str, bool, str]]:
    out = []
    m = SecurityMetrics("smoke")
    m.set_weight_hash_verified(True); m.set_fast_weight_integrity(True)
    with tempfile.TemporaryDirectory() as d:
        ctl = ControllerReceiver(os.path.join(d, "t.log"))
        col = TelemetryCollector(ctl.address, source="smoke")
        for i in range(10):
            t0 = time.perf_counter(); col.record_token_latency("smoke", i, 0.01); col.record_routing(0, [4, 4, 4, 4])
            m.observe_request(time.perf_counter() - t0 + 0.01, 2.0)
        col.close(); time.sleep(0.25)
        emitted = ctl.received
        ctl.close()
    out.append(("telemetry emitted through the quality gate (20 samples)", emitted == 20, f"received {emitted}"))

    srv, addr = serve_metrics(m.registry)
    body = urllib.request.urlopen("http://%s:%d/metrics" % addr, timeout=3).read().decode()
    srv.shutdown()
    missing = [n for n in REQUIRED_METRICS if n not in body]
    out.append(("required Prometheus metrics present", not missing, f"missing {missing}" if missing else ""))
    out.append(("vllm:fast_weight_integrity 1.0 visible", 'vllm:fast_weight_integrity{replica="smoke"} 1.0' in body, ""))

    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.bind(("127.0.0.1", 0)); rx.settimeout(2)
    ev = AlertEvaluator(m, SyslogAdapter(rx.getsockname()))
    out.append(("critical alerts registered", REQUIRED_ALERTS <= {r.name for r in ev.rules}, ""))
    m.set_weight_hash_verified(False)
    fired = ev.evaluate()
    try:
        delivered = b"WeightHashVerificationFailed" in rx.recv(4096)
    except socket.timeout:
        delivered = False
    rx.close()
    out.append(("simulated weight-hash failure fires and reaches the SIEM", bool(fired) and delivered, ""))
    return out


def run(dev: bool, verifier: AttestationVerifier, ready_file: str = "", status_file: str = "") -> Tuple[bool, list]:
    results = []
    with tempfile.TemporaryDirectory() as d:
        for plane, fn in [("1 artifact", lambda: plane1(d)), ("2 compute", lambda: plane2(dev, verifier)),
                          ("3 runtime-integrity", lambda: plane3(status_file)), ("4/5 telemetry+response", plane4_5)]:
            try:
                checks = fn()
            except Exception as e:  # a crashing check is a failing check
                checks = [(f"plane {plane} raised {type(e).__name__}", False, str(e)[:120])]
            results += [(plane, n, ok, note) for n, ok, note in checks]
    all_ok = all(ok for _, _, ok, _ in results)
    if ready_file:
        if all_ok:
            os.makedirs(os.path.dirname(ready_file) or ".", exist_ok=True)
            open(ready_file, "w").write(str(time.time()))
        elif os.path.exists(ready_file):
            os.remove(ready_file)
    return all_ok, results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="accept software-only attestation (NOT for production)")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--status-file", default="", help="also write fwg_status.json for the sidecar")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    ok, res = run(a.dev, SoftwareAttestation(), a.ready_file, a.status_file)
    if a.json:
        print(json.dumps({"ok": ok, "checks": [dict(plane=p, check=n, ok=o, note=t) for p, n, o, t in res]}, indent=2))
    else:
        for p, n, o, t in res:
            print(f"[{'ok' if o else 'FAIL'}] plane {p}: {n}" + (f"  ({t})" if t else ""))
        print("READY" if ok else "NOT READY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
