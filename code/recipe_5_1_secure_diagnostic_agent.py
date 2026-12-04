"""
Recipe 5.1: Secure Remote Diagnostic Agent for LLM Serving (TechStep without the attack surface)

A read-only diagnostic sidecar. Design rules (Theorem 5.1: narrow, authenticated, fully audited):
  * mutual TLS 1.3 only; the client identity is the CN of its certificate
  * fixed command allow-list; per-identity authorisation; NO command takes a path, shell string
    or any other client-supplied argument -> no arbitrary code execution, no file reads of
    attacker-chosen paths
  * per-identity token-bucket rate limit
  * every request (including denials) goes to a hash-chained audit log (tamper evident)
  * an attestation gate: by default the agent REFUSES TO START unless the attestation verifier
    reports hardware-rooted evidence. The bundled SoftwareAttestation is a development stand-in and
    reports hardware_rooted=False; wire in a real TDX/SEV-SNP + NVIDIA CC verifier for production.

Commands: ping, gpu_ecc, weight_hash, kv_cache, attestation
Protocol: one JSON object per line over TLS: {"cmd": "ping"}  ->  one JSON line reply.

Requires: cryptography (self-test only; certificates are generated in the test).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import socketserver
import ssl
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set

ALLOWED_COMMANDS = ("ping", "gpu_ecc", "weight_hash", "kv_cache", "attestation")
MAX_REQUEST_BYTES = 1024


# ----------------------------------------------------------------------------- attestation
class AttestationVerifier:
    """Interface. Return {"hardware_rooted": bool, "mode": str, ...evidence summary...}."""
    def attest(self) -> dict:
        raise NotImplementedError


class SoftwareAttestation(AttestationVerifier):
    """Development stand-in: NOT hardware-rooted and says so."""
    def attest(self) -> dict:
        return {"hardware_rooted": False, "mode": "software-dev-standin"}


# ----------------------------------------------------------------------------- providers
@dataclass
class HealthProviders:
    """Read-only probes. Constructed at startup by the operator; clients can never influence them."""
    gpu_ecc: Callable[[], dict]
    weight_hash: Callable[[], dict]
    kv_cache: Callable[[], dict]


def nvidia_smi_ecc() -> dict:
    """Fixed argv, no shell, no client input."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "reason": "nvidia-smi not found"}
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
    except (subprocess.SubprocessError, OSError) as e:
        return {"available": False, "reason": type(e).__name__}
    gpus = []
    for row in out.strip().splitlines():
        idx, corr, unc = [x.strip() for x in row.split(",")]
        gpus.append({"index": idx, "ecc_corrected": corr, "ecc_uncorrected": unc})
    ok = all(g["ecc_uncorrected"] in ("0", "[N/A]") for g in gpus)
    return {"available": True, "ok": ok, "gpus": gpus}


def make_weight_hash_probe(path: str, expected_sha256: str) -> Callable[[], dict]:
    """Hashes the operator-configured file and compares with the pinned digest. Path is fixed at startup."""
    def probe() -> dict:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        return {"available": True, "ok": got == expected_sha256.removeprefix("sha256:"), "observed_prefix": got[:16]}
    return probe


# ----------------------------------------------------------------------------- audit & limits
class AuditLog:
    """Append-only JSONL; each record carries H(prev_record_hash || canonical_record)."""

    def __init__(self, path: str):
        self.path, self._lock, self._prev = path, threading.Lock(), "0" * 64

    def write(self, record: dict) -> None:
        with self._lock:
            record = dict(record, ts=time.time(), prev=self._prev)
            body = json.dumps(record, sort_keys=True, separators=(",", ":"))
            record["hash"] = hashlib.sha256((self._prev + body).encode()).hexdigest()
            self._prev = record["hash"]
            with open(self.path, "a") as f:
                f.write(json.dumps(record, sort_keys=True) + "\n")

    @staticmethod
    def verify(path: str) -> bool:
        prev = "0" * 64
        for line in open(path):
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec["prev"] != prev:
                return False
            body = json.dumps(rec, sort_keys=True, separators=(",", ":"))
            if hashlib.sha256((prev + body).encode()).hexdigest() != h:
                return False
            prev = h
        return True


class TokenBucket:
    def __init__(self, capacity: float, refill_per_s: float):
        self.capacity, self.refill = capacity, refill_per_s
        self.tokens, self.t = capacity, time.monotonic()

    def allow(self) -> bool:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.t) * self.refill)
        self.t = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False


# ----------------------------------------------------------------------------- agent
class DiagnosticAgent:
    def __init__(self, server_cert: str, server_key: str, client_ca: str,
                 authz: Dict[str, Set[str]], providers: HealthProviders, audit_path: str,
                 attestation: Optional[AttestationVerifier] = None, require_hardware_attestation: bool = True,
                 host: str = "127.0.0.1", port: int = 0, rate_capacity: float = 10, rate_per_s: float = 2):
        for cmds in authz.values():
            unknown = set(cmds) - set(ALLOWED_COMMANDS)
            if unknown:
                raise ValueError(f"authz grants unknown commands: {unknown}")
        self.attestation = attestation or SoftwareAttestation()
        evidence = self.attestation.attest()
        if require_hardware_attestation and not evidence.get("hardware_rooted"):
            raise PermissionError("refusing to start: attestation is not hardware-rooted "
                                  f"({evidence.get('mode')}); set require_hardware_attestation=False only for development")
        self.start_evidence = evidence
        self.authz, self.providers = authz, providers
        self.audit = AuditLog(audit_path)
        self._buckets: Dict[str, TokenBucket] = {}
        self._rate = (rate_capacity, rate_per_s)
        self._lock = threading.Lock()

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(server_cert, server_key)
        ctx.load_verify_locations(client_ca)
        ctx.verify_mode = ssl.CERT_REQUIRED
        self._ctx = ctx
        outer = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                outer._handle(self.request)

        self._srv = socketserver.ThreadingTCPServer((host, port), Handler, bind_and_activate=False)
        self._srv.daemon_threads = True
        self._srv.allow_reuse_address = True
        self._srv.server_bind(); self._srv.server_activate()
        self.address = self._srv.server_address
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._srv.shutdown(); self._srv.server_close()

    # --- request handling ---
    def _handle(self, raw_sock: socket.socket) -> None:
        raw_sock.settimeout(5)
        try:
            tls = self._ctx.wrap_socket(raw_sock, server_side=True)  # handshake enforces client cert
        except (ssl.SSLError, OSError):
            self.audit.write({"event": "tls_handshake_failed"})
            return
        try:
            cert = tls.getpeercert()
            cn = next((v for rdn in cert.get("subject", ()) for k, v in rdn if k == "commonName"), None)
            data = b""
            while b"\n" not in data and len(data) <= MAX_REQUEST_BYTES:
                chunk = tls.recv(256)
                if not chunk:
                    break
                data += chunk
            tls.sendall((json.dumps(self._dispatch(cn, data)) + "\n").encode())
        except (ssl.SSLError, OSError):
            pass
        finally:
            try:
                tls.close()
            except OSError:
                pass

    def _dispatch(self, cn: Optional[str], data: bytes) -> dict:
        def deny(reason: str, cmd=None) -> dict:
            self.audit.write({"event": "denied", "cn": cn, "cmd": cmd, "reason": reason})
            return {"ok": False, "error": reason}

        if cn is None or cn not in self.authz:
            return deny("unknown_identity")
        if len(data) > MAX_REQUEST_BYTES:
            return deny("request_too_large")
        with self._lock:
            bucket = self._buckets.setdefault(cn, TokenBucket(*self._rate))
            allowed = bucket.allow()
        if not allowed:
            return deny("rate_limited")
        try:
            req = json.loads(data.decode("utf-8").strip())
            cmd = req["cmd"]
            if not isinstance(cmd, str) or set(req) - {"cmd", "id"}:
                raise ValueError
        except (ValueError, KeyError, UnicodeDecodeError, TypeError):
            return deny("malformed_request")
        if cmd not in ALLOWED_COMMANDS:
            return deny("unknown_command", cmd)
        if cmd not in self.authz[cn]:
            return deny("not_authorised", cmd)
        try:
            result = self._run(cmd)
        except Exception as e:  # never leak internals to the client
            self.audit.write({"event": "provider_error", "cn": cn, "cmd": cmd, "type": type(e).__name__})
            return {"ok": False, "error": "provider_error"}
        self.audit.write({"event": "served", "cn": cn, "cmd": cmd})
        return {"ok": True, "cmd": cmd, "result": result}

    def _run(self, cmd: str) -> dict:
        if cmd == "ping":
            return {"pong": True}
        if cmd == "attestation":
            return self.attestation.attest()
        return getattr(self.providers, cmd)()


# ----------------------------------------------------------------------------- client
def query(address, cmd: str, ca: str, cert: str, key: str, timeout: float = 5.0, hostname: str = "localhost") -> dict:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_verify_locations(ca)
    ctx.load_cert_chain(cert, key)
    with socket.create_connection(address, timeout=timeout) as s, ctx.wrap_socket(s, server_hostname=hostname) as t:
        t.sendall((json.dumps({"cmd": cmd}) + "\n").encode())
        buf = b""
        while b"\n" not in buf:
            chunk = t.recv(4096)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode())


# ----------------------------------------------------------------------------- self-test
def _make_pki(d: str) -> Dict[str, str]:
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)

    def name(cn): return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])

    def issue(cn, issuer_name, issuer_key, is_ca=False, san=None):
        key = ec.generate_private_key(ec.SECP256R1())
        b = (x509.CertificateBuilder().subject_name(name(cn)).issuer_name(issuer_name).public_key(key.public_key())
             .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=1))
             .not_valid_after(now + datetime.timedelta(days=1))
             .add_extension(x509.BasicConstraints(ca=is_ca, path_length=None), critical=True))
        if san:
            b = b.add_extension(x509.SubjectAlternativeName([x509.DNSName(san)]), critical=False)
        return key, b.sign(issuer_key or key, hashes.SHA256())

    def dump(path, key=None, cert=None):
        with open(path, "wb") as f:
            if key is not None:
                f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
            if cert is not None:
                f.write(cert.public_bytes(serialization.Encoding.PEM))
        return path

    ca_key, ca_cert = issue("test-ca", name("test-ca"), None, is_ca=True)
    rogue_key, rogue_ca = issue("rogue-ca", name("rogue-ca"), None, is_ca=True)
    p = {"ca": dump(f"{d}/ca.pem", cert=ca_cert)}
    for label, cn, san, signer, skey in [("server", "agent", "localhost", ca_cert, ca_key),
                                        ("ops", "ops-sre", None, ca_cert, ca_key),
                                        ("viewer", "viewer", None, ca_cert, ca_key),
                                        ("stranger", "stranger", None, ca_cert, ca_key),
                                        ("rogue", "ops-sre", None, rogue_ca, rogue_key)]:
        k, c = issue(cn, signer.subject, skey, san=san)
        p[label + "_key"], p[label + "_cert"] = dump(f"{d}/{label}.key", key=k), dump(f"{d}/{label}.crt", cert=c)
    return p


def selftest() -> None:
    import os, tempfile
    with tempfile.TemporaryDirectory() as d:
        p = _make_pki(d)
        wfile = os.path.join(d, "model.safetensors")
        open(wfile, "wb").write(b"weights" * 100)
        good = hashlib.sha256(open(wfile, "rb").read()).hexdigest()
        providers = HealthProviders(gpu_ecc=lambda: {"available": True, "ok": True, "gpus": []},
                                    weight_hash=make_weight_hash_probe(wfile, "sha256:" + good),
                                    kv_cache=lambda: {"available": True, "ok": True, "corrupt_blocks": 0})
        audit = os.path.join(d, "audit.jsonl")

        try:
            DiagnosticAgent(p["server_cert"], p["server_key"], p["ca"], {}, providers, audit)
            raise AssertionError("agent started without hardware attestation")
        except PermissionError:
            print("[ok] refuses to start without hardware-rooted attestation (default policy)")

        agent = DiagnosticAgent(p["server_cert"], p["server_key"], p["ca"],
                                {"ops-sre": {"ping", "gpu_ecc", "weight_hash", "kv_cache", "attestation"},
                                 "viewer": {"ping"}},
                                providers, audit, require_hardware_attestation=False, rate_capacity=6, rate_per_s=0.01)
        q = lambda who, cmd: query(agent.address, cmd, p["ca"], p[who + "_cert"], p[who + "_key"])

        r = q("ops", "weight_hash")
        assert r["ok"] and r["result"]["ok"] is True
        print("[ok] mTLS client with authorised identity: weight_hash verified")

        assert q("viewer", "ping")["ok"]
        assert q("viewer", "weight_hash")["error"] == "not_authorised"
        print("[ok] per-identity authorisation enforced")

        assert q("ops", "rm -rf /")["error"] == "unknown_command"
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_verify_locations(p["ca"]); ctx.load_cert_chain(p["ops_cert"], p["ops_key"])
        with socket.create_connection(agent.address) as s, ctx.wrap_socket(s, server_hostname="localhost") as t:
            t.sendall(b'{"cmd":"gpu_ecc","path":"/etc/shadow"}\n')
            assert json.loads(t.recv(4096))["error"] == "malformed_request"
        print("[ok] unknown commands and extra arguments (e.g. a path) refused")

        for who in ("rogue", ):  # valid-looking CN but signed by an untrusted CA
            try:
                q(who, "ping"); raise AssertionError("rogue CA accepted")
            except (ssl.SSLError, OSError, json.JSONDecodeError):
                pass
        try:  # no client certificate at all
            c2 = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); c2.load_verify_locations(p["ca"])
            with socket.create_connection(agent.address, timeout=3) as s, c2.wrap_socket(s, server_hostname="localhost") as t:
                t.sendall(b'{"cmd":"ping"}\n'); t.recv(10)
            raise AssertionError("anonymous client accepted")
        except (ssl.SSLError, OSError):
            pass
        print("[ok] clients with no cert / cert from untrusted CA are rejected at the handshake")

        assert q("stranger", "ping")["error"] == "unknown_identity"
        print("[ok] valid cert but unlisted identity denied")

        open(wfile, "ab").write(b"X")  # tamper with the weight file on disk
        assert q("ops", "weight_hash")["result"]["ok"] is False
        print("[ok] on-disk weight tampering reported by weight_hash probe")

        out = [q("ops", "ping").get("error") for _ in range(6)]
        assert "rate_limited" in out, out
        print("[ok] rate limiting kicks in:", out)

        assert AuditLog.verify(audit)
        lines = open(audit).read().splitlines()
        rec = json.loads(lines[2]); rec["cn"] = "someone-else"; lines[2] = json.dumps(rec, sort_keys=True)
        open(audit + ".tampered", "w").write("\n".join(lines) + "\n")
        assert not AuditLog.verify(audit + ".tampered")
        print(f"[ok] audit log hash chain verifies ({len(lines)} records); edited copy fails verification")
        agent.close()


if __name__ == "__main__":
    selftest()
