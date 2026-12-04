"""
Recipe 10.1: Integrity-Checked DeltaNet Forward Pass

Core (torch-free, numpy only):
  * MACChain          keyed MAC + rolling hash chain  (BLAKE3 if installed, else HMAC-SHA256)
  * IntegrityMonitor  per-step verify / MAC / chain logic with a keyed check schedule
Torch layer (requires torch + recipe 1.1):
  * FastWeightGuard   wraps DeltaNetFWP and calls the monitor around every fast-weight write

What a "check" covers
---------------------
A checked step t does three things:
  1. (start of t)   if the previous step was checked, verify that W_{t-1} still hashes to the
                    digest recorded at the end of step t-1  -> detects tampering of the
                    runtime fast-weight state while it sat in memory between steps;
  2. (end of t)     compute tau_t = MAC_K(t, k_t, v_t, beta_t, H(W_{t-1}), H(W_t));
  3.                chain H_t = H(H_{t-1} || tau_t) and record H(W_t) to be verified at t+1.
An unchecked step leaves the window after it unprotected, so an adversary who tampers with
the state at a random step is detected with probability ~= f (the check fraction). The
schedule is a keyed PRF, so the adversary cannot predict which windows are covered.

Limits (read before relying on this)
------------------------------------
* The key must live in TEE-protected memory; an adversary who can read it can forge MACs.
* Tampering is detected at the next *checked* read; unchecked windows are not covered.
* `sample_elems` hashes a keyed-random subset of W instead of all of it: faster, but an
  adversary who edits only unsampled entries evades that check.
* The CUDA-graph-compatible, host-sync-free path is NOT implemented (open item in logs).
"""

from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

try:
    import blake3 as _blake3
    BLAKE3_AVAILABLE = True
except ImportError:
    _blake3 = None
    BLAKE3_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _to_numpy(x: Any) -> np.ndarray:
    """torch.Tensor or array-like -> C-contiguous numpy array (bf16 is upcast to fp32)."""
    if hasattr(x, "detach"):
        x = x.detach()
        if "bfloat16" in str(x.dtype):
            x = x.float()
        x = x.cpu().numpy()
    return np.ascontiguousarray(x)


class IntegrityError(Exception):
    """Raised on a failed check. `.report` is the halt-and-attest record."""

    def __init__(self, message: str, report: Dict[str, Any]):
        super().__init__(message)
        self.report = report


class MACChain:
    DOMAIN = b"fwg-v1"

    def __init__(self, key: bytes, sample_elems: Optional[int] = None):
        if len(key) < 32:
            raise ValueError("Key must be at least 32 bytes")
        # Derive independent 32-byte sub-keys (blake3 keyed mode needs exactly 32 bytes).
        self._key = hashlib.sha256(self.DOMAIN + b"|mac|" + key).digest()
        self._sched_key = hashlib.sha256(self.DOMAIN + b"|sched|" + key).digest()
        self.sample_elems = sample_elems
        self._chain_hash = b"\x00" * 32
        self._step_count = 0
        self._failure_count = 0
        self._idx_cache: Dict[int, np.ndarray] = {}

    @property
    def backend(self) -> str:
        return "blake3" if BLAKE3_AVAILABLE else "hmac-sha256"

    def _keyed(self, *parts: bytes) -> bytes:
        h = _blake3.blake3(key=self._key) if BLAKE3_AVAILABLE else hmac.new(self._key, digestmod=hashlib.sha256)
        for p in parts:  # length-prefix every field: no ambiguity between concatenations
            h.update(len(p).to_bytes(8, "little"))
            h.update(p)
        return h.digest()

    def _sample_indices(self, n: int) -> np.ndarray:
        if n not in self._idx_cache:
            seed = int.from_bytes(hashlib.sha256(self._sched_key + n.to_bytes(8, "little")).digest()[:8], "little")
            idx = np.random.default_rng(seed).choice(n, size=self.sample_elems, replace=False)
            self._idx_cache[n] = np.sort(idx)
        return self._idx_cache[n]

    def state_digest(self, W: Any) -> bytes:
        a = _to_numpy(W)
        shape = repr(a.shape).encode()
        if self.sample_elems is not None and a.size > self.sample_elems:
            a = a.reshape(-1)[self._sample_indices(a.size)]
        return self._keyed(b"state", str(a.dtype).encode(), shape, a.tobytes())

    def compute_mac(self, step: int, k: Any, v: Any, beta: Any, d_prev: bytes, d_new: bytes) -> bytes:
        return self._keyed(
            b"mac", step.to_bytes(8, "little"),
            _to_numpy(k).tobytes(), _to_numpy(v).tobytes(), _to_numpy(beta).tobytes(),
            d_prev, d_new,
        )

    def chain(self, mac: bytes) -> bytes:
        self._chain_hash = self._keyed(b"chain", self._chain_hash, mac)
        self._step_count += 1
        return self._chain_hash

    def selected(self, seq_id: int, t: int, fraction: float) -> bool:
        """Keyed pseudo-random check schedule with density `fraction`."""
        if fraction >= 1.0:
            return True
        if fraction <= 0.0:
            return False
        d = hashlib.blake2b(seq_id.to_bytes(8, "little") + t.to_bytes(8, "little"),
                            key=self._sched_key, digest_size=8).digest()
        return int.from_bytes(d, "little") / 2 ** 64 < fraction

    @classmethod
    def replay(cls, key: bytes, macs: List[bytes]) -> bytes:
        """Recompute the chain head from a log of MACs (tamper evidence for the log itself)."""
        c = cls(key)
        for m in macs:
            c.chain(m)
        return c._chain_hash

    def stats(self) -> Dict[str, Any]:
        return {"backend": self.backend, "step_count": self._step_count,
                "failure_count": self._failure_count, "chain_hash": self._chain_hash.hex()[:16]}


class IntegrityMonitor:
    """Array-agnostic hooks: call before_step / after_step around every fast-weight write."""

    def __init__(self, key: bytes, check_fraction: float = 1.0,
                 sample_elems: Optional[int] = None, on_failure: str = "raise"):
        if not 0.0 <= check_fraction <= 1.0:
            raise ValueError("check_fraction must be in [0, 1]")
        if on_failure not in ("raise", "flag"):
            raise ValueError("on_failure must be 'raise' or 'flag'")
        self.chain = MACChain(key, sample_elems)
        self.check_fraction = check_fraction
        self.on_failure = on_failure
        self.macs: List[bytes] = []
        self.reports: List[Dict[str, Any]] = []
        self.steps_total = 0
        self.steps_checked = 0
        self._seq_id = -1
        self._pending: Optional[bytes] = None
        self._d_prev: Optional[bytes] = None

    @property
    def ok(self) -> bool:
        return not self.reports

    def coverage(self) -> float:
        return self.steps_checked / self.steps_total if self.steps_total else 0.0

    def begin_sequence(self) -> None:
        self._seq_id += 1
        self._pending = None
        self._d_prev = None

    def _fail(self, kind: str, step: int, expected: bytes, observed: bytes) -> None:
        self.chain._failure_count += 1
        report = {"kind": kind, "seq_id": self._seq_id, "step": step,
                  "expected": expected.hex()[:16], "observed": observed.hex()[:16],
                  "chain_head": self.chain._chain_hash.hex()[:16],
                  "backend": self.chain.backend, "unix_time": time.time(),
                  "action": "halt-and-attest" if self.on_failure == "raise" else "flag"}
        self.reports.append(report)
        self._pending = None
        if self.on_failure == "raise":
            raise IntegrityError(f"fast-weight integrity failure ({kind}) at step {step}", report)

    def _verify_pending(self, step: int, W: Any) -> None:
        if self._pending is None:
            self._d_prev = None
            return
        d = self.chain.state_digest(W)
        pending, self._pending = self._pending, None
        if not hmac.compare_digest(d, pending):
            self._d_prev = None
            self._fail("state_tamper", step, pending, d)
        else:
            self._d_prev = d

    def before_step(self, t: int, W: Any) -> None:
        self._verify_pending(t, W)

    def after_step(self, t: int, k: Any, v: Any, beta: Any, W_prev: Any, W_new: Any) -> None:
        self.steps_total += 1
        if not self.chain.selected(self._seq_id, t, self.check_fraction):
            self._d_prev = None
            return
        d_prev = self._d_prev if self._d_prev is not None else self.chain.state_digest(W_prev)
        d_new = self.chain.state_digest(W_new)
        mac = self.chain.compute_mac(t, k, v, beta, d_prev, d_new)
        self.macs.append(mac)
        self.chain.chain(mac)
        self._pending = d_new
        self.steps_checked += 1

    def end_sequence(self, W_final: Any) -> None:
        """Verify the last window (between final update and read-out)."""
        self._verify_pending(self.steps_total, W_final)


if TORCH_AVAILABLE:
    from recipe_1_1_deltanet_fwp import DeltaNetFWP
    from einops import einsum

    class FastWeightGuard(nn.Module):
        """Wraps a DeltaNetFWP; numerically identical output, plus integrity monitoring."""

        def __init__(self, inner: "DeltaNetFWP", monitor: IntegrityMonitor):
            super().__init__()
            self.inner = inner
            self.monitor = monitor
            # Test hook: fn(step, W) -> W simulating memory tampering between steps.
            self.fault_hook: Optional[Callable[[int, "torch.Tensor"], "torch.Tensor"]] = None

        def forward(self, x: "torch.Tensor", return_state: bool = False):
            m, inner = self.monitor, self.inner
            batch, seq_len, _ = x.shape
            Phi_K = inner.phi(inner.k_proj(x))
            Phi_Q = inner.phi(inner.q_proj(x))
            V = inner.v_proj(x)
            B = torch.sigmoid(inner.beta_proj(x))

            W = torch.zeros(batch, inner.d_value, inner.phi_dim, device=x.device, dtype=x.dtype)
            m.begin_sequence()
            outputs = []
            for t in range(seq_len):
                m.before_step(t, W)
                W_new = inner._write(W, Phi_K[:, t, :], V[:, t, :], B[:, t, :])
                m.after_step(t, Phi_K[:, t, :], V[:, t, :], B[:, t, :], W, W_new)
                W = W_new
                if self.fault_hook is not None:
                    W = self.fault_hook(t, W)
                outputs.append(einsum(W, Phi_Q[:, t, :], 'b v d, b d -> b v'))
            m.end_sequence(W)
            out = inner.out_proj(torch.stack(outputs, dim=1))
            return (out, W) if return_state else (out, None)


# ----------------------------------------------------------------------------- self-test
def _np_delta_write(W, phi_k, v, strength, delta_rule=True):
    err = v - W @ phi_k if delta_rule else v
    return W + strength * np.outer(err, phi_k)


def run_numpy_sequence(mon: IntegrityMonitor, T: int, dk: int, dv: int, rng: np.random.Generator,
                       tamper_after: Optional[int] = None) -> None:
    """Reference DeltaNet recurrence in numpy with optional state tampering after step `tamper_after`."""
    W = np.zeros((dv, dk), dtype=np.float32)
    mon.begin_sequence()
    for t in range(T):
        k, v = rng.normal(size=dk).astype(np.float32), rng.normal(size=dv).astype(np.float32)
        beta = np.float32(1 / (1 + np.exp(-rng.normal())))
        mon.before_step(t, W)
        W_new = _np_delta_write(W, k, v, beta).astype(np.float32)
        mon.after_step(t, k, v, np.array([beta]), W, W_new)
        W = W_new
        if tamper_after == t:
            W = W.copy()
            W[rng.integers(dv), rng.integers(dk)] += 1e-3  # a tiny silent edit
    mon.end_sequence(W)


def selftest() -> None:
    key = b"\x42" * 32
    rng = np.random.default_rng(0)

    # 1. clean run, full checking: no failures, full coverage, chain replays
    mon = IntegrityMonitor(key, 1.0)
    run_numpy_sequence(mon, T=64, dk=8, dv=8, rng=rng)
    assert mon.ok and mon.coverage() == 1.0 and len(mon.macs) == 64
    assert MACChain.replay(key, mon.macs) == mon.chain._chain_hash
    print(f"[ok] clean run: 64/64 steps checked, chain replays ({mon.chain.backend})")

    # 2. tampered MAC log changes the chain head
    bad = list(mon.macs); bad[10] = bytes(32)
    assert MACChain.replay(key, bad) != mon.chain._chain_hash
    print("[ok] edited MAC log yields different chain head")

    # 3. tamper between steps is caught with halt-and-attest when f = 1
    mon = IntegrityMonitor(key, 1.0)
    try:
        run_numpy_sequence(mon, 32, 8, 8, rng, tamper_after=7)
        raise AssertionError("tamper not detected")
    except IntegrityError as e:
        assert e.report["step"] == 8 and e.report["kind"] == "state_tamper"
    print("[ok] tamper after step 7 caught at step 8 (halt-and-attest report produced)")

    # 4. wrong key => different MACs (keyed)
    m2 = IntegrityMonitor(b"\x43" * 32, 1.0)
    run_numpy_sequence(m2, 8, 8, 8, np.random.default_rng(5))
    m3 = IntegrityMonitor(b"\x42" * 32, 1.0)
    run_numpy_sequence(m3, 8, 8, 8, np.random.default_rng(5))
    assert m2.macs != m3.macs
    print("[ok] MACs depend on key")

    # 5. detection probability tracks the check fraction f (Theorem 10.2 flavour)
    for f in (0.25, 0.5, 0.9):
        trials, det = 600, 0
        mon = IntegrityMonitor(key, f, on_failure="flag")
        for i in range(trials):
            before = len(mon.reports)
            run_numpy_sequence(mon, 24, 4, 4, rng, tamper_after=int(rng.integers(0, 23)))
            det += len(mon.reports) > before
        rate = det / trials
        assert abs(rate - f) < 0.07, (f, rate)
        print(f"[ok] check fraction {f:.2f}: empirical detection {rate:.3f}")

    # 6. sampled-digest mode runs clean on an untampered sequence
    mon = IntegrityMonitor(key, 1.0, sample_elems=16)
    run_numpy_sequence(mon, 16, 8, 8, rng)
    assert mon.ok
    print("[ok] sampled-digest mode runs clean")

    if TORCH_AVAILABLE:
        torch.manual_seed(0)
        inner = DeltaNetFWP(32, 8, feature_map='elu')
        g = FastWeightGuard(inner, IntegrityMonitor(key, 1.0))
        x = torch.randn(2, 12, 32)
        with torch.no_grad():
            assert torch.allclose(g(x)[0], inner(x)[0], atol=1e-5)
            g.fault_hook = lambda t, W: W + 1e-3 if t == 4 else W
            try:
                g(x); raise AssertionError("torch tamper not detected")
            except IntegrityError:
                pass
        print("[ok] torch FastWeightGuard: output matches inner model; tamper detected")
    else:
        print("[skip] torch not installed: FastWeightGuard layer not exercised")


if __name__ == "__main__":
    print(f"BLAKE3 available: {BLAKE3_AVAILABLE}  torch available: {TORCH_AVAILABLE}")
    selftest()
