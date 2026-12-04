"""
Recipe 12.1: Benchmark Harness for Fast-Weight Integrity Overhead

Sweeps model size (d_key x d_value), sequence length and MAC check fraction f. For each cell it
measures
  * latency overhead of the guarded recurrence relative to the unguarded one, and
  * attack-success probability: an adversary silently perturbs the fast-weight state at m random
    steps; success = no check ever fires. Reported with Wilson 95% intervals and compared with the
    analytic prediction (1 - f)^m.
and prints a Markdown results table.

This reference harness runs the DeltaNet recurrence in numpy on one CPU (no torch / GPU needed) and
uses IntegrityMonitor from Recipe 10.1. The 8-GPU sweep in the monograph needs a GPU backend:
implement `StepFn` / `run_guarded` for torch (Recipe 10.1's FastWeightGuard is the plug-in point).
Overheads measured here are NOT the monograph's 3-5% figure: a CPU numpy recurrence has tiny
matmuls, so hashing dominates. Treat the numbers as a harness demo, not as a GPU result.

Usage:  python recipe_12_1_integrity_benchmark.py [--quick] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, List, Tuple

import numpy as np

from recipe_10_1_integrity_checked_deltanet import IntegrityMonitor, MACChain

KEY = b"\x07" * 32


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def _inputs(T: int, dk: int, dv: int, seed: int):
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(T, dk)).astype(np.float32)
    K /= np.linalg.norm(K, axis=1, keepdims=True)  # unit-norm keys: the delta rule is stable for beta in (0, 1)
    return (K, rng.normal(size=(T, dv)).astype(np.float32),
            (1 / (1 + np.exp(-rng.normal(size=T)))).astype(np.float32))


def run_unguarded(K, V, B) -> np.ndarray:
    W = np.zeros((V.shape[1], K.shape[1]), np.float32)
    for t in range(len(K)):
        W = W + B[t] * np.outer(V[t] - W @ K[t], K[t])
    assert np.isfinite(W).all(), "recurrence diverged: harness inputs are invalid"
    return W


def run_guarded(K, V, B, mon: IntegrityMonitor, tamper_steps=()) -> np.ndarray:
    W = np.zeros((V.shape[1], K.shape[1]), np.float32)
    mon.begin_sequence()
    tamper = set(tamper_steps)
    for t in range(len(K)):
        mon.before_step(t, W)
        W_new = W + B[t] * np.outer(V[t] - W @ K[t], K[t])
        mon.after_step(t, K[t], V[t], B[t:t + 1], W, W_new)
        W = W_new
        if t in tamper:
            W = W.copy(); W[t % W.shape[0], t % W.shape[1]] += 1e-3
    mon.end_sequence(W)
    assert np.isfinite(W).all(), "recurrence diverged: harness inputs are invalid"
    return W


def time_it(fn, repeat: int = 3) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter(); fn(); best = min(best, time.perf_counter() - t0)
    return best


def overhead(T: int, dk: int, dv: int, f: float, sample_elems=None) -> float:
    K, V, B = _inputs(T, dk, dv, 0)
    base = time_it(lambda: run_unguarded(K, V, B))
    guarded = time_it(lambda: run_guarded(K, V, B, IntegrityMonitor(KEY, f, sample_elems)))
    return guarded / base - 1.0


def attack_success(T: int, dk: int, dv: int, f: float, m: int, trials: int, seed: int = 0) -> Tuple[int, int]:
    """Adversary tampers with m distinct random steps (all but the last window are interior)."""
    rng = np.random.default_rng(seed)
    K, V, B = _inputs(T, dk, dv, 1)
    escapes = 0
    mon = IntegrityMonitor(KEY, f, on_failure="flag")
    for _ in range(trials):
        before = len(mon.reports)
        steps = rng.choice(T, size=min(m, T), replace=False)
        run_guarded(K, V, B, mon, tamper_steps=steps)
        escapes += len(mon.reports) == before
    return escapes, trials


def sweep(quick: bool = False) -> List[Dict]:
    sizes = [(16, 16), (64, 64)] if quick else [(16, 16), (64, 64), (128, 256)]
    seqs = [128] if quick else [128, 512]
    fracs = [0.25, 0.5, 0.9, 1.0]
    ms = [1, 4]
    trials = 150 if quick else 400
    rows = []
    for dk, dv in sizes:
        for T in seqs:
            for f in fracs:
                ov = overhead(T, dk, dv, f)
                row = {"d_key": dk, "d_value": dv, "seq_len": T, "f": f, "overhead_pct": 100 * ov}
                for m in ms:
                    esc, n = attack_success(min(T, 128), dk, dv, f, m, trials)
                    lo, hi = wilson(esc, n)
                    row[f"escape_m{m}"] = (esc / n, lo, hi, (1 - f) ** m)
                rows.append(row)
    return rows


def markdown(rows: List[Dict]) -> str:
    ms = sorted({int(k.split("m")[1]) for r in rows for k in r if k.startswith("escape_m")})
    head = "| d_key | d_value | T | f | overhead % | " + " | ".join(f"P(escape), m={m} [95% CI] (theory)" for m in ms) + " |"
    sep = "|" + "---|" * (5 + len(ms))
    out = [head, sep]
    for r in rows:
        cells = []
        for m in ms:
            p, lo, hi, th = r[f"escape_m{m}"]
            cells.append(f"{p:.3f} [{lo:.3f}, {hi:.3f}] ({th:.3f})")
        out.append(f"| {r['d_key']} | {r['d_value']} | {r['seq_len']} | {r['f']:.2f} | {r['overhead_pct']:.0f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def selftest() -> None:
    # harness correctness: guarded == unguarded numerically; escape rates track (1-f)^m; f=1 never escapes
    K, V, B = _inputs(64, 8, 8, 3)
    assert np.array_equal(run_unguarded(K, V, B), run_guarded(K, V, B, IntegrityMonitor(KEY, 1.0)))
    print("[ok] guarded recurrence is bit-identical to the unguarded one")
    esc, n = attack_success(32, 8, 8, 1.0, 3, 100)
    assert esc == 0
    print("[ok] f = 1.0: no attack escapes detection")
    for f, m in [(0.5, 1), (0.5, 3), (0.8, 2)]:
        esc, n = attack_success(32, 8, 8, f, m, 500)
        lo, hi = wilson(esc, n)
        theory = (1 - f) ** m
        assert lo - 0.03 <= theory <= hi + 0.03, (f, m, esc / n, theory)
        print(f"[ok] f={f}, m={m}: escape {esc / n:.3f} [{lo:.3f}, {hi:.3f}] vs (1-f)^m = {theory:.3f}")
    print()
    print(markdown(sweep(quick=True)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest or not (a.quick or a.csv):
        selftest()
    else:
        rows = sweep(a.quick)
        print(markdown(rows))
        if a.csv:
            import csv
            with open(a.csv, "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["d_key", "d_value", "seq_len", "f", "overhead_pct", "escape_m1", "escape_m4"])
                for r in rows:
                    w.writerow([r["d_key"], r["d_value"], r["seq_len"], r["f"], f"{r['overhead_pct']:.1f}",
                                f"{r['escape_m1'][0]:.4f}", f"{r['escape_m4'][0]:.4f}"])
