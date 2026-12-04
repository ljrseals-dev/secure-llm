"""
Recipe 2.1: Fitting a Joint MoE Scaling Law from Experimental Data

Requirements: numpy, scipy  (pandas optional, for CSV I/O of real sweeps)

Functional form (an ILLUSTRATIVE parametrisation, not the published fit):

    L(N, rho, D, G, S) = E + A * Na^-alpha + B * D^-beta
                         + cG * (ln G - ln G*)^2
                         + cS * (S - S*)^2
                         + cR * (ln rho - ln rho*(N))^2
    Na = rho * N                      (activated parameters; rho = Na / N)
    rho*(N) = rho0 * (N / 1e9)^(-kappa)

Terms: the first three are the Chinchilla-style dense backbone in (Na, D); the three quadratic
terms encode the monograph's qualitative claims -- G* and S* do not depend on N or D, and the
optimal activation ratio rho* becomes sparser as N grows (kappa ~ 0.1).

Data: `synthetic_sweep()` generates a 450-run sweep from known ground-truth parameters (dense
constants from Hoffmann et al. 2022; the MoE terms are invented for demonstration) so the fitter
can be validated. To use real runs, pass a DataFrame/dict with columns N, rho, D, G, S, loss.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import least_squares

PARAM_NAMES = ["E", "A", "alpha", "B", "beta", "cG", "lnGstar", "cS", "Sstar", "cR", "lnRho0", "kappa"]
N0 = 1e9

TRUTH = dict(E=1.69, A=406.4, alpha=0.34, B=410.7, beta=0.28,
             cG=0.012, lnGstar=np.log(8.0), cS=0.35, Sstar=0.125,
             cR=0.020, lnRho0=np.log(0.2), kappa=0.10)

LOWER = np.array([0.0, 1.0, 0.05, 1.0, 0.05, 0.0, np.log(1.0), 0.0, 0.0, 0.0, np.log(0.01), 0.0])
UPPER = np.array([5.0, 5000.0, 1.0, 5000.0, 1.0, 1.0, np.log(64.0), 10.0, 1.0, 1.0, np.log(1.0), 0.5])


def loss_model(theta: np.ndarray, N, rho, D, G, S):
    E, A, alpha, B, beta, cG, lnGs, cS, Ss, cR, lnRho0, kappa = theta
    Na = rho * N
    rho_star_ln = lnRho0 - kappa * np.log(N / N0)
    return (E + A * Na ** -alpha + B * D ** -beta
            + cG * (np.log(G) - lnGs) ** 2
            + cS * (S - Ss) ** 2
            + cR * (np.log(rho) - rho_star_ln) ** 2)


def synthetic_sweep(n_runs: int = 450, noise: float = 0.004, seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    N = 10 ** rng.uniform(8.0, 10.5, n_runs)
    rho = 10 ** rng.uniform(np.log10(0.04), np.log10(0.6), n_runs)
    D = 10 ** rng.uniform(9.0, 11.3, n_runs)
    G = rng.choice([1, 2, 4, 8, 16, 32, 64], n_runs).astype(float)
    S = rng.choice([0.0, 0.0625, 0.125, 0.25, 0.5], n_runs)
    theta = np.array([TRUTH[k] for k in PARAM_NAMES])
    loss = loss_model(theta, N, rho, D, G, S) + rng.normal(0, noise, n_runs)
    return dict(N=N, rho=rho, D=D, G=G, S=S, loss=loss)


def _fit_once(data: Dict[str, np.ndarray], x0: np.ndarray) -> Tuple[np.ndarray, float]:
    def resid(th):
        return loss_model(th, data["N"], data["rho"], data["D"], data["G"], data["S"]) - data["loss"]
    r = least_squares(resid, x0, bounds=(LOWER, UPPER), x_scale="jac", max_nfev=400)
    return r.x, float(np.mean(r.fun ** 2))


def fit(data: Dict[str, np.ndarray], n_starts: int = 8, seed: int = 0) -> Tuple[np.ndarray, float]:
    """Constrained nonlinear least squares with multi-start (random starts in the bound box)."""
    rng = np.random.default_rng(seed)
    best = (None, np.inf)
    for _ in range(n_starts):
        x0 = LOWER + rng.uniform(0.05, 0.95, len(LOWER)) * (UPPER - LOWER)
        try:
            x, mse = _fit_once(data, x0)
        except Exception:  # a start that fails to evaluate is simply discarded
            continue
        if mse < best[1]:
            best = (x, mse)
    if best[0] is None:
        raise RuntimeError("all starts failed")
    return best


def bootstrap(data: Dict[str, np.ndarray], theta_hat: np.ndarray, n_boot: int = 100,
              seed: int = 1) -> Dict[str, Tuple[float, float]]:
    """Nonparametric bootstrap (resample runs), warm-started at theta_hat. Returns 95% percentile CIs."""
    rng = np.random.default_rng(seed)
    n = len(data["loss"])
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = {k: v[idx] for k, v in data.items()}
        x, _ = _fit_once(d, theta_hat)
        draws.append(x)
    draws = np.array(draws)
    return {name: (float(np.percentile(draws[:, i], 2.5)), float(np.percentile(draws[:, i], 97.5)))
            for i, name in enumerate(PARAM_NAMES)}


def optimal_config(theta: np.ndarray, N: float, C: float) -> Dict[str, float]:
    """For total params N and compute budget C (FLOPs, C = 6 * Na * D) choose rho (hence Na, D)
    minimising predicted loss; G* and S* are the fitted, N/D-invariant optima."""
    G_star, S_star = float(np.exp(theta[6])), float(theta[8])
    rhos = np.geomspace(0.01, 1.0, 600)
    D = C / (6.0 * rhos * N)
    L = loss_model(theta, N, rhos, D, G_star, S_star)
    i = int(np.argmin(L))
    return dict(N=N, C=C, G=G_star, S=S_star, rho=float(rhos[i]), Na=float(rhos[i] * N),
                D=float(D[i]), tokens_per_active_param=float(D[i] / (rhos[i] * N)), loss=float(L[i]))


def render_nomogram_text(theta: np.ndarray, Ns=(1e9, 3e9, 1e10, 3e10, 1e11),
                         Cs=(1e21, 1e22, 1e23, 1e24)) -> str:
    G, S = np.exp(theta[6]), theta[8]
    lines = [f"MoE configuration nomogram  (fitted G*={G:.1f}, S*={S:.3f}; invariant in N and C)",
             "Rows: total params N.  Columns: compute budget C (FLOPs).  Cell: rho*=Na/N  (pred. loss)",
             "rho* = 1.000 means the optimum sits on the boundary: a dense model is best at that (N, C).",
             "", f"{'N':>9} | " + " | ".join(f"C={c:.0e}".rjust(16) for c in Cs),
             "-" * (12 + 19 * len(Cs))]
    for N in Ns:
        cells = []
        for C in Cs:
            o = optimal_config(theta, N, C)
            cells.append(f"{o['rho']:.3f} ({o['loss']:.3f})".rjust(16))
        lines.append(f"{N:>9.0e} | " + " | ".join(cells))
    return "\n".join(lines)


def selftest() -> None:
    data = synthetic_sweep()
    theta, mse = fit(data)
    rmse = mse ** 0.5
    assert rmse < 0.006, f"fit RMSE too high: {rmse}"
    fitted = dict(zip(PARAM_NAMES, theta))
    print(f"[ok] fit RMSE {rmse:.4f} (noise sigma 0.004) on {len(data['loss'])} runs")
    G_hat, S_hat = float(np.exp(fitted["lnGstar"])), fitted["Sstar"]
    assert abs(G_hat - 8) / 8 < 0.12 and abs(S_hat - 0.125) < 0.03, (G_hat, S_hat)
    print(f"[ok] recovered G*={G_hat:.2f} (true 8), S*={S_hat:.3f} (true 0.125), kappa={fitted['kappa']:.3f} (true 0.10)")

    ci = bootstrap(data, theta, n_boot=40)
    covered = [n for n in ("alpha", "beta", "lnGstar", "Sstar") if ci[n][0] <= TRUTH[n] <= ci[n][1]]
    assert len(covered) >= 3, covered
    print("[ok] bootstrap 95% CIs cover truth for:", ", ".join(covered))
    for n in ("alpha", "beta", "kappa"):
        print(f"      {n}: {fitted[n]:.3f}  CI [{ci[n][0]:.3f}, {ci[n][1]:.3f}]")

    r_small = optimal_config(theta, 1e9, 1e22)["rho"]
    r_big = optimal_config(theta, 1e11, 1e22)["rho"]
    assert r_big < r_small, (r_small, r_big)
    print(f"[ok] optimal activation ratio sparser at scale: rho*(1e9)={r_small:.3f} > rho*(1e11)={r_big:.3f}")
    print()
    print(render_nomogram_text(theta))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--json":
        d = synthetic_sweep(); th, _ = fit(d)
        print(json.dumps(dict(zip(PARAM_NAMES, map(float, th))), indent=2))
    else:
        selftest()
