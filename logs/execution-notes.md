# Execution Notes & Smoke-Test Guidance

## Environment Requirements

- Python ≥ 3.10
- `torch ≥ 2.0`, `einops`, `numpy`, `scipy`, `pandas`
- Optional: `blake3`, `cryptography`, `prometheus_client`
- For Kubernetes recipes: cluster with TDX-capable nodes and NVIDIA H100/H200 in Confidential Computing mode

## Recipe Execution Order (Recommended)

1. **Recipe 1.1** — DeltaNet FWP (core theoretical primitive)
2. **Recipe 2.1** — Joint MoE scaling-law fitter (synthetic data generator included)
3. **Recipe 3.1** — Artifact auditor (safetensors / GGUF static scan)
4. **Recipe 4.1** — Lightweight telemetry collector (Apple-II inspired)
5. **Recipe 5.1** — Secure diagnostic agent (read-only, mTLS-ready)
6. **Recipe 7.1** — Safetensors encryptor / decryptor + anti-rollback
7. **Recipe 10.1** — Integrity-checked DeltaNet (depends on 1.1)
8. **Recipes 8.1 / 11.1** — Kubernetes manifests (require real cluster)

## What was actually run (authoring sandbox)

Python 3.12 with numpy, scipy, cryptography, PyYAML; NO torch, blake3, GPU, Kubernetes or Envoy.
Passed: self-tests of 2.1, 3.1, 4.1, 5.1, 6.1, 9.1, 10.1 (numpy core), 11.1 sidecar + smoke test, 12.1; manifests parse and satisfy the structural checks in `assets/validate_repo.py`.
NOT run: Recipe 1.1, the `FastWeightGuard` torch layer, the Kubernetes/Envoy manifests against a cluster, anything needing TDX / GPU CC.

## Known Limitations of Illustrative Code

- Recipe 1.1 equivalence test deliberately notes the difference introduced by the error-correction term.
- Recipe 3.1 is a bounded static triage parser; a clean audit is evidence, not proof. Use the official `gguf` package in production.
- Recipe 5.1 ships only a software attestation stand-in; it refuses to start without hardware-rooted evidence unless told otherwise.
- Recipe 2.1 fits an illustrative parametrisation on synthetic data, not the published 450-run results.
- Recipe 8.1 / 11.1 assume attestation service and encrypted weight PVC already exist.
- Recipe 10.1 digests the full state by default; `sample_elems` trades coverage for speed. Unchecked windows are unprotected (detection probability ≈ f).

## Smoke-Test Checklist (Five-Plane)

- [ ] Plane 1 — Manifest epoch ≥ 1, hashes present, signature present
- [ ] Plane 2 — Attestation success + weight hash verified in init-container logs
- [ ] Plane 3 — `vllm:fast_weight_integrity 1.0` appears in metrics after inference
- [ ] Plane 4 — Required Prometheus metrics emitted (`requests_total`, `latency_seconds`, security gauges)
- [ ] Plane 5 — Critical alerts (`WeightHashVerificationFailed`, `FastWeightIntegrityFailed`) registered

## Performance Observations (from monograph)

- Integrity-check overhead ≈ 3–5 % for sequence lengths ≤ 8 k when using the sequential path.
- Gradient checkpointing trades ~30 % extra compute for ~50 % memory reduction on long sequences.
- Optimal MoE activation ratio decreases mildly with scale (`∝ N^{-0.1}`).
