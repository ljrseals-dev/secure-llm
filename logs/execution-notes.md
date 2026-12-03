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

## Known Limitations of Illustrative Code

- Recipe 1.1 equivalence test deliberately notes the difference introduced by the error-correction term.
- Recipe 3.1 GGUF inspection is a simplified static scan; production should use the official `gguf` package.
- Recipe 8.1 / 11.1 assume attestation service and encrypted weight PVC already exist.
- MAC computation in Recipe 10.1 currently samples a prefix of the weight matrix for speed; full-matrix MACs are preferred in high-assurance settings.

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
