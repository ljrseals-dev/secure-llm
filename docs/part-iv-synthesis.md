# Part IV — Synthesis and Advanced Topics

## Chapter 10 · Fast-Weight Security

The runtime weight surface (Chapter 1) is protected by MAC-chained updates:

\[
\tau_t = \mathrm{MAC}_K(k_t, v_t, \beta_t, W_{t-1}, W_t)
\]

followed by a rolling hash chain. Integrity failures trigger halt-and-attest.

**Theorem 10.2** — Checking a fraction \(f\) of update steps reduces attack surface by factor \(f\). Recommended \(f \ge 0.9\); measured overhead 3–5 % up to 8 k tokens.

## Chapter 11 · Five-Plane Reference Architecture

| Plane | Responsibility |
|-------|----------------|
| 1 Artifact | Safetensors + signing + Merkle + LoREnc + encryption |
| 2 Compute | TEE-GPU inference, attested key release |
| 3 Runtime Integrity | Fast-weight MAC chaining, halt-on-failure |
| 4 Telemetry | Three-layer ontology + quality gating + SIEM |
| 5 Response | Automated containment + forensic capture |

**Theorem 11.1** — The architecture satisfies five security invariants (artifact integrity, computational confidentiality, runtime integrity, telemetry completeness, response containment). Planes are composed so that failure of any single plane does not compromise the others.

## Where the code and diagrams are

Recipes 10.1, 11.1, 12.1 · Diagrams 15, 16, 17, 18.

## Chapter 12 · Open Problems

- **12.1** Compositional security proof of MAC chaining under adaptive adversaries.
- **12.2** Expert-routing side-channel leakage even when weights are TEE-protected.
- **12.3** Information-theoretic minimum telemetry for backdoor detection without retaining prompt content.

