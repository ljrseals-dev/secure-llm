# Secure LLM Engineering with Fast-Weight Foundations

**Double-PhD Level Research Monograph**  
Lewis James Seals Jr and Laila Star Seals

---

## Overview

This repository contains the complete research monograph *Secure LLM Engineering with Fast-Weight Foundations*, including:

- Full theoretical treatment of Fast Weight Programmers (FWP) and their equivalence to modern linear Transformers
- Scaling laws for dense and Mixture-of-Experts (MoE) models
- Formal threat models for self-hosted LLM deployments
- Lessons from 1980s Apple telemetry and diagnostics applied to modern LLM observability
- Layered weight protection (spectral truncation, safetensors, AES-256-GCM + HKDF, Merkle anchoring)
- Heterogeneous TEE-GPU architectures (Intel TDX + NVIDIA Confidential Computing)
- Runtime integrity for fast-weight / attention state via MAC chaining
- Five-plane reference architecture for secure, telemetry-instrumented LLM serving
- 12 recipes (Python self-tests, Kubernetes and Compose manifests); see execution-notes.md for exactly what was and was not run
- ASCII engineering diagrams and deployment manifests

## Repository Structure

```
secure-llm-engineering/
├── README.md
├── LICENSE
├── docs/
│   ├── 00-frontmatter.md
│   ├── part-i-theoretical-substrate.md
│   ├── part-ii-apple-telemetry-lessons.md
│   ├── part-iii-weight-protection-tee.md
│   ├── part-iv-synthesis.md
│   └── open-problems.md
├── code/
│   ├── recipe_1_1_deltanet_fwp.py
│   ├── recipe_2_1_moe_scaling_law.py
│   ├── recipe_3_1_artifact_auditor.py
│   ├── recipe_4_1_telemetry_collector.py
│   ├── recipe_5_1_secure_diagnostic_agent.py
│   ├── recipe_6_1_token_telemetry_schema.py
│   ├── recipe_7_1_safetensors_encryption.py
│   ├── recipe_8_1_vllm_cc_deployment.yaml
│   ├── recipe_9_1_vllm_security_metrics.py
│   ├── recipe_10_1_integrity_checked_deltanet.py
│   ├── recipe_11_1_end_to_end_manifest.yaml
│   ├── recipe_11_1_sidecar.py
│   ├── recipe_11_1_smoke_test.py
│   └── recipe_12_1_integrity_benchmark.py
├── diagrams/
│   ├── 01-fwp-linear-transformer-correspondence.txt
│   ├── 02-deltanet-signal-flow.txt
│   ├── 03-dense-vs-moe-loss-surfaces.txt
│   ├── 04-moe-configuration-nomogram.txt
│   ├── 05-attack-tree-exfiltrate.txt
│   ├── 06-supply-chain-trust-boundaries.txt
│   ├── 07-apple-ii-vs-llm-telemetry.txt
│   ├── 08-pwm-addressing.txt
│   ├── 09-techstep-diagnostic-workflow.txt
│   ├── 10-lisa-vs-remote-diagnostics.txt
│   ├── 11-tee-gpu-partitioning.txt
│   ├── 12-vllm-cc-deployment.txt
│   ├── 13-telemetry-incident-response-loop.txt
│   ├── 14-detection-surfaces.txt
│   ├── 15-mac-chained-deltanet.txt
│   ├── 16-attack-success-vs-check-rate.txt
│   ├── 17-five-plane-architecture.txt
│   └── 18-deployment-sequence.txt
├── logs/
│   ├── coding-log.md
│   └── execution-notes.md
└── assets/
    ├── token_telemetry.schema.json
    ├── make_diagrams.py
    ├── validate_repo.py
    ├── run_selftests.sh
    ├── Dockerfile.sidecar
    └── docker-compose.dev.yaml
```

## Verify the repository

```bash
bash assets/run_selftests.sh     # every recipe self-test + repo validation
```
Torch-dependent code (Recipe 1.1 and the `FastWeightGuard` layer of 10.1) is skipped automatically when torch is not installed.

## Quick Start

### Theory → Code Path

1. Read **Chapter 1** (`docs/part-i-theoretical-substrate.md`) for the FWP–Linear Transformer equivalence.
2. Run **Recipe 1.1**:
   ```bash
   cd code
   python recipe_1_1_deltanet_fwp.py
   ```
3. Explore the five-plane reference architecture in **Chapter 11**.

### Security Recipes

| Recipe | Purpose |
|--------|---------|
| 3.1 | Model artifact security audit (reject pickle, verify hashes) |
| 5.1 | mTLS read-only diagnostic agent, hash-chained audit log |
| 6.1 | Token-level telemetry schema, privacy-preserving emitter |
| 9.1 | Metrics + RFC 5424 SIEM adapter + alert rules |
| 7.1 | AES-256-GCM + HKDF encryption for safetensors with anti-rollback |
| 8.1 | vLLM confidential-computing Kubernetes deployment (TDX + GPU CC) |
| 10.1 | Integrity-checked DeltaNet with BLAKE3/HMAC MAC chaining |
| 11.1 | End-to-end five-plane manifest, sidecar, readiness smoke test |
| 12.1 | Fast-weight integrity overhead / attack-success benchmark harness |

## Key Theoretical Results

- **Theorem 1.1** — Unnormalised linear Transformer ≡ Fast Weight Programmer with cumulative outer-product updates.
- **Theorem 1.2** — DeltaNet memory capacity bound under error-corrective updates.
- **Proposition 1.1** — Runtime weight surface cardinality can exceed static checkpoint size by orders of magnitude.
- **Theorem 3.2** — Full-model encryption is insufficient for edge deployment (plaintext materialisation).
- **Theorem 5.1** — Diagnostic trust trade-off (responsiveness vs attack surface vs serviceability).
- **Theorem 10.1 / 10.2** — Fast-weight recovery bounds and integrity-check reduction of attack surface.
- **Theorem 11.1** — Five-plane architecture security invariants.

## Citation

```
Seals, L. J., Jr., & Seals, L. S. (2026).
Secure LLM Engineering with Fast-Weight Foundations.
Double-PhD Level Research Monograph.
```

## License

This research monograph and accompanying code are released under the MIT License (see `LICENSE`).

## Acknowledgments

Built upon foundational work by Schmidhuber (1991), Schlag et al. (2021), Hoffmann et al. (2022), and the broader linear Transformer / DeltaNet / confidential-computing communities.
