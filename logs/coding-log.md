# Coding & Research Log

**Project**: Secure LLM Engineering with Fast-Weight Foundations  
**Authors**: Lewis James Seals Jr and Laila Star Seals  
**Period**: Monograph synthesis and repository packaging

---

## Log Entries

### 2026-12-03 — Repository Scaffolding

- Created top-level structure: `docs/`, `code/`, `diagrams/`, `logs/`, `assets/`.
- Extracted all 11 recipes from the monograph into standalone, runnable Python / YAML files.
- Preserved original ASCII engineering diagrams as `.txt` sources for later rendering.
- Added MIT license and comprehensive README with theory → code navigation paths.

### Key Implementation Notes (Recipe 1.1)

- DeltaNet-style FWP uses `einops.einsum` for clarity and correctness of outer-product updates.
- Gradient checkpointing path re-computes `_step` during backward; recommended for seq_len ≥ 4k on 24 GB GPUs.
- Equivalence test with `β → ∞` and identity feature map demonstrates structural correspondence to linear attention (error-correction term intentionally disabled for pure outer-product match).

### Key Implementation Notes (Recipe 7.1)

- AES-256-GCM + HKDF-SHA256; 32-byte salt, 12-byte nonce.
- Anti-rollback via epoch stored in NVRAM-like blob; decrypt rejects lower epochs.
- Manifest embeds both ciphertext and plaintext hashes for end-to-end verification.

### Key Implementation Notes (Recipe 10.1)

- `MACChain` supports BLAKE3 (preferred) with HMAC-SHA256 fallback.
- Check frequency parameter (`f`) allows tunable trade-off; recommended `f ≥ 0.9` for high-security deployments.
- The 3-5 % overhead figure from the monograph is NOT reproduced here; Recipe 12.1 on CPU/numpy measures far higher overhead because hashing dominates tiny matmuls. A GPU measurement is still needed.

### 2026-12-03 — Stub completion pass

- Implemented Recipes 2.1, 3.1, 4.1, 5.1, 9.1 (were one-line placeholders); added 6.1, 11.1 (manifest, sidecar, smoke test) and 12.1; completed 8.1.
- Recipe 1.1: added missing `torch.utils.checkpoint` import; replaced the print-only "equivalence test" with a real comparison against reference linear attention (`delta_rule=False`).
- Recipe 10.1: full `IntegrityMonitor` + `FastWeightGuard`. Changed MAC coverage from a 1 KB prefix of W to a full-matrix keyed digest (optional keyed-random sampling); fixed blake3 key-length handling. Detection probability tracks the check fraction f.
- Generated the 14 placeholder diagrams (03, 04, 16 computed from the recipes' models; `assets/make_diagrams.py`).
- Docs: added Chapter 6 and Problem 12.4, plus code/diagram pointers.

### Open Engineering Items

- [ ] Full CUDA-graph compatible integrity path (pre-allocated buffers, no host sync).
- [ ] Production GGUF handling: Recipe 3.1 is a bounded triage parser; also use the official `gguf` package.
- [ ] Run the torch path of 1.1 / 10.1 and the manifests on real hardware / a cluster (not exercised in the authoring sandbox).
- [ ] Full ~3,000-word chapter text for Parts II-IV (docs are condensed summaries).
- [ ] Helm chart (only plain manifests are provided).
- [ ] Formal verification of MAC-chain compositionality (see Chapter 12 Problem 12.1).
- [ ] Side-channel measurement harness for MoE routing leakage (Problem 12.2).

### Diagram Inventory

18 ASCII diagrams extracted and placed under `diagrams/`:

1. FWP–Linear Transformer Correspondence  
2. DeltaNet Signal-Flow Graph  
3. Dense vs MoE Loss Surfaces  
4. MoE Configuration Nomogram  
5. Attack Tree (Exfiltrate Weights/Credentials)  
6. Model Supply Chain Trust Boundaries  
7. Apple II vs Modern LLM Telemetry  
8. PWM Addressing Timing  
9. TechStep Diagnostic Workflow  
10. Lisa vs Hypothetical Remote Diagnostics  
11. TEE-GPU Partitioning  
12. vLLM Confidential Computing Deployment  
13. Telemetry-Driven Incident Response Loop  
14. Detection Surfaces on Inference Server  
15. MAC-Chained DeltaNet Forward Pass  
16. Attack Success vs Integrity Check Rate  
17. Five-Plane Reference Architecture  
18. Deployment Sequence (Registry → First Inference)

---

*End of coding log.*
