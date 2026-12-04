# Part III — Weight Protection and Trusted Execution

## Chapter 7 · Layered Weight Protection

Four complementary layers:

1. Spectral truncation (LoREnc) — reduces recoverable information from memory dumps
2. Safetensors format — eliminates load-time code execution
3. AES-256-GCM + HKDF with anti-rollback epoch — confidentiality at rest/transit
4. Merkle anchoring + signing — artifact substitution and rollback resistance

(TEE computation and runtime MAC chaining complete the stack in Chapters 8 and 10.)

## Chapter 8 · Heterogeneous TEE-GPU Architectures

Trusted Domain (Intel TDX / AMD SEV-SNP) holds keys and performs privacy-critical operations; bulk matrix work runs on NVIDIA GPU Confidential Computing mode with encrypted PCIe transfers.

**Theorem 8.1** — Under correct TEE implementation and out-of-scope side-channels, an adversary with root / hypervisor / physical access cannot recover plaintext weights, inputs/outputs, or decryption keys.

## Chapter 9 · Threat Detection Surfaces

Three surfaces:

1. Load-time integrity telemetry (hash, tensor names, format anomalies)
2. Behavioural telemetry (routing entropy, log-prob divergence, tool-call abuse)
3. Network telemetry (egress allow-list, DNS, connection patterns)

Automated containment protocol: halt → forensic capture → isolate → investigate → remediate.


## Where the code and diagrams are

Recipes 3.1, 7.1, 8.1, 9.1 · Diagrams 05, 06, 11, 12, 14.
