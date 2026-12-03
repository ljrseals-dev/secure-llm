# Chapter 12 · Open Problems and Research Directions

## 12.1 Formal Verification of Fast-Weight Integrity

**Problem.** Can MAC chaining be given a compositional proof of security under adaptive adversaries?

**Conjecture.** The construction satisfies a composable security notion (e.g., universal composability) under unforgeable MAC + TEE-protected key + attested boot.

## 12.2 TEE Side-Channel Resistance for MoE Routing

**Problem.** Does expert-routing traffic leak sufficient information to reconstruct model behaviour even when weights are encrypted?

**Conjecture.** Routing patterns leak at least \(H(\text{input})\) bits about the input.

## 12.3 Telemetry-Privacy Trade-offs

**Problem.** What is the information-theoretic minimum telemetry required to detect behavioural backdoors without retaining prompt content?

