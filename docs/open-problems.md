# Chapter 12 · Open Problems and Research Directions

## 12.1 Formal Verification of Fast-Weight Integrity

**Problem.** Can MAC chaining be given a compositional proof of security under adaptive adversaries?

**Conjecture.** The construction satisfies a composable security notion (e.g., universal composability) under unforgeable MAC + TEE-protected key + attested boot.

## 12.2 TEE Side-Channel Resistance for MoE Routing

**Problem.** Does expert-routing traffic leak sufficient information to reconstruct model behaviour even when weights are encrypted?

**Conjecture.** Routing patterns leak at least \(H(\text{input})\) bits about the input.

## 12.3 Telemetry-Privacy Trade-offs

**Problem.** What is the information-theoretic minimum telemetry required to detect behavioural backdoors without retaining prompt content?

## 12.4 Scaling-Law-Aware Security

**Problem.** Does the MoE sparsity trend (activation ratio N_a/N falling as N grows) change the optimal placement of integrity checks and TEE boundaries?

**Conjecture.** Sparser models shrink the per-token fast-weight and expert working set, so a fixed check fraction \(f\) covers proportionally more of the live state, but routing becomes a larger share of the observable side channel.

**Experimental design.** Run Recipe 12.1 across model sizes and routing configurations, adding a routing-leakage probe (Problem 12.2).
