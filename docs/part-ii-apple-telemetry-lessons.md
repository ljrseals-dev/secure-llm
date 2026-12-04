# Part II — Lessons from 1980s Apple Telemetry and Diagnostics

## Chapter 4 · Apple II Telemetry Systems

The 1988 Bioelemetry X system (Apple II controller + up to 16 remote receivers on a single twisted-pair bus) anticipates modern distributed observability:

- **Principle 4.1** — Remote acquisition with minimal wiring (in-process collectors).
- **Principle 4.2** — In-line data-quality gating at the point of acquisition.
- **Principle 4.3** — Field-reprogrammable collection logic.

These principles directly inform the telemetry plane of the reference architecture (Chapter 11).

## Chapter 5 · Diagnostic Tooling: TechStep vs Lisa

- **TechStep** (early 1990s): handheld ROM-based remote diagnostics → high serviceability, expanded attack surface.
- **Lisa** (1983): local-only POST + diagnostic floppy → no remote attack surface, operational brittleness.

**Theorem 5.1 (Diagnostic Trust Trade-Off).** Responsiveness, attack surface, and serviceability cannot all be simultaneously maximised. Modern LLM diagnostic agents should therefore expose narrow, authenticated, fully-audited interfaces.


## Chapter 6 · From Lines of Code to Token Metrics

In 1982 Apple's weekly lines-of-code form rewarded volume; Bill Atkinson's removal of roughly 2,000 lines while improving performance exposed the metric as a flawed measure of productivity. LLM telemetry must avoid the same reification trap: throughput, utilisation and routing counts are instruments, not goals.

Three-layer ontology:

| Layer | Example metrics |
|-------|-----------------|
| Infrastructure | latency, memory, KV-cache utilisation |
| Model behaviour | routing entropy, log-prob divergence, attention-state drift |
| Security posture | hash-verification failures, fast-weight integrity, anomalous egress |

Raw prompts are discarded after aggregation; only a keyed hash is retained (Recipe 6.1).

## Where the code and diagrams are

Recipes 4.1, 5.1, 6.1 · Diagrams 07-10, 13.
