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

