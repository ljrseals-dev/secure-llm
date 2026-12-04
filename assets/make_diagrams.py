"""Regenerates diagrams/03..18 that are generated or framed programmatically.
Run from the repository root:  python assets/make_diagrams.py
Diagrams 03, 04 and 16 are computed from the models in Recipes 2.1 / 10.1 / 12.1 (synthetic
parameters, clearly labelled); the rest are hand-authored text framed by `box()`."""
import math, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np
import recipe_2_1_moe_scaling_law as moe

W = 77
def box(title, lines, width=None):
    width = width or max(W, len(title) + 4, max(len(l) for l in lines) + 4)  # auto-widen; never truncate
    out = ["┌" + "─" * (width - 2) + "┐", "│" + title.center(width - 2) + "│", "├" + "─" * (width - 2) + "┤"]
    for ln in lines:
        assert len(ln) <= width - 4, f"line too long ({len(ln)}): {ln!r}"
        out.append("│ " + ln.ljust(width - 4) + " │")
    out.append("└" + "─" * (width - 2) + "┘")
    return "\n".join(out) + "\n"

THETA = np.array([moe.TRUTH[k] for k in moe.PARAM_NAMES])

def d03():
    ramp = " .:-=+*#%@"
    def grid(f, xs, ys):
        v = np.array([[f(x, y) for x in xs] for y in ys]); lo, hi = v.min(), v.max()
        rows = []
        for r in v[::-1]:
            rows.append("".join(ramp[min(9, int(9 * (1 - (c - lo) / (hi - lo + 1e-12))))] for c in r))
        return rows, lo, hi
    # left: dense backbone over (log Na, log D); right: MoE over (log rho, log G) at N=1e10, D=1e11
    xs = np.linspace(8, 10.5, 30); ys = np.linspace(9, 11.5, 12)
    dense = lambda x, y: THETA[0] + THETA[1] * (10 ** x) ** -THETA[2] + THETA[3] * (10 ** y) ** -THETA[4]
    L, lo1, hi1 = grid(dense, xs, ys)
    xr = np.linspace(np.log10(0.04), np.log10(0.6), 30); yr = np.linspace(0, np.log2(64), 12)
    moef = lambda x, y: moe.loss_model(THETA, 1e10, 10 ** x, 1e11, 2 ** y, 0.125)
    R, lo2, hi2 = grid(moef, xr, yr)
    lines = ["Shading: '@' = lowest loss, ' ' = highest. Both panels computed from the SYNTHETIC",
             "ground-truth parameters of Recipe 2.1 (illustrative, not the published fit).", "",
             "DENSE backbone: loss over (log10 Na ->, log10 D ^)   MoE: loss over (log10 rho ->, log2 G ^)",
             "  no interior optimum: more of either always helps    interior optimum in BOTH axes", ""]
    for a, b in zip(L, R):
        lines.append("  " + a.ljust(34) + "   " + b)
    lines += ["", f"  dense range {lo1:.2f}..{hi1:.2f}                     MoE range {lo2:.3f}..{hi2:.3f}  (N=1e10, D=1e11, S=S*)",
              "", "Consequence (Chapter 2): the dense compute-optimal rule does not transfer to MoE -",
              "G*, S* are interior optima invariant in N and D, and rho* shifts sparser as N grows."]
    return box("DENSE VS MoE LOSS SURFACES (schematic from Recipe 2.1 model)", lines)

def d04():
    txt = moe.render_nomogram_text(THETA).splitlines()
    return box("MoE CONFIGURATION NOMOGRAM (synthetic parameters, Recipe 2.1)",
               [t for t in txt] + ["", "How to read: pick your total parameter count N (row) and compute budget C (column);",
                "the cell gives the activation ratio rho = Na/N to train at. Use G*, S* from the header.",
                "Regenerate with fitted parameters from YOUR sweep: render_nomogram_text(theta)."])

def d16():
    fs = [i / 20 for i in range(21)]; ms = [1, 2, 4, 8]; marks = {1: "1", 2: "2", 4: "4", 8: "8"}
    H, Wd = 16, 42
    grid = [[" "] * Wd for _ in range(H)]
    for m in ms:
        for i in range(Wd):
            f = i / (Wd - 1); p = (1 - f) ** m
            r = H - 1 - int(round(p * (H - 1)))
            grid[r][i] = marks[m]
    lines = ["P(attack escapes) = (1 - f)^m   for an adversary tampering with m distinct windows",
             "(measured by Recipe 12.1: empirical escape rates match this curve within CI)", ""]
    for r in range(H):
        y = (H - 1 - r) / (H - 1)
        lines.append(f"{y:4.2f} |" + "".join(grid[r]))
    lines.append("     +" + "-" * Wd)
    lines.append("      0.0" + " " * 9 + "0.25" + " " * 9 + "0.5" + " " * 9 + "0.75" + " " * 7 + "1.0")
    lines += ["      check fraction f (share of update windows covered)", "",
              "Curves labelled by m. m = 1 is linear: checking a fraction f removes f of the attack",
              "surface (Theorem 10.2). Multi-window attacks are caught far sooner, but a single",
              "tampered window still escapes with probability 1 - f, hence the f >= 0.9 guidance.",
              "The check schedule is keyed, so the adversary cannot aim at unchecked windows."]
    return box("ATTACK SUCCESS VS INTEGRITY-CHECK RATE", lines)

DIAGRAMS = {
"03-dense-vs-moe-loss-surfaces.txt": d03,
"04-moe-configuration-nomogram.txt": d04,
"16-attack-success-vs-check-rate.txt": d16,
"05-attack-tree-exfiltrate.txt": lambda: box("ATTACK TREE: EXFILTRATE MODEL WEIGHTS OR CREDENTIALS", [
"GOAL: exfiltrate weights or credentials                       (OR of three branches)",
"|",
"+-- A. Load-time code execution                                 control: Recipe 3.1, 7.1",
"|     +-- A1 pickle / torch .pt checkpoint with __reduce__ payload   -> reject pickle formats",
"|     +-- A2 safetensors header abuse (bad offsets, huge header)     -> strict header audit",
"|     +-- A3 GGUF chat_template Jinja injection                      -> metadata scan, sandbox",
"|     +-- A4 tampered artifact swapped in registry / mirror          -> pinned hash + signature",
"|",
"+-- B. Behavioural backdoor                                     control: Ch. 6, 9, Recipe 6.1",
"|     +-- B1 trigger phrase leaks system prompt / credentials        -> log-prob divergence",
"|     +-- B2 tool-call abuse after trigger                           -> tool allow-list + audit",
"|     +-- B3 covert channel in routing / timing                      -> routing-entropy alerts",
"|",
"+-- C. Platform / runtime                                       control: Ch. 8, 10, Recipe 5.1",
"      +-- C1 inference-server CVE (RCE, SSRF)                        -> loopback bind, mTLS gateway",
"      +-- C2 read GPU/host memory for fast-weight state              -> TEE, MAC-chained state",
"      +-- C3 hypervisor / cloud operator reads plaintext             -> TDX + GPU CC, attested keys",
"      +-- C4 rollback to vulnerable weights                          -> anti-rollback epoch",
"",
"Leaf order is not likelihood. Every leaf names the control that cuts it; a leaf with no",
"control is an open risk and belongs in docs/open-problems.md."]),
"06-supply-chain-trust-boundaries.txt": lambda: box("MODEL SUPPLY CHAIN: TRUST BOUNDARIES", [
"  [Training]  --->  [Registry]  --->  [Mirror / CDN]  --->  [Deploy pipeline]  --->  [Worker]",
"      |                 |                  |                      |                      |",
"   B0 author         B1 publish         B2 transit            B3 admission           B4 runtime",
"",
"B0  author boundary     LoREnc spectral protection, safetensors serialisation, build manifest",
"B1  publish boundary    manifest signed (Ed25519 / OpenSSF model signing); Merkle root over",
"                        shards; epoch incremented (anti-rollback)",
"B2  transit boundary    untrusted. AES-256-GCM + HKDF; ciphertext hash pinned in the manifest",
"B3  admission boundary  Recipe 3.1 audit: format sniffing, hash pin, header/metadata checks;",
"                        signature + epoch verified BEFORE any decrypt",
"B4  runtime boundary    attested key release into TDX memory; plaintext only in tmpfs inside",
"                        the TEE; fast-weight MAC chain protects the runtime state",
"",
"Rule: nothing crosses a boundary on trust. Each hop re-verifies what the previous hop claims,",
"and a failed check at any boundary stops the pipeline (no 'warn and continue')."]),
"07-apple-ii-vs-llm-telemetry.txt": lambda: box("APPLE II TELEMETRY VS LLM TELEMETRY", [
"1988 BIOTELEMETRY (Apple II)                    MODERN LLM SERVING",
"",
"  remote receivers (x3)                           inference workers (xN)",
"        |  single twisted pair                          |  one line-protocol socket",
"        v                                               v",
"  slave boards  (PWM-addressed)                   in-process collector (Recipe 4.1)",
"        |                                               |",
"        v                                               v",
"  Apple II controller card                        controller receiver / metrics agent",
"   - validates data quality                        - re-validates quality (QualityGate)",
"   - real-time clock stamps                        - nanosecond timestamps, skew checks",
"        |                                               |",
"        v                                               v",
"  floppy disk archive                             time-series store + SIEM (Recipe 9.1)",
"        |                                               |",
"        v                                               v",
"  field-modifiable BASIC/assembly                 JSON gate rules reloaded at runtime",
"",
"Principles carried over: (4.1) minimal wiring, (4.2) quality gating at the source,",
"(4.3) field-reprogrammable collection logic."]),
"08-pwm-addressing.txt": lambda: box("PULSE-WIDTH-MODULATED ADDRESSING (schematic)", [
"One wire pair carries both addressing and data. The controller selects a station by the",
"WIDTH of the select pulse; each slave measures it and answers only if it matches.",
"(Widths below are illustrative units, not the original hardware's timings.)",
"",
"select pulse for station 1 (width 1 unit):   ___|‾|_____________________________",
"select pulse for station 2 (width 2 units):  ___|‾‾|____________________________",
"select pulse for station 3 (width 3 units):  ___|‾‾‾|___________________________",
"",
"                    |<- select ->|<- guard ->|<-------- reply window -------->|",
"controller drives:   ‾‾‾‾‾‾‾‾‾‾‾‾                                               ",
"station 2 drives:                             ‾‾|__|‾‾|_|‾‾|____|‾‾|_|‾‾       (data)",
"",
"Modern analogue: the worker id in the line-protocol `source` tag. The lesson is economy:",
"addressing, data and clock share one channel, so there is exactly one thing to secure,",
"rate-limit and audit."]),
"09-techstep-diagnostic-workflow.txt": lambda: box("TECHSTEP DIAGNOSTIC WORKFLOW (sequence)", [
"Technician        TechStep (ROM tool)     Target Mac port         Diagnostic ROM",
"    |                    |                  (ADB/serial/SCSI)           |",
"    |-- select test ---->|                        |                     |",
"    |                    |-- open session ------->|                     |",
"    |                    |                        |-- run routine ----->|",
"    |                    |                        |<---- result --------|",
"    |                    |<--- status/bytes ------|                     |",
"    |<--- pass/fail -----|                        |                     |",
"",
"Trust properties: tool sold only to authorised service providers (identity), fixed ROM",
"routines (no arbitrary code), physical connection (no network exposure).",
"LLM analogue (Recipe 5.1): client cert CN = technician identity, fixed command allow-list =",
"ROM routines, mTLS over a private network = the physical port, audit log = service record."]),
"10-lisa-vs-remote-diagnostics.txt": lambda: box("LISA LOCAL-ONLY VS HYPOTHETICAL REMOTE DIAGNOSTICS", [
"LISA (as built)                               HYPOTHETICAL REMOTE PATH",
"",
"  power-on self test (hardware)                  power-on self test",
"        |                                              |",
"        v                                              v",
"  diagnostic floppy, physically inserted         remote diagnostic channel",
"        |                                              |",
"        |                         ===== trust boundary the Lisa refused to cross =====",
"        v                                              v",
"  technician reads the screen on site            technician reads results from afar",
"",
"  attack surface:   physical access only         + network, credentials, protocol parsing",
"  serviceability:   carry-in / on-site           + fast, no travel",
"  responsiveness:   slow                         + fast",
"",
"Theorem 5.1: responsiveness, attack surface and serviceability cannot all be maximised.",
"Choosing remote means shrinking the channel: narrow, authenticated, audited (Recipe 5.1)."]),
"11-tee-gpu-partitioning.txt": lambda: box("TEE-GPU PARTITIONING", [
"+------------- TRUSTED DOMAIN (Intel TDX guest) -------------+     +--- GPU (CC mode) ---+",
"|  attestation client        key-release token                |     |                     |",
"|  decryption key (never leaves the domain)                   |     |  bulk matmul        |",
"|  privacy-critical tensors: attention-head projections, FFN  | <=> |  kernels on         |",
"|  fast-weight state + MAC key (Recipe 10.1)                  |     |  encrypted buffers  |",
"|  plaintext weights in tmpfs (encrypted guest RAM)           |     |                     |",
"+--------------------------------------------------------------+     +---------------------+",
"          ^                                      encrypted PCIe transfers (bounce buffers)",
"          | attested key release",
"+--------------------+        +-----------------------------+",
"| attestation service|        | object store: AES-256-GCM    |",
"| (verifies TDX+GPU) |        | weights (ciphertext only)    |",
"+--------------------+        +-----------------------------+",
"",
"Guarantee (Theorem 8.1): confidentiality + integrity of weights and data DURING computation",
"against host OS, hypervisor and operator. Residual risk: side channels through shared GPU",
"resources and observable MoE routing / timing (Open Problem 12.2) are out of scope."]),
"12-vllm-cc-deployment.txt": lambda: box("vLLM CONFIDENTIAL-COMPUTING DEPLOYMENT (pod view, Recipes 8.1 / 11.1)", [
"namespace llm-confidential        NetworkPolicy: default deny; ingress 8443 from api-gateway only",
"",
"+------------------------------- Pod (TDX RuntimeClass) -------------------------------+",
"| init: weight-decryptor --(attest, verify manifest, decrypt)--> tmpfs /models/plain   |",
"|       writes /run/secure/weights_verified                                             |",
"|                                                                                       |",
"| [vllm 127.0.0.1:8000] <== loopback ==> [tls-gateway :8443 mTLS, TLS1.3] <== clients   |",
"|        |  FastWeightGuard writes /run/secure/fwg_status.json                          |",
"|        v                                                                              |",
"| [telemetry-sidecar]  controller 127.0.0.1:9109 | /metrics :9100 | RFC5424 -> SIEM     |",
"|                                                                                       |",
"| volumes (all memory-backed): model-plain, run-secure, tmp   root fs: read-only        |",
"+---------------------------------------------------------------------------------------+",
"    ^ encrypted-weights PVC (ciphertext)      ^ attestation-policy ConfigMap",
"",
"Ready only when /run/secure/ready exists (smoke test passed) AND vLLM /health answers."]),
"13-telemetry-incident-response-loop.txt": lambda: box("TELEMETRY-DRIVEN INCIDENT-RESPONSE LOOP", [
"        +--------> 1. EMIT  (4.1 collector, 6.1 schema, 9.1 gauges)",
"        |                  |",
"        |                  v",
"        |          2. GATE  quality gate drops implausible / untimestamped samples",
"        |                  |",
"        |                  v",
"        |          3. DETECT  alert rules (weight_hash_verified==0, integrity<1, anomalies)",
"        |                  |",
"        |                  v",
"        |          4. CONTAIN  halt + attest, drop readiness, quarantine weights",
"        |                  |",
"        |                  v",
"        |          5. CAPTURE  audit-log hash chain + forensic snapshot (no raw prompts)",
"        |                  |",
"        |                  v",
"        +---------- 6. REMEDIATE  re-verify artifact, rotate keys, bump epoch, redeploy",
"",
"Invariant: every detection signal is traceable to a specific artifact hash or runtime state."]),
"14-detection-surfaces.txt": lambda: box("DETECTION SURFACES ON THE INFERENCE SERVER", [
"                          +----------------------------------+",
" (1) LOAD-TIME  ------->  | weight loader   hook: hash, tensor-name and format checks   |",
"                          |                                  |",
" (2) BEHAVIOURAL ------>  | forward pass    hook: routing entropy, log-prob divergence, |",
"                          |                       fast-weight MAC chain, tool calls     |",
"                          |                                  |",
" (3) NETWORK  -------->   | egress          hook: allow-list, DNS, connection patterns  |",
"                          +----------------------------------+",
"",
"  surface        signal                          metric / event                    recipe",
"  load-time      hash mismatch, unknown tensor   vllm:weight_hash_verified         3.1, 9.1",
"  behavioural    entropy / KL anomalies          vllm:routing_entropy_bits, KL      4.1, 6.1",
"  behavioural    state tampering                 vllm:fast_weight_integrity         10.1",
"  network        unapproved egress, DNS exfil    NetworkPolicy drops + flow logs    8.1",
"",
"Treat the inference server as a high-privilege process: least privilege, no shell, no",
"service-account token, read-only root fs, loopback-only engine port."]),
"18-deployment-sequence.txt": lambda: box("DEPLOYMENT SEQUENCE: REGISTRY -> FIRST INFERENCE", [
"Registry   Init container   Attestation svc   TDX pod / vLLM     Sidecar        Client",
"   |             |                  |                 |                |             |",
"   |<-- fetch signed manifest -------|                 |                |             |",
"   |-- manifest + ciphertext ->|     |                 |                |             |",
"   |             |-- verify signature, epoch >= stored, ciphertext hash ----|           |",
"   |             |-- quote (TDX + GPU CC) ->|          |                |             |",
"   |             |<-- key-release token ----|          |                |             |",
"   |             |-- derive key (HKDF), AES-GCM decrypt into tmpfs ------|             |",
"   |             |-- verify plaintext hash; write weights_verified ----->|             |",
"   |             |                  |   vLLM starts on 127.0.0.1         |             |",
"   |             |                  |                 |-- fwg_status ---->|            |",
"   |             |                  |                 |  smoke test: planes 1-5 pass   |",
"   |             |                  |                 |  ready file written            |",
"   |             |                  |                 |<--- readiness --|              |",
"   |             |                  |                 |<============== mTLS request ====|",
"   |             |                  |                 |-- MAC-chained forward; telemetry ->|",
"   |             |                  |                 |========== response ============>|",
"",
"Every arrow into the pod is preceded by a verification; a failure at any step aborts."]),
}

if __name__ == "__main__":
    outdir = os.path.join(ROOT, "diagrams")
    for name, fn in DIAGRAMS.items():
        text = fn()
        open(os.path.join(outdir, name), "w").write(text)
        print("wrote", name, len(text.splitlines()), "lines")
