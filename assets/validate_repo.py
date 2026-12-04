"""Repository validation: no stub markers, every README-listed file exists, YAML parses and
satisfies the security invariants the manifests claim."""
import os, re, sys, yaml
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
bad = []
def rd(p): return open(os.path.join(ROOT, p), encoding="utf-8").read()

for d in ("code", "diagrams", "docs"):
    for f in sorted(os.listdir(os.path.join(ROOT, d))):
        if f.endswith(".pyc") or f == "__pycache__": continue
        t = rd(f"{d}/{f}")
        if re.search(r"See monograph for full", t) or len(t.strip()) < 200 and d != "docs":
            bad.append(f"stub: {d}/{f}")
listed = re.findall(r"[├└]── ([\w.\-]+\.\w+)", rd("README.md"))
have = {f for d in ("code", "diagrams", "docs", "logs", "assets") for f in os.listdir(os.path.join(ROOT, d))} | {"README.md", "LICENSE"}
bad += [f"README lists missing file: {f}" for f in listed if f not in have]

def docs(p): return [d for d in yaml.safe_load_all(rd(p)) if d]
def deployment(p):
    return next(d for d in docs(p) if d["kind"] == "Deployment")
for p in ("code/recipe_8_1_vllm_cc_deployment.yaml", "code/recipe_11_1_end_to_end_manifest.yaml"):
    dep = deployment(p); spec = dep["spec"]["template"]["spec"]
    ctrs = spec["initContainers"] + spec["containers"]
    if spec.get("hostNetwork") or spec.get("automountServiceAccountToken") is not False: bad.append(f"{p}: hostNetwork/SA token")
    for c in ctrs:
        sc = c.get("securityContext", {})
        if not (sc.get("readOnlyRootFilesystem") and sc.get("allowPrivilegeEscalation") is False and sc.get("capabilities", {}).get("drop") == ["ALL"]):
            bad.append(f"{p}: container {c['name']} not hardened")
    v = next(c for c in spec["containers"] if c["name"] == "vllm")
    if v["args"][v["args"].index("--host") + 1] != "127.0.0.1": bad.append(f"{p}: vLLM not loopback-only")
    mp = next(x for x in spec["volumes"] if x["name"] == "model-plain")
    if mp["emptyDir"].get("medium") != "Memory": bad.append(f"{p}: plaintext volume not tmpfs")
    if "nvidia.com/gpu" not in v["resources"]["limits"]: bad.append(f"{p}: no GPU limit")
    if not spec.get("runtimeClassName"): bad.append(f"{p}: no runtimeClassName")
if not any(d["kind"] == "NetworkPolicy" and d["spec"]["podSelector"] == {} for d in docs("code/recipe_8_1_vllm_cc_deployment.yaml")): bad.append("8.1: no default-deny")
names = {r["alert"] for d in docs("code/recipe_11_1_end_to_end_manifest.yaml") if d["kind"] == "PrometheusRule" for g in d["spec"]["groups"] for r in g["rules"]}
if names != {"WeightHashVerificationFailed", "FastWeightIntegrityFailed"}: bad.append("11.1: alerts missing")
yaml.safe_load(rd("assets/docker-compose.dev.yaml"))
print("\n".join(bad) if bad else "[ok] repository validation passed")
sys.exit(1 if bad else 0)
