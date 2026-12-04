#!/usr/bin/env bash
# Runs every recipe self-test plus repository validation. Torch-only parts skip when torch is absent.
set -euo pipefail
cd "$(dirname "$0")/../code"
for f in recipe_2_1_moe_scaling_law recipe_3_1_artifact_auditor recipe_4_1_telemetry_collector \
         recipe_5_1_secure_diagnostic_agent recipe_6_1_token_telemetry_schema recipe_7_1_safetensors_encryption \
         recipe_9_1_vllm_security_metrics recipe_10_1_integrity_checked_deltanet recipe_12_1_integrity_benchmark; do
  echo "== $f"; python "$f.py" > /dev/null && echo pass
done
echo "== recipe_11_1_sidecar"; python recipe_11_1_sidecar.py --selftest > /dev/null && echo pass
echo "== recipe_11_1_smoke_test"; python recipe_11_1_smoke_test.py --dev > /dev/null && echo pass
if python -c "import torch, einops" 2>/dev/null; then echo "== recipe_1_1"; python recipe_1_1_deltanet_fwp.py > /dev/null && echo pass; else echo "== recipe_1_1 SKIPPED (torch/einops missing)"; fi
python ../assets/validate_repo.py
