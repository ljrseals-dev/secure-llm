"""
Recipe 6.1: Token-Level Telemetry Schema and Emitter

Records, per inference request: a keyed prompt hash, token count, per-token log-prob divergence
from a reference model, expert-routing entropy, and the fast-weight integrity flag (Recipe 10.1).

Privacy / retention: raw prompts are never written. The prompt is hashed with HMAC-SHA256 under a
per-deployment secret (so equal prompts correlate within a deployment but hashes cannot be
dictionary-matched without the key), and `PromptBuffer` drops its reference to the raw text as
soon as the record is aggregated. Python cannot guarantee memory scrubbing; for strict guarantees
perform aggregation inside the TEE and never let raw prompts leave it.

Schema: assets/token_telemetry.schema.json (JSON Schema 2020-12). `validate()` below implements the
subset of keywords that schema uses, so no third-party validator is required.

Requires: numpy
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np

SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "token_telemetry.schema.json")


def load_schema(path: str = SCHEMA_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def validate(record: Dict[str, Any], schema: dict) -> List[str]:
    """Return a list of violations (empty list = valid). Supports type/required/properties/
    additionalProperties/minimum/maximum/pattern, which is everything the shipped schema uses."""
    errs: List[str] = []
    if schema.get("type") == "object" and not isinstance(record, dict):
        return ["record is not an object"]
    props = schema.get("properties", {})
    for r in schema.get("required", []):
        if r not in record:
            errs.append(f"missing required field {r!r}")
    if schema.get("additionalProperties") is False:
        errs += [f"unexpected field {k!r}" for k in record if k not in props]
    for k, v in record.items():
        s = props.get(k)
        if not s:
            continue
        t = s.get("type")
        if t == "integer" and not (isinstance(v, int) and not isinstance(v, bool)):
            errs.append(f"{k}: expected integer"); continue
        if t == "number" and not (isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)):
            errs.append(f"{k}: expected finite number"); continue
        if t == "boolean" and not isinstance(v, bool):
            errs.append(f"{k}: expected boolean"); continue
        if t == "string" and not isinstance(v, str):
            errs.append(f"{k}: expected string"); continue
        if "minimum" in s and v < s["minimum"]:
            errs.append(f"{k}: below minimum {s['minimum']}")
        if "maximum" in s and v > s["maximum"]:
            errs.append(f"{k}: above maximum {s['maximum']}")
        if "pattern" in s and not re.search(s["pattern"], v):
            errs.append(f"{k}: does not match pattern")
    return errs


def logprob_divergence(model_logprobs: np.ndarray, ref_logprobs: np.ndarray) -> np.ndarray:
    """Per-token KL(model || reference) in nats. Inputs: (T, V) arrays of log-probabilities."""
    p = np.exp(model_logprobs)
    return np.sum(p * (model_logprobs - ref_logprobs), axis=-1).clip(min=0.0)


class PromptBuffer:
    """Holds raw prompts only until aggregation; `consume` hands the text over once and forgets it."""

    def __init__(self):
        self._p: Dict[str, str] = {}

    def put(self, request_id: str, prompt: str) -> None:
        self._p[request_id] = prompt

    def consume(self, request_id: str) -> str:
        return self._p.pop(request_id)

    def __len__(self) -> int:
        return len(self._p)


class TokenTelemetryEmitter:
    def __init__(self, hmac_key: bytes, model_artifact_sha256: str, sink=None, schema: Optional[dict] = None):
        if len(hmac_key) < 32:
            raise ValueError("hmac_key must be at least 32 bytes")
        self._key = hmac_key
        self.model_sha = model_artifact_sha256
        self.sink = sink or (lambda line: None)
        self.schema = schema or load_schema()
        self.buffer = PromptBuffer()
        self.invalid = 0

    def prompt_hmac(self, prompt: str) -> str:
        return hmac.new(self._key, prompt.encode("utf-8"), hashlib.sha256).hexdigest()

    def build_record(self, request_id: str, token_count: int, model_logprobs: np.ndarray,
                     ref_logprobs: np.ndarray, routing_entropy_bits: List[float], fast_weight_ok: bool) -> dict:
        prompt = self.buffer.consume(request_id)          # raw text leaves the buffer here
        div = logprob_divergence(model_logprobs, ref_logprobs)
        rec = {
            "schema_version": 1,
            "request_id": request_id,
            "ts_unix_ns": time.time_ns(),
            "prompt_hmac": self.prompt_hmac(prompt),
            "token_count": int(token_count),
            "logprob_divergence_mean": float(div.mean()) if div.size else 0.0,
            "logprob_divergence_max": float(div.max()) if div.size else 0.0,
            "routing_entropy_bits_mean": float(np.mean(routing_entropy_bits)) if routing_entropy_bits else 0.0,
            "fast_weight_integrity": bool(fast_weight_ok),
            "model_artifact_sha256": self.model_sha,
        }
        del prompt
        return rec

    def emit(self, record: dict) -> bool:
        errs = validate(record, self.schema)
        if errs:
            self.invalid += 1
            return False
        self.sink(json.dumps(record, sort_keys=True))
        return True


def selftest() -> None:
    rng = np.random.default_rng(0)
    T, V = 12, 50
    def lp(logits):
        logits = logits - logits.max(-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    ref = lp(rng.normal(size=(T, V)))
    same = ref.copy()
    shifted = lp(rng.normal(size=(T, V)) * 2)

    assert logprob_divergence(same, ref).max() < 1e-9
    assert (logprob_divergence(shifted, ref) > 0.01).all()
    print("[ok] KL divergence: 0 for identical distributions, > 0 for a different model")

    out: List[str] = []
    em = TokenTelemetryEmitter(os.urandom(32), "sha256:" + "ab" * 32, sink=out.append)
    secret_prompt = "my SSN is 078-05-1120, please summarise"
    em.buffer.put("req-1", secret_prompt)
    rec = em.build_record("req-1", T, shifted, ref, [2.0, 2.2, 1.9], True)
    assert em.emit(rec) and len(out) == 1
    assert secret_prompt not in out[0] and "078-05-1120" not in out[0] and len(em.buffer) == 0
    print("[ok] valid record emitted; raw prompt absent from output and buffer")

    assert em.prompt_hmac("a") == em.prompt_hmac("a") != em.prompt_hmac("b")
    assert TokenTelemetryEmitter(os.urandom(32), "sha256:" + "ab" * 32).prompt_hmac("a") != em.prompt_hmac("a")
    print("[ok] prompt hash is deterministic per deployment key, different across keys")

    bad_cases = [
        dict(rec, token_count=-1),
        dict(rec, prompt_hmac="nothex"),
        dict(rec, fast_weight_integrity="yes"),
        dict(rec, raw_prompt="leak"),
        {k: v for k, v in rec.items() if k != "model_artifact_sha256"},
        dict(rec, logprob_divergence_mean=float("nan")),
    ]
    for b in bad_cases:
        assert validate(b, em.schema), b
        assert not em.emit(b)
    assert em.invalid == len(bad_cases) and len(out) == 1
    print(f"[ok] schema rejects {len(bad_cases)} malformed / over-sharing records (incl. unexpected raw_prompt field)")


if __name__ == "__main__":
    selftest()
