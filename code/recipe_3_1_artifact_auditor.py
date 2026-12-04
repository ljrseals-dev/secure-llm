"""
Recipe 3.1: Auditing a Model Artifact Before Loading

Static, non-executing audit. Nothing here ever unpickles or loads a model.

  (i)   rejects pickle-based formats (sniffed from CONTENT, not just the extension)
  (ii)  verifies SHA-256 against a pinned manifest (unpinned files are rejected)
  (iii) validates the safetensors header (bounds, offsets, dtypes, sizes) and flags unexpected keys
  (iv)  scans GGUF metadata for embedded templating directives / Jinja sandbox-escape gadgets

Usage:
    python recipe_3_1_artifact_auditor.py model.safetensors --manifest pins.json [--allow-name REGEX]
    python recipe_3_1_artifact_auditor.py --selftest
Exit status 0 = pass, 1 = rejected.  pins.json: {"artifacts": {"model.safetensors": "sha256:<hex>"}}

Scope: this is a bounded, defensive parser for triage. For production GGUF handling also use the
official `gguf` package; a clean audit is evidence, not proof, that an artifact is benign.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import pickletools
import re
import struct
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

CRITICAL, HIGH, MEDIUM, LOW = "CRITICAL", "HIGH", "MEDIUM", "LOW"
REJECTING = {CRITICAL, HIGH}

MAX_ST_HEADER = 64 * 1024 * 1024
MAX_GGUF_KV = 100_000
MAX_GGUF_TENSORS = 1_000_000
MAX_GGUF_STRING = 16 * 1024 * 1024
MAX_GGUF_ARRAY = 10_000_000
MAX_GGUF_DEPTH = 4

ST_DTYPES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1, "I16": 2, "U16": 2, "F16": 2,
             "BF16": 2, "I32": 4, "U32": 4, "F32": 4, "F64": 8, "I64": 8, "U64": 8}

TEMPLATE_MARKERS = re.compile(r"\{\{|\{%|\{#|\$\{|<%")
JINJA_DANGEROUS = [
    (re.compile(r"__[A-Za-z0-9_]+__"), "dunder attribute access (sandbox-escape primitive)"),
    (re.compile(r"\{%-?\s*(import|include|extends|from)\b"), "template import/include/extends"),
    (re.compile(r"\b(subprocess|popen|os\.system|importlib|builtins|eval|exec)\b"), "code-execution keyword"),
    (re.compile(r"\b(lipsum|cycler|joiner)\b"), "known Jinja global used in escape gadgets"),
]


@dataclass
class Finding:
    severity: str
    code: str
    message: str


@dataclass
class AuditReport:
    path: str
    fmt: str = "unknown"
    sha256: str = ""
    findings: List[Finding] = field(default_factory=list)

    def add(self, sev: str, code: str, msg: str) -> None:
        self.findings.append(Finding(sev, code, msg))

    @property
    def passed(self) -> bool:
        return not any(f.severity in REJECTING for f in self.findings)

    def to_dict(self) -> dict:
        return {"path": self.path, "format": self.fmt, "sha256": self.sha256, "passed": self.passed,
                "findings": [f.__dict__ for f in self.findings]}


# ------------------------------------------------------------------ sniffing & hashing
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sniff_format(path: str) -> str:
    with open(path, "rb") as f:
        head = f.read(16)
    if head[:4] == b"GGUF":
        return "gguf"
    if head[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(path) as z:
                if any(n.endswith(".pkl") for n in z.namelist()):
                    return "torch_zip_pickle"
        except zipfile.BadZipFile:
            pass
        return "zip"
    if head[:1] == b"\x80" and len(head) > 1 and head[1] in range(2, 6):
        return "pickle"
    if len(head) >= 9:
        n = struct.unpack("<Q", head[:8])[0]
        if 2 <= n <= MAX_ST_HEADER and head[8:9] == b"{":
            return "safetensors"
    return "unknown"


# ------------------------------------------------------------------ pickle (never executed)
def audit_pickle_bytes(data: bytes, rep: AuditReport, label: str) -> None:
    rep.add(CRITICAL, "PICKLE_FORMAT",
            f"{label}: pickle-based weights execute code on load; reject (convert to safetensors in a sandbox).")
    globals_seen = set()
    try:
        recent: List[str] = []
        for i, (op, arg, _pos) in enumerate(pickletools.genops(io.BytesIO(data))):
            if i > 2_000_000:
                break
            if op.name == "GLOBAL":
                globals_seen.add(str(arg).replace(" ", "."))
            elif op.name == "STACK_GLOBAL" and len(recent) >= 2:
                globals_seen.add(f"{recent[-2]}.{recent[-1]}")
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                recent.append(str(arg)); recent = recent[-2:]
    except Exception as e:  # malformed pickle stream is itself suspicious
        rep.add(HIGH, "PICKLE_PARSE_ERROR", f"{label}: could not disassemble safely: {type(e).__name__}")
    if globals_seen:
        rep.add(CRITICAL, "PICKLE_IMPORTS", f"{label}: imports {sorted(globals_seen)[:12]}")


def audit_torch_zip(path: str, rep: AuditReport) -> None:
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.filename.endswith(".pkl"):
                if info.file_size > 512 * 1024 * 1024:
                    rep.add(HIGH, "PICKLE_TOO_LARGE", f"{info.filename} unreasonably large")
                    continue
                audit_pickle_bytes(z.read(info), rep, info.filename)


# ------------------------------------------------------------------ safetensors
def _no_dupes(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate key {k!r}")
        d[k] = v
    return d


def audit_safetensors(path: str, rep: AuditReport, allowed_names: Optional[List[str]] = None) -> None:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            rep.add(HIGH, "ST_TRUNCATED", "file shorter than 8 bytes"); return
        n = struct.unpack("<Q", raw)[0]
        if n > MAX_ST_HEADER or 8 + n > size:
            rep.add(HIGH, "ST_HEADER_BOUNDS", f"header length {n} exceeds limits/file size {size}"); return
        hdr_bytes = f.read(n)
    if not hdr_bytes.startswith(b"{"):
        rep.add(HIGH, "ST_HEADER_START", "header must start with '{'"); return
    try:
        header = json.loads(hdr_bytes.decode("utf-8"), object_pairs_hook=_no_dupes)
    except Exception as e:
        rep.add(HIGH, "ST_HEADER_JSON", f"invalid header JSON: {e}"); return
    if not isinstance(header, dict):
        rep.add(HIGH, "ST_HEADER_TYPE", "header is not an object"); return

    meta = header.pop("__metadata__", None)
    if meta is not None:
        if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
            rep.add(MEDIUM, "ST_METADATA_TYPE", "__metadata__ must map str -> str")
        else:
            for k, v in meta.items():
                if TEMPLATE_MARKERS.search(v):
                    rep.add(MEDIUM, "ST_METADATA_TEMPLATE", f"metadata[{k!r}] contains templating directives")

    patterns = [re.compile(p) for p in allowed_names] if allowed_names else None
    spans = []
    data_len = size - 8 - n
    for name, info in header.items():
        if not isinstance(info, dict) or {"dtype", "shape", "data_offsets"} - set(info):
            rep.add(HIGH, "ST_TENSOR_SCHEMA", f"tensor {name!r}: missing dtype/shape/data_offsets"); continue
        if re.search(r"[\x00-\x1f]|\.\./|^/", name):
            rep.add(HIGH, "ST_NAME_SUSPICIOUS", f"tensor name {name!r} has control chars or path traversal")
        if patterns is not None and not any(p.fullmatch(name) for p in patterns):
            rep.add(MEDIUM, "ST_UNEXPECTED_KEY", f"tensor name {name!r} not in allow-list")
        dt, shape, offs = info["dtype"], info["shape"], info["data_offsets"]
        if dt not in ST_DTYPES:
            rep.add(HIGH, "ST_DTYPE", f"tensor {name!r}: unknown dtype {dt!r}"); continue
        if not (isinstance(shape, list) and all(isinstance(x, int) and x >= 0 for x in shape)):
            rep.add(HIGH, "ST_SHAPE", f"tensor {name!r}: invalid shape"); continue
        if not (isinstance(offs, list) and len(offs) == 2 and all(isinstance(x, int) and x >= 0 for x in offs)
                and offs[0] <= offs[1]):
            rep.add(HIGH, "ST_OFFSETS", f"tensor {name!r}: invalid data_offsets"); continue
        count = 1
        for x in shape:
            count *= x
        if offs[1] - offs[0] != count * ST_DTYPES[dt]:
            rep.add(HIGH, "ST_SIZE_MISMATCH", f"tensor {name!r}: byte span != prod(shape)*itemsize")
        spans.append((offs[0], offs[1], name))
    spans.sort()
    cursor = 0
    for b, e, name in spans:
        if b != cursor:
            rep.add(HIGH, "ST_GAP_OR_OVERLAP", f"tensor {name!r} starts at {b}, expected {cursor}")
        cursor = max(cursor, e)
    if spans and cursor != data_len:
        rep.add(HIGH, "ST_TRAILING_DATA", f"tensors cover {cursor} bytes but data section is {data_len}")


# ------------------------------------------------------------------ GGUF
class _GGUFReader:
    def __init__(self, f, size):
        self.f, self.size = f, size

    def take(self, n: int) -> bytes:
        if n < 0 or self.f.tell() + n > self.size:
            raise ValueError("read past end of file")
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("short read")
        return b

    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > MAX_GGUF_STRING:
            raise ValueError("string too long")
        return self.take(n).decode("utf-8", "replace")


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _gguf_value(r: _GGUFReader, vtype: int, depth: int = 0, keep_strings: bool = True):
    if vtype in _SCALAR:
        fmt = _SCALAR[vtype]
        return struct.unpack(fmt, r.take(struct.calcsize(fmt)))[0]
    if vtype == 8:
        s = r.string()
        return s if keep_strings else None
    if vtype == 9:
        if depth >= MAX_GGUF_DEPTH:
            raise ValueError("array nesting too deep")
        et, n = r.u32(), r.u64()
        if n > MAX_GGUF_ARRAY:
            raise ValueError("array too large")
        out = []
        for _ in range(n):  # array contents (e.g. vocab) are parsed for offsets but not retained
            v = _gguf_value(r, et, depth + 1, keep_strings=False)
            if len(out) < 4 and v is not None:
                out.append(v)
        return out
    raise ValueError(f"unknown GGUF value type {vtype}")


def audit_gguf(path: str, rep: AuditReport) -> None:
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = _GGUFReader(f, size)
        try:
            if r.take(4) != b"GGUF":
                rep.add(HIGH, "GGUF_MAGIC", "bad magic"); return
            version = r.u32()
            if version not in (2, 3):
                rep.add(MEDIUM, "GGUF_VERSION", f"unsupported/unknown GGUF version {version}")
            n_tensors, n_kv = r.u64(), r.u64()
            if n_tensors > MAX_GGUF_TENSORS or n_kv > MAX_GGUF_KV:
                rep.add(HIGH, "GGUF_COUNTS", f"implausible counts tensors={n_tensors} kv={n_kv}"); return
            for _ in range(n_kv):
                key = r.string()
                vtype = r.u32()
                val = _gguf_value(r, vtype)
                if isinstance(val, str):
                    _scan_gguf_string(key, val, rep)
        except (ValueError, struct.error) as e:
            rep.add(HIGH, "GGUF_PARSE", f"malformed metadata: {e}")


def _scan_gguf_string(key: str, val: str, rep: AuditReport) -> None:
    if key == "tokenizer.chat_template":
        for rx, why in JINJA_DANGEROUS:
            if rx.search(val):
                rep.add(HIGH, "GGUF_TEMPLATE_DANGEROUS", f"{key}: {why}")
    elif TEMPLATE_MARKERS.search(val):
        rep.add(MEDIUM, "GGUF_TEMPLATE_IN_METADATA", f"{key}: contains templating directives")


# ------------------------------------------------------------------ orchestration
def verify_pin(path: str, manifest: Optional[dict], rep: AuditReport) -> None:
    rep.sha256 = sha256_file(path)
    if manifest is None:
        rep.add(HIGH, "NO_MANIFEST", "no pinned manifest supplied; refusing to trust an unpinned artifact")
        return
    pins = manifest.get("artifacts", {})
    name = os.path.basename(path)
    if name not in pins:
        rep.add(HIGH, "UNPINNED", f"{name} is not listed in the manifest")
    elif not hmac.compare_digest(pins[name].lower(), rep.sha256.lower()):
        rep.add(CRITICAL, "HASH_MISMATCH", f"{name}: expected {pins[name][:23]}..., got {rep.sha256[:23]}...")


def audit_path(path: str, manifest: Optional[dict] = None, allowed_names: Optional[List[str]] = None) -> AuditReport:
    rep = AuditReport(path)
    rep.fmt = sniff_format(path)
    verify_pin(path, manifest, rep)
    ext = os.path.splitext(path)[1].lower()
    expected = {".safetensors": "safetensors", ".gguf": "gguf"}.get(ext)
    if expected and rep.fmt != expected:
        rep.add(HIGH, "EXT_CONTENT_MISMATCH", f"extension says {expected}, content looks like {rep.fmt}")
    if ext in (".pkl", ".pickle", ".pt", ".pth", ".ckpt") and rep.fmt not in ("pickle", "torch_zip_pickle"):
        rep.add(HIGH, "PICKLE_EXTENSION", f"{ext} files are conventionally pickle-based")
    if rep.fmt == "safetensors":
        audit_safetensors(path, rep, allowed_names)
    elif rep.fmt == "gguf":
        audit_gguf(path, rep)
    elif rep.fmt == "torch_zip_pickle":
        audit_torch_zip(path, rep)
    elif rep.fmt == "pickle":
        with open(path, "rb") as f:
            audit_pickle_bytes(f.read(512 * 1024 * 1024), rep, os.path.basename(path))
    else:
        rep.add(HIGH, "UNKNOWN_FORMAT", f"unrecognised format ({rep.fmt}); only safetensors/GGUF are accepted")
    return rep


# ------------------------------------------------------------------ self-test
def _write_safetensors(path, tensors, metadata=None, corrupt_offsets=False):
    header, blob = {}, b""
    for name, (dt, shape, payload) in tensors.items():
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [len(blob), len(blob) + len(payload)]}
        blob += payload
    if metadata:
        header["__metadata__"] = metadata
    if corrupt_offsets:
        header[next(iter(tensors))]["data_offsets"][1] += 4
    hb = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + blob)


def _gguf_kv(key, vtype, payload: bytes) -> bytes:
    kb = key.encode()
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + payload


def _gguf_str(s: str) -> bytes:
    b = s.encode(); return struct.pack("<Q", len(b)) + b


def _write_gguf(path, kvs: List[bytes]):
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(kvs)) + b"".join(kvs))


def selftest() -> None:
    import pickle
    with tempfile.TemporaryDirectory() as d:
        P = lambda n: os.path.join(d, n)
        good = P("good.safetensors")
        _write_safetensors(good, {"layers.0.w": ("F32", [2, 2], b"\x00" * 16), "layers.0.b": ("F32", [2], b"\x00" * 8)},
                           metadata={"format": "pt"})
        pins = {"artifacts": {"good.safetensors": sha256_file(good)}}

        r = audit_path(good, pins, [r"layers\.\d+\.(w|b)"])
        assert r.passed and not r.findings, r.findings
        print("[ok] clean safetensors with pinned hash passes")

        assert not audit_path(good, None).passed
        print("[ok] missing manifest => rejected")

        assert any(f.code == "HASH_MISMATCH" for f in audit_path(good, {"artifacts": {"good.safetensors": "sha256:" + "0" * 64}}).findings)
        print("[ok] hash mismatch => CRITICAL")

        r = audit_path(good, pins, [r"embed\..*"])
        assert any(f.code == "ST_UNEXPECTED_KEY" for f in r.findings) and r.passed
        print("[ok] unexpected tensor names flagged (MEDIUM, non-rejecting)")

        bad = P("bad.safetensors")
        _write_safetensors(bad, {"w": ("F32", [2, 2], b"\x00" * 16)}, corrupt_offsets=True)
        r = audit_path(bad, {"artifacts": {"bad.safetensors": sha256_file(bad)}})
        assert not r.passed and any(f.code == "ST_SIZE_MISMATCH" for f in r.findings)
        print("[ok] inconsistent offsets/sizes => rejected")

        meta = P("meta.safetensors")
        _write_safetensors(meta, {"w": ("F32", [1], b"\x00" * 4)}, metadata={"note": "{{ cycler.__init__ }}"})
        r = audit_path(meta, {"artifacts": {"meta.safetensors": sha256_file(meta)}})
        assert any(f.code == "ST_METADATA_TEMPLATE" for f in r.findings)
        print("[ok] templating in safetensors metadata flagged")

        # pickle payload built with a harmless target (builtins.print); we only ever *disassemble* it
        class Harmless:
            def __reduce__(self): return (print, ("never executed",))
        pk = P("weights.bin")
        with open(pk, "wb") as f:
            f.write(pickle.dumps(Harmless(), protocol=4))
        r = audit_path(pk, {"artifacts": {"weights.bin": sha256_file(pk)}})
        assert r.fmt == "pickle" and not r.passed and any(f.code == "PICKLE_IMPORTS" for f in r.findings)
        print("[ok] raw pickle rejected, imports listed without executing")

        zp = P("model.pt")
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("archive/data.pkl", pickle.dumps(Harmless(), protocol=2))
        r = audit_path(zp, {"artifacts": {"model.pt": sha256_file(zp)}})
        assert r.fmt == "torch_zip_pickle" and not r.passed
        print("[ok] torch zip-pickle checkpoint rejected")

        fake = P("fake.safetensors")
        os.replace(pk, fake)
        r = audit_path(fake, {"artifacts": {"fake.safetensors": sha256_file(fake)}})
        assert any(f.code == "EXT_CONTENT_MISMATCH" for f in r.findings) and not r.passed
        print("[ok] pickle disguised as .safetensors caught by content sniffing")

        g_ok, g_bad, g_meta = P("ok.gguf"), P("bad.gguf"), P("meta.gguf")
        tmpl_ok = "{% set ns = namespace(x='') %}{% for m in messages %}{{ m['content'] }}{% endfor %}"
        _write_gguf(g_ok, [_gguf_kv("general.name", 8, _gguf_str("demo")),
                           _gguf_kv("tokenizer.chat_template", 8, _gguf_str(tmpl_ok)),
                           _gguf_kv("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + _gguf_str("a") + _gguf_str("{{b"))])
        r = audit_path(g_ok, {"artifacts": {"ok.gguf": sha256_file(g_ok)}})
        assert r.passed and not r.findings, r.findings
        print("[ok] benign GGUF (namespace-using chat template, token array) passes")

        tmpl_bad = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
        _write_gguf(g_bad, [_gguf_kv("tokenizer.chat_template", 8, _gguf_str(tmpl_bad))])
        r = audit_path(g_bad, {"artifacts": {"bad.gguf": sha256_file(g_bad)}})
        assert not r.passed and any(f.code == "GGUF_TEMPLATE_DANGEROUS" for f in r.findings)
        print("[ok] Jinja sandbox-escape chat template => rejected")

        _write_gguf(g_meta, [_gguf_kv("general.description", 8, _gguf_str("hi {{ secret }}"))])
        r = audit_path(g_meta, {"artifacts": {"meta.gguf": sha256_file(g_meta)}})
        assert any(f.code == "GGUF_TEMPLATE_IN_METADATA" for f in r.findings)
        print("[ok] templating directive in ordinary GGUF metadata flagged")

        trunc = P("trunc.gguf")
        with open(trunc, "wb") as f:
            f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 5))
        r = audit_path(trunc, {"artifacts": {"trunc.gguf": sha256_file(trunc)}})
        assert any(f.code == "GGUF_PARSE" for f in r.findings) and not r.passed
        print("[ok] truncated GGUF fails safely (no crash, no huge allocation)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--manifest")
    ap.add_argument("--allow-name", action="append", help="regex (full match) of permitted tensor names")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest or not a.path:
        selftest(); return 0
    manifest = json.load(open(a.manifest)) if a.manifest else None
    rep = audit_path(a.path, manifest, a.allow_name)
    print(json.dumps(rep.to_dict(), indent=2))
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
