"""Cross-Backend Release Exactness Receipt builder and verifier consuming `tensorfold verify` seals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
RECEIPT_DOMAIN = b"tensorfold-cross-backend-exactness-v1\n"
VERIFY_SEAL_DOMAIN = b"tensorfold-exactness-seal-v1"
ALLOWED_BACKENDS = ("metal", "cuda", "vulkan", "cpu")
ALLOWED_CHECK_NAMES = ("repeat_deterministic", "drafted_equals_plain", "resumed_equals_fresh", "concurrent_equals_solo")
ALLOWED_DIFF_KINDS = ("token_mismatch", "token_count_mismatch", "token_sha_mismatch", "content_mismatch", "logit_sha_mismatch", "empty_reply", "request_error", "missing_evidence")
_VERIFY_RECEIPT_KEYS = frozenset({"schema_version", "verdict", "url", "model", "prompt_sha256", "max_tokens", "concurrency", "checks_enabled", "checks_passed", "checks_failed", "total_token_diffs", "checks", "seal_sha256"})
_VERIFY_CHECK_KEYS = frozenset({"name", "enabled", "passed", "runs", "token_count", "token_diffs", "baseline_token_sha256", "candidate_token_sha256", "baseline_content_sha256", "candidate_content_sha256", "baseline_logit_sha256", "candidate_logit_sha256", "cached_tokens", "diff"})
_VERIFY_DIFF_KEYS = frozenset({"kind", "first_diff_index", "lane_index", "expected_token", "actual_token", "expected_len", "actual_len", "expected_sha256", "actual_sha256", "detail"})
_RELEASE_RECEIPT_KEYS = frozenset({"schema_version", "verdict", "model", "model_identity_sha256", "model_revision", "weights_sha256", "precision", "precision_identity_sha256", "prompt_suite", "prompt_sha256", "max_tokens", "sampling", "reference_backend", "thresholds", "total_token_diffs", "backends", "failures", "receipt_sha256"})
_RELEASE_BACKEND_KEYS = frozenset({"backend", "verify_seal_sha256", "verify_seal_valid", "verify_verdict", "checks_passed", "checks_enabled", "cold_token_sha256", "resumed_token_sha256", "cold_content_sha256", "resumed_content_sha256", "cold_logit_sha256", "resumed_logit_sha256", "cached_tokens", "token_count", "token_diffs", "max_logprob_abs_diff", "kl_divergence", "logprob_evidence_mode", "status"})
_PASS_EVIDENCE_MODES = frozenset({"topk_arrays", "logit_digest", "topk_and_logit_digest"})
_VALID_EVIDENCE_MODES = _PASS_EVIDENCE_MODES | frozenset({"mixed_incomplete", "missing"})
_PREC_SYN = {"bfloat16": "bf16", "float16": "fp16", "f16": "fp16", "float32": "fp32", "f32": "fp32", "f8": "fp8", "nvfp4": "fp4", "q8": "int8", "q4": "int4"}
_PREC_PUB = {"bf16": "BF16", "fp16": "FP16", "fp32": "FP32", "fp8": "FP8", "fp4": "FP4", "int8": "INT8", "int4": "INT4", "gguf": "GGUF", "safetensors": "Safetensors"}
_MAX_JSON_DEPTH, _MAX_JSON_BYTES = 128, 16 * 1024 * 1024
_MAX_ABS_FLOAT, _MAX_ABS_INT_FLOAT, _MAX_ABS_INT_TREE = 1e12, int(1e12), 1 << 128
_U32_MAX, _U64_MAX = (1 << 32) - 1, (1 << 64) - 1
_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_PUBLIC_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}\Z")
_MODEL_SEG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}\Z")
_PREC_RE = re.compile(r"^[A-Za-z0-9._+-]{1,32}\Z")
_TFQ_PREC_RE = re.compile(r"^tf[qp](?:[0-9._+-].*)?\Z")
_NON_ALNUM_SPLIT_RE = re.compile(r"([^A-Za-z0-9]+)")
_TFQ_EMBED_RE = re.compile(r"(?:[Tt][Ff][Qq][0-9]+|(?<=[0-9])[Tt][Ff][Pp][0-9]+|(?<=[a-z])T[Ff][Pp][0-9]+|[Tt][Ff][Pp](?:[02579]|1(?!6(?![0-9]))|3(?!2(?![0-9]))|6(?!4(?![0-9])))[0-9]*)")
_PREC_TFQ_EMBED_RE = re.compile(r"tf[qp][0-9]+")

def _expect(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)

def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")

def check_json_depth(text: str, max_depth: int = _MAX_JSON_DEPTH) -> None:
    """Iterative string-aware JSON nesting guard executed prior to json.loads()."""
    depth, in_str, esc = 0, False, False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
            _expect(depth <= max_depth, f"JSON nesting depth exceeds maximum of {max_depth}")
        elif ch in "}]":
            depth -= 1
            _expect(depth >= 0, "malformed JSON closing delimiter")

def _check_finite_tree(root: Any) -> None:
    """Iteratively verify every number is finite/bounded and reject cyclic or overly deep containers."""
    stack: list[tuple[Any, int, bool]] = [(root, 0, False)]
    active: set[int] = set()
    while stack:
        node, depth, exiting = stack.pop()
        if exiting:
            active.discard(id(node))
            continue
        if isinstance(node, float):
            _expect(math.isfinite(node) and abs(node) <= _MAX_ABS_FLOAT, "non-finite or oversized float in JSON")
        elif isinstance(node, int) and not isinstance(node, bool):
            _expect(abs(node) <= _MAX_ABS_INT_TREE, "oversized integer in JSON payload")
        elif isinstance(node, (dict, list)):
            _expect(depth < _MAX_JSON_DEPTH, f"JSON nesting depth exceeds maximum of {_MAX_JSON_DEPTH}")
            if isinstance(node, dict):
                _expect(all(isinstance(k, str) for k in node), "JSON object keys must be strings")
            nid = id(node)
            _expect(nid not in active, "cyclic container in payload")
            active.add(nid)
            stack.append((node, depth, True))
            stack.extend((c, depth + 1, False) for c in (node.values() if isinstance(node, dict) else node))
        elif node is not None and not isinstance(node, (bool, str)):
            _expect(False, "unsupported non-JSON value in payload")

def loads_json_strict(raw: str | bytes) -> Any:
    """Parse JSON with size limit, iterative string-aware depth guard, and strict numeric bounds."""
    raw_bytes = raw if isinstance(raw, bytes) else raw.encode("utf-8")
    _expect(len(raw_bytes) <= _MAX_JSON_BYTES, "JSON payload exceeds maximum allowed bytes")
    text = raw_bytes.decode("utf-8")
    check_json_depth(text, _MAX_JSON_DEPTH)
    parsed = json.loads(text, parse_constant=_reject_nonfinite)
    _check_finite_tree(parsed)
    return parsed

def _req_int(val: Any, field: str, lo: int = 0, hi: int = _U64_MAX) -> int:
    _expect(not isinstance(val, bool) and isinstance(val, int) and lo <= val <= hi, f"{field} must be int in [{lo}, {hi}]")
    return val

def _req_float(val: Any, field: str, lo: float | None = None) -> float:
    _expect(not isinstance(val, bool) and isinstance(val, (int, float)), f"{field} must be a finite number")
    if isinstance(val, int):
        _expect(abs(val) <= _MAX_ABS_INT_FLOAT, f"{field} is oversized integer (exceeds {_MAX_ABS_INT_FLOAT})")
    num = float(val)
    _expect(math.isfinite(num), f"{field} must be non-finite-free (got {val!r})")
    _expect(abs(num) <= _MAX_ABS_FLOAT, f"{field} is oversized (exceeds {_MAX_ABS_FLOAT:g})")
    if lo is not None:
        _expect(num >= lo, f"{field} must be >= {lo}")
    return num

def _req_hex64(val: Any, field: str) -> str:
    _expect(isinstance(val, str) and bool(_HEX64_RE.fullmatch(val)), f"{field} must be 64-char lowercase hex SHA-256")
    return val

def _req_public_id(val: Any, field: str) -> str:
    _expect(isinstance(val, str) and ".." not in val and bool(_PUBLIC_ID_RE.fullmatch(val)), f"{field} must be a public identifier")
    return val

def _req_model_id(val: Any, field: str) -> str:
    """Validate a served model alias or public `org/repo` ID while refusing filesystem paths and controls."""
    _expect(isinstance(val, str) and 1 <= len(val) <= 128 and ".." not in val, f"{field} must be a valid public model ID")
    _expect("\\" not in val and ":" not in val and "@" not in val, f"{field} must be a valid public model ID")
    parts = val.split("/")
    _expect(len(parts) in (1, 2) and all(bool(_MODEL_SEG_RE.fullmatch(p)) for p in parts), f"{field} must be a valid public model ID")
    return val

def canonical_precision_identity(raw: Any) -> str:
    """Preserve exact quantization/precision identity for matched-run verification before public naming."""
    _expect(isinstance(raw, str) and bool(raw.strip()) and bool(_PREC_RE.fullmatch(raw.strip())), f"invalid precision: {raw!r}")
    return _PREC_SYN.get(raw.strip().lower(), raw.strip().lower())

def normalize_public_model_name(raw: str) -> str:
    """Normalize TensorFold quantization variant tokens across all display delimiters to TFQ."""
    parts = _NON_ALNUM_SPLIT_RE.split(raw)
    for idx in range(0, len(parts), 2):
        tok = parts[idx]
        low = tok.lower()
        if low in ("tfq", "tfp") or (low.startswith(("tfq", "tfp")) and len(low) > 3 and low[3].isdigit()):
            parts[idx] = "TFQ"
        elif tok:
            parts[idx] = _TFQ_EMBED_RE.sub("TFQ", tok)
    return "".join(parts)

def normalize_precision(raw: Any) -> str:
    """Render public precision family label so every TensorFold quantization variant displays as TFQ."""
    ident = canonical_precision_identity(raw)
    if _TFQ_PREC_RE.fullmatch(ident):
        return "TFQ"
    if ident in _PREC_PUB:
        return _PREC_PUB[ident]
    parts = _NON_ALNUM_SPLIT_RE.split(ident)
    for idx in range(0, len(parts), 2):
        tok = parts[idx]
        if tok in ("tfq", "tfp") or (tok.startswith(("tfq", "tfp")) and len(tok) > 3 and tok[3].isdigit()):
            parts[idx] = "TFQ"
        elif tok:
            parts[idx] = _PREC_TFQ_EMBED_RE.sub("TFQ", tok)
    return "".join(parts).upper()

def compute_verify_seal_sha256(receipt: dict[str, Any]) -> str:
    """Recompute the exact `tensorfold-exactness-seal-v1` digest from zig/src/cli/verify_seal.zig."""
    h = hashlib.sha256()

    def hb(tag: str, data: bytes) -> None:
        tb = tag.encode("utf-8")
        h.update(struct.pack("<Q", len(tb)) + tb + struct.pack("<Q", len(data)) + data)
    def hu(tag: str, val: int) -> None:
        hb(tag, struct.pack("<Q", _req_int(val, tag, 0, _U64_MAX)))
    def hbool(tag: str, val: bool) -> None:
        hb(tag, b"\x01" if val else b"\x00")
    def hopt(tag: str, val: str | int | None, is_str: bool) -> None:
        hbool(tag, val is not None)
        if val is not None:
            hb(tag, str(val).encode("utf-8")) if is_str else hu(tag, int(val))

    hb("domain", VERIFY_SEAL_DOMAIN)
    hu("schema_version", receipt["schema_version"])
    for k in ("verdict", "url", "model", "prompt_sha256"):
        hb(k, receipt[k].encode("utf-8"))
    for k in ("max_tokens", "concurrency", "checks_enabled", "checks_passed", "checks_failed", "total_token_diffs"):
        hu(k, receipt[k])
    checks = receipt["checks"]
    hu("checks_len", len(checks))
    for c in checks:
        hb("check.name", c["name"].encode("utf-8"))
        hbool("check.enabled", c["enabled"])
        hbool("check.passed", c["passed"])
        for k in ("runs", "token_count", "token_diffs"):
            hu(f"check.{k}", c[k])
        for k in ("baseline_token_sha256", "candidate_token_sha256", "baseline_content_sha256", "candidate_content_sha256"):
            hb(f"check.{k}", c[k].encode("utf-8"))
        hopt("check.baseline_logit_sha256", c.get("baseline_logit_sha256"), True)
        hopt("check.candidate_logit_sha256", c.get("candidate_logit_sha256"), True)
        hopt("check.cached_tokens", c.get("cached_tokens"), False)
        diff = c.get("diff")
        hbool("check.has_diff", diff is not None)
        if diff is not None:
            hb("diff.kind", diff["kind"].encode("utf-8"))
            for k in ("first_diff_index", "lane_index", "expected_token", "actual_token"):
                hopt(f"diff.{k}", diff.get(k), False)
            hu("diff.expected_len", diff["expected_len"])
            hu("diff.actual_len", diff["actual_len"])
            for k in ("expected_sha256", "actual_sha256", "detail"):
                hb(f"diff.{k}", diff[k].encode("utf-8"))
    return h.hexdigest()

def _validate_verify_check(raw: Any) -> dict[str, Any]:
    _expect(isinstance(raw, dict) and not (set(raw) - _VERIFY_CHECK_KEYS), "invalid or unexpected fields in verify check")
    name = raw.get("name")
    _expect(isinstance(name, str) and name in ALLOWED_CHECK_NAMES, f"unknown verify check name: {name!r}")
    for k in ("enabled", "passed"):
        _expect(isinstance(raw.get(k), bool), f"verify check {name}.{k} must be bool")
    for k, hi in (("runs", _U32_MAX), ("token_count", _U64_MAX), ("token_diffs", _U64_MAX)):
        _req_int(raw.get(k), f"verify check {name}.{k}", 0, hi)
    for k in ("baseline_token_sha256", "candidate_token_sha256", "baseline_content_sha256", "candidate_content_sha256"):
        _expect(isinstance(raw.get(k), str), f"verify check {name}.{k} must be str")
    for k in ("baseline_logit_sha256", "candidate_logit_sha256"):
        if raw.get(k) is not None:
            _req_hex64(raw.get(k), f"verify check {name}.{k}")
    if raw.get("cached_tokens") is not None:
        _req_int(raw.get("cached_tokens"), f"verify check {name}.cached_tokens", 0, _U64_MAX)
    diff = raw.get("diff")
    if diff is not None:
        _expect(isinstance(diff, dict) and not (set(diff) - _VERIFY_DIFF_KEYS) and isinstance(diff.get("kind"), str) and diff.get("kind") in ALLOWED_DIFF_KINDS, f"invalid diff in {name}")
        for k, hi in (("expected_len", _U64_MAX), ("actual_len", _U64_MAX)):
            _req_int(diff.get(k), f"diff.{k}", 0, hi)
        for k, hi in (("first_diff_index", _U64_MAX), ("lane_index", _U32_MAX), ("expected_token", _U32_MAX), ("actual_token", _U32_MAX)):
            if diff.get(k) is not None:
                _req_int(diff.get(k), f"diff.{k}", 0, hi)
        for k in ("expected_sha256", "actual_sha256", "detail"):
            _expect(isinstance(diff.get(k), str), f"diff.{k} must be str")
    return raw

def _validate_verify_receipt(raw: Any) -> tuple[dict[str, Any], bool, str | None]:
    """Validate native `tensorfold verify` schema, u32/u64 domains, seal digest, and verdict arithmetic."""
    _expect(isinstance(raw, dict) and not (set(raw) - _VERIFY_RECEIPT_KEYS), "unexpected or invalid fields in verify_receipt")
    _expect(_req_int(raw.get("schema_version"), "verify_receipt.schema_version", 1, _U32_MAX) == 1, "unsupported verify schema")
    _expect(raw.get("verdict") in ("PASS", "FAIL") and isinstance(raw.get("url"), str), "invalid verify_receipt header")
    _req_model_id(raw.get("model"), "verify_receipt.model")
    _req_hex64(raw.get("prompt_sha256"), "verify_receipt.prompt_sha256")
    for k, lo, hi in (("max_tokens", 1, _U32_MAX), ("concurrency", 1, _U32_MAX), ("checks_enabled", 0, _U32_MAX), ("checks_passed", 0, _U32_MAX), ("checks_failed", 0, _U32_MAX), ("total_token_diffs", 0, _U64_MAX)):
        _req_int(raw.get(k), f"verify_receipt.{k}", lo, hi)
    checks = raw.get("checks")
    _expect(isinstance(checks, list) and bool(checks), "verify_receipt.checks must be a non-empty list")
    seen_names: set[str] = set()
    for c in checks:
        _validate_verify_check(c)
        _expect(c["name"] not in seen_names, f"duplicate verify check name: {c['name']}")
        seen_names.add(c["name"])
    claimed = _req_hex64(raw.get("seal_sha256"), "verify_receipt.seal_sha256")
    if claimed != compute_verify_seal_sha256(raw):
        return raw, False, "verify seal_sha256 mismatch"
    en = [c for c in checks if c["enabled"]]
    ok = sum(1 for c in en if c["passed"] and c["token_diffs"] == 0 and c.get("diff") is None)
    bad, diffs = len(en) - ok, sum(c["token_diffs"] for c in en)
    exp_v = "PASS" if en and bad == 0 and diffs == 0 else "FAIL"
    counts_ok = (len(en), ok, bad, diffs, exp_v) == (raw["checks_enabled"], raw["checks_passed"], raw["checks_failed"], raw["total_token_diffs"], raw["verdict"])
    return (raw, True, None) if counts_ok else (raw, False, "verify_receipt counts or verdict inconsistent with per-check results")

def _normalize_sampling(raw: Any) -> dict[str, int | float | bool | str]:
    _expect(isinstance(raw, dict) and bool(raw) and all(isinstance(k, str) and bool(k) for k in raw), "sampling must be a non-empty object with string keys")
    out: dict[str, int | float | bool | str] = {}
    for key in sorted(raw):
        val = raw[key]
        if isinstance(val, (bool, str)):
            out[key] = val
        elif isinstance(val, int):
            _expect(abs(val) <= _U64_MAX, f"sampling.{key} integer out of range")
            out[key] = val
        elif isinstance(val, float):
            out[key] = _req_float(val, f"sampling.{key}")
        else:
            _expect(False, f"unsupported sampling value type for {key}")
    return out

def _validate_topk_steps(steps: Any, field: str) -> list[dict[str, float]]:
    _expect(isinstance(steps, list) and bool(steps), f"{field} must be a non-empty list of token logprob maps")
    out: list[dict[str, float]] = []
    for idx, step in enumerate(steps):
        _expect(isinstance(step, dict) and bool(step), f"{field}[{idx}] must be a non-empty token logprob map")
        row: dict[str, float] = {}
        for tok, lp in step.items():
            _expect(isinstance(tok, str), f"{field}[{idx}] token key must be a string")
            row[tok] = _req_float(lp, f"{field}[{idx}].{tok}")
        out.append(row)
    return out

def compute_topk_parity(left_steps: list[dict[str, float]], right_steps: list[dict[str, float]]) -> tuple[float, float]:
    """Compute max |delta logprob| and mean forward KL divergence across matched top-k steps."""
    _expect(len(left_steps) == len(right_steps), "top-k logprob step counts must match")
    max_abs, kl_sum = 0.0, 0.0
    for left, right in zip(left_steps, right_steps):
        tokens = set(left) | set(right)
        floor = min(min(left.values()), min(right.values())) - 10.0
        lv, rv = {t: left.get(t, floor) for t in tokens}, {t: right.get(t, floor) for t in tokens}
        lm, rm = max(lv.values()), max(rv.values())
        le, re_ = {t: math.exp(v - lm) for t, v in lv.items()}, {t: math.exp(v - rm) for t, v in rv.items()}
        lz, rz = sum(le.values()), sum(re_.values())
        llz, rlz = lm + math.log(lz), rm + math.log(rz)
        step_kl = 0.0
        for t in tokens:
            max_abs = max(max_abs, abs(lv[t] - rv[t]))
            p_t = le[t] / lz
            if p_t > 0.0:
                step_kl += p_t * ((lv[t] - llz) - (rv[t] - rlz))
        kl_sum += max(0.0, step_kl)
    return _req_float(max_abs, "max_logprob_abs_diff", 0.0), _req_float(kl_sum / len(left_steps), "kl_divergence", 0.0)

def compute_receipt_sha256(body_without_digest: dict[str, Any]) -> str:
    """Compute canonical domain-separated SHA-256 over sorted-key JSON with allow_nan=False."""
    raw = json.dumps(body_without_digest, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(RECEIPT_DOMAIN + raw).hexdigest()

def serialize_receipt_json(receipt: dict[str, Any]) -> str:
    """Serialize a release exactness receipt as canonical indented JSON with allow_nan=False."""
    return json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False, ensure_ascii=True) + "\n"

def _parse_entry(raw: Any, seen: set[str], base_dir: Path | None) -> dict[str, Any]:
    _expect(isinstance(raw, dict), "each backend entry must be an object")
    raw_b = raw.get("backend")
    _expect(isinstance(raw_b, str), f"unsupported backend: {raw_b!r}")
    backend = raw_b.strip().lower()
    _expect(backend in ALLOWED_BACKENDS and backend not in seen, f"unsupported or duplicate backend: {backend!r}")
    seen.add(backend)
    revision, weights = _req_public_id(raw.get("model_revision"), "model_revision"), _req_hex64(raw.get("weights_sha256"), "weights_sha256")
    prec_id, prompt_suite, sampling = canonical_precision_identity(raw.get("precision")), _req_public_id(raw.get("prompt_suite"), "prompt_suite"), _normalize_sampling(raw.get("sampling"))
    if raw.get("verify_receipt") is not None:
        vr_raw = raw["verify_receipt"]
    else:
        p_raw = raw.get("verify_receipt_path")
        _expect(isinstance(p_raw, str) and bool(p_raw.strip()), "entry needs verify_receipt or verify_receipt_path")
        p = Path(p_raw)
        vr_raw = loads_json_strict((p if p.is_absolute() or base_dir is None else base_dir / p).read_bytes())
    vr, seal_valid, seal_err = _validate_verify_receipt(vr_raw)
    resumed = next((c for c in vr["checks"] if c["name"] == "resumed_equals_fresh"), None)
    _expect(resumed is not None, f"backend {backend}: verify_receipt missing resumed_equals_fresh check")
    cold_tk = _validate_topk_steps(raw["cold_top_k_logprobs"], f"{backend}.cold_top_k_logprobs") if "cold_top_k_logprobs" in raw else None
    res_tk = _validate_topk_steps(raw["resumed_top_k_logprobs"], f"{backend}.resumed_top_k_logprobs") if "resumed_top_k_logprobs" in raw else None
    lp_diff, kl_div = None, None
    if cold_tk is not None or res_tk is not None:
        _expect(cold_tk is not None and res_tk is not None, f"{backend}: provide both cold and resumed top-k logprobs")
        _expect(len(cold_tk) == resumed["token_count"] and len(res_tk) == resumed["token_count"], f"{backend}: top-k length must match token_count")
        lp_diff, kl_div = compute_topk_parity(cold_tk, res_tk)
    elif raw.get("logprob_parity") is not None:
        lp_obj = raw["logprob_parity"]
        _expect(isinstance(lp_obj, dict), f"{backend}.logprob_parity must be an object")
        lp_diff, kl_div = _req_float(lp_obj.get("max_abs_diff"), f"{backend}.max_abs_diff", 0.0), _req_float(lp_obj.get("kl_divergence"), f"{backend}.kl_divergence", 0.0)
    return {"backend": backend, "model": vr["model"], "model_revision": revision, "weights_sha256": weights, "precision_identity": prec_id, "precision": normalize_precision(prec_id), "prompt_suite": prompt_suite, "prompt_sha256": vr["prompt_sha256"], "max_tokens": vr["max_tokens"], "sampling": sampling, "verify_receipt": vr, "seal_valid": seal_valid, "seal_error": seal_err, "resumed_check": resumed, "cold_topk": cold_tk, "resumed_topk": res_tk, "max_logprob_abs_diff": lp_diff, "kl_divergence": kl_div}

def _check_resumed_evidence(b: str, rc: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    if not rc["enabled"] or rc["runs"] < 2 or rc["token_count"] <= 0:
        errs.append(f"{b}: resumed_equals_fresh must be enabled with positive runs and token_count")
    if not rc["passed"] or rc["token_diffs"] != 0 or rc.get("diff") is not None:
        errs.append(f"{b}: resumed_equals_fresh failed or recorded token diffs")
    ct = rc.get("cached_tokens")
    if ct is None or ct <= 0:
        errs.append(f"{b}: resumed_equals_fresh observed no cached prefix hit (cached_tokens={ct})")
    if not all(_HEX64_RE.fullmatch(rc[k]) for k in ("baseline_token_sha256", "candidate_token_sha256", "baseline_content_sha256", "candidate_content_sha256")):
        errs.append(f"{b}: resumed_equals_fresh missing valid 64-hex token/content digests")
    if rc["baseline_token_sha256"] != rc["candidate_token_sha256"] or rc["baseline_content_sha256"] != rc["candidate_content_sha256"]:
        errs.append(f"{b}: resumed_equals_fresh cold vs cached-prefix token/content divergence")
    return errs

def build_release_receipt(
    entries: list[dict[str, Any]], *, reference_backend: str | None = None,
    max_logprob_diff: float = 0.0, max_kl: float = 0.0, base_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a canonical Cross-Backend Release Exactness Receipt from matched backend verify seals."""
    _expect(isinstance(entries, list) and len(entries) >= 2, "cross-backend receipt requires at least 2 backends")
    max_lp, max_kl_tol = _req_float(max_logprob_diff, "max_logprob_diff", 0.0), _req_float(max_kl, "max_kl", 0.0)
    seen: set[str] = set()
    parsed = sorted((_parse_entry(raw, seen, base_dir) for raw in entries), key=lambda e: ALLOWED_BACKENDS.index(e["backend"]))
    if reference_backend is not None:
        _expect(isinstance(reference_backend, str), "reference_backend must be a string")
    ref = parsed[0] if reference_backend is None else next((e for e in parsed if e["backend"] == reference_backend.strip().lower()), None)
    _expect(ref is not None, f"reference_backend {reference_backend!r} not present in entries")
    for e in parsed:
        for f in ("model", "model_revision", "weights_sha256", "precision_identity", "prompt_suite", "prompt_sha256", "max_tokens", "sampling"):
            _expect(e[f] == ref[f], f"{f} mismatch between {ref['backend']} and {e['backend']}")

    all_tk = all(e["cold_topk"] is not None and e["resumed_topk"] is not None for e in parsed)
    any_tk = any(e["cold_topk"] is not None or e["resumed_topk"] is not None for e in parsed)
    all_lseal = all(e["resumed_check"].get("baseline_logit_sha256") and e["resumed_check"].get("candidate_logit_sha256") for e in parsed)
    ref_rc = ref["resumed_check"]
    ref_cold, ref_res, ref_content, ref_logit = ref_rc["baseline_token_sha256"], ref_rc["candidate_token_sha256"], ref_rc["baseline_content_sha256"], ref_rc.get("baseline_logit_sha256")
    failures, rows, total_diffs = [], [], 0
    for e in parsed:
        b, vr, rc = e["backend"], e["verify_receipt"], e["resumed_check"]
        bf = _check_resumed_evidence(b, rc)
        if not e["seal_valid"]:
            bf.append(f"{b}: {e['seal_error']}")
        if vr["verdict"] != "PASS" or any(c["enabled"] and (not c["passed"] or c["token_diffs"] != 0) for c in vr["checks"]):
            bf.append(f"{b}: verify_receipt verdict is {vr['verdict']}")
        if rc["baseline_token_sha256"] != ref_cold or rc["candidate_token_sha256"] != ref_res:
            bf.append(f"{b}: cross-backend cold/resumed token_sha256 mismatch vs {ref['backend']}")
        if rc["baseline_content_sha256"] != ref_content or rc["candidate_content_sha256"] != ref_content:
            bf.append(f"{b}: cross-backend content_sha256 mismatch vs {ref['backend']}")
        b_cl, b_rl = rc.get("baseline_logit_sha256"), rc.get("candidate_logit_sha256")
        if (ref_logit or b_cl or b_rl) and (b_cl != ref_logit or b_rl != ref_logit):
            bf.append(f"{b}: logit_sha256 mismatch vs {ref['backend']}")
        lp_diff, kl_div = e["max_logprob_abs_diff"], e["kl_divergence"]
        if any_tk and not all_tk:
            bf.append(f"{b}: mixed top-k logprob evidence; all backends must provide matched top-k arrays")
            ev_mode = "mixed_incomplete"
        elif all_tk:
            if b != ref["backend"]:
                if len(ref["cold_topk"]) != len(e["cold_topk"]) or len(ref["resumed_topk"]) != len(e["resumed_topk"]):
                    bf.append(f"{b}: cross-backend top-k step count mismatch vs {ref['backend']}")
                else:
                    c_lp, c_kl = compute_topk_parity(ref["cold_topk"], e["cold_topk"])
                    r_lp, r_kl = compute_topk_parity(ref["resumed_topk"], e["resumed_topk"])
                    lp_diff, kl_div = max(lp_diff or 0.0, c_lp, r_lp), max(kl_div or 0.0, c_kl, r_kl)
            ev_mode = "topk_and_logit_digest" if all_lseal else "topk_arrays"
        elif all_lseal:
            if lp_diff is None and b_cl == ref_logit and b_rl == ref_logit:
                lp_diff, kl_div = 0.0, 0.0
            ev_mode = "logit_digest"
        else:
            bf.append(f"{b}: missing comparable cross-backend logprob/KL evidence")
            ev_mode = "missing"
        if (lp_diff is not None and lp_diff > max_lp) or (kl_div is not None and kl_div > max_kl_tol):
            bf.append(f"{b}: logprob/KL parity ({lp_diff}, {kl_div}) exceeds limits ({max_lp}, {max_kl_tol})")
        diffs = vr["total_token_diffs"] + (1 if rc["baseline_token_sha256"] != ref_cold else 0)
        total_diffs += diffs
        failures.extend(bf)
        rows.append({"backend": b, "verify_seal_sha256": vr["seal_sha256"], "verify_seal_valid": e["seal_valid"], "verify_verdict": vr["verdict"], "checks_passed": vr["checks_passed"], "checks_enabled": vr["checks_enabled"], "cold_token_sha256": rc["baseline_token_sha256"], "resumed_token_sha256": rc["candidate_token_sha256"], "cold_content_sha256": rc["baseline_content_sha256"], "resumed_content_sha256": rc["candidate_content_sha256"], "cold_logit_sha256": b_cl, "resumed_logit_sha256": b_rl, "cached_tokens": rc.get("cached_tokens"), "token_count": rc["token_count"], "token_diffs": diffs, "max_logprob_abs_diff": lp_diff, "kl_divergence": kl_div, "logprob_evidence_mode": ev_mode, "status": "PASS" if not bf else "FAIL"})
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "verdict": "PASS" if not failures and total_diffs == 0 else "FAIL",
        "model": normalize_public_model_name(ref["model"]),
        "model_identity_sha256": hashlib.sha256(ref["model"].encode("utf-8")).hexdigest(),
        "model_revision": ref["model_revision"], "weights_sha256": ref["weights_sha256"], "precision": ref["precision"],
        "precision_identity_sha256": hashlib.sha256(ref["precision_identity"].encode("utf-8")).hexdigest(),
        "prompt_suite": ref["prompt_suite"], "prompt_sha256": ref["prompt_sha256"], "max_tokens": ref["max_tokens"],
        "sampling": ref["sampling"], "reference_backend": ref["backend"],
        "thresholds": {"max_logprob_diff": max_lp, "max_kl": max_kl_tol, "max_token_diffs": 0},
        "total_token_diffs": total_diffs, "backends": rows, "failures": failures,
    }
    return {**body, "receipt_sha256": compute_receipt_sha256(body)}

def _validate_release_structure(data: dict[str, Any]) -> None:
    _expect(set(data) == _RELEASE_RECEIPT_KEYS, "release receipt missing or unexpected top-level fields")
    _expect(_req_int(data["schema_version"], "schema_version", 1, _U32_MAX) == SCHEMA_VERSION, "unsupported schema")
    _expect(_req_model_id(data["model"], "model") == normalize_public_model_name(data["model"]), "model must use public TFQ naming")
    _req_public_id(data["model_revision"], "model_revision")
    _req_public_id(data["prompt_suite"], "prompt_suite")
    for k in ("model_identity_sha256", "weights_sha256", "precision_identity_sha256", "prompt_sha256"):
        _req_hex64(data[k], k)
    _expect(data["precision"] == normalize_precision(data["precision"]), "precision must use public TFQ naming")
    _req_int(data["max_tokens"], "max_tokens", 1, _U32_MAX)
    _normalize_sampling(data["sampling"])
    _expect(isinstance(data["reference_backend"], str) and data["reference_backend"] in ALLOWED_BACKENDS, "invalid reference_backend")
    thr = data["thresholds"]
    _expect(isinstance(thr, dict) and set(thr) == {"max_logprob_diff", "max_kl", "max_token_diffs"}, "invalid thresholds")
    max_lp, max_kl = _req_float(thr["max_logprob_diff"], "thresholds.max_logprob_diff", 0.0), _req_float(thr["max_kl"], "thresholds.max_kl", 0.0)
    _expect(_req_int(thr["max_token_diffs"], "thresholds.max_token_diffs", 0, 0) == 0, "max_token_diffs must be 0")
    total_diffs, verdict, failures, rows = _req_int(data["total_token_diffs"], "total_token_diffs", 0, _U64_MAX), data["verdict"], data["failures"], data["backends"]
    _expect(isinstance(verdict, str) and verdict in ("PASS", "FAIL") and isinstance(failures, list) and all(isinstance(f, str) for f in failures), "malformed verdict")
    _expect(isinstance(rows, list) and len(rows) >= 2, "release receipt requires at least 2 backend rows")
    seen, sum_diffs = set(), 0
    for r in rows:
        _expect(isinstance(r, dict) and set(r) == _RELEASE_BACKEND_KEYS, "malformed backend row")
        b = r["backend"]
        _expect(isinstance(b, str) and b in ALLOWED_BACKENDS and b not in seen, f"invalid or duplicate backend row: {b!r}")
        seen.add(b)
        _req_hex64(r["verify_seal_sha256"], f"{b}.verify_seal_sha256")
        _expect(isinstance(r["verify_seal_valid"], bool) and isinstance(r["verify_verdict"], str) and r["verify_verdict"] in ("PASS", "FAIL") and isinstance(r["status"], str) and r["status"] in ("PASS", "FAIL"), f"{b}: bad flags")
        en = _req_int(r["checks_enabled"], f"{b}.checks_enabled", 0, _U32_MAX)
        _req_int(r["checks_passed"], f"{b}.checks_passed", 0, en)
        _req_int(r["token_count"], f"{b}.token_count", 0, _U64_MAX)
        sum_diffs += _req_int(r["token_diffs"], f"{b}.token_diffs", 0, _U64_MAX)
        if r["cached_tokens"] is not None:
            _req_int(r["cached_tokens"], f"{b}.cached_tokens", 0, _U64_MAX)
        for k in ("cold_token_sha256", "resumed_token_sha256", "cold_content_sha256", "resumed_content_sha256"):
            _expect(isinstance(r[k], str) and (r[k] == "" or bool(_HEX64_RE.fullmatch(r[k]))), f"{b}.{k} must be empty or 64-hex")
        for k in ("cold_logit_sha256", "resumed_logit_sha256"):
            if r[k] is not None:
                _req_hex64(r[k], f"{b}.{k}")
        _expect(isinstance(r["logprob_evidence_mode"], str) and r["logprob_evidence_mode"] in _VALID_EVIDENCE_MODES, f"{b}: invalid logprob_evidence_mode")
        for k in ("max_logprob_abs_diff", "kl_divergence"):
            if r[k] is not None:
                _req_float(r[k], f"{b}.{k}", 0.0)
    _expect(data["reference_backend"] in seen and sum_diffs == total_diffs and len({r["logprob_evidence_mode"] for r in rows}) == 1, "reference backend, token_diffs sum, or evidence mode invalid")
    ref_row = next(r for r in rows if r["backend"] == data["reference_backend"])
    all_pass = all(r["status"] == "PASS" for r in rows)
    _expect((all_pass and total_diffs == 0 and not failures) if verdict == "PASS" else (bool(failures) and not all_pass), "verdict disagrees with rows")
    ref_logit = ref_row["cold_logit_sha256"]
    all_lseal = all(x["cold_logit_sha256"] is not None and x["resumed_logit_sha256"] is not None for x in rows)
    for r in rows:
        if r["status"] != "PASS":
            continue
        _expect(r["verify_seal_valid"] and r["verify_verdict"] == "PASS" and r["checks_enabled"] >= 1 and r["checks_passed"] == r["checks_enabled"], "PASS row requires valid verify seal")
        _expect(r["token_count"] > 0 and r["token_diffs"] == 0 and r["cached_tokens"] is not None and r["cached_tokens"] > 0, "PASS row requires positive cached resume")
        for k in ("cold_token_sha256", "resumed_token_sha256", "cold_content_sha256", "resumed_content_sha256"):
            _req_hex64(r[k], k)
        _expect(r["cold_token_sha256"] == r["resumed_token_sha256"] == ref_row["cold_token_sha256"] == ref_row["resumed_token_sha256"], "PASS row token_sha256 mismatch")
        _expect(r["cold_content_sha256"] == r["resumed_content_sha256"] == ref_row["cold_content_sha256"], "PASS row content_sha256 mismatch")
        mode, c_l, r_l = r["logprob_evidence_mode"], r["cold_logit_sha256"], r["resumed_logit_sha256"]
        _expect(mode in _PASS_EVIDENCE_MODES, "PASS row requires comparable logprob evidence")
        if mode in ("logit_digest", "topk_and_logit_digest"):
            _expect(all_lseal and c_l is not None and r_l is not None and c_l == r_l == ref_logit, "PASS row logit_sha256 mismatch")
        else:
            _expect(not all_lseal and ((ref_logit is None and c_l is None and r_l is None) or (c_l == ref_logit and r_l == ref_logit)), "PASS row contradictory logit_sha256")
        _expect(r["max_logprob_abs_diff"] is not None and r["max_logprob_abs_diff"] <= max_lp and r["kl_divergence"] is not None and r["kl_divergence"] <= max_kl, "PASS row exceeds parity limits")

def verify_release_receipt(payload: str | bytes | dict[str, Any]) -> dict[str, Any]:
    """Verify a Cross-Backend Release Exactness Receipt's full schema, arithmetic, and SHA-256 digest."""
    try:
        data = loads_json_strict(payload) if isinstance(payload, (str, bytes)) else payload
        _check_finite_tree(data)
        _expect(isinstance(data, dict), "receipt root must be an object")
        claimed = _req_hex64(data.get("receipt_sha256"), "receipt_sha256")
        expected = compute_receipt_sha256({k: v for k, v in data.items() if k != "receipt_sha256"})
        _expect(claimed == expected, "receipt_sha256 mismatch")
        _validate_release_structure(data)
    except (ValueError, UnicodeDecodeError) as exc:
        verdict = str(data.get("verdict", "FAIL")) if isinstance(locals().get("data"), dict) else "FAIL"
        return {"valid": False, "verdict": verdict, "detail": str(exc)}
    return {"valid": True, "verdict": data["verdict"], "receipt_sha256": expected, "detail": "ok"}

def render_markdown(receipt: dict[str, Any]) -> str:
    """Render a publishable Cross-Backend Release Exactness Receipt Markdown table (TFQ-only, no host paths)."""
    sampling_str = ", ".join(f"`{k}={v}`" for k, v in sorted(receipt["sampling"].items()))
    lines = [
        "# TensorFold Cross-Backend Release Exactness Receipt", "", f"- **Verdict**: `{receipt['verdict']}`",
        f"- **Model**: `{normalize_public_model_name(receipt['model'])}` (`{receipt['model_revision']}`)",
        f"- **Precision**: `{normalize_precision(receipt['precision'])}`", f"- **Weights SHA-256**: `{receipt['weights_sha256']}`",
        f"- **Prompt Suite**: `{receipt['prompt_suite']}` (`{receipt['prompt_sha256'][:16]}`, max tokens `{receipt['max_tokens']}`)",
        f"- **Sampling**: {sampling_str}", f"- **Reference Backend**: `{receipt['reference_backend']}`",
        f"- **Total Token Diffs**: `{receipt['total_token_diffs']}`", f"- **Receipt SHA-256**: `{receipt['receipt_sha256']}`", "",
        "| Backend | Seal | Cached Tok | Cold Prefill SHA-256 | Cached Resume SHA-256 | Token Diffs | Logprob / KL | Status |",
        "| --- | --- | ---: | --- | --- | ---: | --- | --- |",
    ]
    for row in receipt["backends"]:
        lp, kl = row["max_logprob_abs_diff"], row["kl_divergence"]
        parity = f"d={lp:.2e} / KL={kl:.2e}" if lp is not None and kl is not None else "n/a"
        lines.append(f"| `{row['backend']}` | {'VALID' if row['verify_seal_valid'] else 'INVALID'} | {row['cached_tokens'] or 0} | `{row['cold_token_sha256'][:16]}` | `{row['resumed_token_sha256'][:16]}` | {row['token_diffs']} | {parity} | **{row['status']}** |")
    if receipt["failures"]:
        lines.extend(["", "## Failures", "", *(f"- {item}" for item in receipt["failures"])])
    return "\n".join(lines) + "\n"

def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a same-directory temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building and verifying Cross-Backend Release Exactness Receipts."""
    parser = argparse.ArgumentParser(prog="exactness_receipt.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Build a cross-backend release exactness receipt from a manifest")
    for flag, kw in (("--input", {"type": Path, "required": True}), ("--out-json", {"type": Path, "required": True}), ("--out-md", {"type": Path, "default": None}), ("--reference-backend", {"default": None}), ("--max-logprob-diff", {"type": float, "default": 0.0}), ("--max-kl", {"type": float, "default": 0.0})):
        b.add_argument(flag, **kw)
    sub.add_parser("verify", help="Verify a cross-backend release exactness receipt JSON").add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "build":
            manifest = loads_json_strict(args.input.read_bytes())
            _expect(isinstance(manifest, dict) and isinstance(manifest.get("entries"), list), "manifest needs an entries list")
            receipt = build_release_receipt(manifest["entries"], reference_backend=args.reference_backend, max_logprob_diff=args.max_logprob_diff, max_kl=args.max_kl, base_dir=args.input.parent)
            write_text_atomic(args.out_json, serialize_receipt_json(receipt))
            if args.out_md is not None:
                write_text_atomic(args.out_md, render_markdown(receipt))
            return 0 if receipt["verdict"] == "PASS" else 1
        res = verify_release_receipt(args.receipt.read_bytes())
        return 0 if res["valid"] and res["verdict"] == "PASS" else 1
    except (OSError, ValueError) as exc:
        print(f"exactness_receipt: {exc}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    sys.exit(main())
