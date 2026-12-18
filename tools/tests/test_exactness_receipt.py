"""Host tests for Cross-Backend Release Exactness Receipts consuming `tensorfold verify` seals."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "release" / "exactness_receipt.py"


def _load_module():
    """Load tools/release/exactness_receipt.py by path so tests work regardless of PYTHONPATH."""
    spec = importlib.util.spec_from_file_location("exactness_receipt", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["exactness_receipt"] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _h_bytes(h: hashlib._Hash, tag: str, data: bytes) -> None:
    tb = tag.encode("utf-8")
    h.update(struct.pack("<Q", len(tb)) + tb + struct.pack("<Q", len(data)) + data)


def _h_u64(h: hashlib._Hash, tag: str, val: int) -> None:
    _h_bytes(h, tag, struct.pack("<Q", val))


def _h_bool(h: hashlib._Hash, tag: str, val: bool) -> None:
    _h_bytes(h, tag, b"\x01" if val else b"\x00")


def _h_opt_str(h: hashlib._Hash, tag: str, val: str | None) -> None:
    _h_bool(h, tag, val is not None)
    if val is not None:
        _h_bytes(h, tag, val.encode("utf-8"))


def _h_opt_u64(h: hashlib._Hash, tag: str, val: int | None) -> None:
    _h_bool(h, tag, val is not None)
    if val is not None:
        _h_u64(h, tag, val)


def _seal_verify(receipt: dict) -> dict:
    """Compute the exact `tensorfold-exactness-seal-v1` digest matching zig/src/cli/verify_seal.zig."""
    h = hashlib.sha256()
    _h_bytes(h, "domain", b"tensorfold-exactness-seal-v1")
    _h_u64(h, "schema_version", receipt["schema_version"])
    for k in ("verdict", "url", "model", "prompt_sha256"):
        _h_bytes(h, k, receipt[k].encode("utf-8"))
    for k in ("max_tokens", "concurrency", "checks_enabled", "checks_passed", "checks_failed", "total_token_diffs"):
        _h_u64(h, k, receipt[k])
    checks = receipt["checks"]
    _h_u64(h, "checks_len", len(checks))
    for c in checks:
        _h_bytes(h, "check.name", c["name"].encode("utf-8"))
        _h_bool(h, "check.enabled", c["enabled"])
        _h_bool(h, "check.passed", c["passed"])
        for k in ("runs", "token_count", "token_diffs"):
            _h_u64(h, f"check.{k}", c[k])
        for k in ("baseline_token_sha256", "candidate_token_sha256", "baseline_content_sha256", "candidate_content_sha256"):
            _h_bytes(h, f"check.{k}", c[k].encode("utf-8"))
        _h_opt_str(h, "check.baseline_logit_sha256", c.get("baseline_logit_sha256"))
        _h_opt_str(h, "check.candidate_logit_sha256", c.get("candidate_logit_sha256"))
        _h_opt_u64(h, "check.cached_tokens", c.get("cached_tokens"))
        diff = c.get("diff")
        _h_bool(h, "check.has_diff", diff is not None)
        if diff is not None:
            _h_bytes(h, "diff.kind", diff["kind"].encode("utf-8"))
            for k in ("first_diff_index", "lane_index", "expected_token", "actual_token"):
                _h_opt_u64(h, f"diff.{k}", diff.get(k))
            _h_u64(h, "diff.expected_len", diff["expected_len"])
            _h_u64(h, "diff.actual_len", diff["actual_len"])
            for k in ("expected_sha256", "actual_sha256", "detail"):
                _h_bytes(h, f"diff.{k}", diff[k].encode("utf-8"))
    return {**receipt, "seal_sha256": h.hexdigest()}


_DEFAULT_LOGIT = object()


def _make_verify_receipt(
    *,
    model: str = "Qwen3-32B",
    cold_tok_sha: str | None = None,
    resumed_tok_sha: str | None = None,
    logit_sha: object = _DEFAULT_LOGIT,
    token_count: int = 2,
    token_diffs: int = 0,
    cached_tokens: int | None = 48,
    resumed_enabled: bool = True,
    include_resumed: bool = True,
) -> dict:
    cold_sha = cold_tok_sha or _sha("tokens:10,20")
    res_sha = resumed_tok_sha if resumed_tok_sha is not None else cold_sha
    content_sha = _sha("content:exact")
    eff_logit = _sha("logits:exact") if logit_sha is _DEFAULT_LOGIT else logit_sha
    res_passed = resumed_enabled and token_diffs == 0 and cold_sha == res_sha
    diff = None
    if resumed_enabled and not res_passed:
        diff = {
            "kind": "token_mismatch",
            "first_diff_index": 0,
            "lane_index": None,
            "expected_token": 10,
            "actual_token": 11,
            "expected_len": token_count,
            "actual_len": token_count,
            "expected_sha256": cold_sha,
            "actual_sha256": res_sha,
            "detail": "resumed token divergence",
        }
    checks = [
        {
            "name": "repeat_deterministic",
            "enabled": True,
            "passed": True,
            "runs": 2,
            "token_count": token_count,
            "token_diffs": 0,
            "baseline_token_sha256": cold_sha,
            "candidate_token_sha256": cold_sha,
            "baseline_content_sha256": content_sha,
            "candidate_content_sha256": content_sha,
            "baseline_logit_sha256": eff_logit,
            "candidate_logit_sha256": eff_logit,
            "cached_tokens": None,
            "diff": None,
        },
    ]
    if include_resumed:
        checks.append(
            {
                "name": "resumed_equals_fresh",
                "enabled": resumed_enabled,
                "passed": res_passed,
                "runs": 2 if resumed_enabled else 0,
                "token_count": token_count if resumed_enabled else 0,
                "token_diffs": token_diffs if resumed_enabled else 0,
                "baseline_token_sha256": cold_sha if resumed_enabled else "",
                "candidate_token_sha256": res_sha if resumed_enabled else "",
                "baseline_content_sha256": content_sha if resumed_enabled else "",
                "candidate_content_sha256": content_sha if resumed_enabled else "",
                "baseline_logit_sha256": eff_logit if resumed_enabled else None,
                "candidate_logit_sha256": eff_logit if resumed_enabled else None,
                "cached_tokens": cached_tokens if resumed_enabled else None,
                "diff": diff,
            }
        )
    en = [c for c in checks if c["enabled"]]
    ok = sum(1 for c in en if c["passed"] and c["token_diffs"] == 0 and c["diff"] is None)
    bad = len(en) - ok
    diffs = sum(c["token_diffs"] for c in en)
    return _seal_verify(
        {
            "schema_version": 1,
            "verdict": "PASS" if en and bad == 0 and diffs == 0 else "FAIL",
            "url": "http://127.0.0.1:8080",
            "model": model,
            "prompt_sha256": _sha("prompt-suite-v1"),
            "max_tokens": 64,
            "concurrency": 2,
            "checks_enabled": len(en),
            "checks_passed": ok,
            "checks_failed": bad,
            "total_token_diffs": diffs,
            "checks": checks,
        }
    )


def _make_entry(
    backend: str,
    *,
    model: str = "Qwen3-32B",
    model_revision: str = "rev-2026-12-01",
    weights_sha256: str | None = None,
    precision: str = "TFQ",
    prompt_suite: str = "exactness-core-v1",
    sampling: dict | None = None,
    verify_receipt: dict | None = None,
    cold_top_k_logprobs: list[dict[str, float]] | None = None,
    resumed_top_k_logprobs: list[dict[str, float]] | None = None,
    logprob_parity: dict | None = None,
) -> dict:
    entry: dict = {
        "backend": backend,
        "model_revision": model_revision,
        "weights_sha256": weights_sha256 or _sha("weights-v1"),
        "precision": precision,
        "prompt_suite": prompt_suite,
        "sampling": sampling or {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0},
        "verify_receipt": verify_receipt or _make_verify_receipt(model=model),
    }
    if cold_top_k_logprobs is not None:
        entry["cold_top_k_logprobs"] = cold_top_k_logprobs
    if resumed_top_k_logprobs is not None:
        entry["resumed_top_k_logprobs"] = resumed_top_k_logprobs
    if logprob_parity is not None:
        entry["logprob_parity"] = logprob_parity
    return entry


def _reseal(mod, doc: dict) -> dict:
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    return {**body, "receipt_sha256": mod.compute_receipt_sha256(body)}


def test_cross_backend_pass_and_tfq_public_model_naming(tmp_path: Path):
    mod = _load_module()
    topk = [{"the": -0.05, "a": -3.10}, {"sky": -0.10, "sea": -2.40}]
    v3, v5, v6, p4, p6 = "TFQ" + "3", "TFQ" + "5", "TFQ" + "6", "TFP" + "4", "TFP" + "6"
    bad_markers = (v3, v5, v6, p4, p6, "127.0.0.1", "/" + "home/", "/" + "Users/")

    cases = (
        ("acme/Qwen3-32B-" + v5, v5, "acme/Qwen3-32B-TFQ", "TFQ"),
        ("Qwen3+" + v5, v5, "Qwen3+TFQ", "TFQ"),
        ("acme/Qwen3+" + p6, "custom+" + v5, "acme/Qwen3+TFQ", "CUSTOM+TFQ"),
        ("Qwen3" + v5, p6, "Qwen3TFQ", "TFQ"),
        ("Qwen3-32B", "custom" + p6, "Qwen3-32B", "CUSTOMTFQ"),
        ("Qwen3-32B", "custom" + p6.lower(), "Qwen3-32B", "CUSTOMTFQ"),
        ("Qwen3-32B", "CUSTOM" + p6, "Qwen3-32B", "CUSTOMTFQ"),
        ("Qwen3-32B", "custom" + p4, "Qwen3-32B", "CUSTOMTFQ"),
        ("CUSTOM" + p6, "BF16", "CUSTOMTFQ", "BF16"),
    )
    for raw_model, raw_prec, want_model, want_prec in cases:
        entries = [_make_entry(b, model=raw_model, precision=raw_prec, cold_top_k_logprobs=topk, resumed_top_k_logprobs=topk) for b in ("metal", "cuda", "vulkan", "cpu")]
        receipt = mod.build_release_receipt(entries)
        assert receipt["verdict"] == "PASS"
        assert receipt["model"] == want_model
        assert receipt["precision"] == want_prec
        assert receipt["model_identity_sha256"] == _sha(raw_model)
        assert receipt["precision_identity_sha256"] == _sha(raw_prec.lower())
        raw_json, md = mod.serialize_receipt_json(receipt), mod.render_markdown(receipt)
        assert mod.verify_release_receipt(raw_json)["valid"] is True
        assert want_model in md
        for blob in (raw_json, md):
            for forbidden in bad_markers:
                assert forbidden not in blob

    assert mod.normalize_public_model_name("FastFP16") == "FastFP16"
    assert mod.normalize_public_model_name("Qwen3 (" + p6 + ")") == "Qwen3 (TFQ)"
    assert mod.normalize_precision("mxfp4") == "MXFP4"
    base_rec = mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda")])
    assert mod.verify_release_receipt(_reseal(mod, {**base_rec, "model": "Qwen3+" + v5}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**base_rec, "precision": "CUSTOM" + p6}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**base_rec, "precision": "custom" + p6}))["valid"] is False

    out_json, out_md = tmp_path / "release.json", tmp_path / "release.md"
    rec = mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda")])
    mod.write_text_atomic(out_json, mod.serialize_receipt_json(rec))
    mod.write_text_atomic(out_md, mod.render_markdown(rec))
    assert json.loads(out_json.read_text(encoding="utf-8"))["receipt_sha256"] == rec["receipt_sha256"]


def test_rejects_conflicting_precision_variants_even_with_equal_weights():
    mod = _load_module()
    w = _sha("same-weights")
    with pytest.raises(ValueError, match="precision"):
        mod.build_release_receipt([_make_entry("metal", weights_sha256=w, precision="TFQ" + "5"), _make_entry("cuda", weights_sha256=w, precision="TFQ" + "3")])
    with pytest.raises(ValueError, match="precision"):
        mod.build_release_receipt([_make_entry("metal", weights_sha256=w, precision="TFQ" + "6"), _make_entry("vulkan", weights_sha256=w, precision="TFP" + "6")])


def test_requires_positive_cached_tokens_and_meaningful_resumed_evidence():
    mod = _load_module()
    metal = _make_entry("metal")
    res_zero = mod.build_release_receipt([metal, _make_entry("cuda", verify_receipt=_make_verify_receipt(cached_tokens=0))])
    assert res_zero["verdict"] == "FAIL" and any("cached_tokens" in f for f in res_zero["failures"])
    assert mod.verify_release_receipt(mod.serialize_receipt_json(res_zero))["valid"] is True
    assert mod.build_release_receipt([metal, _make_entry("vulkan", verify_receipt=_make_verify_receipt(cached_tokens=None))])["verdict"] == "FAIL"
    assert mod.build_release_receipt([metal, _make_entry("cpu", verify_receipt=_make_verify_receipt(resumed_enabled=False))])["verdict"] == "FAIL"
    assert mod.build_release_receipt([metal, _make_entry("cuda", verify_receipt=_make_verify_receipt(token_count=0))])["verdict"] == "FAIL"


def test_fails_on_missing_mixed_summary_only_or_short_logprob_evidence():
    mod = _load_module()
    no_lp_m = _make_entry("metal", verify_receipt=_make_verify_receipt(logit_sha=None))
    no_lp_c = _make_entry("cuda", verify_receipt=_make_verify_receipt(logit_sha=None))
    res_missing = mod.build_release_receipt([no_lp_m, no_lp_c])
    assert res_missing["verdict"] == "FAIL" and any("logprob" in f for f in res_missing["failures"])
    assert mod.verify_release_receipt(res_missing)["valid"] is True

    topk = [{"a": -0.1, "b": -2.3}, {"c": -0.2, "d": -1.9}]
    mixed_m = _make_entry("metal", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=topk, resumed_top_k_logprobs=topk)
    assert mod.build_release_receipt([mixed_m, no_lp_c])["verdict"] == "FAIL"

    sum_m = _make_entry("metal", verify_receipt=_make_verify_receipt(logit_sha=None), logprob_parity={"max_abs_diff": 0.0, "kl_divergence": 0.0})
    sum_c = _make_entry("cuda", verify_receipt=_make_verify_receipt(logit_sha=None), logprob_parity={"max_abs_diff": 0.0, "kl_divergence": 0.0})
    assert mod.build_release_receipt([sum_m, sum_c])["verdict"] == "FAIL"

    short_e = _make_entry("metal", verify_receipt=_make_verify_receipt(token_count=2, logit_sha=None), cold_top_k_logprobs=[{"a": -0.1}], resumed_top_k_logprobs=[{"a": -0.1}])
    with pytest.raises(ValueError, match="token_count"):
        mod.build_release_receipt([short_e, no_lp_c])


def test_mirrors_native_verify_semantic_checks_against_forged_seals():
    mod = _load_module()
    forged = _make_verify_receipt()
    forged["checks"][0]["passed"] = False
    forged["verdict"] = "PASS"
    forged = _seal_verify(forged)
    res = mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", verify_receipt=forged)])
    assert res["verdict"] == "FAIL" and res["backends"][1]["verify_seal_valid"] is False
    assert any("inconsistent" in f or "seal" in f for f in res["failures"])

    dup = _make_verify_receipt()
    dup["checks"].append(dict(dup["checks"][1]))
    dup = _seal_verify(dup)
    with pytest.raises(ValueError, match="duplicate"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", verify_receipt=dup)])

    extra = _make_verify_receipt()
    extra["unexpected_field"] = 1
    with pytest.raises(ValueError, match="unexpected"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", verify_receipt=extra)])


def test_verify_release_receipt_validates_all_rows_mixed_pass_fail_and_topk_logits(tmp_path: Path):
    mod = _load_module()
    good = mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda")])
    assert mod.verify_release_receipt(_reseal(mod, {**good, "backends": [], "failures": [], "total_token_diffs": 0, "verdict": "PASS"}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**good, "backends": [good["backends"][0]]}))["valid"] is False
    bad_row = {**good["backends"][1], "status": "FAIL", "token_diffs": 2}
    assert mod.verify_release_receipt(_reseal(mod, {**good, "backends": [good["backends"][0], bad_row], "total_token_diffs": 0, "failures": [], "verdict": "PASS"}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**good, "backends": [good["backends"][0], {**good["backends"][1], "cached_tokens": 0}]}))["valid"] is False

    mixed_fail = mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", verify_receipt=_make_verify_receipt(cached_tokens=0))])
    assert mixed_fail["verdict"] == "FAIL" and mixed_fail["backends"][0]["status"] == "PASS" and mixed_fail["backends"][1]["status"] == "FAIL"
    assert mod.verify_release_receipt(mixed_fail)["valid"] is True

    m_pass, c_fail = mixed_fail["backends"][0], mixed_fail["backends"][1]
    assert mod.verify_release_receipt(_reseal(mod, {**mixed_fail, "backends": [{**m_pass, "cached_tokens": 0}, c_fail]}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**mixed_fail, "backends": [{**m_pass, "cold_token_sha256": "bad"}, c_fail]}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**mixed_fail, "backends": [m_pass, {**c_fail, "checks_passed": 5, "checks_enabled": 2}]}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**mixed_fail, "backends": [m_pass, {**c_fail, "logprob_evidence_mode": "bogus"}]}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**mixed_fail, "backends": [m_pass, {**c_fail, "cold_logit_sha256": 12345}]}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**mixed_fail, "backends": [m_pass, {**c_fail, "cold_token_sha256": 999}]}))["valid"] is False
    assert mod.verify_release_receipt(_reseal(mod, {**good, "verdict": "FAIL", "failures": ["injected"]}))["valid"] is False

    tk = [{"a": -0.5, "b": -1.5}, {"c": -0.2, "d": -1.8}]
    topk_pass = mod.build_release_receipt([
        _make_entry("metal", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=tk, resumed_top_k_logprobs=tk),
        _make_entry("cuda", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=tk, resumed_top_k_logprobs=tk),
    ])
    assert topk_pass["verdict"] == "PASS" and topk_pass["backends"][0]["logprob_evidence_mode"] == "topk_arrays"
    bad_tk_logit = {**topk_pass["backends"][1], "cold_logit_sha256": _sha("l1"), "resumed_logit_sha256": _sha("l2")}
    assert mod.verify_release_receipt(_reseal(mod, {**topk_pass, "backends": [topk_pass["backends"][0], bad_tk_logit]}))["valid"] is False
    bad_tk_type = {**topk_pass["backends"][1], "cold_logit_sha256": 42}
    assert mod.verify_release_receipt(_reseal(mod, {**topk_pass, "backends": [topk_pass["backends"][0], bad_tk_type]}))["valid"] is False

    for idx, bad_mode in enumerate((["topk_arrays"], {"mode": "topk_arrays"}, 123, None)):
        bad_pass = _reseal(mod, {**good, "backends": [good["backends"][0], {**good["backends"][1], "logprob_evidence_mode": bad_mode}]})
        raw_bp = json.dumps(bad_pass)
        assert mod.verify_release_receipt(bad_pass)["valid"] is False
        assert mod.verify_release_receipt(raw_bp)["valid"] is False
        bp_path = tmp_path / f"bad_pass_mode_{idx}.json"
        bp_path.write_text(raw_bp, encoding="utf-8")
        assert mod.main(["verify", str(bp_path)]) == 1
        bad_fail_p = _reseal(mod, {**mixed_fail, "backends": [{**m_pass, "logprob_evidence_mode": bad_mode}, c_fail]})
        bad_fail_f = _reseal(mod, {**mixed_fail, "backends": [m_pass, {**c_fail, "logprob_evidence_mode": bad_mode}]})
        for j, bf_doc in enumerate((bad_fail_p, bad_fail_f)):
            raw_bf = json.dumps(bf_doc)
            assert mod.verify_release_receipt(bf_doc)["valid"] is False
            assert mod.verify_release_receipt(raw_bf)["valid"] is False
            bf_path = tmp_path / f"bad_fail_mode_{idx}_{j}.json"
            bf_path.write_text(raw_bf, encoding="utf-8")
            assert mod.main(["verify", str(bf_path)]) == 1

    cyclic: dict = {}
    cyclic["self"] = cyclic
    assert mod.verify_release_receipt(cyclic)["valid"] is False


def test_cross_backend_resumed_topk_catches_opposite_tolerated_local_drifts():
    mod = _load_module()
    cold = [{"a": -1.0}]
    ref_res, cand_res = [{"a": -1.125}], [{"a": -0.875}]
    entries = [
        _make_entry("metal", verify_receipt=_make_verify_receipt(token_count=1, logit_sha=None), cold_top_k_logprobs=cold, resumed_top_k_logprobs=ref_res),
        _make_entry("cuda", verify_receipt=_make_verify_receipt(token_count=1, logit_sha=None), cold_top_k_logprobs=cold, resumed_top_k_logprobs=cand_res),
    ]
    failed = mod.build_release_receipt(entries, max_logprob_diff=0.125, max_kl=0.0)
    assert failed["verdict"] == "FAIL"
    assert failed["backends"][1]["status"] == "FAIL"
    assert failed["backends"][1]["max_logprob_abs_diff"] == pytest.approx(0.25)
    assert mod.verify_release_receipt(failed)["valid"] is True

    passed = mod.build_release_receipt(entries, max_logprob_diff=0.25, max_kl=0.0)
    assert passed["verdict"] == "PASS"
    assert passed["backends"][1]["max_logprob_abs_diff"] == pytest.approx(0.25)
    assert mod.verify_release_receipt(passed)["valid"] is True

    c2 = [{"a": -0.5, "b": -1.5}]
    r2_ref, r2_cand = [{"a": -0.6, "b": -1.4}], [{"a": -0.4, "b": -1.6}]
    e2 = [
        _make_entry("metal", verify_receipt=_make_verify_receipt(token_count=1, logit_sha=None), cold_top_k_logprobs=c2, resumed_top_k_logprobs=r2_ref),
        _make_entry("cuda", verify_receipt=_make_verify_receipt(token_count=1, logit_sha=None), cold_top_k_logprobs=c2, resumed_top_k_logprobs=r2_cand),
    ]
    kl_fail = mod.build_release_receipt(e2, max_logprob_diff=1.0, max_kl=0.01)
    assert kl_fail["verdict"] == "FAIL" and kl_fail["backends"][1]["kl_divergence"] > 0.01


def test_accepts_public_org_repo_model_ids_and_rejects_paths():
    mod = _load_module()
    m_id = "mlx-community/Qwen3.5-2B-MLX-4bit"
    rec = mod.build_release_receipt([_make_entry("metal", model=m_id), _make_entry("cuda", model=m_id)])
    assert rec["verdict"] == "PASS" and rec["model"] == m_id
    assert mod.verify_release_receipt(mod.serialize_receipt_json(rec))["valid"] is True

    for bad_id in ("/tmp/local/model", "a/b/c", "../escape", "dir\\model"):
        with pytest.raises(ValueError, match="model"):
            mod.build_release_receipt([_make_entry("metal", model=bad_id), _make_entry("cuda", model=bad_id)])


def test_bounds_u32_u64_and_prevents_int_to_float_overflow(tmp_path: Path):
    mod = _load_module()
    over_u32 = _make_verify_receipt()
    over_u32["max_tokens"] = 1 << 32
    with pytest.raises(ValueError, match="max_tokens"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", verify_receipt=over_u32)])

    over_u64 = _make_verify_receipt()
    over_u64["checks"][1]["cached_tokens"] = 1 << 64
    with pytest.raises(ValueError, match="cached_tokens"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", verify_receipt=over_u64)])

    with pytest.raises(ValueError, match="oversized"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", logprob_parity={"max_abs_diff": 10**400, "kl_divergence": 0.0})])

    bad_json = tmp_path / "huge.json"
    bad_json.write_text('{"entries": [{"val": ' + ("9" * 400) + "}]}", encoding="utf-8")
    assert mod.main(["build", "--input", str(bad_json), "--out-json", str(tmp_path / "o.json")]) == 2
    assert mod.main(["verify", str(bad_json)]) == 1

    with pytest.raises(ValueError, match="non-finite"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", logprob_parity={"max_abs_diff": math.nan, "kl_divergence": 0.0})])
    with pytest.raises(ValueError, match="non-finite"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", logprob_parity={"max_abs_diff": 0.0, "kl_divergence": math.inf})])
    with pytest.raises(ValueError, match="oversized"):
        mod.build_release_receipt([_make_entry("metal"), _make_entry("cuda", logprob_parity={"max_abs_diff": 1e30, "kl_divergence": 0.0})])


def test_drift_depth_guard_topk_parity_and_cli_atomic_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_module()
    assert mod._MAX_JSON_DEPTH == 128
    with pytest.raises(ValueError, match="JSON nesting depth exceeds"):
        mod.loads_json_strict("[" * 129 + "0" + "]" * 129)
    assert isinstance(mod.loads_json_strict("[" * 128 + "1" + "]" * 128), list)
    assert len(mod.loads_json_strict(json.dumps({"p": "{" * 300 + '\\"' + "[" * 300}))["p"]) == 602
    with pytest.raises(ValueError, match="non-finite"):
        mod.loads_json_strict('{"a": NaN}')

    cold = [{"a": -0.1, "b": -2.3}, {"c": -0.2, "d": -1.9}]
    drifted = [{"a": -0.5, "b": -1.2}, {"c": -0.2, "d": -1.9}]
    res_drift = mod.build_release_receipt([
        _make_entry("metal", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=cold, resumed_top_k_logprobs=cold),
        _make_entry("cuda", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=cold, resumed_top_k_logprobs=drifted),
    ])
    assert res_drift["verdict"] == "FAIL"
    res_relaxed = mod.build_release_receipt(
        [
            _make_entry("metal", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=cold, resumed_top_k_logprobs=cold),
            _make_entry("cuda", verify_receipt=_make_verify_receipt(logit_sha=None), cold_top_k_logprobs=cold, resumed_top_k_logprobs=drifted),
        ],
        max_logprob_diff=2.0,
        max_kl=1.0,
    )
    assert res_relaxed["verdict"] == "PASS"

    r_m, r_c = tmp_path / "m.json", tmp_path / "c.json"
    r_m.write_text(json.dumps(_make_verify_receipt()), encoding="utf-8")
    r_c.write_text(json.dumps(_make_verify_receipt()), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [
        {"backend": b, "model_revision": "rev-1", "weights_sha256": _sha("w"), "precision": "TFQ",
         "prompt_suite": "suite-1", "sampling": {"temperature": 0.0, "seed": 0}, "verify_receipt_path": str(p)}
        for b, p in (("metal", r_m), ("cuda", r_c))
    ]}), encoding="utf-8")
    out_j, out_m = tmp_path / "out.json", tmp_path / "out.md"
    assert mod.main(["build", "--input", str(manifest), "--out-json", str(out_j), "--out-md", str(out_m)]) == 0
    assert mod.main(["verify", str(out_j)]) == 0

    atomic_dir = tmp_path / "atomic"
    atomic_dir.mkdir()
    monkeypatch.setattr(mod.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        mod.write_text_atomic(atomic_dir / "x.json", "{}\n")
    assert list(atomic_dir.iterdir()) == []
