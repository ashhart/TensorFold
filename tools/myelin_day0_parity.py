#!/usr/bin/env python3
"""Independent Hugging Face / PyTorch parity harness for TensorFold Myelin Day-0.

Compares fixed-revision real checkpoints (dense and MoE) in Hugging Face `transformers`
against `tensorfold-native serve --myelin-day0` with tuning OFF (verifying `/v1/myelin/status`
reports `enabled: false` and `/v1/myelin/receipts` returns HTTP 501) and tuning ON (`--myelin
--myelin-cache-dir`, verifying `enabled: true` and HTTP 200), recording first-token and
multi-token greedy parity, logprob errors when exposed, SHA-256 hashes, hardware, commits,
and raw outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


DEFAULT_PROMPTS = [
    "The capital of France is",
    "In Python, a function that returns the square of x is:\ndef square(x):\n    return",
    "17 multiplied by 6 equals",
]


@dataclass
class ParityThresholds:
    max_abs_logprob_err: float = 0.25
    require_first_token_match: bool = True
    require_tuning_on_exact_match: bool = True


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_ids(ids: list[int]) -> str:
    payload = ",".join(str(x) for x in ids).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def compute_logprob_metrics(
    ref_top_logprobs: dict[str, float],
    tf_top_logprobs: dict[str, float],
    ref_top1_token: str,
    tf_top1_token: str,
) -> dict[str, Any]:
    shared = sorted(set(ref_top_logprobs.keys()) & set(tf_top_logprobs.keys()))
    abs_errs = [abs(ref_top_logprobs[k] - tf_top_logprobs[k]) for k in shared]
    max_abs_err = max(abs_errs) if abs_errs else math.inf
    mean_abs_err = (sum(abs_errs) / len(abs_errs)) if abs_errs else math.inf
    top1_err = (
        abs(ref_top_logprobs[ref_top1_token] - tf_top_logprobs[ref_top1_token])
        if (ref_top1_token in ref_top_logprobs and ref_top1_token in tf_top_logprobs)
        else math.inf
    )
    return {
        "ref_top1_token": ref_top1_token,
        "tf_top1_token": tf_top1_token,
        "top1_match": ref_top1_token == tf_top1_token,
        "top5_overlap": len(shared),
        "top1_abs_logprob_err": None if math.isinf(top1_err) else round(top1_err, 6),
        "max_abs_logprob_err": None if math.isinf(max_abs_err) else round(max_abs_err, 6),
        "mean_abs_logprob_err": None if math.isinf(mean_abs_err) else round(mean_abs_err, 6),
    }


def first_token_matches(ref_first: str, tf_first: str, tf_text: str) -> bool:
    if tf_first:
        return tf_first == ref_first
    return bool(ref_first) and tf_text.startswith(ref_first)


def evaluate_parity(
    ref_cases: list[dict[str, Any]],
    off_cases: list[dict[str, Any]],
    on_cases: list[dict[str, Any]],
    off_receipts_http: int,
    on_receipts_http: int,
    off_status_enabled: bool | None = False,
    on_status_enabled: bool | None = True,
    thresholds: ParityThresholds | None = None,
) -> dict[str, Any]:
    th = thresholds or ParityThresholds()
    reasons: list[str] = []
    if off_receipts_http != 501:
        reasons.append(f"expected /v1/myelin/receipts HTTP 501 with --myelin off, got {off_receipts_http}")
    if off_status_enabled is not False:
        reasons.append(f"expected /v1/myelin/status enabled=false with --myelin off, got {off_status_enabled}")
    if on_receipts_http != 200:
        reasons.append(f"expected /v1/myelin/receipts HTTP 200 with --myelin on, got {on_receipts_http}")
    if on_status_enabled is not True:
        reasons.append(f"expected /v1/myelin/status enabled=true with --myelin on, got {on_status_enabled}")

    per_prompt: list[dict[str, Any]] = []
    for idx, (ref, off, on) in enumerate(zip(ref_cases, off_cases, on_cases)):
        off_has_lp = bool(off.get("first_top_logprobs"))
        on_has_lp = bool(on.get("first_top_logprobs"))
        off_lp = (
            compute_logprob_metrics(
                ref["first_top_logprobs"],
                off["first_top_logprobs"],
                ref["first_token_text"],
                off["first_token_text"],
            )
            if off_has_lp
            else None
        )
        on_lp = (
            compute_logprob_metrics(
                ref["first_top_logprobs"],
                on["first_top_logprobs"],
                ref["first_token_text"],
                on["first_token_text"],
            )
            if on_has_lp
            else None
        )
        off_first_ok = (
            off_lp["top1_match"]
            if off_lp is not None
            else first_token_matches(ref["first_token_text"], off.get("first_token_text", ""), off["text"])
        )
        on_first_ok = (
            on_lp["top1_match"]
            if on_lp is not None
            else first_token_matches(ref["first_token_text"], on.get("first_token_text", ""), on["text"])
        )
        greedy_off_matches_ref = off["text_sha256"] == ref["text_sha256"]
        greedy_on_matches_ref = on["text_sha256"] == ref["text_sha256"]
        tuning_on_matches_off = on["text_sha256"] == off["text_sha256"]

        if th.require_first_token_match and not off_first_ok:
            reasons.append(
                f"prompt[{idx}] tuning-off first token mismatch: ref={ref['first_token_text']!r} tf={off['text'][:24]!r}"
            )
        if th.require_first_token_match and not on_first_ok:
            reasons.append(
                f"prompt[{idx}] tuning-on first token mismatch: ref={ref['first_token_text']!r} tf={on['text'][:24]!r}"
            )
        if off_lp is not None and (
            off_lp["top1_abs_logprob_err"] is None or off_lp["top1_abs_logprob_err"] > th.max_abs_logprob_err
        ):
            reasons.append(
                f"prompt[{idx}] tuning-off top1 logprob err {off_lp['top1_abs_logprob_err']} > {th.max_abs_logprob_err}"
            )
        if on_lp is not None and (
            on_lp["top1_abs_logprob_err"] is None or on_lp["top1_abs_logprob_err"] > th.max_abs_logprob_err
        ):
            reasons.append(
                f"prompt[{idx}] tuning-on top1 logprob err {on_lp['top1_abs_logprob_err']} > {th.max_abs_logprob_err}"
            )
        if th.require_tuning_on_exact_match and not tuning_on_matches_off:
            reasons.append(f"prompt[{idx}] tuning-on output diverged from tuning-off")

        per_prompt.append({
            "prompt": ref["prompt"],
            "ref_first_token_text": ref["first_token_text"],
            "ref_first_top_logprobs": ref.get("first_top_logprobs"),
            "ref_text": ref["text"],
            "ref_text_sha256": ref["text_sha256"],
            "ref_ids_sha256": ref.get("ids_sha256"),
            "tf_off_text": off["text"],
            "tf_off_text_sha256": off["text_sha256"],
            "tf_on_text": on["text"],
            "tf_on_text_sha256": on["text_sha256"],
            "first_token_off_matches_ref": off_first_ok,
            "first_token_on_matches_ref": on_first_ok,
            "greedy_off_matches_ref": greedy_off_matches_ref,
            "greedy_on_matches_ref": greedy_on_matches_ref,
            "tuning_on_matches_off": tuning_on_matches_off,
            "logprobs_off_vs_ref": off_lp,
            "logprobs_on_vs_ref": on_lp,
            "off_tok_per_s": off.get("tok_per_s"),
            "on_tok_per_s": on.get("tok_per_s"),
        })

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "myelin_receipts_http_off": off_receipts_http,
        "myelin_receipts_http_on": on_receipts_http,
        "myelin_status_enabled_off": off_status_enabled,
        "myelin_status_enabled_on": on_status_enabled,
        "exact_32tok_matches_ref_off": sum(1 for c in per_prompt if c["greedy_off_matches_ref"]),
        "exact_32tok_matches_ref_on": sum(1 for c in per_prompt if c["greedy_on_matches_ref"]),
        "tuning_on_matches_off_count": sum(1 for c in per_prompt if c["tuning_on_matches_off"]),
        "total_prompts": len(per_prompt),
        "cases": per_prompt,
    }


def http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except json.JSONDecodeError:
            return e.code, raw


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"tensorfold-native exited early ({proc.returncode}): {out[-1500:]}")
        try:
            code, _ = http_json("GET", f"{base_url}/health", timeout=2.0)
            if code == 200:
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"server at {base_url} did not become healthy within {timeout_s}s")


def run_hf_reference(model_dir: str, prompts: list[str], max_tokens: int, device: str) -> dict[str, Any]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()

    cases: list[dict[str, Any]] = []
    with torch.no_grad():
        for prompt in prompts:
            enc = tok(prompt, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            logits = model(input_ids=input_ids).logits[0, -1].float()
            log_probs = torch.log_softmax(logits, dim=-1)
            top_vals, top_idx = torch.topk(log_probs, k=5)
            top_map: dict[str, float] = {}
            for val, tid in zip(top_vals.tolist(), top_idx.tolist()):
                piece = tok.decode([tid], skip_special_tokens=False)
                top_map[piece] = round(float(val), 6)
            first_tid = int(top_idx[0].item())
            first_text = tok.decode([first_tid], skip_special_tokens=False)

            gen = model.generate(
                input_ids=input_ids,
                max_new_tokens=max_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
            )
            new_ids = gen[0, input_ids.shape[1] :].tolist()
            text = tok.decode(new_ids, skip_special_tokens=True)
            cases.append({
                "prompt": prompt,
                "first_token_id": first_tid,
                "first_token_text": first_text,
                "first_top_logprobs": top_map,
                "ids": new_ids,
                "ids_sha256": sha256_ids(new_ids),
                "text": text,
                "text_sha256": sha256_text(text),
            })
    return {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "dtype": str(dtype),
        "device": device,
        "cases": cases,
    }


def query_tf_mode(
    binary: str,
    model_dir: str,
    port: int,
    prompts: list[str],
    max_tokens: int,
    tuning_on: bool,
    cache_dir: str | None,
    tune_wait_s: float,
) -> dict[str, Any]:
    cmd = [binary, "serve", model_dir, "--myelin-day0", "--host", "127.0.0.1", "--port", str(port), "--no-update-check"]
    if tuning_on:
        if cache_dir:
            cmd.extend(["--myelin-cache-dir", cache_dir])
    else:
        cmd.extend(["--no-myelin", "--myelin-no-cache"])
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_server_ready(base_url, proc)
        status_code, status_body = http_json("GET", f"{base_url}/v1/myelin/status", timeout=10.0)
        receipts_code, _ = http_json("GET", f"{base_url}/v1/myelin/receipts", timeout=10.0)
        if tuning_on and tune_wait_s > 0:
            http_json("POST", f"{base_url}/v1/completions", {"model": "default", "prompt": prompts[0], "max_tokens": 16, "temperature": 0.0})
            time.sleep(tune_wait_s)
            status_code, status_body = http_json("GET", f"{base_url}/v1/myelin/status", timeout=10.0)
            receipts_code, _ = http_json("GET", f"{base_url}/v1/myelin/receipts", timeout=10.0)

        logprobs_supported = True
        cases: list[dict[str, Any]] = []
        for prompt in prompts:
            payload: dict[str, Any] = {
                "model": "default",
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
            if logprobs_supported:
                payload["logprobs"] = 5
            t0 = time.monotonic()
            code, body = http_json("POST", f"{base_url}/v1/completions", payload, timeout=180.0)
            if code == 400 and logprobs_supported and "logprobs are not supported" in str(body):
                logprobs_supported = False
                payload.pop("logprobs", None)
                t0 = time.monotonic()
                code, body = http_json("POST", f"{base_url}/v1/completions", payload, timeout=180.0)
            dt = max(time.monotonic() - t0, 1e-6)
            if code != 200:
                raise RuntimeError(f"/v1/completions failed ({code}): {body}")
            choice = body["choices"][0]
            text = choice["text"]
            lp = choice.get("logprobs") or {}
            tokens = lp.get("tokens") or []
            top_lp_list = lp.get("top_logprobs") or []
            first_top = top_lp_list[0] if top_lp_list else {}
            first_tok = tokens[0] if tokens else ""
            comp_tokens = (body.get("usage") or {}).get("completion_tokens") or len(tokens) or max_tokens
            cases.append({
                "prompt": prompt,
                "first_token_text": first_tok,
                "first_top_logprobs": {str(k): round(float(v), 6) for k, v in first_top.items()},
                "text": text,
                "text_sha256": sha256_text(text),
                "completion_tokens": comp_tokens,
                "tok_per_s": round(comp_tokens / dt, 2),
            })
        status_enabled = (status_body.get("enabled") if "enabled" in status_body else (status_code == 200 and bool(status_body))) if isinstance(status_body, dict) else None
        return {
            "status_code": status_code,
            "status_enabled": status_enabled,
            "receipts_code": receipts_code,
            "logprobs_supported": logprobs_supported,
            "myelin_status": (status_body.get("summary") if "summary" in status_body else {k: v for k, v in status_body.items() if k not in ("targets", "open_kernels", "shapes", "events", "receipts")}) if isinstance(status_body, dict) else None,
            "cases": cases,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent HF/PyTorch parity verifier for TensorFold Myelin Day-0")
    ap.add_argument("--repo", required=True, help="Hugging Face repo ID")
    ap.add_argument("--revision", required=True, help="Pinned Hugging Face commit SHA")
    ap.add_argument("--model-dir", help="Optional pre-downloaded local snapshot dir")
    ap.add_argument("--binary", required=True, help="Path to tensorfold-native binary")
    ap.add_argument("--backend", choices=["metal", "cuda"], required=True)
    ap.add_argument("--port", type=int, default=18791)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--tune-wait-s", type=float, default=12.0)
    ap.add_argument("--ref-device", default="cpu", help="PyTorch reference device (cpu, mps, cuda)")
    ap.add_argument("--ref-json", help="Optional pre-computed HF/PyTorch reference JSON (skips running torch)")
    ap.add_argument("--save-ref-json", help="Optional path to write computed HF/PyTorch reference JSON")
    ap.add_argument("--tf-commit", default="", help="TensorFold commit SHA for the receipt")
    ap.add_argument("--hardware", default=f"{platform.system()} {platform.machine()}")
    ap.add_argument("--out", required=True, help="Output JSON receipt path")
    args = ap.parse_args()

    model_dir = args.model_dir
    if not model_dir:
        from huggingface_hub import snapshot_download
        model_dir = snapshot_download(repo_id=args.repo, revision=args.revision)

    if args.ref_json:
        with open(args.ref_json, encoding="utf-8") as f:
            ref = json.load(f)
    else:
        ref = run_hf_reference(model_dir, DEFAULT_PROMPTS, args.max_tokens, args.ref_device)
        if args.save_ref_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.save_ref_json)), exist_ok=True)
            with open(args.save_ref_json, "w", encoding="utf-8") as f:
                json.dump(ref, f, indent=2, ensure_ascii=False)
                f.write("\n")

    prompts = [c["prompt"] for c in ref["cases"]]
    off = query_tf_mode(args.binary, model_dir, args.port, prompts, args.max_tokens, False, None, 0.0)
    cache_dir = tempfile.mkdtemp(prefix="tf-day0-parity-cache-")
    try:
        on = query_tf_mode(args.binary, model_dir, args.port + 1, prompts, args.max_tokens, True, cache_dir, args.tune_wait_s)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)

    verdict = evaluate_parity(
        ref["cases"],
        off["cases"],
        on["cases"],
        off["receipts_code"],
        on["receipts_code"],
        off["status_enabled"],
        on["status_enabled"],
    )
    receipt = {
        "schema": "tensorfold.myelin_day0_parity.v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": args.backend,
        "hardware": args.hardware,
        "tensorfold_commit": args.tf_commit,
        "hf_repo": args.repo,
        "hf_revision": args.revision,
        "logprobs_supported": off["logprobs_supported"],
        "reference": {k: v for k, v in ref.items() if k not in ("cases", "local_dir")},
        "myelin_summary_on": on["myelin_status"],
        "verdict": verdict,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps({
        "repo": args.repo,
        "backend": args.backend,
        "passed": verdict["passed"],
        "exact_32tok_ref_off": f"{verdict['exact_32tok_matches_ref_off']}/{verdict['total_prompts']}",
        "tuning_on_matches_off": f"{verdict['tuning_on_matches_off_count']}/{verdict['total_prompts']}",
        "reasons": verdict["reasons"],
    }, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
