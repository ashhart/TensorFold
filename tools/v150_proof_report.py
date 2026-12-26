#!/usr/bin/env python3
"""Render a deterministic, fail-closed TensorFold-only v1.5.0 proof report from verified JSON receipts."""
import argparse
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
import sys

SCHEMA_VERSION = "tf.v150_proof_report.v1"
MAX_JSON_BYTES, MAX_JSON_DEPTH = 16 * 1024 * 1024, 32
COMPETITOR_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(vllm|sglang|llama\.cpp|llama[-_]cpp|llamacpp|llama-server|ollama|"
    r"lm[-_ ]?studio|exllama(?:v[23])?|tensorrt[-_ ]?llm|trt[-_ ]?llm|trtllm|"
    r"mlx[-_]lm|omlx|koboldcpp|aphrodite|tabbyapi|text-generation-inference|ctranslate2)(?![A-Za-z0-9_])"
)
HOME_PATH_RE = re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)[^\s\"'`<>]+")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EXACT_BOOL_KEYS = frozenset({
    "exact_match", "exact", "all_exact_match", "parity_match", "within_ten_min_budget",
    "all_receipts_verified", "all_chains_verified", "ed25519_verified",
    "ed25519_tamper_rejected", "chain_tamper_rejected", "verified", "valid",
})
OPTIONAL_BOOL_KEYS = frozenset({"greedy_hash_invariant"})
HASH_PAIRS = (
    ("control_hash", "continuation_hash"), ("fresh_hash", "resumed_hash"),
    ("plain_hash", "drafted_hash"), ("solo_hash", "concurrent_hash"),
    ("expected_hash", "actual_hash"), ("baseline_hash", "candidate_hash"),
    ("frozen_state_hash", "thawed_state_hash"),
)
NONNEG_KEYS = frozenset({
    "joules", "energy_joules", "total_joules", "joules_per_task", "power_watts", "watts", "wh",
    "ttft_ms", "wall_ms", "freeze_ms", "thaw_ms", "cold_startup_ms", "total_wall_ms",
    "cold_install_to_first_token_ms", "install_to_first_token_ms", "completed_tasks",
    "tasks_completed", "tokens_compared", "concurrency", "acceptance_rate", "speedup",
    "compression_ratio", "errors", "silent_tool_drops", "malformed_tool_calls",
})
NONNEG_SUFFIXES = (
    "_ms", "_s", "_seconds", "_us", "_uj", "_joules", "_wh", "_watts", "_bytes",
    "_tok_s", "_ratio", "_count", "_tokens", "_drops", "_per_task",
)
ZERO_ONLY_KEYS = frozenset({"errors", "silent_tool_drops", "malformed_tool_calls"})


class ProofValidationError(ValueError):
    """Raised when an input receipt or rendered output fails fail-closed verification."""


def sha256_bytes(data):
    """Return lowercase 64-char SHA-256 hex digest for bytes."""
    return hashlib.sha256(data).hexdigest()


def _check_nonneg(val, label):
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ProofValidationError(f"{label}: expected finite non-negative number, got {val!r}")
    return float(val)


def _check_pos_int(val, label):
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ProofValidationError(f"{label}: expected positive integer")
    return val


def _check_str(val, label):
    if not isinstance(val, str) or not val.strip():
        raise ProofValidationError(f"{label}: expected non-empty string")
    return val.strip()


def _copy_nonneg(src, dst, keys, prefix, digits=3):
    for key in keys:
        if src.get(key) is not None:
            dst[key] = round(_check_nonneg(src[key], f"{prefix}.{key}"), digits)


def _check_leaf(val, where):
    if isinstance(val, float) and not math.isfinite(val):
        raise ProofValidationError(f"{where}: non-finite float")
    if isinstance(val, str) and (m := COMPETITOR_RE.search(val)):
        raise ProofValidationError(f"{where}: external engine name {m.group(0)!r} not allowed")


def load_receipt(path_str, role):
    """Load one JSON receipt with strict UTF-8, size, depth, duplicate-key, and NaN/Inf guards."""
    path = Path(path_str)
    if not path.is_file():
        raise ProofValidationError(f"{role}: receipt file not found: {path.name}")
    raw = path.read_bytes()
    if len(raw) > MAX_JSON_BYTES:
        raise ProofValidationError(f"{role}: receipt exceeds {MAX_JSON_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProofValidationError(f"{role}: receipt is not valid UTF-8") from exc

    def _no_dups(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ProofValidationError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out

    try:
        doc = json.loads(
            text, object_pairs_hook=_no_dups,
            parse_constant=lambda tok: (_ for _ in ()).throw(ProofValidationError(f"non-finite JSON constant: {tok}")),
        )
    except ProofValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise ProofValidationError(f"{role}: invalid JSON ({exc.msg})") from exc
    if not isinstance(doc, dict):
        raise ProofValidationError(f"{role}: receipt root must be a JSON object")
    _validate_tree(doc, role)
    return doc, sha256_bytes(raw), path.name


def _validate_tree(root_doc, role):
    """Iteratively validate depth, finite numbers, exactness booleans, hash pairs, and error counts."""
    stack = [(root_doc, role, 1)]
    while stack:
        node, where, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ProofValidationError(f"{where}: JSON nesting exceeds {MAX_JSON_DEPTH}")
        if isinstance(node, dict):
            for st_key in ("status", "verdict"):
                if node.get(st_key) is not None and node[st_key] != "PASS":
                    raise ProofValidationError(f"{where}.{st_key}: expected PASS, got {node[st_key]!r}")
            for a_key, b_key in HASH_PAIRS:
                if a_key in node and b_key in node and (node[a_key] is not None or node[b_key] is not None):
                    if _check_str(node[a_key], f"{where}.{a_key}") != _check_str(node[b_key], f"{where}.{b_key}"):
                        raise ProofValidationError(f"{where}: hash mismatch ({a_key} != {b_key})")
            for key, val in node.items():
                sub = f"{where}.{key}"
                if key in EXACT_BOOL_KEYS:
                    if val is not True:
                        raise ProofValidationError(f"{sub}: must be true, got {val!r}")
                elif key in OPTIONAL_BOOL_KEYS:
                    if val is not None and val is not True:
                        raise ProofValidationError(f"{sub}: must be true or null, got {val!r}")
                elif key in ZERO_ONLY_KEYS and val is not None:
                    if isinstance(val, bool) or not isinstance(val, int) or val != 0:
                        raise ProofValidationError(f"{sub}: must be 0, got {val!r}")
                elif val is not None and (key in NONNEG_KEYS or key.endswith(NONNEG_SUFFIXES)):
                    _check_nonneg(val, sub)
                elif isinstance(val, (dict, list)):
                    stack.append((val, sub, depth + 1))
                else:
                    _check_leaf(val, sub)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                stack.append((item, f"{where}[{idx}]", depth + 1)) if isinstance(item, (dict, list)) else _check_leaf(item, f"{where}[{idx}]")


def _extract_meta(doc, role):
    """Extract required non-empty (model, commit_sha) pair from supported TensorFold receipt shapes."""
    m, target = doc.get("model"), doc.get("target") if isinstance(doc.get("target"), dict) else {}
    models = (doc.get("checks") or {}).get("models") if isinstance(doc.get("checks"), dict) else {}
    model = next((v.strip() for v in (
        m if isinstance(m, str) else None, m.get("label") if isinstance(m, dict) else None,
        m.get("name") if isinstance(m, dict) else None, m.get("id") if isinstance(m, dict) else None,
        target.get("model"), models.get("selected_model") if isinstance(models, dict) else None,
    ) if isinstance(v, str) and v.strip()), None)
    commit = next((v.strip() for v in (
        doc.get("commit_sha"), doc.get("git_commit"), doc.get("commit"),
        doc.get("code_rev"), target.get("commit_sha"), target.get("version"),
    ) if isinstance(v, str) and v.strip()), None)
    if not model or not commit:
        raise ProofValidationError(f"{role}: missing required {'model' if not model else 'commit_sha/code_rev'}")
    return model, commit


def _build_cold_install(first_run, digest):
    if first_run is None:
        return {"status": "NOT_SUPPLIED"}
    checks = first_run.get("checks") if isinstance(first_run.get("checks"), dict) else {}
    binary = checks.get("binary") if isinstance(checks.get("binary"), dict) else None
    agent = checks.get("agent_session") if isinstance(checks.get("agent_session"), dict) else None
    cold_ms = first_run.get("cold_install_to_first_token_ms")
    if cold_ms is None:
        cold_ms = first_run.get("total_wall_ms")
    if cold_ms is None and binary and agent:
        cold_ms = _check_nonneg(binary.get("cold_startup_ms", 0.0), "binary.cold_startup_ms") + _check_nonneg(agent.get("turn1_ttft_ms", 0.0), "agent_session.turn1_ttft_ms")
    if cold_ms is None:
        raise ProofValidationError("first_run: missing total_wall_ms or cold_install_to_first_token_ms")
    cold_ms = round(_check_nonneg(cold_ms, "first_run.cold_install_to_first_token_ms"), 3)
    out = {"status": "VERIFIED", "source_receipt": "first_run", "source_sha256": digest, "cold_install_to_first_token_ms": cold_ms, "within_ten_min_budget": cold_ms <= 600_000.0}
    if binary and binary.get("cold_startup_ms") is not None:
        out["binary_cold_startup_ms"] = round(_check_nonneg(binary["cold_startup_ms"], "binary.cold_startup_ms"), 3)
    if agent:
        _copy_nonneg(agent, out, ("turn1_ttft_ms", "turn2_ttft_ms"), "agent_session")
        if agent.get("session_sha256") is not None:
            out["session_sha256"] = _check_str(agent["session_sha256"], "agent_session.session_sha256")
    return out


def _extract_fresh_resumed(obj, source, digest):
    if obj.get("exact_match") is not True:
        raise ProofValidationError(f"{source}: fresh_vs_resumed exact_match must be true")
    cont, ctrl = obj.get("continuation_hash") or obj.get("resumed_hash"), obj.get("control_hash") or obj.get("fresh_hash")
    if ctrl is not None and cont is not None and ctrl != cont:
        raise ProofValidationError(f"{source}: fresh vs resumed hash mismatch")
    out = {"status": "VERIFIED", "source_receipt": source, "source_sha256": digest, "exact_match": True, "continuation_hash": _check_str(cont or obj.get("state_hash"), f"{source}.continuation_hash")}
    if isinstance(obj.get("state_hash"), str) and obj["state_hash"].strip():
        out["state_hash"] = obj["state_hash"].strip()
    _copy_nonneg(obj, out, ("freeze_ms", "thaw_ms", "compression_ratio"), source)
    return out


def _build_fresh_resumed(loaded):
    if "session_proof" in loaded:
        doc, digest, _ = loaded["session_proof"]
        ft = doc.get("freeze_thaw")
        if isinstance(ft, dict) and isinstance(ft.get("greedy"), dict):
            sec = _extract_fresh_resumed(ft["greedy"], "session_proof", digest)
            if isinstance(ft.get("seeded"), dict):
                _extract_fresh_resumed(ft["seeded"], "session_proof.seeded", digest)
                sec["seeded_exact_match"] = True
            if isinstance(doc.get("fork"), dict):
                if doc["fork"].get("all_exact_match") is not True:
                    raise ProofValidationError("session_proof.fork.all_exact_match must be true")
                sec["fork_branches"] = _check_pos_int(doc["fork"].get("branch_count"), "session_proof.fork.branch_count")
            return sec
        cand = doc.get("fresh_vs_resumed") if isinstance(doc.get("fresh_vs_resumed"), dict) else (doc if "exact_match" in doc and ("continuation_hash" in doc or "resumed_hash" in doc) else None)
        if cand is not None:
            return _extract_fresh_resumed(cand, "session_proof", digest)
    for role, (outer, inner) in (("agent_trace", ("summary", "freeze_resume")), ("first_run", ("checks", "freeze_thaw"))):
        if role in loaded and isinstance(loaded[role][0].get(outer), dict) and isinstance(sub := loaded[role][0][outer].get(inner), dict):
            return _extract_fresh_resumed(sub, role, loaded[role][1])
    return {"status": "NOT_SUPPLIED"}


def _build_parity(loaded, section_key, hash_keys):
    for role in ("parity", "session_proof", "agent_trace"):
        if role not in loaded:
            continue
        doc, digest, _ = loaded[role]
        block = doc.get(section_key) or (doc if role == "parity" and doc.get("kind") == section_key else None)
        if not isinstance(block, dict):
            continue
        if block.get("exact_match") is not True:
            raise ProofValidationError(f"{role}.{section_key}: exact_match must be true")
        ha = _check_str(block.get(hash_keys[0]) or block.get("control_hash"), f"{role}.{section_key}.{hash_keys[0]}")
        hb = _check_str(block.get(hash_keys[1]) or block.get("continuation_hash"), f"{role}.{section_key}.{hash_keys[1]}")
        if ha != hb:
            raise ProofValidationError(f"{role}.{section_key}: hash mismatch")
        out = {"status": "VERIFIED", "source_receipt": role, "source_sha256": digest, "exact_match": True, "token_hash": ha}
        if section_key == "concurrent_vs_solo" and block.get("concurrency") is not None:
            conc = _check_pos_int(block["concurrency"], f"{role}.{section_key}.concurrency")
            if conc < 2:
                raise ProofValidationError(f"{role}.{section_key}.concurrency must be >= 2")
            out["concurrency"] = conc
        if block.get("tokens_compared") is not None:
            out["tokens_compared"] = _check_pos_int(block["tokens_compared"], f"{role}.{section_key}.tokens_compared")
        _copy_nonneg(block, out, ("acceptance_rate", "speedup", "aggregate_tok_s"), f"{role}.{section_key}")
        return out
    return {"status": "NOT_SUPPLIED"}


def _extract_energy(doc, role, digest):
    mem = (doc.get("checks") or {}).get("memory") if isinstance(doc.get("checks"), dict) else None
    tel = doc.get("telemetry") if isinstance(doc.get("telemetry"), dict) else None
    en = next((x for x in (doc.get("energy"), tel.get("energy") if tel else None, mem.get("energy") if isinstance(mem, dict) else None, doc if role == "energy" else None) if isinstance(x, dict)), None)
    if en is None or en.get("available") is False:
        if role == "energy":
            raise ProofValidationError("energy: receipt unavailable or missing energy metrics")
        return None
    total_j = next((en[k] for k in ("total_joules", "energy_joules", "joules") if en.get(k) is not None), None)
    j_per_task, tasks = en.get("joules_per_task"), en.get("completed_tasks") if en.get("completed_tasks") is not None else en.get("tasks_completed")
    if total_j is None and j_per_task is None:
        if role == "energy":
            raise ProofValidationError("energy: missing total_joules/joules/joules_per_task")
        return None
    out = {"status": "VERIFIED", "source_receipt": role, "source_sha256": digest}
    if total_j is not None:
        out["total_joules"] = round(_check_nonneg(total_j, f"{role}.energy.total_joules"), 4)
    if tasks is not None:
        out["completed_tasks"] = _check_pos_int(tasks, f"{role}.energy.completed_tasks")
    if j_per_task is not None:
        jpt = round(_check_nonneg(j_per_task, f"{role}.energy.joules_per_task"), 4)
        if total_j is not None and tasks is not None and abs(jpt - (exp := out["total_joules"] / out["completed_tasks"])) > max(0.01, 0.005 * exp):
            raise ProofValidationError(f"{role}.energy: joules_per_task inconsistent with total_joules/completed_tasks")
        out["joules_per_task"] = jpt
    elif total_j is not None and tasks is not None:
        out["joules_per_task"] = round(out["total_joules"] / out["completed_tasks"], 4)
    _copy_nonneg(en, out, ("power_watts",), f"{role}.energy")
    return out


def _build_agent_trace(loaded):
    if "agent_trace" not in loaded:
        return {"status": "NOT_SUPPLIED"}
    doc, digest, _ = loaded["agent_trace"]
    summary = doc.get("summary")
    if not isinstance(summary, dict):
        raise ProofValidationError("agent_trace: missing summary object")
    out = {
        "status": "VERIFIED", "source_receipt": "agent_trace", "source_sha256": digest,
        "turns_completed": _check_pos_int(summary.get("turns_completed"), "agent_trace.summary.turns_completed"),
        "cold_turn1_ttft_ms": round(_check_nonneg(summary.get("cold_turn1_ttft_ms"), "agent_trace.summary.cold_turn1_ttft_ms"), 3),
        "session_wall_ms": round(_check_nonneg(summary.get("session_wall_ms"), "agent_trace.summary.session_wall_ms"), 3),
        "session_sha256": _check_str(summary.get("session_sha256"), "agent_trace.summary.session_sha256"),
    }
    _copy_nonneg(summary, out, ("warm_turns_ttft_p50_ms", "warm_prefix_reuse_ratio", "mean_decode_tok_s"), "agent_trace.summary", 4)
    if summary.get("greedy_hash_invariant") is not None:
        out["greedy_hash_invariant"] = summary["greedy_hash_invariant"]
    return out


def assert_tensorfold_only_clean(text, label):
    """Fail closed if rendered public text leaks competitor names, local home paths, or non-loopback IPs."""
    if m := COMPETITOR_RE.search(text):
        raise ProofValidationError(f"{label}: TensorFold-only policy violated by external engine name {m.group(0)!r}")
    if HOME_PATH_RE.search(text):
        raise ProofValidationError(f"{label}: contains local home-directory path")
    for ip_m in IPV4_RE.finditer(text):
        try:
            if str(ipaddress.IPv4Address(ip_m.group(0))) != "127.0.0.1":
                raise ProofValidationError(f"{label}: contains non-loopback IPv4 address")
        except ipaddress.AddressValueError:
            continue


def build_report(receipt_paths):
    """Validate all supplied TensorFold JSON receipts and return a canonical proof report dict."""
    supplied = {role: path for role, path in receipt_paths.items() if path}
    if not supplied:
        raise ProofValidationError("at least one receipt input is required")
    loaded, provenance, models, commits = {}, {}, [], []
    for role in sorted(supplied):
        doc, digest, fname = load_receipt(supplied[role], role)
        model, commit = _extract_meta(doc, role)
        loaded[role] = (doc, digest, fname)
        provenance[role] = {"file": fname, "sha256": digest, "model": model, "commit_sha": commit, "schema_version": doc.get("schema_version") or "custom"}
        if model not in models:
            models.append(model)
        if commit not in commits:
            commits.append(commit)
    manifest = [{"role": r, "sha256": provenance[r]["sha256"]} for r in sorted(provenance)]
    inputs_sha256 = sha256_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    fr_doc, fr_dig, _ = loaded.get("first_run", (None, None, None))
    energy_sec = next(
        (sec for role in ("energy", "session_proof", "first_run") if role in loaded and (sec := _extract_energy(loaded[role][0], role, loaded[role][1])) is not None),
        {"status": "NOT_SUPPLIED"},
    )
    sections = {
        "cold_install_to_first_token": _build_cold_install(fr_doc, fr_dig),
        "fresh_vs_resumed": _build_fresh_resumed(loaded),
        "drafted_vs_plain": _build_parity(loaded, "drafted_vs_plain", ("plain_hash", "drafted_hash")),
        "concurrent_vs_solo": _build_parity(loaded, "concurrent_vs_solo", ("solo_hash", "concurrent_hash")),
        "energy_per_completed_task": energy_sec,
        "agent_trace": _build_agent_trace(loaded),
    }
    if "session_proof" in loaded and all(sections[k].get("source_receipt") != "session_proof" for k in ("fresh_vs_resumed", "drafted_vs_plain", "concurrent_vs_solo", "energy_per_completed_task")):
        raise ProofValidationError("session_proof: no recognized proof section found")
    if "parity" in loaded and all(sections[k].get("source_receipt") != "parity" for k in ("drafted_vs_plain", "concurrent_vs_solo")):
        raise ProofValidationError("parity: no drafted_vs_plain or concurrent_vs_solo section found")
    return {
        "schema_version": SCHEMA_VERSION, "status": "PASS", "tensorfold_only": True,
        "models": models, "commit_shas": commits, "inputs_sha256": inputs_sha256,
        "receipts": provenance, "sections": sections,
    }


def _fmt_row(title, sec):
    if sec["status"] != "VERIFIED":
        return f"| {title} | `NOT_SUPPLIED` | Not supplied in this bundle | `n/a` |"
    parts = [
        f"{k}=`{v[:12]}`" if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v.lower()) else f"{k}=`{v}`"
        for k, v in sec.items() if k not in ("status", "source_receipt", "source_sha256")
    ]
    return f"| {title} | `VERIFIED` | {', '.join(parts)} | `{sec['source_receipt']}:{sec['source_sha256'][:12]}` |"


def render_outputs(report):
    """Render deterministic TensorFold-only Markdown and canonical JSON, failing closed on leaks."""
    s = report["sections"]
    rows = (
        ("Fresh vs Resumed Exact Hash", s["fresh_vs_resumed"]), ("Drafted vs Plain Parity", s["drafted_vs_plain"]),
        ("Concurrent vs Solo Exactness", s["concurrent_vs_solo"]), ("Energy per Completed Task", s["energy_per_completed_task"]),
        ("Cold Install to First Token", s["cold_install_to_first_token"]), ("Multi-Turn Agent Trace", s["agent_trace"]),
    )
    lines = [
        "# TensorFold v1.5.0 Reproducible Proof Report", "",
        f"- **Status:** `{report['status']}` | **Schema:** `{report['schema_version']}` | **TensorFold-Only:** `true`",
        f"- **Models:** {', '.join(f'`{m}`' for m in report['models'])}",
        f"- **Commits:** {', '.join(f'`{c}`' for c in report['commit_shas'])}",
        f"- **Inputs SHA-256:** `{report['inputs_sha256']}`", "",
        "## Proof Summary", "", "| Proof Dimension | Status | Verified Metrics & Hashes | Source Receipt |", "| --- | --- | --- | --- |",
        *(_fmt_row(title, sec) for title, sec in rows), "",
        "## Input Receipt Provenance", "", "| Role | File | Model | Commit | Receipt SHA-256 |", "| --- | --- | --- | --- | --- |",
        *(f"| `{role}` | `{r['file']}` | `{r['model']}` | `{r['commit_sha']}` | `{r['sha256']}` |" for role, r in sorted(report["receipts"].items())), "",
    ]
    md_text = "\n".join(lines)
    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    assert_tensorfold_only_clean(json_text, "proof-report.json")
    assert_tensorfold_only_clean(md_text, "proof-report.md")
    return md_text, json_text


def main(argv=None):
    """CLI entrypoint exiting 0 on verified TensorFold-only report, or 1 on any verification failure."""
    p = argparse.ArgumentParser(description=__doc__)
    for flag, hlp in (
        ("--first-run", "Path to first-run-receipt.json from tools/first_run_check.py"),
        ("--agent-trace", "Path to agent-trace-receipt.json from tools/bench_agent_traces.py"),
        ("--session-proof", "Path to proof-bundle.json from tools/v150_agent_state_proof.py"),
        ("--energy", "Path to TensorFold energy-per-task JSON receipt"),
        ("--parity", "Optional path to drafted-vs-plain / concurrent-vs-solo JSON receipt"),
        ("--out", "Output file path (Markdown by default, or JSON when --json is set)"),
        ("--json-out", "Optional path to also write the canonical JSON summary"),
    ):
        p.add_argument(flag, default=None, help=hlp)
    p.add_argument("--json", action="store_true", help="Emit canonical JSON summary instead of Markdown")
    args = p.parse_args(argv)
    try:
        report = build_report({"first_run": args.first_run, "agent_trace": args.agent_trace, "session_proof": args.session_proof, "energy": args.energy, "parity": args.parity})
        md_text, json_text = render_outputs(report)
        if args.json_out:
            jpath = Path(args.json_out)
            jpath.parent.mkdir(parents=True, exist_ok=True)
            jpath.write_text(json_text, encoding="utf-8", newline="\n")
        primary = json_text if args.json else md_text
        if args.out:
            opath = Path(args.out)
            opath.parent.mkdir(parents=True, exist_ok=True)
            opath.write_text(primary, encoding="utf-8", newline="\n")
        else:
            sys.stdout.write(primary)
        return 0
    except (ProofValidationError, OSError, ValueError) as exc:
        sys.stderr.write(f"v150_proof_report: FAIL: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
