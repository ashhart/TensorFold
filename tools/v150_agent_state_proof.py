#!/usr/bin/env python3
"""Reproducible TensorFold-only v1.5.0 agent-state proof runner and public receipt suite."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import exact_receipt  # noqa: E402
import session_receipt_chain as receipt_chain  # noqa: E402
from v150_agent_state_fixture import (  # noqa: E402
    assert_public_bundle_clean,
    read_memory_snapshot,
    read_rapl_uj,
    render_markdown,
    summarize_energy,
    write_tiny_gguf,
)

SCHEMA_VERSION = "v1.5.0-agent-state-proof-v1"
LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
DEFAULT_PROMPT = "Checkpoint deterministic agent state:"
DEFAULT_BRANCHES = (
    " Plan step 1: audit token hash.",
    " Plan step 2: audit state digest.",
    " Plan step 3: replay shared prefix.",
    " Plan step 4: verify KV pages.",
    " Plan step 5: check Ed25519 key.",
    " Plan step 6: measure cold boot.",
    " Plan step 7: check chain head.",
    " Plan step 8: emit public summary.",
)


def sha256_bytes(data):
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    """Return lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_json_cmd(cmd, cwd=None):
    """Run one TensorFold CLI command and return (parsed_json, wall_ms)."""
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        )
    try:
        return json.loads(proc.stdout), wall_ms
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"invalid JSON from {' '.join(cmd)}: {exc}\nstdout:\n{proc.stdout}") from exc


def measure_cli_startup_help_ms(binary):
    """Measure wall-clock time to run `session --help` through process exit."""
    t0 = time.perf_counter()
    proc = subprocess.run([str(binary), "session", "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI startup/help probe failed ({proc.returncode}): {proc.stderr}")
    return elapsed_ms


def make_engine(rev, model_label):
    """Build the v0 session-receipt engine object."""
    return {"version": rev, "backend": "cpu-gguf-f32", "tp_ranks": 1, "model": model_label, "adapter_sha256": None}


def build_turn(session_id, turn_index, parent_receipt, prompt_text, tokens_in, seed, temp,
               tokens_out, state_desc, parent_state, tfsnap_sha, kv_fork_id, engine, notes):
    """Construct one v0 turn-chain record matching tools/session_receipt_chain.py rules."""
    return {
        "version": "0",
        "session_id": session_id,
        "turn_index": turn_index,
        "parent_receipt_sha256": parent_receipt,
        "request": {
            "prompt_sha256": sha256_bytes(prompt_text.encode("utf-8")),
            "tokens_in": int(tokens_in),
            "seed": None if seed is None else int(seed),
            "temperature": None if temp is None else float(temp),
        },
        "response": {
            "tokens_sha256": exact_receipt.token_sha256(tokens_out),
            "tokens": [int(t) for t in tokens_out],
            "finish_reason": "length",
            "tool_calls": [],
        },
        "state": {
            "state_sha256": receipt_chain.sha256_canonical(state_desc),
            "parent_state_sha256": parent_state,
            "tfsnap_sha256": tfsnap_sha,
            "kv_fork_id": kv_fork_id,
            "descriptor": state_desc,
        },
        "engine": engine,
        "signature": None,
        "notes": notes,
    }


def write_and_verify_chain(chain_path, session_id, turns):
    """Write a v0 session receipt chain file and verify it via tools/session_receipt_chain.py."""
    doc = {
        "chain_version": "0",
        "session_id": session_id,
        "head": receipt_chain.receipt_sha256(turns[-1]),
        "turns": turns,
    }
    Path(chain_path).write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    rep, info = receipt_chain.evaluate(chain_path)
    if rep is None:
        raise RuntimeError(f"receipt chain unreadable: {info}")
    if rep.failures:
        details = "; ".join(f"{w} {n}: {d}" for w, n, d in rep.failures)
        raise RuntimeError(f"receipt chain verification failed for {chain_path}: {details}")
    return {"head": info["head"], "checks": rep.checks, "turns": info["turns"]}


def verify_command(binary, receipt_path, snap_path, expected_pubkey):
    return [
        str(binary), "session", "verify", "--receipt", str(receipt_path),
        "--tfsnap", str(snap_path), "--pubkey", expected_pubkey,
    ]


def verify_ed25519_receipt(binary, receipt_path, snap_path, expected_pubkey, expected_cont_hash, branch_id=None):
    verified, verify_ms = run_json_cmd(verify_command(binary, receipt_path, snap_path, expected_pubkey))
    if verified.get("valid") is not True or verified.get("exact_match") is not True:
        raise AssertionError(f"Ed25519 verification failed for {receipt_path}: {verified}")
    if verified.get("continuation_hash") != expected_cont_hash:
        raise AssertionError(f"receipt continuation_hash mismatch for {receipt_path}")
    if verified.get("public_key") != expected_pubkey:
        raise AssertionError(f"receipt public_key mismatch for {receipt_path}")
    if branch_id is not None and verified.get("branch_id") != branch_id:
        raise AssertionError(f"receipt branch_id mismatch for {receipt_path}: expected {branch_id}")
    return verified, verify_ms


def make_root_turn(session_id, prompt, frozen, engine, temp, seed, mode_label):
    """Build turn 0 representing the frozen prefix state shared by thaw or fork continuations."""
    desc = {
        "stage": "freeze",
        "mode": mode_label,
        "tfsnap_state_hash": frozen["state_hash"],
        "tfsnap_sha256": frozen["tfsnap_sha256"],
        "prefix_tokens": len(frozen["prefix_tokens"]),
        "kv_pages": frozen["kv_pages"],
    }
    return build_turn(
        session_id, 0, None, prompt, frozen["prompt_tokens"], seed if temp > 0 else None, temp,
        frozen["prefix_tokens"], desc, None, frozen["tfsnap_sha256"], None, engine,
        {"stage": "freeze", "mode": mode_label},
    )


def prove_freeze_thaw(binary, model, out_dir, key_path, prompt, prefix_n, cont_m, rev, mode, temp, seed, model_label):
    """Prove control vs process-1 freeze -> separate-process thaw parity, receipt, and v0 chain."""
    snap = out_dir / "snapshots" / f"{mode}.tfsnap"
    rcpt = out_dir / "receipts" / f"{mode}-receipt.json"
    chain_file = out_dir / "receipts" / f"{mode}-chain.json"
    sample_flags = ["--temperature", str(temp), "--seed", str(seed), "--top-k", "20", "--top-p", "0.95"] if temp > 0 else []

    ctrl, ctrl_ms = run_json_cmd([
        str(binary), "session", "control", "--model", str(model), "--prompt", prompt,
        "--prefix", str(prefix_n), "--steps", str(cont_m), *sample_flags,
    ])
    tool_state = json.dumps({"mode": mode, "pending_tool": "state_audit", "step": prefix_n}, sort_keys=True)
    frozen, freeze_wall_ms = run_json_cmd([
        str(binary), "session", "freeze", "--model", str(model), "--prompt", prompt,
        "--steps", str(prefix_n), "--out", str(snap), "--tool-state", tool_state,
        "--key", str(key_path), "--rev", rev, *sample_flags,
    ])
    thawed, thaw_wall_ms = run_json_cmd([
        str(binary), "session", "thaw", "--model", str(model), "--in", str(snap),
        "--steps", str(cont_m), "--control-hash", ctrl["continuation_hash"],
        "--freeze-ms", str(frozen["freeze_ms"]), "--receipt", str(rcpt),
        "--key", str(key_path), "--rev", rev,
    ])

    if len(frozen["prefix_tokens"]) != prefix_n or len(thawed["continuation_tokens"]) != cont_m:
        raise AssertionError(f"{mode}: unexpected generated token count (expected prefix={prefix_n}, continuation={cont_m})")
    if frozen["prefix_tokens"] != ctrl["prefix_tokens"]:
        raise AssertionError(f"{mode}: freeze prefix tokens diverged from control")
    if thawed["continuation_tokens"] != ctrl["continuation_tokens"]:
        raise AssertionError(f"{mode}: thaw continuation tokens diverged from control")
    if thawed["continuation_hash"] != ctrl["continuation_hash"] or thawed["exact_match"] is not True:
        raise AssertionError(f"{mode}: thaw continuation SHA-256 diverged from control")
    if thawed["state_hash"] != frozen["state_hash"]:
        raise AssertionError(f"{mode}: thaw state_hash diverged from freeze")
    if snap.stat().st_size != frozen["compressed_tfsnap_bytes"]:
        raise AssertionError(f"{mode}: .tfsnap byte size mismatch")

    pubkey = json.loads(rcpt.read_text(encoding="utf-8"))["public_key"]
    _, verify_ms = verify_ed25519_receipt(binary, rcpt, snap, pubkey, ctrl["continuation_hash"], branch_id=0)

    engine = make_engine(rev, model_label)
    session_id = f"tf-v150-{mode}-{frozen['state_hash'][:12]}"
    t0 = make_root_turn(session_id, prompt, frozen, engine, temp, seed, mode)
    t1_desc = {
        "stage": "thaw", "mode": mode, "parent_tfsnap_state_hash": frozen["state_hash"],
        "continuation_hash": thawed["continuation_hash"], "exact_match": True,
    }
    t1 = build_turn(
        session_id, 1, receipt_chain.receipt_sha256(t0), prompt, len(frozen["prefix_tokens"]),
        seed if temp > 0 else None, temp, thawed["continuation_tokens"], t1_desc,
        t0["state"]["state_sha256"], frozen["tfsnap_sha256"], None, engine,
        {
            "stage": "thaw", "tfsnap_receipt_file": f"receipts/{rcpt.name}",
            "tfsnap_receipt_sha256": sha256_file(rcpt), "tfsnap_receipt_pubkey": pubkey,
            "tfsnap_receipt_verified": True,
        },
    )
    chain_check = write_and_verify_chain(chain_file, session_id, [t0, t1])
    return {
        "mode": mode, "exact_match": True,
        "control_continuation_hash": ctrl["continuation_hash"],
        "thaw_continuation_hash": thawed["continuation_hash"],
        "state_hash": frozen["state_hash"], "tfsnap_sha256": frozen["tfsnap_sha256"],
        "model_digest": frozen["model_digest"], "contract_digest": frozen["contract_digest"],
        "prefix_token_count": len(frozen["prefix_tokens"]),
        "continuation_token_count": len(thawed["continuation_tokens"]),
        "uncompressed_bytes": frozen["uncompressed_bytes"],
        "compressed_tfsnap_bytes": frozen["compressed_tfsnap_bytes"],
        "compression_ratio": frozen["compression_ratio"], "kv_pages": frozen["kv_pages"],
        "freeze_ms": frozen["freeze_ms"], "thaw_ms": thawed["thaw_ms"],
        "control_wall_ms": ctrl_ms, "freeze_wall_ms": freeze_wall_ms,
        "thaw_wall_ms": thaw_wall_ms, "verify_wall_ms": verify_ms,
        "ed25519_public_key": pubkey, "ed25519_verified": True,
        "receipt_file": f"receipts/{rcpt.name}", "chain_file": f"receipts/{chain_file.name}",
        "chain_head": chain_check["head"], "chain_checks": chain_check["checks"],
        "_raw_freeze": frozen, "_snap_path": snap, "_rcpt_path": rcpt,
    }


def branch_prompts_for(count):
    """Return `count` distinct deterministic branch suffix prompts."""
    prompts = list(DEFAULT_BRANCHES[:count])
    prompts.extend(f" Plan step {i}: verify branch {i}." for i in range(len(prompts) + 1, count + 1))
    return prompts


def prove_fork_nway(binary, model, out_dir, key_path, prompt, prefix_n, cont_m, rev, greedy, branch_count, model_label):
    """Fork `branch_count` branches from one .tfsnap and verify controls, Ed25519 receipts, and v0 chains."""
    receipts, root_snap, root_freeze = out_dir / "receipts", greedy["_snap_path"], greedy["_raw_freeze"]
    pubkey, prompts = greedy["ed25519_public_key"], branch_prompts_for(branch_count)
    ctrls = [
        run_json_cmd([
            str(binary), "session", "control", "--model", str(model), "--prompt", prompt,
            "--prefix", str(prefix_n), "--extra-prompt", bp, "--steps", str(cont_m),
        ])[0]
        for bp in prompts
    ]

    cmd = [
        str(binary), "session", "fork", "--model", str(model), "--in", str(root_snap),
        "--steps", str(cont_m), "--freeze-ms", str(root_freeze["freeze_ms"]),
        "--receipt-prefix", str(receipts / "fork-receipt"), "--key", str(key_path), "--rev", rev,
    ]
    for bp, ctrl in zip(prompts, ctrls):
        cmd.extend(["--branch", bp, "--control-hash", ctrl["continuation_hash"]])
    forked, fork_wall_ms = run_json_cmd(cmd)

    branches_out = forked.get("branches", [])
    if forked.get("all_exact_match") is not True or len(branches_out) != branch_count:
        raise AssertionError(f"fork verification failed: exact={forked.get('all_exact_match')}, count={len(branches_out)}")
    if forked.get("parent_state_hash") != root_freeze["state_hash"]:
        raise AssertionError("fork parent_state_hash diverged from root freeze state_hash")

    engine = make_engine(rev, model_label)
    session_id = f"tf-v150-fork-{root_freeze['state_hash'][:12]}"
    t0 = make_root_turn(session_id, prompt, root_freeze, engine, 0.0, 0, "greedy")
    t0_hash = receipt_chain.receipt_sha256(t0)

    branch_records = []
    for idx, (bp, ctrl, br) in enumerate(zip(prompts, ctrls, branches_out), start=1):
        if br.get("branch_id") != idx or br.get("exact_match") is not True:
            raise AssertionError(f"branch {idx}: invalid branch metadata or exact_match")
        if len(ctrl["prefix_tokens"]) != prefix_n or len(br["continuation_tokens"]) != cont_m:
            raise AssertionError(f"branch {idx}: unexpected generated token count")
        if br.get("continuation_tokens") != ctrl["continuation_tokens"] or br.get("continuation_hash") != ctrl["continuation_hash"]:
            raise AssertionError(f"branch {idx}: continuation diverged from control")
        rcpt_path = receipts / f"fork-receipt-{idx}.json"
        _, verify_ms = verify_ed25519_receipt(binary, rcpt_path, root_snap, pubkey, ctrl["continuation_hash"], branch_id=idx)

        fork_id = "kvf_" + sha256_bytes(f"{root_freeze['state_hash']}:{idx}".encode("utf-8"))[:32]
        t1_desc = {
            "stage": "fork", "branch_id": idx, "parent_tfsnap_state_hash": root_freeze["state_hash"],
            "continuation_hash": br["continuation_hash"], "shared_prefix_pages": br["shared_prefix_pages"],
        }
        t1 = build_turn(
            session_id, 1, t0_hash, bp, len(root_freeze["prefix_tokens"]), None, 0.0,
            br["continuation_tokens"], t1_desc, t0["state"]["state_sha256"], root_freeze["tfsnap_sha256"],
            fork_id, engine,
            {
                "stage": "fork", "branch_id": idx, "tfsnap_receipt_file": f"receipts/{rcpt_path.name}",
                "tfsnap_receipt_sha256": sha256_file(rcpt_path), "tfsnap_receipt_pubkey": pubkey,
                "tfsnap_receipt_verified": True,
            },
        )
        chain_file = receipts / f"fork-chain-{idx}.json"
        chain_check = write_and_verify_chain(chain_file, session_id, [t0, t1])
        branch_records.append({
            "branch_id": idx, "branch_prompt_sha256": sha256_bytes(bp.encode("utf-8")),
            "exact_match": True, "continuation_hash": br["continuation_hash"],
            "shared_prefix_pages": br["shared_prefix_pages"], "fork_ms": br["fork_ms"],
            "verify_wall_ms": verify_ms, "kv_fork_id": fork_id, "ed25519_verified": True,
            "receipt_file": f"receipts/{rcpt_path.name}", "chain_file": f"receipts/{chain_file.name}",
            "chain_head": chain_check["head"], "chain_checks": chain_check["checks"],
        })

    return {
        "branch_count": branch_count, "parent_state_hash": forked["parent_state_hash"],
        "shared_root_turn_receipt_sha256": t0_hash, "shared_prefix_pages": forked["shared_prefix_pages"],
        "root_thaw_ms": forked["root_thaw_ms"], "fork_wall_ms": fork_wall_ms,
        "all_exact_match": True, "all_receipts_verified": True, "all_chains_verified": True,
        "branches": branch_records,
    }


def flip_hex_field(raw_json, field_name):
    """Flip one hex nibble of a signed JSON field while keeping exact_match=true."""
    doc = json.loads(raw_json)
    if doc.get("exact_match") is not True:
        raise AssertionError("tamper source receipt must have exact_match=true")
    val = doc.get(field_name)
    if not isinstance(val, str) or not val or any(c not in "0123456789abcdefABCDEF" for c in val):
        raise AssertionError(f"receipt missing hex field {field_name}")
    flipped = ("0" if val[0].lower() != "0" else "1") + val[1:]
    pat = re.compile(rf'("{re.escape(field_name)}"\s*:\s*"){re.escape(val)}(")')
    mutated, count = pat.subn(rf"\g<1>{flipped}\g<2>", raw_json, count=1)
    if count != 1 or json.loads(mutated).get("exact_match") is not True:
        raise AssertionError(f"could not mutate {field_name} while preserving exact_match=true")
    return mutated


def prove_tamper_rejection(binary, greedy_rcpt, snap, pubkey, fork1_chain):
    """Prove Ed25519 signature rejection (exact_match=true) and v0 receipt-chain rejection."""
    with tempfile.TemporaryDirectory(prefix="tf-v150-tamper-") as tmp:
        tmp_dir = Path(tmp)
        raw_rcpt = Path(greedy_rcpt).read_text(encoding="utf-8")
        for field in ("continuation_hash", "signature"):
            tampered_rcpt = tmp_dir / f"tampered-{field}.json"
            tampered_rcpt.write_text(flip_hex_field(raw_rcpt, field), encoding="utf-8")
            proc = subprocess.run(
                verify_command(binary, tampered_rcpt, snap, pubkey),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            if (proc.returncode, proc.stderr.strip()) != (1, "tensorfold session verify: FAILED (InvalidSignature)"):
                raise AssertionError(f"tampered Ed25519 receipt ({field}): expected InvalidSignature, "
                                     f"got exit {proc.returncode}: {proc.stderr.strip()}")

        doc = json.loads(Path(fork1_chain).read_text(encoding="utf-8"))
        doc["turns"][-1]["response"]["tokens"][0] ^= 1
        tampered_chain = tmp_dir / "tampered-chain.json"
        tampered_chain.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        rep, _ = receipt_chain.evaluate(tampered_chain)
        if rep is None or not rep.failures:
            raise AssertionError("tampered v0 receipt chain was not rejected")

    return {
        "ed25519_tamper_rejected": True,
        "ed25519_tamper_fields": ["continuation_hash", "signature"],
        "chain_tamper_rejected": True,
        "chain_tamper_failures": len(rep.failures),
    }


def wait_http_ready(base_url, timeout_s=60.0, proc=None):
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server at {base_url} exited early with code {proc.returncode}")
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        attempt_timeout = min(0.5 if proc is not None else 2.0, remaining)
        try:
            with LOOPBACK_OPENER.open(f"{base_url}/health", timeout=attempt_timeout) as resp:
                if resp.status == 200:
                    return round((time.perf_counter() - t0) * 1000.0, 3)
        except OSError:
            pass
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server at {base_url} exited early with code {proc.returncode}")
        time.sleep(min(0.1, max(0.0, deadline - time.perf_counter())))
    raise RuntimeError(f"server at {base_url} did not become ready within {timeout_s}s")


def http_post(url, payload):
    """Send JSON POST to local TensorFold server bypassing ambient proxy settings."""
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with LOOPBACK_OPENER.open(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_server_phase(binary, model, port, log_path, fn):
    """Spawn a server, wait for /health, run fn(pid, boot_ms), and hard-kill with SIGKILL."""
    with open(log_path, "wb") as log_f:
        proc = subprocess.Popen(
            [str(binary), "serve", str(model), "--host", "127.0.0.1", "--port", str(port)],
            stdout=log_f, stderr=subprocess.STDOUT,
        )
        try:
            boot_ms = wait_http_ready(f"http://127.0.0.1:{port}", proc=proc)
            return fn(proc.pid, boot_ms)
        finally:
            if proc.poll() is None:
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)


def prove_http_sigkill(binary, model, out_dir, key_path, prompt, prefix_n, cont_m, rev, port):
    """Optional live HTTP proof: freeze in PID1, SIGKILL PID1, boot fresh PID2, thaw and verify."""
    base = f"http://127.0.0.1:{port}"
    snap, rcpt = out_dir / "snapshots" / "http-live.tfsnap", out_dir / "receipts" / "http-live-receipt.json"
    with tempfile.TemporaryDirectory(prefix="tf-v150-http-") as tmp:
        def phase1(pid1, boot1_ms):
            ctrl = http_post(f"{base}/v1/sessions/control", {"prompt": prompt, "prefix_steps": prefix_n, "steps": cont_m})
            frozen = http_post(f"{base}/v1/sessions/freeze", {
                "prompt": prompt, "prefix_steps": prefix_n, "tfsnap_path": str(snap),
                "tool_state": json.dumps({"stage": "http_sigkill", "step": prefix_n}),
            })
            return pid1, boot1_ms, ctrl, frozen

        pid1, boot1_ms, ctrl, frozen = run_server_phase(binary, model, port, Path(tmp) / "s1.log", phase1)

        def phase2(pid2, boot2_ms):
            if pid1 == pid2:
                raise AssertionError("fresh server PID matched killed server PID")
            thawed = http_post(f"{base}/v1/sessions/thaw", {
                "tfsnap_path": str(snap), "steps": cont_m, "control_hash": ctrl["continuation_hash"],
                "freeze_ms": frozen["freeze_ms"], "receipt_path": str(rcpt), "key_path": str(key_path), "code_rev": rev,
            })
            if (len(frozen["prefix_tokens"]) != prefix_n or frozen["prefix_tokens"] != ctrl["prefix_tokens"]
                    or len(thawed["continuation_tokens"]) != cont_m
                    or thawed["continuation_tokens"] != ctrl["continuation_tokens"]):
                raise AssertionError("HTTP SIGKILL thaw: unexpected generated tokens")
            verified = http_post(f"{base}/v1/sessions/verify", {"receipt": thawed["receipt"]})
            if thawed["continuation_hash"] != ctrl["continuation_hash"] or thawed["exact_match"] is not True:
                raise AssertionError("HTTP SIGKILL thaw diverged from uninterrupted control")
            if verified.get("valid") is not True:
                raise AssertionError("HTTP SIGKILL receipt verification failed")
            return boot2_ms, thawed

        boot2_ms, thawed = run_server_phase(binary, model, port, Path(tmp) / "s2.log", phase2)

    return {
        "pid1_cold_boot_ms": boot1_ms, "pid2_cold_boot_ms": boot2_ms, "sigkill_verified": True,
        "exact_match": True, "continuation_hash": thawed["continuation_hash"],
        "freeze_ms": frozen["freeze_ms"], "thaw_ms": thawed["thaw_ms"], "receipt_file": f"receipts/{rcpt.name}",
    }


def strip_private(rec):
    """Remove internal helper keys before emitting public JSON."""
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def run_suite(args):
    """Execute the full TensorFold v1.5.0 agent-state proof suite and emit public artifacts."""
    if args.branches < 1:
        raise ValueError("--branches must be >= 1")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be finite and positive")
    if min(args.prefix_tokens, args.cont_tokens) < 1:
        raise ValueError("--prefix-tokens and --cont-tokens must be positive")
    out_dir = Path(args.out_dir).absolute()
    if out_dir.is_symlink() or (out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir()))):
        raise ValueError("--out-dir must be absent or an empty directory")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tf-v150-", dir=out_dir.parent) as tmp:
        staged = Path(tmp) / "bundle"
        bundle = build_bundle(args, staged)
        staged.rename(out_dir)
    return bundle


def build_bundle(args, out_dir):
    (out_dir / "snapshots").mkdir(parents=True)
    (out_dir / "receipts").mkdir()

    energy_start = read_rapl_uj()
    startup_help_ms = measure_cli_startup_help_ms(args.binary)
    with tempfile.TemporaryDirectory(prefix="tf-v150-private-") as tmp:
        private = Path(tmp)
        if args.tiny_gguf_fixture:
            model_path, model_label = write_tiny_gguf(private / "tiny-fixture.gguf"), "synthetic-tiny-gguf-v3"
        else:
            model_path, model_label = Path(args.model), Path(args.model).name

        key_path = private / "ed25519-signing.key"
        greedy = prove_freeze_thaw(
            args.binary, model_path, out_dir, key_path, args.prompt, args.prefix_tokens,
            args.cont_tokens, args.rev, "greedy", 0.0, 0, model_label,
        )
        seeded = prove_freeze_thaw(
            args.binary, model_path, out_dir, key_path, args.prompt, args.prefix_tokens,
            args.cont_tokens, args.rev, "seeded", args.temperature, args.seed, model_label,
        )
        fork_res = prove_fork_nway(
            args.binary, model_path, out_dir, key_path, args.prompt, args.prefix_tokens,
            args.cont_tokens, args.rev, greedy, args.branches, model_label,
        )
        http_res = (
            prove_http_sigkill(
                args.binary, model_path, out_dir, key_path, args.prompt, args.prefix_tokens,
                args.cont_tokens, args.rev, args.port,
            )
            if args.with_http
            else None
        )
        tamper = prove_tamper_rejection(args.binary, greedy["_rcpt_path"], greedy["_snap_path"],
                                        greedy["ed25519_public_key"], out_dir / fork_res["branches"][0]["chain_file"])

    bundle = {
        "schema_version": SCHEMA_VERSION, "status": "PASS", "code_rev": args.rev,
        "model": {
            "label": model_label, "synthetic_fixture": bool(args.tiny_gguf_fixture),
            "model_digest": greedy["model_digest"], "contract_digest": greedy["contract_digest"],
        },
        "environment": {"os": platform.system(), "arch": platform.machine(), "python": platform.python_version()},
        "telemetry": {
            "cli_startup_help_ms": startup_help_ms, "memory": read_memory_snapshot(),
            "energy": summarize_energy(energy_start, read_rapl_uj()),
        },
        "freeze_thaw": {"greedy": strip_private(greedy), "seeded": strip_private(seeded)},
        "fork": fork_res, "http_sigkill": http_res, "tamper_checks": tamper,
    }
    json_text = json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n"
    md_text = render_markdown(bundle)
    (out_dir / "proof-bundle.json").write_text(json_text, encoding="utf-8")
    (out_dir / "proof-bundle.md").write_text(md_text, encoding="utf-8")
    assert_public_bundle_clean(out_dir)
    return bundle


def parse_args(argv=None):
    """Parse CLI arguments for the v1.5.0 agent-state proof runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="Path to tensorfold / tensorfold-native executable")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="Path to a local GGUF checkpoint")
    src.add_argument("--tiny-gguf-fixture", action="store_true", help="Generate deterministic tiny GGUF v3 fixture")
    parser.add_argument("--out-dir", required=True, help="Directory for proof-bundle.json, proof-bundle.md, receipts/")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Root prompt text")
    parser.add_argument("--prefix-tokens", type=int, default=8, help="Prefix tokens generated before freeze")
    parser.add_argument("--cont-tokens", type=int, default=16, help="Continuation tokens generated after thaw/fork")
    parser.add_argument("--branches", type=int, default=8, help="Number of branches to fork from one .tfsnap")
    parser.add_argument("--temperature", type=float, default=0.8, help="Temperature for seeded T>0 proof")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic seed for T>0 proof")
    parser.add_argument("--rev", default="v1.5.0", help="Code revision stamped into receipts")
    parser.add_argument("--with-http", action="store_true", help="Also run live server SIGKILL cold-boot thaw proof")
    parser.add_argument("--port", type=int, default=18426, help="Loopback port for --with-http proof")
    return parser.parse_args(argv)


def main(argv=None):
    """CLI entrypoint returning 0 on full verification pass."""
    bundle = run_suite(parse_args(argv))
    print(json.dumps({
        "status": bundle["status"], "model": bundle["model"]["label"],
        "greedy_exact_match": bundle["freeze_thaw"]["greedy"]["exact_match"],
        "seeded_exact_match": bundle["freeze_thaw"]["seeded"]["exact_match"],
        "fork_branches": bundle["fork"]["branch_count"], "fork_all_exact": bundle["fork"]["all_exact_match"],
        "fork_all_receipts_verified": bundle["fork"]["all_receipts_verified"],
        "fork_all_chains_verified": bundle["fork"]["all_chains_verified"],
        "cli_startup_help_ms": bundle["telemetry"]["cli_startup_help_ms"],
        "compression_ratio": bundle["freeze_thaw"]["greedy"]["compression_ratio"],
        "tamper_checks": bundle["tamper_checks"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
