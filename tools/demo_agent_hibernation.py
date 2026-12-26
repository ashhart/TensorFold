#!/usr/bin/env python3
"""Five-minute reproducible proof of TensorFold Exact Agent Hibernation (.tfsnap) + O(1) Fork + Ed25519 Receipt."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request


def run_cmd(cmd, cwd=None):
    """Runs one CLI command and parses its JSON stdout."""
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
    return json.loads(proc.stdout)


def http_post(url, payload):
    """Posts JSON to a local TensorFold server and returns the decoded JSON response."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(base_url, timeout_s=60.0):
    """Waits until GET /health returns HTTP 200 on the freshly spawned server."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"server at {base_url} did not become healthy within {timeout_s}s")


def start_server(binary, model, port, log_path):
    """Starts a fresh tensorfold-native serve process on loopback."""
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        [str(binary), "serve", str(model), "--host", "127.0.0.1", "--port", str(port)],
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    wait_server(f"http://127.0.0.1:{port}")
    return proc, log_f


def kill_hard(proc, log_f):
    """Hard-kills a live server process (SIGKILL) to guarantee zero surviving in-process state."""
    if proc.poll() is None:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10)
    log_f.close()


def prove_cli_mode(binary, model, work, prompt, prefix_n, cont_m, rev, mode_name, temp, seed):
    """Proves process-1 freeze -> process exit -> process-2 thaw == uninterrupted control bit-for-bit."""
    snap = work / f"{mode_name}.tfsnap"
    rcpt = work / f"{mode_name}-receipt.json"
    key = work / "demo-ed25519.key"
    extra_flags = ["--temperature", str(temp), "--seed", str(seed), "--top-k", "20", "--top-p", "0.95"] if temp > 0 else []

    ctrl = run_cmd([str(binary), "session", "control", "--model", str(model), "--prompt", prompt,
                    "--prefix", str(prefix_n), "--steps", str(cont_m), *extra_flags])
    frozen = run_cmd([str(binary), "session", "freeze", "--model", str(model), "--prompt", prompt,
                      "--steps", str(prefix_n), "--out", str(snap), "--tool-state",
                      json.dumps({"mode": mode_name, "pending_tool": "repo_search", "step": prefix_n}),
                      "--key", str(key), "--rev", rev, *extra_flags])
    thawed = run_cmd([str(binary), "session", "thaw", "--model", str(model), "--in", str(snap),
                      "--steps", str(cont_m), "--control-hash", ctrl["continuation_hash"],
                      "--freeze-ms", str(frozen["freeze_ms"]), "--receipt", str(rcpt),
                      "--key", str(key), "--rev", rev])
    verified = run_cmd([str(binary), "session", "verify", "--receipt", str(rcpt), "--tfsnap", str(snap)])

    assert frozen["prefix_tokens"] == ctrl["prefix_tokens"], f"{mode_name}: prefix tokens diverged"
    assert thawed["continuation_tokens"] == ctrl["continuation_tokens"], f"{mode_name}: continuation tokens diverged"
    assert thawed["continuation_hash"] == ctrl["continuation_hash"], f"{mode_name}: continuation SHA-256 diverged"
    assert thawed["exact_match"] is True and verified["valid"] is True and verified["exact_match"] is True
    return {
        "mode": mode_name, "control": ctrl, "freeze": frozen, "thaw": thawed,
        "verify": verified, "receipt_path": str(rcpt), "tfsnap_path": str(snap),
    }


def prove_fork_4way(binary, model, work, prompt, prefix_n, cont_m, rev, root_snap, freeze_ms):
    """Forks 4 independent branches from one frozen .tfsnap and proves all 4 match their own controls."""
    branch_prompts = [
        " Answer in one sentence about orbital mechanics:",
        " Answer in one sentence about prime numbers:",
        " Answer in one sentence about lossless compression:",
        " Answer in one sentence about cryptographic signatures:",
    ]
    key = work / "demo-ed25519.key"
    ctrls = [
        run_cmd([str(binary), "session", "control", "--model", str(model), "--prompt", prompt,
                 "--prefix", str(prefix_n), "--extra-prompt", bp, "--steps", str(cont_m)])
        for bp in branch_prompts
    ]
    cmd = [str(binary), "session", "fork", "--model", str(model), "--in", str(root_snap),
           "--steps", str(cont_m), "--freeze-ms", str(freeze_ms),
           "--receipt-prefix", str(work / "fork-receipt"), "--key", str(key), "--rev", rev]
    for bp, c in zip(branch_prompts, ctrls):
        cmd.extend(["--branch", bp, "--control-hash", c["continuation_hash"]])
    forked = run_cmd(cmd)
    assert forked["all_exact_match"] is True
    for idx, (c, br) in enumerate(zip(ctrls, forked["branches"]), start=1):
        assert br["continuation_tokens"] == c["continuation_tokens"], f"branch {idx} tokens diverged"
        assert br["continuation_hash"] == c["continuation_hash"], f"branch {idx} SHA-256 diverged"
        v = run_cmd([str(binary), "session", "verify", "--receipt", str(work / f"fork-receipt-{idx}.json"), "--tfsnap", str(root_snap)])
        assert v["valid"] is True and v["exact_match"] is True
    return {"branch_prompts": branch_prompts, "controls": ctrls, "fork": forked}


def prove_http_kill_thaw(binary, model, work, prompt, prefix_n, cont_m, rev, port):
    """Starts server PID1, POSTs /v1/sessions/freeze, sends SIGKILL, starts PID2, POSTs /thaw + /verify."""
    snap = work / "http-live.tfsnap"
    rcpt = work / "http-live-receipt.json"
    key = work / "demo-ed25519.key"
    base = f"http://127.0.0.1:{port}"

    proc1, log1 = start_server(binary, model, port, work / "server1.log")
    pid1 = proc1.pid
    try:
        ctrl = http_post(f"{base}/v1/sessions/control", {"prompt": prompt, "prefix_steps": prefix_n, "steps": cont_m})
        frozen = http_post(f"{base}/v1/sessions/freeze", {
            "prompt": prompt, "prefix_steps": prefix_n, "tfsnap_path": str(snap),
            "tool_state": json.dumps({"server_pid": pid1, "status": "hibernated"}),
        })
    finally:
        kill_hard(proc1, log1)

    proc2, log2 = start_server(binary, model, port, work / "server2.log")
    pid2 = proc2.pid
    try:
        assert pid1 != pid2
        thawed = http_post(f"{base}/v1/sessions/thaw", {
            "tfsnap_path": str(snap), "steps": cont_m, "control_hash": ctrl["continuation_hash"],
            "freeze_ms": frozen["freeze_ms"], "receipt_path": str(rcpt), "key_path": str(key), "code_rev": rev,
        })
        verified = http_post(f"{base}/v1/sessions/verify", {"receipt": thawed["receipt"]})
        assert thawed["continuation_tokens"] == ctrl["continuation_tokens"]
        assert thawed["continuation_hash"] == ctrl["continuation_hash"]
        assert thawed["exact_match"] is True and verified["valid"] is True
    finally:
        kill_hard(proc2, log2)
    return {"pid1_killed": pid1, "pid2_fresh": pid2, "freeze": frozen, "thaw": thawed, "verify": verified}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="Path to tensorfold-native executable")
    parser.add_argument("--model", required=True, help="Path to a dense GQA GGUF model (llama/mistral/qwen2/qwen3)")
    parser.add_argument("--prompt", default="Explain deterministic checkpoints in systems engineering:", help="Prompt text")
    parser.add_argument("--prefix-tokens", type=int, default=8, help="Mid-stream tokens generated before freeze")
    parser.add_argument("--cont-tokens", type=int, default=16, help="Continuation tokens generated after thaw")
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic seed for T>0 sampling proof")
    parser.add_argument("--temperature", type=float, default=0.8, help="Temperature for T>0 sampling proof")
    parser.add_argument("--port", type=int, default=18425, help="Loopback port for live HTTP server SIGKILL proof")
    parser.add_argument("--rev", default="dev", help="Code revision recorded inside signed receipts")
    parser.add_argument("--out-json", help="Optional path to write full JSON proof bundle")
    parser.add_argument("--skip-http", action="store_true", help="Run CLI freeze/thaw/fork proofs only")
    args = parser.parse_args()

    work = Path(tempfile.mkdtemp(prefix="tf-hibernate-demo-"))
    try:
        greedy = prove_cli_mode(args.binary, args.model, work, args.prompt, args.prefix_tokens, args.cont_tokens, args.rev, "greedy", 0.0, 0)
        seeded = prove_cli_mode(args.binary, args.model, work, args.prompt, args.prefix_tokens, args.cont_tokens, args.rev, "seeded", args.temperature, args.seed)
        fork4 = prove_fork_4way(args.binary, args.model, work, args.prompt, args.prefix_tokens, args.cont_tokens, args.rev,
                                Path(greedy["tfsnap_path"]), greedy["freeze"]["freeze_ms"])
        http_live = None if args.skip_http else prove_http_kill_thaw(
            args.binary, args.model, work, args.prompt, args.prefix_tokens, args.cont_tokens, args.rev, args.port)

        bad_rcpt = Path(greedy["receipt_path"]).read_text().replace('"exact_match": true', '"exact_match": false')
        tampered_path = work / "tampered-receipt.json"
        tampered_path.write_text(bad_rcpt)
        tamper_proc = subprocess.run([args.binary, "session", "verify", "--receipt", str(tampered_path)],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert tamper_proc.returncode != 0, "tampered receipt must be rejected"

        summary = {
            "model": str(args.model),
            "model_digest": greedy["freeze"]["model_digest"],
            "contract_digest": greedy["freeze"]["contract_digest"],
            "greedy": greedy,
            "seeded": seeded,
            "fork_4way": fork4,
            "http_sigkill_thaw": http_live,
            "tamper_rejected": True,
        }
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({
            "status": "PASS",
            "model_digest": summary["model_digest"],
            "greedy_exact_match": greedy["thaw"]["exact_match"],
            "greedy_continuation_hash": greedy["thaw"]["continuation_hash"],
            "seeded_exact_match": seeded["thaw"]["exact_match"],
            "seeded_continuation_hash": seeded["thaw"]["continuation_hash"],
            "fork_4way_all_exact": fork4["fork"]["all_exact_match"],
            "fork_shared_prefix_pages": fork4["fork"]["shared_prefix_pages"],
            "uncompressed_bytes": greedy["freeze"]["uncompressed_bytes"],
            "compressed_tfsnap_bytes": greedy["freeze"]["compressed_tfsnap_bytes"],
            "compression_ratio": greedy["freeze"]["compression_ratio"],
            "freeze_ms": greedy["freeze"]["freeze_ms"],
            "thaw_ms": greedy["thaw"]["thaw_ms"],
            "http_sigkill_exact": None if http_live is None else http_live["thaw"]["exact_match"],
            "tamper_rejected": True,
        }, indent=2))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
