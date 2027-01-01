"""Child-server lifecycle helpers for tools/perf_receipt.py without stdout pipe deadlocks."""
import os
import shlex
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

EXACT_KV_CACHES = frozenset({"bf16", "fp16"})
BANNED_FLAG_NAMES = frozenset({
    "kv-quant", "kv-bits", "kv-dtype", "kv-evict", "kv-compact", "kv-sink",
    "layer-skip", "early-exit", "drop-experts", "expert-drop", "attention-sink",
    "fast-math",
})
BANNED_FLAG_TOKENS = frozenset({
    "lossy", "approx", "approximate", "layerskip", "turboquant",
    "polarquant", "manifoldkv", "kivi", "qjl",
})
RETIRED_ENV_NAMES = frozenset({
    "TF_ANE_COLUMNS",
    "TF_NEMOCHONK_MOE_COMPACT",
    "TF_NEMOCHONK_ADAPTIVE_TOPK",
    "TF_CLEF_FAST_EXPERTS",
    "TF_CLEF_FAST_TOKEN_SPLIT",
})
BANNED_ENV_TOKENS = frozenset({
    "LOSSY", "APPROX", "APPROXIMATE", "KV8", "KVFP8", "KVINT8", "LAYERSKIP",
})
BANNED_KV_ENV_TOKENS = frozenset({"FP8", "INT8", "Q4", "Q8", "QUANT", "EVICT"})


def reject_non_exact_args(extra_args):
    """Refuse quantized KV cache or reduced-precision serve flags under the Zero-Lossy Pledge."""
    args = [str(a) for a in (extra_args or ())]
    i = 0
    while i < len(args):
        tok = args[i]
        if not tok.startswith("-"):
            i += 1
            continue
        head, has_eq, val = tok.partition("=")
        key = head.lstrip("-").lower().replace("_", "-")
        if key == "kv-cache":
            if not has_eq:
                if i + 1 >= len(args):
                    raise ValueError("missing value for --kv-cache; served paths require verbatim bf16 or fp16 KV")
                i += 1
                val = args[i]
            if val.strip().lower() not in EXACT_KV_CACHES:
                raise ValueError(f"refused --kv-cache {val!r}; served paths require verbatim bf16 or fp16 KV")
        elif (
            key in BANNED_FLAG_NAMES
            or (set(key.split("-")) & BANNED_FLAG_TOKENS)
            or ({"fast", "math"} <= set(key.split("-")))
        ):
            raise ValueError(f"refused serve flag {head!r} under Zero-Lossy Pledge")
        i += 1


def reject_non_exact_env(env_items):
    """Refuse retired or reduced-precision TF_* environment switches under the Zero-Lossy Pledge."""
    if isinstance(env_items, dict):
        names = [str(k) for k in env_items]
    else:
        names = [str(item).split("=", 1)[0] for item in (env_items or ())]
    for name in names:
        up = name.strip().upper()
        if not up:
            continue
        parts = set(up.split("_"))
        if up in RETIRED_ENV_NAMES:
            raise ValueError(f"refused retired environment variable {name!r} under Zero-Lossy Pledge")
        if up.startswith("TF_") and (
            (parts & BANNED_ENV_TOKENS)
            or ("FAST" in parts and "MATH" in parts)
            or ("KV" in parts and (parts & BANNED_KV_ENV_TOKENS))
        ):
            raise ValueError(f"refused environment variable {name!r} under Zero-Lossy Pledge")


def reject_non_exact_switch(text):
    """Validate a public switch label (flags or K=V pairs) against the Zero-Lossy Pledge."""
    raw = str(text or "").strip()
    if not raw:
        return
    try:
        tokens = shlex.split(raw.replace(",", " "))
    except ValueError:
        tokens = raw.replace(",", " ").split()
    reject_non_exact_args(tokens)
    env_candidates = [tok for tok in tokens if "=" in tok or tok.upper().startswith("TF_")]
    reject_non_exact_env(env_candidates)
    for tok in tokens:
        if tok.startswith("-") or "=" in tok:
            continue
        parts = set(tok.lower().replace("_", "-").split("-"))
        if parts & BANNED_FLAG_TOKENS:
            raise ValueError(f"refused switch {tok!r} under Zero-Lossy Pledge")


def check_cli_args(parser, extra_args):
    """Validate CLI serve args or exit via parser.error."""
    try:
        reject_non_exact_args(extra_args)
    except ValueError as err:
        parser.error(str(err))


def check_profile(profile, fail):
    """Validate a conformance profile's serve flags and fresh_env or report via fail(msg)."""
    try:
        reject_non_exact_args((profile or {}).get("serve", []))
        reject_non_exact_env((profile or {}).get("fresh_env", {}))
    except ValueError as err:
        fail(str(err))


def check_serve_or_exit(args=None, env=None):
    """Validate serve flags/env before child launch or raise SystemExit."""
    try:
        if args is not None:
            reject_non_exact_args(args)
        if env is not None:
            reject_non_exact_env(env)
    except ValueError as err:
        raise SystemExit(str(err)) from None


def read_log_tail(log_file, max_chars=600, max_bytes=4096):
    """Return the final UTF-8 characters of a binary server log file in bounded memory."""
    log_file.flush()
    log_file.seek(0, os.SEEK_END)
    end = log_file.tell()
    log_file.seek(max(0, end - max_bytes))
    return log_file.read(max_bytes).decode("utf-8", errors="replace")[-max_chars:]


def close_log(proc):
    """Close any temporary log file attached to a child server process."""
    log_file = getattr(proc, "_tf_log_file", None)
    if log_file is None:
        return
    try:
        log_file.close()
    finally:
        proc._tf_log_file = None


def _terminate_and_wait(proc):
    """Stop and reap the child while keeping its diagnostic log open."""
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def stop_server(proc):
    """Gracefully terminate a child server process and release its temporary log file."""
    if proc is None:
        return
    try:
        _terminate_and_wait(proc)
    finally:
        close_log(proc)


def start_server(binary, model, port, extra_args, timeout_s=300, poll_s=0.5):
    """Launch tensorfold-native on loopback with file-backed output and wait for /health."""
    reject_non_exact_args(extra_args)
    cmd = [str(binary), "serve", str(model), "--host", "127.0.0.1", "--port", str(port), "--prompt-cache-gib", "0"]
    cmd.extend(extra_args)
    log_file = tempfile.TemporaryFile(mode="w+b")
    proc = None
    stopped = False
    try:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        proc._tf_log_file = log_file
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                reason = f"server exited early ({proc.returncode})"
                break
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return proc, url
            except (urllib.error.URLError, OSError):
                time.sleep(poll_s)
        else:
            reason = f"server did not become healthy within {timeout_s}s"
        _terminate_and_wait(proc)
        stopped = True
        out = read_log_tail(log_file)
        raise RuntimeError(f"{reason}: {out}")
    except BaseException:
        try:
            if proc is not None and not stopped:
                _terminate_and_wait(proc)
        finally:
            try:
                log_file.close()
            finally:
                if proc is not None:
                    proc._tf_log_file = None
        raise
