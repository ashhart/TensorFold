"""Compare cold CUDA embedding storage OFF/ON for the 128K Qwen SQLite fixture in #6073."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_stream import Collector
from draft_parity import observe
from draft_parity_native import NativeServer, require, save_json, sha256, unused_port

FIXTURE_SHA = "20eb56a96831bab8e6294dd199a35b48983c9e2c3fb01165321487eb345e7eed"
SETTINGS = {"TF_DRAFT_NODES": "9", "TF_DFLASH_GRAPH": "1", "TENSORFOLD_PREFILL_TOKENS": "2048",
            "TENSORFOLD_PREFILL_POLICY": "fcfs", "TENSORFOLD_MEMORY_RESERVE_GIB": "0.5"}
ALLOCATION = re.compile(r"Qwen CUDA embedding storage=(\w+) table_device_bytes=(\d+) "
                        r"directory_bytes=(\d+) verified_rows=(\d+) arena_device_bytes=(\d+)")
_MAX_JSON_DEPTH = 128


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting depth exceeded")
        elif ch in "}]":
            depth -= 1


def _finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON float")
    return value


def _reject_constant(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _loads_json(text):
    _check_json_depth(text)
    return json.loads(text, parse_float=_finite_float, parse_constant=_reject_constant)


def _nonneg_int(value):
    return type(value) is int and value >= 0


def _pos_int(value):
    return type(value) is int and value > 0


def _finite_pos(value):
    if type(value) not in (int, float):
        return None
    try:
        parsed = float(value)
    except OverflowError:
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def _valid_token_ids(ids, expected_len):
    return (isinstance(ids, list) and len(ids) == expected_len
            and all(type(x) is int and 0 <= x < 2**32 for x in ids))


def fixture(path):
    try:
        text = Path(path).read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("fixture must be valid UTF-8") from exc
    payload = _loads_json(text)
    require(isinstance(payload, dict), "fixture must be a JSON object")
    payload["model"] = "blackfury-beta"
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    require(hashlib.sha256(body).hexdigest() == FIXTURE_SHA, "expected the 128K SQLite fixture from #6073")
    return body


def allocation(log, on):
    require(isinstance(log, str), "server log must be text")
    require(type(on) is bool, "embedding mode flag must be a bool")
    found = ALLOCATION.findall(log)
    require(len(found) == 1, "expected one CUDA embedding allocation record")
    mode, table, directory, rows, arena = found[0]
    require(mode == ("bytehinge" if on else "bf16"), "loaded embedding storage differs from request")
    require(int(rows) == 248320 if on else int(table) == 248320 * 5120 * 2, "incomplete table proof")
    return dict(storage=mode, table_device_bytes=int(table), directory_bytes=int(directory),
                verified_rows=int(rows), arena_device_bytes=int(arena))


def receipt(lines):
    reply = Collector(time.perf_counter(), json_decoder=_loads_json)
    reply.read(lines)
    n, u, d = reply.runtime, reply.usage, reply.speculative
    require(isinstance(n, dict) and isinstance(u, dict) and isinstance(d, dict), "incomplete receipt metadata")
    require(reply.end == "done" and reply.finish == {0: "length"}, "incomplete 2,048-token reply")
    require(n.get("drafts") and n.get("reasoning_effort") == "low" and n.get("sampling") == "greedy",
            "wrong model generation settings")
    details = u.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    require(type(u.get("prompt_tokens")) is int and u["prompt_tokens"] == 129024
            and type(cached) is int and cached == 0
            and type(u.get("completion_tokens")) is int and u["completion_tokens"] == 2048,
            "wrong lengths or nonzero prefix cache")
    ids = n.get("token_ids")
    require(_valid_token_ids(ids, 2048) and isinstance(n.get("token_sha256"), str), "invalid generated token IDs")
    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
    require(digest == n["token_sha256"], "invalid generated token IDs")
    rounds, drafted, accepted = d.get("rounds"), d.get("drafted"), d.get("accepted")
    require(_pos_int(rounds) and _pos_int(drafted) and _nonneg_int(accepted) and accepted <= drafted,
            "DFlash2 inactive")
    require(0 in reply.evidence.choices, "missing choice 0 output evidence")
    answer, reasoning = reply.evidence.choices[0]
    prefill_s = _finite_pos(n.get("prefill_seconds"))
    ttft_s = _finite_pos(n.get("time_to_first_token"))
    decode_s = _finite_pos(n.get("seconds"))
    decode_tok_s = _finite_pos(n.get("tokens_per_second"))
    require(prefill_s is not None and ttft_s is not None and decode_s is not None and decode_tok_s is not None,
            "invalid non-finite or non-positive timing metrics")
    prefill_tok_s = u["prompt_tokens"] / prefill_s
    require(math.isfinite(prefill_tok_s), "non-finite prefill throughput")
    return ids, dict(token_sha256=digest, answer_sha256=answer.hexdigest(), reasoning_sha256=reasoning.hexdigest(),
                     prompt_tokens=u["prompt_tokens"], generated_tokens=len(ids), cached_tokens=0, finish="length",
                     prefill_s=prefill_s, prefill_tok_s=prefill_tok_s,
                     ttft_s=ttft_s, decode_s=decode_s, decode_tok_s=decode_tok_s,
                     rounds=rounds, accepted=accepted, proposed=drafted)


def short_check(request):
    """Exercise the serial embedding lookup after the timed request with the same server loaded."""
    body = {"model": "blackfury-beta", "messages": [{"role": "user", "content": "Write a Python Fibonacci function."}],
            "max_tokens": 64, "temperature": 0, "seed": 42, "ignore_eos": True, "stream": False,
            "return_token_ids": True, "chat_template_kwargs": {"enable_thinking": False}}
    cells = []
    for draft in (False, True):
        body["draft"] = draft
        reply = request(body)
        require(isinstance(reply, dict), "short check reply must be a JSON object")
        cells.append(observe(reply, body, draft))
        usage = reply.get("usage")
        details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        require(type(cached) is int and cached == 0, "short check reused the prefix")
    plain, drafted = cells
    require(_valid_token_ids(plain.get("tokens"), 64) and _valid_token_ids(drafted.get("tokens"), 64),
            "short check returned invalid token IDs")
    require(plain["tokens"] == drafted["tokens"] and plain["prompt_tokens"] == drafted["prompt_tokens"],
            "64-token serial and DFlash2 replies differ")
    require(_nonneg_int(plain.get("rounds")) and _pos_int(drafted.get("rounds"))
            and _pos_int(drafted.get("drafted")) and _nonneg_int(drafted.get("accepted"))
            and drafted["accepted"] <= drafted["drafted"],
            "short DFlash2 check did not exercise the drafter")
    digest = hashlib.sha256(",".join(map(str, plain["tokens"])).encode()).hexdigest()
    return dict(token_sha256=digest, generated_tokens=64, plain_rounds=plain["rounds"], draft_rounds=drafted["rounds"],
                proposed=drafted["drafted"], accepted=drafted["accepted"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "model", "drafter", "request", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    body = fixture(args.request)
    args.out.mkdir(parents=True, exist_ok=False)
    port = unused_port(0)
    command = [str(args.binary.resolve()), "serve", str(args.model.resolve()), "--name", "blackfury-beta",
               "--host", "127.0.0.1", "--port", str(port), "--backend", "cuda", "--context", "131088",
               "--parallel", "1", "--kv-cache", "fp8", "--prompt-cache-gib", "0", "--temperature", "0",
               "--thinking", "--reasoning-effort", "low", "--thinking-budget", "2048",
               "--drafter", str(args.drafter.resolve()), "--drafter-bits", "4", "--embedding-residency", "device"]
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("TF_", "TENSORFOLD_", "CUDA_INJECTION", "NVTX_INJECTION", "NSYS_"))}
    env.update(SETTINGS)
    rows, first_ids = [], None
    result = dict(binary_sha256=sha256(args.binary), fixture_sha256=FIXTURE_SHA, cells=rows)
    for index, on in enumerate((False, True, True, False), 1):
        folder = args.out / f"{index}-{'on' if on else 'off'}"
        folder.mkdir()
        env["TF_QWEN_BYTEHINGE_EMBED"] = str(int(on))
        with NativeServer(command, "blackfury-beta", port, folder, env, 300, 750) as srv:
            health = srv.health if isinstance(srv.health, dict) else {}
            require(health.get("backend") == "cuda", "CUDA server required")
            device = health.get("device")
            memory = health.get("memory")
            active = memory.get("active") if isinstance(memory, dict) else None
            require(isinstance(device, str) and bool(device.strip()) and _nonneg_int(active),
                    "incomplete server health metadata")
            call = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                           headers={"Content-Type": "application/json"})
            with srv.opener.open(call, timeout=750) as response:
                ids, row = receipt(response)
            row["short_serial_draft"] = short_check(srv.request)
        row.update(allocation(srv.log_path.read_text(encoding="utf-8", errors="replace"), on))
        row.update(device=device, ready_active_bytes=active)
        if first_ids is None:
            first_ids = ids
        row["same_token_ids"] = ids == first_ids
        rows.append(row)
        save_json(args.out / "receipt.json", result)
        require(row["same_token_ids"] and all(row[k] == rows[0][k] for k in ("answer_sha256", "reasoning_sha256"))
                and row["short_serial_draft"]["token_sha256"] == rows[0]["short_serial_draft"]["token_sha256"],
                f"OFF/ON output mismatch in cell {index}")
        print(folder.name, row["prefill_tok_s"], row["decode_tok_s"], row["table_device_bytes"], flush=True)


if __name__ == "__main__":
    main()
