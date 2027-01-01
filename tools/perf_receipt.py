#!/usr/bin/env python3
"""Generate, verify, and optionally Ed25519-sign tamper-evident TensorFold performance receipts."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import bench_evidence  # noqa: E402
import perf_receipt_server  # noqa: E402

SCHEMA = 1
DEFAULT_PACK = TOOLS_DIR / "receipt_prompts.json"
SIGN_PREFIX = b"tensorfold-perf-receipt-v1\n"
LOGPROBS_REFUSAL = "logprobs are not supported by this model or backend"
SKIP_REASON = "skipped: " + LOGPROBS_REFUSAL
SHA40 = re.compile(r"^[0-9a-f]{40}$")
SHA64 = re.compile(r"^[0-9a-f]{64}$")
HOME_PATH = re.compile(r"(?:/(?:Users|home)/[^/\s]+|/root(?:/|$)|[A-Za-z]:[\\/]Users[\\/][^\\/\s]+)")
IPV4 = re.compile(r"(?<![\d.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?![\d.])")


def canonical_json(obj):
    """Serialize obj deterministically with sorted keys and compact separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8")


def _refuse_constant(name):
    """parse_constant hook: standard JSON has no NaN or Infinity, so a file holding one is refused."""
    raise ValueError(f"non-finite JSON constant {name}")


def load_json(path):
    """Read a JSON file, refusing the NaN, Infinity and -Infinity constants."""
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_refuse_constant)


def sha256_bytes(data):
    """Return lowercase 64-char SHA-256 hex digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    """Stream-hash a file without loading large binaries into memory."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_pack(path=DEFAULT_PACK):
    """Load the deterministic challenge prompt pack and compute its canonical pack_sha256."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data, sha256_bytes(canonical_json(data))


def exactness_digest(prompts_map):
    """SHA-256 over sorted (prompt_id, head_token_sha256) pairs, skips excluded."""
    rows = [[pid, e["head"]["token_sha256"]] for pid, e in sorted(prompts_map.items())
            if "head" in e and "skipped" not in e["head"]]
    return sha256_bytes(canonical_json(rows))


def receipt_digest(receipt):
    """Compute receipt_sha256 over the canonical payload excluding receipt_sha256 and attestation."""
    body = {k: v for k, v in receipt.items() if k not in ("receipt_sha256", "attestation")}
    return sha256_bytes(canonical_json(body))


def _leaks_ipv4(raw):
    """True for a non-loopback dotted quad; one with a zero-padded octet counts only in a private range."""
    o = [int(part) for part in raw.split(".")]
    private = o[0] == 10 or (o[0] == 172 and 16 <= o[1] <= 31) or o[:2] in ([192, 168], [169, 254])
    return max(o) <= 255 and o != [127, 0, 0, 1] and (private or ".".join(map(str, o)) == raw)


def has_private_text(text):
    """Detect home-directory paths or non-loopback IPv4 literals in serialized receipt text."""
    if HOME_PATH.search(text):
        return "receipt contains a home-directory path"
    for match in IPV4.finditer(text):
        if _leaks_ipv4(match.group(0)):
            return "receipt contains a non-loopback IPv4 address"
    return ""


def _stream_chat(base_url, model, prompt, draft, seed_override=None, api_key="", timeout=300):
    """Execute one streaming OpenAI chat request and collect token_sha256, output_sha256 and timing."""
    body = {
        "model": model,
        "messages": prompt["messages"],
        "max_tokens": prompt["max_tokens"],
        "temperature": prompt["temperature"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "draft": draft,
    }
    seed = seed_override if seed_override is not None else prompt.get("seed")
    if seed is not None:
        body["seed"] = seed
        body["top_p"] = 0.95
        body["top_k"] = 20
        body["min_p"] = 0
    if prompt.get("logprobs"):
        body["logprobs"] = True
        body["top_logprobs"] = int(prompt.get("top_logprobs", 1))
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    ev = bench_evidence.Evidence()
    usage, runtime, complete = {}, {}, False
    t0 = time.perf_counter()
    first_tok = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                complete = True
                break
            chunk = json.loads(payload)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("tensorfold"), dict):
                runtime.update(chunk["tensorfold"])
            for choice in chunk.get("choices") or []:
                kinds = ev.add(choice)
                if kinds and first_tok is None:
                    first_tok = time.perf_counter() - t0
    wall = max(time.perf_counter() - t0, 1e-6)
    res = ev.finish(usage, runtime, complete)
    tokens = res["tokens"] or 0
    decode_s = max(wall - (first_tok or 0.0), 1e-6)
    res["wall_s"] = round(wall, 4)
    res["ttft_s"] = round(first_tok if first_tok is not None else wall, 4)
    res["tok_s"] = round(tokens / decode_s, 3) if tokens > 0 else 0.0
    return res


def _start_server(binary, model, port, extra_args):
    """Launch tensorfold-native on loopback with prompt cache disabled and wait for /health."""
    return perf_receipt_server.start_server(binary, model, port, extra_args)


def _stop_server(proc):
    """Gracefully terminate a child server process started by this script."""
    perf_receipt_server.stop_server(proc)


def _free_port():
    """Reserve an unused loopback TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_arm_round(url, model, prompts, draft, api_key):
    """Run all challenge prompts once on an arm and return aggregate tok/s and per-prompt results."""
    per_prompt, total_tokens, total_decode = {}, 0, 0.0
    for prompt in prompts:
        try:
            out = _stream_chat(url, model, prompt, draft, api_key=api_key)
        except urllib.error.HTTPError as e:
            try:
                reason = json.loads(e.read().decode("utf-8", errors="replace")).get("error", {}).get("message")
            except (ValueError, UnicodeDecodeError, OSError, AttributeError):
                reason = None
            if not (prompt.get("logprobs") and reason == LOGPROBS_REFUSAL):
                raise
            out = {"skipped": SKIP_REASON}
        per_prompt[prompt["id"]] = out
        if out.get("skipped"):
            continue
        total_tokens += out.get("tokens") or 0
        total_decode += max((out["wall_s"] - out["ttft_s"]), 1e-6)
    return {"agg_tok_s": round(total_tokens / max(total_decode, 1e-6), 3), "prompts": per_prompt}


def _abba_order(pairs):
    """Build mirrored ABBA round order for the requested number of mirrored pairs."""
    order = []
    for _ in range(pairs):
        order.extend(["base", "head", "head", "base"])
    return order


def _summary(base, head):
    """The summary a receipt states for its rounds: mean rates, gain and base-vs-base noise, to 3 places."""
    mb, mh, low = sum(base) / len(base), sum(head) / len(head), min(base)
    vals = (mb, mh, ((mh - mb) / max(mb, 1e-9)) * 100.0, ((max(base) - low) / max(low, 1e-9)) * 100.0)
    return {k: round(v, 3) for k, v in zip(("mean_base_tok_s", "mean_head_tok_s", "gain_pct", "base_noise_pct"), vals)}


def build_receipt(args):
    """Run warm-up, planted negative control, and mirrored ABBA rounds and return a canonical receipt."""
    pack, pack_sha = load_pack(args.pack)
    prompts = pack["prompts"]
    seeded = next((p for p in prompts if p.get("control_seed") is not None), None)
    if seeded is None:
        raise ValueError("prompt pack must declare a prompt with control_seed for negative control")
    order = _abba_order(args.pairs)
    rounds = []
    arm_latest = {}
    control = {}
    draft_check = None
    arms_cfg = {
        "base": (args.base_url, args.base_bin),
        "head": (args.head_url, args.head_bin),
    }
    def with_arm(arm_name, fn):
        url, binary = arms_cfg[arm_name]
        if url:
            return fn(url)
        proc, live_url = _start_server(binary, args.model, _free_port(), args.serve_arg)
        try:
            # One warm-up on prompts[0] (the pack's first measured prompt) so
            # every arm's fresh server is hot before fn starts timing;
            # _stream_chat consumes the stream to [DONE] before returning.
            assert prompts, "receipt prompt pack is empty"
            _stream_chat(live_url, args.served_model, prompts[0], args.draft, api_key=args.api_key)
            return fn(live_url)
        finally:
            _stop_server(proc)
    with_arm("base", lambda u: _stream_chat(u, args.served_model, prompts[0], args.draft, api_key=args.api_key))
    def run_control(u):
        a = _stream_chat(u, args.served_model, seeded, args.draft, seed_override=seeded["seed"], api_key=args.api_key)
        b = _stream_chat(u, args.served_model, seeded, args.draft, seed_override=seeded["control_seed"], api_key=args.api_key)
        return {"prompt_id": seeded["id"], "seed_a": seeded["seed"], "seed_b": seeded["control_seed"],
                "base_token_sha256": a["token_sha256"], "alt_token_sha256": b["token_sha256"],
                "diverged": bool(a["token_sha256"] and b["token_sha256"] and a["token_sha256"] != b["token_sha256"])}
    control = with_arm("base", run_control)
    if not control["diverged"]:
        raise RuntimeError("planted negative control failed: distinct seeds produced identical or missing token hashes")
    for idx, arm in enumerate(order):
        r = with_arm(arm, lambda u: _run_arm_round(u, args.served_model, prompts, args.draft, args.api_key))
        rounds.append({"index": idx, "arm": arm, "agg_tok_s": r["agg_tok_s"]})
        arm_latest[arm] = r["prompts"]
    if args.check_draft:
        plain = with_arm("head", lambda u: _stream_chat(u, args.served_model, prompts[0], False, api_key=args.api_key))
        drafted = arm_latest["head"][prompts[0]["id"]]
        draft_check = {"prompt_id": prompts[0]["id"], "plain_token_sha256": plain["token_sha256"],
                       "draft_token_sha256": drafted["token_sha256"],
                       "equal": bool(plain["token_sha256"] and plain["token_sha256"] == drafted["token_sha256"])}
    prompt_pairs = {}
    for p in prompts:
        pid = p["id"]
        b, h = arm_latest["base"][pid], arm_latest["head"][pid]
        if b.get("skipped") or h.get("skipped"):
            if not (b.get("skipped") and h.get("skipped")):
                raise RuntimeError(f"prompt {pid!r} was skipped on one arm only")
            prompt_pairs[pid] = {"base": {"skipped": b["skipped"]}, "head": {"skipped": h["skipped"]}}
            continue
        prompt_pairs[pid] = {
            "base": {k: b[k] for k in ("tokens", "prompt_tokens", "cached_tokens", "complete",
                                       "token_sha256", "output_sha256", "tok_s", "ttft_s")},
            "head": {k: h[k] for k in ("tokens", "prompt_tokens", "cached_tokens", "complete",
                                       "token_sha256", "output_sha256", "tok_s", "ttft_s")},
            "token_equal": bool(b["token_sha256"] and b["token_sha256"] == h["token_sha256"]),
        }
    receipt = {
        "schema": SCHEMA,
        "pack_id": pack["pack_id"],
        "pack_sha256": pack_sha,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "claim": args.claim,
        "git": {"base_sha": args.base_sha, "head_sha": args.head_sha},
        "environment": {
            "chip": args.chip,
            "os": platform.system().lower(),
            "arch": platform.machine().lower(),
            "checkpoint_id": args.checkpoint_id,
            "draft": bool(args.draft),
            "base_binary_sha256": sha256_file(args.base_bin) if args.base_bin else args.base_binary_sha256,
            "head_binary_sha256": sha256_file(args.head_bin) if args.head_bin else args.head_binary_sha256,
        },
        "control": control,
        "draft_check": draft_check,
        "order": order,
        "rounds": rounds,
        "summary": _summary(*([r["agg_tok_s"] for r in rounds if r["arm"] == arm] for arm in ("base", "head"))),
        "prompts": prompt_pairs,
        "exactness_sha256": exactness_digest(prompt_pairs),
    }
    receipt["receipt_sha256"] = receipt_digest(receipt)
    return receipt


def _skip_errors(pid, entry, is_logprobs):
    """A skip must be on both arms, identically, for a logprobs prompt, with that exact reason."""
    if not is_logprobs:
        return [f"prompt {pid!r} is not a logprobs prompt but the receipt skips it"]
    for arm in ("base", "head"):
        side = entry.get(arm) or {}
        if "skipped" not in side:
            return [f"prompt {pid!r} skipped on the {arm} arm only; the skip must be on both arms"]
        if side["skipped"] != SKIP_REASON:
            return [f"prompt {pid!r} skipped with a different reason on the {arm} arm: "
                    f"{side['skipped']!r}, expected {SKIP_REASON!r}"]
    return []


def _verify_ed25519(receipt_sha, sig_b64, pubkey_path):
    """Verify Ed25519 signature over SIGN_PREFIX + receipt_sha using openssl pkeyutl."""
    sig_bytes = base64.b64decode(sig_b64)
    with tempfile.TemporaryDirectory(prefix="tf-sig-") as td:
        msg_p, sig_p = Path(td) / "msg", Path(td) / "sig"
        msg_p.write_bytes(SIGN_PREFIX + receipt_sha.encode("ascii"))
        sig_p.write_bytes(sig_bytes)
        proc = subprocess.run(
            ["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(pubkey_path),
             "-rawin", "-in", str(msg_p), "-sigfile", str(sig_p)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        return proc.returncode == 0


def sign_receipt(receipt, key_path, signer):
    """Sign a verified receipt's receipt_sha256 with an Ed25519 private key via openssl pkeyutl."""
    rsha = receipt["receipt_sha256"]
    with tempfile.TemporaryDirectory(prefix="tf-sign-") as td:
        msg_p, sig_p = Path(td) / "msg", Path(td) / "sig"
        msg_p.write_bytes(SIGN_PREFIX + rsha.encode("ascii"))
        subprocess.run(
            ["openssl", "pkeyutl", "-sign", "-inkey", str(key_path),
             "-rawin", "-in", str(msg_p), "-out", str(sig_p)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        sig_b64 = base64.b64encode(sig_p.read_bytes()).decode("ascii")
    out = dict(receipt)
    out["attestation"] = {
        "signer": signer,
        "signed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sig_b64": sig_b64,
    }
    return out


RECEIPT_DIR = "docs/receipts/"


def receipt_only_after(measured_sha, pr_head, repo="."):
    """True when the PR head is the measured commit plus commits that only touch docs/receipts/.

    A receipt names the commit it measured; committing the receipt itself moves the PR head, so the head can never
    equal the measured commit. This accepts exactly that case: the measured commit is an ancestor of the head and every
    file changed after it is under docs/receipts/. Any code change after the measurement still fails.
    """
    import subprocess
    if not SHA40.fullmatch(str(measured_sha)) or not SHA40.fullmatch(str(pr_head)):
        return False
    git = ["git", "-C", repo]
    try:
        if subprocess.run(git + ["merge-base", "--is-ancestor", measured_sha, pr_head],
                          capture_output=True).returncode != 0:
            return False
        out = [x for x in subprocess.run(git + ["diff", "--name-only", "--no-renames", "-z", measured_sha, pr_head],
                                         capture_output=True, text=True, check=True).stdout.split("\0") if x]
    except (OSError, subprocess.CalledProcessError):
        return False
    return all(f.startswith(RECEIPT_DIR) for f in out)


def verify_receipt(receipt, pack_path=DEFAULT_PACK, expect_base=None, expect_head=None,
                   golden=None, require_golden=False, min_gain_pct=0.5, require_speedup=True,
                   pubkey_path=None, require_signed=False):
    """Validate receipt integrity, SHA pins, negative control, exactness, ABBA gain, golden hashes and signature."""
    errors = []
    if receipt.get("schema") != SCHEMA:
        errors.append(f"unsupported schema {receipt.get('schema')!r}; expected {SCHEMA}")
    try:
        raw_text = json.dumps(receipt, sort_keys=True, allow_nan=False)
    except ValueError:
        return ["receipt holds a non-finite number (NaN or Infinity)"], {"golden_checked": False, "signed": False}
    if leak := has_private_text(raw_text):
        errors.append(leak)
    pack, expected_pack_sha = load_pack(pack_path)
    if receipt.get("pack_sha256") != expected_pack_sha:
        errors.append("pack_sha256 does not match tools/receipt_prompts.json")
    if receipt.get("receipt_sha256") != receipt_digest(receipt):
        errors.append("receipt_sha256 mismatch (receipt payload was modified after generation)")
    git_info = receipt.get("git") or {}
    base_sha, head_sha = str(git_info.get("base_sha", "")), str(git_info.get("head_sha", ""))
    if not SHA40.fullmatch(base_sha) or not SHA40.fullmatch(head_sha):
        errors.append("git.base_sha and git.head_sha must be 40-char lowercase hex SHAs")
    if expect_base and base_sha != expect_base:
        errors.append(f"stale base_sha {base_sha[:12]} != expected merge-base {expect_base[:12]}")
    if expect_head and head_sha != expect_head and not receipt_only_after(head_sha, expect_head):
        errors.append(f"stale head_sha {head_sha[:12]} != expected PR head {expect_head[:12]}, and the commits "
                      "after it change more than docs/receipts/")
    ctrl = receipt.get("control") or {}
    ca, cb = str(ctrl.get("base_token_sha256", "")), str(ctrl.get("alt_token_sha256", ""))
    if not (ctrl.get("diverged") is True and SHA64.fullmatch(ca) and SHA64.fullmatch(cb) and ca != cb):
        errors.append("planted negative control did not prove distinct token_sha256 on distinct seeds")
    prompts = receipt.get("prompts") or {}
    expected_ids = [p["id"] for p in pack["prompts"]]
    logprobs_ids = {p["id"] for p in pack["prompts"] if p.get("logprobs")}
    for pid in expected_ids:
        entry = prompts.get(pid)
        if not isinstance(entry, dict):
            errors.append(f"missing challenge prompt {pid!r}")
            continue
        if (entry.get("base") or {}).get("skipped") or (entry.get("head") or {}).get("skipped"):
            errors.extend(_skip_errors(pid, entry, pid in logprobs_ids))
            continue
        b, h = entry.get("base") or {}, entry.get("head") or {}
        bsha, hsha = str(b.get("token_sha256", "")), str(h.get("token_sha256", ""))
        done = b.get("complete") is True and h.get("complete") is True
        if not (done and (b.get("tokens") or 0) > 0 and (h.get("tokens") or 0) > 0):
            errors.append(f"prompt {pid!r} incomplete or empty")
        if not (SHA64.fullmatch(bsha) and SHA64.fullmatch(hsha) and bsha == hsha):
            errors.append(f"prompt {pid!r} token_sha256 mismatch between base and head")
    all_prompts_present = all(isinstance(prompts.get(pid), dict) for pid in expected_ids)
    if all_prompts_present and receipt.get("exactness_sha256") != exactness_digest(prompts):
        errors.append("exactness_sha256 does not match prompt token_sha256 entries")
    dp = dc.get("plain_token_sha256") if isinstance(dc := receipt.get("draft_check"), dict) else None
    if dc is not None and not (isinstance(dp, str) and SHA64.fullmatch(dp) and dp == dc.get("draft_token_sha256") and dc.get("equal") is True):
        errors.append("draft_check failed: drafted tokens differed from plain")
    order, rounds, s = receipt.get("order") or [], receipt.get("rounds") or [], receipt.get("summary")
    if len(order) < 4 or len(order) % 4 != 0 or order != _abba_order(len(order) // 4):
        errors.append("round order must be mirrored ABBA (['base', 'head', 'head', 'base'] repeated)")
    elif len(rounds) != len(order) or [r.get("arm") for r in rounds] != order:
        errors.append("rounds entries do not match declared mirrored ABBA order")
    else:
        base_rates = [float(r["agg_tok_s"]) for r in rounds if r["arm"] == "base"]
        head_rates = [float(r["agg_tok_s"]) for r in rounds if r["arm"] == "head"]
        if not all(math.isfinite(x) and x > 0 for x in base_rates + head_rates):
            errors.append("all round agg_tok_s measurements must be finite and positive")
        else:
            want = _summary(base_rates, head_rates)
            if not isinstance(s, dict) or any(isinstance(s.get(k), bool) or s.get(k) != v for k, v in want.items()):
                errors.append("summary does not match the rounds' agg_tok_s measurements")
            noise_pct = ((max(base_rates) - min(base_rates)) / max(min(base_rates), 1e-9)) * 100.0
            gain_pct = ((sum(head_rates) / len(head_rates) - sum(base_rates) / len(base_rates))
                        / (sum(base_rates) / len(base_rates))) * 100.0
            if require_speedup:
                for i in range(0, len(rounds), 4):
                    b1, h1, h2, b2 = [float(rounds[i + j]["agg_tok_s"]) for j in range(4)]
                    if h1 <= b1 or h2 <= b2:
                        errors.append(f"ABBA pair {i // 4} did not beat base in both mirrored arms")
                floor = max(noise_pct, min_gain_pct)
                if gain_pct <= floor:
                    errors.append(f"mean speedup {gain_pct:.2f}% does not exceed noise/min floor {floor:.2f}%")
    ckpt = (receipt.get("environment") or {}).get("checkpoint_id", "")
    golden_checked = False
    if golden and ckpt in golden:
        golden_checked = True
        expected_map = golden[ckpt]
        for pid, want in expected_map.items():
            got = ((prompts.get(pid) or {}).get("head") or {}).get("token_sha256")
            if got != want:
                errors.append(f"golden token_sha256 mismatch on {ckpt}:{pid}")
    elif require_golden:
        errors.append(f"no golden token_sha256 reference configured for checkpoint {ckpt!r}")
    att = receipt.get("attestation")
    verified_sig = False
    if require_signed and not att:
        errors.append("signed hardware attestation required but missing")
    if require_signed and not pubkey_path:
        errors.append("signed hardware attestation requested without --pubkey")
    if att and pubkey_path:
        if _verify_ed25519(receipt.get("receipt_sha256", ""), att.get("sig_b64", ""), pubkey_path):
            verified_sig = True
        else:
            errors.append("Ed25519 hardware attestation signature failed verification")
    return errors, {"golden_checked": golden_checked, "signed": verified_sig}


def format_markdown(receipt):
    """Render a concise PR-ready summary block for a performance receipt."""
    s = receipt["summary"]
    env = receipt["environment"]
    g = receipt["git"]
    lines = [
        f"### Performance Receipt (`{receipt['receipt_sha256'][:16]}`)",
        f"- Claim: {receipt['claim']}",
        f"- Base `{g['base_sha'][:12]}` vs Head `{g['head_sha'][:12]}` | Chip: `{env['chip']}` (`{env['os']}/{env['arch']}`) | Checkpoint: `{env['checkpoint_id']}`",
        f"- Speedup: **{s['gain_pct']:+.2f}%** (`{s['mean_base_tok_s']} -> {s['mean_head_tok_s']} tok/s`, base-vs-base noise `{s['base_noise_pct']:.2f}%`, order `{','.join(receipt['order'])}`)",
        f"- Exactness hash: `{receipt['exactness_sha256']}` | Receipt hash: `{receipt['receipt_sha256']}`",
    ]
    return "\n".join(lines) + "\n"

def _git_sha(ref):
    """Resolve a local git ref to a 40-char SHA."""
    return subprocess.run(["git", "rev-parse", ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, check=True).stdout.strip()

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run_p = sub.add_parser("run", help="run mirrored ABBA benchmark + exactness hash receipt")
    run_p.add_argument("--base-url", help="already-running base server URL")
    run_p.add_argument("--head-url", help="already-running head server URL")
    run_p.add_argument("--base-bin", help="path to base tensorfold-native binary")
    run_p.add_argument("--head-bin", help="path to head tensorfold-native binary")
    run_p.add_argument("--model", help="local checkpoint path (required with --base-bin/--head-bin)")
    run_p.add_argument("--served-model", default="local-model", help="model name in /v1/chat/completions")
    run_p.add_argument("--checkpoint-id", required=True, help="public checkpoint repo@revision identifier")
    run_p.add_argument("--chip", required=True, help="public GPU/chip identifier (e.g. rtx-5090, gb10, apple-m5)")
    run_p.add_argument("--claim", required=True, help="one-sentence falsifiable speedup claim")
    run_p.add_argument("--base-sha", help="40-char base commit SHA (defaults to merge-base with origin/main)")
    run_p.add_argument("--head-sha", help="40-char head commit SHA (defaults to HEAD)")
    run_p.add_argument("--base-binary-sha256", default="", help="base binary SHA-256 when using --base-url")
    run_p.add_argument("--head-binary-sha256", default="", help="head binary SHA-256 when using --head-url")
    run_p.add_argument("--pairs", type=int, default=1, help="number of ABBA 4-round blocks (default: 1)")
    run_p.add_argument("--draft", action="store_true", help="enable speculative drafting on requests")
    run_p.add_argument("--check-draft", action="store_true", help="also verify drafted == plain on head")
    run_p.add_argument("--serve-arg", action="append", default=[], help="extra argument passed to tensorfold-native serve")
    run_p.add_argument("--api-key", default="", help="optional Bearer key for already-running servers")
    run_p.add_argument("--pack", default=str(DEFAULT_PACK), help="challenge prompt pack JSON path")
    run_p.add_argument("--out", required=True, help="output path for canonical receipt JSON")
    ver_p = sub.add_parser("verify", help="verify receipt hashes, SHAs, ABBA speedup, golden hashes and signature")
    ver_p.add_argument("receipt", help="path to receipt JSON")
    ver_p.add_argument("--pack", default=str(DEFAULT_PACK), help="challenge prompt pack JSON path")
    ver_p.add_argument("--expect-base", help="required 40-char base SHA")
    ver_p.add_argument("--expect-head", help="required 40-char head SHA")
    ver_p.add_argument("--golden-json", help="JSON file mapping checkpoint_id -> {prompt_id: token_sha256}")
    ver_p.add_argument("--golden-env", default="TF_GOLDEN_TOKEN_HASHES", help="env var holding golden hash JSON")
    ver_p.add_argument("--require-golden", action="store_true", help="fail if checkpoint is absent from golden map")
    ver_p.add_argument("--min-gain-pct", type=float, default=0.5, help="minimum required speedup percent (default: 0.5)")
    ver_p.add_argument("--allow-no-speedup", action="store_true", help="verify exactness/integrity without speedup floor")
    ver_p.add_argument("--pubkey", help="Ed25519 public key PEM to verify hardware attestation")
    ver_p.add_argument("--require-signed", action="store_true", help="require a valid Ed25519 hardware attestation")
    sign_p = sub.add_parser("sign", help="sign a verified receipt with a maintainer Ed25519 private key")
    sign_p.add_argument("receipt", help="path to receipt JSON")
    sign_p.add_argument("--key", required=True, help="Ed25519 private key PEM path")
    sign_p.add_argument("--signer", default="tensorfold-hw-ci", help="public signer label")
    sign_p.add_argument("--out", help="output path (defaults to overwriting receipt in place)")
    import perf_receipt_multi as prm; prm.add_subparsers(sub)
    args = parser.parse_args(argv)
    if (rc := prm.dispatch(args)) is not None: return rc
    if args.cmd == "run":
        if not ((args.base_url and args.head_url) or (args.base_bin and args.head_bin and args.model)):
            parser.error("supply either (--base-url and --head-url) or (--base-bin, --head-bin and --model)")
        perf_receipt_server.check_cli_args(parser, args.serve_arg)
        args.base_sha = args.base_sha or subprocess.run(
            ["git", "merge-base", "origin/main", "HEAD"], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        args.head_sha = args.head_sha or _git_sha("HEAD")
        receipt = build_receipt(args)
        Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(format_markdown(receipt))
        return 0
    try:
        receipt = load_json(args.receipt)
    except ValueError as err:
        print(f"ERROR: {args.receipt}: {err}", file=sys.stderr)
        return 1
    if args.cmd == "verify":
        golden = None
        if args.golden_json:
            golden = json.loads(Path(args.golden_json).read_text(encoding="utf-8"))
        elif os.environ.get(args.golden_env, "").strip():
            golden = json.loads(os.environ[args.golden_env])
        errors, meta = verify_receipt(
            receipt, pack_path=args.pack, expect_base=args.expect_base, expect_head=args.expect_head,
            golden=golden, require_golden=args.require_golden, min_gain_pct=args.min_gain_pct,
            require_speedup=not args.allow_no_speedup, pubkey_path=args.pubkey, require_signed=args.require_signed,
        )
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        if errors:
            print(f"FAIL perf-receipt ({len(errors)} error(s))")
            return 1
        print(f"PASS perf-receipt {receipt['receipt_sha256'][:16]} "
              f"(golden={'yes' if meta['golden_checked'] else 'no'}, signed={'yes' if meta['signed'] else 'no'})")
        return 0
    errors, _ = verify_receipt(receipt, require_speedup=False)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    signed = sign_receipt(receipt, args.key, args.signer)
    Path(args.out or args.receipt).write_text(json.dumps(signed, indent=2) + "\n", encoding="utf-8")
    print(f"SIGNED perf-receipt {signed['receipt_sha256'][:16]} by {args.signer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
