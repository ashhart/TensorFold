"""Fast smoke tests for the 5-minute exact agent hibernation demo pack."""
import hashlib
import json
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEMO_SH = ROOT / "examples/agent-hibernation/demo.sh"
TINY_GGUF_PY = ROOT / "examples/agent-hibernation/make_tiny_gguf.py"
DEMO_PY = ROOT / "tools/demo_agent_hibernation.py"
DEMO_DOC = ROOT / "docs/agent-hibernation-demo.md"
REF_DOC = ROOT / "docs/agent-hibernation.md"
QUICKSTART_DOC = ROOT / "docs/quickstart.md"
SESSION_CMD_ZIG = ROOT / "zig/src/cli/session_cmd.zig"
SESSION_FORK_ZIG = ROOT / "zig/src/cli/session_fork_cmd.zig"


def _extract_zig_fn_flags(path: Path, fn_name: str) -> set[str]:
    """Extract CLI --flag literals handled by a specific Zig handler function."""
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"^(?:pub\s+)?fn\s+{re.escape(fn_name)}\b", text, flags=re.MULTILINE)
    assert match is not None, f"missing {fn_name} in {path}"
    nxt = re.search(r"^(?:pub\s+)?fn\s+", text[match.end() :], flags=re.MULTILINE)
    body = text[match.start() : (match.end() + nxt.start()) if nxt else len(text)]
    return set(re.findall(r'std\.mem\.eql\(u8,\s*arg,\s*"(--[a-z0-9-]+)"\)', body))


def _extract_zig_subcommand_flags() -> dict[str, set[str]]:
    """Map each `session <sub>` subcommand to the CLI flags accepted by Zig."""
    return {
        "freeze": _extract_zig_fn_flags(SESSION_CMD_ZIG, "runFreeze"),
        "thaw": _extract_zig_fn_flags(SESSION_CMD_ZIG, "runThaw"),
        "fork": _extract_zig_fn_flags(SESSION_FORK_ZIG, "runFork"),
        "control": _extract_zig_fn_flags(SESSION_FORK_ZIG, "runControl"),
        "verify": _extract_zig_fn_flags(SESSION_FORK_ZIG, "runVerify"),
    }


def _make_stub_binary(tmp_path: Path, subcmd_flags: dict[str, set[str]], log_path: Path) -> Path:
    """Create a tiny deterministic fake tensorfold-native executable for demo.sh orchestration tests."""
    stub = tmp_path / "fake-tensorfold-native"
    valid_flags_json = json.dumps({sub: sorted(flags) for sub, flags in subcmd_flags.items()})
    log_path_json = json.dumps(str(log_path))
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import hashlib, json, pathlib, sys\n"
        f"VALID_FLAGS = {{k: set(v) for k, v in json.loads({valid_flags_json!r}).items()}}\n"
        f"LOG_PATH = pathlib.Path({log_path_json})\n"
        "args = sys.argv[1:]\n"
        "sub = args[1] if len(args) > 1 else ''\n"
        "def finish(rc):\n"
        "    with LOG_PATH.open('a', encoding='utf-8') as fh:\n"
        "        fh.write(json.dumps({'sub': sub, 'args': args[2:], 'returncode': rc}) + '\\n')\n"
        "    sys.exit(rc)\n"
        "if len(args) < 2 or args[0] != 'session' or sub not in VALID_FLAGS:\n"
        "    print(f'unexpected args: {args}', file=sys.stderr)\n"
        "    finish(2)\n"
        "allowed = VALID_FLAGS[sub]\n"
        "i = 2\n"
        "while i < len(args):\n"
        "    tok = args[i]\n"
        "    if not tok.startswith('--') or tok not in allowed or i + 1 >= len(args):\n"
        "        print(f'tensorfold session {sub}: unknown flag {tok!r}', file=sys.stderr)\n"
        "        finish(2)\n"
        "    i += 2\n"
        "def opts(flag):\n"
        "    return [args[j + 1] for j in range(2, len(args) - 1, 2) if args[j] == flag]\n"
        "def opt(flag, default=None):\n"
        "    vals = opts(flag)\n"
        "    return vals[-1] if vals else default\n"
        "def h(toks):\n"
        "    return hashlib.sha256(b''.join(t.to_bytes(4, 'little') for t in toks)).hexdigest()\n"
        "if sub == 'control':\n"
        "    extra = opt('--extra-prompt', '')\n"
        "    seed = int(opt('--seed', '0'))\n"
        "    base = 100 + (seed % 17) + (len(extra) % 23)\n"
        "    pref = [10, 11, 12, 13]\n"
        "    cont = [base + j for j in range(4)]\n"
        "    print(json.dumps({'action': 'control', 'continuation_hash': h(cont), 'prefix_tokens': pref, 'continuation_tokens': cont, 'continuation_text': 'ok'}))\n"
        "    finish(0)\n"
        "elif sub == 'freeze':\n"
        "    out = pathlib.Path(opt('--out'))\n"
        "    seed = int(opt('--seed', '0'))\n"
        "    payload = json.dumps({'seed': seed}).encode()\n"
        "    out.write_bytes(b'TFSN' + payload)\n"
        "    print(json.dumps({\n"
        "        'action': 'freeze', 'model_digest': 'a' * 64, 'contract_digest': 'b' * 64,\n"
        "        'prompt_hash': 'c' * 64, 'state_hash': 'd' * 64, 'tfsnap_sha256': hashlib.sha256(out.read_bytes()).hexdigest(),\n"
        "        'tfsnap_path': str(out), 'prompt_tokens': 8, 'prefix_generated_tokens': 4,\n"
        "        'prefix_tokens': [10, 11, 12, 13], 'prefix_text': 'ok',\n"
        "        'uncompressed_bytes': 4096, 'compressed_tfsnap_bytes': 2048, 'compression_ratio': 2.0,\n"
        "        'freeze_ms': 1.250, 'kv_pages': 1, 'exp_pack_pages': 1, 'rle_pages': 0, 'raw_pages': 0,\n"
        "    }))\n"
        "    finish(0)\n"
        "elif sub == 'thaw':\n"
        "    meta = json.loads(pathlib.Path(opt('--in')).read_bytes()[4:].decode())\n"
        "    base = 100 + (meta['seed'] % 17)\n"
        "    cont = [base + j for j in range(4)]\n"
        "    ch = h(cont)\n"
        "    exact = (opt('--control-hash') in (None, ch))\n"
        "    rcpt = {'exact_match': exact, 'continuation_hash': ch, 'signature': 'sig-ok', 'branch_id': 0}\n"
        "    if opt('--receipt'):\n"
        "        pathlib.Path(opt('--receipt')).write_text(json.dumps(rcpt))\n"
        "    print(json.dumps({'action': 'thaw', 'state_hash': 'd' * 64, 'continuation_hash': ch, 'exact_match': exact, 'thaw_ms': 0.750, 'continuation_tokens': cont, 'continuation_text': 'ok', 'tool_state': '', 'receipt': rcpt}))\n"
        "    finish(0 if exact else 1)\n"
        "elif sub == 'fork':\n"
        "    branches = opts('--branch')\n"
        "    ctrls = opts('--control-hash')\n"
        "    pref = opt('--receipt-prefix')\n"
        "    out_br = []\n"
        "    for idx, (bp, want) in enumerate(zip(branches, ctrls), start=1):\n"
        "        base = 100 + (len(bp) % 23)\n"
        "        cont = [base + j for j in range(4)]\n"
        "        ch = h(cont)\n"
        "        rcpt = {'exact_match': ch == want, 'continuation_hash': ch, 'signature': 'sig-ok', 'branch_id': idx}\n"
        "        pathlib.Path(f'{pref}-{idx}.json').write_text(json.dumps(rcpt))\n"
        "        out_br.append({'branch_id': idx, 'shared_prefix_pages': 2, 'fork_ms': 0.050, 'continuation_hash': ch, 'exact_match': ch == want, 'continuation_tokens': cont, 'continuation_text': 'ok', 'receipt': rcpt})\n"
        "    print(json.dumps({'action': 'fork', 'parent_state_hash': 'd' * 64, 'shared_prefix_pages': 2, 'root_thaw_ms': 0.800, 'branches': out_br, 'all_exact_match': all(b['exact_match'] for b in out_br)}))\n"
        "    finish(0)\n"
        "elif sub == 'verify':\n"
        "    rcpt = json.loads(pathlib.Path(opt('--receipt')).read_text())\n"
        "    if not rcpt.get('exact_match'):\n"
        "        print('tampered receipt', file=sys.stderr)\n"
        "        finish(1)\n"
        "    print(json.dumps({'action': 'verify', 'valid': True, 'exact_match': True, 'branch_id': rcpt.get('branch_id', 0), 'continuation_hash': rcpt['continuation_hash'], 'public_key': 'e' * 64}))\n"
        "    finish(0)\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return stub


def test_demo_script_syntax_permissions_and_help():
    assert DEMO_SH.is_file()
    assert DEMO_SH.stat().st_mode & stat.S_IXUSR, "demo.sh must be executable"
    syntax = subprocess.run(["bash", "-n", str(DEMO_SH)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr
    help_run = subprocess.run([str(DEMO_SH), "--help"], capture_output=True, text=True)
    assert help_run.returncode == 0, help_run.stderr
    for flag in ("--binary", "--model", "--synthetic", "--prefix-tokens", "--cont-tokens", "--skip-http", "--out-dir", "--json-out"):
        assert flag in help_run.stdout


def test_demo_flags_match_zig_session_cli():
    subcmd_flags = _extract_zig_subcommand_flags()
    assert {"--model", "--prompt", "--prefix", "--steps", "--extra-prompt"} <= subcmd_flags["control"]
    assert {"--model", "--prompt", "--steps", "--out", "--tool-state", "--key", "--rev"} <= subcmd_flags["freeze"]
    assert {"--model", "--in", "--steps", "--control-hash", "--freeze-ms", "--receipt", "--key", "--rev"} <= subcmd_flags["thaw"]
    assert {"--model", "--in", "--steps", "--branch", "--control-hash", "--receipt-prefix", "--key", "--rev"} <= subcmd_flags["fork"]
    assert {"--receipt", "--tfsnap"} <= subcmd_flags["verify"]

    demo_text = DEMO_SH.read_text(encoding="utf-8")
    for sub in ("control", "freeze", "thaw", "fork", "verify"):
        assert f"session {sub}" in demo_text, f"demo.sh missing session {sub}"

    cmds = re.findall(r'"\$BINARY"\s+session\s+(control|freeze|thaw|fork|verify)((?:\\\n|[^\n])+)', demo_text)
    assert len(cmds) >= 12, f"expected >= 12 session commands in demo.sh, got {len(cmds)}"
    checked_flags = 0
    for sub, cmd_body in cmds:
        flags = re.findall(r"(?:^|\s)(--[^\s\"'\\]+)", cmd_body)
        assert flags, f"session {sub} invocation matched zero flags: {cmd_body!r}"
        for flag in flags:
            assert flag in subcmd_flags[sub], f"demo.sh passes unknown session {sub} flag {flag}"
            checked_flags += 1
    assert checked_flags >= 40, f"expected >= 40 checked flags, got {checked_flags}"


def test_make_tiny_gguf_is_deterministic_and_valid_v3(tmp_path):
    assert TINY_GGUF_PY.is_file()
    out1 = tmp_path / "a.gguf"
    out2 = tmp_path / "b.gguf"
    for out in (out1, out2):
        proc = subprocess.run([sys.executable, str(TINY_GGUF_PY), "--out", str(out)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
    b1, b2 = out1.read_bytes(), out2.read_bytes()
    assert b1 == b2, "synthetic GGUF generation must be byte-deterministic"
    assert hashlib.sha256(b1).hexdigest() == hashlib.sha256(b2).hexdigest()
    assert b1[:4] == b"GGUF"
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", b1, 4)
    assert version == 3
    assert n_tensors == 21
    assert n_kv == 15
    assert b"general.architecture" in b1 and b"tokenizer.ggml.tokens" in b1 and b"<|eos|>" in b1
    assert len(b1) == 77952
    assert hashlib.sha256(b1).hexdigest() == "cedec345056ea698018319668b4ca714d552fefbb3f8c00449faf0d0557f902c"


def test_demo_script_orchestration_end_to_end_with_stub(tmp_path):
    log_path = tmp_path / "stub-invocations.jsonl"
    stub = _make_stub_binary(tmp_path, _extract_zig_subcommand_flags(), log_path)
    out_dir = tmp_path / "artifacts"
    json_out = tmp_path / "proof.json"
    proc = subprocess.run(
        [str(DEMO_SH), "--binary", str(stub), "--synthetic", "--skip-http", "--out-dir", str(out_dir), "--json-out", str(json_out)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "TensorFold Exact Agent Hibernation Demo — PASS" in proc.stdout
    assert "v1.5.0" in proc.stdout
    assert "CPU dense-GQA GGUF" in proc.stdout
    summary = json.loads(json_out.read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["greedy_exact_match"] is True
    assert summary["seeded_exact_match"] is True
    assert summary["fork_4way_all_exact"] is True
    assert summary["fork_receipts_verified"] == 4
    assert summary["tamper_rejected"] is True
    assert (out_dir / "summary.json").is_file()

    tamper_out = out_dir / "tamper-out.txt"
    assert tamper_out.is_file(), "Stage 5 tamper check did not write tamper-out.txt"
    assert "tampered receipt" in tamper_out.read_text(encoding="utf-8")

    invocations = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tamper_calls = [
        call
        for call in invocations
        if call["sub"] == "verify"
        and call["returncode"] == 1
        and any(arg.endswith("tampered-receipt.json") for arg in call["args"])
    ]
    assert len(tamper_calls) == 1, f"expected 1 failing tampered verify call, got {tamper_calls}"
    assert all(call["returncode"] == 0 for call in invocations if call not in tamper_calls)
    assert {"control", "freeze", "thaw", "fork", "verify"} <= {call["sub"] for call in invocations}

    bad_flag = subprocess.run([str(stub), "session", "thaw", "--control-bogus", "deadbeef"], capture_output=True, text=True)
    assert bad_flag.returncode != 0


def test_demo_docs_linked_and_honest_scope():
    assert DEMO_DOC.is_file() and DEMO_PY.is_file()
    demo_doc = DEMO_DOC.read_text(encoding="utf-8")
    assert "CPU dense-GQA GGUF" in demo_doc
    assert "v1.5.0" in demo_doc
    assert "examples/agent-hibernation/demo.sh" in demo_doc
    assert "agent-hibernation-demo.md" in REF_DOC.read_text(encoding="utf-8")
    assert "agent-hibernation-demo.md" in QUICKSTART_DOC.read_text(encoding="utf-8")

    link_proc = subprocess.run([sys.executable, str(ROOT / "tools/doc_links.py")], cwd=ROOT, capture_output=True, text=True)
    assert link_proc.returncode == 0, link_proc.stdout + link_proc.stderr
