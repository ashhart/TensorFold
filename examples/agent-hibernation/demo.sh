#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

BINARY=""
MODEL=""
SYNTHETIC=0
PROMPT="Explain deterministic checkpoints in systems engineering:"
PREFIX_TOKENS=8
CONT_TOKENS=16
SEED=20261225
TEMPERATURE=0.8
PORT=18425
REV=""
SKIP_HTTP=0
OUT_DIR=""
JSON_OUT=""

usage() {
  cat <<'EOF'
Usage: demo.sh [options]

Reproducible 5-minute proof of TensorFold Exact Agent Hibernation (.tfsnap),
O(1) COW 4-way fork, and Ed25519-signed continuation receipts.

Options:
  --binary PATH         Path to tensorfold-native (or tensorfold) binary
  --model FILE.gguf     Local dense GQA GGUF model (llama, mistral, qwen2, qwen3)
  --synthetic           Generate a deterministic tiny dense GGUF (default if --model omitted)
  --prompt TEXT         Initial prompt text
  --prefix-tokens N     Mid-stream tokens generated before freeze (default: 8)
  --cont-tokens M       Continuation tokens generated after thaw (default: 16)
  --seed N              Deterministic seed for T>0 sampling proof (default: 20261225)
  --temperature F       Temperature for T>0 sampling proof (default: 0.8)
  --port P              Loopback port for live HTTP SIGKILL proof (default: 18425)
  --rev STR             Code revision embedded in signed receipts (default: git short HEAD or dev)
  --skip-http           Skip live HTTP server SIGKILL stage (CLI proofs only)
  --out-dir DIR         Keep .tfsnap files, receipts, and summary.json in DIR
  --json-out FILE       Write machine-readable JSON proof bundle to FILE
  -h, --help            Show this help message and exit
EOF
}

need_val() {
  if [ "$2" -lt 2 ] || [ -z "${3:-}" ]; then
    echo "error: option '$1' requires a value" >&2
    exit 2
  fi
}

while [ $# -gt 0 ]; do
  case "$1" in
    --binary)        need_val "$1" "$#" "${2:-}"; BINARY="$2"; shift 2 ;;
    --model)         need_val "$1" "$#" "${2:-}"; MODEL="$2"; shift 2 ;;
    --synthetic)     SYNTHETIC=1; shift ;;
    --prompt)        need_val "$1" "$#" "${2:-}"; PROMPT="$2"; shift 2 ;;
    --prefix-tokens) need_val "$1" "$#" "${2:-}"; PREFIX_TOKENS="$2"; shift 2 ;;
    --cont-tokens)   need_val "$1" "$#" "${2:-}"; CONT_TOKENS="$2"; shift 2 ;;
    --seed)          need_val "$1" "$#" "${2:-}"; SEED="$2"; shift 2 ;;
    --temperature)   need_val "$1" "$#" "${2:-}"; TEMPERATURE="$2"; shift 2 ;;
    --port)          need_val "$1" "$#" "${2:-}"; PORT="$2"; shift 2 ;;
    --rev)           need_val "$1" "$#" "${2:-}"; REV="$2"; shift 2 ;;
    --skip-http)     SKIP_HTTP=1; shift ;;
    --out-dir)       need_val "$1" "$#" "${2:-}"; OUT_DIR="$2"; shift 2 ;;
    --json-out)      need_val "$1" "$#" "${2:-}"; JSON_OUT="$2"; shift 2 ;;
    -h|--help)       usage; exit 0 ;;
    *)               echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v python3 >/dev/null 2>&1; then
  echo "error: python3 is required" >&2
  exit 1
fi

if [ -z "$BINARY" ]; then
  if [ -x "$REPO_ROOT/zig-out/native-cpu/bin/tensorfold-native" ]; then
    BINARY="$REPO_ROOT/zig-out/native-cpu/bin/tensorfold-native"
  elif command -v tensorfold-native >/dev/null 2>&1; then
    BINARY="$(command -v tensorfold-native)"
  elif command -v tensorfold >/dev/null 2>&1; then
    BINARY="$(command -v tensorfold)"
  else
    echo "error: tensorfold-native binary not found." >&2
    echo "Build it with: zig build native-cpu" >&2
    echo "Or pass:       --binary /path/to/tensorfold-native" >&2
    exit 1
  fi
fi

if [ ! -x "$BINARY" ]; then
  echo "error: binary is not executable: $BINARY" >&2
  exit 1
fi

if [ -z "$REV" ]; then
  if command -v git >/dev/null 2>&1 && git -C "$REPO_ROOT" rev-parse --short HEAD >/dev/null 2>&1; then
    REV="$(git -C "$REPO_ROOT" rev-parse --short HEAD)"
  else
    REV="dev"
  fi
fi

SERVER_PID=""
TEMP_WORK=""
cleanup() {
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill -9 "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [ -n "$TEMP_WORK" ] && [ -d "$TEMP_WORK" ]; then
    rm -rf "$TEMP_WORK"
  fi
}
trap cleanup EXIT

if [ -n "$OUT_DIR" ]; then
  mkdir -p "$OUT_DIR"
  WORK="$(cd "$OUT_DIR" && pwd)"
else
  TEMP_WORK="$(mktemp -d -t tf-hibernate-demo.XXXXXX)"
  WORK="$TEMP_WORK"
fi

if [ -n "$MODEL" ] && [ "$SYNTHETIC" -eq 1 ]; then
  echo "error: pass either --model FILE.gguf or --synthetic, not both" >&2
  exit 2
fi

MODEL_MODE="checkpoint"
if [ -z "$MODEL" ]; then
  SYNTHETIC=1
fi
if [ "$SYNTHETIC" -eq 1 ]; then
  MODEL_MODE="synthetic"
  MODEL="$WORK/tiny-llama-demo.gguf"
  echo "[setup] Generating deterministic tiny dense GQA GGUF at $MODEL"
  python3 "$SCRIPT_DIR/make_tiny_gguf.py" --out "$MODEL"
elif [ ! -f "$MODEL" ]; then
  echo "error: model file not found: $MODEL" >&2
  exit 1
fi

KEY="$WORK/demo-ed25519.key"

json_field() {
  python3 -c 'import json, sys; f = open(sys.argv[1], encoding="utf-8", errors="replace"); d = json.load(f); f.close(); print(d[sys.argv[2]])' "$1" "$2"
}

echo ""
echo "=== Stage 1/5: Greedy (T=0) Freeze -> Exit -> Fresh-Process Thaw -> Verify ==="
"$BINARY" session control \
  --model "$MODEL" --prompt "$PROMPT" --prefix "$PREFIX_TOKENS" --steps "$CONT_TOKENS" \
  > "$WORK/greedy-control.json"
GREEDY_CTRL_HASH="$(json_field "$WORK/greedy-control.json" continuation_hash)"

"$BINARY" session freeze \
  --model "$MODEL" --prompt "$PROMPT" --steps "$PREFIX_TOKENS" \
  --out "$WORK/greedy.tfsnap" \
  --tool-state '{"mode":"greedy","pending_tool":"repo_search"}' \
  --key "$KEY" --rev "$REV" \
  > "$WORK/greedy-freeze.json"
GREEDY_FREEZE_MS="$(json_field "$WORK/greedy-freeze.json" freeze_ms)"

"$BINARY" session thaw \
  --model "$MODEL" --in "$WORK/greedy.tfsnap" --steps "$CONT_TOKENS" \
  --control-hash "$GREEDY_CTRL_HASH" --freeze-ms "$GREEDY_FREEZE_MS" \
  --receipt "$WORK/greedy-receipt.json" --key "$KEY" --rev "$REV" \
  > "$WORK/greedy-thaw.json"

"$BINARY" session verify \
  --receipt "$WORK/greedy-receipt.json" --tfsnap "$WORK/greedy.tfsnap" \
  > "$WORK/greedy-verify.json"

echo "=== Stage 2/5: Seeded (T=$TEMPERATURE, seed=$SEED) Freeze -> Exit -> Thaw -> Verify ==="
"$BINARY" session control \
  --model "$MODEL" --prompt "$PROMPT" --prefix "$PREFIX_TOKENS" --steps "$CONT_TOKENS" \
  --temperature "$TEMPERATURE" --seed "$SEED" --top-k 20 --top-p 0.95 \
  > "$WORK/seeded-control.json"
SEEDED_CTRL_HASH="$(json_field "$WORK/seeded-control.json" continuation_hash)"

"$BINARY" session freeze \
  --model "$MODEL" --prompt "$PROMPT" --steps "$PREFIX_TOKENS" \
  --out "$WORK/seeded.tfsnap" \
  --temperature "$TEMPERATURE" --seed "$SEED" --top-k 20 --top-p 0.95 \
  --tool-state '{"mode":"seeded","pending_tool":"repo_search"}' \
  --key "$KEY" --rev "$REV" \
  > "$WORK/seeded-freeze.json"
SEEDED_FREEZE_MS="$(json_field "$WORK/seeded-freeze.json" freeze_ms)"

"$BINARY" session thaw \
  --model "$MODEL" --in "$WORK/seeded.tfsnap" --steps "$CONT_TOKENS" \
  --control-hash "$SEEDED_CTRL_HASH" --freeze-ms "$SEEDED_FREEZE_MS" \
  --receipt "$WORK/seeded-receipt.json" --key "$KEY" --rev "$REV" \
  > "$WORK/seeded-thaw.json"

"$BINARY" session verify \
  --receipt "$WORK/seeded-receipt.json" --tfsnap "$WORK/seeded.tfsnap" \
  > "$WORK/seeded-verify.json"

echo "=== Stage 3/5: 4-Way O(1) COW Fork from One .tfsnap + 4x Ed25519 Verify ==="
BRANCH_1=" Answer in one sentence about orbital mechanics:"
BRANCH_2=" Answer in one sentence about prime numbers:"
BRANCH_3=" Answer in one sentence about lossless compression:"
BRANCH_4=" Answer in one sentence about cryptographic signatures:"

idx=1
for bp in "$BRANCH_1" "$BRANCH_2" "$BRANCH_3" "$BRANCH_4"; do
  "$BINARY" session control \
    --model "$MODEL" --prompt "$PROMPT" --prefix "$PREFIX_TOKENS" \
    --extra-prompt "$bp" --steps "$CONT_TOKENS" \
    > "$WORK/fork-control-$idx.json"
  idx=$((idx + 1))
done

C1="$(json_field "$WORK/fork-control-1.json" continuation_hash)"
C2="$(json_field "$WORK/fork-control-2.json" continuation_hash)"
C3="$(json_field "$WORK/fork-control-3.json" continuation_hash)"
C4="$(json_field "$WORK/fork-control-4.json" continuation_hash)"

"$BINARY" session fork \
  --model "$MODEL" --in "$WORK/greedy.tfsnap" --steps "$CONT_TOKENS" \
  --freeze-ms "$GREEDY_FREEZE_MS" --receipt-prefix "$WORK/fork-receipt" \
  --key "$KEY" --rev "$REV" \
  --branch "$BRANCH_1" --control-hash "$C1" \
  --branch "$BRANCH_2" --control-hash "$C2" \
  --branch "$BRANCH_3" --control-hash "$C3" \
  --branch "$BRANCH_4" --control-hash "$C4" \
  > "$WORK/fork.json"

for idx in 1 2 3 4; do
  "$BINARY" session verify \
    --receipt "$WORK/fork-receipt-$idx.json" --tfsnap "$WORK/greedy.tfsnap" \
    > "$WORK/fork-verify-$idx.json"
done

if [ "$SKIP_HTTP" -eq 0 ]; then
  echo "=== Stage 4/5: Live HTTP Server Freeze -> SIGKILL (PID1) -> Fresh Server (PID2) Thaw ==="
  wait_health() {
    python3 - "$1" <<'PY'
import sys, time, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/health"
deadline = time.monotonic() + 60.0
while time.monotonic() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2) as resp:
            if resp.status == 200:
                sys.exit(0)
    except Exception:
        time.sleep(0.2)
sys.exit("error: server did not become healthy within 60s")
PY
  }

  "$BINARY" serve "$MODEL" --host 127.0.0.1 --port "$PORT" > "$WORK/server1.log" 2>&1 &
  SERVER_PID=$!
  PID1="$SERVER_PID"
  wait_health "$PORT"

  python3 - "$PORT" "$PROMPT" "$PREFIX_TOKENS" "$CONT_TOKENS" "$WORK" "$PID1" <<'PY'
import json, pathlib, sys, urllib.request
port, prompt, prefix_n, cont_m, work, pid1 = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), pathlib.Path(sys.argv[5]), int(sys.argv[6])
)
base = f"http://127.0.0.1:{port}"
def post(path, payload):
    req = urllib.request.Request(
        f"{base}{path}", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))

ctrl = post("/v1/sessions/control", {"prompt": prompt, "prefix_steps": prefix_n, "steps": cont_m})
frozen = post("/v1/sessions/freeze", {
    "prompt": prompt, "prefix_steps": prefix_n,
    "tfsnap_path": str(work / "http-live.tfsnap"),
    "tool_state": json.dumps({"server_pid": pid1, "status": "hibernated"}),
})
(work / "http-control.json").write_text(json.dumps(ctrl, indent=2) + "\n")
(work / "http-freeze.json").write_text(json.dumps(frozen, indent=2) + "\n")
PY

  kill -9 "$PID1"
  wait "$PID1" 2>/dev/null || true
  SERVER_PID=""

  "$BINARY" serve "$MODEL" --host 127.0.0.1 --port "$PORT" > "$WORK/server2.log" 2>&1 &
  SERVER_PID=$!
  PID2="$SERVER_PID"
  wait_health "$PORT"

  python3 - "$PORT" "$CONT_TOKENS" "$WORK" "$KEY" "$REV" "$PID1" "$PID2" <<'PY'
import json, pathlib, sys, urllib.request
port, cont_m, work, key, rev, pid1, pid2 = (
    sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
)
assert pid1 != pid2, "fresh server must have a distinct PID"
ctrl = json.loads((work / "http-control.json").read_text())
frozen = json.loads((work / "http-freeze.json").read_text())
base = f"http://127.0.0.1:{port}"
def post(path, payload):
    req = urllib.request.Request(
        f"{base}{path}", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))

thawed = post("/v1/sessions/thaw", {
    "tfsnap_path": str(work / "http-live.tfsnap"),
    "steps": cont_m,
    "control_hash": ctrl["continuation_hash"],
    "freeze_ms": frozen["freeze_ms"],
    "receipt_path": str(work / "http-live-receipt.json"),
    "key_path": key,
    "code_rev": rev,
})
verified = post("/v1/sessions/verify", {"receipt": thawed["receipt"]})
(work / "http-meta.json").write_text(json.dumps({
    "pid1_killed": pid1, "pid2_fresh": pid2,
    "control": ctrl, "freeze": frozen, "thaw": thawed, "verify": verified,
}, indent=2) + "\n")
PY

  kill -9 "$PID2" 2>/dev/null || true
  wait "$PID2" 2>/dev/null || true
  SERVER_PID=""
else
  echo "=== Stage 4/5: Live HTTP Server SIGKILL Proof (skipped via --skip-http) ==="
fi

echo "=== Stage 5/5: Fail-Closed Tampered Receipt Rejection ==="
python3 - "$WORK/greedy-receipt.json" "$WORK/tampered-receipt.json" <<'PY'
import pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_text()
mutated = raw.replace('"exact_match": true', '"exact_match": false', 1)
if mutated == raw:
    mutated = raw.replace('"exact_match":true', '"exact_match":false', 1)
assert mutated != raw, "expected exact_match=true in receipt"
pathlib.Path(sys.argv[2]).write_text(mutated)
PY

set +e
"$BINARY" session verify --receipt "$WORK/tampered-receipt.json" > "$WORK/tamper-out.txt" 2>&1
TAMPER_RC=$?
set -e
if [ "$TAMPER_RC" -eq 0 ]; then
  echo "error: tampered receipt was accepted (expected non-zero exit)" >&2
  exit 1
fi

python3 - "$WORK" "$MODEL" "$MODEL_MODE" "$SKIP_HTTP" "$JSON_OUT" "$OUT_DIR" <<'PY'
import json, pathlib, sys

work = pathlib.Path(sys.argv[1])
model_path = sys.argv[2]
model_mode = sys.argv[3]
skip_http = sys.argv[4] == "1"
json_out = sys.argv[5]
out_dir = sys.argv[6]

def load(name):
    return json.loads((work / name).read_text(encoding="utf-8", errors="replace"))

gc, gf, gt, gv = load("greedy-control.json"), load("greedy-freeze.json"), load("greedy-thaw.json"), load("greedy-verify.json")
sc, sf, st, sv = load("seeded-control.json"), load("seeded-freeze.json"), load("seeded-thaw.json"), load("seeded-verify.json")
fk = load("fork.json")
f_ctrls = [load(f"fork-control-{i}.json") for i in range(1, 5)]
f_vers = [load(f"fork-verify-{i}.json") for i in range(1, 5)]

assert gf["prefix_tokens"] == gc["prefix_tokens"], "greedy prefix tokens diverged"
assert gt["continuation_tokens"] == gc["continuation_tokens"], "greedy continuation tokens diverged"
assert gt["continuation_hash"] == gc["continuation_hash"], "greedy continuation SHA-256 diverged"
assert gt["exact_match"] is True and gv["valid"] is True and gv["exact_match"] is True

assert sf["prefix_tokens"] == sc["prefix_tokens"], "seeded prefix tokens diverged"
assert st["continuation_tokens"] == sc["continuation_tokens"], "seeded continuation tokens diverged"
assert st["continuation_hash"] == sc["continuation_hash"], "seeded continuation SHA-256 diverged"
assert st["exact_match"] is True and sv["valid"] is True and sv["exact_match"] is True

assert fk["all_exact_match"] is True and len(fk["branches"]) == 4
for idx, (c, br, v) in enumerate(zip(f_ctrls, fk["branches"], f_vers), start=1):
    assert br["continuation_tokens"] == c["continuation_tokens"], f"fork branch {idx} tokens diverged"
    assert br["continuation_hash"] == c["continuation_hash"], f"fork branch {idx} hash diverged"
    assert v["valid"] is True and v["exact_match"] is True, f"fork branch {idx} receipt invalid"

http_meta = None
if not skip_http:
    http_meta = load("http-meta.json")
    assert http_meta["pid1_killed"] != http_meta["pid2_fresh"]
    assert http_meta["thaw"]["continuation_tokens"] == http_meta["control"]["continuation_tokens"]
    assert http_meta["thaw"]["continuation_hash"] == http_meta["control"]["continuation_hash"]
    assert http_meta["thaw"]["exact_match"] is True and http_meta["verify"]["valid"] is True

summary = {
    "status": "PASS",
    "model": model_path,
    "model_mode": model_mode,
    "model_digest": gf["model_digest"],
    "contract_digest": gf["contract_digest"],
    "uncompressed_bytes": gf["uncompressed_bytes"],
    "compressed_tfsnap_bytes": gf["compressed_tfsnap_bytes"],
    "compression_ratio": gf["compression_ratio"],
    "freeze_ms": gf["freeze_ms"],
    "thaw_ms": gt["thaw_ms"],
    "greedy_continuation_hash": gt["continuation_hash"],
    "greedy_exact_match": gt["exact_match"],
    "seeded_continuation_hash": st["continuation_hash"],
    "seeded_exact_match": st["exact_match"],
    "fork_4way_all_exact": fk["all_exact_match"],
    "fork_shared_prefix_pages": fk["shared_prefix_pages"],
    "fork_root_thaw_ms": fk["root_thaw_ms"],
    "fork_branch_ms": [b["fork_ms"] for b in fk["branches"]],
    "fork_receipts_verified": len(f_vers),
    "http_sigkill": None if http_meta is None else {
        "pid1_killed": http_meta["pid1_killed"],
        "pid2_fresh": http_meta["pid2_fresh"],
        "freeze_ms": http_meta["freeze"]["freeze_ms"],
        "thaw_ms": http_meta["thaw"]["thaw_ms"],
        "continuation_hash": http_meta["thaw"]["continuation_hash"],
        "exact_match": http_meta["thaw"]["exact_match"],
    },
    "tamper_rejected": True,
    "scope": "CPU dense-GQA GGUF (llama/mistral/qwen2/qwen3); live GPU engine hibernation planned for v1.5.0",
}

if out_dir:
    (pathlib.Path(out_dir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
if json_out:
    p = pathlib.Path(json_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(summary, indent=2) + "\n")

fork_ms_range = f"{min(summary['fork_branch_ms']):.3f}-{max(summary['fork_branch_ms']):.3f} ms"
print("")
print("========================================================================")
print("TensorFold Exact Agent Hibernation Demo — PASS (0 ULP, Lossless .tfsnap)")
print("========================================================================")
print(f"Model ({model_mode}):        {model_path}")
print(f"Model digest:             {summary['model_digest'][:16]}...")
print(f"Contract digest:          {summary['contract_digest'][:16]}...")
print(f".tfsnap uncompressed:     {summary['uncompressed_bytes']:,} B")
print(f".tfsnap compressed:       {summary['compressed_tfsnap_bytes']:,} B ({summary['compression_ratio']:.3f}x lossless)")
print(f"Freeze / Restore (CLI):   {summary['freeze_ms']:.3f} ms freeze / {summary['thaw_ms']:.3f} ms thaw")
print(f"Greedy (T=0) parity:      EXACT  sha256={summary['greedy_continuation_hash'][:16]}... (Ed25519 verified)")
print(f"Seeded (T>0) parity:      EXACT  sha256={summary['seeded_continuation_hash'][:16]}... (Ed25519 verified)")
print(f"4-way O(1) COW fork:      4/4 EXACT  shared_pages={summary['fork_shared_prefix_pages']}  root={summary['fork_root_thaw_ms']:.3f} ms  fork={fork_ms_range} (4/4 Ed25519 verified)")
if http_meta is not None:
    h = summary["http_sigkill"]
    print(f"Live HTTP SIGKILL:        EXACT  PID {h['pid1_killed']} -> SIGKILL -> PID {h['pid2_fresh']}  thaw={h['thaw_ms']:.3f} ms  sha256={h['continuation_hash'][:16]}...")
else:
    print("Live HTTP SIGKILL:        SKIPPED (--skip-http)")
print("Tampered receipt check:   REJECTED fail-closed (Ed25519 strict)")
print("------------------------------------------------------------------------")
print("Current scope: Live freeze/thaw/fork runs on the host CPU dense-GQA GGUF")
print("engine (llama, mistral, qwen2, qwen3). Live GPU engine (Metal / CUDA)")
print("device-buffer hibernation over .tfsnap v1 is planned for v1.5.0.")
print("========================================================================")
PY
