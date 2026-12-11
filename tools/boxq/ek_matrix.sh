#!/usr/bin/env bash
# ek_matrix.sh: campaign EK box-queue job. One head, one CUDA box: the B x context matrix, the admit latency cell and
# the exactness gate for Qwen4-35B-A3B, then ek_parse.py's summary and gate. Each server is fresh; a fixed --parallel
# that does not fit is refused at startup and recorded as "nofit" (the cliff), never shrunk.
#
#   tools/boxq/ek_matrix.sh --model DIR --out DIR [--bin PATH] [--batches 1,4,8,16,32] [--contexts 4096,32768,65536,131072]
#       [--prompts FILE] [--reference ROWS] [--drafter DIR] [--long CONTEXT] [--cap-gib N] [--plan]
#
# --prompts reuses a pinned prompt file (pin once, then pass it to every later head); --reference is an earlier run's
# rows.jsonl for the pinned-reference comparison; --drafter adds DFlash2 servers next to the default MTP head;
# --cap-gib is the TENSORFOLD_CUDA_MEMORY_LIMIT_GB for the less-free-memory gate server; --plan prints the servers
# and cells without starting anything. Needs bash, python3 (3.11+), curl and nvidia-smi.
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
BIN=$ROOT/zig-out/native/bin/tensorfold-native; MODEL=""; OUT=""; PROMPTS=""; REF=""; DRAFTER=""; PLAN=0
BATCHES=1,4,8,16,32; CONTEXTS=4096,32768,65536,131072; LONG=""; CAP=""; PORT=${EK_PORT:-18610}; GEN=256
while [ $# -gt 0 ]; do
  case $1 in
    --model) MODEL=$2; shift 2;; --out) OUT=$2; shift 2;; --bin) BIN=$2; shift 2;;
    --batches) BATCHES=$2; shift 2;; --contexts) CONTEXTS=$2; shift 2;; --prompts) PROMPTS=$2; shift 2;;
    --reference) REF=$2; shift 2;; --drafter) DRAFTER=$2; shift 2;; --long) LONG=$2; shift 2;;
    --cap-gib) CAP=$2; shift 2;; --plan) PLAN=1; shift;;
    *) echo "ek_matrix: unknown argument $1" >&2; exit 2;;
  esac
done
[ -n "$MODEL" ] && [ -n "$OUT" ] || { echo "ek_matrix: --model and --out are required" >&2; exit 2; }
case "$BATCHES,$CONTEXTS,${LONG:-0},${CAP:-0}" in *[!0-9,]*) echo "ek_matrix: lists must be integers" >&2; exit 2;; esac
LONG=${LONG:-${CONTEXTS##*,}}
PY="python3 -B"; CELLS="$PY $HERE/ek_cells.py"; BASE="http://127.0.0.1:$PORT"
DRAFTS="mtp"; [ -n "$DRAFTER" ] && DRAFTS="mtp dflash2"

# plan lines: SERVER name parallel context env... | CELL server mode args...
plan() {
  for b in ${BATCHES//,/ }; do for c in ${CONTEXTS//,/ }; do
    for d in $DRAFTS; do
      s="m-b$b-c$c-$d"; echo "SERVER $s $b $c $d TF_ROUND_PROFILE=1"
      for sm in greedy seeded; do for dr in off on; do
        [ "$d" = dflash2 ] && [ "$dr" = off ] && continue
        echo "CELL $s batch --batch $b --context $c --sampler $sm --draft $dr --label m-$d"
      done; done
    done
  done; done
  echo "SERVER admit 4 32768 mtp TF_ROUND_PROFILE=1"
  for dr in off on; do echo "CELL admit admit --context 32768 --draft $dr --label admit"; done
  for c in 4096 $LONG; do
    echo "SERVER solo-c$c 1 $c mtp TF_ROUND_PROFILE=1"
    echo "CELL solo-c$c gate --batch 1 --context $c --draft off --label solo-plain"
    echo "CELL solo-c$c gate --batch 1 --context $c --draft on --label solo-draft"
  done
  echo "SERVER batched 4 4096 mtp TF_ROUND_PROFILE=1"
  echo "CELL batched gate --batch 4 --context 4096 --draft off --label batched-plain"
  echo "CELL batched gate --batch 4 --context 4096 --draft on --label batched-draft"
  echo "SERVER budget 4 4096 mtp TENSORFOLD_PREFILL_BUDGET=16 TENSORFOLD_PREFILL_SHARE=0.25"
  echo "CELL budget gate --batch 4 --context 4096 --draft off --label budget-plain"
  echo "SERVER roomy auto 4096 mtp"
  echo "CELL roomy gate --batch 1 --context 4096 --draft off --label roomy-plain"
  echo "SERVER capped auto 4096 mtp TENSORFOLD_CUDA_MEMORY_LIMIT_GB=${CAP:-auto}"
  echo "CELL capped gate --batch 1 --context 4096 --draft off --label capped-plain"
}

if [ $PLAN = 1 ]; then plan; exit 0; fi
command -v nvidia-smi > /dev/null || { echo "ek_matrix: nvidia-smi not found (CUDA boxes only)" >&2; exit 2; }
[ -x "$BIN" ] || { echo "ek_matrix: no server binary at $BIN" >&2; exit 2; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd); : > "$OUT/rows.jsonl"; : > "$OUT/index.tsv"; : > "$OUT/servers.tsv"
EXPERT_BYTES=$(cat "$MODEL"/moe_L*.tffp6 2> /dev/null | wc -c | tr -d ' ')
{ echo "head=$(git -C "$ROOT" rev-parse HEAD 2> /dev/null)"; echo "binary_sha256=$(sha256sum "$BIN" | cut -d' ' -f1)"
  echo "model=$(basename "$MODEL")"; echo "expert_bytes=$EXPERT_BYTES"; nvidia-smi -L | sed 's/(UUID.*)//'
  nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader; } > "$OUT/meta.txt"

SPID=""; MPID=""
sampler() {  # epoch,fb_mib,rx_mb_s,tx_mb_s,rss_mib about once a second for the server's life
  local pid=$1 file=$2
  while kill -0 "$pid" 2> /dev/null; do
    local line; line=$(nvidia-smi dmon -s mt -c 1 -i 0 2> /dev/null | awk '
      /^# *gpu/ { for (i = 2; i <= NF; i++) col[$i] = i - 1 } !/^#/ && NF { fb = col["fb"] ? $col["fb"] : "";
      rx = col["rxpci"] ? $col["rxpci"] : ""; tx = col["txpci"] ? $col["txpci"] : ""; print fb "," rx "," tx }')
    local rss; rss=$(awk '/VmRSS/ { printf "%.0f", $2 / 1024 }' "/proc/$pid/status" 2> /dev/null)
    echo "$(date +%s.%N),${line:-,,},$rss" >> "$file"
  done
}
start_server() {  # name parallel context drafts env...
  local name=$1 par=$2 ctx=$3 d=$4; shift 4
  local args=(serve "$MODEL" --name ek --host 127.0.0.1 --port "$PORT" --context "$ctx" --no-update-check)
  [ "$par" = auto ] || args+=(--parallel "$par")
  case $name in solo-*|batched) args+=(--prompt-cache-gib 2);; *) args+=(--prompt-cache-gib 0);; esac
  [ "$d" = dflash2 ] && args+=(--drafter "$DRAFTER")
  local envs=() e; for e in "$@"; do
    if [ "$e" = TENSORFOLD_CUDA_MEMORY_LIMIT_GB=auto ]; then e=TENSORFOLD_CUDA_MEMORY_LIMIT_GB=$(cap_auto); fi
    envs+=("$e"); done
  env "${envs[@]}" "$BIN" "${args[@]}" > "$OUT/$name.log" 2>&1 & SPID=$!
  sampler "$SPID" "$OUT/$name.gpu.csv" & MPID=$!
  local i; for i in $(seq 1 1800); do
    if ! kill -0 "$SPID" 2> /dev/null; then wait "$SPID"; printf '%s\tnofit\t%s\n' "$name" "$(tail -c 400 "$OUT/$name.log" | tr '\t\n' '  ')" >> "$OUT/servers.tsv"; SPID=""; return 1; fi
    [ "$(curl -s -o /dev/null -w '%{http_code}' "$BASE/health")" = 200 ] && { printf '%s\tready\t%s s\n' "$name" "$i" >> "$OUT/servers.tsv"; return 0; }
    sleep 1
  done
  stop_server; printf '%s\ttimeout\t\n' "$name" >> "$OUT/servers.tsv"; return 1
}
stop_server() {
  [ -n "$SPID" ] && { kill -TERM "$SPID" 2> /dev/null; wait "$SPID" 2> /dev/null; }
  [ -n "$MPID" ] && { wait "$MPID" 2> /dev/null; }
  SPID=""; MPID=""
}
cap_auto() {  # admission cap for the less-free-memory server: expert shards plus 6 GiB, rounded up
  echo $(( (EXPERT_BYTES + (6 << 30) + (1 << 30) - 1) >> 30 ))
}
trap stop_server EXIT INT TERM

if [ -z "$PROMPTS" ]; then
  start_server pin 1 4096 mtp || { echo "ek_matrix: the pinning server did not start; see $OUT/pin.log" >&2; exit 1; }
  $CELLS pin --base "$BASE" --contexts "$CONTEXTS,4096" --generate $GEN --out "$OUT/prompts.json" || exit 1
  stop_server; PROMPTS=$OUT/prompts.json
else
  cp "$PROMPTS" "$OUT/prompts.json"
fi
sha256sum "$OUT/prompts.json" | cut -d' ' -f1 > "$OUT/prompts.sha256"

current=""; up=0; par=""; ctx=""
while read -r kind name rest; do
  if [ "$kind" = SERVER ]; then
    stop_server; set -- $rest; par=$1; ctx=$2; d=$3; shift 3
    current=$name; up=0; start_server "$name" "$par" "$ctx" "$d" "$@" && up=1
    continue
  fi
  mode=${rest%% *}; args=${rest#* }
  [ $up = 1 ] || { echo "skip $name $args (server not up)"; continue; }
  label=$(echo "$args" | sed -n 's/.*--label \([^ ]*\).*/\1/p')
  b=$(echo "$args" | sed -n 's/.*--batch \([0-9]*\).*/\1/p'); [ -n "$b" ] || b=4
  s=$(wc -c < "$OUT/$current.log"); t0=$(date +%s.%N)
  $CELLS "$mode" --base "$BASE" --prompts "$OUT/prompts.json" --out "$OUT/rows.jsonl" $args || echo "cell $name $args: a stream failed"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$current" "$s" "$(wc -c < "$OUT/$current.log")" "$t0" "$(date +%s.%N)" "$b" "$ctx" >> "$OUT/index.tsv"
done < <(plan)
stop_server

REFARG=(); [ -n "$REF" ] && REFARG=(--reference "$REF")
$PY "$HERE/ek_parse.py" "$OUT" --expert-bytes "${EXPERT_BYTES:-0}" "${REFARG[@]}"
