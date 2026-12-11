#!/usr/bin/env bash
# Plan one EK CUDA campaign; the supervisor persists coverage and joins owned children.
# Engine provenance: EK_HEAD=<engine full commit> (preferred), else --engine-src <engine checkout of --bin>.
# EK_GPU=<nvidia-smi index> (default 0) binds every server and sampler to one device.
set -u -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
BIN=$ROOT/zig-out/native/bin/tensorfold-native; MODEL=""; OUT=""; PROMPTS=""; REF=""; DRAFTER=""; PLAN=0; SRC=""
BATCHES=1,4,8,16,32; CONTEXTS=4096,32768,65536,131072; LONG=""; CAP=""; PORT=${EK_PORT:-18610}
while [ $# -gt 0 ]; do
  case $1 in
    --model|--out|--bin|--batches|--contexts|--prompts|--reference|--drafter|--long|--cap-gib|--engine-src)
      [ $# -ge 2 ] || { echo "ek_matrix: option requires a value" >&2; exit 2; };;
  esac
  case $1 in
    --model) MODEL=$2; shift 2;; --out) OUT=$2; shift 2;; --bin) BIN=$2; shift 2;;
    --batches) BATCHES=$2; shift 2;; --contexts) CONTEXTS=$2; shift 2;; --prompts) PROMPTS=$2; shift 2;;
    --reference) REF=$2; shift 2;; --drafter) DRAFTER=$2; shift 2;; --long) LONG=$2; shift 2;;
    --cap-gib) CAP=$2; shift 2;; --engine-src) SRC=$2; shift 2;; --plan) PLAN=1; shift;;
    *) echo "ek_matrix: unknown argument" >&2; exit 2;;
  esac
done
[ -n "$MODEL" ] && [ -n "$OUT" ] || { echo "ek_matrix: --model and --out are required" >&2; exit 2; }
case "$BATCHES,$CONTEXTS,${LONG:-0},${CAP:-0}" in *[!0-9,]*) echo "ek_matrix: lists must be integers" >&2; exit 2;; esac
LONG=${LONG:-${CONTEXTS##*,}}
DRAFTS="mtp"; [ -n "$DRAFTER" ] && DRAFTS="mtp dflash2"
BMAX=1; for b in ${BATCHES//,/ }; do [ "$b" -gt "$BMAX" ] && BMAX=$b; done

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
  echo "SERVER solo-admit 1 32768 mtp TF_ROUND_PROFILE=1"
  echo "CELL solo-admit oracle --batch 1 --context 32768 --of admit --draft off --label admit-oracle"
  local seen=" "
  for c in 4096 ${CONTEXTS//,/ } $LONG; do
    case "$seen" in *" $c "*) continue;; esac
    seen="$seen$c "
    echo "SERVER solo-c$c 1 $c mtp TF_ROUND_PROFILE=1"
    echo "CELL solo-c$c gate --batch 1 --context $c --draft off --label solo-plain"
    echo "CELL solo-c$c gate --batch 1 --context $c --draft on --label solo-draft"
    case ",$CONTEXTS," in *",$c,"*) [ "$BMAX" -gt 1 ] &&
      echo "CELL solo-c$c oracle --batch 1 --context $c --of batch --seeds $BMAX --draft off --label solo-oracle";; esac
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
[ -x "$BIN" ] || { echo "ek_matrix: server binary unavailable" >&2; exit 2; }
ARGS=(--model "$MODEL" --bin "$BIN" --out "$OUT" --plan-text "$(plan)"
      --contexts "$CONTEXTS" --long "$LONG" --port "$PORT")
[ -n "$PROMPTS" ] && ARGS+=(--prompts "$PROMPTS")
[ -n "$REF" ] && ARGS+=(--reference "$REF")
[ -n "$DRAFTER" ] && ARGS+=(--drafter "$DRAFTER")
[ -n "$SRC" ] && ARGS+=(--engine-src "$SRC")
exec python3 -B "$HERE/ek_run.py" "${ARGS[@]}"
