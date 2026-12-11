#!/bin/bash
# Guard in the PR: host tests, fail-before, binaries G and F, then card 0 only: perf_receipt M/F, lengths and profiles
# M G F F G M, concurrency M F F M.
# As run on 2026-12-11; machine paths replaced by OUT, MAIN_DIR (main binary tf-main), TREE (the branch checkout),
# MODELS, INPUTS (build_inputs.sh) and NGEN. Its first fail-before step failed to compile (the test calls feedPrompt,
# which the fix adds); the fail-before recorded in fail-before/ removes only the guard condition.
O=${OUT:?}; P=${MAIN_DIR:?}; T=${TREE:?}; J(){ echo "$(date +%T) $*" >> $O/JOURNAL.txt; }
NG="-Dngen-include=$NGEN"; cd $T
[ "$(git rev-parse --short=10 HEAD)" = d177a6b81f ] || { J "unexpected head"; exit 1; }
H=$(git rev-parse HEAD); B=$(git rev-parse 8520b7a49f)
J "start head $(git rev-parse --short HEAD) dirty=$(git status --short | grep -v "^??" | wc -l) lean=$(python3 tools/zig/lean_check.py | tail -1)"
C=$(mktemp -d); nice zig build test-qwen27-default-xpu-host test-drafter-attention-xpu-host test-shared-lane-regressions-host test-draft-xpu-host --cache-dir $C --summary all > $O/host.log 2>&1; J "host rc=$? $(grep -oE "Build Summary.*" $O/host.log | tail -1)"; rm -rf $C
W=$(mktemp -d); git worktree add -q --detach $W/fb HEAD && ( cd $W/fb && git checkout -q 8520b7a49f -- zig/src/native/xpu_dflash2.zig zig/src/native/xpu_lanes.zig && nice zig build test-draft-xpu-host --summary all > $O/fail-before.log 2>&1; echo $? > $O/fail-before.rc ); J "fail-before rc=$(cat $O/fail-before.rc) $(grep -oE "Build Summary.*" $O/fail-before.log | tail -1)"; git worktree remove --force $W/fb
nice zig build xpu-native -Doptimize=ReleaseFast -Dxpu=true -Docloc=/usr/bin/ocloc -Dxpu-device=bmg $NG > $O/build-F.log 2>&1 || { J "build F failed"; exit 1; }; cp zig-out/xpu/bin/tensorfold-native $O/tf-full
git worktree add -q --detach $W/g 9014b845f7 && ( cd $W/g && nice zig build xpu-native -Doptimize=ReleaseFast -Dxpu=true -Docloc=/usr/bin/ocloc -Dxpu-device=bmg $NG > $O/build-G.log 2>&1 && cp zig-out/xpu/bin/tensorfold-native $O/tf-guard ) || { J "build G failed"; exit 1; }; git worktree remove --force $W/g
J "binaries M $(sha256sum $P/tf-main | cut -c1-16) G $(sha256sum $O/tf-guard | cut -c1-16) F $(sha256sum $O/tf-full | cut -c1-16)"
export ZE_AFFINITY_MASK=0 LC_ALL=C MODEL=$MODELS/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16 DRAFTER=$MODELS/Qwen3.8-27B-DFlash2
exec 8>/tmp/xpu-card0.lock; flock 8
drop(){ sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }
python3 tools/perf_receipt.py run --base-bin $P/tf-main --head-bin $O/tf-full --model $MODEL \
  --checkpoint-id SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16@9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e \
  --chip intel-arc-pro-b70 --base-sha $B --head-sha $H --pairs 2 --draft --check-draft \
  --served-model m --serve-arg=--name --serve-arg=m --serve-arg=--drafter --serve-arg=$DRAFTER \
  --serve-arg=--parallel --serve-arg=1 --serve-arg=--context --serve-arg=132096 --serve-arg=--no-update-check \
  --claim "Qwen3.8-27B with its DFlash2 drafter on one Arc Pro B70 decodes faster than main with identical tokens." \
  --out $O/perf-receipt.json > $O/perf-run.log 2>&1; J "perf run rc=$?"
python3 tools/perf_receipt.py verify $O/perf-receipt.json --expect-base $B --expect-head $H > $O/perf-verify.log 2>&1; J "perf verify rc=$? $(tail -1 $O/perf-verify.log)"; drop
bin(){ case $1 in M) echo $P/tf-main;; G) echo $O/tf-guard;; F) echo $O/tf-full;; esac; }
export OUT=$O CORP=$INPUTS/corp_code.txt PORT=8193 REPS=3
n=0; for a in M G F F G M; do n=$((n+1)); export BIN=$(bin $a); L=R-$a-p$n
  SAMPLED=1 CELLS_GREEDY="0:code;1800:code;8192:code;32768:code;65536:code;131072:code" bash "$(dirname "$0")"/run_pass.sh $L "" > $O/$L.pass.log 2>&1; J "$L rc=$?"; drop
done
D=$(cd "$(dirname "$0")" && pwd)
prof(){ timeout -k 60 -s INT 30m $1 serve "$MODEL" --drafter "$DRAFTER" --context 132096 --parallel 1 --host 127.0.0.1 --port 8193 --name m --no-update-check --prompt-cache-gib 0 > $O/$2.server.log 2>&1 &
  SP=$!; for i in $(seq 300); do kill -0 $SP 2>/dev/null || break; curl -sf localhost:8193/health >/dev/null && break; sleep 2; done
  timeout 25m python3 -I $D/dwin_bench.py http://127.0.0.1:8193 $2 $O $CORP $INPUTS/prose.txt > $O/$2.bench.log 2>&1; J "$2 rc=$?"
  kill -INT $SP; for i in $(seq 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; drop; }
n=0; for a in M G F F G M; do n=$((n+1)); prof $(bin $a) Q-$a-p$n; done
n=0; for a in M F F M; do n=$((n+1)); L=C-$a-p$n
  timeout -k 60 -s INT 40m $(bin $a) serve "$MODEL" --drafter "$DRAFTER" --context 32768 --parallel 8 --host 127.0.0.1 --port 8193 --name m --no-update-check --prompt-cache-gib 0 > $O/$L.server.log 2>&1 &
  SP=$!; for i in $(seq 300); do kill -0 $SP 2>/dev/null || break; curl -sf localhost:8193/health >/dev/null && break; sleep 2; done
  timeout 30m python3 $T/tools/bench_concurrent.py http://127.0.0.1:8193 m --levels 1,4,8 --tokens 256 --reps 2 --alone --serial --label $L --output $O/$L.conc.json > $O/$L.conc.log 2>&1; J "$L rc=$?"
  kill -INT $SP; for i in $(seq 90); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill -9 $SP 2>/dev/null; drop
done
J CHAIN4-DONE
