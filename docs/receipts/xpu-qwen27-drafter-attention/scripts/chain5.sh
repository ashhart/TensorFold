#!/bin/bash
# After the review follow-up: short-prompt guard cells + one comment. Host tests, fail-before, lean, head binary (must equal
# c031f71a... measured), then card 0 only: perf_receipt main vs head for the new head sha.
# Path variables: OUT (this run), MAIN_DIR (holds tf-main), TREE (checkout), NGEN, MODELS.
O=$OUT; P=$MAIN_DIR; T=$TREE; mkdir -p $O; J(){ echo "$(date +%T) $*" >> $O/JOURNAL.txt; }
NG="-Dngen-include=$NGEN"; cd $T
[ "$(git rev-parse --short=10 HEAD)" = b353a2786b ] || { J "unexpected head"; exit 1; }
H=$(git rev-parse HEAD); B=$(git rev-parse 8520b7a49f)
J "start head $(git rev-parse --short HEAD) dirty=$(git status --short | grep -v "^??" | wc -l)"
python3 tools/zig/lean_check.py > $O/lean-head.out 2>&1; J "lean $(tail -1 $O/lean-head.out)"
C=$(mktemp -d); nice zig build test-qwen27-default-xpu-host test-drafter-attention-xpu-host test-shared-lane-regressions-host test-draft-xpu-host --cache-dir $C --summary all > $O/host.log 2>&1; J "host rc=$? $(grep -oE "Build Summary.*" $O/host.log | tail -1)"; rm -rf $C
W=$(mktemp -d); git worktree add -q --detach $W/fb HEAD && ( cd $W/fb && sed -i "s/    if (k > 0) d.skip(k); \/\/ skip(0) would drop the window the earlier chunks left/    d.skip(k);/; s/            if (k > 0) d.skip(@intCast(k)); \/\/ skip(0) would drop the window the earlier chunks left/            d.skip(@intCast(k));/" zig/src/native/xpu_dflash2.zig && git diff > $O/fail-before.diff && nice zig build test-draft-xpu-host --summary all > $O/fail-before.log 2>&1; echo $? > $O/fail-before.rc ); J "fail-before rc=$(cat $O/fail-before.rc) diff=$(grep -c '^-    ' $O/fail-before.diff) $(grep -oE "Build Summary.*" $O/fail-before.log | tail -1)"; git worktree remove --force $W/fb
nice zig build xpu-native -Doptimize=ReleaseFast -Dxpu=true -Docloc=/usr/bin/ocloc -Dxpu-device=bmg $NG > $O/build-F.log 2>&1 || { J "build failed"; exit 1; }; cp zig-out/xpu/bin/tensorfold-native $O/tf-full
SH=$(sha256sum $O/tf-full | cut -c1-64); J "head binary $SH"
[ "$SH" = c031f71a82edc7787d02919a3c81b5abc84ae818344ae9ddcf65ed8f5d2031dc ] || { J "BINARY DIFFERS from the measured head: stop"; exit 1; }
export ZE_AFFINITY_MASK=0 LC_ALL=C MODEL=$MODELS/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16 DRAFTER=$MODELS/Qwen3.8-27B-DFlash2
exec 8>/tmp/xpu-card0.lock; flock 8
drop(){ sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }
drop
python3 tools/perf_receipt.py run --base-bin $P/tf-main --head-bin $O/tf-full --model $MODEL \
  --checkpoint-id SergiioB/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16@9d189a60e4c0ad7f9f47cd94bfa393ca10b3924e \
  --chip intel-arc-pro-b70 --base-sha $B --head-sha $H --pairs 2 --draft --check-draft \
  --served-model m --serve-arg=--name --serve-arg=m --serve-arg=--drafter --serve-arg=$DRAFTER \
  --serve-arg=--parallel --serve-arg=1 --serve-arg=--context --serve-arg=132096 --serve-arg=--no-update-check \
  --claim "Qwen3.8-27B with its DFlash2 drafter on one Arc Pro B70 decodes faster than main with identical tokens." \
  --out $O/perf-receipt.json > $O/perf-run.log 2>&1; J "perf run rc=$?"
python3 tools/perf_receipt.py verify $O/perf-receipt.json --expect-base $B --expect-head $H > $O/perf-verify.log 2>&1; J "perf verify rc=$? $(tail -1 $O/perf-verify.log)"; drop
J CHAIN5-DONE
