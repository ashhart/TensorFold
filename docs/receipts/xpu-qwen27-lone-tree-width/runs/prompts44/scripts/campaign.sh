#!/bin/bash
# Main campaign: one fresh server per arm and regime on one B70, the trace build (head + trace-build.diff).
W=$(dirname $(readlink -f $0)); R=$W/runs; mkdir -p $R
export LC_ALL=C LD_LIBRARY_PATH=${XPU_LIB:?} ZE_AFFINITY_MASK=0 XPU_LONE_TRACE=1
M=${MODELS:?}; J=$R/journal; step() { echo "$(date +%F\ %T) $*" >> $J; }
BIN=${TF_BIN:?}
arm() { # NAME REGIME "ENV..."
  local N=$1 G=$2 E=$3
  [ -e $R/$N.ok ] && return 0
  flock ${GPU_LOCK:-/tmp/gpu.lock} bash -c "unset XPU_KV_INT8 XPU_TREE XPU_LONE_FIXED XPU_LONE_FORCE XPU_LONE_NOTRIAL XPU_LONE_NOLINE XPU_LONE_TILE ORDER ONLY SAMPLED
    export $E
    $BIN serve $M/Qwen3.8-27B-GPTQ-Int4-sym-G128-MTP-BF16 --drafter $M/Qwen3.8-27B-DFlash2 --context 132096 --parallel 1 --host 127.0.0.1 --port 8091 --name m --no-update-check --prompt-cache-gib 0 > $R/$N.server.log 2>&1 &
    SP=\$!; for i in \$(seq 300); do curl -sf localhost:8091/health >/dev/null && break; sleep 2; done
    curl -sf localhost:8091/health >/dev/null || { echo server KO; kill \$SP; exit 1; }
    python3 -I $W/bench_set.py http://127.0.0.1:8091 $N $R $W/prompts.json $G > $R/$N.bench.log 2>&1; RC=\$?
    kill -INT \$SP; for i in \$(seq 90); do kill -0 \$SP 2>/dev/null || break; sleep 1; done; kill -9 \$SP 2>/dev/null
    sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null; exit \$RC" >> $J 2>&1
  local RC=$?; step "$N rc=$RC"; [ $RC = 0 ] && touch $R/$N.ok || { step STOP; exit 1; }
}
for G in text code deep long; do arm f0-$G $G "XPU_LONE_FORCE=0"; done
for G in text code deep; do arm head-fwd-$G $G "ORDER=fwd"; done
arm head-fwd-long long "ORDER=fwd"
for G in text code deep; do arm head-rev-$G $G "ORDER=rev"; done
arm fixed11-text text "XPU_LONE_FIXED=1 XPU_TREE=11"
arm fixed11-code code "XPU_LONE_FIXED=1 XPU_TREE=11"
arm fixed5-deep deep "XPU_LONE_FIXED=1 XPU_TREE=5"
arm fixed5-text2 text "XPU_LONE_FIXED=1 XPU_TREE=5 ONLY=text01,text02"
arm sampled-fixed15-text text "XPU_LONE_FIXED=1 XPU_TREE=15 SAMPLED=1"
arm sampled-head-text text "SAMPLED=1"
step ALL_DONE; touch $R/DONE
