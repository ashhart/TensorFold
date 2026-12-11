#!/bin/zsh
# usage: qwen4_tail_rows_check.sh MODEL_DIR [BIN_DIR]
# Mac check of the Qwen4 Metal engine's short and tail prompt passes (phone profile: routed, resident Q8, expert
# cache): for engine windows 16 (the app's), 1, 2 and 3 it feeds prompts of 1, 2, 3, window+1, window+2, 17 and 18
# ids from a fresh stream in window-row passes, as single rows and as single rows with the unfused kernels, and requires the same
# final logits bytes each way (qwen4-node-dump check=1). Windows 1 and 2 used to end in Qwen4ScratchFull (and, with
# the pipelined expert cache, a crash in teardown). Build first: zig build qwen4-node-dump.
R=${0:A:h:h}
M=${1:?usage: qwen4_tail_rows_check.sh MODEL_DIR [BIN_DIR]}
BIN=${2:-$R/zig-out/bin}
REF=$R/zig/tests/qwen4/reference/qwen4_35b_resident_q8_greedy.json
IDS=$(python3 -I -c "
import json
s=[x for x in json.load(open('$REF'))['sequences'] if x['name']=='raw9419_32'][0]
print(','.join(map(str,s['prompt_ids']+s['ids'])))")
export TF_QWEN4_RESIDENT_Q8=1 TF_QWEN4_EXPERT_CACHE_MB=${TF_QWEN4_EXPERT_CACHE_MB:-1024}
ok=1
for w in 16 1 2 3; do
  lengths=1,2,3,$((w+1)),$((w+2)),17,18
  nice -n 15 $BIN/qwen4-node-dump $M /dev/null $IDS check=1 window=$w context=4096 lengths=$lengths 2>&1 | grep "QWEN4_TAIL_CHECK\|error"
  [[ ${pipestatus[1]} = 0 ]] || ok=0
done
echo "TAIL ROWS $([ $ok = 1 ] && echo OK || echo FAIL)"
[ $ok = 1 ]
