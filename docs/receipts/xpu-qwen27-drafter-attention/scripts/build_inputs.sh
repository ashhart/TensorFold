#!/bin/bash
# Rebuilds inputs/: corp_code.txt (build_corp_code.sh of the archived receipt xpu-qwen27-attn-exp, read from
# git history),
# prose.txt and the needle.
# usage: build_inputs.sh INPUTS_DIR URL   (URL: a running server; the needle corpus is sized on its token counts)
set -e
D=$1; mkdir -p "$D"; HERE=$(cd "$(dirname "$0")" && pwd)
git -C "$HERE" show 7b0a0971abb87116ce26ee764c0b53e48f1358b5:docs/receipts/xpu-qwen27-attn-exp/scripts/build_corp_code.sh | bash -s "$D/corp_code.txt"
cat /usr/share/common-licenses/GPL-3 /usr/share/common-licenses/MPL-2.0 /usr/share/common-licenses/Apache-2.0 > "$D/prose.txt"
python3 -I "$HERE/plant_build.py" "$2" "$D" 29000
sha256sum "$D/corp_code.txt" "$D/prose.txt" "$D/corp_plant.txt" "$D/plant_ask.txt"   # expected values: README
