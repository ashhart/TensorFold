#!/bin/sh
# ABBA TTFT run for the qwen3_5 ANE prompt-column share.
# Usage: run_ab.sh BASE_URL HEAD_URL PROMPT_FILE LABEL
# PROMPT_FILE is a text file sent as the user message; pass order is
# base, head, head, base. One request per pass; prints one TSV row per
# pass with wall time, ttft, usage and the server token_sha256.
set -eu
BASE_URL=$1
HEAD_URL=$2
PROMPT_FILE=$3
LABEL=${4:-abba}

payload=$(python3 - "$PROMPT_FILE" <<'PY'
import json, sys
text = open(sys.argv[1], encoding="utf-8").read()
print(json.dumps({
    "model": "qwen35-2b-4bit",
    "messages": [{"role": "user", "content": text}],
    "temperature": 0,
    "max_tokens": 16,
    "stream": True,
}))
PY
)

run_one() {
    url=$1
    curl -sN "$url/v1/chat/completions" -H 'content-type: application/json' \
        -d "$payload" | python3 -c '
import json, sys, time
t0 = time.perf_counter()
ttft = None
usage = {}
tsha = ""
content = ""
for line in sys.stdin:
    line = line.strip()
    if not line.startswith("data:"):
        continue
    data = line[5:].strip()
    if data == "[DONE]":
        break
    chunk = json.loads(data)
    if isinstance(chunk.get("usage"), dict):
        usage = chunk["usage"]
    if isinstance(chunk.get("tensorfold"), dict):
        tsha = chunk["tensorfold"].get("token_sha256", tsha)
    for c in chunk.get("choices") or []:
        delta = (c.get("delta") or {}).get("content") or ""
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - t0
            content += delta
wall = time.perf_counter() - t0
print(json.dumps({"wall_s": round(wall, 4), "ttft_s": round(ttft if ttft is not None else wall, 4),
                  "prompt_tokens": usage.get("prompt_tokens"), "tokens": usage.get("completion_tokens"),
                  "token_sha256": tsha, "content": content}))
'
}

i=0
for arm in base head head base; do
    i=$((i + 1))
    if [ "$arm" = base ]; then url=$BASE_URL; else url=$HEAD_URL; fi
    out=$(run_one "$url")
    echo "$out" | python3 -c "import json,sys; r=json.load(sys.stdin); print('\t'.join(map(str, ['$LABEL', $i, '$arm', r['wall_s'], r['ttft_s'], r['prompt_tokens'], r['tokens'], r['token_sha256'], r['content']])))"
done
