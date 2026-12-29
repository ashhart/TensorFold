# Qwen4 Metal small-row decode kernels

Two opt-in switches on Metal, both set on both arms: `TF_WO_SPLIT=1` and `TF_QWEN4_EXPERT_BLOCKS=1`.
Main ignores `TF_QWEN4_EXPERT_BLOCKS` on M5 and does not read `TF_WO_SPLIT`, so its arm runs the default kernels.

- Machine: Apple M5 Max, 40-core GPU, 128 GB, macOS 27, Xcode 27.2 Metal toolchain, Zig 0.17.0, `-Dcpu=native`.
- Checkpoint: `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw@ecc9af014a43f7fe9d2774f008dae816544dfce4`.
- Server: `tensorfold-native serve MODEL --prompt-cache-gib 0 --parallel 4`, one server at a time, temperature 0.

## Current head in `resolved/`

Main `da6ebd00647fcde3b5cd8fb9738ec903ce9c952d` against #7853's head `fa702319e89c2a21b16d7ff5c8c73592e2f2eb14`,
29 December 2026, macOS 27.0.1, Xcode 27.3, `TF_QWEN4_WIDE_PROMPT` unset. Runs alternate base, head, head, base.
**Every token hash is equal on base and head**, and every concurrent reply equals its run alone and `"draft": false`.
The files are trimmed to rates and hashes.

- `decode*.json`: `bench_openai.py --tokens 256 --reps 3 --temperatures 0`.
- `concurrent*.json` and `sampled*.json`: `bench_concurrent.py --tokens 256 --reps 3 --levels 1,4 --alone --serial` at
  temperature 0 and 0.7.
- `prefill-head.json`: `bench_xpu_context.py` with `--context 65536`, one run. Its base is
  [the wide-prompt receipts' main run](../qwen4-metal-wide-prompt/resolved/prefill-main.json), with no switches set.

| Cell | Base | Head |
| --- | --- | --- |
| Decode, code, 1 stream (tok/s) | 34.1, 34.0 | 75.6, 75.6 |
| Decode, chat, 1 stream (tok/s) | 34.5, 34.5 | 71.2, 71.3 |
| Decode, code, 4 streams (aggregate tok/s) | 57.1, 57.0 | 143.3, 143.2 |
| Decode, chat, 4 streams (aggregate tok/s) | 54.2, 54.2 | 132.7, 132.5 |
| Sampled (0.7), code, 1 stream (tok/s) | 33.1, 33.1 | 71.9, 71.8 |
| Sampled (0.7), code, 4 streams (aggregate tok/s) | 50.9, 50.9 | 115.5, 115.4 |
| Sampled (0.7), chat, 1 stream (tok/s) | 35.1, 35.1 | 72.3, 72.1 |
| Sampled (0.7), chat, 4 streams (aggregate tok/s) | 50.3, 50.2 | 114.1, 114.0 |
| Cold TTFT, 2,048 tokens (s) | 19.9 | 11.7 |
| Cold TTFT, 8,192 tokens (s) | 78.6 | 46.6 |
| Cold TTFT, 32,768 tokens (s) | 315.4 | 188.2 |
| Cold TTFT, 65,504 tokens (s) | 625.5 | 376.5 |

## Pre-rebase capture in `raw/`

- Base: main `77bd229122cdb13f4c0b0372fe4611f147197b2f`.

The surviving JSON files under `raw/` preserve the original pre-rebase M5 Max benchmark capture taken against
base `77bd229122cdb13f4c0b0372fe4611f147197b2f`.

`concurrent-*.json` and `sampled-*.json` keep each cell's and rep's rates and every token hash; per-chunk timings
are trimmed.

Captured against pre-rebase branch head `783ffec67a0d52a722aff55622851976520308cf`, whose kernels and dispatch match
the original PR's final code head `688317ced8f5ffc4e5f6e766a1e9c8e53aedbcdc` (later commits on that PR changed only
switch registry scope/description, tests, and documentation). Runs alternate base, head, head, base.

- `decode-*.json`: `tools/bench_openai.py --tokens 256 --reps 3 --temperatures 0`.
- `concurrent-*.json`: `tools/bench_concurrent.py --tokens 256 --reps 3 --temperatures 0 --levels 1,4 --alone --serial`.
  Every reply equals its run alone and `"draft": false`; token hashes are the same on base and head.
- `prefill-*.json`: `tools/bench_xpu_context.py` cold 2,048, 8,192, 32,768 and 65,504-token prompts with
  `--context 65536`, one run an arm.

| Cell | Base | Head |
| --- | --- | --- |
| Decode, code, 1 stream (tok/s) | 24.4, 24.3 | 71.4, 57.5 |
| Decode, code, 4 streams (aggregate tok/s) | 43.0, 42.7 | 131.8, 108.1 |
| Decode, chat, 1 stream (tok/s) | 20.6, 20.4 | 65.2, 62.6 |
| Decode, chat, 4 streams (aggregate tok/s) | 41.4, 41.1 | 113.4, 111.2 |
| Cold TTFT, 2,048 tokens (s) | 17.8 | 15.1 |
| Cold TTFT, 8,192 tokens (s) | 70.6 | 64.4 |
| Cold TTFT, 32,768 tokens (s) | 275.6 | 263.9 |
| Cold TTFT, 65,504 tokens (s) | 545.5 | 542.6 |
| 4 distinct ~2k-token prompts at once, slowest TTFT (s) | 104.4, 102.0 | 86.0, 91.8 |
| Sampled (0.7), code, 1 stream (tok/s) | 23.7, 23.8 | 65.3, 63.0 |
| Sampled (0.7), code, 4 streams (aggregate tok/s) | 40.8, 40.9 | 100.3, 95.8 |

The second head decode run was slower than the first; both base runs agree within 1 %.

Run on the final code head `688317ced8f5ffc4e5f6e766a1e9c8e53aedbcdc`:

- `long4-*.json`: `bench_concurrent.py --prompts PROMPTS --levels 4 --tokens 32 --reps 2`, prompt cache off.
  Each prompt is the first 9,000 characters of a page in this repository. `raw/long4-prompts.json` names the commit,
  the pages and each prompt's SHA-256. To rebuild `PROMPTS`, from the repository root:

  ```sh
  python3 - > PROMPTS <<'PY'
  import hashlib, json, subprocess
  d = json.load(open("docs/receipts/qwen4-metal-small-row-decode/raw/long4-prompts.json"))
  out = []
  for p in d["prompts"]:
      page = subprocess.check_output(["git", "show", d["commit"] + ":" + p["path"]]).decode()
      text = d["prefix"] + page[: p["characters"]]
      assert hashlib.sha256(text.encode()).hexdigest() == p["prompt_sha256"]
      out.append({"name": p["name"], "kind": p["kind"], "prompt": text})
  print(json.dumps(out))
  PY
  ```

- `sampled-*.json`: `bench_concurrent.py --temperatures 0.7 --levels 1,4 --alone --serial`; every reply equals its
  run alone and `"draft": false` on both arms.
- `drafts-*.json`: head with and without `--no-drafts`, `bench_openai.py --temperatures 0,0.7`, alternating. Drafts
  are faster greedy (65.2, 65.5 against 59.1, 56.0 tok/s) and sampled (59.2, 63.7 against 55.2, 54.3 tok/s).
- `turns-*.json`: `bench_tail_turns.py --user-words 40`, nine turns. With the prompt cache on, turns 2 to 9 reuse
  about 4,900 tokens; every turn's token and output hashes equal a run with the cache off.

Only the M5 Max ran this. M1 to M4 are not run.

Switch definitions: [environment.md](environment.md). Additional carry notes: [carry-notes.md](carry-notes.md).
