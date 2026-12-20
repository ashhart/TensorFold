# Mistral 5 NemoChonk 95B-A7B (Vulkan, Metal & CUDA)

This recipe covers running Mistral 5 NemoChonk (`NemoChonk-Nano-95B-A7B-Preview`) bit-exact with its native checkpoint precision, official model-card sampling defaults, context sizing, and tool-calling verification.

## Backend status on `main`

| Backend | Binary / path | Status on `main` | Precision & hardware scope |
| --- | --- | --- | --- |
| **Radeon Vulkan** | `engines/vulkan_tf` (`vulkan_tf`) | **Full native serving (`generate`, `model-bench`, `serve`)** | Exact BF16 dense/LM-head/KV + native OCP MXFP4 routed experts + 1-layer MTP tree/copy drafting; requires Vulkan BF16 cooperative matrix support (`VK_KHR_shader_bfloat16`, e.g. RDNA 3.5 / Strix Halo UMA with 64 GiB+ VRAM). GPUs without BF16 WMMA are refused cleanly via `UnsupportedBf16Wmma` with zero FP16 fallback. |
| **Apple Silicon Metal** | `tensorfold-native` | **Native text serving** | One Metal device. Lossless BF16/LBF11 dense weights, native MXFP4 routed experts, BF16 KV and the checkpoint's own Tree-MTP drafter. |
| **CUDA (`sm_121`)** | Standalone `tensorfold-nemochonk` (`zig build nemochonk-cuda-serve`) | **Native OpenAI-compatible HTTP/SSE serving (`serve`)** | One CUDA device (verified on NVIDIA GB10 / DGX Spark, `sm_121`); TP=2 (`--tp 2`) exists in the adapter but is not covered by the measurements below. Lossless LBF11 dense weights and LM head, native OCP MXFP4 routed experts, built-in 1-layer MTP linear draft chains + context-copy drafts, and the 0-ULP certified 4-bit proxy LM head screen by default. Optional `--vision` Pixtral tower and `--drafter` external DFlash2; `--drafter` and `--vision` are refused with `--tp 2`. |

## TandemLLM EXL3 H2 overlay (experimental)

The [H2-MXFP4 release](https://huggingface.co/0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-H2-MXFP4)
needs the [Mistral Nano base](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
Prepare a separate model directory once on a filesystem that supports symbolic links.
Run these commands from the TensorFold root with the Hugging Face CLI and Zig from `.zig-version`.

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07 --local-dir nano-base
hf download 0xBakeer/TandemLLM-NemoChonk-Nano-95B-A7B-EXL3-H2-MXFP4 \
  config.json exl3_h2_full.safetensors lm_head_5b.safetensors \
  --revision 0669e4e60adbbade4e790cbfab5fbfe64d4f98db --local-dir nano-overlay
zig build tf-nemochonk-h2 test-nemochonk-h2
./zig-out/bin/tf-nemochonk-h2 nano-base nano-overlay nano-h2
```

Use a new output path and keep the base files in place. The tool links the original shards,
`params.json` and `tekken.json`, then redirects 313 weights in the consolidated index to a new
8.24 GB BF16 shard. It checks the H2 manifest, layer names, tensor shapes, codebooks and MXFP4
expert layouts. The separate 5-bit output head supersedes the trunk's 6-bit copy.

Use `nano-h2` as the model path in the Metal or Radeon Vulkan serve commands below.
On Linux, build and run the standalone CUDA SM121 server with the same model path.

```sh
zig build nemochonk-cuda-serve -Dnemochonk-nvcc=/usr/local/cuda/bin/nvcc -Dnemochonk-sm=121
./zig-out/bin/tensorfold-nemochonk serve nano-h2 --context 8192 --parallel 1
```

Preparation reconstructs the 4/5/6-bit mul1 projections with FP32 Hadamard transforms and rounds
the weights to BF16. On CUDA, prepared `nano-h2` BF16 projections pack to lossless LBF11 at load
time (`zig/src/families/nemochonk/cuda/weights_lbf11.zig`), matching plain Nano's C=1 dense decode
path and memory footprint without packed EXL3 dense bandwidth reduction (unlike single-GPU native
packed EXL3 checkpoints loaded via `weights_exl3.zig`). Budget for TensorFold's normal dense-weight
footprint. The routed experts remain native MXFP4. TensorFold uses its own drafting path and does
not import Tandem's optional NVFP4 draft heads. Tandem token parity and full-model device
qualification for `nano-h2` are outside this conversion check. The original Nano instructions below
still apply without preparation.

## Checkpoint architecture (`params.json`)

Both `engines/vulkan_tf/src/nemochonk_config.zig` and `engines/mlx_tf/src/config_mistral5.zig` read checkpoint geometry directly from `params.json` rather than hardcoding model dimensions. For `NemoChonk-Nano-95B-A7B-Preview`:

- **Blocks and mixers:** 40 decoder blocks (72 sublayers) parsed from `hybrid_layer_pattern`: **32 GDP** (Gated Delta Product, 24 heads, `qk_head_dim=128`, `v_head_dim=64`, `conv_kernel_size=4`, `num_householder=3`) and **8 DSA** (NoPE sparse MQA, 16 query heads, 1 KV head, `head_dim=256`, top-2,048 sparse selection via 4-head FP8 indexer).
- **FFN and MoE:** 4 dense FFNs (hidden width `12288`) and **28 latent shortcut MoE** layers (512 OCP MXFP4 routed experts, top-10 active, expert hidden width `4096`, latent width `768`, 1 shared expert).
- **Residual & vocabulary:** 3-stream Wide Residual (`dim=3072`), Tekken v15 tokenizer (`tekken.json`, `vocab_size=262144`, `<s>=1`, `</s>=2`), exact BF16 token embeddings and `lm_head` (`unemb_logits_in_fp32=true`), native `max_position_embeddings=1048576`.
- **Built-in drafter:** Optional 1-layer MTP head (`depth=3`, shortcut MoE + DSA) with zero-extra-I/O ASCII-32K exact BF16 draft shortlist and 7-token full-context copy drafter, verified bit-exact against the full 262,144-vocab target head.

## Official model-card sampling defaults

Mistral 5 NemoChonk's official model-card sampling settings are:

| Parameter | Official model-card default | `vulkan_tf` CLI / HTTP default | Notes |
| --- | ---: | ---: | --- |
| `temperature` | `1.0` | `0.0` (greedy) | Pass `--temp 1.0` on CLI or `"temperature": 1.0` per HTTP request. Keep `0.0` for bit-exact greedy parity checks. |
| `top_p` | `1.0` | `1.0` | Nucleus truncation off by default. |
| `min_p` | `0.005` | `0.0` (off) | Pass `--min-p 0.005` on CLI or `"min_p": 0.005` per HTTP request. |
| `top_k` | `0` (off) | `0` (off) | Leave at `0` so `min_p=0.005` governs tail truncation. |

In `vulkan_tf serve`, `reasoning_effort` maps `minimal` / `low` to `low`, `high` to `high`, `xhigh` / `max` to `max`, and `none` / `off` omits `[MODEL_SETTINGS]`. Passing `"enable_thinking": true` (top-level or under `chat_template_kwargs`) without an explicit `reasoning_effort` defaults to `high`.

## Radeon Vulkan (`engines/vulkan_tf`)

### 1. Build (Zig 0.17.0, zero ROCm / Vulkan SDK)

Build the standalone `vulkan_tf` binary from `engines/vulkan_tf` (uses Zig from `.zig-version` and loads `libvulkan.so.1` or `vulkan-1.dll` dynamically at runtime):

```sh
cd engines/vulkan_tf

# Linux x86_64
zig build -Dtarget=x86_64-linux-gnu --release=fast

# Windows x86_64
zig build -Dtarget=x86_64-windows --release=fast
```

Verify the host suite without a GPU before deploying:

```sh
zig build test
```

### 2. Serve with the OpenAI-compatible HTTP/SSE server

`vulkan_tf` auto-detects a NemoChonk directory whenever `params.json` contains both `"hybrid_layer_pattern"` and `"gdp"`. Place `params.json`, `tekken.json`, and the checkpoint `.safetensors` shards in `/path/to/NemoChonk-Nano-95B-A7B-Preview`, then start the server:

```sh
./zig-out/bin/vulkan_tf serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 \
  --port 8080 \
  --name NemoChonk-Nano-95B-A7B-Preview \
  --max-context 32768
```

Verified `vulkan_tf` NemoChonk flags (`engines/vulkan_tf/src/nemochonk_cli.zig` and `nemochonk_serve.zig`):

| Flag | Default | Purpose |
| --- | --- | --- |
| `--device N` | auto | Vulkan GPU ordinal. |
| `--max-context N` | `8192` | Maximum prompt + reply tokens allocated in DSA KV/indexer caches. |
| `--host HOST`, `--port PORT` | `127.0.0.1`, `8080` | HTTP/SSE listen address (`serve` only). |
| `--name NAME` | `NemoChonk-Nano-95B-A7B-Preview` | Model ID advertised on `/v1/models` (`serve` only). |
| `--no-prefix-cache` | prefix cache on | Disable exact full-state prompt prefix snapshots (`serve` only; up to 4 snapshots cached when on). |
| `--no-mtp` | MTP on | Disable the 1-layer MTP drafter (saves ~1.59 GiB MoE weights + 1 MTP DSA cache; plain target baseline). |
| `--no-tree` | tree MTP on | Use linear MTP drafting instead of optimal-stopping multi-branch tree MTP. |
| `--no-copy` | copy drafter on | Disable the 7-token full-context copy drafter. |
| `--draft-depth N` | `2` (`1..4`) | Linear MTP draft depth (`--nc-draft-depth` alias also accepted). |
| `--tree-beam N`, `--tree-depth N`, `--tree-thresh F` | `3` (`1..3`), `4` (`1..7`), `0.12` | Dynamic tree MTP beam width, maximum depth, and early-stop probability threshold. |

Send a chat completion using the official model-card sampling defaults:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Preview",
    "messages": [
      {"role": "user", "content": "Summarize how sparse top-k indexing keeps long-context attention bounded."}
    ],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "seed": 42
  }'
```

### 3. Direct CLI generation

```sh
./zig-out/bin/vulkan_tf generate /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --max-context 32768 \
  --max-tokens 256 \
  --temp 1.0 \
  --top-p 1.0 \
  --min-p 0.005 \
  --seed 42 \
  --prompt "Explain the difference between Gated Delta Product layers and sparse MQA layers in three bullets."
```

Pass `--no-chat` to tokenize a raw prompt without wrapping it in `<s>[INST]...[/INST]`.

## Context sizing & VRAM budgeting

NemoChonk's hybrid 32-GDP + 8-DSA architecture keeps per-token cache growth small because only the 8 DSA layers (plus 1 MTP DSA layer when MTP is enabled) scale with `--max-context`:

- **Fixed GDP recurrent + replay log state (32 layers):** 2.21 MiB per GDP layer (**70.6 MiB** total, independent of `--max-context`).
- **Per-token DSA cache (`nemochonk_kernels_dsa.zig`):** `1,024 B` exact BF16 KV (`256` K + `256` V in BF16, 1 KV head) + `132 B` FP8 indexer (`128` FP8 keys + `1` F32 scale) = **1,156 B/token per DSA layer**.
  - Target only (`--no-mtp`, 8 DSA layers): **9,248 B/token** (`9.03 KiB/token`).
  - Target + 1-layer MTP (9 DSA layers): **10,404 B/token** (`10.16 KiB/token`).
- **Model weights:** 28 routed MoE layers (`1.59 GiB` MXFP4 per layer, plus `1.59 GiB` for the MTP MoE layer), exact BF16 `tok_emb` (`1.50 GiB`) and `lm_head` (`1.50 GiB`), optional ASCII-32K draft shortlist (`192 MiB`), dense FFNs, GDP/DSA projections, and shared experts. Check the exact resident breakdown printed on every boot: `VRAM=<total> GiB (weights=<w> state=<s> scratch=<sc>)`.

| `--max-context` | DSA cache (`--no-mtp`, 8 layers) | DSA cache (MTP on, 9 layers) | Fixed GDP state (32 layers) | Recommended use |
| ---: | ---: | ---: | ---: | --- |
| `8192` | `72.3 MiB` | `81.3 MiB` | `70.6 MiB` | Default smoke tests and short single-turn prompts |
| `32768` | `289.0 MiB` | `325.1 MiB` | `70.6 MiB` | Everyday coding, tool loops, and multi-turn chat |
| `131072` | `1.13 GiB` | `1.27 GiB` | `70.6 MiB` | Full-repository context on 96–128 GiB UMA systems |
| `262144` | `2.26 GiB` | `2.54 GiB` | `70.6 MiB` | Long-document analysis with headroom for 4 prefix snapshots |
| `1048576` | `9.03 GiB` | `10.16 GiB` | `70.6 MiB` | Full native 1M window (budget extra RAM for prefix snapshots or pass `--no-prefix-cache`) |

## Bit-exactness verification

### 1. Golden numerical & MTP-vs-Plain parity (`model-bench`)

`vulkan_tf model-bench` compares plain greedy decoding against both linear MTP and dynamic tree MTP (reporting `exact=<matched>/<total>`) and, when `--golden` is supplied, validates blocks `{0, 1, 2, 3, 4, 38, 39}`, `h_final`, target logits, MTP step-1 logits, greedy token parity, and 128-token MTP-vs-Plain identity:

```sh
# Built-in prose & code plain vs linear/tree MTP exactness check
./zig-out/bin/vulkan_tf model-bench /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --max-context 8192 \
  --prompt-len 1024 \
  --tokens 128

# Optional: compare against a reference golden.bin tensor & token dump
./zig-out/bin/vulkan_tf model-bench /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --golden /path/to/golden.bin \
  --prompt-len 1024 \
  --tokens 128
```

Every drafted run must report `exact=128/128` against the plain run on the same prompt and device.

### 2. Served greedy repeatability & `--no-mtp` check

Send the same greedy request (`"temperature": 0.0`, `"seed": 42`) twice to `vulkan_tf serve`, and compare the saved output against a second server started with `--no-mtp --no-copy`:

```sh
REQ='{"model":"NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"List the first 10 Fibonacci numbers separated by commas."}],"max_tokens":64,"temperature":0.0,"seed":42}'

curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d "$REQ" \
  | python3 -c "import json,sys; r=json.load(sys.stdin); print(r['choices'][0]['message']['content'])" > /tmp/nc_mtp.txt

# Repeat on a server started with --no-mtp --no-copy (saving to /tmp/nc_plain.txt), then diff:
diff -u /tmp/nc_plain.txt /tmp/nc_mtp.txt
```

## Tool-calling verification

`nemochonk_serve.zig` and `nemochonk_text.zig` render OpenAI `tools` inside `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`, stream `[THINK]...[/THINK]` segments into `reasoning_content`, and parse `[TOOL_CALLS]<name>[ARGS]<json>` (without injecting synthetic `[CALL_ID]` tags) into OpenAI `choices[0].message.tool_calls` with `finish_reason: "tool_calls"`.

Verify single-turn and multi-turn tool calls end-to-end against `vulkan_tf serve`:

```sh
# Turn 1: verify structured tool_calls emission and valid JSON arguments
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Preview",
    "messages": [
      {"role": "user", "content": "Check the weather in Tokyo using the get_weather tool."}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Return current temperature and conditions for a city.",
          "parameters": {
            "type": "object",
            "properties": {
              "city": {"type": "string"}
            },
            "required": ["city"]
          }
        }
      }
    ],
    "temperature": 1.0,
    "top_p": 1.0,
    "min_p": 0.005,
    "seed": 42,
    "max_tokens": 256
  }' | python3 -c '
import json, sys
r = json.load(sys.stdin)
c = r["choices"][0]
assert c["finish_reason"] == "tool_calls", f"expected tool_calls, got {c[\"finish_reason\"]}"
tcs = c["message"]["tool_calls"]
assert len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather", tcs
args = json.loads(tcs[0]["function"]["arguments"])
assert "city" in args, args
print("PASS tool call:", tcs[0]["id"], tcs[0]["function"]["name"], args)
'
```

For Turn 2, pass the assistant message (including its `tool_calls`) followed by a `{"role": "tool", "tool_call_id": "<id>", "content": "{\"temp_c\": 18, \"condition\": \"clear\"}"}` message; `nemochonk_text.zig` renders it into `[TOOL_RESULTS][TOOL_CONTENT]...[/TOOL_RESULTS]` and continues the conversation with prefix-cache reuse on the shared leading turns.

## CUDA on NVIDIA Blackwell (`tensorfold-nemochonk`)

The standalone native CUDA server builds the SM12.1 fatbins with `nvcc` and embeds them into the binary; no separate fatbin directory or weight conversion is needed at serve time. Point `serve` at the original `mistralai/NemoChonk-Nano-95B-A7B-Preview` directory containing `params.json`, `tekken.json`, `consolidated.safetensors.index.json` and its shards. Dense BF16 matrices are packed losslessly into LBF11 at load time and routed experts stay native MXFP4.

### 1. Build and kernel self-test

Use the Zig version in `.zig-version` (currently `0.17.0`) and a CUDA 13 `nvcc`. Build from the repository root:

```sh
zig build nemochonk-cuda-serve nemochonk-cuda-check -Doptimize=ReleaseFast \
  -Dnemochonk-nvcc=/usr/local/cuda-13.0/bin/nvcc -Dnemochonk-sm=121
```

- `./zig-out/bin/tensorfold-nemochonk` is the HTTP server (`serve MODEL [flags]`). Pass `-Dnemochonk-sm=120` for discrete workstation Blackwell GPUs (RTX PRO 5000/6000), or `-Dnemochonk-fatbins=DIR` to link prebuilt `nc_*.fatbin` images.
- `./zig-out/bin/tf-nemochonk-cuda-check --selftest` runs the synthetic CUDA kernel parity checks without loading the 95B checkpoint (including LBF11 GEMV parity, MXFP4 decode/LUT checks, DSA top-k exactness, and the head-screen 0-ULP and planted-fault controls). Passing it on GB10 does not by itself qualify long-prompt serving; use the served checks below for that.
- `zig build test-nemochonk-cuda-host test-nemochonk-long-graphs-host` runs the no-GPU host unit tests for config, runtime env, and long-context graph replay.

`libtfgrammar.so` is a dynamically loaded grammar runtime bundled in TensorFold release archives (`lib/` next to the binary); source builds of this target do not compile it. The runs below exported `LD_LIBRARY_PATH` pointing at a release `lib/` directory.

### 2. Serve with the OpenAI-compatible HTTP/SSE server

```sh
export LD_LIBRARY_PATH=/path/to/tensorfold-release/lib:${LD_LIBRARY_PATH:-}
./zig-out/bin/tensorfold-nemochonk serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 \
  --port 8000 \
  --name NemoChonk-Nano-95B-A7B \
  --context 32768 \
  --parallel 4 \
  --prompt-cache-gib 0
```

Family-admitted flags in `zig/src/families/nemochonk/cuda/serve_engine.zig` (unsupported combinations below are refused by name in `refusal()`):

| Flag / switch | Default | Verified behavior on `main` |
| --- | --- | --- |
| `--context N` | `16384` | Context window; must be within `1..max_position_embeddings` (1,048,576). Only the DSA layers scale KV/indexer cache with context. |
| `--parallel N` | `1` when unset | Requested lane count (`1..8` effective; `requestedLanes` caps at 8). Boot log prints the active lane count. |
| `--prompt-cache-gib F` | `1` GiB | Prefix-state cache budget (`0..1024`); pass `0` for cold-cache benchmarks. |
| `--checkpoint-slots N` | unset | Nonnegative snapshot slots. |
| `--no-drafts` | drafts on | Sets `drafts = false` (plain target baseline). Requests also accept `"draft": false` to measure plain decode on a drafting-enabled server. |
| `--drafter DIR` | unset | External DFlash2 checkpoint (`--drafter .../NemoChonk-Nano-95B-A7B-DFlash2`); mutually exclusive with built-in MTP. Refused with `--tp 2`. |
| `--tp 1` / `--tp 2` | `--tp 1` | `--tp` must be `1` or `2` (`--rank < --tp`). With `--tp 2`, `--drafter`, `--vision`, `exl3` checkpoints, and `--learn` are refused, and launch requires `--master` (or `NCCL_COMM_ID`) plus even `vocab_size` and divisible sharded dimensions. Not covered by the single-GB10 table below. |
| `--vision` | off | Loads the Pixtral CUDA tower (`head_dim=128`, `patch=14`, `merge=2`; `--vision-image-tokens`, `--vision-max-images`, `--vision-urls` also admitted). Refused with `--tp 2`. |
| `--learn` | off | TFSNAP persistent prefix learning (`--tp 1` only; refuses `--drafter`). `--slide`, `--recall`, `--record`, on-disk conversation states, and KV spill are refused cleanly. |
| `TF_NEMOCHONK_MTP` | `1` when MTP weights exist | `0` turns off the built-in MTP head only; context-copy drafts are still admitted by `modelFacts`. See [environment reference](../environment.md#nemochonk-runtime-settings). |
| `TF_NEMOCHONK_HEAD_SCREEN` | `1` | `0` disables the 0-ULP certified 4-bit shadow proxy LM head and evaluates the full LBF11 head. |
| `TF_NEMOCHONK_SHORTLIST` | `1` | `0` disables the exact 64K shortlist path and evaluates the full table. |
| `TF_NEMOCHONK_GRAPHS` | `1` | `0` forces eager launches instead of CUDA graph replay for steady decode. |
| `TF_NEMOCHONK_TP_GRAPHS` | `1` | `0` forces eager launches at `--tp 2` (requires `TF_NEMOCHONK_GRAPHS=1`; no effect at `--tp 1`). |
| `TF_ROCE_MAX_KB` | `4096` | Maximum shard size in KiB routed through one-shot RoCE all-gather at `--tp 2` (see [RoCE all-gather](../roce-gather.md)). |

Admitted checkpoint formats in `serve_engine.zig` are `mxfp4`, `mxfp8`, `bf16`, and `exl3` (with lossless LBF11 dense/LM-head projections at `--tp 1`), all keeping verbatim BF16 KV caches.

#### Two-rank CUDA (`--tp 2`) launch

On two GB10s over ConnectX-7 (set `NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA` as in [RoCE all-gather](../roce-gather.md#dgx-spark-gb10-dual-hca-connectx-7-setup)), start rank 1 and rank 0 with the same checkpoint and `--master <rank-0-ip>`:

```sh
# on rank 1
./zig-out/bin/tensorfold-nemochonk serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --tp 2 --rank 1 --master <rank-0-ip> --master-port 29551 --context 65536 --parallel 4

# on rank 0 (serves HTTP)
./zig-out/bin/tensorfold-nemochonk serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --tp 2 --rank 0 --master <rank-0-ip> --master-port 29551 --context 65536 --parallel 4 \
  --host 127.0.0.1 --port 8000 --name NemoChonk-Nano-95B-A7B
```

Unlike `vulkan_tf serve`, the native CUDA server's default sampling is the model-card setting (`temperature=1.0`, `top_p=1.0`, `min_p=0.005` on the boot line). Pass `"temperature": 0.0` per request for greedy parity checks. Thinking is on by default; `"chat_template_kwargs": {"enable_thinking": false}` switches thinking off.

At `--context 32768 --parallel 4`, one GB10 boot reported `54.22 GiB` packed LBF11 + MXFP4 weights and `56.70 GiB` total device allocation (`weights + state + scratch`, `mtp=true`, `graphs=true`); budget unified memory for roughly 57 GiB resident before concurrency headroom and prefix snapshots.

### 3. Measured GB10 numbers and drafter choice

Measured on one NVIDIA GB10 (`sm_121`, ~273 GB/s peak LPDDR5X bandwidth, 128 GiB unified memory), Zig `0.17.0`, `nvcc` CUDA `13.0` (`-Dnemochonk-sm=121`), checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` at revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`. Server binary built from `main` commit `157f6a34a5cc129de1170fe406f85cfdf6228f11` (the same NemoChonk CUDA sources as `7b05e03906`); each row is a fresh server started with `--context 32768 --parallel 4 --prompt-cache-gib 0`. Requests used the four non-logprobs prompts of `tools/receipt_prompts.json` (`max_tokens` 128 greedy prose/code/reasoning and 64 seeded at `temperature=0.8`), two timed rounds per arm after one warm-up; aggregate decode tok/s is `sum(tokens) / sum(decode_s)` per round.

| Configuration | Plain (`"draft": false`) aggregate tok/s | Drafted (`"draft": true`) aggregate tok/s | Notes |
| --- | ---: | ---: | --- |
| Default (`main` MTP + copy drafts + head screen on) | **32.47** (`32.46–32.50`) | **51.13** (`50.92–51.28`) | Greedy prompt tok/s: prose `45.2–46.2`, code `51.4–51.6`, reasoning `62.7–63.0`; seeded `~44.2`. Greedy and seeded `token_sha256` equal between drafted and plain. |
| `TF_NEMOCHONK_HEAD_SCREEN=0` (v1.5.0-like plain head path) | **30.11** (`29.95–30.27`) | **49.90** (`49.85–49.95`) | Head screen is a net win on plain GB10 decode too (~7.5%); drafted greedy unchanged within noise. |
| External DFlash2 (`--drafter .../NemoChonk-Nano-95B-A7B-DFlash2`) | **32.34** (`32.29–32.40`) | **34.99** (`34.97–35.01`) | Large drafted regression on GB10: `prose_greedy` drops to **22.19 tok/s** (below plain ~32.7 tok/s), `code_greedy` `40.54`, `reasoning_greedy` `49.11`. Keep default built-in MTP on GB10. |

Earlier tag `v1.5.0` (`63932098`) on the same machine and prompts measured ~`30.12` plain and ~`50.03` drafted aggregate tok/s, so updating an older release server to current `main` improves both plain and drafted decode with identical greedy and seeded token hashes.

Concurrent serving measured with `tools/bench_concurrent.py` against `--context 131072 --parallel 4 --prompt-cache-gib 8` (`--tokens 256 --reps 2 --temperatures 0 --levels 1,4 --alone --serial`):

| Prompt | C=1 aggregate tok/s | C=4 aggregate tok/s (per stream) | Exactness (`alone` / `serial`) |
| --- | ---: | ---: | --- |
| `code` | `54.2` | **`121.0`** (`30.5`) | `alone`: 8 equal, 0 unequal, 0 failed; `serial` vs `"draft": false`: 1 equal, 0 unequal |
| `chat` (thinking off) | `36.4` | **`102.1`** (`25.7`) | `alone`: 8 equal, 0 unequal, 0 failed; `serial` vs `"draft": false`: 1 equal, 0 unequal |

Decode on GB10 is memory-bandwidth-bound on lossless weights: in an `nsys --cuda-graph-trace=node` capture, GPU kernel busy time covered ~99% of the drafted decode span, LBF11 GEMVs ran at ~207–227 GB/s and MXFP4 expert GEMVs at ~205 GB/s. Adding lossy weight or KV quantization to chase discrete-GPU token rates is not admitted by TensorFold's exactness rules; improve throughput on multi-user boxes via `--parallel` lanes first. On discrete Blackwell cards with much higher memory bandwidth, see the RTX PRO 5000 (`sm_120`) receipts in [NemoChonk CUDA head-screen receipts](../receipts/nemochonk-cuda-head-screen/README.md) and [chunk-parallel DSA top-k receipts](../receipts/nemochonk-cuda-par-topk/README.md).

### 4. Served exactness checks on CUDA

Compare drafted greedy replies against plain decoding on the running CUDA server (`--alone` checks each concurrent reply against its solo run, `--serial` checks solo runs against `"draft": false`):

```sh
python3 tools/bench_concurrent.py http://127.0.0.1:8000 NemoChonk-Nano-95B-A7B \
  --tokens 256 --reps 3 --temperatures 0 --levels 1,4 --alone --serial --output concurrent.json
```

All cells must report `0` unequal and `0` failed. When qualifying a code change, use `tools/perf_receipt.py run` with `--base-bin`/`--head-bin` (and `--draft --check-draft` for drafted paths); its `verify` gate checks identical `token_sha256` against base on every prompt and drafted == plain tokens on the head.

## Apple Silicon Metal (`tensorfold-native`)

Build from the repository root with the [native toolchain](../../CONTRIBUTING.md#build-and-host-tests).
Point the server at the original Nano checkpoint directory containing `params.json`, `tekken.json`,
`consolidated.safetensors.index.json` and its shards. No conversion is needed.

```sh
zig build native -Dcpu=apple_m1 -Dversion=1.0.0
./zig-out/native/bin/tensorfold-native serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 --port 8080 --name nemochonk-nano --context 32768 --parallel 1
```

From another terminal:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":256}'
```

For native chat with `"stream": true`, collect `delta.tool_calls` by `index` and concatenate each call's
`function.arguments` fragments. Marked calls and bare `name[ARGS]{...}` calls for offered tools
arrive once, in model order, even if a tool header or its `call_` suffix spans chunks, or drafted
tokens complete several calls in one chunk (#12507). A `[TOOL_CALLS]` literal inside a bare
call's JSON arguments stays part of those arguments.

Use `--no-drafts` to compare against plain decode. For cold prompt measurements, pass
`--prompt-cache-gib 0`. The native adapter accepts `--parallel` from 1 through 8. Budget memory
for the requested context **per stream**.

## Standalone Metal front end (`engines/mlx_tf`)

The separate `mlx_tf` target has host checks for Mistral 5 configuration, Tekken v15 tokenization,
chat formatting and tool parsing. Run these from the repository root:

```sh
cd engines/mlx_tf
zig build --release=fast
zig build test
```

Use `tensorfold-native` above for Nano inference. Its context flag is `--context`, not `--max-context`.

## Troubleshooting

- **`UnsupportedBf16Wmma` on `vulkan_tf`:** Your Vulkan GPU or driver does not advertise BF16 cooperative matrix support (`VK_KHR_shader_bfloat16`). NemoChonk refuses FP16 fallback to preserve exact checkpoint arithmetic; update the GPU driver or run on BF16-WMMA-capable Radeon hardware.
- **Unbalanced tool-call JSON in multi-turn chats:** `vulkan_tf` aborts unbalanced JSON scans cleanly at a subsequent `[TOOL_CALLS]` boundary (`nemochonk_text.zig`), and `mlx_tf`'s `tool_mistral.zig` strips glued `call_<hex>` suffixes automatically.
- **Unexpected greedy output when using default requests:** Both `vulkan_tf generate` and `vulkan_tf serve` default to `temperature=0.0`, `min_p=0.0`. Explicitly send `"temperature": 1.0, "top_p": 1.0, "min_p": 0.005` in client requests for official model-card sampling.
- **Prefix-cache memory pressure at long context:** `vulkan_tf serve` keeps up to 4 exact prefix snapshots in memory. Pass `--no-prefix-cache` or lower `--max-context` when running near VRAM capacity.
