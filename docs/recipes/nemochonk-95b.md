# Mistral 5 NemoChonk 95B-A7B (Vulkan & Metal)

This recipe covers running Mistral 5 NemoChonk (`NemoChonk-Nano-95B-A7B-Preview`) bit-exact with its native checkpoint precision, official model-card sampling defaults, context sizing, and tool-calling verification.

## Backend status on `main`

| Backend | Binary / path | Status on `main` | Precision & hardware scope |
| --- | --- | --- | --- |
| **Radeon Vulkan** | `engines/vulkan_tf` (`vulkan_tf`) | **Full native serving (`generate`, `model-bench`, `serve`)** | Exact BF16 dense/LM-head/KV + native OCP MXFP4 routed experts + 1-layer MTP tree/copy drafting; requires Vulkan BF16 cooperative matrix support (`VK_KHR_shader_bfloat16`, e.g. RDNA 3.5 / Strix Halo UMA with 64 GiB+ VRAM). GPUs without BF16 WMMA are refused cleanly via `UnsupportedBf16Wmma` with zero FP16 fallback. |
| **Apple Silicon Metal** | `tensorfold-native` | **Native text serving** | One Metal device. Lossless BF16/LBF11 dense weights, native MXFP4 routed experts, BF16 KV and the checkpoint's own Tree-MTP drafter. |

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
the weights to BF16. Budget for TensorFold's normal dense-weight footprint. The routed experts
remain native MXFP4. TensorFold uses its own drafting path and does not import Tandem's optional
NVFP4 draft heads. Packed EXL3 execution, Tandem token parity and full-model device qualification
are outside this conversion check. The original Nano instructions below still apply without preparation.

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
