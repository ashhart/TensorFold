# TensorFold Pocket

A page that runs one small llama model in the browser and on the native server, and shows whether the tokens match.
It has no build step, no dependencies and no bundled binary.

| Lane | Where it runs | How it stays exact |
| --- | --- | --- |
| WebAssembly | this tab | 64-bit floats, in the operation order of the `native-cpu` engine |
| WebGPU | this tab | doubles built from 32-bit integers, because WGSL has no 64-bit floats |
| Native | your machine | the server's own reply, streamed over a WebSocket to `/v1/responses` |
| Relay | both | the tab starts the reply, then the server continues it from the text |

## Run it

From the repository root, prepare the model and serve the page, then open <http://127.0.0.1:8099> and press Run:

```bash
python3 web/pocket/prepare_model.py
python3 -m http.server 8099 --bind 127.0.0.1 --directory web/pocket
```

With no server running, the page compares its replies with one recorded from native.
The recording covers the default prompt and up to 256 tokens.

For a live comparison on any prompt, build the CPU server and start it in a second terminal:

```bash
zig build native-cpu -Doptimize=ReleaseFast
zig-out/native-cpu/bin/tensorfold-native serve web/pocket/pocket.gguf --allowed-origin http://127.0.0.1:8099
```

`prepare_model.py` downloads stories260K, a 1.2 MB story model, and checks its SHA-256.
`--source FILE` prepares a GGUF of your own instead.
It copies the tensors unchanged and replaces the chat template, so that the page and the server read the same prompt.

## What the badge means

| Badge | Meaning |
| --- | --- |
| BIT-EXACT | A reply made in the tab has the server's token ids and its `token_sha256`, and no other check disagrees |
| MATCHES A RECORDING | No server replied, but the tab's reply equals the one recorded for this model and prompt |
| NOT EXACT | A reply differs, or the GPU got a result wrong; the badge names the first difference |
| LOCAL ONLY | WebGPU and WebAssembly agree, but there was no native reply to the same prompt, live or recorded |
| NO PARITY CLAIM | Nothing was compared |

Before a WebGPU reply counts, the page compares 8,192 single operations with WebAssembly,
and rows of quantized matrices with the words that native's own functions gave for them.
After it, the page compares every K/V value, the last logits and the last attention shares.

## Quantized rows

`wgsl/` holds the GPU kernels for quantized matrices and their check:

| File | What it holds |
| --- | --- |
| `quant.wgsl` | The kernels. They use the doubles of `forward.wgsl`, so the two files are compiled as one |
| `quant.js` | GGUF blocks repacked as native repacks them, and the same rows in JavaScript's doubles |
| `rows_check.js` | 25 fixed cases: similar numbers, extreme ones, and sums that leave nothing but their rounding |
| `native_rows.json` | The SHA-256 of native's words for each case |

- **Q4, Q6 and Q8.** A row times `x` is the sum over its groups of `scale * sum(x * code) + bias * sum(x)`.
  Each step rounds to a double, and the row's end rounds to FP32, as in `zig/src/core/gguf_dequant.zig`.
  If the numbers of a group have similar exponents, no addition inside the group can round.
  For 4-bit codes that means at most 20 apart, for 8-bit codes 16.
  The shader then adds 64-bit integers, which is faster and gives the same bits.
- **FP8.** A weight is its e4m3 code times the scale of its block of 128 rows and columns.
  A double holds each weight and each product with `x` exactly, so only the additions round.
  GGUF has no FP8 type, so the page checks these rows but no model here uses them.
- A NaN counts as a NaN whatever its bits.

## Limits

- The model must be a llama GGUF with a SentencePiece vocabulary that has scores.
  Its tensors can be F32, F16, BF16, Q4_0, Q4_1, Q4_K, Q6_K or Q8_0. A Q4_K_M file uses Q4_K, Q6_K and F32.
  Its rope base must be 10000, 100000, 500000 or 1000000. The page runs up to 4,096 tokens of context.
- The recorded replies come from a Linux x86-64 `native-cpu` build.
  Other systems and backends may round `exp`, `sin` and `cos` differently, and the badge then turns red.
- Open the page from `http://127.0.0.1`. Browsers switch off hashing and WebGPU on plain HTTP pages from elsewhere.
- The server must run without an API key, because a page cannot send one when it opens a WebSocket.
- WebGPU is the slow lane: integer doubles take many steps per operation.
- The name has nothing to do with the pockets of Living Weights.

## Check a browser

This checks the page in a real browser. It needs Node 22, but no server build and no model download:

```bash
node web/tests/pocket/browser_check.mjs
```

It prints an address to open. The page then repeats 14 replies that native gave to seven small test models.
Three of the models are quantized.
In five of the seven the best logits lie one ULP apart, so a small rounding error changes tokens.
The command ends with 0 only if every reply is exact, on WebGPU too.

To start a browser as well, add its command, which gets the address last: on macOS, `browser_check.mjs open`.
Chrome on Linux may need `google-chrome --enable-unsafe-webgpu --enable-features=Vulkan` before it offers WebGPU.

## Tests

`node --test web/tests/pocket/*.test.mjs` needs Node 22 and no browser. It runs the shader on a WebGPU stand-in.
`node web/tests/pocket/record_native.mjs zig-out/native-cpu/bin/tensorfold-native` records the native replies again.
It also records `recorded.json`, the page's own reply, if `pocket.gguf` is there.
The replies of the quantized models, in `native_quant.json`, come from native's forward step, called without a server.
`record_native.mjs` does not record them again, but it stops if the server gives other tokens.
