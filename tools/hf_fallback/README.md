# Experimental Hugging Face fallback

The bridge is disabled by default. A native architecture always stays on TensorFold's native path,
including architectures served by another native build. This is an experimental compatibility bridge;
model support depends on the installed Transformers version and checkpoint assets.

```sh
tensorfold serve ./day-zero-model --hf-fallback --hf-fallback-device auto
TF_HF_FALLBACK=1 tensorfold serve Org/DayZero
```

The native checkpoint resolver must first find local `config.json` metadata, including for repo IDs in
the Hugging Face cache. An uncached repo is refused before handoff: download it first. Missing weights
may subsequently be fetched by Transformers. `trust_remote_code` is always false.

Install `torch`, `transformers` and `accelerate` in the selected Python environment. Install a PyTorch
build for the intended device. Automatic selection prefers CUDA (reported as `rocm` on a HIP build),
then MPS, then CPU. An explicitly unavailable device fails. `TF_HF_FALLBACK_PYTHON` names one executable,
not a shell command. The default is `python3` from a nonempty PATH entry.

Keep `tools/hf_fallback/` together under the repository or executable installation root. Script lookup
checks the executable directory and up to three parents, then the current repository root. Resolved
script symlinks must stay within the candidate root. The Python interpreter receives direct argv.

```sh
tensorfold serve ./day-zero-model --hf-fallback --api-key-file ./bridge-token \
  --hf-fallback-cache-dir ./bridge-cache
python3 tools/hf_fallback/server.py --model Org/DayZero --device cpu --revision COMMIT
```

The CLI forwards the resolved checkpoint directory, host, port, bridge device, optional cache directory
and API key file. Raw native API keys are refused on handoff; use `--api-key-file`. Non-loopback binding
requires a key file. Every endpoint enforces authentication when configured. Loopback serving accepts
only `127.0.0.1`, `[::1]` and `localhost` Host headers, with the actual port when one is supplied.
The key file must be a regular file with owner-only permissions (`chmod 600`); symlinks and special
files are refused. The entire file, including surrounding whitespace, is limited to 4096 bytes.

`GET /health` and `/v1/models` report the exact selected device, model type and endpoint capabilities.
Configuration and tokenizer initialization precede HTTP startup; model weights load on first use.
Native distributed, confidential, execution witness and inherited socket modes are unavailable.
Fallback requires `--tp 1` and `--rank 0`, with stage and distributed rank/world environment settings unset.
Other native tuning flags do not configure this separate Python runtime.

`POST /v1/chat/completions` accepts model, messages, max_tokens, temperature, tools, n=1 and stream.
Unimplemented chat parameters are refused. Omitted temperature defaults to zero, setting
`do_sample=False` and `num_beams=1`. Sampling requires an explicitly positive temperature.
Reasoning inside complete `<think>...</think>` blocks becomes `reasoning_content`. Complete JSON
`<tool_call>` blocks become OpenAI function tool calls. Tool execution is the client's responsibility;
model-specific tool syntaxes outside that representation are unsupported. Tool definitions and history
use the checkpoint's chat template. Models without an appropriate template fail explicitly.

SSE responses emit role, reasoning, content, tool call and final finish/usage chunks, followed by
`[DONE]`. This slice buffers generation before emitting SSE; it makes no token latency claim.
Vision uses the processor's multimodal chat template. Images must be base64 data URIs, limited to
8 MiB and 16 million pixels each. Local filesystem image paths are disabled and return a clear HTTP 400
error, including absolute paths, relative paths, parent traversal and symlinks. Remote image URLs are refused.

`POST /v1/embeddings` returns attention-mask-weighted mean pooled, L2 normalized hidden states as float
vectors. `POST /v1/rerank` sorts document/query cosine similarities and supports `top_n`. This generic
reranker does not substitute for a checkpoint's trained cross-encoder scoring head.

The optional SSD cache stores complete greedy responses and prompt identity metadata, not tensor KV
prefix state. SHA-256 keys bind model identity, resolved revision/local file stamps, runtime versions,
device, canonical messages, image bytes, tool definitions and generation parameters. Sampled requests
bypass it. The directory is owner-only (0700), records are 0600, writes use fsync and atomic rename,
and malformed or checksum-invalid records miss. Cache entries have no eviction policy in this slice.

Run the contracts with `python3 -m unittest tools/hf_fallback/test_hf_fallback_server.py` or
`zig build test-hf-fallback-host`. Tests use stdlib numeric/library fakes and in-memory HTTP connections;
they need neither optional dependencies, model downloads, sockets nor a GPU. CUDA, ROCm and MPS device
selection is tested with stubs, not qualified on physical devices.

Adapter interfaces follow the Transformers [generation API](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
and [multimodal templates](https://huggingface.co/docs/transformers/main/en/chat_templating_multimodal).
