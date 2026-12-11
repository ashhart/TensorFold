# Magenta RealTime 3 (`mrt3_base`) on Metal

`google/magenta-realtime-3` is Google Magenta's 2.37B-parameter streaming full-duplex music generation and audio-to-audio accompaniment model. It listens to 48 kHz stereo audio at 25 Hz (one 40 ms frame / 1,920 stereo samples per step), conditions on MusicCoCa text style embeddings and a target instrument role, and generates 48 kHz stereo output one 40 ms frame at a time.

TensorFold implements the full stack natively in Zig and Metal with zero Python, TensorFlow, or LiteRT runtime dependencies:

- **Depthformer (2.307B params, BF16 on Metal):** 14-layer sliding-window encoder + 24-layer temporal decoder (self-attention with inference-time `DistanceAwareDropout` + cross-attention, both with prepended sink tokens) + 6-layer depth transformer autoregressively sampling 12 RVQ codebooks per frame — all encoded into a single Metal command buffer per 40 ms step.
- **SpectroStream (61.7M params, FP32 on Metal):** Causal 48 kHz stereo STFT/iSTFT (`N=960`, `hop=480`), 7-stage stereo-grouped causal Conv2D encoder + 8-level RVQ (`1 CB`) and 12-level RVQ + 7-stage Conv2DTranspose decoder (`1 CB`).
- **MusicCoCa Style Embedder + Flow Mapper (pure Zig CPU):** Native SentencePiece Unigram protobuf parser (`spm.model`), 12-layer bidirectional Transformer + attentional pooler (`text_encoder.tflite`), 1-step 8-layer DiT audio-space flow mapper (`mapper.tflite`), weighted multi-prompt blending in 768-D L2-normalized space, and 12-level RVQ (`pretrained_vector_quantizer.tflite`).
- **CLI & Live Jam Studio Server:** `magenta-rt3-generate` for batch generation, prompt schedules, and benchmarks; `magenta-rt3-server` for warm-resident HTTP + RFC 6455 WebSocket 25 Hz full-duplex streaming with an embedded browser Live Jam Studio UI.

## Checkpoint & Assets

Pinned checkpoint revision: `google/magenta-realtime-3@d432ee581d834114ee99e1b11cca1b1d91f5b61b` (Apache 2.0 / Google Magenta license; check the upstream model card for terms).

```sh
hf download google/magenta-realtime-3 \
  --revision d432ee581d834114ee99e1b11cca1b1d91f5b61b \
  --local-dir ~/models/magenta-realtime-3
```

Expected files under `~/models/magenta-realtime-3/`:

- `mrt3_base.safetensors` (8.8 GiB, 510 F32 tensors: 413 Depthformer + 97 SpectroStream; loaded onto Metal as 4.61 GB BF16 Depthformer + ~247 MB FP32 SpectroStream)
- `musiccoca/spm.model`, `musiccoca/text_encoder.tflite`, `musiccoca/mapper.tflite`, `musiccoca/pretrained_vector_quantizer.tflite`

`magenta-rt3-generate` and `magenta-rt3-server` default `--musiccoca-dir` to `<checkpoint_dir>/musiccoca`.

## Build

```sh
zig build -Doptimize=ReleaseFast magenta-rt3-generate magenta-rt3-server
```

Metal shaders compile at runtime via `MTLDevice.newLibraryWithSource` (`math_functions = .precise`), so building does not require Xcode's offline `MetalToolchain` component.

## Command Line (`magenta-rt3-generate`)

### Text-to-music (48 kHz stereo WAV)

```sh
./zig-out/bin/magenta-rt3-generate \
  --checkpoint ~/models/magenta-realtime-3/mrt3_base.safetensors \
  --prompt "warm jazz piano" \
  --duration 8.0 --seed 7 \
  --output /tmp/jazz_piano.wav
```

### Weighted multi-prompt blending & time-scheduled morphing

```sh
# Blend prompts in 768-D MusicCoCa embedding space before RVQ
./zig-out/bin/magenta-rt3-generate \
  --checkpoint ~/models/magenta-realtime-3/mrt3_base.safetensors \
  --prompt "disco funk:0.7, warm jazz piano:0.3" \
  --duration 6.0 --seed 42 --output /tmp/blend.wav

# Morph style prompts along a timeline
./zig-out/bin/magenta-rt3-generate \
  --checkpoint ~/models/magenta-realtime-3/mrt3_base.safetensors \
  --schedule "0s:ambient synth pad;4s:lo-fi hip hop beats;8s:disco funk" \
  --duration 12.0 --seed 1 --output /tmp/morph.wav
```

### Full-duplex audio-to-audio accompaniment

Accepts mono or stereo 16/24/32-bit PCM or 32-bit float WAV files at any sample rate (automatically resampled to 48 kHz via a 16-tap Hann-windowed sinc resampler):

```sh
./zig-out/bin/magenta-rt3-generate \
  --checkpoint ~/models/magenta-realtime-3/mrt3_base.safetensors \
  --input-audio input.wav \
  --prompt "disco funk" \
  --role bass+drums \
  --cfg-style 1.4 --cfg-audio 0.6 --cfg-role 3.6 \
  --input-gain-db 0 --seed 42 \
  --output /tmp/accompaniment.wav
```

Supported `--role` values: `masked` (default, free generation), `bass`, `drums`, `other`, `bass+drums`, `bass+other`, `drums+other`, `bass+drums+other`.

### Key CLI flags

| Flag | Default | Meaning |
| --- | --- | --- |
| `--checkpoint FILE` | required* | Path to `mrt3_base.safetensors` (`*` omit only with `--synthetic-bench`) |
| `--musiccoca-dir DIR` | `<ckpt>/musiccoca` | Directory containing `spm.model` and MusicCoCa `.tflite` files |
| `--prompt TEXT` | none | Plain text prompt or weighted blend `"a:0.7, b:0.3"` |
| `--schedule SPEC` | none | Semicolon-separated timeline `"0s:prompt1;4s:prompt2"` |
| `--no-mapper` / `--mapper-seed N` | mapper on / `0` | Disable `mapper.tflite` audio-space flow mapper, or set its noise seed |
| `--style-rvq N` | `6` | Active MusicCoCa RVQ levels (1–12; upstream eval default is 6) |
| `--input-audio IN.wav` | none | Input audio track for full-duplex accompaniment (auto-resampled to 48 kHz) |
| `--input-gain-db F` | `0.0` | Pre-encode input gain in dB |
| `--forced-silence-sec F` | `0.0` | Force silent SpectroStream tokens for the opening N seconds |
| `--role ROLE` | `masked` | Target instrument role for accompaniment |
| `--cfg-style` / `--cfg-musiccoca` | `1.4` | Distilled CFG scale for style conditioning |
| `--cfg-audio` | `0.6` | Distilled CFG scale for input-audio conditioning |
| `--cfg-role` | `3.6` | Distilled CFG scale for instrument role conditioning |
| `--temperature` / `--top-k` / `--dad-alpha` | `1.0` / `30` / `0.9` | RVQ sampler temperature, top-k, and `DistanceAwareDropout` alpha |
| `--duration SEC` / `--frames N` | `25` frames (1 s) | Output length (defaults to input WAV length when `--input-audio` is set) |
| `--codec-roundtrip` | off | Bypass Depthformer to verify SpectroStream encode/decode fidelity |
| `--synthetic-bench` | off | Run 2.3B throughput benchmark with synthetic weights (no checkpoint required) |

## Live Jam Studio Server (`magenta-rt3-server`)

Loads `mrt3_base.safetensors` and MusicCoCa once, stays resident on Metal, and binds `0.0.0.0:8090` by default:

```sh
./zig-out/bin/magenta-rt3-server \
  --checkpoint ~/models/magenta-realtime-3/mrt3_base.safetensors \
  --host 0.0.0.0 --port 8090
```

Open `http://<host>:8090/` in any browser for the embedded **Live Jam Studio**:

- Real-time 48 kHz stereo WebAudio streaming at 25 Hz
- Multi-prompt DJ mixer with live weight sliders and genre presets
- Live role, CFG, temperature, top-k, mapper toggle, and KV reset controls
- Full-duplex live microphone/line-in or uploaded WAV loop streaming into the model
- Built-in client-side 48 kHz stereo WAV recording & live telemetry HUD (`ms/frame`, `x RT`, buffer depth, RVQ tokens)

### HTTP & WebSocket API

| Endpoint | Protocol | Description |
| --- | --- | --- |
| `GET /` | HTML | Self-contained Live Jam Studio UI (no external CDNs) |
| `GET /health` | JSON | Readiness probe (`status`, `model`, `sample_rate`, `frame_rate`, `mapper`) |
| `GET /v1/info` | JSON | Loaded GPU footprint, codec/MusicCoCa/mapper availability, audio framing |
| `POST /v1/audio/music` | JSON -> `audio/wav` | Batch generation (`prompt`/`prompts`, `duration_s`/`frames`, `role`, `cfg_*`, `temperature`, `top_k`, `seed`, `use_mapper`, `input_audio_b64`, `input_gain_db`) |
| `GET /v1/stream` | WebSocket (RFC 6455) | Full-duplex 25 Hz stream: send JSON `{"type":"config",...}` / `{"type":"reset"}` and optional binary PCM16 stereo frames (`7,680` bytes = 1,920 samples); receive binary PCM16 stereo frames (`7,680` bytes) and periodic JSON `stats` |

Example batch request:

```sh
curl -sS http://127.0.0.1:8090/v1/audio/music \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"warm jazz piano","duration_s":4.0,"seed":7}' \
  -o /tmp/api_jazz.wav
```

## Architecture & Numerics Notes

- **Exact checkpoint schema validation:** [names.zig](../../zig/src/families/magenta_rt3/names.zig) validates all 510 tensor names and shapes against the real `mrt3_base.safetensors` header fixture and refuses missing, extra, or mismatched tensors.
- **Primer-hybrid RMSNorm & LayerNorm:** Encoder, temporal decoder, and depth transformer blocks apply `x + post_norm(sublayer(pre_norm(x)))` with plain multiplicative gamma (`eps = 1e-6`, FP32 variance reduction). `encoder_ln` and `depth_body/final_ln` run in FP32.
- **Attention:** NeoX half-split RoPE (`theta = 10000`), sliding-window ring KV cache (`W = 500`), prepended `sink_scalars` with legacy numerics, and inference-time `DistanceAwareDropout` (`rate = 0.999`, `alpha = 0.9`, unrenormalized) on temporal self-attention only.
- **SpectroStream parity:** 2 stereo channel groups split across blocks 0–5 and recombined at block 6 (`5` freq bins), `semicausal` encoder resample history length `kt - st`, spatially flipped `Conv2DTranspose` kernels `(kt-1-dt, kf-1-df)`, and GPU-side stereo split/concat (1 CB encode, 1 CB decode).

## Measured Performance & Kernel Contract Receipts

Measured on **Apple M5 Ultra** (`applegpu_g17`, 512 GB unified memory, macOS, Zig `0.17.0`, `-Doptimize=ReleaseFast`, uncontended GPU):

| Workload | Steady Latency | Real-Time Speed (vs 40 ms) |
| --- | --- | --- |
| Depthformer BF16 only (`--no-codec`) | `17.19 ms/frame` | `2.33x` realtime |
| SpectroStream FP32 round-trip (`--codec-roundtrip`) | `7.20 ms/frame` | `5.55x` realtime |
| Full-duplex Depthformer + SpectroStream (`mrt3_base.safetensors`) | `21.54–24.48 ms/frame` | `1.63–1.85x` realtime |
| MusicCoCa text + `mapper.tflite` + 12-level RVQ (CPU, per prompt change) | `~290–350 ms` | one-time per prompt edit |

### Verification Commands & Receipts

```sh
zig build test-magenta-rt3                       # Host schema, STFT/resampler, SPM, MusicCoCa, mapper, WS, Metal GPU parity
zig build -Doptimize=ReleaseFast magenta-rt3-contract  # Metal Gates 1-4 + planted control + 20 live Gate 5 limits
zig build test-kernel-contract                   # Host kernel-contract suite & launch-limit registry
```

Live Metal contract summary on Apple M5 Ultra (`applegpu_g17`):

```text
PASS nonfinite metal magenta_rt3 mrt3_rmsnorm_bf16 (plain gamma): 3076 non-finite and 12284 finite outputs match the float64 classes
PASS repeat metal magenta_rt3 mrt3_rmsnorm_bf16 (plain gamma): five runs byte-identical (6144 bytes), inputs and guards untouched, no overlap
PASS shapes metal magenta_rt3 mrt3_rmsnorm_bf16 (plain gamma): 2 shapes within the float64 bound (worst 0.977 of the bound), 4 edges refused by the kernel
PASS sums metal magenta_rt3 mrt3_rmsnorm_bf16 (plain gamma): within its bound at k 3072
PASS nonfinite metal magenta_rt3 mrt3_gemv_bf16 (1 col/sg): 12288 non-finite and 3072 finite outputs match the float64 classes
PASS repeat metal magenta_rt3 mrt3_gemv_bf16 (1 col/sg): five runs byte-identical (6144 bytes), inputs and guards untouched, no overlap
PASS shapes metal magenta_rt3 mrt3_gemv_bf16 (1 col/sg): 13 shapes within the float64 bound (worst 0.981 of the bound), 3 edges refused by the kernel
PASS sums metal magenta_rt3 mrt3_gemv_bf16 (1 col/sg): within its bound at k 12288; fp16 sums would miss 2087x, bf16 256.0x
CONTROL control magenta_rt3 mrt3_gemv_bf16 (bf16 accum): red at sums, as planted
SUMMARY magenta_rt3: 2 kernels (2 passed, 0 failed, 0 known), 1 controls (1 caught, 0 missed), 20 live limits (20 ok, 0 bad)
```

## Scope & Known Limits

- **Measured hardware:** Apple M5 Ultra (`applegpu_g17`) only. Other Apple Silicon chips (M1–M4) use standard Metal compute (no M5-only tensor units required) and are expected to run, but throughput on M1–M4 is unmeasured. CUDA, HIP, and XPU backends are not implemented yet.
- **Audio-clip style prompting:** MusicCoCa text prompting (`text_encoder.tflite` + `mapper.tflite` + RVQ) and full-duplex audio-to-audio accompaniment (SpectroStream encoder) are implemented natively; `audio_preprocessor.tflite` + `music_encoder.tflite` (extracting a MusicCoCa style vector from a reference audio clip) are not yet ported.
- **Single active Metal session:** `magenta-rt3-server` holds one warm streaming `Engine` instance and serializes client sessions cleanly.
