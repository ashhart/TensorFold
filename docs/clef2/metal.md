# Comparing Metal decisions to GB10

The host joint head uses FP32 fused multiply-adds for query-key scores and attention-weighted values unless GB10 replay is selected. The default Metal path uses FP32 fused multiply-adds in logical K order for Clef projections, with one round-to-nearest-even BF16 conversion at output. Metal flushes subnormals on the tested M5 Max, so tiles at risk of underflow use a gradual-underflow implementation. The kernel contract checks cancellation, subnormal inputs and results, halfway ties and precision across projection chunks.

**The default fails the GB10 response and publisher accuracy checks below.** For a comparison against the pinned CUDA responses, set `TF_CLEF_METAL_GB10=1` explicitly at startup. This selects a different shader library with lossy product alignment and intermediate BF16 rounding. The switch applies to the entire decision engine, including attention, recurrent layers and vision. Unset or `0` selects strict arithmetic. The server never switches policies in response to an input or an error.

I used the same BF16 checkpoint at `0fe0dd34811ce7402715d7f37ea48ae3147394df` on an Apple M5 Max with 128 GiB unified memory, macOS 27.2.1 (26B131), Zig 0.17.0 and Apple Metal compiler 32023.922. Set `MODEL` to the existing snapshot path. Build with the Metal toolchain available through `xcrun` and start the server with the video decoder installed beside it.

```sh
zig build native -Doptimize=ReleaseFast -j8
unset TF_QWEN4_Q8_BACKBONE
TF_CLEF_METAL_GB10=1 TF_METAL4=1 zig-out/native/bin/tensorfold-native serve "$MODEL" \
  --name Cloudflare/clef-2 --host 127.0.0.1 --port 8888 --no-update-check \
  --parallel 1 --context 8192 --no-drafts --vision
```

Run these clients from the repository root in a second terminal. The VP8 fixtures use GStreamer or FFmpeg locally. The text replay reads the two pinned files from Git history before the receipts directory was removed. Use a checkout containing that revision.

```sh
python3 -I -B tools/clef2_smoke.py --check-reference --check-cuda-vision --prefill
(
  set -e
  replay=$(mktemp -d)
  trap 'rm -f "$replay/clef_replay.py" "$replay/clef96.json"; rmdir "$replay"' EXIT
  ref=7b0a0971abb87116ce26ee764c0b53e48f1358b5
  for file in clef_replay.py clef96.json; do
    git show "$ref:docs/receipts/clef2-gb10/$file" > "$replay/$file"
  done
  python3 -I -B "$replay/clef_replay.py"
)
```

The optional `--check-cuda-vision` check compares the complete text control and eight visual responses against GB10 using the checksums in `tools/clef2_smoke.py`. Adding `--prefill` checks all five prefill boundaries as well. Either mismatch exits nonzero. The opt-in and the pinned CUDA run returned SHA-256 `f4d1b769a1b9e730fbca30ff464a0bc8e92f3b2c4cded53b0b11ca52b2f12eea` for the ordered array serialized with `json.dumps(replies, sort_keys=True, allow_nan=False)`. The largest visual shift from the publisher's BF16 probabilities was 0.000222474.
These checks cover the System One responses for the pinned synthetic inputs. Intermediate tensors can differ despite identical replies. This comparison does not establish parity for quantized checkpoints, generation, arbitrary media or other GPU and library versions.

## Decision accuracy and timing

The three text suites contain 96 records, 281 questions and 722 options. Each arm used the same checkpoint, one lane and 8,192 context. The replay compares full response hashes against recorded GB10 results and probabilities against the publisher. It includes three repeat requests per suite. Both arms had stable repeats. The general generation quality harness requires token continuations, which System One does not return.

| Arithmetic | Suite | Mean KL (nats) | Max absolute error | Top changes | Option crossings at 0.5 | GB10 hash |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| FP32 | Original | 0.002538 | 0.167101 | 0 | 2 | Different |
| FP32 | Holdout | 0.002681 | 0.109755 | 1 | 4 | Different |
| FP32 | Fresh | 0.006073 | 0.175654 | 3 | 7 | Different |
| GB10 opt-in | Original | 0.000002896 | 0.002254 | 0 | 0 | Match |
| GB10 opt-in | Holdout | 0.000004605 | 0.003652 | 0 | 0 | Match |
| GB10 opt-in | Fresh | 0.000004359 | 0.004192 | 0 | 0 | Match |

The strict visual smoke test stopped at the text control (shift 0.010095). A diagnostic continuation through all eight media requests found a maximum visual shift of 0.000412345. The combined response hash differed. The opt-in passed the unmodified smoke test and the 0.005 bound.

For timing, start a fresh server per arm with the command above, changing the switch to `0` for strict. Run `python3 -IB tools/clef2_smoke.py --prefill` without the CUDA assertion to time both. These are single client wall times in seconds including the decision head, measured consecutively without competing builds.

| Tokens | FP32 | GB10 opt-in |
| ---: | ---: | ---: |
| 2,048 | 14.807 | 21.881 |
| 2,049 | 14.760 | 22.455 |
| 2,050 | 16.170 | 22.990 |
| 2,051 | 17.283 | 23.879 |
| 8,192 | 78.634 | 105.461 |

With the switch unset and with explicit `0`, the prefill digest was `22147c3a49ab753ebae8236934a6156c9a824af59fd6734e44ab1ebe76cc4de5`. The opt-in matched the CUDA digest `1a4ae00e91e652cbc83fde25f33f1006c7c6879c727d265f32aad872514c9cdc`.

## Locating the first difference

I checked five records with temporary CPU instrumentation. They were `fresh[2]`, `original[11]`, `holdout[4]`, `fresh[14]` and `fresh[5]`, using zero-based indices in the pinned replay. At the first attention hyper-connection down projection, both Metal paths received identical BF16 inputs and weights. For the first 64 rows and all 256 outputs, I accumulated each 8,192-term dot product in order with CPU FP32 fused multiply-adds and rounded once to BF16. Strict Metal matched all 81,920 outputs. The GB10 emulation differed on 21. For example, on `fresh[2]` at row 7, column 152, the CPU sum was `0xc1f98009`, rounded to `0xc1fa` by strict Metal and `0xc1f9` by the emulation.

On the same records I checked 72,960 sampled backbone projection values across layers 0, 5, 10, 15, 20, 25, 30, 35, 39 and readout, plus 75,525 joint-head projection values. The strict outputs matched the CPU calculation. This checks the sampled projections only. It does not establish that the complete default model meets the publisher's accuracy bound.

## Matching the arithmetic on CUDA

I ran the same text replay on a GB10 Spark (SM 121, CUDA 13.0) with the checkpoint and context above. Stock CUDA reproduced the pinned hashes. For a second control I used a temporary CUDA build that accumulated the backbone projections, delta matrix products, attention tiles and joint-head matrix products in logical K order with `__fmaf_rn` and `--ftz=false`. It retained the BF16 storage boundaries and the existing triangular solve. This was a diagnostic build, not a CUDA runtime option.

With only the backbone changed, CUDA reproduced all four top-choice changes relative to the publisher (`holdout[4].urgency`, `fresh[2].action`, `fresh[5].deadline` and `fresh[14].deadline`) and the same 13 option crossings as strict Metal. The full text hashes still differed from strict Metal. With the joint head changed too, CUDA and strict Metal produced the same hashes below. All nine repeated text requests were stable.

| Ordered responses | Shared SHA-256 for strict CUDA and strict Metal |
| --- | --- |
| Original | `de58b16d1319a0612d8247fdba4c6a9a3a393dbcd7259d67e7d9652bc26db09a` |
| Holdout | `3c431c1b7a61c82c5b6062c909fab411e407d777ee336e1d2e4a9e2c18be695d` |
| Fresh | `f27b87f300c80fa22f468c78bc9ec5ebd1f642eb216bdf9052a5288da50d26aa` |
| Five prefill lengths | `22147c3a49ab753ebae8236934a6156c9a824af59fd6734e44ab1ebe76cc4de5` |

On `fresh[2]`, the first CUDA projection above differed between stock and strict accumulation at three of 16,384 positions. At row 7, column 152, stock produced `0xc1f9` and strict produced `0xc1fa`, matching the respective Metal paths. In a separate 341 × 8,192 input with unit weights, stock cuBLAS returned zero for `[1, -1, 2^-30]` padded with zeros. Strict CUDA returned `0x3080`. Both preserved the isolated BF16 subnormal `0x0001`.

The text comparison isolates an arithmetic difference that also occurs on CUDA. It does not resolve the gap to the publisher or test strict CUDA vision.

## Reproducing FP32 rounding

On macOS, a change elsewhere in the executable can switch the implementation of `@exp` between Zig compiler-rt and libSystem. This changed the low bits of raw probabilities and the Qwen-VL rotary frequencies during the rebase. Clef computes the fixed 72-wide vision head's frequencies at compile time. Its macOS answer softmax uses the Zig 0.17 FP32 exponential restricted to nonpositive inputs after subtracting the maximum. The regression tests check the frequency table and a two-option probability that differs by one ULP between the two libraries.

## Focused Metal checks

Stop the server before running these checks. The offline compiler checks the launch limits for three M1 and three M2 targets. Only the M5 Max ran the kernels.

```sh
zig build test-clef2-metal-host test-qwen4-readout-host test-qwen4-host test-qwen4-metal-stages-host \
  test-golden test-steer test-kernel-contract -Dcpu=apple_m1 -j6 --summary all
zig test -framework Accelerate -lc --dep core -Mroot=zig/src/core/joint_schema/accelerate_test.zig \
  --dep sys --dep bf16_round -Mcore=zig/src/core/root.zig \
  -Mbf16_round=zig/src/core/bf16_round.zig -Msys=zig/src/platform/sys.zig
zig build tf-kernel-contract -Dcpu=apple_m1
(
  set -e
  offline=$(mktemp -d)
  trap 'rm -rf "$offline"' EXIT
  for seed in 27491 48879; do
    zig-out/bin/tf-kernel-contract --only 'metal clef2' --offline "$offline" --seed "$seed"
  done
)
```
