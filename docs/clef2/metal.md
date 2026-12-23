# Comparing Metal decisions to GB10

I used the same BF16 checkpoint at `0fe0dd34811ce7402715d7f37ea48ae3147394df` on an Apple M5 Max with 128 GiB unified memory, macOS 27.2.1 (26B131), Zig 0.17.0 and Apple Metal compiler 32023.922. Set `MODEL` to the existing snapshot path. Build with the Metal toolchain available through `xcrun` and start the server with the video decoder installed beside it.

```sh
zig build native -Doptimize=ReleaseFast -j8
unset TF_QWEN4_Q8_BACKBONE
TF_METAL4=1 zig-out/native/bin/tensorfold-native serve "$MODEL" \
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

The optional `--check-cuda-vision` check compares the complete text control and eight visual responses against GB10 using the checksums in `tools/clef2_smoke.py`. Adding `--prefill` checks all five prefill boundaries as well. Either mismatch exits nonzero. Both backends returned SHA-256 `f4d1b769a1b9e730fbca30ff464a0bc8e92f3b2c4cded53b0b11ca52b2f12eea` for the ordered array serialized with `json.dumps(replies, sort_keys=True, allow_nan=False)`. The largest visual shift from the publisher's BF16 probabilities was 0.000222474.
These checks cover the System One responses for the pinned synthetic inputs. Intermediate tensors can differ despite identical replies. This comparison does not establish parity for quantized checkpoints, generation, arbitrary media or other GPU and library versions.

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
