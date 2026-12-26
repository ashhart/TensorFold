# BF16 and MXFP4 host checks

Run from the repository root with the Zig version in `.zig-version`.

```sh
zig build test-bf16-round test-gpt-oss-host test-gpt-oss-fast
```

These checks also run under `zig build test`. They need no checkpoint, GPU or proof tools.

* [BF16](../../../zig/tests/bf16_oracle.zig) compares all 65,536 high words with seven low words each, including the two neighbors of a tie, low-only NaN payloads and the last carry. It checks the rounded bits and expanded value. For direct FP64 conversion it visits each positive finite BF16 interval and its negative counterpart, using the midpoint and both adjacent FP64 values. The last midpoint uses the hypothetical next magnitude 2^128 and rounds up to infinity.
* [MXFP4](../../../zig/src/families/gpt_oss/mxfp4_test.zig) uses the existing FP64 field decoder as its reference. The 3 × 5 × 17 blocks have distinct scales and byte patterns. Each block visits all 256 byte values across 16 passes in both nibble orders. The block and row readers must match each decoded bit pattern, including signed zero.

## Optional arithmetic proof

Put `antt` and `antt-core` on PATH, and supply the matching AnTT library directory containing `native`. The replay uses the [Rattle source tree](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) as its reference revision.

```sh
python3 tools/zig/bf16_oracle/replay.py --prove "$ANTT_LIB"
```

[BF16.nearest](Nearest.antt) proves the unsigned integer bias used by [bits](../../../zig/src/core/bf16_round.zig) selects the lower or upper word according to the discarded half, and picks the even word at a tie. The bound through `0xff800000` includes every non-NaN FP32 word. Neither the biased sum nor the result overflows its intended width. The proof models the arithmetic branch only. NaN quieting, Zig compilation and FP64 conversion remain outside the theorem. Changing the bias from 32767 to 32768 in a scratch copy should fail the proof.

## Optional linked Rattle comparison

The linked check needs an experimental Linux AArch64 port with `rattle-validate` and `rattle-linux` on PATH, plus Zig, GCC and GNU objcopy. The upstream x86-64 distribution alone cannot run this step. Use only a trusted local toolchain. The script compiles and executes a temporary test binary.

```sh
python3 tools/zig/bf16_oracle/replay.py
```

The validator must emit `input.rt`, `app` and `facts.json` with an image digest, entry ID and per-function instruction words. The driver checks the source and image, exports the single [helper](nearest.rt) from a separate assembly build and compares its linked bytes with the validated words before calling it on the same 458,752 FP32 inputs. This checks instruction identity and sampled behavior. It does not establish whole-program correctness or device parity.
