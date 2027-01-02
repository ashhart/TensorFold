# BF16 Rounding and Affine-4 Nibble Packing Formal Oracle

This directory holds machine-checked [AnTT](https://github.com/anthropics/rattle) proofs and an executable Rattle
reference oracle covering TensorFold's BF16 rounding (`zig/src/core/bf16_round.zig`) and MLX low-bit-first affine-4
packing (`zig/src/core/affine4_host.zig`):

- `Bf16Round.antt`:
  - `non_nan_no_u32_overflow`: for every non-NaN `u32` pattern, `u + 0x7fff + ((u >> 16) & 1)` never overflows `u32`.
  - `non_nan_preserves_sign`: non-NaN rounding stays in `u16` and preserves the IEEE-754 sign bit.
  - `rne_below_half`, `rne_above_half`, `rne_tie_even`, `rne_tie_odd`: exact round-to-nearest-even specification.
  - `round_idempotent`: every widened BF16 bit pattern `(h << 16)` rounds back to `h` unchanged.
  - `nan_stays_quiet_nan`: every FP32 NaN (including negative NaNs such as `0xffff_ffff`) maps to a valid `u16` quiet
    BF16 NaN (bit 6 set, exponent `0xff`) with sign preserved.
  - `bf16_bits_in_u16`: unified `u16` range bound for all `2^32` inputs.
  - `plain_corrupts_snan_to_inf`, `plain_corrupts_neg_nan_to_zero`, and `fixed_keeps_neg_nan_quiet`: machine-checked
    counterexamples proving why the legacy unguarded `+` copy was unsound on NaNs.
- `Affine4Pack.antt`:
  - `pack8_in_u32` and `unpack_lane_lt_16`: packed 8-nibble words fit in `u32` and unpacked lanes stay in `[0, 15]`.
  - `unpack_pack8_all`: exact round-trip recovery across all 8 lanes (`0..7`).
  - `pack8_injective`: distinct 8-nibble vectors never collide in a packed `u32` word.
  - `group64_word_ratio`: every 64-weight affine-4 group occupies exactly 8 `u32` words.

## Replay

Run the pure-Python differential checks and (when AnTT / Rattle are installed) dual-kernel proof replay, planted negative
controls, and ARM64 word validation via:

```sh
ANTT_BIN=/path/to/antt \
ANTT_CORE_BIN=/path/to/antt-core \
ANTT_STD=/path/to/rattle/src/antt/lib \
RATTLE_VALIDATE=/path/to/rattle-validate \
python3 -m unittest tools/tests/test_formal_bf16_affine4.py -v
```

Without those environment variables, the pure-Python reference checks run and the AnTT/Rattle replay tests skip cleanly.
