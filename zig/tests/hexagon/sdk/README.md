# Hexagon scale contract provider

Build the two test libraries with Qualcomm Hexagon SDK 6.7, Hexagon Tools
21.0.04, and an AArch64 Linux C compiler. From the repository root, run:

```sh
export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk
export HEXAGON_CC=/path/to/hexagon-clang
export ARM_CC=aarch64-linux-gnu-gcc
sh zig/tests/hexagon/sdk/build.sh
zig build hexagon-kernel-contract -Dtarget=aarch64-linux-gnu
```

The provider build uses QAIC from the local SDK. QAIC generates the stub
and skeleton source in a temporary directory. The build puts the ARM
library and the V75 DSP skeleton in `zig-out/hexagon-sdk`. Set `OUT_DIR`
to use a different output directory. Set `FASTRPC_LIB_DIR` if the SDK
stores its versioned AArch64 `libcdsprpc.so` link file elsewhere.

Copy the two libraries and `zig-out/bin/tf-hexagon-contract` into a
directory on a VENTUNO Q with its standard CDSP runtime. From that
directory on the board, run:

```sh
export ADSP_LIBRARY_PATH="$PWD;/usr/lib/rfsa/adsp;/usr/lib/rfsa/cdsp;"
./tf-hexagon-contract ./libtf-scale-transport.so
```

The ARM library uses the installed `libcdsprpc.so.1` and opens the
unprivileged FastRPC process domain on CDSP. Each DSP request has its own
guarded buffers. The shared contract runner checks the two scale kernels
and three faults planted by the test provider. A successful run exits
with status zero and prints the gate summary.

To check the main and per-layer embedding tables of a real Gemma 4 E4B
text GGUF, pass decimal token IDs in dispatch order. For example:

```sh
./tf-hexagon-contract ./libtf-scale-transport.so --embedding-rows model.gguf 2 236770
./tf-hexagon-contract ./libtf-scale-transport.so --embedding-rows model.gguf 236770
```

You can also pass a directory containing `gemma-4-E4B_q4_0-it.gguf`.
The host checks the same layout as `tensorfold info --hexagon` and decodes
only the selected Q6_K rows. Each line reports SHA-256 of the decoded and
scaled little-endian FP32 words in token order. The two DSP variants must
match each other and the independently rounded FP32 product at every word.
The main scale is sqrt(2560) rounded to BF16 and widened to FP32 (50.5).
The per-layer scale is sqrt(256) (16).
The first command checks the two prefill rows together. The second checks
one forced decode row. This diagnostic ends at the embedding scale.

### Gemma 4 E4B layer 0 RMS normalization

Build the provider with the same SDK script. Build the Arm64 diagnostic with
`zig build hexagon-kernel-contract -Dtarget=aarch64-linux-gnu`. The host fixtures
run with `zig build test-hexagon-rms-host`.

```sh
./tf-hexagon-contract ./libtf-scale-transport.so --rms input.f32le weights.f32le 2 0 1 serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --rms input.f32le weights.f32le 2 1 1 grouped.f32le
cmp serial.f32le grouped.f32le
```

The arguments after the input files select the row count (1 or 2), kernel (0 serial, 1 grouped), repetitions (1 to 2,000) and output file. Each input row contains 2,560 scaled embedding values. The 2,560 gain values come from `blk.0.attn_norm.weight`. All files contain little-endian FP32 words. Each call reports the cycles spent on the DSP for its requested repetitions.

The serial kernel starts each row at zero. From left to right it squares each value and adds it to the sum. It divides the sum by 2,560, adds epsilon (1e-6), takes the square root and then the reciprocal. Each output multiplies the input by that reciprocal, then by the gain. Each operation rounds to binary32. The grouped kernel retains this addition order. Compare the serial and grouped files byte for byte and check the serial output against an independent numerical reference.

### Gemma 4 E4B layer 0 query projection

Build the provider and Arm64 runner as above. Run synthetic bit fixtures and
planted controls without the SDK with `zig build test-hexagon-qproj-host`.

The query projection takes the `--rms` output for one decode row or two
prefill rows. It uses the 2,949,120 packed bytes of `blk.0.attn_q.weight`
from the [pinned Gemma 4 E4B IT QAT GGUF](https://huggingface.co/google/gemma-4-E4B-it-qat-q4_0-gguf/blob/4b4a2c1d584be7264f87aac328a1bc739ce81b6c/gemma-4-E4B_q4_0-it.gguf).
For that exact file, extract the tensor with GNU `dd` and verify its hash:

```sh
dd if=model.gguf of=query.q4_0 iflag=skip_bytes,count_bytes skip=2937195552 count=2949120 status=none
echo 'a35bab4dd2ebbda19733975515cae2b02d183d65023ba2e91cf117ec70a4fc05  query.q4_0' | sha256sum -c
./tf-hexagon-contract ./libtf-scale-transport.so --qproj rms.f32le query.q4_0 2 0 1 serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --qproj rms.f32le query.q4_0 2 1 1 grouped.f32le
cmp serial.f32le grouped.f32le
```

The arguments after the input files select rows (1 or 2), variant (0 serial,
1 grouped), repetitions (1 to 32) and output file. The runner writes 2,048
little-endian FP32 words per output row. It checks the input length and
finiteness and the Q4_0 block scales before it opens FastRPC.

Each block stores a little-endian binary16 scale and 16 packed bytes. The
low nibbles come first, then the high nibbles. Subtract 8 from each nibble and
multiply it by the scale. For each output, start at positive zero and add the
products in input index order. The multiply and add round separately in binary32.
The grouped kernel keeps the same order for each output. Compare both variants
bit for bit and check the serial result against an independent reference.
The reported cycles cover projection calls on the DSP after one warmup.

### Gemma 4 E4B layer 0 key and value projections

Build both provider libraries and the Arm64 runner as above. Use the same RMS
input rows and the same ordered binary32 reference as for query projection.
The `--kvproj` mode takes one 737,280-byte packed matrix per invocation and
writes 512 FP32 values for each input row. The row, variant and repetition
arguments are the same as for `--qproj`.

With the same pinned GGUF, extract `blk.0.attn_k.weight` and
`blk.0.attn_v.weight` and verify their hashes:

```sh
dd if=model.gguf of=key.q4_0 iflag=skip_bytes,count_bytes skip=2933497888 count=737280 status=none
dd if=model.gguf of=value.q4_0 iflag=skip_bytes,count_bytes skip=2940145696 count=737280 status=none
sha256sum -c <<'EOF'
8557fcc5018b2b7313a574e074ff379435447f27a35c327f70294203027e00f6  key.q4_0
254bc37ba45636f5df017e74e6adc5b3c523d58bb82c85a0183eb5d00e1ea389  value.q4_0
EOF
for matrix in key value; do
    ./tf-hexagon-contract ./libtf-scale-transport.so --kvproj rms.f32le "$matrix.q4_0" 2 0 1 "$matrix.serial.f32le"
    ./tf-hexagon-contract ./libtf-scale-transport.so --kvproj rms.f32le "$matrix.q4_0" 2 1 1 "$matrix.grouped.f32le"
    cmp "$matrix.serial.f32le" "$matrix.grouped.f32le"
done
```

Compare each serial file with its independent reference. The SDK-free
`test-hexagon-qproj-host` target covers both output widths and requires the
four planted faults to fail for each width.

### Gemma 4 E4B layer 0 query and key normalization and RoPE

Build the provider and runner as above. The SDK-free
`zig build test-hexagon-qk-rope-host` checks all four row and head shapes
byte for byte against an independent reference that rounds each step to
binary32. It also checks repeatability, output guards and controls for a
one-bit output error, reversed RMS accumulation, missing rotation,
adjacent-coordinate pairing and a reused position.

The input is the FP32 output of `--qproj` for queries or `--kvproj` for keys.
Use the corresponding 256-word gain from the same pinned GGUF.

```sh
dd if=model.gguf of=q-gain.f32le iflag=skip_bytes,count_bytes skip=2940144672 count=1024 status=none
dd if=model.gguf of=k-gain.f32le iflag=skip_bytes,count_bytes skip=2934235168 count=1024 status=none
sha256sum -c <<'HASHES'
9bd79dd6adec377becdb3b6438691fa38b20e17c40826eb5698e16086093b347  q-gain.f32le
3945bd6a02a7ff0e9dc52f6008c989907a7e91e6a8ded0de5c588fed739a8970  k-gain.f32le
HASHES

./tf-hexagon-contract ./libtf-scale-transport.so --qk-rope q-prefill.f32le q-gain.f32le 8 0 2 0 1 q-serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --qk-rope q-prefill.f32le q-gain.f32le 8 0 2 1 1 q-grouped.f32le
cmp q-serial.f32le q-grouped.f32le

./tf-hexagon-contract ./libtf-scale-transport.so --qk-rope k-decode.f32le k-gain.f32le 2 2 1 0 1 k-serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --qk-rope k-decode.f32le k-gain.f32le 2 2 1 1 1 k-grouped.f32le
cmp k-serial.f32le k-grouped.f32le
```

The arguments select heads (8 query or 2 key), first position, rows (1 or 2),
variant (0 serial or 1 grouped), repetitions (1 to 32) and output. Each row
advances the position by one. The two-token prefill uses positions 0 and 1.
The forced token that follows it uses position 2. Check both head counts in
both phases.

The existing ordered RMS kernel operates on each 256-value head with
epsilon 1e-6. The host derives binary32 sine and cosine coefficients from the
sliding-layer theta of 10,000. Each pair contains coordinates `i` and
`i + 128` in the same head. The DSP computes `x*c - y*s` and `y*c + x*s`
with separate binary32 products and final addition or subtraction. Compare
the serial and grouped files byte for byte. Compare each serial output with
an independent calculation that rounds each arithmetic step to binary32 and
uses the same input, gain and trig coefficients. This fixture ends before any
KV cache write or attention.

### Gemma 4 E4B layer 0 value normalization and cache

`zig build test-hexagon-kv-cache-host` checks per-head value RMS byte for
byte against an independent binary32 reference. It also checks BF16 rounding
and cache readback without the SDK. On V75, supply rotated
keys and projected values from matching positions 0, 1 and 2. Each input
holds three token-major rows of two 256-wide heads in little-endian FP32.

```sh
./tf-hexagon-contract ./libtf-scale-transport.so --kv-cache keys.f32le values.f32le 0 cache-serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --kv-cache keys.f32le values.f32le 1 cache-grouped.f32le
```

Each call prefills two positions and appends one forced decode position
in a temporary BF16 cache. The output contains the following arrays in
order, stored as little-endian FP32:

1. Prefill keys and values, each `[2 heads, 2 slots, 256]`.
2. Keys and values after decode, each `[2 heads, 3 slots, 256]`.
3. Normalized values before rounding, `[3 tokens, 2 heads, 256]`.

The first four arrays expand the BF16 words read from the cache without
loss. The diagnostic covers consecutive slots within one device call.

### Gemma 4 E4B layer 0 SwiGLU feed-forward

`zig build test-hexagon-swiglu-host` checks `silu(gate) * up` byte for byte
against an independent reference that rounds each step once to binary32, and
`zig build test-hexagon-exp32-host` checks the shared exponential against
`exp` rounded once. On the board, supply the two gate and up rows from the
same pinned GGUF. Both hold 10,240 little-endian FP32 words.

```sh
./tf-hexagon-contract ./libtf-scale-transport.so --swiglu gate.f32le up.f32le 0 1 serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --swiglu gate.f32le up.f32le 1 1 grouped.f32le
cmp serial.f32le grouped.f32le
```

The arguments select the variant (0 serial, 1 grouped), the repetitions
(1 to 32) and the output. Both kernels compute the exponent of `-gate` in
binary32, add one, divide the gate by that sum and multiply by `up`. The
grouped form issues the same four operations in groups of four with the same
rounding. Compare the two variants bit for bit and each against the reference.
`test-hexagon-swiglu-host` also covers the empty count, the four-element group
boundaries, 36 non-finite gate and up pairs and four planted faults.

### Gemma 4 E4B layer 0 grouped-query causal attention

`zig build test-hexagon-gqa-attn-host` checks the 8 query heads over the 2
key and value heads byte for byte against an independent once-rounded
reference at 19 shapes from 1 to 512 cached keys, and refuses five planted
faults per shape. On the board, pass the query rows and the cached key and
value rows.

```sh
./tf-hexagon-contract ./libtf-scale-transport.so --gqa-attn q.f32le k.f32le v.f32le 2 0 1 serial.f32le
./tf-hexagon-contract ./libtf-scale-transport.so --gqa-attn q.f32le k.f32le v.f32le 2 1 1 grouped.f32le
cmp serial.f32le grouped.f32le
```

The arguments select the row count (1 or 2), the variant, the repetitions
(1 to 32) and the output. Queries hold `rows * 8 * 256` words and each cache
holds three token-major rows of two 256-wide heads. The last `rows` cached
positions are the query rows: a single row sees all three keys and the second
of two rows sees two. Each score is the ordered dot product of one query head
and its grouped key head, scaled by `1/16`. The softmax subtracts the row
maximum, exponentiates in binary32 and sums in ascending key order, and each
output adds `weight * value` in that same order.
