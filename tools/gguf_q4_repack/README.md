# GGUF Q4_0 CPU repack experiment

This standalone Zig tool compares a 128-bit shuffle with TensorFold's
[scalar repacker](../../zig/src/core/gguf_repack.zig) on little-endian hosts.
It changes no loader or inference path. It uses generated blocks and needs no checkpoint or GPU.

Each 18-byte block starts with a little-endian binary16 scale `d`.
The next 16 bytes hold codes 0–15 in their low nibbles and codes 16–31
in their high nibbles. For adjacent payload bytes `a, b`, the output bytes are

```text
low  = a % 16 + 16 * (b % 16)
high = a / 16 + 16 * (b / 16)    (integer division)
```

The SIMD version swaps the middle nibbles of eight 16-bit lanes at once,
then gathers the eight low bytes followed by the eight high bytes.
Each block produces four packed words, an FP32 scale and an FP32 bias of `-8 * d`.

## Run with Zig

Use the version in [`.zig-version`](../../.zig-version) from the repository root.

```sh
d=tools/gguf_q4_repack
zig test --dep gguf -Mroot="$d/bench.zig" -Mgguf=zig/src/core/gguf_repack.zig
zig build-exe -O ReleaseFast -mcpu=native -femit-bin=bench \
  --dep gguf -Mroot="$d/bench.zig" -Mgguf=zig/src/core/gguf_repack.zig
./bench > timings.csv
```

Each lane sees all 65,536 adjacent byte pairs. Separate tests exercise every
binary16 scale encoding, signed zero, unaligned input, partial blocks, guards,
aliasing, invalid output sizes and a nonfinite final scale. Planted errors
cover the last code, the bias sign and a bad or truncated oracle table.

The single-threaded benchmark uses 262,147 blocks with a fixed seed.
After a warm-up of each method, four rounds run scalar, SIMD, SIMD, scalar.
The CSV reports input bytes and wall-clock nanoseconds per pass. Each interval
includes admission checks and writes. Poisoning the destination and comparing
every output bit against the scalar reference happen outside the interval.
A mismatch exits nonzero. The timings compare a specialized Q4_0 writer with
the existing general writer. They do not measure disk I/O, model loading or inference.

## Optional arithmetic proof

[Pair.antt](Pair.antt) proves the packed result fits in 16 bits and recovers
all four intended digits for any two input bytes. Run the checker with a local
[Rattle checkout](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56)
and matching AnTT binaries. Supply the source and binary directories.

```sh
python3 "$d/prove.py" "$RATTLE/antt/lib" "$ANTT_BIN"
```

The script requires both kernel replays and an axiom-free report for
`Q4Pair.digits`. This theorem covers the arithmetic formula above.
Implementation parity relies on exhaustive lane tests and block comparisons.
No proof covers emitted SIMD instructions, memory access or FP32 metadata.

## Optional Rattle comparison

[pair.rt](pair.rt) checks the arithmetic formula against the XOR swap over
all 65,536 inputs. Its exit status is zero on agreement. The Zig tool also
accepts `--oracle FILE`. Each record at byte offset `2 * (a + 256 * b)` must
contain the low and high bytes in that order. The tool checks the exact
131,072-byte length and every record before timing.

For a separate experimental Linux AArch64 port with `rattle-validate`,
`rt_alloc`, `rt_store`, `rt_free` and `sys_write`, the following replaces only
the entry point with a table emitter. The port-specific validator and runtime
are external prerequisites for this example. Neither the Zig checks nor the
arithmetic proof requires them.

```sh
set -eu
work=$(mktemp -d)
rattle-validate "$d/pair.rt" "$work/check"
timeout 30 "$work/check/app"
sed '/^fn main/,$d' "$d/pair.rt" > "$work/emit.rt"
cat "$d/emit.rt.in" >> "$work/emit.rt"
rattle-validate "$work/emit.rt" "$work/emit"
timeout 30 "$work/emit/app" > "$work/pairs.bin"
./bench --oracle "$work/pairs.bin" > "$work/timings.csv"
```

The port's application-word check and the native runs are separate evidence.
The port is experimental and supplies no end-to-end compiler guarantee here.
