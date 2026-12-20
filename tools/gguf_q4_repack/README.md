# GGUF Q4_0 CPU repacking

This local branch selects a 128-bit shuffle in the [block writer](../../zig/src/core/gguf_repack_blocks.zig) for little-endian Q4_0.
Both the owned and caller-provided paths retain their existing checks.
Other formats and big-endian targets keep the generic writer.

[load.zig](load.zig) times file opening, mapping, Qwen3.5 host preparation and the first touch of borrowed dense arrays.
It hashes every prepared tensor after timing. The native server still refuses GGUF.
The separate [block test](bench.zig) uses the original checkout as its scalar reference to prevent comparing the integrated writer with itself.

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
original=$(mktemp -d)
git archive 633737fdeb6610f322ba27982bb7b808fa0cd570 'zig/src/core/gguf*.zig' | tar -xf - -C "$original"
src=zig/src/core/gguf_repack.zig
zig test --dep gguf --dep scalar -Mroot="$d/bench.zig" -Mgguf="$src" -Mscalar="$original/$src"
zig build-exe -O ReleaseFast -mcpu=native -femit-bin=bench \
  --dep gguf --dep scalar -Mroot="$d/bench.zig" -Mgguf="$src" -Mscalar="$original/$src"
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
the original general writer. They do not measure disk I/O, model loading or inference.

## Load a real checkpoint

Run this from the repository root on a little-endian Linux host with Zig 0.17.0.
Provide a dense, adapter-compatible Qwen3.5 GGUF with at least one Q4_0 matrix.
Leave enough memory for the mapped weights and all expanded arrays.

```sh
zig build-exe -mcpu=native -femit-bin=qwen-load -O ReleaseFast -lc --dep qwen \
  -Mroot=tools/gguf_q4_repack/load.zig \
  --dep core --dep checkpoint_eos --dep rope_config \
  --dep qwen35_layers --dep qwen35_rules --dep config_fields --dep rope_freq \
  -Mqwen=zig/src/families/qwen27/gguf.zig \
  -Mcore=zig/qwen27_gguf_core.zig \
  -Mcheckpoint_eos=zig/src/core/tokenizer/eos.zig \
  -Mrope_config=zig/src/core/rope_config.zig \
  -Mqwen35_layers=zig/src/core/qwen35_layers.zig \
  -Mqwen35_rules=zig/src/core/qwen35_rules.zig \
  -Mconfig_fields=zig/src/core/config_fields.zig \
  -Mrope_freq=zig/src/core/rope_freq.zig
./qwen-load /path/to/Qwen3.5-9B-Q4_0.gguf
```

The single CSV row contains file bytes, total tensors, Q4_0 count, Q4_0 bytes,
all quantized source bytes, dense bytes, prepared payload bytes, three cumulative
times in nanoseconds and the SHA-256 digest. All three times start before file open.
They end after mapping, after `Adapter.open`, and after touching borrowed dense pages
and checking file length, respectively. Hashing and cleanup follow the last timestamp.
Build the same driver against the original sources for the control.
Use separate processes and record the file cache state before each run.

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
