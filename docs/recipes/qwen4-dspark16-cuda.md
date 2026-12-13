# Qwen4 DSpark-16 CUDA proposal backend

The optional GB10 build links an ALDRISE DSpark-16 proposal backend into TensorFold.
Use the existing `--drafter` option to select it for a Qwen4-35B-A3B target.
The default build does not include these kernels.

## Build on Linux GB10

Use a native GNU aarch64 system with CUDA 13, Zig 0.17.0, Python 3, GNU binutils
and the system C++ toolchain. The build expects the Ubuntu arm64 library layout.
Supply a local copy of [ALDRISE Engine at 42ec68e](https://github.com/Aldrise/aldrise-qwen4-spark/tree/42ec68eb1f2b355607295fce34aa164dd73631bd).
Its top-level directory must contain `src/`. The build checks the ten source
files it uses against [the manifest](../../zig/kernels/cuda/dspark16/source.sha256),
stages them in a temporary directory, and compiles a static archive. The build
never fetches upstream code or model files. Python runs only during development
and compilation.

```sh
export ALDRISE_SRC=/absolute/path/to/aldrise-qwen4-spark
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
zig build -Dgpu=spark -Dnvcc="$CUDA_HOME/bin/nvcc" -Ddspark16-src="$ALDRISE_SRC"
```

The resulting binary still depends on CUDA runtime, cuBLAS, cuBLASLt, GNU
libstdc++ and libgcc. No DSpark-specific shared library or runtime source tree is
required. Omit `-Ddspark16-src` to keep the stock CUDA build.

## Serve with a local drafter

Set `TARGET` to a local Qwen4-35B-A3B snapshot and `DRAFT` to the
`dspark16_v3_q3` directory described below. For a pack that needs a chat
template, pass the same `--chat-template` file as on the baseline.

```sh
zig-out/native/bin/tensorfold-native serve "$TARGET" --backend cuda --name local-model \
  --host 127.0.0.1 --port 8888 --parallel 1 --context 1048576 --drafter "$DRAFT"
```

The context flag sets the target capacity. The drafter reads a sliding window
of up to 2,048 positions and proposes up to 15 tokens. TensorFold verifies the
chain, samples from the target and commits the accepted prefix. Each live lane
has its own history. Only lone rounds ask for DSpark proposals. Shared rounds
keep the target's normal copy verification until shared costs are available.

Omit `--drafter` for normal target behavior. An explicit `--mtp-drafts` selects
a different drafter and cannot be combined with `--drafter`. With
`--no-drafts`, the server skips drafter loading entirely. Other drafter
configurations continue through the existing DFlash2 loader.

Check that drafted and serial output token hashes agree and that the server
actually accepted drafts. Repeat with `--parallel 2` and `--levels 1,2` if
memory permits.

```sh
python3 tools/bench_concurrent.py http://127.0.0.1:8888 local-model \
  --levels 1 --tokens 256 --reps 3 --temperatures 0,1 --alone --serial --output concurrent.json
```

## Weight and lane ownership

Pass the local `dspark16_v3_q3` directory from
[ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121 at e4a1629](https://huggingface.co/ALDRISE/Qwen4-35B-A3B-ALDRISE-SM121/tree/e4a1629fd7a50695edf74bf4dc8bcd7e9c7a8a06/dspark16_v3_q3)
to `qwen4_dspark16.verify(io, dir)` before `ds16_open`. Verification reads the
five files once and checks every SHA-256 digest, accepting cache symlinks.
Keep the directory unchanged throughout loading. The backend uses the trained
32,768-token proposal head, its Markov and Engram tables, the five-layer Q3
backbone and a 2,048-position BF16 attention ring.

Each independent lane created by `ds16_fork` shares the immutable weights and
caller-owned CUDA stream. Serialize access on that stream. The explicit
device allocations include 2,894,383,616 bytes for the weights and 56,305,280
bytes per lane, including its own 32 MiB cuBLASLt workspace. Reserve additional
headroom for the driver, target feature staging, runtime and library plans.

- Reset with the absolute index of the first available feature row. RoPE
  positions stay absolute when only a short suffix is available.
- Absorb only committed rows, 1–768 at a time. Each row contains five
  2,048-value attention mixes entering layers 20, 24, 28, 32 and 36 plus the
  four normalized streams entering readout.
- Propose from the pending anchor, which has no committed feature row yet.
  Provide its raw token embedding, the mask embedding (ID 248077), and the
  last five full vocabulary IDs ending at the anchor. Repeat the earliest ID
  on the left for shorter histories. A block of 2–16 yields 1–15 host IDs.
  Proposals never advance the committed ring.
- Free all handles while the CUDA context and stream are still alive.

## Verification

```sh
zig build test-dspark16-host
zig build -Dgpu=spark -Dnvcc="$CUDA_HOME/bin/nvcc" -Ddspark16-src="$ALDRISE_SRC" test-dspark16-abi
python3 zig/tests/cuda/dspark16/compare.py "$ALDRISE_SRC" "$CUDA_HOME/bin/nvcc"
```

The host step checks loader refusals. The ABI step checks static linkage. The
third command needs a GPU and checks independent lane workspaces. To compare
against the pinned upstream scheduler, add the path to the verified five-file
draft directory as the last argument. This fixture also verifies the digest of
the upstream engine source. It uses real draft weights and deterministic
synthetic target inputs. It compares all five K/V rings, normalized features,
base logits, Markov vector, top-16 IDs and proposals over 72 cases including a
ring wrap. It requires a planted wrong token to fail. The fixture shares a
cuBLASLt plan with its reference to isolate scheduling differences.

Target acceptance, generated text, latency and full server memory use require
separate tests on each actual target checkpoint.

### CUDA kernel checks on GB10

```sh
zig build -Dgpu=spark -Dnvcc="$CUDA_HOME/bin/nvcc" -Ddspark16-src="$ALDRISE_SRC" test-dspark16-contract
```

Run this on a GB10 with CUDA 13.0 and `cuobjdump` beside `nvcc`. It extracts
the production cubin from the static archive. No checkpoint is required.
The runner checks the 30 reachable launch variants against their recorded
registers, shared memory and thread bounds, including the external dispatchers.
Release fatbins do not include this optional archive.

The two local copy kernels and the modified ring attention run through
TensorFold's numerical gates. The reference uses pristine ALDRISE attention
on the same pre-rotated rows laid out from slot zero. The 150 comparisons cover
all proposal widths, partial histories, wrapping and positions near 1M. A
separate reduction test sets Q and K to zero so the live probabilities before
normalization are exactly one. It compares every FP32 numerator, maximum
and denominator with the host result. Controls corrupt position, embedding,
nonfinite data, guard bytes, history bounds, accumulation and launch size.

The unmodified ALDRISE kernels have resource checks and are exercised through
the checkpoint comparison. The runner does not independently test each of
their numerical contracts or cuBLASLt internals.
