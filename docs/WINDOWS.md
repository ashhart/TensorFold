# TensorFold on Windows (native)

`tensorfold-native.exe` runs on Windows with an NVIDIA GPU through the same CUDA engine the Linux build uses, and with an
AMD GPU through the HIP backend when the build opts in (`-Dhip=true`). Metal is macOS's. Windows is supported from
source only.
The PR reports RTX 4090 (`x86_64-windows`, `sm_89`) and NVIDIA RTX Spark N1X (`aarch64-windows`, `sm_121`) runs.
Those device receipts have not been reproduced on the maintained tree.

## What you need

- An NVIDIA GPU and a current display driver (it ships `nvcuda.dll`; no CUDA toolkit is needed to run).
- To build: [Zig 0.17.0](https://ziglang.org/download/) (the version in `.zig-version`), the CUDA Toolkit
  (13.x tested) for `nvcc`, and MSVC C++ Build Tools with the C++ workload (`cl.exe`, nvcc's host compiler).

## Build

From a "x64 Native Tools" prompt (or after running `vcvars64.bat`, or `vcvarsall.bat arm64_amd64` on Windows ARM64), so
`cl.exe` is on `PATH`:

```bat
zig build native install -Dsm=89 -Dstrip=true ^
  -Dnvcc="%CUDA_PATH%\bin\nvcc.exe"
```

`-Dsm` takes the GPU's compute capability without the dot, comma separated for several: 86 (RTX 30), 89 (RTX 40),
120 (RTX 50), 121 (GB10 / RTX Spark N1X). The server is `zig-out\native\bin\tensorfold-native.exe`;
`zig-out\bin\tf-cuda-test.exe` runs the GPU suites (`tf-cuda-test info`, `smoke`, `glue`, `sample`, `quant-ref`,
`affine8`, `modelopt`, `exlr8`).

`zig build test` runs the host tests without a GPU.

### The host tests on a machine with no usable GPU

The host suite needs only Zig: no CUDA toolkit, no MSVC (Zig's own clang builds the C++ host files), nothing elevated.
Run on a 2015 Windows 10 laptop (Intel i7-4720HQ, four cores, 16 GB; its GTX 965M is below the CUDA build's sm_80
floor) with Zig 0.17.0 from the portable zip, on main at 9d6f1d78c (2026-11-04):

- `zig build test` from nothing: exit 0 in 1607 s. Then, with `.zig-cache` removed and the global Zig cache warm,
  `zig build test --summary all`: `Build Summary: 491/491 steps succeeded; 6361/6514 tests passed (153 skipped)`, exit
  0, 1119 s. It prints little for minutes at a time; the summary line and the exit code are the result.
- Zig 0.17's build runner prints a step's tree, its captured stderr and a `failed command:` line for every step that
  wrote to stderr, warnings included (the simulated device-loss warnings, numeric tables, the `tfgrammar.dll` line
  below). A failed step has an `error:` line and the build exits non-zero; neither happened in that run.
- The run named 118 distinct skipped tests behind its 153 skips: 37 behind `os.tag == .windows` in the test's own
  source (the key file's 0600 permission tests, request_log, drama_voice_tool, media_fetch_tls and CUDA tp_watch among
  them; `TENSORFOLD_REQUEST_LOG` stays off on Windows because it would inherit the file's access), 9 behind
  "symlinks need privilege on Windows", 22 macOS-only, 9 Linux-only, and 41 behind a checkpoint,
  fixture, device or another guard. Developer Mode (Settings, For developers) or an elevated prompt runs the nine
  symlink tests, which skip only on `PermissionDenied`; three more symlink tests, in `core/learned_part_test.zig`,
  skip on Windows whatever the privilege (an `os.tag == .windows` guard) and are among the 13 skip events the
  one-by-one run did not name.
- Unzip the Zig download with Windows' own `tar.exe` (`C:\Windows\System32\tar.exe -xf zig-x86_64-windows-0.17.0.zip`,
  37 s); PowerShell's `Expand-Archive` took 258 s, and Git for Windows' GNU `tar`, when its `usr\bin` is first on
  `PATH`, does not read zips.
- A test on a from-source tree logs a warning, `tfgrammar.dll is required for structured output and required tool
  calls`; see [Structured output and required tool calls](#structured-output-and-required-tool-calls) for where a
  source build gets it.
- The `python3` the tools' commands name may be the Microsoft Store alias on Windows; a python.org install is `python`.

### Field notes

- `tensorfold benchmark` is not supported on Windows; the command itself answers "not supported on Windows yet:
  run tensorfold serve and a client against it". Measure with a client against `serve`.
- Under WDDM the CUDA free-memory query does not count other processes' allocations: `tf-cuda-test info` reported
  `16375 MiB total, 15111 MiB free` while another process held 6,337 MiB by `nvidia-smi`. When another GPU process
  is running, size from `nvidia-smi`, not the reported free figure.
- A clone made before `91e77c106` (`* text=auto eol=lf`, 2026-10-21) keeps CRLF in files unchanged since, because git
  does not renormalise them. The build then panics at configure time with `... boundaries changed` (the panic text
  now names line endings). `git add --renormalize .` alone updates only the index; the working tree needs
  `git rm -r --cached . && git reset --hard` (which discards local edits) or a fresh clone.

### HIP

Add `-Dhip=true -Dhip-arch=<arch>` and name a HIP compiler; the build takes `hipcc.exe` first and `hipcc.bat` second,
from `-Dhipcc`, `PATH`, or `HIP_PATH`/`ROCM_PATH`'s `bin`, and runs a `.bat` through `cmd /c call`:

```bat
zig build native-hip -Dhip=true -Dhip-arch=gfx1151 ^
  -Dhipcc=C:\therock\gfx1151-10.1.0\bin\hipcc.exe
```

TheRock's Windows `gfx1151` dist and a HIP SDK's `hipcc.exe` both build the kernels. The server tries `amdhip64_7.dll`,
`amdhip64_6.dll`, then `amdhip64.dll` through the Windows loader. It skips DLLs that cannot load or lack required
exports, including `hipGetDevicePropertiesR0600`. `TENSORFOLD_HIP` selects a single library on every platform and
startup fails if that library cannot be used. Admission takes its budget from the driver.
For `rocblas.dll` and `hipblaslt.dll`, both the HIP backend and optional-library diagnostics try `HIP_PATH\bin`, then
`ROCM_PATH\bin`, then the Windows loader's bare DLL names. Set either variable to the absolute SDK root. The explicit
SDK paths resolve sibling DLL dependencies from `bin`. Candidates without the required BLAS exports are skipped.

The Windows HIP SDK does not implement cooperative launches (ROCm/HIP#3640), so a grid that asks for one runs plain; the
engine's own launches do not use them. Without a GPU, `zig build hip-host-test -Dhip=true` runs the admission tests and
`zig build check-native-hip-host -Dhip=true` compiles the real server against inert kernels. Tested on `gfx1151`
(Ryzen AI MAX+ 395): `hip-gpu-test` 38/38 on the device, and `capabilities --json` reports the HIP backend with rocBLAS
and MIOpen found.

## Run

```bat
tensorfold-native pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
tensorfold-native models
tensorfold-native serve <model path> --name local-model --parallel 1 --context 8192 --temperature 0 --no-thinking
```

The server listens on `http://127.0.0.1:8080/v1`. Ctrl+C (or closing the console) stops it cleanly.

### Structured output and required tool calls

`response_format` and a required or named `tool_choice` need the grammar library, `tfgrammar.dll`, in
`zig-out\native\lib` beside the server's `bin`. Without it those requests get HTTP 400 and everything else serves.
Build it from the pinned xgrammar checkout:

```bat
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar
zig build grammar -Dxgrammar=%CD%\xgrammar
```

Tested on an RTX 5090 with Nemotron 3.5 Lightning: OpenAI `"required"` and named tools, Anthropic `any` and `tool`,
`json_schema` and `json_object`.

## Models on CUDA

Nemotron 3.5 Lightning serves as on Linux. The Qwen3.5 hybrids have a CUDA engine of their own in this port
(`zig/src/families/qwen3_5/cuda*.zig`, kernels `zig/kernels/cuda/qwen35*.cu`), the Metal kernels' arithmetic with
the same rounding points, so a window of up to 16 rows reproduces one-token steps bit for bit:

```bat
tensorfold-native serve <Qwen3.5-2B-MLX-4bit> --name qwen2b --context 32768
tensorfold-native serve <Qwen3.8-27B-MLX-4bit> --name qwen27b --context 8192 --parallel 4 ^
  --drafter <Qwen3.8-27B-DFlash2>
```

- Qwen3.5-2B: about 340 tokens/s for one request on an RTX 4090, 1,500 across eight.
- Qwen3.8-27B (16 GiB): 40 tokens/s plain, at the card's memory bandwidth; 240 across eight requests.
- `--drafter` (4-bit only) loads z-lab's DFlash2 draft model: the target writes five layers' residuals into a ring
  for it, and it drafts a tree of up to 12 lanes a round that the round loop's planner shapes from what the target
  took. A lone greedy request decodes at 80 to 160 tokens/s by how predictable the text is (prose at the low end,
  code at the high), sampled ones at 50 to 70, and four at once reach about 160 aggregate; replies stay identical to
  plain decoding. Loading takes about 80 s: the drafter's weights are quantized to 4 bits on the host and every
  shape is run once, as the driver stalls a process's first use of each kernel and buffer.
- A verify window's rows are not snapshotted: each stream logs its rows' recurrence updates and a keep replays the
  accepted path, so the 27B records 32 rows a forward where 8 fit before.
- `TF_TIMING=1` prints each verify, keep, absorb and hold's milliseconds and the drafted shape (chain or lanes);
  `TF_NO_TREES=1` drafts chains only.
- No prompt cache (`--prompt-cache-gib`), `--learn` or `--slide` for these two models.

### Mixed-width checkpoints

The Qwen3.5 engine also loads MLX checkpoints whose modules carry their own widths (the config's `quantization`
table names a width per module, as mlx-lm's mixed recipes and the OptiQ and oQ conversions write), 2 to 8 bits in
groups of 64. Each module stays at its own width: 4-bit modules on the 4-bit tiles as before, 2, 3, 5 and 6-bit ones
on `affine8.cu`'s tiles of that width, and 8-bit ones on its byte tiles (a 7-bit module would take the 8-bit tiles).
Every width runs the 4-bit lane GEMV's arithmetic and hands its MMAs the same bf16 operands, so a code gives the
same bits whatever width it is stored at, and nothing is rounded. An embedding of a width other than 4 or 8 is
widened to the next at load. Windows still reproduce one-token steps bit for bit, and a uniform 4-bit checkpoint
loads and runs exactly as before.

- Tested on an RTX 4080 SUPER (16 GB): `mlx-community/Qwen3.5-4B-OptiQ-4bit` (4 and 8 bits, a tied 8-bit
  embedding) at about 130 tokens/s for one request and 400 across four, and `mlx-community/Qwen3.5-9B-OptiQ-4bit`
  (an untied 8-bit head) at about 78 and 260; replies alone, at four streams and with `"draft": false` equal.
- `TensorFold/Qwen3.8-27B-oQ2` (mostly 2-bit, 136 modules at 5 bits) takes 10.3 GiB, so the 27B fits a 16 GB card:
  one stream at a 32k window, about 45 to 64 tokens/s with drafts. The card itself calls oQ2 an aggressive
  low-bit release, and its replies show it.
- Prompt chunks take a GEMM over the same tiles (`affine_prefill.cu`) with the 4-bit prompt GEMM's arithmetic (each weight rounded once to
  bf16, one fp32 chain over K), so a code of up to 4 bits gives the bits the 4-bit prompt GEMM gives it. On the
  9B 8-bit it lifts prompts from about 1,500 to 1,900 tokens/s; the 27B oQ2's prompts (about 770 tokens/s) were
  already bound by the card's bf16 tensor rate with fp32 accumulation, not by weight reads.
- `tf-cuda-test affine8` checks each narrow width's products against its codes widened onto the 8-bit tiles, bit
  for bit, the products against float64, every row count and split-K path byte for byte, and the prompt GEMM
  against the 4-bit and 8-bit tiles' prompt GEMMs.

## How the port works

- `zig/src/platform/sys.zig` (`@import("sys")`, wired into every module by `zig/build/sys.zig`) is the operating
  system as the engine calls it. On Linux and macOS it is `std.c`, `std.posix` and `std.DynLib` unchanged; on Windows
  `win_c.zig` and `win_posix.zig` give the same names over the UCRT, Win32 and Winsock.
- Files are opened with every share mode, so rename-over and unlink-while-open behave as on POSIX. Checkpoint reads
  skip the page cache (`FILE_FLAG_NO_BUFFERING`, as `O_DIRECT` on Linux). `/tmp` is the user's temporary folder and
  `HOME` falls back to `USERPROFILE`.
- The Hugging Face cache links snapshot files to blobs. Windows allows symlinks only with Developer Mode or elevation,
  so `pull` falls back to hard links (no extra space). `tensorfold rm` handles those hard links, and the copies
  huggingface_hub makes without links, the same way as links, and counts each file's bytes once.
- Checkpoint reads use threads (io_uring is Linux's).
- Integrated unified-memory GPUs on Windows (such as RTX Spark N1X `sm_121`) admit against the WDDM CUDA device pool
  (`cuMemGetInfo_v2`) while keeping the unified 10% reserve and 4 GiB default floor. A fresh device receipt must check
  the WDDM budget, allocation deltas and equality cells; source admission alone does not qualify the device.
- Under WSL2 the Linux build sees the same integrated N1X, but `/proc/meminfo` there is WSL's RAM (about 30 GiB on a
  128 GB machine whose firmware gives the GPU 96 GB), not the GPU's pool. With `WSL_DISTRO_NAME` set the integrated
  admission reads the CUDA pool, as on Windows; `TENSORFOLD_UNIFIED_HOST_COUNTS=1` restores procfs, `=0` forces the pool,
  and the CUDA backend refuses any other value at startup, naming the variable.
- The API key file is checked for type and size; Windows keeps access in ACLs, not mode bits, so the "unreadable by
  other users" check is the folder's ACL rather than `chmod 600`.

## Differences from Linux

- No io_uring, `ulimit` or Linux `/proc/meminfo` probe, and no `SIGHUP` (the key file is still reread when it changes).
- `TF_HEAT_*` thermal pacing reads Linux's `/sys/class/thermal` and does nothing on Windows.

## RTX Spark N1X: a receipt (2026-11-04)

An HP OmniBook X 14 (RTX Spark N1X, 128 GB, driver 617.21 / CUDA 13.4), HP Performance mode, plugged in, 1.2.2 with the
WSL admission change above:

- Native build: Zig 0.17.0, the CUDA 13.4 Windows-on-Arm toolkit assembled from NVIDIA's redistributable archives
  (`redistrib_13.4.3.json`, `windows-arm64`: nvcc, cudart, crt, cccl, nvvm, nvrtc, nvJitLink, nvptxcompiler, cuBLAS,
  NVTX, profiler API; winget's `Nvidia.CUDA` has no arm64 installer), VS 2022 Build Tools with the ARM64 C++ tools
  (`vcvarsall arm64`), `zig build native install -Dsm=121 -Dstrip=true`. `tf-cuda-test info`: sm_121, 48 SMs,
  113,103 MiB total; `smoke` passes; `glue` 1473 of 1473 byte-equal.
- `Blackfrost-AI/CYBER-FROST-3.8-FP4-Local` (Flash Next, ModelOpt mixed): 72.65 GiB, 4 streams at a 32,768-token
  window, ready in 35-46 s. vcruz305's `bench_v1.py` / `concurrency.py` clients, greedy, 400 tokens, client end-to-end:

| | WSL2 (Linux build) | native Windows |
| --- | ---: | ---: |
| One stream, code / DevOps / prose (tok/s) | 43.8 / 42.2 / 35.7 | 50.4 / 40.2 / 37.3 |
| First token, short prompt (s) | 0.21-0.24 | 0.22-0.28 (clients over a ~6 ms tunnel) |
| First token, 17,850-token prompt (s) | 10.2 | 10.9 |
| 1 / 2 / 4 streams, aggregate (tok/s) | 36.4 / 50.2 / 65.6 | 36.6 / 54.4 / 70.0 |
| Left for streams after the model and reserve | 15.4 GiB | 19.0 GiB |

The GPU ran at about 2.1 GHz and 42-49 W (the laptop's power cap; in Windows' power-saving mode it runs near 1.4 GHz).
The same laptop serving the same model through exllamav3 (vcruz305's EXL3 recipe, Cyber Frost 3.87 bpw) gave 38.6 /
34.5 / 27.8 tok/s, a first token in 0.74-0.80 s, and 36.2 tok/s aggregate at four streams.
