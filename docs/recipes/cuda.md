# CUDA implementation

## Engine versions

The family and checkpoint tables, Python transport and PyTorch/Triton implementation notes on this page describe
the Python 0.6.6 engine, available at the [`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6).
Its flags, formats, rank counts and measurements are historical, not the native Zig release's support matrix.
The native binary refuses `--prefill-fp8` and `--no-prefill-fp8`; its `--precision` options are family-specific
(see [Super VL's native modes](nemotron-3.5-super-vl.md)).

The native CUDA registry includes Nemotron, GLM-5.3-Flash, Qwen3.5/3.8 dense and Qwen3.6 MoE, Flash Next,
Gemma 4, MiniMax-M3.1-Flash, Kolibri-1, Spark-X2.6 and Dory. LFM2 and Drama have separate native open paths.
Qwen4 is registered as preparation with synthetic gates, without a real-checkpoint qualification.
A registry entry does not qualify every checkpoint, format, GPU or rank count.
MiniMax-M3.1-Flash refuses an A100: its CUDA path admits only sm_121 at exactly two ranks.
DeepSeek requires sm_90 or newer and remains refused by the release server pending whole-model gate #827.
Nemotron's `--precision checkpoint` is refused on an A100 because it needs Blackwell (compute capability 12.x).
GLM also refuses an FP8 or MXFP8 projection on sm_80 to sm_89 when its shape needs split-K partial storage that
this family does not hold. CUDA `--slide` learning is admitted only on sm_121.
See the [qualified models](../supported-models.md#qualified-models), [changes](../../CHANGELOG.md) and
[native CUDA runbook](../../RUNBOOK.md#linux-and-cuda) for recorded serving scope.
Native [GLM](glm-5.3-flash-cuda.md) has TP=2 and TP=3 serving receipts; native EXL3 loading and DFlash2 drafting
also exist for the families and formats recorded there.

Nemotron's MLX 4-bit has been checked on GB10 (sm_121), RTX 3090 (sm_86) and RTX PRO 6000 (sm_120).
The [RTX 3090 receipt](https://github.com/ashhart/TensorFold/issues/592) does not measure every sm_86 card.
Release kernels include the A100 (sm_80), and [#846](https://github.com/ashhart/TensorFold/pull/846) records
kernel checks on GA100. No served checkpoint is recorded on sm_80, so the A100 is not model-qualified.
Nemotron and dense Qwen have NVFP4/FP8 fallback code for sm_80 to sm_89, without thread-block clusters
(#901, #1470); no NVFP4/FP8 model run on sm_80 to sm_89 is recorded. Kernel checks do not establish that model receipt.

Inspect the installed binary with `tensorfold-native --version` and `tensorfold-native capabilities --json`.
The [native prompt controls](#native-prompt-controls) below describe the separate Zig CLI.

## Python 0.6 CUDA families

Python CUDA families read supported checkpoints through PyTorch loaders and execute family-specific Triton and
CUDA kernels. Use the [Python runbook](https://github.com/ashhart/TensorFold/blob/v0.6.6/RUNBOOK.md#nvidia-gpus)
for the container and two-rank setup.

In that environment, install the Python [0.6.6 release](https://github.com/ashhart/TensorFold/releases/tag/v0.6.6)
from its pinned revision, replacing the archived runbook's unpinned `pip install` command.
An unpinned install now selects the native default branch, not the Python engine.

```bash
python -m pip install "git+https://github.com/ashhart/TensorFold.git@cb2ebf0540f42604e2759b2ddef497861e928248"
tensorfold --version
```

The version must report `0.6.6` before using these Python serving flags.

The Python engine's Windows path is experimental, one GPU a process and not yet run on Windows hardware: see the
[Python runbook](https://github.com/ashhart/TensorFold/blob/v0.6.6/RUNBOOK.md#windows-with-an-nvidia-card).

| Family | CUDA execution |
| --- | --- |
| [Qwen3.8-27B](qwen3.8-27b.md#cuda) | One or two ranks, DFlash2 trees and context copies |
| [Flash Next](qwen3.8-flash-next.md#cuda) | One or two ranks, MTP chains and CUDA graphs |
| [Nemotron 3.5 Lightning](nemotron-3.5.md#cuda) | One or two ranks, MTP chains and CUDA graphs |
| [GLM-5.3-Flash](glm-5.3-flash.md#cuda) | Two ranks, MTP and optional DFlash2 |
| [Qwen3.6-35B-A3B](qwen3.6-moe.md#cuda-execution) | One rank, MTP chains and context copies, CUDA graphs |

An EXL3 checkpoint's trellis is read by one shared module for every family, any codebook (3inst, mcg, mul1)
and any width 1 to 8, mixed across a checkpoint and inside one MoE layer: `src/tensorfold/cuda/exl3/`, written by
@vcruz305 (#42). A family
whose CUDA engine reads it declares `EXL3_VARIANT = "any"`, and TensorFold checks the checkpoint before
downloading. The dense linear layer, its plan and its measured throughput are in [EXL3 weights](exl3.md);
`python -m tensorfold.cuda.exl3.inspect MODEL_DIR` prints what a checkpoint holds.
The module is at the [`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6/src/tensorfold/cuda/exl3)
([#42](https://github.com/ashhart/TensorFold/pull/42)). The native engine's EXL3 path is in
[EXL3 weights](exl3.md#native-cuda-zig); its reference decoder is `zig/src/core/exl3_format.zig`.

## Checkpoints

The table and measurements in this section describe Python 0.6.6. That engine serves NVFP4 and EXL3 checkpoints,
usually the ones Mia-AiLab's DGX Spark recipes run or your own exports, and MLX 4-bit checkpoints as the portable
option: the same files a Mac serves. `tensorfold serve` loads
the checkpoint you name; it picks none by itself.

| Family | NVFP4 | EXL3 | MLX 4-bit |
| --- | --- | --- | --- |
| Qwen3.8-27B | `nvidia/Qwen3.8-27B-NVFP4`, one rank | `turboderp/Qwen3.8-27B-exl3`, one rank | one or two ranks |
| Flash Next | `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (a mirror of local-inference-lab's), `local-inference-lab/Qwen3.8-Flash-Next-NVFP4`, `RadixArk/Qwen3.8-Flash-Next-NVFP4`, one rank | `turboderp/Qwen3.8-Flash-Next-exl3`, one rank | one or two ranks |
| GLM-5.3-Flash | not read | `brandonmusic/GLM-5.3-Flash-tr3-4bpw` (Brandon M. Music's; re-hosted as `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw`), two ranks (experimental) | two ranks |
| Qwen3.6-35B-A3B | not read yet | not read yet | one rank |
| Nemotron 3.5 Lightning | not read yet | not read yet | one or two ranks |

Mia-AiLab's checkpoints on Hugging Face (30 Sep 2026):
- Loaded and served here: `Mia-AiLab/GLM-5.3-Flash-EXL3-TR3-4bpw` (two Sparks; a byte-identical re-host of Brandon M.
  Music's `brandonmusic/GLM-5.3-Flash-tr3-4bpw`, under his ShapleyMCG License 1.0) and
  `Mia-AiLab/Qwen3.8-Flash-Next-NVFP4` (found by its `model_type`, `qwen3_8_flash_next`).
- Not tried yet: `Mia-AiLab/Qwen3.8-27B-EXL3`, `Mia-AiLab/Qwen3.8-27B-EXL3-2.0bpw`,
  `Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw`, `Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw` (a drafter),
  `Mia-AiLab/DeepSeek-V4.1-Flash-EXL3-2.9bpw` and `-3.0bpw` (DeepSeek-V4 has no CUDA engine yet).
- Not readable: the GGUF repositories (`Qwable-3.6-27b`, `Qwable-3.6-27b-MTP`, `Qwable-3.6-35b`,
  `Gemmable-4-12B-MTP-GGUF`, `Gemmable-4-31B-MTP-GGUF`); TensorFold reads no GGUF.

Prompts take bf16 activations by default. What that costs against the FP8 prompt path (`--prefill-fp8`), by
format ([prompt precision](#prompt-precision)):
- EXL3, every family: nothing; EXL3 prompts never took FP8 activations.
- NVFP4: about level on Flash Next (0.94-1.03x from 2k to 64k on local-inference-lab's export; RadixArk's has no
  FP8 prompt kernel, so nothing changes). The 27B's NVFP4 export runs its prompts in its own math by default
  ([NVFP4 precision](#nvfp4-precision)): 6,296-7,484 tok/s from 2k to 32k on an RTX PRO 6000, 0.95-0.97x vLLM's;
  at `--precision full` its bf16 prompts run 3,005-3,267 tok/s.
- MLX 4-bit: 0.73-0.82x on the 27B and 0.90-0.96x on Qwen3.6 from 2k to 128k; `--prefill-fp8` gives that speed
  back at FP8's precision. Flash Next's, GLM's and Nemotron's MLX 4-bit prompts were already bf16, so nothing
  changes for them.

## Native prompt controls

Qwen dense/MoE, Nemotron ModelOpt and Dory BF16 projections use the shared BF16 prompt tile from 1,024 rows.
`TF_CUDA_PROMPT_BF16=1` selects the tile; unset, blank or 0 retains main's lane projections.
`TF_CUDA_GDN_CHAIN_NORM=1` and `TF_CUDA_MOE_EXPERT_FIRST=1` opt into their prompt replacements.
All three default off pending current-head device equality; malformed values are refused by name.
The threshold is fixed. The prompt module always binds its required BF16 symbols, including with the switch off.
Flash Next keeps its own prompt selection and controls.

For Nemotron, the native `tensorfold run` command on a CUDA build accepts `--device N` to choose a CUDA ordinal. If
the flag is absent, it uses `TF_CUDA_DEVICE`, then device 0. `--segments N` enables
staggered prompt work for 1 through 4 whole 2,048-row chunks; without the flag it
uses `TF_CUDA_SEGMENTS`, then 1. The `tensorfold segments` command compares the
available segment counts and can profile the serial chunk parts.

Dory's recurrent block can run more than once a pass: `--loops N` serves the checkpoint with N passes over it,
1 through 4. Without the flag a checkpoint serves at its own `n_recurrent_loops`; the flag overrides it. The
schedule runs the input sublayers once, the recurrent block N times, then the output sublayers — 16 + 40×N + 16
steps with 8 + 20×N + 8 attention caches — and a token's KV and stream state grows from 36 KiB at one loop to 56
at two and 96 at four. A saved state records its loop count and never crosses to another. Zero and anything above
4 are refused at load ("--loops: passes over Dory's recurrent block, 1 to 4"); a negative count is refused at
parse. The other CUDA families, the HIP engines and Kimi on Metal refuse the flag by name, and `tensorfold run`
refuses it for any model that is not Dory.

Experimental: on a DGX Spark (GB10), `tensorfold run --carveout` on a CUDA build, or `TF_CUDA_CARVEOUT=1` for `tensorfold run` and
`tensorfold-native`, puts Nemotron's and Flash Next's KV caches in the memory the display controller
reserves, which MemAvailable never counts. The native engine maps a
DRM dumb buffer from `/dev/dri/card0` (`TF_DRM_CARD` picks another card) and registers it with
CUDA. The carveout is 1,792 MiB unless `TF_CUDA_CARVEOUT_MIB` says otherwise. Each sequence's key and value
planes go there while the carveout holds both, and the rest stays in device memory. The recurrent
state stays out, because every round reads and writes all of it. Copies into and out of this memory
run at about half the speed of ordinary memory and kernels reading it keep about 90%, so expect a small
decode cost. Placement leaves the arithmetic alone, so the output should not change. The DRM route needs
`nvidia_drm modeset=1`, access to the card's device node (`--device /dev/dri/card0` in a
container) and no display in use. The carveout is off by default. It is all or nothing: when the
driver can't hand over the whole size, the load stops with the failing step named instead of
running with less or without it. `tf-cuda-test carveout [MiB] [card]`
checks a machine: round trips from the host and from a kernel, and copy and read bandwidth. It
skips on a GPU that is not integrated and when it can't open the card. The idea comes from coolbho3k's
DeepSeek-v4.1-Flash-2x-DGX-Spark.

`TF_CUDA_CARVEOUT_SOURCE=daemon`, with the carveout on, takes the same reservation from a display-memory
daemon that holds it and lends it in 2 MiB slices, where the default source, `drm`, maps the dumb buffer.
The placement is the same for both. The size is `TF_CUDA_CARVEOUT_MIB` for both, but the daemon lends whole 2 MiB slices: the ask is rounded up to one and the slice it grants is the size used. kindling spark-os's dispramd listens on
`/run/dispram/dispram.sock` with a fixed key, which are the defaults; spark-attic's atticd listens on
`/run/spark-attic/attic.sock` and keeps a key for each box in `/etc/spark-attic/key`. Both speak one
protocol, so `TF_CUDA_CARVEOUT_SOCKET` and `TF_CUDA_CARVEOUT_KEY`, or `TF_CUDA_CARVEOUT_KEY_FILE` for a key
kept in a file, name whichever one a box runs. The key file is read only for this source. The claim is one
`SOCK_SEQPACKET` datagram each way, a JSON object, and the memory comes back as a descriptor by `SCM_RIGHTS`.
The engine maps that slice with CUDA's virtual-memory calls, so this source works where the driver refuses a
dumb buffer (the driver on kindling spark-os refuses `DRM_IOCTL_MODE_CREATE_DUMB`), and it needs neither the
card's device node nor `modeset=1`. A daemon that does not answer within 10 seconds, a refused claim, a slice
shorter than asked and a key file that is missing, not a regular file or empty on its first line each stop the
load with the cause named. A refused claim's line also quotes the daemon's own reason, escaped and cut at 128 bytes,
so a wrong key (`missing or unknown key`) reads differently from a full reservation (`not enough free carveout`).
The GPU's L2 cache does not hold the lent slice. On a GB10 with dispramd, reading the same 8 MiB 200 times ran at
209 GB/s from the slice against 810 GB/s from ordinary device memory, while one pass over 1.5 GiB ran the same
(244 against 238 GB/s) and a `cuMemcpyDtoD` into or out of the slice ran at about half speed (59 against 111 GB/s).
A kernel that rereads rows, as attention over a KV cache does, runs at memory speed and not cache speed, which is the
likely cause of what Nemotron measured: a 108,012-token prompt took a 35.6 s prefill against 22.4 s and 11.5 ms a token
of decode against 8.85, with the output unchanged. A short prompt measured the same as without the carveout. The DRM
source behaves differently: on DGX OS (driver 580.178.04, 4 KiB pages) a registered dumb buffer reread at 711 GB/s
against 844 for ordinary memory, streamed at 157 against 259 GB/s, and the same 108,012-token prompt measured the same
prefill (22.4 s) and decode within 2% of running without the carveout. Measure a daemon's slice on the box before
relying on it.

Flash Next keeps one contiguous cache there at a time, as many whole planes of a full window as the
carveout holds: the keys and values of the first attention layers, then their indexer keys, then their
pooled keys. At 262,144 tokens the default 1,792 MiB holds three layers' keys and values and four layers'
indexer keys, all of it; a daemon's 2,044 MiB reservation holds three more indexer keys and three pooled
keys, 2,032 MiB. A shorter cache takes the same planes, so it fits too. The DeltaNet state, the MTP head's
cache and the pages of `TF_FLASHNEXT_KV_PAGES` stay in device memory. The memory budget counts those planes
out of the first stream's window, so the other streams' pages, or the streams admitted, grow by them; the
startup log names the planes and the bytes. It needs one rank.

Preparing a DGX Spark for the carveout:

1. Kernel mode setting: `sudo cat /sys/module/nvidia_drm/parameters/modeset` must print `Y`. DGX OS's
   driver package sets it in `/etc/modprobe.d/nvidia-graphics-drivers-kms.conf`. If it prints `N`, remove
   any `modeset=0` line under `/etc/modprobe.d/`, add `options nvidia_drm modeset=1 fbdev=0` to a file
   there, run `sudo update-initramfs -u` and reboot. Check `cat /sys/module/nvidia_drm/parameters/fbdev`
   too: with `Y` the console framebuffer can take part of the reservation. The receipts ran with
   `fbdev=0` on driver 595.91.07; `fbdev=1` and older drivers are untested.
2. No display: DGX OS boots `graphical.target` and runs gdm even with no monitor attached, and its
   framebuffers take part of the reservation, so a stock Spark stops with `DumbBufferRefused`. Every
   connector in `cat /sys/class/drm/card*-*/status` must read `disconnected` and no desktop session may
   hold the card. To try it without a reboot, run `sudo systemctl isolate multi-user.target`
   (`sudo systemctl isolate graphical.target` brings the desktop back). To keep it, run
   `sudo systemctl set-default multi-user.target` and reboot. `sudo fuser -v /dev/dri/card0` must then
   list no display server.
3. Access to the card: `/dev/dri/card0` belongs to the `video` group. Add the user with
   `sudo usermod -aG video $USER` and log in again, or pass `--device /dev/dri/card0` to a container.
   `ls -l /dev/dri/by-path/` shows which card node belongs to the GPU.
4. Check: `tf-cuda-test carveout` prints PASS for both round trips and the bandwidth lines. A failing step
   is named in the error: `CardUnavailable` when the node can't be opened (step 3, or step 1 when no
   card node exists), `DumbBufferRefused` when the driver won't hand over the whole size (step 2, or
   step 1's `fbdev`).

CUDA capture and packing use the repository's Triton manifest tool. It records
Triton and extension launches, maps them to cached kernels and metadata, and
checks the packed manifest on CPU before a CUDA run.

## Arithmetic and state

Each engine defines its own serial reference. A verify row uses the same group order, K split and
rounding as that row alone. Attention partitions depend on absolute key position; router ties use a
stable ID order. Recurrent commits replay the accepted path with the same update routine.

Native CUDA has tensor-parallel serving as well as one-GPU paths. GLM, MiniMax and Nemotron take
`--tp`, `--rank`, `--master` and `--master-port` (see [native GLM placement](glm-5.3-flash-cuda.md#run)); their
`TF_*_RANK` and `TF_*_WORLD` variables are aliases for one release (the start-up warning names the release that refuses them). Other families take the flags only where their native
options support ranks; for example, [Super VL](nemotron-3.5-super-vl.md) serves on one or two GB10s. A rank option is not universal family support.
Ranks on more than one host must share a key file: see
[Ranks on more than one host](../../SECURITY.md#ranks-on-more-than-one-host).

The following transport and two-rank reduction notes describe Python 0.6.6. In that engine, @jayleaton's
[#219](https://github.com/ashhart/TensorFold/pull/219) gave the communicator its transport interface
([`src/tensorfold/cuda/comm.py`](https://github.com/ashhart/TensorFold/blob/v0.6.6/src/tensorfold/cuda/comm.py)).
A two-rank engine opens its communicator with `tensorfold.cuda.comm.open_comm`: NCCL, wrapped by a registered
transport (a `Transport` subclass) when `TF_COMM_BACKEND` names one; NCCL stays the control channel, and the ranks
refuse to start with different transports. A model exchange calls `fast_gather`, which takes the transport's
`all_gather_fast` where there is one; `exchange` trades tensors with a peer (an NCCL send / receive group), and
`check` raises a transport's recorded failure after a synchronizing exchange. A transport moves bytes, so a reply
never depends on it.

The default two-rank decode paths gather fp32 partials and add them in rank order. The dense Qwen
prefill path gathers bf16 partials and adds them in fp32. Rank 0 chooses the window and both ranks
execute the same forwards. Prefix token IDs must describe the state actually cached on each rank.
CUDA graphs replay the same kernels using stable buffers; changing capture shapes must preserve these rules.

## Shared kernels and prefill

The Python files named here are at the [`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6/src/tensorfold/cuda).
Several native kernels under `zig/kernels/cuda/` are their device code, noted beside each.

`src/tensorfold/cuda/kernels/qmm.py` packs 4-bit weights for the shared CUDA matmul. Its decode kernel fixes
the K split by weight shape, while the prompt kernel (`qmm_prefill.cu`) rounds each weight once to bf16 and adds
every product over K in one fp32 chain, the arithmetic of MLX's prompt matmul (natively `zig/kernels/cuda/qmm_group.cu`
and `qmm_prefill.cu`). NVFP4, FP8 and MXFP8 weights take
`src/tensorfold/cuda/nvfp4/prompt.cu` (natively `zig/kernels/cuda/prompt16.cu`), where each weight is exact in bf16.
Prompts run in chunks of up to 4,096 tokens with bf16
activations, as decode does. A row's bits never depend on its chunk or the kernel's tile, so a resumed prompt
equals a fresh one; they differ from decode's, so the engines retain prompt-end states and prefill replies
again on a follow-up.

`src/tensorfold/cuda/kernels/gdn.py` and `attention.py` support several streams in one call. Each stream
supplies its own tree, cache offsets and accepted path. `src/tensorfold/cuda/experts.py` groups routed
row/expert pairs so the MLX 4-bit formats of Flash Next, GLM and Nemotron share expert kernels, with
separate prefill and decode forms. A shared call must preserve each row's arithmetic and each stream's cache.
Natively, `zig/kernels/cuda/gdn.cu` carries the device code of the `gdn.cu` behind `gdn.py`, and
`zig/kernels/cuda/experts.cu` and `experts_prefill.cu` that of the Python expert kernels; `attention.py` has no native
counterpart.

<a id="prompt-precision"></a>

### Prompt precision

The FP8 prompt and NVFP4 measurements below describe Python 0.6.6; the native binary refuses `--prefill-fp8`
and `--no-prefill-fp8`. Native `--precision full` and `--precision checkpoint` are family-specific: Super VL's
checkpoint math needs Blackwell, while dense Qwen's ModelOpt path accepts full precision only.

The native Qwen3.5 engine has its own switch, `--prompt-precision int8` (bf16 by default). Prompt passes past 16 rows
quantize each MLX affine 4-bit projection's inputs to int8, one scale (amax / 127) a 64-input group, and run the int8
mma (`cuda.w4a8`, `w4a8_prefill.cu`). The per-64 integer dot is exact int32. Group sums and the scaled epilogue add in
fp32 and can round; weights of other widths keep the bf16 prompt GEMM. The quantized inputs take 76.5 MiB of device memory, only with the switch on.
Qualification requires kernel-contract receipts and same-build bf16 controls. Record revision, binary, model,
fixture, compiler, flags and fatbin hashes with the quality and timing results. The input commit's performance and
quality measurements are contributor observations until those receipts and the chunk, cache, draft and concurrency
comparisons are complete.

In Python 0.6.6, prompt matmuls take bf16 activations by default. `--prefill-fp8` switches the ones that have an FP8 kernel (the
27B's and Qwen3.6's MLX 4-bit projections, and the FP8, NVFP4 and MXFP8 layers of NVFP4 checkpoints) to e4m3
activations with one scale a row, the arithmetic of TensorFold 0.5.0's prompts; `--no-prefill-fp8` asks for bf16 by
name. e4m3 keeps 3 mantissa bits to bf16's 7, and one scale a row loses a row's small values when one of its channels
is large. Either way a drafted reply equals the same server's serial one and a resumed prompt equals a fresh one;
only the prompt's own arithmetic changes.

Quality over 8 sequences of 4,096 tokens (wikitext-2, CPython source, chats), every position scored. The reference
is an fp32 forward from the checkpoint (every activation in fp32, the 4-bit weights dequantized exactly); Flash Next
has no fp32 forward, so its reference is the engine's own decode path. KL is KL(reference || prompt path) over the
vocabulary, top-1 the share of positions whose likeliest token matches the reference's.

| Model | Prompt rows: KL mean, top-1 | The reply after a 3,072-token prompt: KL mean, top-1 | PPL on wikitext / code |
| --- | --- | --- | --- |
| Qwen3.8-27B MLX 4-bit, bf16 | 0.0031, 99.2% | 0.0037, 99.4% | +0.20% / +0.03% |
| Qwen3.8-27B MLX 4-bit, FP8 | 0.0624, 93.7% | 0.0156, 98.0% | +1.30% / +4.10% |
| Qwen3.6-35B-A3B MLX 4-bit, bf16 | 0.0043, 98.2% | 0.0035, 98.1% | +0.04% / -0.31% |
| Qwen3.6-35B-A3B MLX 4-bit, FP8 | 0.0289, 94.8% | 0.0071, 97.4% | +0.68% / +1.82% |
| Flash Next NVFP4 (against decode), bf16 | 0.0081, 97.9% | | +0.17% overall |
| Flash Next NVFP4 (against decode), FP8 | 0.0167, 96.9% | | +0.39% overall |

The engine's decode path lands at 0.0023 (27B) and 0.0045 (Qwen3.6) on the same reference, so bf16 prompts sit at
decode's level. Rounding each 4-bit weight to bf16 in the prompt matmul, as MLX does, measures the same as exact
weights.

Cold prefill on one DGX Spark (GB10), served, prompts of Python standard-library code with a unique first line,
median of two, tok/s. vLLM's numbers come from one DGX Spark too, on NVIDIA's NVFP4 checkpoints of these models,
whose matmuls take FP4 activations (FP8 on their FP8 layers):

| Model | Prompt | 2k | 8k | 16k | 32k | 64k | 128k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B MLX 4-bit | bf16 | 1,350 | 1,418 | 1,379 | 1,298 | 1,164 | 965 |
| | FP8 | 1,842 | 1,950 | 1,878 | 1,728 | 1,498 | 1,181 |
| | vLLM, NVFP4 checkpoint | 2,253 | 1,969 | 1,683 | 1,300-1,428 | 897-1,244 | 999 |
| Qwen3.6-35B-A3B MLX 4-bit | bf16 | 7,260 | 7,658 | 6,910 | 6,311 | 5,102 | 3,675 |
| | FP8 | 7,766 | 8,208 | 7,715 | 6,735 | 5,376 | 3,819 |
| | vLLM, NVFP4 checkpoint | 5,907 | 5,881 | 5,090 | 3,951 | 2,693 | |

On Flash Next's NVFP4 checkpoint (MXFP8 attention and DeltaNet layers), bf16 prompts run 0.94-1.03x the FP8 ones
from 2k to 64k. Most of the 27B's prompt time is matmuls, four fifths of a chunk at short context. At bf16 they run at
about 88 TFLOPS, 84% of the GB10's practical bf16 rate, against about 130 for the FP8 kernel.

<a id="nvfp4-precision"></a>

### NVFP4 precision

An NVFP4 checkpoint names the formats of its activations as well as its weights. `--precision checkpoint`, the
default, runs that math, as the checkpoint's own runtimes do: each row is quantized under the checkpoint's static
input scale, to NVFP4 (per-16 e4m3 block scales) in NVFP4 layers and to e4m3 in FP8 layers. `--precision full` runs
bf16 activations against the stored weights exactly. The weights are the same in both modes; only the math changes.
A drafted reply equals the same server's serial one, and a resumed prompt a fresh one, in either mode. Which math a
GPU runs under `checkpoint` (its startup line says which; no GPU from 8.9 is refused):

| GPU | NVFP4 layers | FP8 layers |
| --- | --- | --- |
| SM 12.x (RTX 50, RTX PRO 6000 Blackwell, DGX Spark) | FP4 x FP4, block-scaled mma | FP8 x FP8 |
| SM 8.9-10.x (RTX 40, H100, H200, B200) | W4A16 (bf16 activations) | FP8 x FP8 |

`nvidia/Qwen3.8-27B-NVFP4` ran on an RTX PRO 6000 Blackwell Max-Q and a DGX Spark (GB10). The SM 8.9, 9.0 and 10.0
builds are compiled, and their math is checked on Blackwell: the SM 8.9-10.x choice served with drafted == serial,
and the split-K reduction those GPUs take without clusters bit for bit against the clusters' one. They have not run
on those cards yet.

Quality over 8 sequences of 4,095 positions (wikitext-2 test x 4, CPython source x 4), against an fp32 forward of
the stored weights; vLLM's prompt log-probs give top-1 and perplexity only. Seven sequences leave out one wikitext
slice where the fp32 reference itself is off at a few positions.

| Math | KL mean, 8 / 7 sequences | Top-1, 8 / 7 | Perplexity against fp32, 8 / 7 |
| --- | --- | --- | --- |
| `--precision checkpoint` | 0.0703 / 0.0662 | 92.9% / 93.1% | +3.89% / +4.24% |
| `--precision full` | 0.0026 / 0.0006 | 98.9% / 99.0% | -0.22% / -0.04% |
| vLLM MTP=3 (checkpoint math) | | 93.0% / 93.2% | +3.36% / +3.97% |

Speed on an RTX PRO 6000 Blackwell Max-Q at a 250 W power limit (the card allows up to 325 W),
tok/s, the median of two passes, against vLLM MTP=3 on the same weights and window (34,816 tokens), DFlash2 drafts,
256-token replies; cold prompts are the final build's (three of each length; its MLPs quantize the SwiGLU rows
straight to down's NVFP4 input). Streams are concurrent requests; 4 and 8 are aggregates. Under load both engines sat
at 247-250 W (a 0.3 s 2k prompt barely reaches it), the SM clock between 1,522 and 2,032 MHz, so compute-bound cells
(prompts, 8 streams) are the ones a higher limit would move most. vLLM ran at `--gpu-memory-utilization 0.29`, and at
0.32 for 8 streams (at 0.29 its cache admits fewer than 8 requests at once).

| Cell | checkpoint | full | vLLM | checkpoint / vLLM |
| --- | ---: | ---: | ---: | ---: |
| 1 stream, code / chat, greedy | 272.8 / 182.9 | 222.2 / 155.6 | 151.4 / 130.6 | 1.80x / 1.40x |
| 1 stream, code / chat, sampled | 274.1 / 162.2 | 238.8 / 151.4 | 134.2 / 115.7 | 2.04x / 1.40x |
| 4 streams, code / chat, greedy | 675.8 / 466.5 | 482.0 / 361.5 | 557.3 / 451.7 | 1.21x / 1.03x |
| 4 streams, code / chat, sampled | 654.9 / 420.5 | 466.3 / 348.1 | 535.3 / 422.6 | 1.22x / 0.99x |
| 8 streams, code / chat, greedy | 858.0 / 656.8 | 597.5 / 457.4 | 1,009.5 / 907.5 | 0.85x / 0.72x |
| 8 streams, code / chat, sampled | 834.5 / 584.1 | 578.9 / 428.4 | 896.8 / 730.6 | 0.93x / 0.80x |
| Cold prompt, 2k / 8k | 6,990 / 7,484 | 3,005 / 3,267 | 7,390 / 7,804 | 0.95x / 0.96x |
| Cold prompt, 16k / 32k | 7,100 / 6,296 | 3,213 / 3,039 | 7,350 / 6,491 | 0.97x / 0.97x |

On one DGX Spark (an earlier build, whose prompts ran on the decode kernel), one stream measured 59.47 tok/s against
vLLM's 25.32 on code and 40.69 against 24.27 on chat (greedy, checkpoint math), 8 streams 0.85-1.07x vLLM, and the
first token at 2k came after 1.23 s against vLLM's 0.84 (ahead from 32k).

`--prefill-fp8` belongs to `--precision full`: under the checkpoint's math its prompts already take FP4 and FP8
activations, so the server refuses the pair. The bf16 GDN gates of NVFP4 and EXL3 checkpoints take a bf16 prompt kernel
whose rows never depend on their chunk; an EXL3 27B's prompt bits change with it, still equal to its fresh prefill.

## Requests and memory

This section describes the Python 0.6.6 engine's CUDA families. The native CUDA build reads the same
`TENSORFOLD_MEMORY_RESERVE_GIB` (@MiaAI-Lab, [#133](https://github.com/ashhart/TensorFold/pull/133)) and
`TENSORFOLD_CUDA_MEMORY_LIMIT_GB` (@eleqtrizit, [#165](https://github.com/ashhart/TensorFold/pull/165)) in
`zig/src/native/cuda_memory.zig`; its own reserves are in the [API reference](../api.md#context-and-errors).

In Python 0.6.6, CUDA `--parallel auto` serves one request at a time. Set an explicit `--parallel N` above one for shared
Qwen3.8-27B or Flash Next rounds on one or two ranks; Nemotron, GLM and Qwen3.6 remain serialized. The shared
scheduler admits requests between decode rounds, then verifies each active stream's drafts together and commits
each stream independently. On the 27B, a new prompt prefills 1,024 tokens a round while the other streams keep
decoding, and its state is kept at message starts (the second message and the last assistant turn), so prompts that
share a system prompt or extend a conversation resume there with a fresh prefill's bits.

Cache capacity is fixed at startup and bounds prompt plus reply.
A positive context that exceeds the startup budget is refused; automatic capacity is an estimate.
The budget grants a discrete card its free memory less a floor of a tenth of the card, at least 4 GiB, for the
CUDA context and workspace memory the estimate does not count. `TENSORFOLD_MEMORY_RESERVE_GIB` moves that floor
(at least 2 GiB), and `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` caps the grant from above in GiB, an absolute budget like
the MLX one. A floor close to the smallest can end requests with CUDA errors mid-reply
(`PYTORCH_CUDA_ALLOC_CONF` `=` `expandable_segments:True` reduces fragmentation near the cap).
Unified-memory GPUs share physical RAM with host buffers and file-backed model data. Admission uses the
host's available memory, at most the free memory CUDA reports plus the checkpoint's own cached bytes, less a floor of
a tenth of RAM (at least 4 GiB) that `TENSORFOLD_MEMORY_RESERVE_GIB` can move. The checkpoint's clean pages stay in
the page cache, so the first prompt does not fault the weights back in; other memory still bounds the budget. The plan
considers mapped-table residency when sizing an automatic window.
It accounts for stream count and retained caches where concurrency is enabled.
The native engine's memory plan and its settings are in the [API reference](../api.md#context-and-errors).

Two-rank Flash Next, Nemotron and GLM requests finish on both ranks after a client disconnects, keeping the
collective sequence aligned. MLX disk snapshots and cache-budget flags do not configure these CUDA
caches. The CUDA CLI applies `--alias` too; `--name` sets the served model ID. `--thinking`,
`--reasoning-effort` and `--thinking-budget` set the defaults a request's `chat_template_kwargs.enable_thinking`,
`reasoning_effort` and `thinking_budget` override, as on the Mac.

## Multi-GPU P2P startup report

The native CUDA implementation has this report on its ranked paths; DeepSeek's implementation remains behind
the release server's #827 refusal. With two or more CUDA ranks, each rank logs `p2p:` facts: its GPU and PCI bus id,
the driver, CUDA driver API and NCCL versions, each other GPU's NVML P2P read and write status and PCIe path
(`nvidia-smi topo -m`'s names), CUDA's peer access when the process sees more than one device, the values of
`NCCL_P2P_DISABLE`, `NCCL_P2P_LEVEL`, `NCCL_P2P_READ_ENABLE`, `NCCL_SHM_DISABLE`, `NCCL_ALGO`, `NCCL_PROTO` and
`CUDA_VISIBLE_DEVICES` that are set, and the transport NCCL chose for this rank's connections (P2P read or write,
SHM or NET). GLM prints the device and capability facts immediately after NCCL init, before its first peer warm-up
transfer. The transport comes from NCCL's own INFO log, written to a private temporary file during init and removed
when startup diagnostics finish. A line before init names that file; GLM's minute wait warnings repeat its path.
The early report leaves capture active through warm-up. Capture is skipped when `NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS`
or `NCCL_DEBUG_FILE` is set. NCCL connects peers on first use unless `NCCL_RUNTIME_CONNECT=0`, which GLM sets when
unset: GLM reports the transport before warm-up if known, otherwise after warm-up or when the ranks are ready.
Nemotron reports it when its ranks are ready, and DeepSeek and Flash Next say `transport not reported` unless a
connection was made by then (on DeepSeek the probe makes one). A P2P status other than OK adds one warning naming
what NVML or CUDA reported.

TensorFold never enables peer access itself; NCCL sets up its own peers. The report changes no driver, BIOS or IOMMU
setting and overrides no NCCL setting the user made. NVML (`libnvidia-ml.so.1`) is optional. One rank logs nothing
new, and `TENSORFOLD_P2P_DIAGNOSTICS=0` turns the report off. `TENSORFOLD_P2P_PROBE=1` (GLM, Nemotron and DeepSeek)
times a 32 MiB-a-rank NCCL all-gather after init (after peer warm-up on GLM) and logs its bus bandwidth. Set it on
every rank or none, since a rank without it leaves the others waiting in the probe. `capabilities --json` adds a
`p2p` object with NVML's GPUs and every pair's status on a host with two or more GPUs.

## Measuring

Use the [public benchmark command](README.md#measurements), the same client and fixtures for each engine,
and record runtime and checkpoint revisions. Decode, prefill, memory and comparative speed for 0.3.5 are
TBD [release-0.3.5].

Compare exact output separately from throughput. Test long prompts as well as short fixtures and compare
resumed requests with fresh ones. When profiling NCCL, exclude annotation events from summed GPU time to
avoid counting a collective twice. Record system memory pressure alongside GPU timing on unified-memory
systems rather than inferring a kernel regression from one slow run.

The [CUDA family guide](adding-a-cuda-family.md) specifies the interface and required checks.
