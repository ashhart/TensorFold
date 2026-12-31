# Nemotron 3.5 Lightning

The model combines Mamba-2, attention and MoE blocks. The native family is `zig/src/families/nemotron/`, on Metal,
CUDA and HIP; the native prompt reuse, routed experts, shared rounds and HIP sections below describe it, and the
[README](../supported-models.md#qualified-models) lists its qualified checkpoints and hardware.

The MLX execution, CUDA, draft vocabulary and measurements sections describe the Python engine,
frozen at 0.6.6 and available at the [`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6). Its MLX family
is [`src/tensorfold/families/nemotron_h/`](https://github.com/ashhart/TensorFold/tree/v0.6.6/src/tensorfold/families/nemotron_h),
with Metal kernels in
[`src/tensorfold/kernels/nemotron/lightning/v1/`](https://github.com/ashhart/TensorFold/tree/v0.6.6/src/tensorfold/kernels/nemotron/lightning/v1).

## Run

```bash
tensorfold pull TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit
tensorfold serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --name bench
```

The checkpoint includes `mtp-4bit.safetensors`; `pull` and `serve` check that it is available.
`--no-drafts` or request field `"draft": false` selects serial decoding. In the Python engine, MLX supports affine 4-bit
projections and experts in groups of 32 or 64; unsupported formats are refused before weight downloads
and checked again at load. CUDA supports the named 4-bit/group-64 checkpoint. The native engine serves the named
checkpoint on Metal, CUDA and HIP, and NVIDIA's NVFP4 export on CUDA.

On CUDA, NVIDIA's NVFP4 export serves the same way:

```bash
tensorfold pull nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4
tensorfold serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 --name bench
```

A ModelOpt export whose `ignore` list leaves the shared experts BF16 beside NVFP4 routed experts serves too; the shared
experts then run as stored, in BF16. Every MoE layer must store them the same way.

On CUDA a ModelOpt folder may also hold its Mamba and attention matrices as TFQ v6 shards (`*.tffp6`), at 6 bits with
8-bit rows. A shard's matrix is named as the checkpoint names it (`backbone.layers.0.mixer.in_proj`, `out_proj`,
`o_proj`), with q, k and v stacked by rows as `qkv_proj`. The shards hold those of every such layer, an MTP head's aside,
and run as stored in place of the safetensors' own. Such a folder is another checkpoint: its answers are its own, and
without the shards nothing changes. It runs on one GPU, without `--segments` and without `--precision`, whose `full`
means BF16 rows into every layer. A folder that lacks one of the matrices, or also holds expert shards
(`moe_L*.tffp6`), is refused, and so is Super VL's on Blackwell, which runs in NVIDIA's own FP4 and FP8 math there.
[`cut_mixers.py`](../receipts/nemotron-mixers-tfq6/cut_mixers.py) cuts the matrices out of the same revision's BF16
weights for TFQ's converter; the engine checks names, sizes and the shards' own checksums, not where they came from.

On Metal the native engine also serves MLX checkpoints at a width per module (2, 3, 4, 5, 6 or 8 bits, not 7, in groups
of 32, 64 or 128), such as `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4`, `-oQ6` and `-oQ8`, the three
measured. A matrix at 4-bit in groups of 64 runs on the kernels above. Any other width runs on the shared row kernels in
decode. In prompt chunks past 128 rows, dense matrices in groups of 64 run on tiled kernels and the routed experts on
width-general gathers; dense matrices in other groups stay on the row kernels. These checkpoints carry no MTP head. Copy
`mtp-4bit.safetensors` from the 4-bit checkpoint into the folder to draft; without it each round decodes one token. With
the head on an M3 Ultra, greedy prose decodes at 162 tok/s with oQ4, 117 with oQ6 and 111 with oQ8, against 188 with the
4-bit checkpoint, and prompts of 8,192 to 32,768 tokens read at 0.96x to 0.99x mlx_lm's rate on the same checkpoint; a
server's first 2,048-token prompt after it starts reads at 0.78x to 0.90x. For MLX affine checkpoints, CUDA, HIP, the
Intel GPU engine and `--slide` refuse widths other than 4-bit group 64 and name the first such module.

## MLX execution and exactness

This section describes the Python 0.6.6 engine's MLX family.

The lane engine verifies MTP drafts and context copies. TensorFold projections use tensor-unit kernels
where available and row-exact kernels elsewhere. Fused routing, Mamba updates and expert kernels keep
serial and window arithmetic consistent. Drafting depends on the load-time row check, not an MLX downgrade.

Rollback retains the accepted Mamba convolution and recurrent states and trims attention caches.
Alternating KV buffers let pipelined decode avoid overwriting state still read by the preceding step.
The lane engine can combine requests after load-time shared-forward checks. Prompt chunks start at
detected assistant-message boundaries and the second message at least 256 tokens after the previous
chunk start, or after 2,048 tokens when no earlier boundary qualifies. Prefix reuse starts only at these
cuts, so cold and resumed prompts use the same chunks; templates without markers use 2,048-token chunks.

## CUDA

This section describes the Python 0.6.6 engine's CUDA family; its `--tp`, `--rank`, `--master` and `--prefill-fp8`
flags are that engine's. The native binary refuses `--tp` above 1 for Nemotron by name, since its CUDA family has
no tensor-parallel ranks, and refuses `--prefill-fp8`. The native CUDA build serves Nemotron on one GPU, from
the MLX 4-bit checkpoint or NVIDIA's NVFP4 export, with concurrent requests sharing each round, and its own
`--mtp-drafts` (at most 15 for this model) and `--mtp-confidence` set MTP drafts in lone and shared rounds; see the
[native CUDA runbook](../../RUNBOOK.md#linux-and-cuda).

In 0.6.6, CUDA read this model's MLX 4-bit checkpoint only, not its NVFP4 and EXL3 exports. Its prompt matmuls
have no FP8 kernel, so prompt precision does not change and `--prefill-fp8` is refused.

Use the [CUDA container setup](https://github.com/ashhart/TensorFold/blob/v0.6.6/RUNBOOK.md#nvidia-gpus). One or two
ranks are supported.
Pull the checkpoint on each rank and start rank 1 first:

```bash
tensorfold serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --tp 2 --rank 1 --master 192.0.2.1
tensorfold serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --tp 2 --rank 0 --master 192.0.2.1 --name bench --host 0.0.0.0
```

The default cap is three MTP drafts. Later drafts stop when their cumulative head confidence falls below
20%; the first draft is retained. `--mtp-drafts N` sets a cap from zero to eight. Context copies can also
supply proposals, and verification uses windows of up to 16 rows.

The shared grouped expert kernel handles routed experts and two half-width shared experts. Mamba
convolution and recurrent state commit by replaying the kept rows before the next window. Attention
uses fixed 512-key chunks and merges them in order. Prefill uses separate prompt-chunk kernels.

Requests take turns. The engine retains prompt and reply states for prefix reuse; `"draft": false`
uses a separate serial engine. The default requested context is 16,384 tokens, subject to startup
memory admission; `--context` sets an explicit window. Inspect the reported capacity before sending
long requests. Both backends use the same public draft list below.

## Native Omni video

The maintained CUDA Bolt family shares RADIO with image input. See the [video recipe](nemotron-omni-video.md)
for checkpoint requirements, request parts, limits and qualification status.

## Draft vocabulary provenance

This section describes the Python 0.6.6 engine's list,
[`src/tensorfold/families/nemotron_h/draft_ids.txt`](https://github.com/ashhart/TensorFold/blob/v0.6.6/src/tensorfold/families/nemotron_h/draft_ids.txt).
The native engine embeds its own 49,152-ID list, `zig/src/families/nemotron/draft_ids.txt`, on Metal, CUDA and HIP;
the rebuild below does not produce it.

The shipped `draft_ids.txt` contains 32,768 sorted IDs. It can be rebuilt byte for byte from CPython
3.14.5's standard-library Python files, excluding `site-packages`, plus tracked Python and Markdown
files from TensorFold commit `cfea94372391f3761d42d0d8946462adf28a68b4`.
No PyPI package source or working-tree text is part of this corpus.

Tokenizer JSON SHA-256:

```text
623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7
```

Use `tokenizers==0.22.2` and the archived commit's `tools/draft_vocab.py`, whose SHA-256 is
`980f3d0c3520260d49841b85b5298b08109b7148e99fb5d7a03f4011df7b26a4`.
Place the matching tokenizer at `tokenizer.json`. In an empty output directory within a repository clone,
export the tracked corpus and copy a clean CPython 3.14.5 stdlib:

```bash
git archive --format=tar --prefix=corpus/tensorfold/ cfea94372391f3761d42d0d8946462adf28a68b4 | tar -xf -
python3.14 -B - <<'PYTHON'
from pathlib import Path
import shutil
import sys
import sysconfig
assert sys.version_info[:3] == (3, 14, 5)
source = Path(sysconfig.get_path("stdlib")).resolve()
for path in sorted(source.rglob("*.py")):
    rel = path.relative_to(source)
    if "site-packages" in rel.parts or "__pycache__" in rel.parts:
        continue
    path.resolve().relative_to(source)
    dest = Path("corpus/cpython") / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)
PYTHON
TOKENIZERS_PARALLELISM=false python3 -B corpus/tensorfold/tools/draft_vocab.py tokenizer.json draft_ids.txt --size 32768 --min-count 1 'corpus/cpython/**/*.py' 'corpus/tensorfold/**/*.py' 'corpus/tensorfold/**/*.md'
```

The verified stdlib came from Homebrew CPython 3.14.5. The selected corpus contains 1,849 stdlib Python
files and 173 package Python/Markdown files. The generator reads 1,995 nonempty UTF-8 files and
10,172,943 tokens. It skips unreadable files and text over its default 2,000,000-character limit.
It keeps IDs below 1024, then IDs by frequency, then the lowest unused IDs until full.

Expected output SHA-256:

```text
436840405e3507339efe85c410bb87a927ede7eb44eae620c0dda225c392d45f
```

A different stdlib distribution can change the selected files. Check the output hash before adopting a
rebuild. This subset affects draft proposals only; the target still verifies against its full vocabulary.

## Native prompt reuse

The Zig engine keeps a stream's prompt state at each planned chunk end: every Mamba conv and SSM state, the KV rows and
the draft head's KV rows (`zig/src/families/nemotron/snapshot.zig`). A later request whose prompt extends a kept state
resumes there. Both the keep and the resume are copies on the GPU, on the engine's own queue, so neither waits for the
host. `--prompt-cache-gib` sizes the memory as for Flash Next; `0` turns it off.

With the prompt cache enabled, an idle pass can prefill the completed reply for a later turn. It keeps only existing
planned boundaries with the MTP head's one-token lookahead, so a short reply may offer no later reusable point.
The pass waits 150 ms for an immediate follow-up and yields at its next chunk boundary when another request arrives.
It lands each background chunk before submitting another, retaining the foreground pass's existing lookahead.
`TF_LANE_TRACE` records a warm pass's start and end, including an interrupted pass.

Measured on an M5 Ultra (256 GB), macOS 27.0.1, Zig 0.17.0, checkpoint revision `d9d758fb`, with
`--context 32768 --temperature 0 --no-thinking`, greedy, 96 reply tokens, a 9.2k-token chat over four turns:

| | Turns 2-4, cache off | Turns 2-4, cache on |
| --- | --- | --- |
| Prompt time | 1.29-1.36 s | 0.28-0.31 s, 9,213 tokens resumed (turn 4: 9,556) |

A fresh 9.2k-token prompt costs the same with the cache on or off: 1.07 s mean over four prompts each way, alternated,
while the cache keeps two states (106 MiB each) per prompt. Every reply equalled its cache-off reply: one conversation
alone, two conversations at once with `--parallel 4` (each equal to its solo run), and `--no-drafts`; drafted output
equalled `--no-drafts` throughout.

`--learn` keeps the states at shared cuts (a system prompt and its tools) on disk, under an identity made of the
checkpoint's config and tensor index, each shard file's size, inode and change times, the prefill step, the head,
every kernel source, a probe's prompt-pass bits, the OS build and the chip
(`zig/src/families/nemotron/learned_prompts.zig`). Weights that `--slide` writes into the shards start a new identity,
and a live weight change stops the server reading or writing learned states until it restarts. The probe runs a fixed
4,143-token prompt at startup, about a second. A later server with the same identity reads a learned state back and
resumes a fresh conversation from it: with the 9.2k-token system prompt above, a new server's first turn took 0.27 s
instead of 1.30 s, resuming 9,213 tokens from disk, and every reply equalled the cache-off reply. The two learned
states took 213 MB on disk.

## Routed experts past one row

Windows and shared rounds take the routed experts through `tf_experts_w` (`zig/kernels/metal/nemotron/experts.metal`):
a 16-group's four weight words as the outer loop, three member rows a pass, four simdgroups a threadgroup. Each lane
sums in the one-row kernel's order, so every width gives the one-row bits; `zig build tf-nemotron-experts` checks that
and times the shapes. On an M5 Ultra the 23 layers' up and down projections went from 2.35 to 2.27 ms at 4 rows, 6.68
to 6.48 at 16, 11.93 to 11.24 at 32 and 22.57 to 20.58 at 64 (equal at 2). Served with the cache off, alternated twice
against the previous kernel: one stream 503 to 513 tok/s on code and 348 to 351 on prose, 8 streams 947 to 985 and 713
to 731 tok/s in all, 32 streams 792 to 802 and 752 to 761, every reply equal to its solo and its plain run.

## Measurements

Use the [public benchmark command](README.md#measurements) with the server above.
Compare drafted/serial and resumed/fresh output on each backend and rank count, plus concurrent/solo
requests on MLX. Decode rate, cold/resumed first-token latency and peak memory are TBD [release-0.3.5].

On a 64 GB M5 Pro with TensorFold 0.3.5.1 and `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit@8bbcb5b6`
(#70; setup in the [Qwen3.8-27B recipe](qwen3.8-27b.md#a-64-gb-m5-pro-on-0351)), the fitted context was the full
262,144 tokens and the lifetime peak footprint 42.21 GiB, reached during load and warm-up. A 261,780-token prompt
prefilled in 311.5 s and resumed in 0.63 s with 261,774 tokens cached. Decode medians were 146.0, 123.3, 131.3 and
135.3 tok/s with MTP (code sampled, chat sampled, code greedy, chat greedy) and 107.8, 109.0, 109.5 and 109.0 with
`--no-drafts`. All 180 concurrent replies at 1, 2, 4 and 8 streams equaled their solo runs, and every solo run
equaled `"draft": false`. These are 0.3.5.1 results, not a later release's.

## Shared rounds on the Zig engine

The native server runs every live stream's window in one forward. That forward holds four rows a lane (`--parallel`),
64 at least and 128 at most, so up to `--parallel 16` nothing changes from the 64-row buffers the engine always
allocated, and at 32 or 64 lanes each drafting stream keeps rows for its drafts instead of the round splitting. Each
row past 64 costs one Mamba state slot, 2 MiB a Mamba layer, 47 MiB across Lightning's 23, so `--parallel 64` takes
about 2.9 GiB more than before and `--parallel 8` the same. The startup timing sweep times shared rounds up to that
width, so the planner prices them from measurements rather than a straight line past 32.

Measured on an M5 Ultra (256 GB, macOS 27.0.1) with `--parallel 64 --context 32768 --prompt-cache-gib 0`, 256
tokens a reply, greedy, two alternated rounds, `tools/bench_concurrent.py --alone --serial`:

| Sessions | Code, before | Code, after | Chat, before | Chat, after |
|---|---|---|---|---|
| 8 | 939-944 tok/s | 944-953 | 717-721 | 713-717 |
| 32 | 779-795 | 958-1,019 | 740-755 | 843 |
| 64 | 779-795 | 968-1,006 | 738-753 | 847-849 |

Every concurrent reply equaled its solo run and every solo run equaled `"draft": false` (832 replies checked a
binary). One stream decodes the same as before: 505 and 347 tok/s on the two decode prompts. A 64-row cap alone,
measured on the way, gave most of the 32-session gain and a quarter of the 64-session one.

## Stream memory on CUDA

The native CUDA engine keeps one sequence of its own at the full `--context` window, as before; its captured graphs
and the lone stream's fast path read it. Every other stream takes its key and value rows from one pool of 512-row
pages (`zig/src/core/kv_pool.zig`), which the engine fills from the room its own sequence and the weights leave:
each further stream's fixed part (Mamba states, window scratch, its page table: 64 MiB), the prompt cache's snapshot
slots (48 MiB each, made at load) and its copied rows come first, then pages, never more than every stream could hold
at once. A request reserves `ceil((prompt + max_tokens + 32) / 512)` pages when it is admitted: a 2,048-token prompt
with 4,096 reply tokens takes 13 pages (45.5 MiB) instead of a whole window. A request whose pages do not fit waits
until a stream ends. The attention kernels read the pages through a table at a fixed device address, so the graphs
keep their addresses. The startup line shows the pool. `TF_KV_PAGES=0` gives every stream a window again;
`TF_KV_PAGES=all` puts every stream on pages (for checks).

## A DFlash2 drafter on CUDA

A Nemotron checkpoint without an MTP head can draft with a DFlash2 model made for it. `--drafter` takes a folder, or a
repo id in the Hugging Face cache, whose `config.json` names `DFlash2DraftModel`:

```bash
tensorfold-native serve third-intelligence/edama-petit-0.1-31b-a3b-nvfp4 --parallel 8 \
    --drafter Bizuayeu/edama-petit-0.1-31b-a3b-DFlash2-BF16
```

- The target is a ModelOpt checkpoint with BF16 embeddings. The drafter borrows its embeddings and output head.
- Each stream keeps its own ring of the layers the drafter reads and its own draft caches. Each stream's block of
  drafts is built on its own, also when streams share a round.
- Drafts copied from the context stay on. A stream with a copy ahead asks for no block.
- The server times a block, an absorbed row and the verify windows while it starts, and a round asks for blocks only
  where a stream's drafts have landed often enough to pay. A stream alone asks while its last blocks saved more time
  than they took, and verifies the drafts whose own scores say they will pay; after blocks that did not, it rests and
  tries one again every 8 to 128 rounds. Tokens are those of `"draft": false`.
- The drafter loads in NVFP4 (`--drafter-bits 4`, the default): its fusion and layer projections are rounded as it loads,
  and its drafts read an NVFP4 copy of a BF16 output head. `--drafter-bits 0` keeps the drafter as stored. The target's
  own head and tokens are the same either way.
- These are refused by name: a drafter whose width, vocabulary or layer count is not the target's, a config field the
  server does not know, a checkpoint in another format or with an MTP head of its own, and `--segments`, `--mtp-drafts`
  or `--mtp-confidence` beside such a drafter.

Without `--drafter` nothing changes. Bolt keeps LiLiCorr.

## Native HIP on a Strix Halo iGPU

The native HIP build serves `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` (`d9d758fb`, MLX affine 4-bit
in groups of 64 with `mtp-4bit.safetensors`) on gfx1151 (AMD Ryzen AI MAX+ 395, Radeon 8060S, 128 GB unified
LPDDR5X-8000, 512 MiB carve-out + 115 GiB GTT). At `--context 131072 --parallel 4 --prompt-cache-gib 0`, it plans
17.34 GiB of model weights plus 1.15 GiB per stream (24.42 GiB GTT in use after load), runs 4-row verify windows with
up to 3 MTP drafts sized by measured costs, prefills prompts in 2,048-row chunks (`prefill_step=4096` default
clamped to the family's chunk width), and replays captured round graphs on lone-stream rounds. `--mtp-drafts` caps
the draft count at up to 3. `--mtp-confidence` and mixed-width oQ checkpoints are refused by name on main.

```bash
zig build native-hip -Dhip=true -Dhip-arch=gfx1151 -Dhipcc=/usr/bin/hipcc -Doptimize=ReleaseFast
TENSORFOLD_MEMORY_RESERVE_GIB=4 ./zig-out/native-hip/bin/tensorfold-native serve \
  ./NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit --context 131072 --parallel 4 --prompt-cache-gib 0
```

Measured on TensorFold `6c5cef894` (HIP 7.1, clang 21, Zig 0.17.0, power mode `performance`, fresh servers with the page
cache dropped before each run; `tools/bench_openai.py --tokens 256 --reps 3`,
`tools/bench_concurrent.py --levels 1,2,4 --reps 3 --alone --serial --temperatures 1.0,0 --prompts tools/bench_prompts.json`,
and `tools/bench_cache.py --require-cold --tokens 16 --repeats 1` over raw Nemotron-tokenized prompts; two full
servers plus one `--no-drafts` server):

| Workload | Metric | T=1.0 | T=0 | Notes |
|---|---|---|---|---|
| `bench_openai` code (drafts on) | median tok/s | 117.1 / 117.1 | 122.7 / 124.6 | 2.78 / 2.84 (`T=1.0`) and 2.84 / 2.56 (`T=0`) tokens/round |
| `bench_openai` chat (drafts on) | median tok/s | 92.4 / 91.8 | 99.0 / 98.5 | 1.68 (`T=1.0`) and 1.84 (`T=0`) tokens/round |
| `bench_openai` code / chat (`--no-drafts`) | median tok/s | 86.2 / 86.1 | 87.9 / 87.9 | 1.00 token/round (1.828 GB read/token, ~160.7 GB/s greedy) |
| `bench_concurrent` 1 / 2 / 4 streams | aggregate tok/s | 124.4 / 136.0-137.0 / 168.4-168.9 | 131.5-132.4 / 146.5 / 175.5-176.4 | 84/84 concurrent=alone; 48/48 alone=`"draft": false` |
| `bench_cache` 2,048 / 7,099 / 28,333 tokens | cold TTFT (s) | — | 0.731-0.732 / 2.672-2.676 / 13.130-13.205 | 2,797-2,800 / 2,653-2,657 / 2,146-2,158 tok/s (repeated cold) |

## Deep MTP drafts on HIP (opt-in)

On one HIP rank (`--tp 1`), Nemotron 3.5 Lightning keeps its four-row verify window and three MTP drafts by default so latency, GTT memory and shared-round throughput stay as before. Passing `--mtp-drafts N` from `4` to `15` widens each stream's verify window to `N + 1` rows (up to sixteen) for a lone decoding stream, while shared multi-stream rounds stay capped at three head drafts per stream and 32 rows in the round plan (or `4 * streams` above eight streams; above `--tp 1`, `--mtp-drafts` remains capped at `3` and `--mtp-drafts 16` is refused by name).

Measured on a Strix Halo (`gfx1151`, `TENSORFOLD_MEMORY_RESERVE_GIB=4 --context 131072 --parallel 4 --prompt-cache-gib 0`, greedy and sampled 256-token replies):

| Checkpoint | Prompt suite (`L=1` unless noted) | `d=3` (default) | `d=5` | `d=7` | `d=11` | `d=15` |
|---|---|---|---|---|---|---|
| `Lightning-30B-A3B-MLX-4bit` | Edit copy (`T=1.0 / T=0.0`, tok/s) | `149.0 / 149.6` | `165.5 / 164.8` | `184.3 / 179.4` | `212.6 / 207.8` | `229.1 / 214.0` |
| `Lightning-30B-A3B-MLX-4bit` | Edit copy `L=2` agg (`T=1.0 / T=0.0`) | `151.6 / 156.6` | `178.3 / 170.4` | `187.0 / 182.8` | `172.8 / 175.2` | `188.7 / 187.1` |
| `Lightning-30B-A3B-MLX-4bit` | General `bench_prompts` (`T=1.0 / T=0.0`) | `125.5 / 131.4` | `125.9 / 131.3` | `125.5 / 133.0` | `124.9 / 134.4` | `124.6 / 135.2` |
| `Lightning-30B-A3B-MLX-4bit` | `fibonacci-raw` / `gpu-chat` (`T=0.0`) | `122.6 / 98.8` | `125.3 / 94.5` | `132.0 / 94.5` | `135.2 / 94.5` | `136.6 / 94.5` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4e-HIP` | Edit copy (`T=1.0 / T=0.0`, tok/s) | `132.9 / 134.3` | `151.9 / 153.3` | `165.1 / 167.9` | `186.3 / 198.0` | `194.0 / 204.7` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4e-HIP` | Edit copy `L=2` agg (`T=1.0 / T=0.0`) | `144.0 / 145.1` | `163.2 / 170.5` | `179.0 / 178.4` | `163.0 / 163.5` | `175.3 / 184.0` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4e-HIP` | General `bench_prompts` (`T=1.0 / T=0.0`) | `104.8 / 124.1` | `110.7 / 125.0` | `110.5 / 123.8` | `110.0 / 122.6` | `109.6 / 120.9` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4e-HIP` | `fibonacci-raw` / `gpu-chat` (`T=0.0`) | `122.8 / 91.8` | `123.3 / 95.8` | `122.5 / 96.4` | `123.9 / 94.7` | `122.7 / 96.8` |

General prose and plain prompts are mixed or slightly slower at higher depth (`gpu-chat` at `T=0` drops from `98.8` to `94.5` tok/s on `Lightning-30B-A3B-MLX-4bit`, and `bench_prompts` at `T=0` drops from `124.1` to `120.9` tok/s on `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-oQ4e-HIP`), whereas copy-heavy edits gain `43–54%` at one stream (`229.1` vs `149.0` tok/s on `MLX-4bit`; `204.7` vs `134.3` on `oQ4e`) and `20–27%` at two. Idle GTT across four `--parallel 4` streams grows by `+2,243.3 MiB` from `--mtp-drafts 3` (`1.15 GiB` per stream) to `--mtp-drafts 15` (`1.70 GiB` per stream). Every checked reply kept identical tokens across depths `3..15`, solo runs, concurrent runs, and `"draft": false` baselines (`100%` across `84` OpenAI, `588` concurrent/alone, and `336` serial checks per checkpoint) as well as across `12` prompt-cache reuse runs (`42/42` reused rows at `--mtp-drafts 7, 11, 15` with `--prompt-cache-gib 8`).
