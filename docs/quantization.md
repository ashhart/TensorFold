# Quantized checkpoints

TensorFold reads the precision stored in a checkpoint, including its per-layer settings.
Serve a local or Hugging Face checkpoint through the usual CLI:

```bash
tensorfold info ./model-8bit
tensorfold serve ./model-8bit
```

The Qwen3.5/3.8 dense family's MLX affine conversion supports 2, 3, 4, 5, 6 and 8 bits, with group sizes 32, 64 and 128;
backend admission is narrower where the table below says so.
It keeps packed words, scales and biases at their stored precision, including mixed layer formats.
It does not convert a checkpoint during loading.
Choose an 8-bit checkpoint made from the original model when you want its 8-bit quality.

## Backend paths

The table, `--lane-kernels` and the CUDA path below describe the Python engine, frozen at 0.6.6 and available at the
[`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6). The native binary refuses `--lane-kernels`. Its
Qwen3.8-27B family reads the same affine formats, per module (`zig/src/families/qwen27/affine.zig`), and admits each
against the projection kernels the chip runs (`zig/src/families/qwen27/widths.zig`). Its Nemotron family reads them per
module on Metal (`zig/src/families/nemotron/config.zig`). Matrices at 4-bit in groups of 64 keep Nemotron's own
kernels. Every other width runs on the shared row kernels in decode, and in prompt chunks past 128 rows on
simd_qmm_bits' tiles (dense matrices in groups of 64) and Flash Next's width-general expert gathers (routed experts).
For Nemotron's MLX affine checkpoints, its CUDA and Intel GPU engines read 4-bit in groups of 64 only.

| Path | Formats |
| --- | --- |
| Qwen dense, M5 native lane kernels | Affine 2/3/4/5/6/8-bit, group 64; affine 4-bit also group 32 |
| Qwen dense, packed row kernels on Apple Silicon | Affine 2/3/4/5/6/8-bit, groups 32/64/128 |
| Qwen dense, CUDA | Affine 2/3/4/5/6/8-bit, group 64 |
| Nemotron | Existing affine 4-bit recipe; broader expert formats are not enabled here |
| Flash Next | Existing uniform affine 4-bit/group-32 recipe |
| GLM and EXL3 | Existing family recipes and separate EXL3 integration |

With `--lane-kernels auto`, M5 uses its native kernels when they support the checkpoint's formats and otherwise uses the packed row decoder.
M1 through M4 use the packed row decoder.
`--lane-kernels on` requires an M5-generation GPU and formats supported by its native kernels; an incompatible format is refused with guidance.
The language path retains BF16 activation requirements.
The new Metal affine projection reader accepts BF16, FP16 or FP32 affine scales and biases with matching metadata dtypes.

All paths still verify draft rows through the lane engine.
The existing specialized 4-bit routes remain available; the general readers make different formats executable without expanding the entire model into dense weights.
Their performance can differ substantially from the specialized routes.

## Mixed precision

The loader reads `quantization` before the legacy `quantization_config`, matching the current MLX loader.
A nonempty per-module mapping uses that mapping's own defaults, so `{"bits": 8}` means affine 8-bit with group 64 even when the global group is 128.
Boolean `true` inherits global settings; `false` and an empty mapping disable quantization for that module where the family supports its resulting unquantized projection.
Conflicting aliases and packed shapes that disagree with the declared bit width or group size are refused.

Fused stacks combine projections only when bit width, group size, input width and metadata dtypes agree.
Otherwise the model computes those projections separately with their declared formats.
In the Python 0.6.6 engine, CUDA tensor-parallel splits retain complete groups and packed-word boundaries, and memory
admission counts the actual packed precision.
Changing a checkpoint, precision or kernel implementation also changes the conditions under which cached states remain valid.

## Quantizing like MLX

`tensorfold` quantizes a dense tensor to MLX affine 4-bit (groups of 32, 64 or 128) with MLX's own scheme: float32 arithmetic, the bias at the larger-magnitude edge of a group, a signed scale that puts zero on the grid, round half away from zero, codes from the unrounded scale and bias with bf16 only for storage.
When the dense source and the conversion scheme match how a checkpoint was made, this reproduces its words, scales and biases exactly.
`zig build tf-merge-check` builds a check of that: `tf-merge-check --quantizer DENSE SHIPPED MODULE...` quantizes each named dense tensor and compares it with the shipped one, reporting the share of equal scales, biases, codes and whole groups.
A dense tensor of another shape, size or dtype than the shipped projection, and any non-finite value or stored scale, is refused naming the tensor.

## Merging a LoRA

`tensorfold merge MODEL ADAPTER OUT` merges a PEFT LoRA into either an unquantized dense (`bf16`, `f16`, or `f32`) checkpoint or an MLX affine 4-bit checkpoint without a Python toolchain or a GPU.
`MODEL` is the checkpoint and `ADAPTER` a PEFT folder; `OUT` must not exist or must be empty.
When `MODEL`'s `config.json` declares no quantization (and no sidecar `hf_quant_config.json` or `packed_quant_config.json` is present), each rank-2 dense linear weight named by the adapter is updated in place to `W + (alpha / r) * (B * A)` accumulated in FP64 and rounded once to the weight's stored dtype (`bf16`, `f16`, or `f32`), preserving exact bits wherever the delta is zero; non-MLX quantization configs (including nested `text_config`/`vision_config` quantization) and tensors with quantization scale/bias companions are refused.
When `MODEL` is an MLX affine 4-bit checkpoint, for each tensor the adapter names, `(alpha / r) * (B * A)` is added to the weights as `MODEL` decodes them, and each changed value takes the nearest code on its group's own grid: the shipped scales and biases stay, only codes move, and a value the adapter leaves unchanged keeps its code.
`tensorfold merge DENSE ADAPTER OUT --quantize SHIPPED` is the explicit opt-in to quantize fresh: the delta is added to the checkpoint's bf16 source `DENSE` and the result quantized at the shipped tensor's bits and group as above, scales and biases included.
It is kept because it carries far more of the adapter: on a rank-64 Qwen3-4B adapter at group 64, #710 measured a median 99.6% of the adapter landing with fresh quantization against 0.1% with the fold (pooled error 0.981 against 1.000), since a change smaller than half a step leaves a folded code where it was.
The product is accumulated in FP64 in order and scaled once, so a zero sum gives an exactly zero delta; a sum that is not exact in FP64 is not made exact.
Every other tensor, shard, index and `config.json` is copied byte for byte from the shipped checkpoint; with a zero adapter that is the whole checkpoint.
The merge is staged in a sibling folder and renamed to `OUT` only when everything has succeeded, so a failure before publication leaves no `OUT`; the rename replaces an empty `OUT` atomically and never a non-empty one.
A module is merged when an unquantized checkpoint holds its `.weight` as a rank-2 `bf16`, `f16` or `f32` tensor without `.scales`/`.biases`, or when an MLX affine checkpoint holds its `.weight`, `.scales` and `.biases` as rank-2 tensors in the 4-bit affine layout (and, with `--quantize`, `DENSE` holds a rank-2 `.weight` of the same shape), so attention, MLP and linear-attention projections all qualify; the checkpoint decides, not a list of names.
A module may be named in either checkpoint's namespace: the exact name and legacy `model.language_model.` / `language_model.model.` pair are tried first, falling back to `language_model.` aliases when none resolves; a module that resolves to no name (or, with `--quantize`, no pair of names across both folders), or to more than one, is refused naming each one tried.
It refuses, naming the tensor and the reason, anything else: modules not quantized in an MLX affine checkpoint (norms, embeddings), non-rank-2 tensors (1D norms, stacked or rank-3 expert tensors), fused projections, other bit widths, non-MLX quantization configs, groups other than 32, 64 and 128, DoRA and rsLoRA, shard names that leave the folder, subdirectories, dangling symlinks and special files among its inputs, shards whose tensor ranges overlap, non-finite weights, factors, overflowed outputs or stored scales, duplicate PEFT keys, two adapter modules that resolve to one projection, and shape mismatches; each before anything is written.
`tf-merge-check MODEL ADAPTER OUT` holds a dense merge or an MLX fold to these gates:
- the exact file set and lengths of `MODEL`, and every byte outside the touched weights, identical (scales and biases included for an MLX fold);
- every written weight or group equal, byte for byte, to the merge recomputed from `MODEL` and `ADAPTER`;
- for a dense merge, every changed weight within half a ULP of its FP64 target (and every zero-delta weight bit-identical); for an MLX fold, every code within half a step of its target on its group's grid, or at the end of the grid its target lies past: a check by distance, apart from the merge's rounding;
- for an adapter with no effect, byte identity.

`tf-merge-check DENSE ADAPTER OUT SHIPPED` holds a fresh quantization to these gates:
- the exact file set and lengths of `SHIPPED`, and every byte outside the touched tensors, identical;
- every written group equal, byte for byte, to a recomputation from `DENSE` and `ADAPTER`, with the number of groups compared reported;
- aggregate RMS error against an FP64 reference at most twice the shipped quantization's: a sanity net for a gross fault such as a wrong scale or a sign error, not a quality gate, since a delta that widens the groups' ranges legitimately coarsens the grid by a few percent (the ratios, including the worst-column one, are printed);
- for an adapter with no effect (alpha 0, or an all-zero factor, negative zero included), byte identity and ratios of exactly 1.

Each recomputation shares its merge's arithmetic, so it checks that what was written is what the code computed; the independent evidence is the fold's distance check, the pinned vectors and the byte identity of the quantizer with shipped tensors.

## Scope and qualification

In the Python 0.6.6 engine, these additions cover MLX affine safetensors checkpoints for the dense Qwen family. The
native engine's per-module readers are named under Backend paths above; for Nemotron, TensorFold's oQ4, oQ6 and oQ8 are
the measured checkpoints.
GGUF, AWQ, GPTQ, NVFP, MXFP and arbitrary 8-bit MoE expert formats require their own readers and kernels.
Unsupported formats remain explicit errors.

The new paths are experimental until their hardware qualification is complete.
Each backend must pass packed-value checks, one-row versus batched output equality, full-model drafted versus serial equality, prefix resume, concurrent-stream equality and memory admission before a release claim.
In the Python 0.6.6 engine, the Metal kernel has a dedicated hardware test in
[`tests/test_affine_rows_metal.py`](https://github.com/ashhart/TensorFold/blob/v0.6.6/tests/test_affine_rows_metal.py);
model and GPU tests must run under the machine's existing resource controls.
No speed or quality improvement is implied by a higher bit width.

## NVIDIA's NVFP4 checkpoints on CUDA

NVIDIA's ModelOpt NVFP4 checkpoints are made for NVIDIA's own math: NVFP4 activations into the NVFP4 layers and FP8
activations into the FP8 layers, quantized with the input scales stored beside the weights. On CUDA, `--precision`
chooses the math the native engine runs:

- `checkpoint`: that math. Each FP8 layer's input rows become e4m3 at the layer's stored input scale. Each NVFP4
  expert's input rows become NVFP4: an e4m3 scale for every 16 values, from their largest magnitude under the stored
  input scale, and e2m1 values rounded to nearest. Blackwell's FP8 and block-scaled FP4 tensor cores multiply them with
  fp32 sums, and the outputs are bf16. It needs compute capability 12.x (RTX 50, RTX PRO 6000 Blackwell, GB10).
- `full`: bf16 activations into every layer, with the weights as stored (W4A16 and W8A16).

Nemotron 3.5 Super VL runs `checkpoint` by default on Blackwell. Nemotron 3.5 Lightning's NVFP4 checkpoint runs `full`
and refuses `checkpoint` for now. Nemotron 3.5 Decision's ModelOpt NVFP4/FP8 checkpoint runs `checkpoint` by default
and refuses `--precision full` (its BF16 checkpoint refuses `--precision`). Both modes keep the KV cache in bf16, and
the layers the checkpoint stores in bf16 stay bf16. A folder with [TFQ v6 shards](recipes/nemotron-3.5.md) beside its
safetensors refuses `--precision`: those matrices read 8-bit rows of their own, which neither mode names.

Each mode is exact on its own terms: drafted replies equal `"draft": false`, resumed requests equal fresh ones,
concurrent streams equal their solo runs, and two GPUs give one GPU's tokens. The two modes give different tokens from
each other. On Super VL on a GB10, `checkpoint` teacher-forced on `full`'s greedy replies to three prompts (768 tokens)
gave a mean KL(full || checkpoint) of 0.0077 nats a token (0.0036, 0.0137 and 0.0057 by prompt), the same top token
at 756 of the 768 positions (98.4%), and a mean negative log-likelihood of the fed tokens 0.0058 higher (0.0692
against 0.0749). `tensorfold kl MODEL --tokens IDS --dump FILE --precision full` writes one precision's logits rows
and `--against FILE --precision checkpoint` runs the other on the same tokens. On the same GB10, `checkpoint` read a
cold 8,192-token prompt in 4.41 s against `full`'s 7.96 s (1.81x; 1.82x at 2,048 tokens), and decoded a token in
52.3 ms against 50.1 ms without drafts: decode reads the same weight bytes either way, and `checkpoint` adds the
rows' quantization.

## NVIDIA's NVFP4 checkpoints on HIP

The HIP engine reads the same ModelOpt NVFP4 tensors as stored, without widening a weight: `weight` is U8 e2m1 codes
(even inputs in the low nibble of a byte), `weight_scale` an E4M3 scale every 16 inputs, and `weight_scale_2` the
projection's one global scale. One product kernel computes a projection for every row count, decoding a nibble to its
e2m1 level in BF16 with a table lookup and folding a group's 16 inputs in f32 before its scale, as the format's
reference does; this path serves BF16 activations only, since the engine refuses an FP16 build for a ModelOpt
checkpoint. The product is W4A16: four bits of codes and one of scale a weight come to five bits, about 31% of a BF16
weight's bytes, and a decode reads about a third of the traffic.

The device keeps the checkpoint's own layout, as the MLX affine format does, so an upload is a copy. The only
transform is at read: an E4M3 group scale widens to BF16, exactly (three mantissa bits fit seven), which is the 16-bit
table the kernel reads. Plain single-matrix upload (`nvfp4.upload`) refuses a stack of experts because ModelOpt writes
one global scale per projection; routed MoE experts instead pack per-expert stacks through `nvfp4.uploadStack` with an
explicit per-expert global scale array (single or split gate/up) and run W4A16 on BF16 activations (ModelOpt
`input_scale` tensors are intentionally ignored, so outputs match the format's f64 reference on BF16 activations rather
than W4A4 FP4 GEMMs).

An FP8 layer is stored the same way, its E4M3 codes one a byte and one f32 scale a projection. A sibling kernel decodes
each code to the exact f32 it names, sums all of K in f32 and multiplies the scale once, so the layer is exact and
row-invariant, and it does not go through rocBLAS.

One kernel serves a prompt's rows and a round's, so a row's bits depend on its own inputs alone and not on how many
rows its round carries. A product of the kernel stays inside the bound a chain of k fmaf and one a group allows of the
format's f64 reference, and a row computed alone equals the same row in a round of seventeen, bit for bit, with K past
a chunk. The CUDA engine serves these checkpoints too; a backend that does not read the format refuses it by name
rather than reading the codes as something else.

## GLM-5.4's FITQ 2.0 on CUDA

The CUDA engine serves GLM-5.4 (`glm_loop`) from a FITQ 2.0 folder, on three ranks or on one that holds all three shares.
It reads routed experts in `fq2`, `fq2p5` or `fq4`, and the other packed tensors in `fq4`, `fq6` or `plain8`. Rotations
are in blocks of 128, and `plain8` is rotated on its input side alone. Every tensor the folder does not pack is read as
BF16. Activations stay in floating point. All experts of a layer need one width for gate and up, and one for down. A
routed expert in another code is refused by its name before any layer loads, in the layers that are to load. Any other
tensor in another code, or another rotation, is refused when its layer loads.

- Images and video: `--vision` is refused.
- Several streams: each takes its own pass, and rounds shared between them are refused.
- Drafts: the model's own MTP layer, or DFlash2 with `--drafter`, on three ranks. One rank holding all three shares
  refuses `--drafter`, and so does a model cut short by `TF_GLM_LAYERS`.

## GLM-5.4's TFQ v6 on CUDA

The same engine, within the same limits, serves GLM-5.4 from a folder with one of its releases' `config.json` (BF16 or
MXFP8), that release's tensors without the routed experts, and the routed experts as TFQ v6 files: `moe_L03.tffp6` to
`moe_L77.tffp6`, and `moe_L78.tffp6` for the MTP layer. Activations stay in floating point: the experts take BF16 inputs
whether or not their files are marked A8. Beside the MXFP8 release, an input turned by its matrix's signs and Hadamard
blocks is rounded once to FP16 for the tensor cores, as EXL3's is, and the sums are FP32. Beside the BF16 release it
stays FP32, which reads a prompt more slowly. `o_proj_L*.tffp6` files, which take their inputs in 8 bits, are not
read: `o_proj` comes from a `proj_L*.tffp6` file, or from the release's own tensors, which the folder keeps.

`proj_L00.tffp6` to `proj_L78.tffp6` may hold some of their layer's own matrices as TFQ v6 at 6 bits, under the
checkpoint's names: `q_a`, `kv_a`, `q_b` and `o_proj`, the indexer's `wq_b`, the shared expert's three, and the dense
MLP's in layers 0 to 2. They take BF16 inputs as the experts do, also from a file marked A8. A matrix that a layer's
file does not hold comes from the release's tensors, which the folder keeps, and one that it holds has the rows and
columns of the release's. `q_a` with `kv_a`, a gate with its up, a dense MLP's three and the two halves of `kv_b` come
from the file together or not at all: with a part of them the layer is refused. So is a file that holds any other
name, or another layer's. The indexer's `wk` is always the release's. Only GLM-5.4 beside its MXFP8 release reads these
files: any other folder of TFQ v6 experts that holds one is refused.

`kv_b` lies in such a file as two matrices, so that every head begins a 128x128 block. `kv_b_proj.keys` is 512 rows by
256 columns a head: that head's 192 key rows, transposed, and 64 zeros. `kv_b_proj.values` is 256 rows a head by 512
columns. Each head then multiplies its own columns by its own blocks.

- A release's own routed experts are not read: without layer 3's file it is refused before any layer loads, unless
  `TF_GLM_LAYERS` stops before layer 3.
- A later body layer without its file is refused by that layer's name.
- Without layer 78's file, the MTP layer's experts must be in the safetensors: NVFP4, or BF16, which the load turns into
  NVFP4. `--no-drafts` leaves that layer unread.

## GLM-5.3-Flash's float32 tensors on CUDA

The GLM CUDA loader keeps float32 where its kernels read float32: the hyper-connections' bases and scales, KDA's short
convolutions, `A_log` and `dt_bias`, the router's correction bias, and the hidden-size norm weights that
`nvidia/GLM-5.3-Flash-FP4-Local` stores in float32 (`post_attention_layernorm` of layers 0-44 and the final norm, which
bf16 does not hold). Any other float32 tensor it uploads as bf16 loads only when bf16 holds every value, and a value bf16
would round is refused with the tensor's name. 1.1.1 rounded such a value to the nearest bf16 instead, so a checkpoint
whose other float32 tensors hold values bf16 does not now stops at load where it loaded rounded before. The rule
refuses none of the NVFP4 and FP4-Local checkpoints' float32 tensors, and the EXL3/TR3 checkpoint's float32 tensors are
all of the kinds kept float32. A stored MXFP8 tensor widened to bf16 (`kv_b` of FP4-Local's MTP layer, and `lm_head`
for the draft head's quantizer) follows the same rule.

## csf0_v1: NVFP4 at block 32 with a row base and 4-bit offsets

A MIXED_PRECISION checkpoint may store a module's NVFP4 weights with an e4m3 scale every 32 inputs, written as one base
a row and a 4-bit offset a group. Its `quantized_layers` entry is `{"quant_algo": "NVFP4", "group_size": 32,
"weight_scale_encoding": "csf0_v1"}`, without `weight_block_size`. For a weight of n outputs from k inputs, k a
multiple of 64, the module holds:

- `weight`: u8 `[n, k/2]`, the e2m1 codes, input 2i in the low nibble of byte i.
- `weight_scale.csf0_bases`: u8 `[n]`, each row's base as an e4m3 bit pattern.
- `weight_scale.csf0_codes`: u8 `[n, k/64]`, the offsets: group g (inputs 32g to 32g + 31) in byte g/2 of its row, an
  even group in the low nibble.
- `weight_scale_2` (one f32) and `input_scale`, as ModelOpt's NVFP4 stores them, and no `weight_scale`.

Group g's scale is the e4m3 value of the byte `base + offset`, the sum taken on the bit patterns, and a weight is
`e2m1(code) × e4m3(base + offset) × weight_scale_2`. A row is valid while its base plus its largest offset is at most
0x7E, e4m3's largest finite (448): past it a scale would be NaN or negative, and the loader refuses the row by name.
GLM-5.3-Flash's CUDA engine reads csf0_v1 for its routed experts (`mlp.experts.N.gate_proj`, `up_proj` and
`down_proj`), every expert of a layer in that form, and loads its block 32 kernels only for such a checkpoint
(`Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4` is one).

## NVFP4_NZ5: csf0_v1 with code 0b1000 read as +5

E2M1 spends two of its sixteen codes on zero: 0b1000 is -0. An entry of `{"quant_algo": "NVFP4_NZ5", "group_size": 32,
"weight_scale_encoding": "csf0_v1", "code_map": "e2m1_nz5"}` holds csf0_v1's tensors in the same layout and reads
0b1000 as +5, so a weight is `v(code) × e4m3(base + offset) × weight_scale_2`, where v is e2m1 for the other fifteen
codes and 5 for 0b1000; zero is written 0b0000. The values stay within ±6, and 5 has three significant bits, so its
products with e4m3 scales stay exact in bf16. `code_map` may be left out; beside any other recipe it is refused by
module, so a code map is never read as E2M1's. GLM-5.3-Flash's CUDA engine loads its block 32 kernels' NVFP4_NZ5
entries (`tf_nvfp4_nz5_*`) for such a checkpoint (`Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4-NZ5` is one), and refuses one
that declares both NVFP4_NZ5 and NVFP4 csf0_v1.

## Native safetensors metadata

The shared Zig safetensors index retains up to five dimensions, including temporal patch convolutions
such as BF16 `[1024, 3, 2, 14, 14]`. It still rejects ranks above five, invalid dimensions,
overflowing byte counts, and offsets that disagree with tensor size or exceed the data region.
Namespace selection remains available to text loaders that do not interpret a vision tower's layouts.
Reading this metadata does not qualify a vision encoder, checkpoint or device.

## TFQ conversion (`tensorfold tfq3`)

`tensorfold tfq3 MODEL` converts a local or Hugging Face Safetensors checkpoint into a cross-platform TFQ (3-, 4-, or
5-bit 2D-FWHT vector quantization) directory that loads unmodified on both Apple Silicon Metal and NVIDIA CUDA.

- `MODEL` may be a local checkpoint folder or a Hugging Face repo id (`owner/name[@revision]`); when a repo id is not
  yet in the local Hugging Face cache, conversion pulls it with the ordinary authentication and integrity checks,
  admitting model types without an inference family. `--no-pull` prevents downloads.
- Known families (`qwen3_5`, `qwen4_exp`, `glm5_next`) dispatch to their dedicated GPU converters when `tfq3`
  (`https://github.com/ashhart/TFQ`) is installed; any other Safetensors architecture, or invocations passing
  `--bits 3|4|5`, `--target-gib GB`, `--fit auto|GB`, `--quantize-vision`, `--quantize-drafter`, or `--quantize-embed`,
  routes to the external model-agnostic converter with mixed-bit budget allocation.
- When the external `tfq3` GPU binary is not installed (or `--native` is passed), conversion is refused because
  the experimental native dense layout has no production loader. The direct Zig encoder
  API rejects quantized tensors whose rows or columns are not multiples of 128; it does not zero-pad them.
  `tensorfold tfq3 inspect DIR` still validates `pw_v3_tables.bin` and every 16 KiB–aligned `.tffpw` shard natively.
