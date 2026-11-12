# Qwen3.8-27B

For opt-in phase timings from native entry to the first completed reply, see the [startup receipt](startup-receipt.md).

The native engine serves `TensorFold/Qwen3.8-27B-MLX-4bit` on Metal, qualified on M5 Max and M3 Ultra, from
`zig/src/families/qwen27/`. It drafts with DFlash2 (`zig/src/families/dflash/`) when `--drafter` names
the drafter, or by itself when the cache holds `z-lab/Qwen3.8-27B-DFlash2`; `--drafter none` serves without it.
The model's MTP head drafts with `--mtp-drafts` on M1 to M4 (below); without a drafter or the MTP head it decodes
plain.
On CUDA the native engine serves the MLX affine checkpoints (2, 3,
4, 5, 6 and 8 bits in groups of 64) from `zig/src/families/qwen3_5/cuda_*.zig`, with DFlash2 drafts and
`--kv-cache fp8`. It also reads ModelOpt NVFP4 and FP8 exports, and turboderp's EXL3 packs (`mul1` codebook) with
DFlash2 drafts through the shared EXL3 module, on one GPU.

For EXL3 and ModelOpt or compressed-tensors NVFP4 checkpoints (including Unsloth exports),
the default `auto` policy keeps the BF16 input embedding on the GPU when the one-stream estimate of weight, scratch,
ModelOpt workspace, and selected DFlash2 or MTP drafter memory fits, and maps it to pinned host RAM when estimated
device room is short. This is a residency heuristic, not a guarantee that the full startup, optional features, or
concurrent streams will fit. `device` forces GPU residency; `host` forces mapped host residency on a discrete GPU,
useful when maximizing context or parallel streams. Explicit `host` requires pinned system RAM and is unavailable on
integrated GPUs. Explicitly setting any residency mode is rejected for other checkpoint formats.

The Metal dense loader reads aligned hidden, intermediate, layer and head counts from `config.json`.
It retains the existing attention/DeltaNet head layouts and layer schedule. The untied 9B geometry
(4096 hidden, 12288 intermediate, 32 layers) uses the same runtime-shaped projections; full checkpoint
reference, draft, resume, concurrency and performance qualification remains pending. The pinned 2B
continues to open its separate engine. Host header checks do not qualify another checkpoint.

```bash
tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit
tensorfold pull z-lab/Qwen3.8-27B-DFlash2
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --drafter z-lab/Qwen3.8-27B-DFlash2 --name bench
```

With thinking on, serve with `--thinking-budget 4096`; a client can set its own positive `thinking_budget` per request
([API](../api.md#request-fields)). Measured on GPQA Diamond (198 questions) with TensorFold 1.2.7,
`TensorFold/Qwen3.8-27B-MLX-4bit` and the DFlash2 drafter on one GB10, the model card's thinking sampling, a
16,384-token reply limit and one attempt per question and setting: without a budget 78 of 198 replies were cut at the
limit and with 4096 none were; the correct share went from 58.1% to 82.8%, and the 198 questions finished 3.2 times
sooner (60 against 194 minutes at 8 parallel requests). Budgets from 4096 to 8192 measured the same within noise, and
2048 was too tight. The table, the method and the per-question files are in
[#3323](https://github.com/ashhart/TensorFold/issues/3323).

`--thinking-reserve` ([API](../api.md#reasoning)) keeps a client's `max_tokens` for the answer; it was not tested.

A lone Metal DFlash2 stream can verify 16, 32 or 64 rows (`TF_QWEN27_WINDOW`), on tensor units and earlier chips.
Both device classes retain the 16-row default. Startup prices every row count through
the selected width, in a width-tagged cache.
Tensor-unit servers with several slots also measure wider unfused row shapes, through 64 rows when the context fits.
Shared allocation uses those prices beyond the lone window; the lone window retains its own measured prices.
Shared DFlash2 proposals use the allocator's grants before their batched pass, on both projection paths.
Lone, cost-pruned trees keep their learned landing counts; shared requests and their tails use the node log-probability prior.
Wide tensor-unit windows enable context copies by default; earlier chips keep copies opt-in.
A lone lane request may propose up to 15/31/63 tree nodes at 16/32/64 rows, including the drafter's next-most-likely siblings at each depth. It chooses a parent-closed prefix
by expected accepted tokens per measured millisecond in the common lane allocator, using its calibrated landing rates.
The proposal keeps every candidate available until that decision. Copies compete for the same verification window;
`TF_QWEN27_COPIES=0` disables them. The narrow tensor-unit default keeps copies off.
The masked drafter block is unchanged. At the tensor-unit 16-row default, an eligible lone greedy request
uses the long-copy driver; every copy is target-verified and arrivals yield back to the shared lane loop.
Sampled requests, shared rounds, wider windows and earlier chips retain the lane loop.
`TF_QWEN27_LANES=1` keeps every request on lanes; `0` requests the lone greedy driver on either device class.
The lane copy switches do not size the lone driver's tail; its existing cap is `TF_Q27_COPY_ROWS` (default 48).
Startup names the selected lone loop and width beside the lane window and copy policy.
`tf-qwen27-bench --model DIR --widths costs` measures rows 1 through 64, with GPU and wall time including keep.
The wall price excludes the diagnostic's host logit hash and scan.

A greedy single-window lane pass gathers its matching taps with its target picks
in the final verify command buffer. The lane core still chooses
its authoritative keep. A matching prefix publishes its cache keep behind the next drafter frame; other paths
keep synchronously. Target-state users drain outstanding keeps before verification, prefill, release or reset.
The completed shared logit row is restored by an exact host word copy on that prefetched path.
The cache keep is encoded while the target verify runs, using its existing plans. It remains uncommitted until
the lane core supplies the authoritative path. Failure or a changed path drops the unused prepared buffer.
Selector scratch is bounded on the stack; only the three owned result arrays allocate. A full tree that loses
weak nodes during common pricing can offer context copies into the freed rows and price them once more.
Drafter scratch reserves 64 KiB chunks, so small context growth reuses its existing buffers.
On a single-slot server, a lone greedy lane starts its next draft at the following host step. Its target keep
can finish while the host publishes the current reply chunk, as in the serial loop. The saved request owns
its row indices and following tokens, and release or handoff cancels it. Shared, sampled and structured
requests retain their existing scheduling.

`TF_Q27_PASS_PROFILE=1` records host phases, GPU spans, command-buffer waits and commits, and forwarding-allocator
calls on the serving thread. The `q27_offer` and `q27_keep` lines show verified tree and copy rows and the kept path.
It preserves command boundaries. Leave it unset for throughput measurements.

The legacy lone shortcut handles greedy requests; sampled requests use the shared lane loop.
For bounded top-k requests, the BF16 host draw validates and selects candidates in one scan, using owned stack
scratch. The same FP64 keyed sampler applies temperature, top-p and min-p to the same ordered candidates.
Larger or unbounded cuts keep the general draw. Sampling time has its own pass-profile phase.

On Metal, M5 prompt passes request 2,048 rows when no other request is decoding. The dense 27B and 9B default
frame follows the attention geometry at model load and serving. The qualified shared-prefix path keeps the
512-row default before M5; `TF_QWEN27_SHARED_PREFIX=0` on those chips uses a 128-row frame for its 128-row passes.
M1-M4 solo prompt chains take that frame's rows when the prompt attention kernels build, otherwise they keep
128-row passes. Decoded spans, trees and verifies keep their 128-row limit before M5; a live decoder caps the
next prompt chunk at 128 rows before M5, or 512 with tensor units.
Valid `TF_PROMPT_ROWS` values and a caller's explicit row count remain unchanged, as do M5 and routed defaults.
Less unused scratch on the unshared path may let a tight startup fit or admit more streams.
The larger frame must fit the configured context and all streams beside loaded weights and the 8 GiB
margin, otherwise M5 keeps 512 rows. Startup reserves the actual prompt scratch sizes as well as stream caches.
Wide prompt frames keep separate 512-row activation scratch for small rounds, so decoding binds the small buffers.
Admission counts both banks.
`TF_QWEN27_WORKING_SET_BYTES` can lower the device working-set budget for admission checks. `TF_PROMPT_ROWS` selects another multiple of 16 from 128 to 2,048 for native serving.
Any other explicit value is refused at startup with its name, supplied text and accepted range; unset keeps the device default.
The internal model test interface can still use 16-row frames, which native shared serving does not admit.

Measured on an M5 Ultra (macOS 27) through the served API against mlx-lm 0.32.0 on the same checkpoint, raw prompts
from this repository's docs, 100 greedy tokens, prefill from the time to the first token:

| Prompt | Native prefill tok/s | mlx-lm prefill | Native decode tok/s | mlx-lm decode | Native with DFlash2 |
|---|---|---|---|---|---|
| 2k | 1325 | 1216 | 51.6 | 54.7 | 162-226 |
| 8k | 1269 | 1860 | 49.4 | 52.8 | 102 |
| 32k | 1171 | 1699 | 46.2 | 46.5 | 120 |

A plain one-row round is 19.5 ms on the M5 Ultra (`tf-qwen27-bench`, `QWEN27_ADVANCE`): its 321 projections read
14.1 GB in 16.2 ms, each shape at the K split it streams fastest at over every layer's matrix (`QWEN27_DISTINCT`;
a matrix called again sits in the system cache and misleads), and an undrafted one-row window is kept by its own
verify, as a prompt's rows are, rather than by a keep command buffer the host waited on (1.1 ms a token). Decode
attention scores each row's keys in 128-key chunks while the row's position is below 8,192 and 512-key chunks
from it (`attention_plan.chunkFor`, the chunk a row's node carries): at a 2k context a row's four key heads
were eight threadgroups of 512 keys on an 80-core GPU, 96 µs a layer. A row's chunks follow its own position, so
it merges the same partials as its one-row step in a chain, a tree, a window across 8,192 or beside other streams,
and drafted rows stay byte-equal to plain ones. A one-row round's
DeltaNet step is three dispatches a layer rather than five: `tf_delta_gdn_pre_step` writes each slot's next conv
window into its history as it reads it, so the commit and publication kernels go, and spreads a 128-wide head over
four simdgroups (each lane's squares still summed in order); 1.19 ms a token where 1.75 (`QWEN27_STEPCHECK` checks
the state, history and logits bytes against the general path).

## MTP drafts on M1 to M4

`--mtp-drafts N` drafts up to N tokens a round (at most 15) with Qwen3.8-27B's MTP head, through the lane core's
drafter as on CUDA, so every stream of a shared round drafts. `--mtp-confidence F` (0 to 1) stops a chain where its
cumulative chance falls below F, and needs `--mtp-drafts`. The head is read from `mtp-4bit.safetensors` beside the
checkpoint (MLX affine 4-bit, groups of 64, norms stored as 1 + w); no head file is published yet, so it is built
from the release's `mtp.*` weights and placed there by hand. The flags are off by default, refused with `--drafter`,
with `TF_QWEN27_METAL_KV_PAGES=1` and on an M5, and replies are byte-equal to `"draft": false`.

```bash
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --mtp-drafts 3 --name bench
```

## GGUF host adapter

`families/qwen27/gguf.zig` prepares the dense family's GGUF metadata and tensor identities on the host (#1920).
It accepts the observed qwen35 architecture, refuses the unproven qwen3 alias, uses core's typed views
and checks the fixed DeltaNet/attention geometry and layer schedule. Unknown computation keys, conflicting
patterns, missing tensors, wrong shapes and unsupported quantization are refused by key or tensor identity.

The observed ggml-org revision a316ea527fde32c12487be7574e2db5ac2ad2a7e has 40 metadata keys and 851 tensors.
Core's reader checks both Q4_K_M and Q8_0 header/index lists against the plan, with no missing names or shapes.
The testdata directory pins the extracted keys, tensor names/shapes and corresponding native Config input.
Host tests use those data files and need no checkpoint. Large tokenizer arrays record type/count only.

`Adapter.open` borrows the GGUF byte image and owns its index, destination names and compact affine arrays until
`deinit`. FP32 coefficient tables and group-16/32 layouts remain intact. Dense F32/F16/BF16 tensors borrow their
original bytes. GGUF matrices reverse dimension labels only; the convolution is reshaped without a transpose.
The host fixture checks every repacked value against independent source decoding for all ten core formats.
Core's documented signed-zero cancellation exception still applies; this does not extend its exactness claim.

Destination names are identities for future native loading, not ready-to-serve tensors. The `ssm_a` entry has an
explicit negative-exponential-decay role: its bytes are not relabelled as a usable logarithmic `A_log`. GDN head
ordering still needs checkpoint qualification. No coefficient is narrowed or group merged.

The final, input, post-attention, gated-linear, Q and K norm tensors carry the explicit `rms_gain` role.
Sixteen values per class from both GGUF variants match the supplied MLX BF16 gains after rounding to BF16.
Both checkpoints therefore store effective multiplicative gains here: the adapter neither adds nor subtracts one.
It preserves the GGUF F32 values, including the bits beyond the MLX BF16 representation. The paired sample fixture
checks all 96 values and the borrowed byte identities; this comparison does not qualify the remaining weights.
Existing Metal paths still need FP32 metadata and group-16 qualification, tokenizer/chat-template integration,
prepared-cache integration and real-model token/performance gates. GGUF model arguments receive a coming-later
refusal; the adapter does not enable end-to-end GGUF inference.

```sh
zig build test-qwen27-gguf-host test-gguf-host -j1 --summary all
```

## MLX

M5 tensor-unit GPUs run the lane decoder with draft trees. M1 through M4 use `row_forward` and the
packed row decoder with windows of up to 16 rows by default. Its existing 4-bit formats use `simd_qmm`,
and other supported affine formats use the general packed kernel. Both paths use the same arithmetic for serial
and drafted calls. Load-time checks determine usable window widths and shared-forward support.

The engine can share a round across requests while keeping each stream's attention, recurrent state and
sampling independent. DeltaNet commits replay the accepted path; attention commits retain only its keys.
Prompt chunks start at detected assistant-message boundaries and the second message when these are at
least 256 tokens beyond the previous chunk start, or after 2,048 tokens if no earlier boundary qualifies.
Prefix reuse resumes only at these chunk starts, so a follow-up can reuse the state before its previous
reply. The plan comes from rendered tokens; a template without detected markers uses 2,048-token chunks.

On the native pre-M5 lane loop, `TF_QWEN27_WINDOW=32` or `64` requests an experimental wider window and
`TF_QWEN27_COPIES=1` enables lane context copies. Defaults remain 16 and copies off until served qualification.
`TF_QWEN27_LANES=0` selects the legacy lone serial loop; its 16-row width and copy policy remain independent of
those lane switches. Startup logs the effective lone loop and width beside the configured lane window and copies.
The lane switch accepts only 0 or 1; the copy switch accepts only 0 or 1. Invalid settings name their variable.

### Two Macs over Thunderbolt

Speed-up mode splits one Qwen3.8-27B reply across two Macs over a Thunderbolt 5 cable: both Macs hold the same
`TensorFold/Qwen3.8-27B-MLX-4bit` checkpoint, each serves it from its own directory with its own settings file, and
rank 1 starts before rank 0.
Speed-up mode is opt-in: a one-Mac serve passes no `--speed-up` and keeps its defaults, and both ranks of a pair pass
their settings file.
[Speed-up mode](../speed-up-mode.md) builds the server, sets up MCDMA and writes the two settings files; this
subsection covers what the 27B pair serves and what it leaves out.
Send requests to rank 0 only; rank 1 holds the other half of the split weights and replays rank 0's rounds.
Rank 1's `/health` answers as rank 0's does, and a request sent to it is refused with
`speed-up mode: this Mac runs rank 0's requests; send requests to rank 0`.

```bash
# rank 1, on the second Mac: start it first
zig-out/native/bin/tensorfold-native serve ~/models/qwen3.8-27b \
  --speed-up rank1.json --port 4101 --parallel 1 --context 32768 --no-update-check
# rank 0, on the first Mac: start it within five minutes of rank 1
zig-out/native/bin/tensorfold-native serve ~/models/qwen3.8-27b \
  --speed-up rank0.json --port 4100 --parallel 1 --context 32768 --no-update-check
```

`--parallel 1` is required: a pair serves one greedy stream, the default `auto` asks for up to eight, and any other
count stops with `--speed-up serves one greedy stream: pass --parallel 1`.
`--context` defaults to 32768 for this model, and `--no-update-check` is the compatibility switch it is on one Mac,
so beyond `--parallel` and the settings file each command is what that Mac runs on its own.

A pair is slower than one Mac at plain decode. On the contributor's two Macs, plain greedy decode ran at 4.58 tokens
a second on the pair against 14.41 on one of the same Macs alone, 3.15 times slower: every token waits on 65
exchanges over the link. With `--drafter` the contributor measured the drafted pair at about 3.5 times the plain pair;
it has not been measured against one Mac that drafts too.

Before either rank serves, the two Macs exchange what their bits come from: the engine build, the GPU family, the
checkpoint, the weight format and the command protocol. When any of these differ, both ranks refuse to start and say
which one, since such a pair would serve tokens that match neither Mac alone. A rank that cannot read its GPU
generation or its checkpoint's identity refuses to start as well, rather than pass that check on a fact it never read.

The link is trusted: rank 1 replays whatever commands rank 0 sends, and neither rank checks who is at the other end.
Run a pair only over a dedicated cable between two Macs you control. Rank 0's API is the ordinary server's, on
127.0.0.1 by default; listening on another address with `--host` is your choice, as it is on one Mac.

Each rank runs every layer. Attention, linear attention, embeddings and norms stay whole on both Macs, as on one, so a
token id means the same thing on both ranks. The MLP's gate and up projections split: each rank computes 8,704 of the
17,408 intermediate rows, and one seam a layer gathers the two bf16 halves, so each rank's down projection reads the
whole 17,408-wide row with the K one Mac uses. The untied lm_head splits by rows, 124,160 of its 248,320 each. That
makes 65 exchanges a token: 64 layers' seams and the head's.
Each projection's output rows are computed on the rank that owns them, with the full-K reduction a single Mac uses, so
no cross-rank partial sum exists. A seam's `pair_gather` carries the two bf16 halves bit-exactly, and the pair needs
no tie policy.
At each decided token each rank takes the argmax over its own half of the 248,320 logits, and `pair_pick` chooses
between the two half-vocab winners; the pair never merges the two halves into one 248,320-row argmax.
A logit that is not finite on either rank is flagged by `pair_argmax` and `pair_pick` answers its sentinel: the request
fails with `error.NonfiniteLogits`, as on one Mac, and a dropped link fails it with `error.PairFailed` rather than
letting a half-vocab argmax stand in for the whole vocabulary's.

`--drafter` runs on a pair: pass the same drafter to both ranks. Both load it and time their draft windows at startup;
rank 0 drafts each round and sends its tree to rank 1, which verifies the same rows and keeps the path rank 0
accepted. `TF_QWEN27_LANES=0` is refused with `--drafter` on a pair, because its serial draft loop sends rank 1 no
rounds.
The pair refuses what it cannot serve rather than quietly serving without it: `--prompt-cache-gib` and `--learn`,
since a pair keeps no prompt states between requests, so each turn prefills its whole conversation, and `--vision`,
because rank 1 replays rank 0's token ids, so an image prompt would run different rows on the two ranks.
A request that samples or carries a grammar is refused too, at the head of prefill with
`speed-up mode: a pair answers greedy only; send the request with sampling and grammar off`,
rather than being answered greedily for one token and failing on the next: a pair serves one greedy stream.
A pair's `/health` says so in its policy line, `speed-up mode: a two-Mac pair, rank 0 answers greedy requests only`;
one Mac's has no policy line.

A pair's logits are byte-identical to one Mac's on the recorded fixtures, so its reply is a single Mac's token for
token. The pair-vs-single gate is `tp_check` (`tf-qwen27-tp-check`), which returns
`error.PairTokensDifferFromSingleMac` on any token difference, with no exemptions. Its `--mode mlp`, the default,
checks the split described above, the one a served pair loads; `--mode full` also splits attention.

The acceptance run replays the checked-in oracle against a served pair: `tools/qwen27/pair_accept.py run` sends
each case twice, and both replies must be identical and match the oracle's `token_sha`; `cold` passes only when
the pair reports no reused prompt tokens. The oracle (`tools/qwen27/qwen38_27b_oracle.json`) is recorded on
`apple-m4`, and `pair_accept.py` refuses a pair when either rank's `/health` reports another GPU family, before it
sends a request: before the M5 the bits come from `simd_qmm` and on the M5 from the lane kernels with their own K
splits, so one family's `token_sha` cannot accept another. Whoever runs a pair on another family re-records the oracle
on rank 0's Mac first, from a single-Mac serve (`tools/qwen27/record_oracle.py` refuses a pair's), then accepts there;
the checked-in record stays `apple-m4`'s.

## Weights other than 4-bit

The M5 lane kernels accept MLX affine 2-, 3-, 4-, 5-, 6- and 8-bit projections in groups of 64.
The 4-bit path reads stored code tiles directly; the other widths expand their codes without changing values.
The 8-bit group-64 path takes the register-direct kernel on words put in its order at load, at the K split and with
the output bytes of the tile reader it replaces.
The 8-bit group-64 path also reuses the input producer's ordered FP32 group sums.
Mixed-width stacks keep separate calls where a fused projection needs one width. Examples include
`TensorFold/Qwen3.8-27B-oQ2` and `TensorFold/Qwen3.8-27B-oQ4`.

A pair takes the MLX affine checkpoints a single Mac takes on Metal, reading the same checkpoint directory on each Mac.
The 4-bit `TensorFold/Qwen3.8-27B-MLX-4bit` stack is the one with a pair receipt: the two-Mac acceptance run and
`tf-qwen27-tp-check` replay one Mac's recorded 4-bit replies against the pair. The 2-, 3-, 5-, 6- and 8-bit affine
stacks of groups 64 above load through the same readers and split the same way, each rank keeping its rows of the MLP
and head projections while the K split stays the checkpoint matrix's, but no pair run has produced a receipt on them
yet: a pair serve there is unqualified. Nothing CUDA-only is read (no NVFP4, no EXL3); a tied embedding head is
refused at load, as it is on one Mac.

On an M5 Ultra with 256 GiB, macOS 27.0.1 and Metal 32023.922, one plain stream measured:

| MLX affine, group 64 | Cold 2K prompt tok/s | Cold 8K prompt tok/s | 512-token decode tok/s |
| --- | ---: | ---: | ---: |
| 4-bit | 1904.9 | 1856.9 | 47.7 |
| 8-bit | 768.5 | 760.0 | 29.3 |

These are two-process means from balanced main/candidate runs, with warm weights and pipelines,
raw token prompts, a 2,048-row prompt capacity and `--prompt-cache-gib 0`.
Revisions were `70ae7fac63274ff2eac54152031433374cb80f2f` for 4-bit and
`9ef68bd06f524d972d0e9b16ac0a49963528ed81` for 8-bit.
Main `985692e50` measured 648.5/643.1 prompt tok/s at 2K/8K for 8-bit; the byte reader and sum reuse improve
those rates by 18.5%/18.2%, retaining exact tokens and committed prompt-state bytes.
The remaining 8-bit prompt rate is 40–41% of 4-bit's, against a stored-weight byte ratio of 54.4%.
Dense projections still dominate its split-buffer profile, so weight size alone does not explain the prompt gap.
Decode here is a regression check; the two changes were measured together.

The packed row readers on Apple Silicon cover MLX affine 2/3/4/5/6/8-bit projections with groups of 32/64/128,
including mixed layers. CUDA admits those bit widths at group 64 and also reads
[EXL3 packs](#exl3-checkpoints-experimental).
A fused projection keeps its members separate where their bit width or group size differs. Unsupported formats
and tied embedding heads are refused from `config.json` before weight downloads and again at load; loaded
projections must also be covered by the selected decoder. `--lane-kernels on` requires M5 tensor units and
formats they read; `auto` falls back to the packed row decoder for the rest.
Lower weight precision does not guarantee faster decode or a fitting context.

`TensorFold/Qwen3.8-27B-MLX-8bit` serves natively with the same flags as the 4-bit checkpoint. On the same M5 Ultra
its weights take 27.5 GiB on disk against 15.0 GiB, and 38.3 GiB stays wired between requests against 25.5 GiB.
Its speeds are in the table above. For the fastest replies on a Mac, use the 4-bit checkpoint; take 8-bit when you
want the higher-precision weights.

The rest of this page describes the Python engine, frozen at 0.6.6 and available at the
[`v0.6.6` tag](https://github.com/ashhart/TensorFold/tree/v0.6.6). Its flags, commands and paths belong to that
engine. @nood-co1, @jkuepker and @Arminova worked on its CUDA path; see [credits](../credits.md).

Experimental [packed affine formats](../quantization.md) include 8-bit and mixed layer precision.

The `qwen3_5` family combines Gated DeltaNet and full attention. The standard recipe below uses its
4-bit/group-64 checkpoint; the quantization guide lists the other affine formats it reads.

```bash
tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit
tensorfold pull z-lab/Qwen3.8-27B-DFlash2
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --name bench
```

DFlash2 is used automatically once pulled. On MLX, `--drafter none` disables that draft model;
`--no-drafts` disables all drafts on either backend. On CUDA, `--drafter` can name DFlash2 or a compatible
checkpoint with MTP weights; use `--no-drafts` to disable all drafts.
On HIP, `serve --drafter DIR` runs the DFlash2 drafter over the dense checkpoints: the target taps the
drafter's layers into a ring beside each stream's caches, budgeted before the streams are sized, and the
drafter's chains reach the round loop through the lane core's drafter wrapper. It runs on one rank at 4 bits:
`--drafter` with `--tp` above 1 and `--drafter-bits 0` are refused before any load, and the other HIP families
(the sparse `qwen3_5_moe` among them) refuse `--drafter` by name, as BF16 checkpoints do: the engine times no
BF16 windows to price the drafter's rounds. Prompts reach the drafter whole, as their prompt pass ends.
A hold runs only its deepest stream's drafts and the pending row, not the whole block, so the round loop's price
of a draft holds. On gfx1151 at T=0, plain to drafted decode: one stream 14.4 to 34.8 tok/s (code) and 14.8 to
28.0 (chat); two streams 27.2 to 49.2 and 27.5 to 38.1; four streams 46.2 to 54.5 (code), while four chat streams
decode at 44.7 drafted against 45.8 plain.
Without `--drafter` the engine still drafts on its own: the model's MTP head where the
checkpoint has one, and copies from the stream's own context. `TensorFold/Qwen3.8-27B-MLX-4bit` has no MTP
head, so on HIP it then drafts copies only. `--mtp-drafts 0` stops the MTP head's drafts alone; `--no-drafts`
turns every draft off (the drafter is not loaded) and decodes plain.
The target verifies every proposed token against its own serial sample.
`tf-qwen35-test check <model dir> --drafter DIR` (`zig build tf-qwen35-test -Dhip=true`) runs the HIP model checks
with the drafter in front of the target, opened as the server opens it, so the lane checks compare drafted
replies with serial ones (greedy and seeded), solo with together and graph with eager under the drafter; without
`--drafter` the 27B has no draft head and skips the drafted == serial checks.

## CUDA

This section is the Python engine's (0.6.6). The native CUDA engine reads the MLX affine checkpoints, ModelOpt
NVFP4 and FP8 exports, and turboderp's EXL3 packs through the shared EXL3 module of #832; its own measurements are
not the ones below.

### Native engine on sm_110

Use `-Dgpu=sm_110` for the Thor product server. It serves Qwen3.8-27B text on one GPU with BF16 KV and DFlash2,
using the MLX affine 4-bit/group-64 or NVIDIA ModelOpt NVFP4 checkpoint. The device receipt pins the revisions.
Use `-Dsm=110` for developmental validation, where MLX text and PNG requests have been exercised.

The SM110 Qwen loader refuses `--slide`, DSpine `--drafter`, `TF_DSPINE_WINDOW`, `--kv-cache fp8`, `--prompt-precision int8`, `--rope-yarn`, `TF_QWEN_KV_PAGES`, `TF_QWEN_KV_PAGES_ALL=1`, `TF_QWEN_KV_SHARE`, `TF_QWEN_REQUEST_STARTS=1`, `TF_QWEN_KV_PAGE_TEST`, `TF_QWEN_KEEP_LATE=1`, `TF_NO_TREES` and `TF_DRAFT_NODES` when they would change the default serving path. Their other-GPU behavior is unchanged. Unset or explicit off values for the `TF_QWEN_*` switches keep the default path; `TF_NO_TREES` and `TF_DRAFT_NODES` must be unset.

### Native engine on sm_70

Build the Volta product server with CUDA 12.x (`zig build -Dgpu=sm_70 -Dnvcc=/usr/local/cuda-12.9/bin/nvcc`; CUDA 13.x dropped `sm_70`). It serves dense Qwen3.5-family MLX affine 4-bit/group-64 text checkpoints (qualified on `mlx-community/Qwen3.5-2B-MLX-4bit` and `TensorFold/Qwen3.8-27B-MLX-4bit`) on one GPU with BF16 KV and optional DFlash2 (`z-lab/Qwen3.8-27B-DFlash2`), using `mma.sync.aligned.m8n8k4` kernels with per-row power-of-two scaling and FP32 accumulation (`qmm_volta.cu`, `qwen35_attn_volta.cuh`, `prefill_attention_volta.cuh`).

Those kernels round activations and attention probabilities to FP16, where every other GPU keeps BF16, so a Volta run's tokens can differ from another GPU's. Set `TF_CUDA_VOLTA_FP16=1` to serve on `sm_70`; without it the server refuses at startup and names the setting.

Remaining limitations are refused explicitly at build or startup: CUDA 13.x or mixed `sm_70,110` builds, other model families, multi-GPU (`--tp` / `--rank`), `--vision`, `--precision full`, `--kv-cache fp8`, `--prompt-precision int8`, `--mtp-drafts`, `--slide`, DSpine drafters, `--rope-yarn`, NVFP4/FP8/EXL3/TFQ/MoE checkpoints, and non-default KV-paging or tree-override switches (`TF_QWEN_KV_*`, `TF_NO_TREES`, `TF_DRAFT_NODES`). Release archives do not add `sm_70`.

On CUDA the 27B serves NVFP4 and EXL3 checkpoints, and the MLX 4-bit checkpoint as the portable option: the same
files a Mac serves, and the only format two ranks read. `tensorfold serve` loads the checkpoint you name; it picks
none by itself. Use the [CUDA container setup](https://github.com/ashhart/TensorFold/blob/v0.6.6/RUNBOOK.md#nvidia-gpus)
for any of them. Prompts take bf16
activations by default; what that costs against the FP8 prompt path (`--prefill-fp8`) depends on the format
([prompt precision](cuda.md#prompt-precision)):

| Checkpoint | Weights | Ranks | bf16 prompts against `--prefill-fp8` |
| --- | --- | --- | --- |
| `nvidia/Qwen3.8-27B-NVFP4` | NVFP4 MLP and head, FP8 attention and DeltaNet | one | not measured yet |
| `turboderp/Qwen3.8-27B-exl3` (3.00bpw) | EXL3 | one | unchanged: EXL3 prompts never took FP8 activations |
| `TensorFold/Qwen3.8-27B-MLX-4bit` | MLX affine 4-bit, groups of 64 | one or two | 0.73-0.82x from 2k to 128k |

Mia-AiLab publishes EXL3 packs of the model (`Mia-AiLab/Qwen3.8-27B-EXL3`, `Mia-AiLab/Qwen3.8-27B-EXL3-2.0bpw`,
`Mia-AiLab/Qwen3.8-27B-EXL3-3.5bpw`) and an EXL3 DFlash2 drafter (`Mia-AiLab/Qwen3.8-27B-DFlash2-EXL3-5.0bpw`); none
has been loaded here yet.

### NVFP4 checkpoints

The CUDA engine reads NVIDIA's ModelOpt export of the model (`nvidia/Qwen3.8-27B-NVFP4`: NVFP4 MLP and head, FP8
attention and DeltaNet projections, bf16 embedding and gates) as it ships. The reader also takes
compressed-tensors NVFP4 and FP8 exports, checked on synthetic tensors only. Each projection is read by its tensors: NVFP4 codes with their e4m3 block scales and
FP8 bytes go to the device unchanged, and the lane matmuls turn them into exact bf16 operands (an e2m1 code times
its block scale fits bf16), so drafted replies equal `"draft": false` ones and prompts keep their bits in any
chunking. `--parallel` serves concurrent requests as on the MLX checkpoint, each reply equal to the same request
alone. One GPU: `--tp 2` stops at startup (two ranks read the MLX checkpoint), and so does `--vision` until image
input is qualified on this checkpoint.

```bash
tensorfold pull nvidia/Qwen3.8-27B-NVFP4
tensorfold pull z-lab/Qwen3.8-27B-DFlash2
tensorfold serve nvidia/Qwen3.8-27B-NVFP4 --host 0.0.0.0 --port 8080
```

This ModelOpt checkpoint also includes a dense BF16 MTP head. Passing the target itself to `--drafter` selects it;
TensorFold packs those projections as affine-4 while loading. `--mtp-drafts N` sets the MTP chain depth (default 3).
Standalone affine-4 MTP checkpoints are supported only for routed MoE targets; dense targets require indexed BF16 MTP
tensors from the target checkpoint. `--mtp-drafts 0` disables the target MTP head while leaving a separately named DFlash2 drafter eligible;
`--no-drafts` disables all drafting. Serial and batched chains keep token feedback on the GPU; concurrent batches use
the same dense or routed MLP dispatch as the serial path. Serial chains are the default; set `TF_MTP_TREES=1` to
opt in to sampled tree mode. In that mode, rank 0 is the exact full-vocabulary
target-coupled sample. Runner-up branches are selected from the `lp_top` log-probability candidates, so their Gumbel
ordering is a proposal heuristic rather than an exhaustive full-vocabulary ranking.

Prompts take bf16 rows on a prompt GEMM that reads the stored bytes: each FP8 byte and each NVFP4 code times its
block scale is exact in bf16, summed in fp32 over the inputs, the tensor scale last. `--prefill-fp8` restores the FP8
prompt matmul (FP8 projections as stored, NVFP4 ones staged to e4m3 once a chunk, a step that rounds by 2^-4 at most,
and e4m3 activations). Decode, measured on one DGX Spark (GB10) through `tensorfold serve` against the MLX 4-bit
checkpoint on the same engine and box, alternating (MLX, NVFP4, NVFP4, MLX), 64 tokens, five seeds, medians:

| Cell | NVFP4 | MLX 4-bit | vLLM MTP=3 (NVFP4) |
| --- | ---: | ---: | ---: |
| Code, sampled | 47.1 tok/s | 57.8 tok/s | 23.4 tok/s |
| Chat, sampled | 38.2 tok/s | 50.0 tok/s | 25.4 tok/s |
| Code, greedy | 47.2 tok/s | 53.9 tok/s | 25.8 tok/s |
| Chat, greedy | 38.3 tok/s | 50.1 tok/s | 24.7 tok/s |

The table predates a fix to the FP8 lane matmul (its pipeline stages now start on 128-byte lines), which took a
12-row verify from 103 ms to 85 against the MLX checkpoint's 84, although the attention and DeltaNet weights are 8-bit
(16.3 GB read a token against 14.4). Tokens a round match (4.0-5.2). Cold prefill ran 1,834 / 1,872 / 1,779 / 1,563 /
1,240 tok/s at 2k / 8k / 16k / 32k / 64k on the FP8 prompt path (today's `--prefill-fp8`), level with the MLX
checkpoint's. The startup estimate is 62.5 GiB at the 262,144-token window.

### EXL3 checkpoints (experimental)

The CUDA engine also reads turboderp's EXL3 packs of the model (`turboderp/Qwen3.8-27B-exl3`, a branch per size,
`mul1` codebook, 6-bit head) through the shared EXL3 module ([EXL3 weights](exl3.md)) and drafts with
`z-lab/Qwen3.8-27B-DFlash2`. One GPU: two ranks read the MLX checkpoint. Download a size by its branch, then
serve the folder:

```bash
python -c "from huggingface_hub import snapshot_download as d; d('turboderp/Qwen3.8-27B-exl3', revision='3.00bpw', local_dir='qwen27b-exl3-3.00bpw')"
tensorfold pull z-lab/Qwen3.8-27B-DFlash2
tensorfold serve qwen27b-exl3-3.00bpw --host 0.0.0.0 --port 8080
```

Verify windows use the row-invariant EXL3 linear, so drafted replies equal `"draft": false` ones; prompts use the
EXL3 prompt path (W_q decoded once a chunk, a fixed-tile GEMM), whose bits do not depend on chunking, so the
engine keeps prompt ends as it does for the MLX checkpoint. The drafter reads the target's 6-bit head over its
draft vocabulary by slicing the head's 128-column strips as stored: its logits are the target's, bit for bit.

Measured on one DGX Spark (GB10) through `tensorfold serve`, the 3.00bpw pack against the MLX 4-bit checkpoint on
the same engine and box, the [public benchmark command](README.md#measurements), medians of 15 runs a cell:

| Cell | EXL3 3.00bpw | MLX 4-bit | vLLM MTP=3 |
| --- | ---: | ---: | ---: |
| Code, sampled | 83.4 tok/s | 57.5 tok/s | 23.4 tok/s |
| Chat, sampled | 44.2 tok/s | 49.7 tok/s | 25.4 tok/s |
| Code, greedy | 64.5 tok/s | 53.6 tok/s | 25.8 tok/s |
| Chat, greedy | 39.9 tok/s | 50.0 tok/s | 24.7 tok/s |

A 12-row round costs 75 ms on the pack against 84 on the MLX checkpoint (10.1 GB of weights a token against
14.4). The chat cells keep fewer drafted tokens a round (3.0-3.3 against 4.2), since DFlash2 was trained on the
unquantized model. Cold prefill runs 880-970 tok/s from 2k to 16k and 720-890 at 32k-64k, about two thirds of the
MLX checkpoint's bf16 prompts and half its `--prefill-fp8` ones. The engine and drafter take 13.2 GiB after loading;
a 64k prompt peaks at 28 GiB allocated. Other branches of the pack load through the same path; only 3.00bpw is
measured here.

### MLX 4-bit, one or two ranks

One or two ranks are supported. Pull the model and drafter on every rank, then start rank 1 before rank 0:

```bash
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --tp 2 --rank 1 --master 192.0.2.1
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --tp 2 --rank 0 --master 192.0.2.1 --name bench --host 0.0.0.0
```

The verify matmul fixes reduction order by weight shape. Tree attention reads only committed keys and the
node's own path; recurrent commits replay that path. Two-rank reductions gather fp32 partials and add in
rank order. Each rank count has its own serial reference. See the
[CUDA kernel map](https://github.com/ashhart/TensorFold/blob/v0.6.6/src/tensorfold/families/qwen3_5/cuda/README.md).

### Concurrent requests

```bash
tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit --parallel 16 --context 8192 --name bench
```

`--parallel N` decodes up to N requests in shared rounds: each stream verifies its own DFlash2 tree in one
forward, and every reply equals the same request served alone. A new prompt prefills 1,024 tokens a round
while the other streams decode. On Metal, a reply that would end well before a long prompt goes first: the prompt
lends it at most a quarter of its own time, and `--decode-share` or `TENSORFOLD_PREFILL_ORDER` overrides this. States kept at message starts let prompts that share a system prompt resume
there, and each stream's caches are sized once, at admission.

On one DGX Spark, with the workload from issue #38 (48 chat requests of 3,000 to 5,100 tokens sharing a
2,900-token system prompt, up to 512 tokens each, greedy, all sent at once), TensorFold serves 161.7 tok/s at
16 in flight with a 25.4 GiB peak (nvidia-smi). vLLM with `nvidia/Qwen3.8-27B-NVFP4`, MTP=3, prefix caching
and `--max-num-seqs 16` serves 132.1 tok/s at 51.7 GiB on the same Spark. At 8 and 4 in flight TensorFold
serves 147.5 and 112.0 tok/s.
[`tools/shared_prefix_prompts.py`](https://github.com/ashhart/TensorFold/blob/v0.6.6/tools/shared_prefix_prompts.py)
(at the `v0.6.6` tag) builds the workload and
`tools/shared_prefix_load.py` sends it (`--concurrency`, `--mem` for the memory peak).

### DSpine window on sm_120

With `tencent/Qwen3.8-27B-DSpine-b16` as the `--drafter`, `TF_DSPINE_WINDOW=4096` narrows the drafter's
sliding window from the checkpoint's 8192. It is optional, and unset keeps the checkpoint's window; replies are
token-identical either way. The measurements below support it only for the card and workload they cover, not as
a default:

- One RTX PRO 4500 Blackwell (sm_120, 200 W) on release 1.2.9, `--context 131072 --kv-cache fp8
  --prompt-cache-gib 0 --parallel 1`, 8 SWE-rebench OpenHands agent turns cut at about 7.6k and 14k prompt
  tokens, 512-token cap, T=0 and T=1, thinking off and `xhigh`: DSpine against DFlash2 by geometric mean is
  1.202 at 8192, 1.255 at 4096 and 1.241 at 2048, with equal token hashes across all boots (#2592). 4096 is the
  best of the three overall; 2048 loses at 14k, where the prompt is longer than the window.
- Caveat: on one RTX 5090 (sm_120, 170 SMs) with stock main `c464c9128` (1.3.6), `--kv-cache fp8 --context 32768`,
  one stream, greedy, 27 short prompts at the checkpoint's window, DSpine against DFlash2 is +24% on tool calls,
  +12% on code, +1% on JSON, -14% with thinking on and -19% on prose (#2592). There the gain depends on the kind
  of text, so measure your own workload before setting the window.

### Structured output

With `pip install 'tensorfold[grammar]'` (xgrammar), serving on one or two GPUs enforces `response_format` and the
`guided_*` fields: drafts the grammar rejects are cut and rows are masked by their paths' grammar before sampling, so
drafted, serial and concurrent replies stay equal. See [the API reference](../api.md#structured-output).

### Historical public-fixture results

The earlier CUDA recipe reports these decode medians in NVIDIA's `pytorch:26.07-py3` container on GB10.
They are retained as historical results, not measurements of the merged 0.3.5 release.

| Ranks | Code sampled | Chat sampled | Code greedy | Chat greedy |
| --- | ---: | ---: | ---: | ---: |
| One | 49.6 tok/s | 45.8 tok/s | 49.2 tok/s | 45.9 tok/s |
| Two | 82.4 tok/s | 58.9 tok/s | 76.2 tok/s | 71.1 tok/s |

Reproduce the workload with the checkpoint above, default drafting and the
[public benchmark command](README.md#measurements). Its fixed prompts, 64-token replies, seeds 1234
through 1238 and sampling settings define these cells. For one rank, omit the tensor-parallel flags. Record the runtime
and model revision with any new result; these historical rates are not predictions for another runtime.

### A 64 GB M5 Pro on 0.3.5.1

@benwilson measured these on real 64 GB hardware for issue #70. They describe TensorFold 0.3.5.1, not a later
release; the issue's first comment has the archive of logs, request bodies and the fixture builder.

| | |
| --- | --- |
| Machine | MacBook Pro Mac17,9, Apple M5 Pro, 20-core GPU, 64 GB, macOS 26.5.2 (25F84), on AC power |
| Budget | 44.8 GiB: 70% of 64 GB, under the 55 GiB Metal working set (`iogpu.wired_limit_mb=56320`) |
| Runtime | TensorFold 0.3.5.1 (`beddbb7`, from the tag), Python 3.12.13, mlx and mlx-metal 0.31.2, mlx-lm 0.31.3 |
| Checkpoints | `TensorFold/Qwen3.8-27B-MLX-4bit@70ae7fac`, `z-lab/Qwen3.8-27B-DFlash2@50307d4c`, `TensorFold/Qwen3.8-27B-oQ2@8cf0a7da` |
| Launch | `tensorfold serve <model> --name bench`, plus `--drafter none` or `--no-drafts` where named |
| Peak memory | `ri_lifetime_max_phys_footprint` from `proc_pid_rusage` |

| Configuration | Fitted context | Peak footprint | Workload that set the peak |
| --- | ---: | ---: | --- |
| Qwen3.8-27B + DFlash2 | 140,288 | 43.69 GiB | prompts up to 139,922 tokens, cold and resumed |
| Qwen3.8-27B, `--drafter none` | 152,576 | 39.87 GiB | a 152,210-token prompt, cold and resumed |
| Qwen3.8-27B-oQ2 + DFlash2 | 172,032 | 43.81 GiB | a 171,667-token prompt, cold and resumed |

Long prompts used the source of `ggml-org/llama.cpp@90c26fcd` (`src/*.cpp`, then `ggml/src/*.c*`, sorted),
tokenized by the served model and cut to N tokens behind a nonce line. Replies were 64 tokens, greedy, with
`ignore_eos` and thinking off; the resumed request adds one assistant and one user turn.

| Rendered prompt | Cold TTFT | Prefill | Decode at depth | Resumed: cached, TTFT |
| ---: | ---: | ---: | ---: | --- |
| 8,224 | 19.5 s | 423 tok/s | 25.5 tok/s | 8,192, 0.25 s |
| 16,417 | 41.0 s | 401 tok/s | 29.8 tok/s | 16,384, 0.31 s |
| 32,800 | 90.5 s | 363 tok/s | 24.4 tok/s | 32,768, 0.37 s |
| 65,569 | 221.6 s | 296 tok/s | 20.5 tok/s | 65,536, 0.61 s |
| 98,337 | 395.1 s | 249 tok/s | 15.8 tok/s | 98,304, 0.69 s |
| 131,106 | 578.4 s | 227 tok/s | 15.7 tok/s | 0, 574 s (#71) |
| 139,922 | 640.5 s | 219 tok/s | 16.3 tok/s | 0, 644 s (#71) |

Decode medians from the [public benchmark command](README.md#measurements), in tok/s for code sampled, chat
sampled, code greedy and chat greedy: 62.8, 45.9, 61.2 and 56.2 with DFlash2; 16.6, 16.1, 16.2 and 16.3 with
`--no-drafts`; 16.2, 16.2, 16.6 and 16.4 with `--drafter none`; 41.8, 37.2, 92.1 and 47.9 for oQ2 with DFlash2.
`tools/bench_concurrent.py --alone --serial` at 1, 2, 4 and 8 streams found all 180 concurrent replies equal to
their solo runs and every solo run equal to `"draft": false` (60 of 60 for oQ2 at 1 and 4). Code greedy served
78.9, 117.7, 158.2 and 201.4 tok/s in aggregate at 1, 2, 4 and 8 streams. The release checks (drafted against
serial, resumed against fresh, by `token_sha`) matched on 8 of 8 short-prompt cells and 4 of 4 cells at 8,192
tokens with a real resume, and replays after a restart matched too. A conversation grown by 6,144 tokens a turn
to the 140,288 window kept swap at 653 to 656 MB, with a 43.57 GiB peak footprint.

### A 48 GB M5 Pro Mac mini on 1.2.1

Halfpenny Mac measured these on a rack-mounted Mac mini with the release binary; the 1.1.0 runs of the same cells
are [public receipts](https://tensorfold.dev/benchmarks?contributor=7cc22071-45c2-4df0-8466-2cc25904b4fe) on the
board.

| | |
| --- | --- |
| Machine | Mac mini Mac17,16, Apple M5 Pro, 15-core CPU, 16-core GPU, 48 GB, macOS 27.0.1 (26A434), headless |
| Runtime | TensorFold 1.2.1, the native Metal binary from Homebrew (`ashhart/tensorfold/tensorfold`), no Python |
| Checkpoints | `TensorFold/Qwen3.8-27B-MLX-4bit@22d8d538`, `z-lab/Qwen3.8-27B-DFlash2@50307d4c` |
| Launch | `tensorfold benchmark TensorFold/Qwen3.8-27B-MLX-4bit`, managed server, defaults; `--serial` for the plain rows |

Decode medians from the [public benchmark command](README.md#measurements), 256-token replies, five repeats a cell,
in tok/s for code sampled, chat sampled, code greedy and chat greedy: 89.1, 47.2, 79.3 and 56.4 with DFlash2;
17.3, 17.3, 17.3 and 17.3 with `--serial`. First text arrived in 71 to 73 ms on every cell. The 1.1.0 binary served
86.5, 46.1, 80.2 and 53.3 on the same cells. The machine was otherwise idle and no wired-limit sysctl was set.

## Calibration and checks

The draft calibration metadata names public prompts. When regenerating it, start its server with
`--port 8473 --name qwen27` so the collection client reaches the named endpoint. Pass the saved full
provenance object with `--source` to
[`tools/fit_draft_calibration.py`](https://github.com/ashhart/TensorFold/blob/v0.6.6/tools/fit_draft_calibration.py)
(at the `v0.6.6` tag); retain model and drafter revisions.

Kernel tests check rows alone and in windows, tree paths and committed state. Release checks must also
compare drafted/serial, resumed/fresh and concurrent/solo requests with thinking on and off and tools.
Decode rate, prefill, concurrency and peak-memory results are TBD [release-0.3.5].

### Long-document prompt reuse

The lane cache can keep one additional state inside a final user message of at least 8,192 tokens. It leaves
at least 2,048 tokens outside the snapshot key for a different question following the same document. Qwen27
Metal chooses an existing request chunk start, so the optional prompt bank and its fallback both already
cut there. A direct caller supplying no chunk starts skips this optional state instead of guessing a cut.
Endpoint, rewind and shared states have priority within the same byte and slot caps. Retained-state occupancy
is published in `tensorfold:prompt_cache_states` and `tensorfold:prompt_cache_bytes`; restored tokens also count
in `tensorfold:prompt_tokens_cached_total`. Synthetic host checks cover the two-request pattern and exact
output. Real-model parity and TTFT for this state still need the Metal gate.

### Edited histories

`TF_QWEN27_MESSAGE_STARTS=1` (opt-in) keeps states at up to four of a chat request's latest message starts, the
exact token offsets the server records for every message (#3679), and moves the rewind state back to the last user
message's start, role header included. A later request that edits a tool result or replaces a message in that
history then resumes from that message's start instead of re-reading the whole prompt. The starts take only room the
cache can already promise beside the request's own endpoint: they never displace another kept state, and under
pressure they are trimmed before the pass. The rewind state of a prompt among the last 16 with a rewind state is the
exception: a full store evicts for it right after the endpoint, though never another conversation's rewind state, so
a repeating client's next question with the same system prompt and tools resumes there. A growing conversation plans
none, since its resume point already sits at the previous reply's end. Raw-token prompts carry no starts and are
unchanged, and SenseNova-Loop checkpoints, which the same Metal host serves, keep main's plan with the switch on.
Replies are token-identical to a fresh cache-off pass, greedy and seeded, with and without DFlash2 (#3617).

## Kindling AI EXLR8 bit235

The manifest-based loader reads `kindlingai/qwen3.8-27b-exlr8-bit235` at revision
`f107b46b49451e785425f5bc4eee62289b5d5a1e`. Thanks to @kindlingai for the EXLR8 format
and published weights. `manifests/exlr8-manifest-bit235.json` selects the k2/k3 PMCGX matrices
in `dense/`; ordinary BF16 tensors, the untied head and MTP payload retain their stored values.
The loader does not apply the model card's optional int4 head or affine MTP conversion.

Metal and CUDA use the existing Qwen graph and core EXLR8 fused projections. `--mtp-drafts 3`
uses the raw BF16 MTP head, including on tensor-unit Macs for this release. Metal MTP still
requires `TF_QWEN27_METAL_KV_PAGES=0`. Images use the existing Qwen-VL tower and the
`dense/exlr8-extra-vision.safetensors` file. This profile requires one GPU; Metal Myelin and
explicit CUDA embedding-residency or prompt-INT8 overrides are refused by name.

Host placement and portable decoder checks are separate from device qualification. Full
checkpoint loads, compiler resources, greedy repeatability, drafted/plain equality and images
still require GB10 and M5 Ultra receipts. The original checkpoint routes retain their existing
loaders and projection arithmetic. No 24 GB memory or throughput claim is made for this path.

For exact comparison with `tf-exlr8-dump`, build `tf-qwen27-exlr8-pack-dump`. It accepts the
model directory followed by pairs of canonical family tensor names and FP32 output filenames.
It materializes the original compressed bytes and scales in the same pack both adapters upload;
it is a host diagnostic, not GPU execution or readback. Compare complete files with `cmp`.

### Kindling AI EXLR8 Ornith-1.5-9B

The same loader reads `kindlingai/ornith-1.5-9b-exlr8-k2-k3-k4` at revision `bbbef4027d`, the dense
`Qwen3_5ForConditionalGeneration` 9B geometry. Thanks to @kindlingai for the format and weights. Every text matrix
is stored at K2, K3 and K4; `--variant k2`, `k3` or `k4` (default `k4`) picks the manifest, and the others are not
read. A folder holding more than one width binds the chosen manifest into its disk-state keys. Options, refusals
and the BF16 MTP head and image tower are as for bit235 above. Token runs on GB10 and M5 are pending.
`tf-qwen27-exlr8-pack-dump` still reads bit235 folders only.
