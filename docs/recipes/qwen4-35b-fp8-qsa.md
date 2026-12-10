# Qwen4-35B QSA indexer cache

FP8 QSA is opt-in for the Qwen4-35B Flash Next shape. The recipe uses unscaled E4M3FN queries and pooled keys.
Raw indexer keys and full-attention K/V remain BF16. The 125B Flash Next shape retains the existing BF16 cache and
kernel entrypoints.

## Pinned reference

The storage contract follows vLLM's merged [QSA FP8 indexer change, PR #54890](https://github.com/vllm-project/vllm/pull/54890),
pinned at merge commit [94e26dd3dd7d6363b524c96521c78feb501bdc61](https://github.com/vllm-project/vllm/tree/94e26dd3dd7d6363b524c96521c78feb501bdc61).
That change keeps raw indexer keys in BF16 and stores both the indexer query and compressed key as contiguous, unscaled E4M3FN bytes.
The [Qwen4-35B serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) enables
`attention_config.indexer_kv_dtype=fp8`; the vLLM team's [Qwen4 day-one note](https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-12-04-qwen4-35b-a3b.md)
says Qwen4-35B uses the Qwen3.8-Flash-Next architecture and specifies ten QSA layers and a 512-block top-k over groups of four.
The pinned kernel sources are [`indexer_qsa.py`](https://github.com/vllm-project/vllm/blob/94e26dd3dd7d6363b524c96521c78feb501bdc61/vllm/models/qwen4_exp/nvidia/indexer_qsa.py),
[`qsa_cache.py`](https://github.com/vllm-project/vllm/blob/94e26dd3dd7d6363b524c96521c78feb501bdc61/vllm/models/qwen4_exp/common/qsa_cache.py),
and [`qsa_indexer.py`](https://github.com/vllm-project/vllm/blob/94e26dd3dd7d6363b524c96521c78feb501bdc61/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py).

The upstream tests compare fused and unfused FP8 query/key writes within one E4M3 ULP; they do not claim bitwise identity.
The pinned exporter now runs the actual fused and unfused producers from identical BF16 projections, normalization weights,
positions, and raw history, and compares query, pooled-key, and raw-cache bytes before scoring. The GPU receipt is still pending.
The indexer dtype remains independent of the full-attention KV-cache dtype.

With ten indexer layers, 128 dimensions and a ratio of four, FP8 halves pooled-key storage from 64 to 32 bytes per token
per layer. Raw BF16 keys remain 256 bytes per token per layer, so the indexer payload falls from 3,200 to 2,880 bytes
per token across all ten layers: a theoretical 10% reduction, or 20 MiB at 65,536 tokens. This excludes allocator
overhead and the separate full-attention cache.

## TensorFold path and qualification status

Standard builds route the RadixArk NVFP4 checkpoint and native block-FP8 safetensors to the separate Qwen4 engine.
Use `-Dflashnext-qwen4-moe=true` to route RadixArk NVFP4 to Flash Next with BF16 QSA.
For the paired FP8 run add `-Dflashnext-qwen4-qsa-fp8=true`. This option requires the Qwen4 shape.
Flash Next reads the published FP8 weight metadata. Its Qwen4 lane loader admits ModelOpt, TFQ3 and EXL3 on a single GPU with native glue.
The supplied ModelOpt/NVFP4 checkpoint declares `qwen4_moe_text`, 40 layers, 2,048 hidden units, four 128-wide indexer
heads and a four-token compression ratio. Full-attention KV keeps its current dtype path; QSA only changes indexer
queries and pooled keys.

The Flash Next CUDA path has dedicated FP8 entrypoints for text, media, paged caches and multi-lane rounds. Existing BF16
entrypoint signatures and the non-Qwen4-35B path remain unchanged. The FP8 score kernel decodes E4M3 values, uses FP32
FMA with the existing fixed reduction tree, applies ReLU per head, and sums the heads without a final `1/sqrt(128)`
factor, matching the pinned vLLM score formula. Its scalar-FMA accumulation order still differs from Triton's Tensor
Core dot, so selected-index parity is unproven. Prep materializes each FP8 query once; score CTAs decode both operands
to FP32, so there is no Tensor Core acceleration or performance claim.
The BF16 descriptor and pool kernel remain available as a compile-time paired benchmark control; there is no runtime
dtype override. The CUDA contract checks the FP8 query producer against the BF16 producer and an independent E4M3 encoder for
contiguous, paged, media and multi-lane preparation. It checks pooled FP8 bytes against BF16 pooling through the same encoder,
exact reconstructed-BF16 score controls, a double-precision score oracle, untouched poison slots and allocation
canaries. The production converter uses CUDA's non-saturating E4M3 conversion: finite values beyond the E4M3FN
overflow midpoint become NaN rather than clamping to 448, matching the observed PyTorch `float8_e4m3fn` CPU cast
controls. A production pool-path edge fixture checks signed zero, subnormal underflow, round-to-nearest-even midpoints,
maximum finite, overflow-to-NaN, infinity and NaN conversion against an independent E4M3FN codebook. The formal conversion contract compares all 65,536 BF16 encodings with an independent reference.
Direct fused/unfused pinned-vLLM GPU comparison and real checkpoint activation-range evidence remain outstanding.
CUDA documents the non-saturating E4M3 conversion mode and its overflow
behavior in the [FP8 conversion API](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html).
A nonsequential
page-table fixture executes paged pooling and scoring across a page boundary, then compares scores and selected IDs
against contiguous execution. Its production-geometry fixture crosses position 2,047 through
the first sparse-selection row at context 2,052, scores the real top-512 boundary with tied candidates, exercises
multiple score tiles and verifies expanded token IDs against an independent CPU reference. These are kernel-level
controls; they do not establish selected-ID parity with the pinned vLLM implementation or end-to-end checkpoint
behavior.

A separate synthetic continuation fixture starts from 2,049 committed tokens, writes seven speculative rows through
position 2,056, restores visibility to 2,051 after accepting two, replaces the next token's raw key, and recomputes
the newly completed pool row at 2,052. It checks that the pooled bytes, candidate scores and selected IDs match a
fresh uninterrupted pool. This exercises the QSA producer and scorer at the boundary; it does not execute the
production MTP rollback or persistent-prefix restore path and does not compare logits.

The kept-state identity now includes a versioned QSA format tag encoding the recipe, raw/query/pooled dtypes, scaling
and packing. Handover byte accounting and digest lengths distinguish raw BF16 indexer rows from pooled rows in both
the target and MTP state. At the pinned vLLM revision, MTP carries the same `attention_config` into its Qwen4 QSA
attention construction ([`mtp.py`](https://github.com/vllm-project/vllm/blob/94e26dd3dd7d6363b524c96521c78feb501bdc61/vllm/models/qwen4_exp/nvidia/mtp.py),
[`model.py`](https://github.com/vllm-project/vllm/blob/94e26dd3dd7d6363b524c96521c78feb501bdc61/vllm/models/qwen4_exp/nvidia/model.py)),
so a shared target/MTP representation descriptor follows that upstream policy. Target and drafter cache buffers,
speculative rollback, scratch and selected-block state remain separate; this does not imply that #6545 may reuse
target selections without independent equivalence evidence.

## Neighboring cache tickets

The full base commit for this rebased patch is `8d35708f9efc009194dd493fdd1ea045099f17c4`. It includes the Qwen4 shape and loader foundation; the separate #6377 full-attention NVFP4 cache work remains an integration gate.

- #6377 must be rebased in the required landing order, then the combined full-attention page geometry, allocation and
  snapshot layout must be qualified together.
- #6545's QSA selection reuse currently assumes BF16 query pointers and two-byte query offsets. Its query dispatch and
  scratch sizing must use this descriptor's `query_bytes` before FP8 Qwen4 is enabled; target and MTP selection state
  must remain distinct absent exact equivalence proof.
- #6546's drafter cache accounting must derive from this descriptor. For Qwen4, each source token averages
  `2048 B` full-attention K/V + `256 B` raw indexer key + `128 B / 4` pooled FP8 key = `2,336 B`; the BF16 pooled
  representation is `2,368 B`. The paired BF16 control omits the FP8 option.
  Snapshot sizing derives the pooled row width and ratio from the descriptor.
  The separate selective-RAM/full-persistent-snapshot admission defect in #6546 must also be corrected when integrating.

The CUDA family registers under the canonical `qwen4_exp` name that
`checkpoint_config.zig` produces for the published `qwen4_moe` checkpoint. Host tests cover that registry match, the
Qwen4-only refusal of the 125B geometry, native FP8 config recognition, NVFP4 admission and environment validation. The
rebase preserves main's Qwen4 TFQ3 and EXL3 weight-format support independently of the QSA descriptor. The supplied
checkpoint has been inspected at config level but still requires a real server load.

Every FP8 QSA prep, pool, score and conversion-test entrypoint now calls `flashnext_pdl::enter()` for the existing
opt-in PDL launch path. Runtime behavior with PDL enabled remains unqualified until the device gate runs.

`capture_qsa_vllm_reference.py` requires the exact pinned vLLM checkout and a CUDA vLLM runtime. It captures raw FP8
query and pooled-key bytes, candidate scores, selected block IDs, expanded token IDs, valid counts, cutoff/tie data,
and the observed top-k dispatch, including each call's row count and offset. The four-arm runner replays those
observed dispatch groups without flattening separate calls. It also captures full 24-head/2-KV-head/256-dimension BF16 attention inputs for
short-context boundary cases. The 29 cases include contexts on both sides of 2,052, 16K/64K/128K/256K and 1M,
exact ties, near-cutoff scores, NaN inputs, multi-row prefill, multi-request decode, and a uniform speculative batch
with both dense and sparse verification rows. Two additional cases insert actual fused or unfused producer query bytes
and pooled rows into the scoring fixtures, using the same background keys and attention inputs so producer-path
differences flow through scoring and selection. The rest of each fixture remains deterministic synthetic data. The
exporter clones logits at the actual top-k call before selection
and normalizes unused padding to negative infinity. The CUDA manifest verifier hashes producer artifacts and checks
that fused and unfused query and pooled-key scoring fixtures contain the recorded producer outputs. It rejects a dirty or wrong-revision vLLM checkout, checks the
pinned producer source hashes, and confirms Python imported the pinned QSA source. Its manifest is the
comparator's case index: the comparator checks the pinned revision, source path and digest, QSA dtype/scaling and
selection geometry, then verifies every listed fixture SHA-256 before using it. The CUDA comparator runs the production selector, including its clustered path on supported devices.
The four-arm runner combines TensorFold and vLLM scores with both selectors, records the compiled extension hash and
separate prefill/decode receipts, and runs the pinned sparse-attention kernel for each arm. TensorFold's production
paged full-attention kernel now runs for all four arms. The arm using TensorFold scores with the pinned vLLM selector
is a staged replay: first run `flashnext-select` to write TensorFold scores, run the comparator with
`--prepare-tensorfold-attention-replay` to write the pinned selector IDs, then run `flashnext-select-replay` and the
comparator again for the final report. The report records exact IDs and order, attention output bitwise equality and
per-element BF16 ULP distance; a TensorFold-to-vLLM difference above one BF16 ULP fails. All these checks remain
unexecuted until the device qualification receipt exists.
The [upstream tests](https://github.com/vllm-project/vllm/blob/94e26dd3dd7d6363b524c96521c78feb501bdc61/tests/models/qwen4_exp/test_qsa_reference.py#L745-L765)
compare selected value multisets. TensorFold's qualification gate also requires exact selector order and bitwise
downstream attention outputs, so a membership match with a different order still fails. Pinned GPU parity remains
unverified until the exporter, CUDA selector and four-arm run produce receipts.

The CUDA lifecycle command calls the production late-rollback CUDA kernel through the MTP rollback API and invokes
the production snapshot save/restore methods with real device buffers. It currently assembles synthetic Engine,
sequence, and drafter metadata rather than exercising a live serving lane. The prefix restore checks marks 2,051 and
2,052 across different nonsequential page maps and compares target raw/pooled caches and separate MTP head caches.
These are low-level device checks; they do not establish live target/MTP rollback, cancellation, lane reuse,
concurrent requests, logits, or token equivalence. Those lifecycle and released-checkpoint comparisons remain required
device gates. The FP8 score kernel is a CUDA-core implementation, not a Tensor Core path.

The device gate must compare selected block IDs with the pinned reference at Qwen4-35B geometry, including equal and
near-equal scores, the sparse-selection transition, incomplete pooled blocks, pages, multi-lane caches, prefix
restoration, and speculative acceptance/rejection across a four-token pooling boundary. The configured top-k is 512
pooled blocks (2,048 source tokens). The first sparse selection is possible at 2,052 context tokens, when 513 complete
pooled blocks exist; 2,051 remains within the dense-key limit. It must also record
teacher-forced logits/tokens, cache bytes, cold prefill, decode and concurrent-session timings against BF16. The paired
BF16 compile-time control is available, but the real-checkpoint device gates, physical-memory receipts and performance
measurements remain outstanding; no GPU result is claimed here.

## Deferred audit findings

The full-history BF16 raw-key cache remains in this patch. Replacing it with a bounded compressor ring changes the
inputs available to replay, MTP rollback, paged writes, prefix restore and persistent snapshots. The ring is therefore
a separate #6567 follow-up after those lifecycle paths have a differential gate; this patch does not claim the
potential raw-cache memory savings from the audit. #6557 scratch workspace sizing remains independently scoped.

The CUDA-core FP8 scorer remains the numerical baseline. Its single-row decode still uses the eight-row scoring tile;
a measured `R=1` specialization is a follow-up after numerical parity. A native SM120 FP8 MMA path is deferred until
scores and selected blocks match the pinned vLLM reference, including ties and near-ties. No Tensor Core speedup or
register, spill, occupancy or end-to-end performance result is claimed.
