//! Reviewed switch metadata and environment-first lookup; stable leaves every existing family default intact.
pub const startup_receipt = @import("startup_receipt.zig");
pub const boot_profile = @import("boot_profile.zig");
pub const round_attribution = @import("round_attribution_options");
pub const attribution_model = @import("round_attribution.zig");
const std = @import("std");

pub const Profile = enum { stable };
pub const Class = enum { identical, arithmetic, experimental, debug };
pub const Switch = enum {
    TF_CUDA_ROUND_TRACE,
    TF_CUDA_ROUND_CONDITIONS,
    TF_CUDA_POOL_AFTER_WARMUP,
    TF_CACHE_EVICT,
    TF_QWEN_KV_PAGES,
    TF_QWEN_KV_PAGES_ALL,
    TF_QWEN_BYTEHINGE_EMBED,
    TF_QWEN_KV_SHARE,
    TF_QWEN_KV_HOST,
    TF_QWEN_REQUEST_STARTS,
    TF_QWEN_PDL,
    TF_QWEN_DECODE_W2,
    TF_QWEN_MERGE_WIDE,
    TF_QWEN_MLP_SEG,
    TF_QWEN_PROMPT_SPLITK,
    TF_QWEN_PROMPT_SPLITK_VERIFY,
    TF_QWEN_PROMPT_COOP,
    TF_QWEN_INT8_TILES,
    TF_QWEN_LAZY_SAVE,
    TF_QWEN_LAZY_SAVE_VERIFY,
    TF_QWEN_STARTS_MERGE,
    TF_GLM_REQUEST_STARTS,
    TF_KV_SHARE,
    TF_KV_PAGE_SHM,
    TF_KV_PAGE_DISK,
    TF_FLASHNEXT_KV_PAGES,
    TF_FLASHNEXT_KV_PAGES_ALL,
    TF_FLASHNEXT_STATE_PAGES,
    TF_FLASHNEXT_PENALTIES,
    TF_FLASHNEXT_LOOP_GRAPHS,
    TF_FLASHNEXT_LOOP_LATE,
    TF_KV_PAGES,
    TF_GLM_KV_HOST,
    TF_GLM_KV_HOST_SHARED,
    TF_GLM_KV_SPLIT,
    TF_GLM_PROMPT_TAIL,
    TF_GLM_GRAPHS,
    TF_GLM_INDEX_SHARE,
    TF_GLM_HOST_CACHE,
    TF_GLM_PAIR_EXPERTS,
    TF_GLM_PREFILL_OVERLAP,
    TF_GLM_INDEX_NAN,
    TF_GLM_VISION_HOST,
    TF_GLM_VISION_FUSED,
    TF_GLM_PDL,
    TF_GLM_PROMPT_STEPS,
    TF_GLM_SHARED,
    TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS,
    TENSORFOLD_HTTP_STRICT_INPUT_LIMITS,
    TENSORFOLD_KOLIBRI_KV_PAGES,
    TENSORFOLD_DORY_KV_PAGES,
    TENSORFOLD_KOLIBRI_GRAPHS,
    TENSORFOLD_DORY_GRAPHS,
    XPU_MTP,
    TENSORFOLD_XPU_MTP,
    GEMMA_DRAFT_BF16,
    TF_ANE_COLUMNS,
    TF_PROMPT_ROWS,
    TENSORFOLD_GEMMA4_KV_PAGES,
    TENSORFOLD_SPARK25_KV_PAGES,
    TENSORFOLD_GEMMA4_GRAPHS,
    TENSORFOLD_SPARK_GRAPHS,
    TENSORFOLD_LFM2_KV_PAGES,
    TENSORFOLD_LFM3_KV_PAGES,
    TF_NEMOTRON_METAL_KV_PAGES,
    TF_QWEN35_CPU_WINDOWS,
    TF_QWEN27_METAL_KV_PAGES,
    TF_QWEN35_METAL_KV_PAGES,
    TF_Q27_MTP_GPU_PICK,
    GLM_ROUTE,
    GLM_POOL,
    GLM_COPY,
    GLM_DRY,
    GLM_LAYERS,
    GLM_MTP,
    GLM_PROMPT,
    GLM_RESIDENCY,
    GLM_SPARSE_NAX,
    GLM_RANKS,
    GLM_EP_TRACE,
    GLM_WINDOWS,
    GLM_NO_WARMUP,
    GLM_ROUND_PROF,
    GEMMA_DRAFT_TRACE,
    FLASHNEXT_NO_LONE,
    FLASHNEXT_NO_RESIDENCY,
    TF_QWEN4_FAST_PROJ,
    TF_QWEN4_FUSED_ARGMAX,
    TF_QWEN4_LAZY_MAPS,
    TF_MTP_TREES,
    TF_MTP_BATCH,
    TF_NO_TREES,
    TF_MTP_PLAIN_GUARD,
    TF_LFM3_PARALLEL_REPAIR,
    slide_learn_mode,
    TF_DSV41_EXPERT_TOPP,
    TF_DSV41_NUCLEUS,
    TF_DSV41_CONTEXT,
    TF_DSV41_LAYERS,
    TF_DSV41_OWN_PREFILL,
    TF_DSV41_PREFILL_PIECES,
    TF_DSV41_SLOTS,
    TF_DSV41_POOL_TOKENS,
    TF_DSV41_KV_SPLIT,
    TF_DSV41_KV_SPLIT_UNION_MIB,
    TF_DSV41_NEEDS_POOL,
    TF_DSV41_MHC_DEFER,
    TF_DSV41_DRAFTS,
    TF_DSV41_SAMPLING,
    TF_DSV41_IMAGES,
    TF_DSV41_BIAS_VL,
    TF_DSV41_ENGRAM_DIR,
    TF_DSV41_SCHEMA_PROMPT,
    TF_DSV41_ROWS_CAP,
    TF_DSV41_TOOL_GRAMMAR,
    TF_DSV41_COPY_DRAFTER,
    TF_QWEN35_CUDA_ANCHOR,
    TF_QWEN35_CUDA_INLINE,
};
pub const Syntax = enum { count, one, auto, present, not_zero };
pub const Scope = struct { backend: []const u8, families: []const []const u8 };
pub const Member = struct {
    name: [:0]const u8,
    syntax: Syntax,
    families: ?[]const []const u8 = null,
    pub fn applies(m: Member, family: []const u8) bool {
        for (m.families orelse return true) |f| if (std.mem.eql(u8, f, family)) return true;
        return false;
    }
    pub fn differs(m: Member, raw: []const u8) bool {
        return different(m.syntax, raw);
    }
};

fn different(syntax: Syntax, raw: []const u8) bool {
    return switch (syntax) {
        .one => std.mem.eql(u8, raw, "1"),
        .count => (std.fmt.parseInt(usize, raw, 10) catch return true) != 0,
        .auto => !std.mem.eql(u8, raw, "auto"),
        .present => true,
        .not_zero => !std.mem.eql(u8, raw, "0"),
    };
}
pub const Entry = struct {
    id: Switch,
    /// A grouped row uses real member names for lookup, never its synthetic id.
    members: ?[]const Member = null,
    /// A group spanning more than one backend publishes its exact scopes here.
    scopes: ?[]const Scope = null,
    /// When present, these exact values alone differ from the family default; otherwise use syntax.
    report_values: ?[]const []const u8 = null,
    redact: bool = false,
    families: []const []const u8,
    backend: []const u8 = "cuda",
    class: Class,
    effect: []const u8,
    evidence: []const u8,
    syntax: Syntax = .count,
    stable: ?[:0]const u8 = null,
    /// Unset, the row counts as on ("1") while this switch is on: a family that turns it on by another name.
    on_with: ?Switch = null,

    pub fn name(e: Entry) [:0]const u8 {
        return @tagName(e.id);
    }

    pub fn applies(e: Entry, family: []const u8, backend: []const u8) bool {
        if (e.scopes) |scopes| {
            for (scopes) |scope| {
                if (!std.mem.eql(u8, scope.backend, backend)) continue;
                for (scope.families) |f| if (std.mem.eql(u8, f, family)) return true;
            }
            return false;
        }
        if (!std.mem.eql(u8, e.backend, backend)) return false;
        for (e.families) |f| if (std.mem.eql(u8, f, family)) return true;
        return false;
    }

    pub fn differs(e: Entry, raw: []const u8) bool {
        if (e.report_values) |values| {
            for (values) |v| if (std.mem.eql(u8, raw, v)) return true;
            return false;
        }
        return different(e.syntax, raw);
    }

    /// The row's value as served: its own when present, else "1" when `on_with`'s value (`by`) turns it on.
    pub fn served(e: Entry, own: ?[]const u8, by: ?[]const u8) ?[]const u8 {
        if (own != null or e.on_with == null) return own;
        const v = by orelse return null;
        return if (!blank(v) and different(entry(e.on_with.?).syntax, v)) "1" else null;
    }
};

const qwen: []const []const u8 = &.{ "qwen3_5", "qwen3_5_moe", "sensenova_loop" };
const nemotron: []const []const u8 = &.{ "nemotron_h", "nemotron_h_omni" };
const slide_cuda: []const []const u8 = &.{ "nemotron_h", "nemotron_h_omni", "qwen3_5" };
const flash: []const []const u8 = &.{"qwen4_exp"};
const qwen4_families: []const []const u8 = &.{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" };
const qwen4_cuda_families: []const []const u8 = &.{ "qwen4", "qwen4_text" };
const qwen4_scopes: []const Scope = &.{ .{ .backend = "cuda", .families = qwen4_cuda_families }, .{ .backend = "metal", .families = qwen4_families } };
/// GLM-5.3-Flash and full GLM-5.3 on the one GLM CUDA engine.
const glm: []const []const u8 = &.{ "glm5_next", "glm_moe_dsa" };
/// The CUDA families whose host prompt cache the generic CUDA host builds (cuda_keep_others_test.zig checks the list).
pub const cuda_cache: []const []const u8 = &.{ "nemotron_h", "nemotron_h_omni", "nemo_speechlm", "glm5_next", "glm_moe_dsa", "minimax_m3_vl", "qwen3_5", "qwen3_5_moe", "sensenova_loop", "qwen4_exp", "kolibri1", "gemma4", "gemma4_unified", "spark2_5", "dory", "lfm2_moe", "muse_spark", "hy_v4_flash", "bailing_hybrid", "ricursive", "inkling2_loop", "lfm3", "ernie5_5_moe", "nanbeige", "muse_glimmer" };

pub const entries = [_]Entry{
    .{ .id = .TF_CUDA_ROUND_TRACE, .families = &.{"qwen3_5"}, .class = .debug, .syntax = .one, .report_values = &.{"1"}, .effect = "Record complete CUDA round attribution in an instrumentation build", .evidence = "Default compiled out; device measurement pending" },
    .{ .id = .TF_CUDA_ROUND_CONDITIONS, .families = &.{"qwen3_5"}, .class = .debug, .syntax = .present, .report_values = &.{}, .effect = "Attach experimental attribution run conditions", .evidence = "Caller attestation; no device qualification" },
    .{ .id = .TF_CUDA_POOL_AFTER_WARMUP, .families = &.{"qwen3_5"}, .class = .experimental, .syntax = .one, .report_values = &.{"1"}, .effect = "Size an idle device KV pool after Qwen DFlash2 warm-up", .evidence = "Default off; host sizing checks; device capacity and token checks required" },
    .{ .id = .TF_CACHE_EVICT, .families = cuda_cache, .backend = "multiple", .scopes = &.{ .{ .backend = "cuda", .families = cuda_cache }, .{ .backend = "metal", .families = &.{ "nemotron_h", "qwen3_5", "qwen3_5_moe", "qwen4_exp", "glm5_next", "glm_moe_dsa", "minimax_m3_vl", "gemma4", "gemma4_unified", "spark2_5", "llama", "lfm2_moe", "lfm3", "lfm3_vl", "step5_vl", "kimi_k3", "kimi_k31" } }, .{ .backend = "xpu", .families = &.{ "nemotron_h", "lfm3", "qwen3_5", "gemma4" } } }, .class = .experimental, .syntax = .present, .report_values = &.{"decayed_resume"}, .effect = "Opt into bounded resume credit for RAM snapshot eviction", .evidence = "#3241; synthetic host rows gate; default main unchanged" },
    .{ .id = .TENSORFOLD_HTTP_STRICT_INPUT_LIMITS, .families = &.{"native-server"}, .backend = "native-server", .class = .experimental, .syntax = .one, .report_values = &.{"1"}, .effect = "Opt into pre-resource HTTP input limits", .evidence = "#4522; host regression; default off" },
    .{ .id = .TF_QWEN_REQUEST_STARTS, .families = qwen, .class = .arithmetic, .syntax = .one, .effect = "Opt into CUDA message-start prompt cuts", .evidence = "#1334; default-off; GB10 six-turn: resumed equals fresh, one reply differs from unset" },
    .{ .id = .TF_QWEN_PDL, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{ "0", "1" }, .effect = "Programmatic dependent launches on Qwen3.8's qmmf lanes and glue: unset, on for sm_12x alone; 0 off, 1 on from sm_90", .evidence = "SASS gate and byte-identical contract cells; #4706: GB10 tokens unchanged" },
    .{ .id = .TF_QWEN_DECODE_W2, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Decode windows of 6-10 rows over a long whole fp8 cache take a warp-per-tile attention kernel", .evidence = "#5309; default off; kernel contract cells byte-equal to tf_q35_attn_rows8; RTX 5090 tokens unchanged" },
    .{ .id = .TF_QWEN_MERGE_WIDE, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Decode attention merges give each head value its own thread instead of 8 values to a lane of one warp", .evidence = "#6161; default off; kernel contract cells byte-equal to tf_q35_attn_merge; RTX 5090 tokens unchanged" },
    .{ .id = .TF_QWEN_MLP_SEG, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Decode windows of at most 16 rows run the dense MLP gate and up projections as one segmented launch off GB10", .evidence = "#6153; default off; each member keeps its split's bits; RTX 5090 tokens unchanged" },
    .{ .id = .TF_QWEN_PROMPT_SPLITK, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Prompt chunks of at most 64 rows over an fp8 KV cache spread their keys over every SM", .evidence = "#5309; default off; kernel contract cells byte-equal to the tile kernel; RTX 5090 tokens unchanged" },
    .{ .id = .TF_QWEN_PROMPT_SPLITK_VERIFY, .families = qwen, .backend = "cuda", .class = .debug, .syntax = .one, .report_values = &.{"1"}, .effect = "Run the tile kernel beside every split or cooperative prompt chunk and stop on a differing bit", .evidence = "#5309" },
    .{ .id = .TF_QWEN_PROMPT_COOP, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Prompt chunks of 49 to 1,536 rows over an fp8 KV cache share each 16-row fold over 2 to 4 warps", .evidence = "#6036; default off; kernel contract cells byte-equal to the tile kernel" },
    .{ .id = .TF_QWEN_INT8_TILES, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Int8 prompt GEMMs take a smaller tile where the 128 x 128 grid leaves SMs idle", .evidence = "#6059; default off; kernel contract cells byte-equal to tf_w4a8_prefill" },
    .{ .id = .TF_QWEN_LAZY_SAVE, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Kept prompt states leave their key/value rows in the cache that wrote them until it rewrites them", .evidence = "#5737; default off; host test images equal the eager copy's; RTX 5090 tokens and output unchanged" },
    .{ .id = .TF_QWEN_LAZY_SAVE_VERIFY, .families = qwen, .backend = "cuda", .class = .debug, .syntax = .one, .report_values = &.{"1"}, .effect = "Copy every lazy save's rows to the host too and compare them with the cache at each restore that copied none", .evidence = "#5737" },
    .{ .id = .TF_QWEN_STARTS_MERGE, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "A prompt pass cut at message starts runs neighbouring chunks of more than 16 rows as one forward", .evidence = "#6034; default off; kept states on disk byte-equal to the unmerged pass's; RTX 5090 tokens unchanged" },
    .{ .id = .TF_GLM_REQUEST_STARTS, .families = &.{"glm5_next"}, .class = .arithmetic, .syntax = .one, .effect = "Opt into CUDA message-start prompt cuts and warm turns", .evidence = "#2396; default-off; GB10 TP=2 receipts in #2404; warm turns (#3109) keep its cuts, TP=2 check pending" },
    .{ .id = .TF_QWEN_KV_PAGES, .families = qwen, .class = .identical, .effect = "KV pool page size; memory and workload tradeoffs", .evidence = "#1357" },
    .{ .id = .TF_QWEN_KV_PAGES_ALL, .families = qwen, .class = .debug, .syntax = .one, .effect = "Put the engine's own stream on pages too", .evidence = "#1357" },
    .{ .id = .TF_QWEN_BYTEHINGE_EMBED, .families = qwen, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Pack the dense Qwen3.8-27B NVFP4 device embedding losslessly by row", .evidence = "#6073; default off; the loader verifies every packed row against the checkpoint on the GPU" },
    .{ .id = .TF_QWEN_KV_SHARE, .families = qwen, .class = .identical, .effect = "Keep prompt pages and bounded recurrent snapshots", .evidence = "#1357" },
    .{ .id = .TF_QWEN_KV_HOST, .families = qwen, .class = .identical, .syntax = .one, .effect = "Keep KV pages in mapped host memory; one stream, state runs on the device", .evidence = "#2637" },
    .{ .id = .TF_KV_PAGE_SHM, .families = glm, .backend = "cuda", .class = .identical, .effect = "GiB of prompt pages under TF_KV_SHARE that this process shows to the machine's other servers in shared memory", .evidence = "Default off pending device replay; test-shm-prefix-host and test-page-shared-host" },
    .{ .id = .TF_KV_PAGE_DISK, .families = glm, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{ "1", "rank" }, .effect = "Persist exact shared KV pages on rank zero or each local disk", .evidence = "Default off pending device replay; checked page and recurrence bytes" },
    .{ .id = .TF_KV_SHARE, .families = &.{ "gemma4", "gemma4_unified", "kolibri1", "spark2_5", "glm5_next", "glm_moe_dsa", "dory", "hy_v4_flash", "qwen4_exp" }, .class = .identical, .effect = "Keep prompt states over the core KV pool", .evidence = "#1657" },
    .{ .id = .TF_FLASHNEXT_KV_PAGES, .families = flash, .class = .experimental, .effect = "KV pool page size; no profile qualifies it yet", .evidence = "#1660" },
    .{ .id = .TF_FLASHNEXT_KV_PAGES_ALL, .families = flash, .class = .debug, .syntax = .one, .effect = "Put every stream on pool pages for checks", .evidence = "#1660" },
    .{ .id = .TF_FLASHNEXT_STATE_PAGES, .families = flash, .class = .identical, .syntax = .one, .effect = "Pool lanes keep states and draft buffers as pieces on any pages, no run", .evidence = "#2444" },
    .{ .id = .TF_FLASHNEXT_PENALTIES, .families = flash, .class = .identical, .report_values = &.{"0"}, .effect = "Presence and frequency penalties on the CUDA lanes by default; exact 0 refuses a nonzero penalty as before", .evidence = "Zero penalties stage and launch nothing; host fixtures in test-flashnext-cuda-penalties-host" },
    .{ .id = .TF_FLASHNEXT_LOOP_GRAPHS, .families = flash, .backend = "cuda", .class = .identical, .report_values = &.{"0"}, .effect = "--loop-adapter at two passes or more: verify, shared-window and rollback windows as CUDA graphs; exact 0 runs them eagerly", .evidence = "Keys add the adapter's scratch and each extra pass's Keep; host fixtures in test-flashnext-loop-graphs-host" },
    .{ .id = .TF_FLASHNEXT_LOOP_LATE, .families = flash, .backend = "cuda", .class = .identical, .report_values = &.{"0"}, .effect = "--loop-adapter at two passes or more: each extra DeltaNet slot keeps a pending-row log; exact 0 replays a partial keep", .evidence = "One GPU only; host fixtures in test-flashnext-loop-graphs-host" },
    .{ .id = .TF_KV_PAGES, .families = glm, .class = .identical, .syntax = .auto, .effect = "GLM KV pool pages; auto from two ranks with BF16, windows with FP8", .evidence = "#1322" },
    .{ .id = .TF_KV_PAGES, .families = &.{ "nemotron_h", "nemotron_h_omni" }, .class = .identical, .report_values = &.{ "0", "all" }, .effect = "Nemotron KV pool pages by default; exact 0 disables, exact all pages every stream", .evidence = "#781" },
    .{ .id = .TF_GLM_KV_HOST, .families = glm, .class = .identical, .syntax = .one, .effect = "Keep the DSA layers' latent rows on pinned host pages", .evidence = "#1795" },
    .{ .id = .TF_GLM_KV_HOST_SHARED, .families = glm, .class = .identical, .syntax = .one, .effect = "One copy of those host pages across the ranks on one host", .evidence = "#1795" },
    .{ .id = .TF_GLM_KV_SPLIT, .families = glm, .class = .identical, .report_values = &.{ "1", "on" }, .effect = "Each stream's KV pages from one rank's owner class, in two regions; a class holds a window, so fewer streams may fit", .evidence = "#2415" },
    .{ .id = .TF_GLM_PROMPT_TAIL, .families = glm, .class = .identical, .syntax = .one, .effect = "Keep a raw prompt's state at its last chunk start, from the chat states' budget", .evidence = "#2226" },
    .{ .id = .TF_GLM_GRAPHS, .families = glm, .class = .identical, .syntax = .one, .effect = "Replay verify windows as CUDA graphs on each rank", .evidence = "#1490" },
    .{ .id = .TF_GLM_INDEX_SHARE, .families = glm, .class = .identical, .report_values = &.{"0"}, .effect = "Score a decode window's index pools shared by streams over one kept prefix once a run; exact 0 disables", .evidence = "Default on unless TF_GLM_GRAPHS=1; glm-index-share-check byte-equal; set on every rank" },
    .{ .id = .TF_GLM_HOST_CACHE, .families = glm, .class = .identical, .syntax = .one, .effect = "Keep kept prompt states in pinned host memory instead of on the device", .evidence = "#2370" },
    .{ .id = .TF_GLM_VISION_HOST, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "Keep the vision tower's weights in pinned host memory, staged a unit at a time", .evidence = "#2370" },
    .{ .id = .TF_GLM_INDEX_NAN, .families = &.{ "glm5_next", "glm_moe_dsa" }, .class = .arithmetic, .effect = "preserve NaN index scores", .evidence = "test-glm-index-host and test-glm-index-emulate", .syntax = .one },
    .{ .id = .TF_GLM_PAIR_EXPERTS, .families = &.{"glm5_next"}, .class = .identical, .syntax = .one, .effect = "Route two paired CUDA prompt chunks through 128-pair NVFP4 expert items", .evidence = "paired-expert prompt path; default-off; host gates; device A/B required" },
    .{ .id = .TF_GLM_PREFILL_OVERLAP, .families = &.{"glm5_next"}, .backend = "cuda", .class = .identical, .syntax = .one, .effect = "Overlap DFlash2's final TP=2 prompt tap exchange with the final norm and head", .evidence = "KF186; default-off; host event-order gates; device A/B required" },
    .{ .id = .TF_GLM_VISION_FUSED, .families = &.{"glm5_next"}, .class = .arithmetic, .syntax = .one, .effect = "Run the vision tower's attention as vit's full-attention kernel; its sums run in another order than cuBLASLt's", .evidence = "#3614" },
    .{ .id = .TF_GLM_PDL, .families = glm, .class = .identical, .report_values = &.{"0"}, .effect = "Exact 0 turns off the forward's dependent launches", .evidence = "#2370" },
    .{ .id = .TF_GLM_PROMPT_STEPS, .families = glm, .class = .identical, .report_values = &.{"0"}, .effect = "Exact 0 runs rank 0's prompt passes whole, not in chunks", .evidence = "#2370" },
    .{ .id = .TF_GLM_SHARED, .families = glm, .class = .identical, .report_values = &.{"0"}, .effect = "Exact 0 runs each of rank 0's windows in its own forward", .evidence = "#2370" },
    .{ .id = .TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS, .families = cuda_cache, .class = .identical, .syntax = .one, .effect = "A new prompt state that fits only by evicting another conversation's is not kept", .evidence = "#2346" },
    .{ .id = .TENSORFOLD_KOLIBRI_KV_PAGES, .families = &.{"kolibri1"}, .class = .arithmetic, .report_values = &.{"0"}, .effect = "Exact 0 disables requested pool pages; other text keeps the option", .evidence = "#2370" },
    .{ .id = .TENSORFOLD_DORY_KV_PAGES, .families = &.{"dory"}, .class = .arithmetic, .syntax = .not_zero, .on_with = .TF_KV_SHARE, .effect = "Present text except exact 0 selects pool pages instead of default windows", .evidence = "#2370" },
    .{ .id = .TENSORFOLD_KOLIBRI_GRAPHS, .families = &.{ "kolibri1", "kolibri1_1" }, .class = .identical, .report_values = &.{"0"}, .effect = "Decode steps and multi-row rounds replay CUDA graphs; exact 0 runs them eagerly", .evidence = "#4884; same launches and arguments as eager" },
    .{ .id = .TENSORFOLD_DORY_GRAPHS, .families = &.{"dory"}, .class = .identical, .report_values = &.{"0"}, .effect = "Decode forwards replay CUDA graphs; exact 0 runs them eagerly", .evidence = "#1261; eager == graphs (tokens and fp32 logits)" },
    .{ .id = .GEMMA_DRAFT_BF16, .families = &.{ "gemma4", "gemma4_unified" }, .backend = "metal", .class = .debug, .report_values = &.{ "all", "fc", "self_attn.q_proj", "self_attn.k_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj" }, .effect = "Keep selected drafter stacks in stored BF16 instead of quantizing them", .evidence = "#2370" },
    .{ .id = .TF_ANE_COLUMNS, .families = &.{ "qwen3_5", "qwen4_exp" }, .backend = "metal", .class = .experimental, .effect = "FP16 Neural Engine prompt columns; exact output not qualified", .evidence = "#2370, #6467" },
    .{ .id = .TF_PROMPT_ROWS, .families = qwen, .backend = "metal", .class = .arithmetic, .syntax = .present, .effect = "Explicit prompt frame capacity and kept-state key geometry", .evidence = "#2370" },
    .{ .id = .slide_learn_mode, .families = slide_cuda, .backend = "multiple", .scopes = &.{ .{ .backend = "cuda", .families = slide_cuda }, .{ .backend = "metal", .families = nemotron } }, .members = &.{ .{ .name = "TF_SLIDE_POCKET_KEY", .syntax = .auto }, .{ .name = "TF_SLIDE_EDIT", .syntax = .present, .families = nemotron }, .{ .name = "TF_SLIDE_PROBE", .syntax = .present, .families = nemotron }, .{ .name = "TF_SLIDE_ROUTED", .syntax = .present, .families = nemotron } }, .class = .experimental, .effect = "Pocket keying and presence-selected edit, probe or routed learning modes", .evidence = "#2370" },
    .{ .id = .TENSORFOLD_GEMMA4_KV_PAGES, .families = &.{ "gemma4", "gemma4_unified" }, .class = .identical, .report_values = &.{"0"}, .effect = "Global caches lease pool pages by default; 0 keeps them linear", .evidence = "#1619" },
    .{ .id = .TENSORFOLD_SPARK25_KV_PAGES, .families = &.{"spark2_5"}, .class = .identical, .report_values = &.{"0"}, .effect = "Full caches lease pool pages by default; 0 keeps them linear", .evidence = "#1653" },
    .{ .id = .TENSORFOLD_GEMMA4_GRAPHS, .families = &.{ "gemma4", "gemma4_unified" }, .class = .identical, .report_values = &.{"0"}, .effect = "Decode forwards replay CUDA graphs; exact 0 runs them eagerly", .evidence = "#1174; replies bit-identical to eager" },
    .{ .id = .TENSORFOLD_SPARK_GRAPHS, .families = &.{"spark2_5"}, .class = .identical, .report_values = &.{"0"}, .effect = "Decode forwards replay CUDA graphs; exact 0 runs them eagerly", .evidence = "#1297; the graph replays the same decode launches" },
    .{ .id = .TENSORFOLD_LFM2_KV_PAGES, .families = &.{"lfm2_moe"}, .class = .identical, .report_values = &.{"0"}, .effect = "Attention caches lease pool pages by default; 0 keeps fixed pages a stream", .evidence = "#1503" },
    .{ .id = .TENSORFOLD_LFM3_KV_PAGES, .families = &.{"lfm3"}, .class = .identical, .report_values = &.{"0"}, .effect = "Full-attention caches lease pool pages by default; 0 keeps fixed pages a stream", .evidence = "#1508" },
    .{ .id = .XPU_MTP, .families = &.{"qwen4_exp"}, .backend = "xpu", .class = .identical, .report_values = &.{"0"}, .effect = "Exact 0 disables Flash Next's MTP drafting on XPU; unset or 1 leaves drafts to --no-drafts and --drafter", .evidence = "Strict flag (0 or 1, default on); the target verifies every draft so tokens are unchanged; host reader pins only" },
    .{ .id = .TENSORFOLD_XPU_MTP, .families = &.{"nemotron_h"}, .backend = "xpu", .class = .identical, .report_values = &.{"0"}, .effect = "Exact 0 keeps the mtp-4bit head out of the XPU Nemotron engine; unset or other text loads it when the checkpoint carries one", .evidence = "Lenient getenv reader; drafts verify greedily so tokens are unchanged; host reader pins only" },
    .{ .id = .TF_NEMOTRON_METAL_KV_PAGES, .families = &.{"nemotron_h"}, .backend = "metal", .class = .identical, .syntax = .one, .effect = "Only exact 1 puts keys and values in the core pool's pages; unset, whole caches made at open", .evidence = "#1537" },
    .{ .id = .TF_QWEN35_CPU_WINDOWS, .families = &.{"qwen3_5"}, .backend = "cpu", .class = .identical, .syntax = .one, .effect = "Only exact 1 admits verify windows of up to 16 rows once the CPU engine's exactness check passes", .evidence = "#2551" },
    .{ .id = .TF_QWEN27_METAL_KV_PAGES, .families = &.{"qwen3_5"}, .backend = "metal", .class = .arithmetic, .syntax = .one, .effect = "Only exact 1 puts the 27B's keys and values in core-pool pages; refused on Macs with tensor units", .evidence = "#2370; class until a main-against-branch token-hash run on a Mac without tensor units" },
    .{ .id = .TF_QWEN35_METAL_KV_PAGES, .families = qwen, .backend = "metal", .class = .arithmetic, .syntax = .one, .effect = "Only exact 1 puts the streams' keys and values in core-pool pages; unset, whole caches at load", .evidence = "#2370; class until a main-against-branch token-hash run" },
    .{ .id = .TF_Q27_MTP_GPU_PICK, .families = &.{"qwen3_5"}, .backend = "metal", .class = .arithmetic, .syntax = .one, .effect = "Only exact 1 fuses the 27B MTP absorb into one command buffer and picks drafts on the GPU", .evidence = "class until a draft-on against draft-off token-hash run on a Mac without tensor units" },
    .{ .id = .GLM_ROUTE, .families = &.{"glm5_next"}, .backend = "metal", .class = .identical, .report_values = &.{"0"}, .effect = "The family's cast, router and top-k launches fuse by default; a 0 value runs them separately", .evidence = "fusion changes launch grouping only; same kernels, same bits" },
    .{ .id = .GLM_POOL, .families = &.{"glm5_next"}, .backend = "metal", .class = .identical, .report_values = &.{"0"}, .effect = "Streams on one Mac share one latent pool by default; exact 0 gives each its own", .evidence = "pool layout only; model output unchanged" },
    .{ .id = .GLM_COPY, .families = &.{"glm5_next"}, .backend = "metal", .class = .identical, .effect = "Copy drafts: a round copies what followed the reply's last N+1 tokens earlier (clamped to 8); 0 or unset keeps them off", .evidence = "copied drafts still verify against the head" },
    .{ .id = .GLM_DRY, .families = &.{"glm5_next"}, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: the load stops at DryRun before weights map", .evidence = "load probe; no serving output" },
    .{ .id = .GLM_LAYERS, .families = &.{"glm5_next"}, .backend = "metal", .class = .experimental, .syntax = .present, .effect = "Present: load only the first N layers; a bad count fails the load", .evidence = "subset loads are fixture and depth probes" },
    .{ .id = .GLM_MTP, .families = &.{"glm5_next"}, .backend = "metal", .class = .identical, .report_values = &.{"0"}, .effect = "The MTP head and its drafts are the default; a 0 value drops the head, plain decode only", .evidence = "drafts still verify; no head means no drafts to compare" },
    .{ .id = .GLM_PROMPT, .families = &.{"glm5_next"}, .backend = "metal", .class = .identical, .report_values = &.{"0"}, .effect = "Chunked prompt rows are the default; a 0 value runs the prompt unchunked", .evidence = "chunking is a grid split of the same kernels; same rows, same bits" },
    .{ .id = .GLM_RESIDENCY, .families = &.{"glm5_next"}, .backend = "metal", .class = .identical, .report_values = &.{"0"}, .effect = "Eligible buffers stay resident by default; exact 0 keeps the shared policy off; other values refuse the load", .evidence = "residency changes buffer lifetime only; model output unchanged" },
    .{ .id = .GLM_SPARSE_NAX, .families = &.{"glm5_next"}, .backend = "metal", .class = .arithmetic, .report_values = &.{"0"}, .effect = "The prompt's sparse MLA runs on the tensor units by default; a 0 value takes the row kernel", .evidence = "different kernel, different accumulation; class until a token-hash run" },
    .{ .id = .GLM_RANKS, .families = &.{"glm5_next"}, .backend = "metal", .class = .debug, .report_values = &.{"1"}, .effect = "Exact 1 logs the EP rank table at load", .evidence = "log switch; forced off under TP2" },
    .{ .id = .GLM_EP_TRACE, .families = &.{"glm5_next"}, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: trace the two-Mac expert-parallel link", .evidence = "trace switch on the EP path" },
    .{ .id = .GLM_WINDOWS, .families = &.{"glm5_next"}, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: log the decode windows' rows and picks", .evidence = "log switch" },
    .{ .id = .GLM_NO_WARMUP, .families = &.{"glm5_next"}, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: skip the load-time warmup prefill", .evidence = "startup probe; serving unchanged" },
    .{ .id = .GLM_ROUND_PROF, .families = &.{"glm5_next"}, .backend = "metal", .class = .debug, .report_values = &.{"1"}, .effect = "Exact 1 logs a verify-window summary when streams end", .evidence = "log switch; other values refuse the name" },
    .{ .id = .GEMMA_DRAFT_TRACE, .families = &.{ "gemma4", "gemma4_unified" }, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: log each hold's anchor, depth and drafts on stderr", .evidence = "trace switch" },
    .{ .id = .FLASHNEXT_NO_LONE, .families = &.{"qwen4_exp"}, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: keep the lone-stream lane off", .evidence = "scheduling probe; serving output unchanged" },
    .{ .id = .FLASHNEXT_NO_RESIDENCY, .families = &.{"qwen4_exp"}, .backend = "metal", .class = .debug, .syntax = .present, .effect = "Present: skip holding the model's memory resident", .evidence = "residency probe; serving output unchanged" },
    .{ .id = .TF_QWEN4_FAST_PROJ, .families = qwen4_families, .backend = "multiple", .scopes = qwen4_scopes, .class = .identical, .report_values = &.{"1"}, .effect = "Exact 1 runs the vectorized weight-only projections; unset keeps the plain ones", .evidence = "documented bit-for-bit arithmetic order on Metal and CUDA" },
    .{ .id = .TF_QWEN4_FAST_PROJ, .families = &.{ "qwen4_moe", "qwen4_moe_text" }, .backend = "cuda", .class = .identical, .syntax = .auto, .report_values = &.{ "0", "1" }, .effect = "When unset, auto selects the fast path for Qwen4 UTQ checkpoints and for aligned BF16 K>=512 projections at M=1 or target verification M=2..16 on qualified GB10 FP8 Qwen4-35B-A3B runs with fast symbols available. Exact 0 forces scalar projections. Exact 1 requires the fast path in strict mode", .evidence = "documented bit-for-bit arithmetic order on CUDA" },
    .{ .id = .TF_QWEN4_FUSED_ARGMAX, .families = qwen4_families, .backend = "multiple", .scopes = qwen4_scopes, .class = .identical, .report_values = &.{"1"}, .effect = "Exact 1 fuses the BF16 LM head with exact greedy argmax; unset keeps the separate launches", .evidence = "documented exact argmax; full logits never written" },
    .{ .id = .TF_QWEN4_LAZY_MAPS, .families = qwen4_families, .backend = "multiple", .scopes = qwen4_scopes, .class = .identical, .report_values = &.{"1"}, .effect = "Exact 1 maps each checkpoint tensor on first use; unset maps every shard whole (iOS defaults on)", .evidence = "mapping strategy only; documented same rows, weights and tokens" },
    .{ .id = .TF_MTP_TREES, .families = &.{ "qwen3_5", "qwen3_5_moe" }, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Only exact 1 drafts as a verified tree instead of one chain; unset keeps chains", .evidence = "every drafted token still verifies against the target" },
    .{ .id = .TF_MTP_BATCH, .families = &.{ "qwen3_5", "qwen3_5_moe", "sensenova_loop" }, .backend = "cuda", .class = .identical, .report_values = &.{"0"}, .effect = "Draft forwards batch across streams by default; exact 0 keeps one stream at a time", .evidence = "batching shares launches; verified output is unchanged" },
    .{ .id = .TF_NO_TREES, .families = &.{ "qwen3_5", "qwen3_5_moe" }, .backend = "cuda", .class = .identical, .syntax = .one, .report_values = &.{"1"}, .effect = "Only exact 1 keeps the CUDA drafter to chains for comparison; retains precedence over TF_DRAFT_NODES", .evidence = "comparison knob; verified output is unchanged" },
    .{ .id = .TF_MTP_PLAIN_GUARD, .families = &.{"sensenova_loop"}, .backend = "metal", .class = .identical, .report_values = &.{"0"}, .effect = "A plain-round fallback runs alongside MTP by default; exact 0 drops it", .evidence = "fallback scheduling only; emitted tokens still verify" },
    .{ .id = .TF_LFM3_PARALLEL_REPAIR, .families = &.{"lfm3"}, .backend = "metal", .class = .identical, .syntax = .one, .effect = "Only exact 1 parallelizes LFM3's exact range repair; unset keeps inline replay", .evidence = "KF14; default off; Metal two-path byte gate required" },
    .{ .id = .TF_DSV41_EXPERT_TOPP, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Expert top-p routing mass", .evidence = "#2370" },
    .{ .id = .TF_DSV41_NUCLEUS, .families = &.{"deepseek_v41"}, .class = .arithmetic, .syntax = .present, .effect = "Nucleus candidate count", .evidence = "#2370" },
    .{ .id = .TF_DSV41_CONTEXT, .families = &.{"deepseek_v41"}, .class = .arithmetic, .syntax = .present, .effect = "Slot position limit", .evidence = "#2370" },
    .{ .id = .TF_DSV41_LAYERS, .families = &.{"deepseek_v41"}, .class = .debug, .syntax = .present, .effect = "Loaded backbone layer subset", .evidence = "#2370" },
    .{ .id = .TF_DSV41_OWN_PREFILL, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Prompt prefill program; ranks must agree", .evidence = "#2370" },
    .{ .id = .TF_DSV41_PREFILL_PIECES, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Host prompt-piece scheduler", .evidence = "#2370" },
    .{ .id = .TF_DSV41_SLOTS, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Live serving slots", .evidence = "#2370" },
    .{ .id = .TF_DSV41_POOL_TOKENS, .families = &.{"deepseek_v41"}, .class = .arithmetic, .syntax = .present, .effect = "Paged pool token capacity", .evidence = "#2370" },
    .{ .id = .TF_DSV41_KV_SPLIT, .families = &.{"deepseek_v41"}, .class = .arithmetic, .syntax = .present, .effect = "Split ownership of pool rows", .evidence = "#2370" },
    .{ .id = .TF_DSV41_KV_SPLIT_UNION_MIB, .families = &.{"deepseek_v41"}, .class = .arithmetic, .syntax = .present, .effect = "Split pool union capacity", .evidence = "#2370" },
    .{ .id = .TF_DSV41_NEEDS_POOL, .families = &.{"deepseek_v41"}, .class = .debug, .syntax = .present, .effect = "Force pool geometry in the AOT asset planner only", .evidence = "#2370" },
    .{ .id = .TF_DSV41_MHC_DEFER, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Deferred mHC coefficient launches", .evidence = "#2370" },
    .{ .id = .TF_DSV41_DRAFTS, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "DSpark drafting policy", .evidence = "#2370" },
    .{ .id = .TF_DSV41_SAMPLING, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Device sampler", .evidence = "#2370" },
    .{ .id = .TF_DSV41_IMAGES, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Native image segments in the AOT plan", .evidence = "#2370" },
    .{ .id = .TF_DSV41_BIAS_VL, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Vision-bias calls in the AOT plan", .evidence = "#2370" },
    .{ .id = .TF_DSV41_ENGRAM_DIR, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .redact = true, .effect = "Real Engram rows instead of synthetic rows", .evidence = "#2370" },
    .{ .id = .TF_DSV41_SCHEMA_PROMPT, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Response schema in the encoded prompt", .evidence = "#2370" },
    .{ .id = .TF_DSV41_ROWS_CAP, .families = &.{"deepseek_v41"}, .class = .arithmetic, .syntax = .present, .effect = "Rows in each forward bucket", .evidence = "#2370" },
    .{ .id = .TF_DSV41_TOOL_GRAMMAR, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Legacy alias of the server-wide auto-tool grammar policy", .evidence = "#2370" },
    .{ .id = .TF_DSV41_COPY_DRAFTER, .families = &.{"deepseek_v41"}, .class = .experimental, .syntax = .present, .effect = "Adaptive suffix copy drafting in the lookup planner", .evidence = "#2638" },
    .{ .id = .TF_QWEN35_CUDA_ANCHOR, .families = qwen, .class = .arithmetic, .syntax = .one, .effect = "One aligned suffix checkpoint on eligible in-memory CUDA prompts", .evidence = "Experimental; disabled by default; requires request starts and tail retention" },
    .{ .id = .TF_QWEN35_CUDA_INLINE, .families = qwen, .class = .arithmetic, .syntax = .one, .effect = "Keep a CUDA suffix checkpoint within a single ModelOpt prefill", .evidence = "Experimental and disabled by default. Requires aligned suffix checkpoints" },
};

comptime {
    @setEvalBranchQuota(40000);
    for (std.enums.values(Switch)) |id| {
        var found = false;
        for (entries) |e| if (e.id == id) {
            found = true;
        };
        if (!found) @compileError("Every profile switch needs a registry entry");
    }
    for (entries, 0..) |e, i| {
        if (e.stable != null) @compileError("The stable foundation must not supply new switch defaults");
        for (entries[0..i]) |previous| {
            if (previous.id != e.id) continue;
            for (e.families) |family| for ([_][]const u8{ "cuda", "metal", "hip", "xpu" }) |backend| {
                if (e.applies(family, backend) and previous.applies(family, backend))
                    @compileError("Profile switch rows must have disjoint family/backend scopes");
            };
        }
    }
}

/// Rows for one variable share its lookup and stable default; reporting uses each row's family/backend scope.
pub fn entry(id: Switch) Entry {
    for (entries) |e| if (e.id == id) return e;
    unreachable;
}

/// A present environment value wins byte for byte, even empty, zero, or invalid for the family's parser.
pub fn resolve(profile: Profile, id: Switch, environment: ?[:0]const u8) ?[:0]const u8 {
    if (environment) |v| return v;
    return switch (profile) {
        .stable => entry(id).stable,
    };
}

/// The only served profile is stable; no global setting or environment mutation is needed to select it.
pub inline fn get(comptime id: Switch) ?[:0]const u8 {
    return value(.stable, id);
}

pub fn localPageDisk() bool {
    return std.mem.eql(u8, get(.TF_KV_PAGE_DISK) orelse "", "rank");
}

/// Whether GLM's paged prompt store has a tier, in files or shared memory: both name pages by checkpoint content.
pub fn pageTier() bool {
    return localPageDisk() or std.mem.eql(u8, get(.TF_KV_PAGE_DISK) orelse "", "1") or (std.fmt.parseInt(u16, given(.TF_KV_PAGE_SHM) orelse "0", 10) catch 0) > 0;
}

/// `get` for a reader that parses the text: empty or whitespace-only text reads as unset (`docs/environment.md`).
pub inline fn given(comptime id: Switch) ?[:0]const u8 {
    const v = get(id) orelse return null;
    return if (blank(v)) resolve(.stable, id, null) else v;
}

/// Empty or whitespace-only text, which a parsing reader takes as unset.
fn blank(v: []const u8) bool {
    return std.mem.trim(u8, v, " \t\r\n").len == 0;
}

/// One switch's value for a profile chosen at runtime: the same environment-first rule as `get`.
pub fn value(profile: Profile, id: Switch) ?[:0]const u8 {
    if (entry(id).members != null) return null;
    const raw = std.c.getenv(entry(id).name());
    return resolve(profile, id, if (raw) |v| std.mem.span(v) else null);
}

/// The registry row a switch's environment name belongs to; null for a name the table does not cover.
pub fn registered(name: []const u8) ?Switch {
    inline for (@typeInfo(Switch).@"enum".field_names, @typeInfo(Switch).@"enum".field_values) |n, v| {
        if (!std.mem.eql(u8, n, "slide_learn_mode") and std.mem.eql(u8, name, n)) return @fromBackingInt(@intCast(v));
    }
    for (entry(.slide_learn_mode).members.?) |member|
        if (std.mem.eql(u8, name, member.name)) return .slide_learn_mode;
    return null;
}

/// A runtime name lookup: a registered switch resolves through the profile, any other name through libc as before.
pub fn lookup(name: [:0]const u8) ?[:0]const u8 {
    const raw = if (std.c.getenv(name)) |v| std.mem.span(v) else null;
    if (registered(name)) |id| return resolve(.stable, id, raw);
    return raw;
}

test {
    _ = @import("profile_test.zig");
    _ = boot_profile;
}
