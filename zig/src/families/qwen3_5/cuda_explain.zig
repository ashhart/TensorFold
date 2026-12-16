//! Qwen CUDA TF_EXPLAIN reports. Callers pass the path selected by the real dispatch branch.
const std = @import("std");
const core = @import("core").explain;

pub const StoredFormat = enum(u16) { modelopt, exl3, tfq3, tfq5, bf16, affine4, affine_n, exlr8, fitq };
pub const Projection = enum {
    modelopt_prompt,
    modelopt_decode,
    exl3_prompt,
    exl3_decode,
    tfq3_prompt,
    tfq3_decode,
    tfq5_dense,
    fitq_dense,
    bf16_rows,
    int8_prompt,
    affine_prompt,
    affine_prompt_half,
    affine_prompt_many,
    affine_pair_prompt,
    affine_decode,
    affine_decode_many,
    wide_prompt,
    wide_decode,
    exl3_group,
    grouped_external,
    individual,
    exlr8_dense,
};

pub fn projection(
    path: Projection,
    format: StoredFormat,
    rows: usize,
    n: usize,
    k: usize,
    prompt: bool,
    on: bool,
    writer: ?*std.Io.Writer,
) Projection {
    if (!on) return path;
    const chosen = switch (path) {
        .modelopt_prompt => "cuda_modelopt.Linear.prompt (NVFP4 prompt GEMM)",
        .modelopt_decode => "cuda_modelopt.Linear.decode (NVFP4 lane rows)",
        .exlr8_dense => "EXLR8 FP32 rotation and fused trellis rows",
        .exl3_prompt => "EXL3 dense.prompt",
        .exl3_decode => "EXL3 dense.decode",
        .tfq3_prompt => "TFQ3 densePrompt",
        .tfq3_decode => "TFQ3 dense rows",
        .tfq5_dense => "TFQ5 dense rows",
        .fitq_dense => "FITQ dense rows",
        .bf16_rows => "BF16 denseRows tiles of at most 128 rows",
        .int8_prompt => "cuda_prompt_int8.projectRows",
        .affine_prompt => "Affine4 prompt",
        .affine_prompt_half => "Affine4 promptHalf large GB10 tile",
        .affine_prompt_many => "Affine4 promptMany fused projections",
        .affine_pair_prompt => "Affine4 projections + promptMany a/b pair",
        .affine_decode => "Affine4 verify row tiles",
        .affine_decode_many => "Affine4 verifyMany segmented row tiles",
        .wide_prompt => "AffineN prompt",
        .wide_decode => "AffineN decode row tiles",
        .exl3_group => "EXL3 dense.decodeGroup",
        .grouped_external => "cuda_group_proj.run grouped projection",
        .individual => "individual stored-format projections",
    };
    const alternatives = switch (path) {
        .exlr8_dense => "EXLR8 retains the original compressed weights and fixed FP32 chains for every row count",
        .modelopt_prompt => "lane decode: prompt has more than 16 rows, so the prompt GEMM reduces weight reads",
        .modelopt_decode => "prompt GEMM: decode or a short prompt is at most 16 rows; " ++
            "lane rows preserve decode arithmetic",
        .exl3_prompt => "EXL3 dense.decode: prompt has more than 16 rows and takes the prompt matrix path",
        .exl3_decode => "EXL3 dense.prompt: decode or a short prompt is at most 16 rows; grouped: separate selector",
        .tfq3_prompt => "TFQ3 dense rows: prompt has more than 16 rows; densePrompt uses the stored TFQ3 prompt kernel",
        .tfq3_decode => "TFQ3 densePrompt: decode or a short prompt is at most 16 rows and keeps row arithmetic",
        .tfq5_dense => "prompt/decode alternatives: the stored TFQ5 kernel owns both widths " ++
            "with its configured prefill kind",
        .fitq_dense => "prompt/decode alternatives: cuda.fitq's dense kit plans both widths per matrix",
        .bf16_rows => "quantized/grouped kernels: stored weights are BF16; 128-row tiles are the kernel's row limit",
        .int8_prompt => "BF16 affine prompt/decode: the int8 prompt admitted these rows, so no BF16 fallback was taken",
        .affine_prompt => "promptHalf: its GB10 PDL/model/n/k/rows gate did not pass; " ++
            "verify rows: prompt exceeds 16 rows",
        .affine_prompt_half => "ordinary prompt: the screened GB10 large-tile predicate passed; " ++
            "verify rows: prompt exceeds 16 rows",
        .affine_prompt_many => "individual/verifyMany: common-k affine prompt shapes passed " ++
            "the fused PDL and distinct-output gates",
        .affine_pair_prompt => "four individual prompts: rows >= 2048 and the Delta a/b shapes passed; " ++
            "qkv/z stay separate",
        .affine_decode => "prompt: this is decode or at most 16 prompt rows; " ++
            "verifyMany: single projection has no group",
        .affine_decode_many => "individual launches: shared input/k/sums and affine formats " ++
            "permit one segmented weight pass",
        .wide_prompt => "AffineN decode: prompt has more than 16 rows and takes the wide prompt kernel",
        .wide_decode => "AffineN prompt: decode or a short prompt is at most 16 rows and keeps row arithmetic",
        .exl3_group => "individual EXL3 rows: at least two groupable X3 members share one decode weight pass",
        .grouped_external => "individual projections: the registered grouped kernel accepted this stored-format shape",
        .individual => "grouped/fused alternatives: format, group count, shape, PDL, precision " ++
            "or output-alias gates failed",
    };
    const grouped = switch (path) {
        .affine_prompt_many, .affine_pair_prompt => true,
        .affine_decode_many, .exl3_group => true,
        .grouped_external, .individual => true,
        else => false,
    };
    _ = core.emit(on, .{ .group = .qwen_cuda_projection, .shape = .{
        .rows = @intCast(rows),
        .format = @backingInt(format),
        .flags = @as(u32, @intFromBool(prompt)) | (@as(u32, @intFromBool(grouped)) << 1) |
            (@as(u32, @backingInt(path)) << 2),
        .n = @intCast(n),
        .k = @intCast(k),
    } }, chosen, alternatives, writer);
    return path;
}

pub fn reportProjection(path: Projection, format: StoredFormat, rows: usize, n: usize, k: usize, prompt: bool) void {
    _ = projection(path, format, rows, n, k, prompt, core.enabled(), null);
}

pub const RouterPlan = enum { small, small_rows, ranked, ranked_rows };
pub fn router(
    plan: RouterPlan,
    rows: usize,
    pairs: usize,
    slots: usize,
    expert_count: usize,
    on: bool,
    writer: ?*std.Io.Writer,
) RouterPlan {
    if (!on) return plan;
    const chosen = switch (plan) {
        .small => "plan_kernel one-block small plan",
        .small_rows => "plan_rows one-block small plan with device row cap",
        .ranked => "plan_rank + plan_offsets + plan_scatter",
        .ranked_rows => "plan_rank_rows + plan_offsets + plan_scatter_rows",
    };
    const alternatives = switch (plan) {
        .small => "ranked plan: pairs <= 1024 fit one block; plan_rows: host row count is authoritative (params=0)",
        .small_rows => "ranked_rows: pairs <= 1024 fit one block; device row cap selects the *_rows kernel",
        .ranked => "small plan: pairs > 1024 require ranked blocks; *_rows: host row count is authoritative (params=0)",
        .ranked_rows => "small_rows: pairs > 1024 require ranked blocks; device row cap selects ranked/scatter *_rows",
    };
    _ = core.emit(on, .{ .group = .qwen_cuda_experts, .shape = .{
        .rows = @intCast(rows),
        .segments = @intCast(slots),
        .format = 16 + @as(u16, @backingInt(plan)),
        .n = @intCast(expert_count),
        .k = @intCast(pairs),
    } }, chosen, alternatives, writer);
    return plan;
}

pub fn reportRouter(plan: RouterPlan, rows: usize, pairs: usize, slots: usize, expert_count: usize) void {
    _ = router(plan, rows, pairs, slots, expert_count, core.enabled(), null);
}

pub const Experts = enum { nvfp4_prompt, nvfp4_decode, grouped_prompt, grouped_decode };
pub fn experts(
    wide: bool,
    nvfp4: bool,
    rows: usize,
    pairs: usize,
    slots: usize,
    count: usize,
    on: bool,
    writer: ?*std.Io.Writer,
) Experts {
    const path: Experts = if (nvfp4)
        (if (wide) .nvfp4_prompt else .nvfp4_decode)
    else if (wide) .grouped_prompt else .grouped_decode;
    if (!on) return path;
    const chosen = switch (path) {
        .nvfp4_prompt => "Nvfp4Experts.runFact up + runFact down_f32 (prompt tile arithmetic)",
        .nvfp4_decode => "Nvfp4Experts.run up + run down_f32 (decode arithmetic)",
        .grouped_prompt => "Grouped.prompt up + down_bf16 (wide prompt arithmetic)",
        .grouped_decode => "Grouped.decode up + down_f32 (decode arithmetic)",
    };
    const alternatives = switch (path) {
        .nvfp4_prompt => "run decode: wide prompt selects runFact tiles; " ++
            "generic Grouped.prompt: NVFP4 has its own kernels",
        .nvfp4_decode => "runFact prompt: decode width keeps run arithmetic; " ++
            "generic Grouped.decode: NVFP4 has its own kernels",
        .grouped_prompt => "Grouped.decode: wide prompt changes tiles and down arithmetic to bf16; " ++
            "NVFP4: stored format differs",
        .grouped_decode => "Grouped.prompt: decode width preserves fp32 down sums and row bits; " ++
            "NVFP4: stored format differs",
    };
    _ = core.emit(on, .{ .group = .qwen_cuda_experts, .shape = .{
        .rows = @intCast(rows),
        .segments = @intCast(slots),
        .format = @intFromBool(nvfp4),
        .flags = @intFromBool(wide),
        .n = @intCast(count),
        .k = @intCast(pairs),
    } }, chosen, alternatives, writer);
    return path;
}

pub fn reportExperts(wide: bool, nvfp4: bool, rows: usize, pairs: usize, slots: usize, count: usize) Experts {
    return experts(wide, nvfp4, rows, pairs, slots, count, core.enabled(), null);
}

pub const Recurrence = enum { prompt_chain, delta_chain, slots_1, slots_2, slots_4, slots_8, slots_16 };
pub fn recurrence(
    path: Recurrence,
    rows: usize,
    segments: usize,
    slots: u8,
    on: bool,
    writer: ?*std.Io.Writer,
) Recurrence {
    if (!on) return path;
    const chosen = switch (path) {
        .prompt_chain => "tf_gdn_prefill.chain_kernel (whole one-segment prompt)",
        .delta_chain => "gdn_chain deltaScan without record slots",
        .slots_1 => "gdn_slots_1 deltaScan record variant",
        .slots_2 => "gdn_slots_2 deltaScan record variant",
        .slots_4 => "gdn_slots_4 deltaScan record variant",
        .slots_8 => "gdn_slots_8 deltaScan record variant",
        .slots_16 => "gdn_slots_16 deltaScan record variant",
    };
    const alternatives = switch (path) {
        .prompt_chain => "deltaScan: a one-segment prompt takes the prefill chain; " ++
            "record slots: no draft snapshot schedule",
        .delta_chain => "prompt_chain: this is not a one-segment whole prompt; slots variants: record=false",
        else => "gdn_chain: record=true requires the scheduled slot kernel; other slot counts: register plan differs",
    };
    _ = core.emit(on, .{ .group = .qwen_cuda_recurrence, .shape = .{
        .rows = @intCast(rows),
        .segments = @intCast(segments),
        .format = @backingInt(path),
        .n = slots,
    } }, chosen, alternatives, writer);
    return path;
}

pub fn reportRecurrence(path: Recurrence, rows: usize, segments: usize, slots: u8) void {
    _ = recurrence(path, rows, segments, slots, core.enabled(), null);
}

pub const Attention = enum { prompt, fp8_mt2, fp8_rows, bf16_rows, bf16_all_rows, fp8_w2 };
/// Diagnostic tags go through the same selector as the launched function handles.
pub const fp8_paths = .{
    .w2whole = Attention.fp8_w2,
    .mt2_paged = Attention.fp8_mt2,
    .mt2_whole = Attention.fp8_mt2,
    .join = Attention.fp8_rows,
    .paged = Attention.fp8_rows,
    .whole = Attention.fp8_rows,
};
pub fn attention(
    path: Attention,
    rows: usize,
    segments: usize,
    paged: bool,
    join: bool,
    on: bool,
    writer: ?*std.Io.Writer,
) Attention {
    if (!on) return path;
    const chosen = switch (path) {
        .prompt => "cuda_prompt.runFrom whole-prompt tensor-core attention",
        .fp8_w2 => "fp8.attn_partial8_whole + tf_q35_attn_rows8_w2_whole + attn_merge",
        .fp8_mt2 => if (paged)
            "fp8.attn_partial + mt2.paged + attn_merge"
        else
            "fp8.attn_partial8_whole + mt2.whole + attn_merge",
        .fp8_rows => if (join)
            (if (paged)
                "fp8.attn_partial + attn_rows_join + attn_merge"
            else
                "fp8.attn_partial8_whole + attn_rows_join + attn_merge")
        else if (paged)
            "fp8.attn_partial + attn_rows + attn_merge"
        else
            "fp8.attn_partial8_whole + attn_rows8_whole + attn_merge",
        .bf16_rows => if (join)
            (if (paged)
                "bf16 attn_partial + attn_rows_join + attn_merge"
            else
                "bf16 attn_partial_whole + attn_rows_join + attn_merge")
        else if (paged)
            "bf16 attn_partial + attn_rows + attn_merge"
        else
            "bf16 attn_partial_whole + attn_rows_whole + attn_merge",
        .bf16_all_rows => if (join)
            "attn_rows_join (all rows, no partial) + attn_merge"
        else if (paged)
            "attn_rows (all rows, no partial) + attn_merge"
        else
            "attn_rows_whole (all rows, no partial) + attn_merge",
    };
    const alternatives = switch (path) {
        .prompt => "partial/rows: one-segment prompt with even GQA ratio takes whole tensor-core tiles",
        .fp8_w2 => "MT2: outside its envelope; ordinary FP8 rows: TF_QWEN_DECODE_W2 qualified whole-cache single-stream decode",
        .fp8_mt2 => "W2: only outside MT2; ordinary FP8 rows: MT2 context/row qualification passed; BF16 rows: cache storage is FP8",
        .fp8_rows => "W2: opt-in, SM, layout, rows or context not qualified; MT2: shape not marked MT2; BF16 rows: FP8 cache; " ++
            "whole prompt: not a qualified one-segment prompt",
        .bf16_rows => "all-rows: opt-in absent or one-row/prompt; FP8/MT2: BF16 cache; " ++
            "whole prompt: layout/rows did not qualify",
        .bf16_all_rows => "partial+rows: all-rows opt-in skips partial work for multi-row BF16 decode; " ++
            "FP8/MT2: BF16 cache",
    };
    _ = core.emit(on, .{ .group = .qwen_cuda_attention, .shape = .{
        .rows = @intCast(rows),
        .segments = @intCast(segments),
        .format = @backingInt(path),
        .flags = @as(u32, @intFromBool(paged)) | (@as(u32, @intFromBool(join)) << 1),
    } }, chosen, alternatives, writer);
    return path;
}

pub fn reportAttention(path: Attention, rows: usize, segments: usize, paged: bool, join: bool) void {
    _ = attention(path, rows, segments, paged, join, core.enabled(), null);
}

pub const Launch = enum { direct_prompt, direct_learning, direct_pockets, graph_capture_replay, graph_replay, direct_serial };
pub fn launch(
    path: Launch,
    rows: usize,
    segments: usize,
    slots: u8,
    flags: u32,
    on: bool,
    writer: ?*std.Io.Writer,
) Launch {
    if (!on) return path;
    const chosen = switch (path) {
        .direct_prompt => "Shape.launch direct e.body (prompt, never captured)",
        .direct_learning => "Shape.launch direct e.body (learning taps active)",
        .direct_pockets => "Shape.launch direct e.body (pocket contributions active)",
        .graph_capture_replay => "Shape.launch graph capture + instantiate + first replay",
        .graph_replay => "Shape.launch cached graph replay",
        .direct_serial => "Shape.launch direct e.body (host serial reference active)",
    };
    const alternatives = switch (path) {
        .direct_prompt => "graph capture/replay: prompt GEMM work dominates launches " ++
            "and prompt shapes are deliberately uncaptured",
        .direct_learning => "graph capture/replay: learning hooks require the direct forward path",
        .direct_pockets => "graph capture/replay: pocket contributions require the direct forward path",
        .direct_serial => "graph capture/replay: the host reference reads the device between launches",
        .graph_capture_replay => "direct: no prompt/learning/pockets exclusion; " ++
            "graph cache miss requires capture before the first replay",
        .graph_replay => "direct: no prompt/learning/pockets exclusion; capture: existing Shape.key graph is reusable",
    };
    _ = core.emit(on, .{ .group = .qwen_cuda_launch, .shape = .{
        .format = @backingInt(path),
        .rows = @intCast(rows),
        .segments = @intCast(segments),
        .flags = flags,
        .n = slots,
    } }, chosen, alternatives, writer);
    return path;
}

pub fn reportLaunch(path: Launch, rows: usize, segments: usize, slots: u8, flags: u32) void {
    _ = launch(path, rows, segments, slots, flags, core.enabled(), null);
}
