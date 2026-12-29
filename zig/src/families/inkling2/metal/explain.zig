//! Mini Metal selector decisions and their opt-in explanations; no device or shader imports.
const std = @import("std");
const core = @import("core").explain;
const layer_plan = @import("../plan.zig");
const loop_plan = @import("inkling2_loop_plan");
const attention_plan = @import("attention_plan.zig");
const dense_plan = @import("dense_plan.zig");

pub const Precision = layer_plan.Precision;
pub const Projection = enum { dense_mma, dense_tiled, dense };
pub const Expert = enum { tfq5, tfq3, mma, grouped, scalar };
pub const Gate = enum { mma, split, scalar };

fn denseRows(rows: u32) u32 {
    if (rows <= 1) return 1;
    if (rows <= 2) return 2;
    if (rows <= 4) return 4;
    if (rows <= 8) return 8;
    if (rows <= 16) return 16;
    return 32;
}

/// This is the production selector; explicit `on` and `writer` make host parity checks exact.
pub fn project(
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
    mma_loaded: bool,
    tiled_loaded: bool,
    on: bool,
    writer: ?*std.Io.Writer,
) Projection {
    const call: dense_plan.Call = .{ .rows = rows, .n = n, .k = k, .ldy = ldy };
    const valid = dense_plan.valid(call);
    const choice: Projection = if (mma_loaded)
        (if (dense_plan.mma(call)) .dense_mma else .dense)
    else if (tiled_loaded)
        (if (dense_plan.tiled(call)) .dense_tiled else .dense)
    else
        .dense;
    const dense_rows: u32 = if (choice != .dense) 0 else denseRows(rows);
    const flags = @as(u32, @intFromBool(mma_loaded)) |
        (@as(u32, @intFromBool(tiled_loaded)) << 1) |
        (@as(u32, @intFromBool(valid)) << 2) | (dense_rows << 8);
    const key: core.Key = .{ .group = .inkling_metal_projection, .shape = .{
        .rows = core.rowClass(rows),
        .n = n,
        .k = k,
        .flags = flags,
    } };
    const chosen = switch (choice) {
        .dense_mma => "tf_ink2_dense_mma",
        .dense_tiled => "tf_ink2_dense_tiled",
        .dense => "tf_ink2_dense_1/2/4/8/16/32",
    };
    const alternatives = switch (choice) {
        .dense_mma => "dense_tiled: not loaded without tensor units; dense: rows >= 16 and n/k/ldy are MMA-valid",
        .dense_tiled => "dense_mma: pipeline not loaded on tensor units; dense: rows >= 8 and n/k/ldy are tiled-valid",
        .dense => if (mma_loaded)
            (if (rows < 16)
                "dense_mma: rows below 16; dense_tiled: skipped whenever dense_mma is loaded"
            else
                "dense_mma: n/k/ldy invalid; dense_tiled: skipped whenever dense_mma is loaded")
        else if (tiled_loaded)
            (if (rows < 8)
                "dense_mma: pipeline not loaded; dense_tiled: rows below 8"
            else
                "dense_mma: pipeline not loaded; dense_tiled: n/k/ldy invalid")
        else
            "dense_mma/dense_tiled: pipelines not loaded; matvec fallback is the available path",
    };
    _ = core.emit(on, key, chosen, alternatives, writer);
    return choice;
}

pub fn reportProject(rows: u32, n: u32, k: u32, ldy: u32, mma_loaded: bool, tiled_loaded: bool) Projection {
    return project(rows, n, k, ldy, mma_loaded, tiled_loaded, core.enabled(), null);
}

/// Stored TFQ formats stay direct; NVFP4/MXFP8 rows use the existing 16/2-row gates.
pub fn expert(format: Precision, rows: usize, mma_loaded: bool, on: bool, writer: ?*std.Io.Writer) Expert {
    const choice: Expert = switch (format) {
        .tfq5 => .tfq5,
        .tfq3 => .tfq3,
        .nvfp4, .mxfp8 => if (mma_loaded and rows >= 16) .mma else if (rows >= 2) .grouped else .scalar,
        .exl3 => .scalar, // The existing loader rejects EXL3 before this selector is useful.
    };
    const key: core.Key = .{ .group = .inkling_metal_experts, .shape = .{
        .rows = core.rowClass(rows),
        .format = @backingInt(format),
        .flags = @as(u32, @intFromBool(mma_loaded)) | (@as(u32, @backingInt(choice)) << 1),
    } };
    const chosen = switch (choice) {
        .tfq5 => "dispatchTfq5Moe",
        .tfq3 => "tfq3_pipes.dispatch",
        .mma => "experts.group + experts.mma",
        .grouped => "experts.groupBuckets + grouped GU/down",
        .scalar => "experts.gu + direct down",
    };
    const alternatives = switch (choice) {
        .tfq5 => "NVFP4/MXFP8 alternatives: TFQ5 stored format; TFQ3: different stored format",
        .tfq3 => "NVFP4/MXFP8 alternatives: TFQ3 stored format; TFQ5: different stored format",
        .mma => "grouped/direct: MMA is loaded and rows >= 16 take the wide batched path",
        .grouped => if (mma_loaded)
            "mma: rows below 16; direct: batched rows take grouped kernels"
        else
            "mma: pipeline not loaded; direct: batched rows take grouped kernels",
        .scalar => if (format == .exl3)
            "no kernel selected: EXL3 is rejected by the Metal weight loader"
        else
            "grouped: one-row decode takes the direct path; mma: one row is below 16",
    };
    _ = core.emit(on, key, chosen, alternatives, writer);
    return choice;
}

pub fn reportExpert(format: Precision, rows: usize, mma_loaded: bool) Expert {
    return expert(format, rows, mma_loaded, core.enabled(), null);
}

pub fn gate(rows: usize, mma_loaded: bool, on: bool, writer: ?*std.Io.Writer) Gate {
    const choice: Gate = if (mma_loaded and rows >= 8) .mma else if (loop_plan.splitRows(rows)) .split else .scalar;
    const key: core.Key = .{ .group = .inkling_metal_gates, .shape = .{
        .rows = core.rowClass(rows),
        .flags = @as(u32, @intFromBool(mma_loaded)) | (@as(u32, @backingInt(choice)) << 1),
    } };
    const chosen = switch (choice) {
        .mma => "tf_inkling2_loop_gates_mma",
        .split => "tf_inkling2_loop_norm+tf_inkling2_loop_down+tf_inkling2_loop_apply",
        .scalar => "tf_inkling2_loop_gates (one launch per row)",
    };
    const alternatives = switch (choice) {
        .mma => "scalar: batched rows avoid one launch per row; split: MMA is loaded and rows >= 8",
        .split => if (mma_loaded)
            "mma: rows below 8; scalar: batched rows take the split path"
        else
            "mma: pipeline not loaded; scalar: batched rows take the split path",
        .scalar => "split: one-row decode has no split work; mma: one row is below 8",
    };
    _ = core.emit(on, key, chosen, alternatives, writer);
    return choice;
}

pub fn reportGate(rows: usize, mma_loaded: bool) Gate {
    return gate(rows, mma_loaded, core.enabled(), null);
}

/// Reports the launch already selected by `attention_plan.attend`; it does not re-plan.
pub fn attention(launch: attention_plan.Launch, rows: u32, on: bool, writer: ?*std.Io.Writer) bool {
    const chosen = switch (launch.path) {
        .decode => "tf_ink2_attn_scalar+tf_ink2_merge",
        .decode_gqa => "tf_ink2_attn_scalar_gqa+tf_ink2_merge",
        .prompt => "tf_ink2_attn_prompt+tf_ink2_merge",
        .sliding_prompt => "tf_ink2_attn_sliding_prompt+tf_ink2_merge",
    };
    const alternatives = switch (launch.path) {
        .decode => "prompt: decode row count or short-context policy chooses scalar" ++
            "; sliding_prompt: its window/GQA/rows predicate failed" ++
            "; decode_gqa: GQA packing unavailable or below its row/chunk gate",
        .decode_gqa => "decode: GQA 3:1 packing with rows >= 2 or active chunks >= 16" ++
            "; prompt/sliding_prompt: their layout predicates did not win",
        .prompt => "decode/decode_gqa: non-split global one-stream prompt avoids scalar decode" ++
            "; sliding_prompt: global layer has no sliding window",
        .sliding_prompt => "decode: multi-row sliding GQA takes prompt tiles; prompt: layer has a sliding window",
    };
    return core.emit(on, .{ .group = .inkling_metal_attention, .shape = .{
        .rows = core.rowClass(rows),
        .segments = launch.grid[2],
        .format = @backingInt(launch.path),
        .flags = launch.c0 | (launch.subs << 24),
        .n = launch.partials_rh,
        .k = launch.threads,
    } }, chosen, alternatives, writer);
}

pub fn reportAttention(launch: attention_plan.Launch, rows: u32) void {
    _ = attention(launch, rows, core.enabled(), null);
}

pub fn depth(launch: @import("decode_depth.zig").Plan, on: bool, writer: ?*std.Io.Writer) bool {
    if (!on) return false;
    var buf: [256]u8 = undefined;
    const detail = std.fmt.bufPrint(&buf, "live_keys={d}; " ++
        "prompt: one-row global decode stages shared KV once per original 1K state, then preserves both fold levels", .{launch.live_keys}) catch unreachable;
    return core.emit(on, .{ .group = .inkling_metal_attention, .shape = .{
        .rows = core.rowClass(1),
        .context = core.contextClass(launch.live_keys),
        .segments = launch.active_subs,
        .format = 4,
        .n = launch.raw_stride,
        .k = 256,
    } }, "tf_ink2_attn_depth_raw+tf_ink2_attn_depth_fold+tf_ink2_merge", detail, writer);
}

pub fn reportDepth(launch: @import("decode_depth.zig").Plan) void {
    _ = depth(launch, core.enabled(), null);
}

pub fn reportWidePrompt(launch: @import("decode_depth.zig").Plan, rows: u32) void {
    if (!core.enabled()) return;
    _ = core.emit(true, .{ .group = .inkling_metal_attention, .shape = .{
        .rows = core.rowClass(rows),
        .context = core.contextClass(launch.live_keys),
        .segments = launch.active_subs,
        .format = 4,
        .n = launch.raw_stride,
        .k = 256,
    } }, "tf_ink2_attn_prompt_m5_raw1k+tf_ink2_attn_depth_fold+tf_ink2_merge", "wide global prompt reads direct KV tiles and preserves both fold levels", null);
}

pub fn attentionSource(tensor_units: bool, on: bool, writer: ?*std.Io.Writer) bool {
    const key: core.Key = .{ .group = .inkling_metal_attention, .shape = .{
        .flags = @as(u32, @intFromBool(tensor_units)) | 2,
    } };
    const chosen = if (tensor_units) "prompt_attention source" else "prompt_attention_pre_m5 source";
    const alternatives = if (tensor_units)
        "prompt_attention_pre_m5: tensor-unit GPU takes the prompt source"
    else
        "prompt_attention: GPU has no tensor units";
    return core.emit(on, key, chosen, alternatives, writer);
}

pub fn reportAttentionSource(tensor_units: bool) void {
    _ = attentionSource(tensor_units, core.enabled(), null);
}

pub fn batched(launch: attention_plan.BatchedLaunch, on: bool, writer: ?*std.Io.Writer) bool {
    const key: core.Key = .{ .group = .inkling_metal_attention, .shape = .{
        .rows = core.rowClass(launch.total_rows),
        .segments = launch.max_chunks,
        .format = 8,
    } };
    return core.emit(
        on,
        key,
        "tf_ink2_attn_scalar_gqa_batched+tf_ink2_merge",
        "ordinary per-segment paths: all batched GQA/layout/stride gates passed",
        writer,
    );
}

pub fn reportBatched(launch: attention_plan.BatchedLaunch) void {
    _ = batched(launch, core.enabled(), null);
}

pub fn tree(launch: attention_plan.TreeLaunch, rows: u32, on: bool, writer: ?*std.Io.Writer) bool {
    const prefix = launch.global and launch.p_tile > 0;
    const key: core.Key = .{ .group = .inkling_metal_attention, .shape = .{
        .rows = core.rowClass(rows),
        .segments = launch.tail_grid[2],
        .format = @intFromBool(launch.global),
        .flags = @as(u32, @intFromBool(prefix)) | 4,
    } };
    const chosen = if (!launch.global)
        "tf_ink2_attn_scalar_tree+tf_ink2_merge"
    else if (prefix)
        "tf_ink2_attn_prompt_tree_prefix+tf_ink2_attn_prompt_tree_tail+tf_ink2_merge"
    else
        "tf_ink2_attn_prompt_tree_tail+tf_ink2_merge";
    const alternatives = if (launch.global)
        "decode_tree: global layer; ordinary paths lack parent paths; prefix requires p_tile > 0"
    else
        "prompt_tree: sliding layer; ordinary batched paths do not implement parent paths";
    return core.emit(on, key, chosen, alternatives, writer);
}

pub fn reportTree(launch: attention_plan.TreeLaunch, rows: u32) void {
    _ = tree(launch, rows, core.enabled(), null);
}

pub fn roles(rows: usize, count: usize, on: bool, writer: ?*std.Io.Writer) bool {
    return core.emit(on, .{ .group = .inkling_metal_roles, .shape = .{
        .rows = core.rowClass(rows),
        .segments = @intCast(count),
    } }, "tf_inkling2_loop_roles_norm+tf_inkling2_loop_roles_zeta+tf_inkling2_loop_roles_blend", "per-role gates: these role controllers share the fused norm, zeta and blend launches", writer);
}

pub fn reportRoles(rows: usize, count: usize) void {
    _ = roles(rows, count, core.enabled(), null);
}
