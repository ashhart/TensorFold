//! 2-projection Ergo TFQ5 MoE CUDA launch helpers (`up_relu2`, `down_rmsnorm_sum`, and chunked driver).
const std = @import("std");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const base = @import("tfq5.zig");
const MoeLayer = @import("tfq5_moe.zig").MoeLayer;

const Stream = stream_.Stream;

/// Launches 2-projection Ergo TFQ5 MoE `up_proj` + fused `bf16(relu(f32(u))^2)` (`tfq5_moe_ergo_up_relu2_bf16_k`).
pub fn launchMoeErgoUpRelu2(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    picks: u64,
    pick_stride: u32,
    act_out: u64,
    rows: usize,
    top_k: u32,
    in_f32: bool,
    act_f32: bool,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const flags: u32 = @as(u32, @intFromBool(in_f32)) | (@as(u32, @intFromBool(act_f32)) << 2);
    const slots: u32 = @intCast(try std.math.mul(usize, rows, top_k));
    var a: launch_.Args = .{};
    a.add(l.words);
    a.add(l.scales);
    a.add(l.su_sv);
    a.add(l.metas);
    a.add(l.lut_fp16);
    a.add(x);
    a.add(picks);
    a.add(act_out);
    a.add(l.dims);
    a.add(l.inter);
    a.add(l.experts);
    a.add(top_k);
    a.add(pick_stride);
    a.add(@as(u32, @intCast(x_stride)));
    a.add(flags);
    try launch_.launch(k.moe_ergo_up_relu2, .{ .grid = .{ .x = l.inter >> 7, .y = slots }, .block = .{ .x = 256 } }, stream, &a);
}

/// Launches 2-projection Ergo TFQ MoE `down_proj` + per-expert output RMSNorm (`eps=1e-12`, BF16 rounded) +
pub fn launchMoeErgoDownRmsNormSum(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    act_in: u64,
    expert_norm_w: u64,
    picks: u64,
    pick_stride: u32,
    weights: u64,
    weight_stride: u32,
    out: u64,
    out_stride: u32,
    rows: usize,
    top_k: u32,
    eps: f32,
    act_f32: bool,
    out_f32: bool,
    norm_w_bf16: bool,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.dims > 8192 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or out_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const flags: u32 = (@as(u32, @intFromBool(out_f32)) << 1) |
        (@as(u32, @intFromBool(act_f32)) << 2) |
        (@as(u32, @intFromBool(norm_w_bf16)) << 3);
    var a: launch_.Args = .{};
    a.add(l.words);
    a.add(l.scales);
    a.add(l.su_sv);
    a.add(l.metas);
    a.add(l.lut_fp16);
    a.add(act_in);
    a.add(expert_norm_w);
    a.add(picks);
    a.add(weights);
    a.add(out);
    a.add(l.dims);
    a.add(l.inter);
    a.add(l.experts);
    a.add(top_k);
    a.add(pick_stride);
    a.add(weight_stride);
    a.add(out_stride);
    a.add(eps);
    a.add(flags);
    try launch_.launch(k.moe_ergo_down_rmsnorm_sum, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
}

/// Launches full 2-projection Ergo TFQ5 MoE (`up_relu2` -> `down_rmsnorm_sum`) using chunked `k.moe_act` scratch.
pub fn launchMoeErgo(
    k: *const base.Kernels,
    stream: Stream,
    l: MoeLayer,
    x: u64,
    x_stride: usize,
    expert_norm_w: u64,
    picks: u64,
    pick_stride: u32,
    weights: u64,
    weight_stride: u32,
    out: u64,
    out_stride: u32,
    rows: usize,
    top_k: u32,
    eps: f32,
    in_f32: bool,
    out_f32: bool,
    norm_w_bf16: bool,
) !void {
    if (rows == 0 or top_k == 0 or l.dims == 0 or l.dims > 8192 or l.inter == 0 or (l.dims % 128) != 0 or (l.inter % 128) != 0 or x_stride < l.dims or out_stride < l.dims) {
        return error.InvalidTfq5Geometry;
    }
    const act = k.moe_act orelse return error.Tfq5ScratchNotReserved;
    // Store BF16 activations (2 bytes/elem) inside `moe_act` (`moe_act_floats * 4` bytes capacity).
    const per_row_bf16 = try std.math.mul(usize, top_k, l.inter);
    const cap_bf16 = try std.math.mul(usize, k.moe_act_floats, 2);
    const cap_rows = cap_bf16 / per_row_bf16;
    if (cap_rows == 0) return error.Tfq5ScratchNotReserved;

    const in_elem: usize = if (in_f32) 4 else 2;
    const out_elem: usize = if (out_f32) 4 else 2;

    var done: usize = 0;
    while (done < rows) {
        const take: usize = @min(rows - done, cap_rows);
        const x_off = x + done * x_stride * in_elem;
        const p_off = picks + done * @as(usize, pick_stride) * 4;
        const w_off = weights + done * @as(usize, weight_stride) * 4;
        const out_off = out + done * @as(usize, out_stride) * out_elem;
        try launchMoeErgoUpRelu2(k, stream, l, x_off, x_stride, p_off, pick_stride, act.ptr, take, top_k, in_f32, false);
        try launchMoeErgoDownRmsNormSum(k, stream, l, act.ptr, expert_norm_w, p_off, pick_stride, w_off, weight_stride, out_off, out_stride, take, top_k, eps, false, out_f32, norm_w_bf16);
        done += take;
    }
}
