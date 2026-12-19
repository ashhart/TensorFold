//! Pre-allocation geometry and byte-capacity checks for routed SwiGLU MoE expert tensors.
const std = @import("std");
const st = @import("safetensors.zig");
const weights = @import("weights.zig");

const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const qk_gs = weights.qk_gs;
const qk_nt = weights.qk_nt;

fn requireElems(t: st.Tensor, want: usize) !void {
    if ((t.checkedElemCount() catch return error.InvalidCheckpoint) != want) return error.InvalidCheckpoint;
    const need_bytes = std.math.mul(usize, want, t.dtype.byteSize()) catch return error.InvalidCheckpoint;
    if (t.bytes.len != need_bytes) return error.InvalidCheckpoint;
}

fn isSbDType(dt: st.DType) bool {
    return dt == .bf16 or dt == .f16 or dt == .f32;
}

const QuantGeom = struct { bits: u8, gs: u16, sbd_is_bf16: bool };

fn checkQuantHeader(w: st.Tensor, s: st.Tensor, rows: usize, cols: usize) !QuantGeom {
    if (rows == 0 or cols == 0) return error.InvalidCheckpoint;
    if (!isSbDType(s.dtype) or s.rank == 0) return error.InvalidCheckpoint;
    const groups = s.shape[s.rank - 1];
    if (groups == 0) return error.InvalidCheckpoint;
    const gs_val = cols / groups;
    if (gs_val == 0 or gs_val > std.math.maxInt(u16)) return error.InvalidCheckpoint;
    const row_words_denom = std.math.mul(usize, rows, 4) catch return error.InvalidCheckpoint;
    if (row_words_denom == 0 or w.bytes.len < row_words_denom or w.bytes.len % row_words_denom != 0) {
        return error.InvalidCheckpoint;
    }
    const words_per_row = w.bytes.len / row_words_denom;
    const bit_num = std.math.mul(usize, words_per_row, 32) catch return error.InvalidCheckpoint;
    const bits_val = bit_num / cols;
    if (bits_val == 0 or bits_val > std.math.maxInt(u8)) return error.InvalidCheckpoint;
    return .{
        .bits = @intCast(bits_val),
        .gs = @intCast(gs_val),
        .sbd_is_bf16 = (s.dtype == .bf16),
    };
}

fn checkQk4Capacity(w: st.Tensor, s: st.Tensor, b: st.Tensor, rows: usize, k: usize) !void {
    if (k % 2 != 0 or k % qk_gs != 0) return error.InvalidCheckpoint;
    const groups = k / qk_gs;
    const need_w = std.math.mul(usize, rows, k / 2) catch return error.InvalidCheckpoint;
    const need_sb = std.math.mul(usize, std.math.mul(usize, rows, groups) catch return error.InvalidCheckpoint, 2) catch return error.InvalidCheckpoint;
    if (w.bytes.len < need_w or s.bytes.len < need_sb or b.bytes.len < need_sb) return error.InvalidCheckpoint;
    if (s.bytes.len % 2 != 0 or b.bytes.len % 2 != 0) return error.InvalidCheckpoint;
}

/// Refuses malformed, zero-dimension, mismatched, or under-sized routed MoE sources before allocating.
pub fn checkRoutedSources(
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    moe_pfx: []const u8,
    E: usize,
    I: usize,
    H: usize,
) !void {
    if (E == 0 or I == 0 or H == 0) return error.InvalidCheckpoint;
    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    const ih = std.math.mul(usize, I, H) catch return error.InvalidCheckpoint;
    const e_ih = std.math.mul(usize, E, ih) catch return error.InvalidCheckpoint;
    const sw_key = std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.weight", .{moe_pfx}) catch return error.NameTooLong;
    if (getLayerOpt(ckpt, &nb, prefix, li, sw_key)) |sw_gw| {
        const sw_uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_gs = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_gb = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_us = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ub = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ds = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_db = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        if (sw_gs != null and sw_gb != null and sw_us != null and sw_ub != null and sw_ds != null and sw_db != null) {
            const e_i = std.math.mul(usize, E, I) catch return error.InvalidCheckpoint;
            const e_h = std.math.mul(usize, E, H) catch return error.InvalidCheckpoint;
            const g = try checkQuantHeader(sw_gw, sw_gs.?, e_i, H);
            _ = try checkQuantHeader(sw_dw, sw_ds.?, e_h, I);
            if (!isSbDType(sw_gb.?.dtype) or !isSbDType(sw_us.?.dtype) or !isSbDType(sw_ub.?.dtype) or !isSbDType(sw_db.?.dtype)) {
                return error.InvalidCheckpoint;
            }
            if (sw_uw.bytes.len != sw_gw.bytes.len or sw_gb.?.bytes.len != sw_gs.?.bytes.len or
                sw_us.?.bytes.len != sw_gs.?.bytes.len or sw_ub.?.bytes.len != sw_gs.?.bytes.len or
                sw_db.?.bytes.len != sw_ds.?.bytes.len)
            {
                return error.InvalidCheckpoint;
            }
            if (sw_gw.bytes.len % E != 0 or sw_gs.?.bytes.len % E != 0 or sw_dw.bytes.len % E != 0 or sw_ds.?.bytes.len % E != 0) {
                return error.InvalidCheckpoint;
            }
            if (g.bits == 4 and g.gs == 64 and g.sbd_is_bf16 and I % qk_nt == 0 and H % qk_gs == 0 and H % qk_nt == 0 and I % qk_gs == 0) {
                try checkQk4Capacity(sw_gw, sw_gs.?, sw_gb.?, e_i, H);
                try checkQk4Capacity(sw_uw, sw_us.?, sw_ub.?, e_i, H);
                try checkQk4Capacity(sw_dw, sw_ds.?, sw_db.?, e_h, I);
            }
            return;
        }
        try requireElems(sw_gw, e_ih);
        try requireElems(sw_uw, e_ih);
        try requireElems(sw_dw, e_ih);
        return;
    }
    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.experts.gate_up_proj")) |gu| {
        const dn = try getLayer(ckpt, &nb, prefix, li, "mlp.experts.down_proj");
        if (dn.dtype != gu.dtype or (gu.dtype != .bf16 and gu.dtype != .f16 and gu.dtype != .f32)) return error.InvalidCheckpoint;
        try requireElems(gu, std.math.mul(usize, 2, e_ih) catch return error.InvalidCheckpoint);
        return requireElems(dn, e_ih);
    }
    const mixtral = (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.experts.0.w1.weight") != null) or
        (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.experts.0.w1.weight") != null);
    const names: [3][]const u8 = if (mixtral) .{ "w1", "w3", "w2" } else .{ "gate_proj", "up_proj", "down_proj" };
    var e0: [2][3]?st.Tensor = undefined;
    for ([_]usize{ 0, 2 }, 0..) |j, r| for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |kind, x| {
        const key = std.fmt.bufPrint(&b1, "{s}experts.0.{s}.{s}", .{ moe_pfx, names[j], kind }) catch return error.NameTooLong;
        e0[r][x] = getLayerOpt(ckpt, &nb, prefix, li, key);
    };
    const affine = e0[0][1] != null and e0[0][2] != null and e0[1][1] != null;
    var qg: QuantGeom = .{ .bits = 0, .gs = 0, .sbd_is_bf16 = false };
    if (affine) {
        const gw0 = e0[0][0] orelse return error.InvalidCheckpoint;
        const dw0 = e0[1][0] orelse return error.InvalidCheckpoint;
        qg = try checkQuantHeader(gw0, e0[0][1].?, I, H);
        _ = try checkQuantHeader(dw0, e0[1][1].?, H, I);
    }
    const qk4_c = affine and qg.bits == 4 and qg.gs == 64 and qg.sbd_is_bf16 and
        I % qk_nt == 0 and H % qk_gs == 0 and H % qk_nt == 0 and I % qk_gs == 0;
    for (0..E) |e| for (names, 0..) |name, j| {
        if (!affine) {
            const key = std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, name }) catch return error.NameTooLong;
            try requireElems(try getLayer(ckpt, &nb, prefix, li, key), ih);
            continue;
        }
        const wt = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, name }) catch return error.NameTooLong);
        const st_t = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, name }) catch return error.NameTooLong);
        const bt = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, name }) catch return error.NameTooLong);
        const want_w = e0[j / 2][0] orelse return error.InvalidCheckpoint;
        const want_s = e0[j / 2][1] orelse return error.InvalidCheckpoint;
        if (wt.bytes.len != want_w.bytes.len or st_t.bytes.len != want_s.bytes.len or bt.bytes.len != want_s.bytes.len) {
            return error.InvalidCheckpoint;
        }
        if (!isSbDType(st_t.dtype) or !isSbDType(bt.dtype)) return error.InvalidCheckpoint;
        if (qk4_c) try checkQk4Capacity(wt, st_t, bt, if (j == 2) H else I, if (j == 2) I else H);
    };
}
