//! The DFlash2 drafter's ops between projections; its q, k heads go through `qkRope` into fp32 rows these read.

const std = @import("std");
const t = @import("types.zig");
const quant = @import("core").quant;
const Ops = @import("ops.zig").Ops;
const launches = @import("../launches/draft.zig");
const aw12 = @import("../launches/affine_wmma12.zig");
const Error = t.Error;
const Tensor = t.Tensor;

pub const head = launches.head;
pub const most_rows = launches.most_rows;
pub const dyn_conv_rms_max_d = launches.dyn_conv_rms_max_d;
pub const Segment = launches.Segment;
pub const Pass = launches.Pass;
pub const pass_most = launches.pass_most;
pub const Partials = launches.Partials;
pub const Attention = launches.Attention;

fn half(x: Tensor) Error!void {
    if (x.kind.size() != 2) return error.BadShape;
}

/// out (n, width) 16-bit = a tap ring's rows (start + i) % ring_rows, each `width` 16-bit values (taps * hidden).
pub fn gatherTaps(o: Ops, ring: u64, ring_rows: usize, start: u64, n: usize, width: usize, out: u64) Error!void {
    if (width % 2 != 0) return error.BadShape;
    try launches.gather(o.l, ring, ring_rows, start, null, n, width / 2, out, o.stream);
}

/// gatherTaps of ring rows (start + rows[i]) % ring_rows: a kept path's rows in order, at most `most_rows`.
pub fn gatherRows(o: Ops, ring: u64, ring_rows: usize, start: u64, rows: []const u32, width: usize, out: u64) Error!void {
    if (width % 2 != 0 or rows.len > most_rows) return error.BadShape;
    try launches.gather(o.l, ring, ring_rows, start, rows, rows.len, width / 2, out, o.stream);
}

/// gatherTaps of every stream of a pass in one launch (`a` its tap ring, `start` its first row, `ring` its rows).
pub fn gatherPass(o: Ops, p: Pass, width: usize, out: u64) Error!void {
    if (width % 2 != 0) return error.BadShape;
    try launches.gatherPass(o.l, p, width / 2, out, o.stream);
}

/// ringPut of every stream of a pass in one launch (`a`, `b` its layer's key and value rings, `start` its position).
pub fn ringPutPass(o: Ops, keys: u64, values: Tensor, p: Pass, width: usize, ring_rows: usize) Error!void {
    try half(values);
    try launches.ringPutPass(o.l, keys, values.ptr, @backingInt(values.kind), p, width, ring_rows, o.stream);
}

/// keys (fp32, from qkRope) and values of `rows` rows of `width` into a layer's rings at (pos0 + i) % ring_rows.
pub fn ringPut(o: Ops, keys: u64, values: Tensor, k_ring: u64, v_ring: u64, rows: usize, width: usize, pos0: u64, ring_rows: usize) Error!void {
    try half(values);
    try launches.ringPut(o.l, keys, values.ptr, @backingInt(values.kind), k_ring, v_ring, rows, width, pos0, ring_rows, o.stream);
}

/// Fused DFlash2 conv projection (4-bit affine) + dyn_conv(branch=0) -> `xin`, writing branch=1 into `dyn`.
pub fn projectDynConv(o: Ops, x: Tensor, conv_proj: quant.Projection, base: u64, xin: Tensor, rows: usize, hidden: usize, group: usize, block_rows: usize) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.draftFused() or x.kind != .bf16 or xin.kind != .bf16 or x.ptr % 16 != 0) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden % group != 0 or block_rows == 0) return null;
    const conv_groups = hidden / group;
    if (conv_groups % 16 != 0 or conv_proj.partial or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const h = switch (conv_proj.handle orelse return null) {
        .mlx => |m| m,
        .dense, .bf16 => return null,
    };
    if (h.tables == .f32 or h.words % 16 != 0 or !aw12.takes(rows, conv_proj.k, h.bits, h.group, true)) return null;
    const dyn: Tensor = .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    const kind: c_int = if (h.packed_w12) 3 else switch (h.tables) {
        .f32 => 0,
        .bf16 => 1,
        .f16 => 2,
    };
    try fs.goDynConv(o.l.r, .{
        .x = x.ptr,
        .words = h.words,
        .scale = .{ .p = h.scale, .kind = kind },
        .bias = .{ .p = h.bias, .kind = kind },
        .out = 0,
        .out16 = dyn.ptr,
        .m = @intCast(rows),
        .n = @intCast(conv_proj.n),
        .k = @intCast(conv_proj.k),
        .bits = @intCast(h.bits),
        .group = @intCast(h.group),
        .fp16 = 0,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

/// Fused prev dyn_conv(branch=1)+res->`h_out`+RMSNorm->`x_out` + next conv projection + dyn_conv(branch=0)->`xin`.
pub fn projectRmsDynConv(
    o: Ops,
    prev_x: Tensor,
    prev_dyn: Tensor,
    prev_base: u64,
    res: ?Tensor,
    norm_w: u64,
    h_out: ?Tensor,
    x_out: Tensor,
    conv_proj: quant.Projection,
    base: u64,
    xin: Tensor,
    dyn_dst: ?Tensor,
    rows: usize,
    hidden: usize,
    group: usize,
    block_rows: usize,
    eps: f32,
) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.draftFused() or o.l.draft.flags == 0) return null;
    if (prev_x.kind != .bf16 or prev_dyn.kind != .bf16 or x_out.kind != .bf16 or xin.kind != .bf16 or x_out.ptr % 16 != 0) return null;
    if (res) |r| if (r.kind != .bf16) return null;
    if (h_out) |ho| if (ho.kind != .bf16) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden == 0 or hidden > dyn_conv_rms_max_d or hidden % group != 0 or block_rows == 0) return null;
    const conv_groups = hidden / group;
    const blocks = 4 * (conv_groups / 16);
    if (conv_groups % 16 != 0 or rows > blocks or blocks > 32 or conv_proj.partial or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const ca0 = mlxArg(x_out, conv_proj, 0, rows) orelse return null;
    if (!fs.fitsRmsDynConv(o.l.r, @intCast(ca0.group), blocks, o.stream)) return null;
    const dyn: Tensor = dyn_dst orelse .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    var ca = ca0;
    ca.out16 = dyn.ptr;
    try fs.goRmsDynConv(o.l.r, ca, .{
        .x = prev_x.ptr,
        .dyn = prev_dyn.ptr,
        .base = prev_base,
        .res = if (res) |v| v.ptr else 0,
        .norm_w = norm_w,
        .h_out = if (h_out) |v| v.ptr else 0,
        .flags = o.l.draft.flags,
        .eps = eps,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

/// Fused RMSNorm(res -> x_out) + conv projection + dyn_conv(branch=0) -> xin in one launch (layer 0 entry).
pub fn rmsProjectDynConv(
    o: Ops,
    res: Tensor,
    norm_w: u64,
    x_out: Tensor,
    conv_proj: quant.Projection,
    base: u64,
    xin: Tensor,
    dyn_dst: ?Tensor,
    rows: usize,
    hidden: usize,
    group: usize,
    block_rows: usize,
    eps: f32,
) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.draftFused() or o.l.draft.flags == 0) return null;
    if (res.kind != .bf16 or x_out.kind != .bf16 or xin.kind != .bf16 or x_out.ptr % 16 != 0) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden == 0 or hidden > dyn_conv_rms_max_d or hidden % group != 0 or block_rows == 0) return null;
    const conv_groups = hidden / group;
    const blocks = 4 * (conv_groups / 16);
    if (conv_groups % 16 != 0 or rows > blocks or blocks > 32 or conv_proj.partial or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const ca0 = mlxArg(x_out, conv_proj, 0, rows) orelse return null;
    if (!fs.fitsRmsDynConv(o.l.r, @intCast(ca0.group), blocks, o.stream)) return null;
    const dyn: Tensor = dyn_dst orelse .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    var ca = ca0;
    ca.out16 = dyn.ptr;
    try fs.goRmsDynConv(o.l.r, ca, .{
        .x = 0,
        .dyn = 0,
        .base = 0,
        .res = res.ptr,
        .norm_w = norm_w,
        .h_out = 0,
        .flags = o.l.draft.flags,
        .eps = eps,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

fn mlxArg(x: Tensor, proj: quant.Projection, out_ptr: u64, rows: usize) ?@import("../launches/affine.zig").Arg {
    if (proj.partial or x.kind != .bf16 or x.ptr % 16 != 0) return null;
    const h = switch (proj.handle orelse return null) {
        .mlx => |m| m,
        .dense, .bf16 => return null,
    };
    if (h.tables == .f32 or h.words % 16 != 0 or !aw12.takes(rows, proj.k, h.bits, h.group, true)) return null;
    const kind: c_int = if (h.packed_w12) 3 else switch (h.tables) {
        .f32 => 0,
        .bf16 => 1,
        .f16 => 2,
    };
    return .{
        .x = x.ptr,
        .words = h.words,
        .scale = .{ .p = h.scale, .kind = kind },
        .bias = .{ .p = h.bias, .kind = kind },
        .out = 0,
        .out16 = out_ptr,
        .m = @intCast(rows),
        .n = @intCast(proj.n),
        .k = @intCast(proj.k),
        .bits = @intCast(h.bits),
        .group = @intCast(h.group),
        .fp16 = 0,
    };
}

/// Fused m1_n1 BF16 proj + prev dyn_conv(b1)+res+RMSNorm + conv proj + dyn_conv(b0).
pub fn projectN1RmsDynConv(
    o: Ops,
    in_x: Tensor,
    proj: quant.Projection,
    prev_dyn: Tensor,
    prev_base: u64,
    res: ?Tensor,
    norm_w: u64,
    h_out: ?Tensor,
    x_out: Tensor,
    conv_proj: quant.Projection,
    base: u64,
    xin: Tensor,
    dyn_dst: ?Tensor,
    rows: usize,
    hidden: usize,
    group: usize,
    block_rows: usize,
    eps: f32,
) Error!?Tensor {
    const fs = if (o.l.affine.wmma12) |*f| f else return null;
    if (o.prefill or o.window or !o.draftFused() or o.l.draft.flags == 0) return null;
    if (prev_dyn.kind != .bf16 or x_out.kind != .bf16 or xin.kind != .bf16 or x_out.ptr % 16 != 0) return null;
    if (res) |r| if (r.kind != .bf16) return null;
    if (h_out) |ho| if (ho.kind != .bf16) return null;
    if (rows == 0 or rows > 16 or group == 0 or hidden == 0 or hidden > dyn_conv_rms_max_d or hidden % group != 0 or block_rows == 0 or proj.n != hidden) return null;
    const conv_groups = hidden / group;
    const tail = 4 * (conv_groups / 16);
    const blocks = (hidden + 15) / 16;
    if (conv_groups % 16 != 0 or rows > tail or tail > 32 or tail > blocks or blocks > 128 or conv_proj.k != hidden or conv_proj.n != 4 * conv_groups) return null;
    const pa0 = mlxArg(in_x, proj, 0, rows) orelse return null;
    const ca0 = mlxArg(x_out, conv_proj, 0, rows) orelse return null;
    if (pa0.group != ca0.group or !fs.fitsN1RmsDynConv(o.l.r, @intCast(pa0.group), blocks, o.stream)) return null;
    const tmp_ptr = try o.arena.take(rows * hidden * 2);
    var pa = pa0;
    pa.out16 = tmp_ptr;
    const dyn: Tensor = dyn_dst orelse .{ .ptr = try o.arena.take(rows * conv_proj.n * 2), .kind = .bf16 };
    var ca = ca0;
    ca.out16 = dyn.ptr;
    try fs.goN1RmsDynConv(o.l.r, pa, ca, .{
        .x = tmp_ptr,
        .dyn = prev_dyn.ptr,
        .base = prev_base,
        .res = if (res) |v| v.ptr else 0,
        .norm_w = norm_w,
        .h_out = if (h_out) |v| v.ptr else 0,
        .flags = o.l.draft.flags,
        .eps = eps,
    }, base, xin.ptr, group, block_rows, o.stream);
    return dyn;
}

/// Fused m1_n1 BF16 proj + dyn_conv(b1)+res+RMSNorm (or plain RMSNorm when prev_dyn is null).
pub fn projectN1RmsTail(
    o: Ops,
    in_x: Tensor,
    proj: quant.Projection,
    prev_dyn: ?Tensor,
    prev_base: u64,
    res: ?Tensor,
    norm_w: u64,
    h_out: ?Tensor,
    x_out: Tensor,
    rows: usize,
    hidden: usize,
    group: usize,
    block_rows: usize,
    skip_first: bool,
    eps: f32,
) Error!bool {
    const fs = if (o.l.affine.wmma12) |*f| f else return false;
    if (o.prefill or o.window or !o.draftFused() or o.l.draft.flags == 0) return false;
    if (x_out.kind != .bf16 or rows == 0 or rows > 16 or hidden == 0 or hidden > dyn_conv_rms_max_d or proj.n != hidden) return false;
    if (prev_dyn) |pd| if (pd.kind != .bf16 or group == 0 or hidden % group != 0 or block_rows == 0) return false;
    if (res) |r| if (r.kind != .bf16) return false;
    if (h_out) |ho| if (ho.kind != .bf16) return false;
    const blocks = (hidden + 15) / 16;
    if (blocks > 128 or rows > blocks) return false;
    const pa0 = mlxArg(in_x, proj, 0, rows) orelse return false;
    if (!fs.fitsN1RmsDynConv(o.l.r, @intCast(pa0.group), blocks, o.stream)) return false;
    const tmp_ptr = try o.arena.take(rows * hidden * 2);
    var pa = pa0;
    pa.out16 = tmp_ptr;
    var ca: @import("../launches/affine.zig").Arg = std.mem.zeroes(@import("../launches/affine.zig").Arg);
    ca.x = x_out.ptr;
    try fs.goN1RmsDynConv(o.l.r, pa, ca, .{
        .x = if (prev_dyn != null) tmp_ptr else 0,
        .dyn = if (prev_dyn) |pd| pd.ptr else 0,
        .base = prev_base,
        .res = if (prev_dyn != null) (if (res) |v| v.ptr else 0) else tmp_ptr,
        .norm_w = norm_w,
        .h_out = if (h_out) |v| v.ptr else 0,
        .flags = o.l.draft.flags,
        .eps = eps,
        .pad = @intFromBool(skip_first),
    }, 0, 0, group, block_rows, o.stream);
    return true;
}

/// out = the dynamic conv's `branch` of x with the coefficients `dyn` and fp32 `base` kernel, plus `res` when given.
pub fn dynConv(o: Ops, x: Tensor, dyn: Tensor, base: u64, res: ?Tensor, out: Tensor, rows: usize, hidden: usize, group: usize, branch: usize, block_rows: usize) Error!void {
    try half(x);
    if (dyn.kind != x.kind or out.kind != x.kind) return error.BadShape;
    if (res) |r| if (r.kind != x.kind) return error.BadShape;
    const r = if (res) |v| v.ptr else 0;
    try launches.dynConv(o.l, x.ptr, dyn.ptr, base, r, out.ptr, @backingInt(x.kind), rows, hidden, group, branch, block_rows, o.stream);
}

/// out = every stream's block rows but the first (its pending token), packed: streams * (block_rows - 1) rows.
pub fn maskRows(o: Ops, x: Tensor, out: Tensor, streams: usize, hidden: usize, block_rows: usize) Error!void {
    try half(x);
    if (out.kind != x.kind) return error.BadShape;
    try launches.maskRows(o.l, x.ptr, out.ptr, streams, hidden, block_rows, o.stream);
}

/// Fused absorb K RMSNorm+RoPE and ringPut(K, V) directly into a layer's rings.
pub fn absorbKv(o: Ops, keys: Tensor, values: Tensor, k_norm: u64, pos: u64, k_ring: u64, v_ring: u64, rows: usize, kv_heads: usize, pos0: u64, ring_rows: usize, theta: f32, eps: f32) Error!void {
    try half(keys);
    if (values.kind != keys.kind) return error.BadShape;
    try launches.absorbKv(o.l, keys.ptr, values.ptr, k_norm, pos, @backingInt(keys.kind), k_ring, v_ring, rows, kv_heads, pos0, ring_rows, theta, eps, o.stream);
}

/// absorbKv of every layer over a pass's streams in one launch: `kv` rows hold each layer's keys then values.
pub fn absorbKvPass(o: Ops, kv: Tensor, k_norms: u64, pos: u64, p: Pass, layers: usize, ring_layer: usize, kv_heads: usize, ring_rows: usize, theta: f32, eps: f32) Error!void {
    try half(kv);
    try launches.absorbKvPass(o.l, kv.ptr, k_norms, pos, @backingInt(kv.kind), p, layers, ring_layer, kv_heads, ring_rows, theta, eps, o.stream);
}

/// Fused Q + K RMSNorm+RoPE into fp32 rows in one launch.
pub fn qkRope(o: Ops, q: Tensor, k: Tensor, q_norm: u64, k_norm: u64, pos: u64, q32: u64, k32: u64, rows: usize, heads: usize, kv_heads: usize, theta: f32, eps: f32) Error!void {
    try half(q);
    if (k.kind != q.kind) return error.BadShape;
    try launches.qkRope(o.l, q.ptr, k.ptr, q_norm, k_norm, pos, @backingInt(q.kind), q32, k32, rows, heads, kv_heads, theta, eps, o.stream);
}

/// Fused dynConv(+res) -> h_out + RMSNorm -> x_out (`skip_first` packs non-first rows of each block into x_out).
pub fn dynConvRms(o: Ops, x: Tensor, dyn: Tensor, base: u64, res: ?Tensor, norm_w: u64, h_out: ?Tensor, x_out: Tensor, rows: usize, hidden: usize, group: usize, branch: usize, block_rows: usize, skip_first: bool, eps: f32) Error!void {
    try half(x);
    if (dyn.kind != x.kind or x_out.kind != x.kind) return error.BadShape;
    if (res) |r| if (r.kind != x.kind) return error.BadShape;
    if (h_out) |h| if (h.kind != x.kind) return error.BadShape;
    const r = if (res) |v| v.ptr else 0;
    const h = if (h_out) |v| v.ptr else 0;
    try launches.dynConvRms(o.l, x.ptr, dyn.ptr, base, r, norm_w, h, x_out.ptr, @backingInt(x.kind), rows, hidden, group, branch, block_rows, skip_first, eps, o.stream);
}

/// qkRope of bf16 q and k (`norms` theirs) then attention in one launch; false, nothing launched, if it does not fit.
pub fn attentionRope(o: Ops, q: Tensor, k: Tensor, vb: Tensor, norms: [2]u64, pos: u64, theta: f32, eps: f32, mask: ?u64, segments: u64, at: Attention, p: Partials, out: Tensor) Error!bool {
    if (q.kind != .bf16 or k.kind != .bf16 or vb.kind != .bf16 or out.kind != .bf16) return false;
    return launches.attentionRope(o.l, q.ptr, k.ptr, vb.ptr, norms, pos, theta, eps, mask orelse 0, segments, at, p, out.ptr, o.stream);
}

/// out (rows, heads, 128) = q (fp32) over each row's ring window and block (kb fp32, vb); `mask` bits: block rows seen.
pub fn attention(o: Ops, q: u64, kb: u64, vb: Tensor, mask: ?u64, segments: u64, at: Attention, p: Partials, out: Tensor) Error!void {
    try half(vb);
    if (out.kind != vb.kind or !at.check(mask != null)) return error.BadShape;
    const kind = @backingInt(vb.kind);
    try launches.attention(o.l, q, kb, vb.ptr, mask orelse 0, segments, kind, at, p, out.ptr, o.stream);
}

/// Project BF16 `x [m, k]` through MLX `proj` directly into `out_ptr` (gfx12 wmma12); null when unsupported.
pub fn projectInto(o: Ops, x: Tensor, proj: quant.Projection, m: usize, out_ptr: u64) Error!?Tensor {
    if (!o.draftFused() or out_ptr == 0 or m == 0 or m > 64 or x.kind != .bf16 or !o.bf16 or x.ptr % 16 != 0) return null;
    if (proj.nvfp4 != null or proj.fp8 != null) return null;
    const h = switch (proj.handle orelse return null) {
        .mlx => |m_h| m_h,
        else => return null,
    };
    const fs = o.l.affine.wmma12 orelse return null;
    const kind: t.Kind = switch (h.tables) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f16 => .f16,
    };
    if (h.tables == .f32 or h.words % 16 != 0 or proj.n % 16 != 0 or !aw12.takes(m, proj.k, h.bits, h.group, true)) return null;
    const pk: c_int = if (h.packed_w12) 3 else kind.table();
    try fs.go(o.l.r, .{
        .x = x.ptr,
        .words = h.words,
        .scale = .{ .p = h.scale, .kind = pk },
        .bias = .{ .p = h.bias, .kind = pk },
        .out = 0,
        .m = @intCast(m),
        .n = @intCast(proj.n),
        .k = @intCast(proj.k),
        .bits = h.bits,
        .group = h.group,
        .fp16 = 0,
        .out16 = out_ptr,
    }, .{}, o.stream);
    return .{ .ptr = out_ptr, .kind = x.kind };
}

/// silu(x gate) * up in x's kind in one gfx12 WMMA launch for a drafter's rows; null where the tile does not take them.
pub fn projectPairSilu(o: Ops, x: Tensor, gate: quant.Projection, up: quant.Projection, m: usize) Error!?Tensor {
    const affine_launch = @import("../launches/affine.zig");
    const products = @import("project.zig");
    const g_h = switch (gate.handle orelse return null) {
        .mlx => |h| h,
        .dense, .bf16 => return null,
    };
    const u_h = switch (up.handle orelse return null) {
        .mlx => |h| h,
        .dense, .bf16 => return null,
    };
    const to_kind = struct {
        fn of(tb: quant.Tables) t.Kind {
            return switch (tb) {
                .f32 => .f32,
                .bf16 => .bf16,
                .f16 => .f16,
            };
        }
    }.of;
    const g: t.Affine = .{ .words = g_h.words, .scale = g_h.scale, .bias = g_h.bias, .tables = to_kind(g_h.tables), .n = gate.n, .k = gate.k, .bits = g_h.bits, .group = g_h.group, .partial = gate.partial, .packed_w12 = g_h.packed_w12 };
    const u: t.Affine = .{ .words = u_h.words, .scale = u_h.scale, .bias = u_h.bias, .tables = to_kind(u_h.tables), .n = up.n, .k = up.k, .bits = u_h.bits, .group = u_h.group, .partial = up.partial, .packed_w12 = u_h.packed_w12 };
    if (m > aw12.pair_rows or g.n != u.n or g.k != u.k or g.group != u.group or g.tables != u.tables or g.packed_w12 != u.packed_w12) return null;
    const fs = products.wmma12(o, x, &.{ g, u }, m) orelse return null;
    const out = try o.arena.take(m * g.n * 2);
    const kind: c_int = if (g.packed_w12) 3 else g.tables.table();
    var sides: affine_launch.StreamSides = .{ .count = 2, .out_half = 1 };
    for ([2]t.Affine{ g, u }, 0..) |w, at| {
        sides.words[at] = w.words;
        sides.scale[at] = w.scale;
        sides.bias[at] = w.bias;
        sides.out[at] = out;
        sides.n[at] = @intCast(w.n);
    }
    try fs.goPair(o.l.r, .{
        .x = x.ptr,
        .words = 0,
        .scale = .{ .p = 0, .kind = kind },
        .bias = .{ .p = 0, .kind = kind },
        .out = 0,
        .m = @intCast(m),
        .n = @intCast(g.n),
        .k = @intCast(g.k),
        .bits = @intCast(g.bits),
        .group = @intCast(g.group),
        .fp16 = 0,
    }, sides, o.stream);
    return .{ .ptr = out, .kind = x.kind };
}

test "default draft_wmma=false isolates every opt-in fused and WMMA drafter path with zero scratch" {
    var l: @import("../launches.zig").Launcher = undefined;
    l.fuse = true;
    l.draft_wmma = false;
    l.draft.flags = 0x9000;
    const fs: aw12.Functions = undefined;
    l.affine.wmma12 = fs;
    var arena = @import("../arena.zig").Arena.counting();
    const o: Ops = .{ .l = &l, .bf16 = true, .stream = null, .arena = &arena, .draft = true };
    const x: Tensor = .{ .ptr = 0x1000, .kind = .bf16 };
    const p: quant.Projection = .{ .n = 256, .k = 1024, .handle = .{ .mlx = .{ .words = 0x2000, .scale = 0x3000, .bias = 0x4000, .tables = .bf16, .bits = 4, .group = 64 } } };
    const proj: quant.Projection = .{ .n = 1024, .k = 1024, .handle = p.handle };
    const products = @import("project.zig");
    try std.testing.expect(!o.draftFused());
    try std.testing.expect(products.wmma12(o, x, &.{.{ .words = 0x2000, .scale = 0x3000, .bias = 0x4000, .tables = .bf16, .n = 1024, .k = 1024, .bits = 4, .group = 64 }}, 8) == null);
    try std.testing.expect((try projectDynConv(o, x, p, 0x5000, x, 8, 1024, 16, 8)) == null);
    try std.testing.expect((try projectRmsDynConv(o, x, x, 0x5000, x, 0x6000, x, x, p, 0x5000, x, null, 8, 1024, 16, 8, 1e-6)) == null);
    try std.testing.expect((try rmsProjectDynConv(o, x, 0x6000, x, p, 0x5000, x, null, 8, 1024, 16, 8, 1e-6)) == null);
    try std.testing.expect((try projectN1RmsDynConv(o, x, proj, x, 0x5000, x, 0x6000, x, x, p, 0x5000, x, null, 8, 1024, 16, 8, 1e-6)) == null);
    try std.testing.expect(!(try projectN1RmsTail(o, x, proj, x, 0x5000, x, 0x6000, x, x, 8, 1024, 16, 8, false, 1e-6)));
    try std.testing.expect((try projectInto(o, x, p, 8, 0x7000)) == null);
    try std.testing.expect((try projectPairSilu(o, x, p, p, 8)) == null);
    const at: Attention = .{ .rows = 8, .block_rows = 8, .heads = 16, .kv_heads = 2, .ring_rows = 64, .window = 64, .layer = 0 };
    try std.testing.expect(!(try attentionRope(o, x, x, x, .{ 0x6000, 0x6000 }, 0x6000, 10000000.0, 1e-6, null, 0x6000, at, Partials.at(0x8000, 8, 16), x)));
    try std.testing.expectEqual(@as(usize, 0), arena.peak);
}
