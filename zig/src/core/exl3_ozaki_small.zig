//! Exact int64/int96 small-row EXL3 mul1 kernels (h8/h10/h12) with zero-extra-barrier fused fixup epilogues.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const x3 = @import("exl3_projection.zig");
pub const small_batch = @import("exl3_ozaki_small_batch.zig");
pub const small_pre = @import("exl3_ozaki_small_pre.zig");

pub const Matrix = x3.Matrix;
pub const View = x3.View;
pub const Group = enum(u8) { r1 = 1, r2 = 2, r4 = 4 };
// Exact int64 bound: 16384 * 2^30 * 452608 = 7.96e18 < INT64_MAX (9.22e18, 13.7% margin).
pub const max_k: usize = 16384;
pub const narrow_max_n: usize = 16384;
pub const max_wave_slots: usize = 8;
const max_rows_per_launch: u32 = 4096;
const slot_u32s: usize = 4100;
const slot_bytes: usize = slot_u32s * 4;

pub const Args = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    su_signs: u32,
    epoch: u32,
    x_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const OutArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    epoch: u32,
    pad: u32 = 0,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const FixArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    halves: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32,
    output_f32: u32,
    row_stride: u32,
    epoch: u32,
    x_stride: u64,
    y_stride: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const SwigluArgs = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    g_halves: u32,
    u_halves: u32,
    g_su_signs: u32,
    u_su_signs: u32,
    g_sv_signs: u32,
    u_sv_signs: u32,
    g_has_bias: u32,
    u_has_bias: u32,
    g_ep: u32,
    u_ep: u32,
    limit: f32,
    x_stride: u64,
    y_stride: u64,
    g_tk: u64,
    g_tn: u64,
    u_tk: u64,
    u_tn: u64,
};

comptime {
    if (@sizeOf(Args) != 48 or @sizeOf(OutArgs) != 72 or @sizeOf(FixArgs) != 72 or @sizeOf(SwigluArgs) != 104)
        @compileError("ozaki small host ABI");
}

const State = struct { epoch: u32 = 0, shared_ep: [2]u32 = .{ 0, 0 } };

fn widthIndex(halves: u16) ?usize {
    return switch (halves) {
        8 => 0,
        10 => 1,
        12 => 2,
        else => null,
    };
}

fn groupIndex(which: Group) usize {
    return switch (which) {
        .r1 => 0,
        .r2 => 1,
        .r4 => 2,
    };
}

pub const Pipelines = struct {
    r: [3][3]mtl.Pipeline,
    out: [3][3]mtl.Pipeline,
    sums_fixup: mtl.Pipeline,
    out_fixup: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    swiglu: mtl.Pipeline,
    batch: small_batch.Pipelines,
    pre: small_pre.Pipelines,
    mul1_w_int: mtl.Buffer,
    fix_buf: mtl.Buffer,
    cum_fixup: mtl.Buffer,
    state: *State,

    pub fn load(device: mtl.Device) !Pipelines {
        return loadSource(device, sources.ozaki_int8 ++ sources.ozaki_small);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const r_names = [3][3][:0]const u8{
            .{ "tf_ozaki_small_r1_h8", "tf_ozaki_small_r2_h8", "tf_ozaki_small_r4_h8" },
            .{ "tf_ozaki_small_r1_h10", "tf_ozaki_small_r2_h10", "tf_ozaki_small_r4_h10" },
            .{ "tf_ozaki_small_r1_h12", "tf_ozaki_small_r2_h12", "tf_ozaki_small_r4_h12" },
        };
        const o_names = [3][3][:0]const u8{
            .{ "tf_ozaki_small_out_r1_h8", "tf_ozaki_small_out_r2_h8", "tf_ozaki_small_out_r4_h8" },
            .{ "tf_ozaki_small_out_r1_h10", "tf_ozaki_small_out_r2_h10", "tf_ozaki_small_out_r4_h10" },
            .{ "tf_ozaki_small_out_r1_h12", "tf_ozaki_small_out_r2_h12", "tf_ozaki_small_out_r4_h12" },
        };
        var p: Pipelines = undefined;
        var ri: usize = 0;
        errdefer {
            var k: usize = 0;
            while (k < ri) : (k += 1) p.r[k / 3][k % 3].deinit();
        }
        for (0..3) |hi| for (0..3) |gi| {
            p.r[hi][gi] = try mtl.Pipeline.init(device, lib, r_names[hi][gi], false);
            ri += 1;
            const need_t: usize = if (gi == 0) 512 else 256;
            if (p.r[hi][gi].simdWidth() != 32 or p.r[hi][gi].maxThreads() < need_t) return error.UnsupportedExl3Simd;
        };
        var oi: usize = 0;
        errdefer {
            var k: usize = 0;
            while (k < oi) : (k += 1) p.out[k / 3][k % 3].deinit();
        }
        for (0..3) |hi| for (0..3) |gi| {
            p.out[hi][gi] = try mtl.Pipeline.init(device, lib, o_names[hi][gi], false);
            oi += 1;
            if (p.out[hi][gi].simdWidth() != 32 or p.out[hi][gi].maxThreads() < 512) return error.UnsupportedExl3Simd;
        };
        p.sums_fixup = try mtl.Pipeline.init(device, lib, "tf_ozaki_small_fixup", false);
        errdefer p.sums_fixup.deinit();
        p.out_fixup = try mtl.Pipeline.init(device, lib, "tf_ozaki_small_out_fixup", false);
        errdefer p.out_fixup.deinit();
        p.rot_out = try mtl.Pipeline.init(device, lib, "tf_ozaki_small_rot_out", false);
        errdefer p.rot_out.deinit();
        p.swiglu = try mtl.Pipeline.init(device, lib, "tf_ozaki_small_swiglu", false);
        errdefer p.swiglu.deinit();
        for ([_]mtl.Pipeline{ p.sums_fixup, p.out_fixup, p.rot_out, p.swiglu }) |q|
            if (q.simdWidth() != 32 or q.maxThreads() < 32) return error.UnsupportedExl3Simd;
        p.batch = try small_batch.Pipelines.loadFromLib(device, lib);
        errdefer p.batch.deinit();
        p.pre = try small_pre.Pipelines.loadFromLib(device, lib);
        errdefer p.pre.deinit();
        var w_int: [1024]i32 = undefined;
        x3.format.buildMul1WeightInt(&w_int);
        p.mul1_w_int = try device.buffer(1024 * 4, mtl.ResourceOptions.shared);
        errdefer p.mul1_w_int.deinit();
        @memcpy(p.mul1_w_int.contents()[0 .. 1024 * 4], std.mem.sliceAsBytes(w_int[0..]));
        p.fix_buf = try device.buffer(max_wave_slots * slot_bytes, mtl.ResourceOptions.shared);
        errdefer p.fix_buf.deinit();
        @memset(p.fix_buf.contents()[0 .. max_wave_slots * slot_bytes], 0);
        p.cum_fixup = try device.buffer(4, mtl.ResourceOptions.shared);
        errdefer p.cum_fixup.deinit();
        @memset(p.cum_fixup.contents()[0..4], 0);
        p.state = try std.heap.page_allocator.create(State);
        p.state.* = .{};
        return p;
    }

    pub fn nextEpoch(p: *const Pipelines) u32 {
        const next = if (p.state.epoch >= std.math.maxInt(u32) - 1) 1 else p.state.epoch + 1;
        p.state.epoch = next;
        return next;
    }

    pub fn noteSharedEpoch(p: *const Pipelines, slot: usize, ep: u32) void {
        if (slot < 2) p.state.shared_ep[slot] = ep;
    }

    pub fn takeSharedEpoch(p: *const Pipelines, slot: usize) u32 {
        if (slot >= 2) return 0;
        const ep = p.state.shared_ep[slot];
        p.state.shared_ep[slot] = 0;
        return ep;
    }

    pub fn clearSharedEpochs(p: *const Pipelines) void {
        p.state.shared_ep = .{ 0, 0 };
    }

    /// Cumulative rows fixed by the exact int96/non-finite small-row fixup paths (diagnostic only).
    pub fn fixupRows(p: *const Pipelines) u32 {
        return std.mem.readInt(u32, p.cum_fixup.contents()[0..4], .little);
    }

    pub fn deinit(p: *Pipelines) void {
        std.heap.page_allocator.destroy(p.state);
        p.cum_fixup.deinit();
        p.fix_buf.deinit();
        p.mul1_w_int.deinit();
        p.pre.deinit();
        p.batch.deinit();
        p.swiglu.deinit();
        p.rot_out.deinit();
        p.out_fixup.deinit();
        p.sums_fixup.deinit();
        for (&p.out) |*row| for (row) |*q| q.deinit();
        for (&p.r) |*row| for (row) |*q| q.deinit();
    }
};

pub fn group(rows: u32) Group {
    return if (rows == 1) .r1 else if (rows == 2) .r2 else .r4;
}

fn aligned2(m: Matrix) bool {
    const base = m.trellis.buffer.gpuAddress() + m.trellis.offset;
    return base % 2 == 0 and m.nStride() % 2 == 0 and (m.kStride() catch return false) % 2 == 0;
}

pub fn eligible(m: Matrix, rows: u32) bool {
    if (rows == 0 or m.codebook != .mul1) return false;
    if (widthIndex(m.width.halves) == null) return false;
    if (m.k == 0 or m.k > max_k or m.k % 128 != 0) return false;
    if (m.n == 0 or m.n % 128 != 0) return false;
    if (m.svh_format != .f16 and m.svh_format != .packed_signs) return false;
    return aligned2(m);
}

fn bind(e: anytype, v: View, index: usize) void {
    e.setBuffer(v.buffer, v.offset, index);
}

fn sumArgs(m: Matrix, rows: u32, x_stride: usize, epoch: u32) !Args {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .epoch = epoch,
        .x_stride = @intCast(x_stride),
        .tile_k_stride = @intCast(try m.kStride()),
        .tile_n_stride = @intCast(m.nStride()),
    };
}

fn outArgs(m: Matrix, rows: u32, f32_out: bool, x_stride: usize, y_stride: usize, epoch: u32) !OutArgs {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(f32_out),
        .epoch = epoch,
        .x_stride = @intCast(x_stride),
        .y_stride = @intCast(y_stride),
        .tile_k_stride = @intCast(try m.kStride()),
        .tile_n_stride = @intCast(m.nStride()),
    };
}

fn fixArgs(m: Matrix, rows: u32, f32_out: bool, row_stride: u32, epoch: u32) !FixArgs {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .sv_signs = @intFromBool(m.svh_format == .packed_signs),
        .has_bias = @intFromBool(m.bias != null),
        .output_f32 = @intFromBool(f32_out),
        .row_stride = row_stride,
        .epoch = epoch,
        .x_stride = @intCast(m.k),
        .y_stride = @intCast(m.n),
        .tile_k_stride = @intCast(try m.kStride()),
        .tile_n_stride = @intCast(m.nStride()),
    };
}

/// Launch small-row sums pass into `sums` (<= 4096 rows); caller barriers then finishes with fixup/epilogue.
pub fn encodeSumsRaw(p: *const Pipelines, e: anytype, m: Matrix, in: View, sums: View, rows: u32, slot: usize, epoch: u32) !void {
    if (!eligible(m, rows) or rows > max_rows_per_launch or slot >= max_wave_slots) return error.UnsupportedExl3OzakiSmall;
    try x3.check(in, @as(usize, rows) * m.k * 2, 2);
    try x3.check(sums, @as(usize, rows) * m.n * 4, 4);
    try x3.check(m.trellis, try m.storageBytes(), 2);
    const su_b = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(m.suh, su_b, 2);
    const hi = widthIndex(m.width.halves) orelse return error.UnsupportedExl3OzakiSmall;
    const which: Group = if (rows == 1 and m.k > 8192) .r2 else group(rows);
    const rg: u32 = @backingInt(which);
    const thr: usize = if (which == .r1) 512 else 256;
    e.setPipeline(p.r[hi][groupIndex(which)]);
    bind(e, in, 0);
    bind(e, m.suh, 1);
    bind(e, m.trellis, 2);
    bind(e, sums, 3);
    e.setBuffer(p.fix_buf, slot * slot_bytes, 4);
    e.setValue(try sumArgs(m, rows, m.k, epoch), 5);
    e.dispatchGroups(.{ .width = m.n / 16, .height = (rows + rg - 1) / rg }, .{ .width = thr });
}

/// Zero-sync out-of-line exact int96/non-finite fixup for `encodeSums` (early-returns when clean).
pub fn encodeSumsFixup(p: *const Pipelines, e: anytype, m: Matrix, in: View, sums: View, rows: u32, slot: usize, epoch: u32) !void {
    if (!eligible(m, rows) or rows > max_rows_per_launch or slot >= max_wave_slots) return error.UnsupportedExl3OzakiSmall;
    const gy: u32 = @min(rows, 64);
    e.setPipeline(p.sums_fixup);
    bind(e, in, 0);
    bind(e, m.suh, 1);
    bind(e, m.trellis, 2);
    e.setBuffer(p.mul1_w_int, 0, 3);
    bind(e, sums, 4);
    e.setBuffer(p.fix_buf, slot * slot_bytes, 5);
    e.setBuffer(p.cum_fixup, 0, 6);
    e.setValue(try fixArgs(m, rows, false, gy, epoch), 7);
    e.dispatchGroups(.{ .width = m.n / 128, .height = gy }, .{ .width = 32 });
}

/// Zero-extra-barrier rotate_out with inline rare-row int96/non-finite fixup.
pub fn encodeRotOut(p: *const Pipelines, e: anytype, m: Matrix, in: View, sums: View, out: View, rows: u32, f32_out: bool, slot: usize, epoch: u32) !void {
    if (!eligible(m, rows) or rows > max_rows_per_launch or slot >= max_wave_slots) return error.UnsupportedExl3OzakiSmall;
    const ob: usize = if (f32_out) 4 else 2;
    try x3.check(out, @as(usize, rows) * m.n * ob, ob);
    try x3.disjoint(in, @as(usize, rows) * m.k * 2, out, @as(usize, rows) * m.n * ob);
    const sv_b = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(m.svh, sv_b, 2);
    if (m.bias) |b| try x3.check(b, m.n * 2, 2);
    e.setPipeline(p.rot_out);
    bind(e, sums, 0);
    bind(e, in, 1);
    bind(e, m.suh, 2);
    bind(e, m.trellis, 3);
    e.setBuffer(p.mul1_w_int, 0, 4);
    bind(e, m.svh, 5);
    bind(e, m.bias orelse m.svh, 6);
    bind(e, out, 7);
    e.setBuffer(p.fix_buf, slot * slot_bytes, 8);
    e.setBuffer(p.cum_fixup, 0, 9);
    e.setValue(try fixArgs(m, rows, f32_out, rows, epoch), 10);
    e.dispatchGroups(.{ .width = m.n / 128, .height = rows }, .{ .width = 32 });
}

/// Zero-extra-barrier shared SwiGLU + act_quant with inline rare-row int96/non-finite fixup for w1 and w3.
pub fn encodeSwiGLU(p: *const Pipelines, e: anytype, w1: Matrix, w3: Matrix, in: View, sg: View, su: View, y: View, yq: View, rows: u32, limit: f32, slot_g: usize, ep_g: u32, slot_u: usize, ep_u: u32) !void {
    if (!eligible(w1, rows) or !eligible(w3, rows) or rows > max_rows_per_launch) return error.UnsupportedExl3OzakiSmall;
    if (w1.k != w3.k or w1.n != w3.n or slot_g >= max_wave_slots or slot_u >= max_wave_slots) return error.UnsupportedExl3OzakiSmall;
    const ob = @as(usize, rows) * w1.n * 2;
    try x3.check(y, ob, 2);
    try x3.check(yq, ob, 2);
    const g_sv = w1.n * 2 / (if (w1.svh_format == .packed_signs) @as(usize, 16) else 1);
    const u_sv = w3.n * 2 / (if (w3.svh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(w1.svh, g_sv, 2);
    try x3.check(w3.svh, u_sv, 2);
    if (w1.bias) |b| try x3.check(b, w1.n * 2, 2);
    if (w3.bias) |b| try x3.check(b, w3.n * 2, 2);
    const a: SwigluArgs = .{
        .k = @intCast(w1.k),
        .n = @intCast(w1.n),
        .rows = rows,
        .g_halves = w1.width.halves,
        .u_halves = w3.width.halves,
        .g_su_signs = @intFromBool(w1.suh_format == .packed_signs),
        .u_su_signs = @intFromBool(w3.suh_format == .packed_signs),
        .g_sv_signs = @intFromBool(w1.svh_format == .packed_signs),
        .u_sv_signs = @intFromBool(w3.svh_format == .packed_signs),
        .g_has_bias = @intFromBool(w1.bias != null),
        .u_has_bias = @intFromBool(w3.bias != null),
        .g_ep = ep_g,
        .u_ep = ep_u,
        .limit = limit,
        .x_stride = @intCast(w1.k),
        .y_stride = @intCast(w1.n),
        .g_tk = @intCast(try w1.kStride()),
        .g_tn = @intCast(w1.nStride()),
        .u_tk = @intCast(try w3.kStride()),
        .u_tn = @intCast(w3.nStride()),
    };
    e.setPipeline(p.swiglu);
    bind(e, sg, 0);
    bind(e, su, 1);
    bind(e, in, 2);
    bind(e, w1.suh, 3);
    bind(e, w3.suh, 4);
    bind(e, w1.trellis, 5);
    bind(e, w3.trellis, 6);
    e.setBuffer(p.mul1_w_int, 0, 7);
    bind(e, w1.svh, 8);
    bind(e, w3.svh, 9);
    bind(e, w1.bias orelse w1.svh, 10);
    bind(e, w3.bias orelse w3.svh, 11);
    bind(e, y, 12);
    bind(e, yq, 13);
    e.setBuffer(p.fix_buf, slot_g * slot_bytes, 14);
    e.setBuffer(p.fix_buf, slot_u * slot_bytes, 15);
    e.setBuffer(p.cum_fixup, 0, 16);
    e.setValue(a, 17);
    e.dispatchGroups(.{ .width = w1.n / 128, .height = rows }, .{ .width = 32 });
}

/// Write exact rn(sum_R x_k w_k) FP32 sums for `rows` rows into `sums`, followed by a buffer barrier.
pub fn encodeSums(p: *const Pipelines, e: anytype, m: Matrix, in: View, sums: View, rows: u32) !void {
    if (!eligible(m, rows)) return error.UnsupportedExl3OzakiSmall;
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += max_rows_per_launch) {
        const n = @min(max_rows_per_launch, rows - r0);
        const ep = p.nextEpoch();
        const xin: View = .{ .buffer = in.buffer, .offset = in.offset + @as(usize, r0) * m.k * 2 };
        const sout: View = .{ .buffer = sums.buffer, .offset = sums.offset + @as(usize, r0) * m.n * 4 };
        try encodeSumsRaw(p, e, m, xin, sout, n, 0, ep);
        e.barrier();
        try encodeSumsFixup(p, e, m, xin, sout, n, 0, ep);
        e.barrier();
    }
}

/// Fused exact rot_in + int64 dot + rot_out + zero-sync out-of-line fixup, zero device scratch.
pub fn encodeOut(p: *const Pipelines, e: anytype, m: Matrix, in: View, out: View, rows: u32, f32_out: bool, trail_barrier: bool) !void {
    if (!eligible(m, rows)) return error.UnsupportedExl3OzakiSmall;
    const hi = widthIndex(m.width.halves) orelse return error.UnsupportedExl3OzakiSmall;
    _ = trail_barrier;
    const ob: usize = if (f32_out) 4 else 2;
    try x3.check(in, @as(usize, rows) * m.k * 2, 2);
    try x3.check(out, @as(usize, rows) * m.n * ob, ob);
    try x3.disjoint(in, @as(usize, rows) * m.k * 2, out, @as(usize, rows) * m.n * ob);
    try x3.check(m.trellis, try m.storageBytes(), 2);
    const su_b = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
    const sv_b = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(m.suh, su_b, 2);
    try x3.check(m.svh, sv_b, 2);
    if (m.bias) |b| try x3.check(b, m.n * 2, 2);
    const bias_v = m.bias orelse m.svh;
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += max_rows_per_launch) {
        const n = @min(max_rows_per_launch, rows - r0);
        const ep = p.nextEpoch();
        const which = group(n);
        const rg: u32 = @backingInt(which);
        const xin: View = .{ .buffer = in.buffer, .offset = in.offset + @as(usize, r0) * m.k * 2 };
        const yout: View = .{ .buffer = out.buffer, .offset = out.offset + @as(usize, r0) * m.n * ob };
        e.setPipeline(p.out[hi][groupIndex(which)]);
        bind(e, xin, 0);
        bind(e, m.suh, 1);
        bind(e, m.trellis, 2);
        bind(e, m.svh, 3);
        bind(e, bias_v, 4);
        bind(e, yout, 5);
        e.setBuffer(p.fix_buf, 0, 6);
        e.setValue(try outArgs(m, n, f32_out, m.k, m.n, ep), 7);
        e.dispatchGroups(.{ .width = m.n / 128, .height = (n + rg - 1) / rg }, .{ .width = 512 });
        e.barrier();
        const gy: u32 = @min(n, 64);
        e.setPipeline(p.out_fixup);
        bind(e, xin, 0);
        bind(e, m.suh, 1);
        bind(e, m.trellis, 2);
        e.setBuffer(p.mul1_w_int, 0, 3);
        bind(e, m.svh, 4);
        bind(e, bias_v, 5);
        bind(e, yout, 6);
        e.setBuffer(p.fix_buf, 0, 7);
        e.setBuffer(p.cum_fixup, 0, 8);
        e.setValue(try fixArgs(m, n, f32_out, gy, ep), 9);
        e.dispatchGroups(.{ .width = m.n / 128, .height = gy }, .{ .width = 32 });
        e.barrier();
    }
}

pub const rotateOut = small_batch.rotateOut;

fn waveSumsBytes(m: Matrix, rows: u32) !usize {
    return (@as(usize, rows) * m.n * 4 + 15) & ~@as(usize, 15);
}

/// Prefer 1x-read pre-encoded path (rot_enc -> pre{32,r4,r8} -> rot_out); else zero-scratch out_r*.
pub fn encodeHybrid(p: *const Pipelines, proj: *const x3.Pipelines, e: anytype, m: Matrix, in: View, out: View, scratch: View, rows: u32, f32_out: bool, trail_barrier: bool) !void {
    _ = proj;
    _ = trail_barrier;
    if (!eligible(m, rows)) return error.UnsupportedExl3OzakiSmall;
    const avail = scratch.buffer.length() -| scratch.offset;
    if ((rows > 1 or m.n > 8192 or m.k > 8192) and rows <= max_rows_per_launch) {
        if (small_pre.scratchBytes(m, rows)) |pre_need| {
            if (avail >= pre_need) return small_pre.encodePre(p, e, m, in, out, scratch, rows, f32_out);
        } else |_| {}
    }
    const need = try waveSumsBytes(m, rows);
    if (m.n >= narrow_max_n or rows > max_rows_per_launch or avail < need)
        return encodeOut(p, e, m, in, out, rows, f32_out, true);
    const ep = p.nextEpoch();
    try encodeSumsRaw(p, e, m, in, scratch, rows, 0, ep);
    e.barrier();
    try encodeRotOut(p, e, m, in, scratch, out, rows, f32_out, 0, ep);
    e.barrier();
}

pub const WaveItem = struct { m: Matrix, in: View, out: View, f32_out: bool = false };

/// One to eight exact small-row projections: raw sums wave, single barrier, fused rot_out/fixup wave.
pub fn encodeWave(p: *const Pipelines, proj: *const x3.Pipelines, e: anytype, items: []const WaveItem, rows: u32, scratch: View, trail_barrier: bool) !void {
    _ = proj;
    _ = trail_barrier;
    if (items.len == 0 or items.len > max_wave_slots or rows > max_rows_per_launch) return error.UnsupportedExl3OzakiSmall;
    var offs: [max_wave_slots]usize = undefined;
    var need: usize = 0;
    for (items, 0..) |it, i| {
        if (!eligible(it.m, rows)) return error.UnsupportedExl3OzakiSmall;
        offs[i] = need;
        need += try waveSumsBytes(it.m, rows);
    }
    if (scratch.buffer.length() -| scratch.offset < need) return error.ScratchTooSmall;
    const ep = p.nextEpoch();
    const avail = scratch.buffer.length() -| scratch.offset;
    if ((rows > 1 or items[0].m.k > 5120) and small_pre.batchEligible(items, rows, avail)) {
        try small_pre.encodeBatchPre(p, e, items, rows, scratch, ep);
        return;
    }
    if (small_batch.eligible(items, rows)) {
        try small_batch.encodeWave(p, e, items, offs[0..items.len], rows, scratch, ep, true);
        return;
    }
    for (items, 0..) |it, i| {
        const sums: View = .{ .buffer = scratch.buffer, .offset = scratch.offset + offs[i] };
        try encodeSumsRaw(p, e, it.m, it.in, sums, rows, i, ep);
    }
    e.barrier();
    for (items, 0..) |it, i| {
        const sums: View = .{ .buffer = scratch.buffer, .offset = scratch.offset + offs[i] };
        try encodeRotOut(p, e, it.m, it.in, sums, it.out, rows, it.f32_out, i, ep);
    }
    e.barrier();
}

/// Shared expert w1/w3 exact sums in one wave, single barrier, then fused SwiGLU/fixup (0 extra barriers).
pub fn encodeGateUp(p: *const Pipelines, gp: *const x3.gate_up.Pipelines, e: anytype, w1: Matrix, w3: Matrix, in: View, y: View, yq: View, rows: u32, limit: f32, scratch: View) !void {
    _ = gp;
    if (!eligible(w1, rows) or !eligible(w3, rows)) return error.UnsupportedExl3OzakiSmall;
    if (w1.k != w3.k or w1.n != w3.n) return error.UnsupportedExl3OzakiSmall;
    if ((rows > 1 or w1.n > 8192 or w1.k > 8192) and try small_pre.encodeGateUpPre(p, e, w1, w3, in, y, yq, rows, limit, scratch)) return;
    const avail = scratch.buffer.length() -| scratch.offset;
    const row_pair = @as(usize, w1.n) * 4 * 2;
    const max_fit: u32 = @intCast(@min(@as(usize, max_rows_per_launch), avail / (row_pair + 16)));
    if (max_fit == 0) return error.ScratchTooSmall;
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += max_fit) {
        const n = @min(max_fit, rows - r0);
        const sums_bytes = (@as(usize, n) * w1.n * 4 + 15) & ~@as(usize, 15);
        const sg = scratch;
        const su: View = .{ .buffer = scratch.buffer, .offset = scratch.offset + sums_bytes };
        const xin: View = .{ .buffer = in.buffer, .offset = in.offset + @as(usize, r0) * w1.k * 2 };
        const yout: View = .{ .buffer = y.buffer, .offset = y.offset + @as(usize, r0) * w1.n * 2 };
        const yqout: View = .{ .buffer = yq.buffer, .offset = yq.offset + @as(usize, r0) * w1.n * 2 };
        const ep = p.nextEpoch();
        try encodeSumsRaw(p, e, w1, xin, sg, n, 0, ep);
        try encodeSumsRaw(p, e, w3, xin, su, n, 1, ep);
        e.barrier();
        try encodeSwiGLU(p, e, w1, w3, xin, sg, su, yout, yqout, n, limit, 0, ep, 1, ep);
        e.barrier();
    }
}
