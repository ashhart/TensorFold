//! Pre-encoded multi-row exact int64 small-row EXL3 mul1 paths (M=1..8 1x read, h8/h10/h12, K<=16384).
const std = @import("std");
const mtl = @import("metal");
const x3 = @import("exl3_projection.zig");
const small = @import("exl3_ozaki_small.zig");
const batch = @import("exl3_ozaki_small_batch.zig");

const max_items = small.max_wave_slots;

pub const Pipelines = struct {
    rot_enc: mtl.Pipeline,
    batch_rot_enc: mtl.Pipeline,
    pre16: [3]mtl.Pipeline,
    pre_r4: [3]mtl.Pipeline,
    pre_r8: [3]mtl.Pipeline,
    batch_pre16: [3]mtl.Pipeline,
    batch_pre_r4: [3]mtl.Pipeline,
    batch_pre_r8: [3]mtl.Pipeline,

    pub fn loadFromLib(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p: Pipelines = undefined;
        const Spec = struct { dst: *mtl.Pipeline, name: [:0]const u8, need: usize };
        const specs = [_]Spec{
            .{ .dst = &p.rot_enc, .name = "tf_ozaki_small_rot_enc", .need = 512 },
            .{ .dst = &p.batch_rot_enc, .name = "tf_ozaki_small_batch_rot_enc", .need = 512 },
            .{ .dst = &p.pre16[0], .name = "tf_ozaki_small_pre16_h8", .need = 256 },
            .{ .dst = &p.pre16[1], .name = "tf_ozaki_small_pre16_h10", .need = 256 },
            .{ .dst = &p.pre16[2], .name = "tf_ozaki_small_pre16_h12", .need = 256 },
            .{ .dst = &p.pre_r4[0], .name = "tf_ozaki_small_pre_r4_h8", .need = 256 },
            .{ .dst = &p.pre_r4[1], .name = "tf_ozaki_small_pre_r4_h10", .need = 256 },
            .{ .dst = &p.pre_r4[2], .name = "tf_ozaki_small_pre_r4_h12", .need = 256 },
            .{ .dst = &p.pre_r8[0], .name = "tf_ozaki_small_pre_r8_h8", .need = 256 },
            .{ .dst = &p.pre_r8[1], .name = "tf_ozaki_small_pre_r8_h10", .need = 256 },
            .{ .dst = &p.pre_r8[2], .name = "tf_ozaki_small_pre_r8_h12", .need = 256 },
            .{ .dst = &p.batch_pre16[0], .name = "tf_ozaki_small_batch_pre16_h8", .need = 256 },
            .{ .dst = &p.batch_pre16[1], .name = "tf_ozaki_small_batch_pre16_h10", .need = 256 },
            .{ .dst = &p.batch_pre16[2], .name = "tf_ozaki_small_batch_pre16_h12", .need = 256 },
            .{ .dst = &p.batch_pre_r4[0], .name = "tf_ozaki_small_batch_pre_r4_h8", .need = 256 },
            .{ .dst = &p.batch_pre_r4[1], .name = "tf_ozaki_small_batch_pre_r4_h10", .need = 256 },
            .{ .dst = &p.batch_pre_r4[2], .name = "tf_ozaki_small_batch_pre_r4_h12", .need = 256 },
            .{ .dst = &p.batch_pre_r8[0], .name = "tf_ozaki_small_batch_pre_r8_h8", .need = 256 },
            .{ .dst = &p.batch_pre_r8[1], .name = "tf_ozaki_small_batch_pre_r8_h10", .need = 256 },
            .{ .dst = &p.batch_pre_r8[2], .name = "tf_ozaki_small_batch_pre_r8_h12", .need = 256 },
        };
        var loaded: usize = 0;
        errdefer for (specs[0..loaded]) |s| s.dst.deinit();
        for (specs) |s| {
            s.dst.* = try mtl.Pipeline.init(device, lib, s.name, false);
            loaded += 1;
            if (s.dst.simdWidth() != 32 or s.dst.maxThreads() < s.need) return error.UnsupportedExl3Simd;
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        for (&p.batch_pre_r8) |*q| q.deinit();
        for (&p.batch_pre_r4) |*q| q.deinit();
        for (&p.batch_pre16) |*q| q.deinit();
        for (&p.pre_r8) |*q| q.deinit();
        for (&p.pre_r4) |*q| q.deinit();
        for (&p.pre16) |*q| q.deinit();
        p.batch_rot_enc.deinit();
        p.rot_enc.deinit();
    }
};

pub fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

fn widthIndex(halves: u16) ?usize {
    return switch (halves) {
        8 => 0,
        10 => 1,
        12 => 2,
        else => null,
    };
}

pub fn rotEncBytes(k: usize, rows: u32) !usize {
    const xq_b = align16(try std.math.mul(usize, try std.math.mul(usize, rows, k), 4));
    const ex_b = align16(try std.math.mul(usize, rows, 4));
    return std.math.add(usize, xq_b, ex_b);
}

pub fn scratchBytes(m: x3.Matrix, rows: u32) !usize {
    const enc = try rotEncBytes(m.k, rows);
    const sums = align16(try std.math.mul(usize, try std.math.mul(usize, rows, m.n), 4));
    return std.math.add(usize, enc, sums);
}

fn makeArgs(m: x3.Matrix, rows: u32, ep: u32) !small.Args {
    return .{
        .k = @intCast(m.k),
        .n = @intCast(m.n),
        .rows = rows,
        .halves = m.width.halves,
        .su_signs = @intFromBool(m.suh_format == .packed_signs),
        .epoch = ep,
        .x_stride = @intCast(m.k),
        .tile_k_stride = @intCast(try m.kStride()),
        .tile_n_stride = @intCast(m.nStride()),
    };
}

/// Encode row-wise rotate_in + 30-bit int32 quantization into (xq, ex_v); caller inserts barrier before preSums.
pub fn encodeRotEnc(
    p: *const small.Pipelines,
    e: anytype,
    m: x3.Matrix,
    in: x3.View,
    xq: x3.View,
    ex_v: x3.View,
    rows: u32,
    slot: usize,
    ep: u32,
) !void {
    if (!small.eligible(m, rows) or rows > 4096 or slot >= small.max_wave_slots) return error.UnsupportedExl3OzakiSmall;
    const in_b = @as(usize, rows) * m.k * 2;
    const xq_b = @as(usize, rows) * m.k * 4;
    const ex_b = @as(usize, rows) * 4;
    const su_b = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(in, in_b, 2);
    try x3.check(m.suh, su_b, 2);
    try x3.check(xq, xq_b, 4);
    try x3.check(ex_v, ex_b, 4);
    try x3.disjoint(in, in_b, xq, xq_b);
    try x3.disjoint(in, in_b, ex_v, ex_b);
    try x3.disjoint(xq, xq_b, ex_v, ex_b);
    e.setPipeline(p.pre.rot_enc);
    e.setBuffer(in.buffer, in.offset, 0);
    e.setBuffer(m.suh.buffer, m.suh.offset, 1);
    e.setBuffer(xq.buffer, xq.offset, 2);
    e.setBuffer(ex_v.buffer, ex_v.offset, 3);
    e.setBuffer(p.fix_buf, slot * 4100 * 4, 4);
    e.setValue(try makeArgs(m, rows, ep), 5);
    e.dispatchGroups(.{ .width = 1, .height = rows }, .{ .width = 512 });
}

/// Launch 1x-read int64 pre16 (M=1), pre_r4 (M=2..4), or pre_r8 (M>=5) over pre-encoded (xq, ex_v).
pub fn encodePreSums(
    p: *const small.Pipelines,
    e: anytype,
    m: x3.Matrix,
    xq: x3.View,
    ex_v: x3.View,
    sums: x3.View,
    rows: u32,
) !void {
    if (!small.eligible(m, rows) or rows > 4096) return error.UnsupportedExl3OzakiSmall;
    const hi = widthIndex(m.width.halves) orelse return error.UnsupportedExl3OzakiSmall;
    const xq_b = @as(usize, rows) * m.k * 4;
    const ex_b = @as(usize, rows) * 4;
    const s_b = @as(usize, rows) * m.n * 4;
    try x3.check(xq, xq_b, 4);
    try x3.check(ex_v, ex_b, 4);
    try x3.check(m.trellis, try m.storageBytes(), 2);
    try x3.check(sums, s_b, 4);
    try x3.disjoint(xq, xq_b, sums, s_b);
    try x3.disjoint(ex_v, ex_b, sums, s_b);
    const a = try makeArgs(m, rows, 0);
    if (rows == 1) {
        e.setPipeline(p.pre.pre16[hi]);
        e.setBuffer(xq.buffer, xq.offset, 0);
        e.setBuffer(ex_v.buffer, ex_v.offset, 1);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        e.dispatchGroups(.{ .width = m.n / 16 }, .{ .width = 256 });
    } else if (rows <= 4) {
        e.setPipeline(p.pre.pre_r4[hi]);
        e.setBuffer(xq.buffer, xq.offset, 0);
        e.setBuffer(ex_v.buffer, ex_v.offset, 1);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        e.dispatchGroups(.{ .width = m.n / 16, .height = (rows + 3) / 4 }, .{ .width = 256 });
    } else {
        e.setPipeline(p.pre.pre_r8[hi]);
        e.setBuffer(xq.buffer, xq.offset, 0);
        e.setBuffer(ex_v.buffer, ex_v.offset, 1);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 2);
        e.setBuffer(sums.buffer, sums.offset, 3);
        e.setValue(a, 4);
        e.dispatchGroups(.{ .width = m.n / 16, .height = (rows + 7) / 8 }, .{ .width = 256 });
    }
}

/// Full pre-encoded exact projection for rows=1..4096: rot_enc -> pre{32,r4,r8} -> rot_out (+ inline fixup).
pub fn encodePre(
    p: *const small.Pipelines,
    e: anytype,
    m: x3.Matrix,
    in: x3.View,
    out: x3.View,
    scratch: x3.View,
    rows: u32,
    f32_out: bool,
) !void {
    if (!small.eligible(m, rows) or rows > 4096) return error.UnsupportedExl3OzakiSmall;
    const ob: usize = if (f32_out) 4 else 2;
    const in_b = @as(usize, rows) * m.k * 2;
    const out_b = @as(usize, rows) * m.n * ob;
    const need = try scratchBytes(m, rows);
    if (scratch.buffer.length() -| scratch.offset < need) return error.ScratchTooSmall;
    try x3.check(in, in_b, 2);
    try x3.check(out, out_b, ob);
    try x3.disjoint(in, in_b, out, out_b);
    try x3.disjoint(in, in_b, scratch, need);
    try x3.disjoint(out, out_b, scratch, need);
    const sv_b = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
    try x3.check(m.svh, sv_b, 2);
    if (m.bias) |b| try x3.check(b, m.n * 2, 2);
    const xq_b = align16(@as(usize, rows) * m.k * 4);
    const ex_b = align16(@as(usize, rows) * 4);
    const xq_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset };
    const ex_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + xq_b };
    const sums_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + xq_b + ex_b };
    const ep = p.nextEpoch();
    try encodeRotEnc(p, e, m, in, xq_v, ex_v, rows, 0, ep);
    e.barrier();
    try encodePreSums(p, e, m, xq_v, ex_v, sums_v, rows);
    e.barrier();
    try small.encodeRotOut(p, e, m, in, sums_v, out, rows, f32_out, 0, ep);
    e.barrier();
}

pub fn batchScratchBytes(items: []const small.WaveItem, rows: u32) !usize {
    var total: usize = 0;
    for (items) |it| total = try std.math.add(usize, total, try scratchBytes(it.m, rows));
    return total;
}

pub fn batchEligible(items: []const small.WaveItem, rows: u32, avail: usize) bool {
    if (items.len < 2 or items.len > max_items or rows == 0 or rows > 4096) return false;
    const k0 = items[0].m.k;
    const h0 = items[0].m.width.halves;
    if (widthIndex(h0) == null) return false;
    for (items) |it| {
        if (!small.eligible(it.m, rows) or it.m.k != k0 or it.m.width.halves != h0) return false;
    }
    const need = batchScratchBytes(items, rows) catch return false;
    return avail >= need;
}

/// Single-launch batched wave: batch_rot_enc -> batch_pre{32,r4,r8} -> batch_rot_out (unconditional barrier).
pub fn encodeBatchPre(
    p: *const small.Pipelines,
    e: anytype,
    items: []const small.WaveItem,
    rows: u32,
    scratch: x3.View,
    ep: u32,
) !void {
    const avail = scratch.buffer.length() -| scratch.offset;
    if (!batchEligible(items, rows, avail)) return error.UnsupportedExl3OzakiSmall;
    const hi = widthIndex(items[0].m.width.halves) orelse return error.UnsupportedExl3OzakiSmall;
    var desc: [max_items]batch.BatchItem = undefined;
    var max_n: u32 = 0;
    var cur: usize = 0;
    const total_sc = try batchScratchBytes(items, rows);
    for (items, 0..) |it, i| {
        const m = it.m;
        const ob: usize = if (it.f32_out) 4 else 2;
        const xb = @as(usize, rows) * m.k * 2;
        const yb = @as(usize, rows) * m.n * ob;
        const xq_b = align16(@as(usize, rows) * m.k * 4);
        const ex_b = align16(@as(usize, rows) * 4);
        const sb = align16(@as(usize, rows) * m.n * 4);
        try x3.check(it.in, xb, 2);
        try x3.check(it.out, yb, ob);
        try x3.check(m.trellis, try m.storageBytes(), 2);
        const su_b = m.k * 2 / (if (m.suh_format == .packed_signs) @as(usize, 16) else 1);
        const sv_b = m.n * 2 / (if (m.svh_format == .packed_signs) @as(usize, 16) else 1);
        try x3.check(m.suh, su_b, 2);
        try x3.check(m.svh, sv_b, 2);
        if (m.bias) |b| try x3.check(b, m.n * 2, 2);
        try x3.disjoint(it.in, xb, it.out, yb);
        try x3.disjoint(it.in, xb, scratch, total_sc);
        try x3.disjoint(it.out, yb, scratch, total_sc);
        for (items[0..i]) |prev| {
            const pob: usize = if (prev.f32_out) 4 else 2;
            const pxb = @as(usize, rows) * prev.m.k * 2;
            const pyb = @as(usize, rows) * prev.m.n * pob;
            try x3.disjoint(prev.out, pyb, it.out, yb);
            try x3.disjoint(prev.in, pxb, it.out, yb);
            try x3.disjoint(it.in, xb, prev.out, pyb);
        }
        const xq_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + cur };
        const ex_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + cur + xq_b };
        const sums_v: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + cur + xq_b + ex_b };
        cur += xq_b + ex_b + sb;
        try x3.check(xq_v, @as(usize, rows) * m.k * 4, 4);
        try x3.check(ex_v, @as(usize, rows) * 4, 4);
        try x3.check(sums_v, @as(usize, rows) * m.n * 4, 4);
        e.useResource(it.in.buffer, mtl.ResourceUsage.read);
        e.useResource(m.suh.buffer, mtl.ResourceUsage.read);
        e.useResource(m.trellis.buffer, mtl.ResourceUsage.read);
        e.useResource(m.svh.buffer, mtl.ResourceUsage.read);
        if (m.bias) |b| e.useResource(b.buffer, mtl.ResourceUsage.read);
        e.useResource(it.out.buffer, mtl.ResourceUsage.write);
        const bias_v = m.bias orelse m.svh;
        desc[i] = .{
            .x = it.in.buffer.gpuAddress() + it.in.offset,
            .su = m.suh.buffer.gpuAddress() + m.suh.offset,
            .trellis = m.trellis.buffer.gpuAddress() + m.trellis.offset,
            .sv = m.svh.buffer.gpuAddress() + m.svh.offset,
            .bias = bias_v.buffer.gpuAddress() + bias_v.offset,
            .sums = sums_v.buffer.gpuAddress() + sums_v.offset,
            .y = it.out.buffer.gpuAddress() + it.out.offset,
            .xq = xq_v.buffer.gpuAddress() + xq_v.offset,
            .ex = ex_v.buffer.gpuAddress() + ex_v.offset,
            .tile_k_stride = @intCast(try m.kStride()),
            .tile_n_stride = @intCast(m.nStride()),
            .n = @intCast(m.n),
            .su_signs = @intFromBool(m.suh_format == .packed_signs),
            .sv_signs = @intFromBool(m.svh_format == .packed_signs),
            .has_bias = @intFromBool(m.bias != null),
            .output_f32 = @intFromBool(it.f32_out),
        };
        if (m.n > max_n) max_n = @intCast(m.n);
    }
    e.useResource(scratch.buffer, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    const args: batch.BatchArgs = .{
        .k = @intCast(items[0].m.k),
        .max_n = max_n,
        .rows = rows,
        .count = @intCast(items.len),
        .halves = items[0].m.width.halves,
        .epoch = ep,
    };
    e.setPipeline(p.pre.batch_rot_enc);
    e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
    e.setBuffer(p.fix_buf, 0, 1);
    e.setValue(args, 2);
    e.dispatchGroups(.{ .width = 1, .height = rows, .depth = items.len }, .{ .width = 512 });
    e.barrier();
    if (rows == 1) {
        e.setPipeline(p.pre.batch_pre16[hi]);
        e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
        e.setValue(args, 1);
        e.dispatchGroups(.{ .width = max_n / 16, .height = 1, .depth = items.len }, .{ .width = 256 });
    } else if (rows <= 4) {
        e.setPipeline(p.pre.batch_pre_r4[hi]);
        e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
        e.setValue(args, 1);
        e.dispatchGroups(.{ .width = max_n / 16, .height = (rows + 3) / 4, .depth = items.len }, .{ .width = 256 });
    } else {
        e.setPipeline(p.pre.batch_pre_r8[hi]);
        e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
        e.setValue(args, 1);
        e.dispatchGroups(.{ .width = max_n / 16, .height = (rows + 7) / 8, .depth = items.len }, .{ .width = 256 });
    }
    e.barrier();
    e.setPipeline(p.batch.rot_out);
    e.setBytes(std.mem.sliceAsBytes(desc[0..items.len]), 0);
    e.setBuffer(p.mul1_w_int, 0, 1);
    e.setBuffer(p.fix_buf, 0, 2);
    e.setBuffer(p.cum_fixup, 0, 3);
    e.setValue(args, 4);
    e.dispatchGroups(.{ .width = max_n / 128, .height = rows, .depth = items.len }, .{ .width = 32 });
    e.barrier();
}

/// Pre-encoded shared w1/w3 gateUp: rot_enc(w1,w3) -> pre{32,r4,r8}(w1,w3) -> fused SwiGLU+fixup.
pub fn encodeGateUpPre(
    p: *const small.Pipelines,
    e: anytype,
    w1: x3.Matrix,
    w3: x3.Matrix,
    in: x3.View,
    y: x3.View,
    yq: x3.View,
    rows: u32,
    limit: f32,
    scratch: x3.View,
) !bool {
    const avail = scratch.buffer.length() -| scratch.offset;
    const per_row = (w1.k * 4 + w1.n * 4 + 16) * 2;
    const max_fit: u32 = @intCast(@min(@as(usize, 4096), avail / (per_row + 64)));
    if (max_fit == 0) return false;
    var n_chunk = @min(max_fit, rows);
    while (n_chunk > 1) {
        const need = 2 * ((try rotEncBytes(w1.k, n_chunk)) + align16(@as(usize, n_chunk) * w1.n * 4));
        if (need <= avail) break;
        n_chunk /= 2;
    }
    const min_need = 2 * ((try rotEncBytes(w1.k, n_chunk)) + align16(@as(usize, n_chunk) * w1.n * 4));
    if (min_need > avail) return false;
    try x3.disjoint(in, @as(usize, rows) * w1.k * 2, scratch, min_need);
    try x3.disjoint(y, @as(usize, rows) * w1.n * 2, scratch, min_need);
    try x3.disjoint(yq, @as(usize, rows) * w1.n * 2, scratch, min_need);
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += n_chunk) {
        const n = @min(n_chunk, rows - r0);
        const xq_b = align16(@as(usize, n) * w1.k * 4);
        const ex_b = align16(@as(usize, n) * 4);
        const s_b = align16(@as(usize, n) * w1.n * 4);
        const xq1: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset };
        const ex1: x3.View = .{ .buffer = scratch.buffer, .offset = scratch.offset + xq_b };
        const xq3: x3.View = .{ .buffer = scratch.buffer, .offset = ex1.offset + ex_b };
        const ex3: x3.View = .{ .buffer = scratch.buffer, .offset = xq3.offset + xq_b };
        const sg: x3.View = .{ .buffer = scratch.buffer, .offset = ex3.offset + ex_b };
        const su: x3.View = .{ .buffer = scratch.buffer, .offset = sg.offset + s_b };
        const xin: x3.View = .{ .buffer = in.buffer, .offset = in.offset + @as(usize, r0) * w1.k * 2 };
        const yout: x3.View = .{ .buffer = y.buffer, .offset = y.offset + @as(usize, r0) * w1.n * 2 };
        const yqout: x3.View = .{ .buffer = yq.buffer, .offset = yq.offset + @as(usize, r0) * w1.n * 2 };
        const ep = p.nextEpoch();
        try encodeRotEnc(p, e, w1, xin, xq1, ex1, n, 0, ep);
        try encodeRotEnc(p, e, w3, xin, xq3, ex3, n, 1, ep);
        e.barrier();
        try encodePreSums(p, e, w1, xq1, ex1, sg, n);
        try encodePreSums(p, e, w3, xq3, ex3, su, n);
        e.barrier();
        try small.encodeSwiGLU(p, e, w1, w3, xin, sg, su, yout, yqout, n, limit, 0, ep, 1, ep);
        e.barrier();
    }
    return true;
}
