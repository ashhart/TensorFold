//! simd_qmm twin checks, scratch sizing, and prompt-row prepass selection, split from quant_gpu.zig.
const std = @import("std");
const mtl = @import("metal");
const row = @import("core").row_projection;
const projection = @import("projection.zig");
const gpu = @import("quant_gpu.zig");
const Ref = projection.Ref;

pub const PairHalf = struct { call: row.simd.Call, reuse: bool };

/// Checks simd_qmm_bits' scalar twin against its tiles once per width, shape and K split key.
pub fn bitTwin(k: anytype, m: row.simd_bits.Matrix, raw: row.Weights, whole: usize) !bool {
    const key = [4]usize{ raw.bits, raw.n, raw.k, whole };
    if (k.bit_twins.get(key)) |ok| return ok;
    const ok = try row.simd_bits.twinExact(&k.simd_bits.?, k.device, raw.bits, m, raw.n, raw.k, whole);
    if (!ok) std.log.info("qwen27: {d}-bit {d}x{d} rows take simdgroup tiles at every width (the scalar twin's bits differ on this chip)", .{ raw.bits, raw.n, raw.k });
    try k.bit_twins.put(k.allocator, key, ok);
    return ok;
}

/// Loads the tiles on first use and checks the scalar twin against them once per shape.
pub fn twin(k: anytype, m: row.simd.Matrix) !bool {
    if (k.simd == null) k.simd = try row.simd.Pipelines.load(k.device);
    if (k.twins.get(.{ m.n, m.k })) |ok| return ok;
    const ok = try row.simd.twinExact(&k.simd.?, k.device, m);
    if (!ok) std.log.info("qwen27: {d}x{d} rows take simdgroup tiles at every width (the scalar twin's bits differ on this chip)", .{ m.n, m.k });
    try k.twins.put(k.allocator, .{ m.n, m.k }, ok);
    return ok;
}

/// Whether this shape's prompt rows may take simd_qmm's chunk pairs: checked against its tiles once per shape.
pub fn pairTwin(k: anytype, m: row.simd.Matrix) !bool {
    if (k.pair_twins.get(.{ m.n, m.k })) |ok| return ok;
    const ok = try row.simd.pairedExact(&k.simd.?, k.device, m);
    if (!ok and row.simd.pairs(m.n, 2, row.simd.splits(m.n))) std.log.info("qwen27: {d}x{d} rows keep simd_qmm's plain tiles (chunk pairs' bits differ on this chip)", .{ m.n, m.k });
    try k.pair_twins.put(k.allocator, .{ m.n, m.k }, ok);
    return ok;
}

pub fn ensureBuf(k: anytype, slot: *?mtl.Buffer, bytes: usize) !void {
    if (slot.* != null and slot.*.?.length() >= bytes) return;
    if (slot.*) |b| b.deinit();
    slot.* = null;
    slot.* = try k.device.buffer(bytes, mtl.ResourceOptions.private);
}

/// `c` through half operands on prompt rows (`half_rows` or more) where exact; reuses `k.fits` or sizes scratch.
pub fn pairHalfCall(k: anytype, m: row.simd.Matrix, c: row.simd.Call, x: Ref, rows: u32) !?PairHalf {
    if (rows < gpu.half_rows) return null;
    const ph = row.simd.callPairedHalf(&k.simd.?, c) orelse return null;
    const ok = k.pair_half_twins.get(.{ m.n, m.k }) orelse blk: {
        const exact = try row.simd.pairedHalfExact(&k.simd.?, k.device, m);
        if (!exact) std.log.info("qwen27: {d}x{d} rows keep fp32 chunk pairs (half operands' bits differ on this chip)", .{ m.n, m.k });
        try k.pair_half_twins.put(k.allocator, .{ m.n, m.k }, exact);
        break :blk exact;
    };
    if (!ok) return null;
    const reuse = if (k.fits) |f| std.meta.eql(f.x.buffer, x.buffer) and f.x.offset == x.offset and f.rows == rows and f.k == m.k else false;
    if (!reuse) {
        k.fits = null;
        try ensureBuf(k, &k.fits_words, row.simd.fitsBytes(m.k, rows));
        try ensureBuf(k, &k.prep_words, row.simd.prepBytes(m.k, rows, true));
    }
    return .{ .call = ph, .reuse = reuse };
}

/// `c` on tf_sq_prep_s's sums for prompt rows (`half_rows` or more) where it keeps the bits; sizes `sum_words`.
pub fn sumsCall(k: anytype, m: row.simd.Matrix, c: row.simd.Call, rows: u32) !?row.simd.Call {
    if (rows < gpu.half_rows) return null;
    const summed = row.simd.callSums(&k.simd.?, c) orelse return null;
    const ok = k.sum_twins.get(.{ m.n, m.k }) orelse blk: {
        const exact = try row.simd.summedExact(&k.simd.?, k.device, m);
        if (!exact) std.log.info("qwen27: {d}x{d} rows keep simd_qmm's chunk pairs' own sums (the prepass's bits differ on this chip)", .{ m.n, m.k });
        try k.sum_twins.put(k.allocator, .{ m.n, m.k }, exact);
        break :blk exact;
    };
    if (!ok) return null;
    try ensureBuf(k, &k.sum_words, row.simd.prepBytes(m.k, @import("gpu_frame.zig").max_rows, false));
    return summed;
}

/// `m`'s half-operand tiles over x's rows: only on the last norm's output at its rows, where they keep its bits.
pub fn halfCall(k: anytype, m: row.simd.Matrix, x: Ref, rows: u32, gn: usize) !?row.simd.Call {
    const f = k.fits orelse return null;
    if (!std.meta.eql(f.x.buffer, x.buffer) or f.x.offset != x.offset or f.rows != rows or f.k != m.k) return null;
    const c = (try row.simd.callHalf(&k.simd.?, m.n, m.k, rows, gn)) orelse return null;
    const ok = k.half_twins.get(.{ m.n, m.k }) orelse blk: {
        const exact = try row.simd.halfExact(&k.simd.?, k.device, m);
        if (!exact) std.log.info("qwen27: {d}x{d} rows keep simd_qmm's fp32 tiles (half operands' bits differ on this chip)", .{ m.n, m.k });
        try k.half_twins.put(k.allocator, .{ m.n, m.k }, exact);
        break :blk exact;
    };
    return if (ok) c else null;
}
