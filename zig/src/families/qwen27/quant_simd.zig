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

/// Checks tf_sq_glu's fused silu·mul staging against `mlp` + the scalar twin once per [n, k] shape.
pub fn gluTwin(k: anytype, m: row.simd.Matrix, width: u32) !bool {
    if (k.glu_twins.get(.{ m.n, m.k })) |ok| return ok;
    const ok = try gluExact(k, m, width);
    if (ok) {
        std.log.info("qwen27: {d}x{d} tf_sq_glu twin: bits match, fused", .{ m.n, m.k });
    } else {
        std.log.info("qwen27: {d}x{d} keeps the mlp dispatch (the fused glu scalar's bits differ on this chip)", .{ m.n, m.k });
    }
    try k.glu_twins.put(k.allocator, .{ m.n, m.k }, ok);
    return ok;
}

/// Checks tf_sq_nrm's staged norm_xs row against `normShift` + the scalar twin once per [n, k, shift, has_r].
pub fn nrmTwin(k: anytype, m: row.simd.Matrix, width: u32, shift: bool, has_r: bool) !bool {
    const key = .{ m.n, m.k, @intFromBool(shift), @intFromBool(has_r) };
    if (k.nrm_twins.get(key)) |ok| return ok;
    const ok = try nrmExact(k, m, width, shift, has_r);
    if (ok) {
        std.log.info("qwen27: {d}x{d} tf_sq_nrm twin: bits match, fused", .{ m.n, m.k });
    } else {
        std.log.info("qwen27: {d}x{d} keeps the norm dispatch (the fused nrm scalar's bits differ on this chip)", .{ m.n, m.k });
    }
    try k.nrm_twins.put(k.allocator, key, ok);
    return ok;
}

/// normShift + tf_sq_scalar vs tf_sq_nrm on one H + R pair at 1 and 2 rows; has_r picks the input_norm kind.
fn nrmExact(k: anytype, m: row.simd.Matrix, width: u32, shift: bool, has_r: bool) !bool {
    if (k.simd == null) k.simd = try row.simd.Pipelines.load(k.device);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const hbuf = try k.device.buffer(4 * width * 2, mtl.ResourceOptions.shared);
    defer hbuf.deinit();
    const rbuf = try k.device.buffer(4 * width * 2, mtl.ResourceOptions.shared);
    defer rbuf.deinit();
    const wt = try k.device.buffer(width * 2, mtl.ResourceOptions.shared);
    defer wt.deinit();
    var prng = std.Random.DefaultPrng.init(0x51d_0006);
    for (hbuf.slice(u16, 4 * width)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 2 - 1)) >> 16);
    for (rbuf.slice(u16, 4 * width)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 0.5)) >> 16);
    for (wt.slice(u16, width)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32))) >> 16);
    const eps = try k.device.buffer(4, mtl.ResourceOptions.shared);
    defer eps.deinit();
    eps.slice(f32, 1)[0] = 1e-6;
    const dims = try k.device.buffer(8, mtl.ResourceOptions.shared);
    defer dims.deinit();
    const xs = try k.device.buffer(@max(64, 2 * gpu.padded(2) * (width / 64) * 4), mtl.ResourceOptions.shared);
    defer xs.deinit();
    var hos: [2]mtl.Buffer = undefined;
    var xos: [2]mtl.Buffer = undefined;
    var outs: [2]mtl.Buffer = undefined;
    var got: usize = 0;
    defer for (hos[0..got], xos[0..got], outs[0..got]) |ho, xo, o| {
        ho.deinit();
        xo.deinit();
        o.deinit();
    };
    for (&hos, &xos, &outs) |*ho, *xo, *o| {
        ho.* = try k.device.buffer(4 * width * 2, mtl.ResourceOptions.shared);
        errdefer ho.deinit();
        xo.* = try k.device.buffer(4 * width * 2, mtl.ResourceOptions.shared);
        errdefer xo.deinit();
        o.* = try k.device.buffer(4 * m.n * 2, mtl.ResourceOptions.shared);
        errdefer o.deinit();
        got += 1;
    }
    const queue = try k.device.queue();
    defer queue.deinit();
    for ([_]usize{ 1, 2 }) |rows| {
        dims.slice(i32, 2)[0] = @intCast(rows);
        dims.slice(i32, 2)[1] = @intCast(gpu.padded(@intCast(rows)));
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try k.normShift(e, .{ .buffer = hbuf, .offset = 0 }, if (has_r) .{ .buffer = rbuf, .offset = 0 } else null, .{ .buffer = wt, .offset = 0 }, .{ .buffer = eps, .offset = 0 }, .{ .buffer = dims, .offset = 0 }, .{ .buffer = hos[0], .offset = 0 }, .{ .buffer = xos[0], .offset = 0 }, .{ .buffer = xs, .offset = 0 }, width, @intCast(rows), shift);
        e.barrier();
        row.simd.encode(e, try row.simd.call(&k.simd.?, m.n, m.k, rows, true, false, 0), m, xos[0], 0, outs[0], 0);
        e.barrier();
        row.simd.encodeNrm(e, try row.simd.callNrm(&k.simd.?, m.n, m.k, rows, 0, shift, has_r, m.n, has_r), m, hbuf, 0, outs[1], 0, rbuf, 0, wt, 0, eps, 0, hos[1], 0);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |why| {
            std.log.err("simd_qmm nrm check: {s}", .{why});
            return error.SimdCheckFailed;
        }
        if (!std.mem.eql(u16, outs[0].slice(u16, rows * m.n), outs[1].slice(u16, rows * m.n))) return false;
        if (has_r and !std.mem.eql(u16, hos[0].slice(u16, rows * width), hos[1].slice(u16, rows * width))) return false;
    }
    return true;
}

/// mlp + tf_sq_scalar vs tf_sq_glu on one gate|up row pair, at 1 and 2 rows.
fn gluExact(k: anytype, m: row.simd.Matrix, width: u32) !bool {
    if (k.simd == null) k.simd = try row.simd.Pipelines.load(k.device);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const fused = try k.device.buffer(4 * 2 * width * 2, mtl.ResourceOptions.shared);
    defer fused.deinit();
    var prng = std.Random.DefaultPrng.init(0x51d_0005);
    for (fused.slice(u16, 4 * 2 * width)) |*v| v.* = @truncate(@as(u32, @bitCast(prng.random().float(f32) * 2 - 1)) >> 16);
    const dims = try k.device.buffer(8, mtl.ResourceOptions.shared);
    defer dims.deinit();
    const act = try k.device.buffer(4 * width * 2, mtl.ResourceOptions.shared);
    defer act.deinit();
    const xs = try k.device.buffer(@max(64, 2 * gpu.padded(2) * (width / 64) * 4), mtl.ResourceOptions.shared);
    defer xs.deinit();
    var outs: [2]mtl.Buffer = undefined;
    var got: usize = 0;
    defer for (outs[0..got]) |o| o.deinit();
    for (&outs) |*o| {
        o.* = try k.device.buffer(4 * m.n * 2, mtl.ResourceOptions.shared);
        got += 1;
    }
    const queue = try k.device.queue();
    defer queue.deinit();
    for ([_]usize{ 1, 2 }) |rows| {
        dims.slice(i32, 2)[0] = @intCast(rows);
        dims.slice(i32, 2)[1] = @intCast(gpu.padded(@intCast(rows)));
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try k.mlp(e, .{ .buffer = fused, .offset = 0 }, .{ .buffer = fused, .offset = width * 2 }, .{ .buffer = dims, .offset = 0 }, .{ .buffer = act, .offset = 0 }, .{ .buffer = xs, .offset = 0 }, width, @intCast(rows));
        e.barrier();
        row.simd.encode(e, try row.simd.call(&k.simd.?, m.n, m.k, rows, true, false, 0), m, act, 0, outs[0], 0);
        e.barrier();
        row.simd.encodeGlu(e, try row.simd.callGlu(&k.simd.?, m.n, m.k, rows, 0), m, fused, 0, fused, width * 2, outs[1], 0);
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |why| {
            std.log.err("simd_qmm glu check: {s}", .{why});
            return error.SimdCheckFailed;
        }
        if (!std.mem.eql(u16, outs[0].slice(u16, rows * m.n), outs[1].slice(u16, rows * m.n))) return false;
    }
    return true;
}
