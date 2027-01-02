//! SIMD-vectorized, thread-parallel lossless BF16 wire validation and staging kernels matching <mongrelkv.h>.
const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");
const c = types.c;

const max_workers: usize = 16;

fn encodeError(err: types.Error) u16 {
    return switch (err) {
        error.Disabled => 1,
        error.InvalidRequest => 2,
        error.SecurityViolation => 3,
        error.SizeLimit => 4,
        error.IntegrityMismatch => 5,
        error.ManifestInvalid => 6,
        error.HmacFailed => 7,
        error.ProvenanceMismatch => 8,
        error.WireInvalid => 9,
        error.UnsupportedQuantization => 15,
        error.RopeForbidden => 10,
        error.UnsupportedArchitecture => 11,
        error.GeometryMismatch => 12,
        error.NumericInvalid => 13,
        error.OutOfMemory => 14,
    };
}

fn decodeError(code: u16) types.Error {
    return switch (code) {
        1 => error.Disabled,
        2 => error.InvalidRequest,
        3 => error.SecurityViolation,
        4 => error.SizeLimit,
        5 => error.IntegrityMismatch,
        6 => error.ManifestInvalid,
        7 => error.HmacFailed,
        8 => error.ProvenanceMismatch,
        9 => error.WireInvalid,
        10 => error.RopeForbidden,
        11 => error.UnsupportedArchitecture,
        12 => error.GeometryMismatch,
        13 => error.NumericInvalid,
        14 => error.OutOfMemory,
        15 => error.UnsupportedQuantization,
        else => error.WireInvalid,
    };
}

/// Bounded parallel-for using `std.Thread` workers with guaranteed join-all and inline fallback on spawn failure.
pub fn parallelFor(
    n_tasks: usize,
    ctx: anytype,
    comptime worker_fn: fn (@TypeOf(ctx), usize) types.Error!void,
) types.Error!void {
    if (n_tasks == 0) return;
    if (n_tasks == 1 or builtin.single_threaded) {
        for (0..n_tasks) |i| try worker_fn(ctx, i);
        return;
    }

    const cpu_count = std.Thread.getCpuCount() catch 1;
    const n_workers = @min(n_tasks, @min(max_workers, @max(@as(usize, 1), cpu_count)));
    if (n_workers <= 1) {
        for (0..n_tasks) |i| try worker_fn(ctx, i);
        return;
    }

    const Ctx = @TypeOf(ctx);
    const Shared = struct {
        next: std.atomic.Value(usize),
        first_err: std.atomic.Value(u16),
        n_tasks: usize,
        ctx: Ctx,

        fn run(self: *@This()) void {
            while (true) {
                if (self.first_err.load(.acquire) != 0) return;
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.n_tasks) return;
                worker_fn(self.ctx, idx) catch |err| {
                    const code = encodeError(err);
                    _ = self.first_err.cmpxchgStrong(0, code, .acq_rel, .acquire);
                    return;
                };
            }
        }
    };

    var shared: Shared = .{
        .next = std.atomic.Value(usize).init(0),
        .first_err = std.atomic.Value(u16).init(0),
        .n_tasks = n_tasks,
        .ctx = ctx,
    };

    var threads: [max_workers - 1]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |t| t.join();

    for (0..(n_workers - 1)) |_| {
        if (std.Thread.spawn(.{}, Shared.run, .{&shared})) |t| {
            threads[spawned] = t;
            spawned += 1;
        } else |_| {
            break;
        }
    }

    shared.run();

    for (threads[0..spawned]) |t| t.join();
    spawned = 0;

    const err_code = shared.first_err.load(.acquire);
    if (err_code != 0) return decodeError(err_code);
}

inline fn readU16Le(p: [*]const u8) u16 {
    return std.mem.readInt(u16, p[0..2], .little);
}

/// Bit-exact IEEE-754 binary16 -> binary32 matching `mk_f16_to_f32_finite` across all 65,536 bit patterns.
pub inline fn f16BitsToF32Finite(bits: u16) types.Error!f32 {
    if ((bits & 0x7C00) == 0x7C00) return error.NumericInvalid;
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Vectorized 8-wide FP32 -> BF16 round-to-nearest-even matching `mk_f32_to_bf16_finite` (rejects NaN/Inf/overflow).
pub inline fn f32Vec8ToBf16Finite(v: @Vector(8, f32)) types.Error!@Vector(8, u16) {
    const u: @Vector(8, u32) = @bitCast(v);
    const exp_mask: @Vector(8, u32) = @splat(0x7F80_0000);
    if (@reduce(.Or, (u & exp_mask) == exp_mask)) return error.NumericInvalid;
    const lsb: @Vector(8, u32) = (u >> @as(@Vector(8, u5), @splat(16))) & @as(@Vector(8, u32), @splat(1));
    const rounded: @Vector(8, u32) = u +% (@as(@Vector(8, u32), @splat(0x7FFF)) +% lsb);
    const bf_u32: @Vector(8, u32) = rounded >> @as(@Vector(8, u5), @splat(16));
    const bf_exp: @Vector(8, u32) = @splat(0x7F80);
    if (@reduce(.Or, (bf_u32 & bf_exp) == bf_exp)) return error.NumericInvalid;
    return @truncate(bf_u32);
}

pub fn f32SliceToBf16Slice(src: []const f32, dst: []u16) types.Error!void {
    if (src.len != dst.len) return error.GeometryMismatch;
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const v: @Vector(8, f32) = src[i..][0..8].*;
        const bf = try f32Vec8ToBf16Finite(v);
        dst[i..][0..8].* = bf;
    }
    while (i < src.len) : (i += 1) {
        dst[i] = try types.f32ToBf16Finite(src[i]);
    }
}

pub fn checkFiniteF32Slice(src: []const f32) types.Error!void {
    const exp_mask: @Vector(8, u32) = @splat(0x7F80_0000);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const v: @Vector(8, f32) = src[i..][0..8].*;
        const u: @Vector(8, u32) = @bitCast(v);
        if (@reduce(.Or, (u & exp_mask) == exp_mask)) return error.NumericInvalid;
    }
    while (i < src.len) : (i += 1) {
        if (!std.math.isFinite(src[i])) return error.NumericInvalid;
    }
}

pub fn copyFiniteF32Slice(src: []const f32, dst: []f32) types.Error!void {
    if (src.len != dst.len) return error.GeometryMismatch;
    const exp_mask: @Vector(8, u32) = @splat(0x7F80_0000);
    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const v: @Vector(8, f32) = src[i..][0..8].*;
        const u: @Vector(8, u32) = @bitCast(v);
        if (@reduce(.Or, (u & exp_mask) == exp_mask)) return error.NumericInvalid;
        dst[i..][0..8].* = v;
    }
    while (i < src.len) : (i += 1) {
        if (!std.math.isFinite(src[i])) return error.NumericInvalid;
        dst[i] = src[i];
    }
}

/// Vectorized BF16 wire finiteness check (`(bits & 0x7F80) == 0x7F80` rejected).
pub fn bf16WireValidateFinite(wire: []const u8) types.Error!void {
    if ((wire.len & 1) != 0) return error.WireInvalid;
    const n = wire.len / 2;
    var i: usize = 0;
    if (comptime builtin.cpu.arch.endian() == .little) {
        const exp_mask: @Vector(16, u16) = @splat(0x7F80);
        while (i + 16 <= n) : (i += 16) {
            const raw: [32]u8 = wire[i * 2 ..][0..32].*;
            const v: @Vector(16, u16) = @bitCast(raw);
            if (@reduce(.Or, (v & exp_mask) == exp_mask)) return error.NumericInvalid;
        }
    }
    while (i < n) : (i += 1) {
        const bits = readU16Le(wire.ptr + i * 2);
        if ((bits & 0x7F80) == 0x7F80) return error.NumericInvalid;
    }
}

/// Direct BF16 wire -> BF16 slice (single-pass SIMD finite check + store, or direct `@memcpy` when `already_verified`).
pub fn bf16WireToBf16Slice(wire: []const u8, dst: []u16, already_verified: bool) types.Error!void {
    if (wire.len != dst.len * 2) return error.WireInvalid;
    if (comptime builtin.cpu.arch.endian() == .little) {
        if (already_verified) {
            if (wire.len > 0) @memcpy(std.mem.sliceAsBytes(dst), wire);
            return;
        }
        const exp_mask: @Vector(16, u16) = @splat(0x7F80);
        var i: usize = 0;
        while (i + 16 <= dst.len) : (i += 16) {
            const raw: [32]u8 = wire[i * 2 ..][0..32].*;
            const v: @Vector(16, u16) = @bitCast(raw);
            if (@reduce(.Or, (v & exp_mask) == exp_mask)) return error.NumericInvalid;
            dst[i..][0..16].* = v;
        }
        while (i < dst.len) : (i += 1) {
            const bits = readU16Le(wire.ptr + i * 2);
            if ((bits & 0x7F80) == 0x7F80) return error.NumericInvalid;
            dst[i] = bits;
        }
    } else {
        for (0..dst.len) |i| {
            const bits = readU16Le(wire.ptr + i * 2);
            if (!already_verified and (bits & 0x7F80) == 0x7F80) return error.NumericInvalid;
            dst[i] = bits;
        }
    }
}

/// Exact lossless BF16 wire -> FP32 widening (8-wide SIMD, rejects NaN/Inf).
pub fn bf16WireToF32(data: []const u8, dst: []f32) types.Error!void {
    if (data.len != dst.len * 2) return error.WireInvalid;
    var i: usize = 0;
    if (comptime builtin.cpu.arch.endian() == .little) {
        const exp_mask: @Vector(8, u16) = @splat(0x7F80);
        while (i + 8 <= dst.len) : (i += 8) {
            const raw: [16]u8 = data[i * 2 ..][0..16].*;
            const bf: @Vector(8, u16) = @bitCast(raw);
            if (@reduce(.Or, (bf & exp_mask) == exp_mask)) return error.NumericInvalid;
            const u32v: @Vector(8, u32) = @as(@Vector(8, u32), bf) << @as(@Vector(8, u5), @splat(16));
            dst[i..][0..8].* = @bitCast(u32v);
        }
    }
    while (i < dst.len) : (i += 1) {
        const bits = readU16Le(data.ptr + i * 2);
        if ((bits & 0x7F80) == 0x7F80) return error.NumericInvalid;
        dst[i] = types.bf16ToF32(bits);
    }
}

/// Slice BF16 wire bytes for `[elem_start .. elem_start + elem_count)`; refuses quantized MKKV formats.
pub fn sliceMkkvWireRange(
    data: []const u8,
    scales_f16: []const u8,
    quant: c.mk_mkkv_quant_t,
    elem_start: usize,
    elem_count: usize,
) types.Error!struct { data: []const u8, scales: []const u8 } {
    if (quant == c.MK_MKKV_QUANT_INT8_G32 or quant == c.MK_MKKV_QUANT_INT4_G32) {
        return error.UnsupportedQuantization;
    }
    if (quant != c.MK_MKKV_QUANT_BF16 or scales_f16.len != 0) return error.WireInvalid;
    const b0 = std.math.mul(usize, elem_start, 2) catch return error.WireInvalid;
    const blen = std.math.mul(usize, elem_count, 2) catch return error.WireInvalid;
    if (b0 > data.len or blen > data.len - b0) return error.WireInvalid;
    return .{ .data = data[b0..][0..blen], .scales = &.{} };
}

/// Lossless MKKV wire -> BF16 copy for BF16 payloads only; refuses quantized formats.
pub fn mkkvWireRangeToBf16(
    data: []const u8,
    scales_f16: []const u8,
    quant: c.mk_mkkv_quant_t,
    elem_start: usize,
    dst: []u16,
    already_verified: bool,
) types.Error!void {
    if (quant == c.MK_MKKV_QUANT_INT8_G32 or quant == c.MK_MKKV_QUANT_INT4_G32) {
        return error.UnsupportedQuantization;
    }
    if (quant != c.MK_MKKV_QUANT_BF16) return error.WireInvalid;
    const sub = try sliceMkkvWireRange(data, scales_f16, quant, elem_start, dst.len);
    try bf16WireToBf16Slice(sub.data, dst, already_verified);
}

/// Refuses non-BF16 hybrid KV wire imports (MongrelKV v1.0.0 defines only F16=0 and Q8_0=1 wire tags).
pub fn hybridKvWireToBf16(
    wire: []const u8,
    kv_type: u8,
    n_elems: usize,
    dst: []u16,
) types.Error!void {
    _ = wire;
    _ = n_elems;
    _ = dst;
    if (kv_type == 0 or kv_type == 1) return error.UnsupportedQuantization;
    return error.WireInvalid;
}
