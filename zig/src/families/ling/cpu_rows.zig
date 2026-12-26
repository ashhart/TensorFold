//! Portable BF16/F32 dense rows and RMS normalization for the Ling CPU path.
const std = @import("std");
const st = @import("core").safetensors;
const rounding = @import("bf16_round");
const sme2 = @import("cpu_rows_sme2.zig");
pub const Tensor = st.Tensor;

pub fn value(t: st.Tensor, i: usize) f32 {
    return switch (t.dtype) {
        .bf16 => rounding.value(std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little)),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[i * 4 ..][0..4], .little)),
        else => unreachable,
    };
}

pub fn check(t: st.Tensor, shape: []const usize) !void {
    if (t.dtype != .bf16 and t.dtype != .f32) return error.UnsupportedCpuDType;
    if (t.rank != shape.len or !std.mem.eql(usize, t.shape[0..t.rank], shape)) return error.CpuTensorShape;
    var n: usize = t.dtype.size();
    for (shape) |d| n = try std.math.mul(usize, n, d);
    if (t.bytes.len != n) return error.CpuTensorShape;
}

pub fn round(x: f32) f32 {
    return rounding.round32(x);
}

pub fn sigmoid(x: f32) f32 {
    if (x >= 0) return 1 / (1 + @exp(-x));
    const e = @exp(x);
    return e / (1 + e);
}

pub fn project(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool) !void {
    try check(t, &.{ outputs, width });
    if (rows == 0 or width == 0 or outputs == 0 or x.len != try std.math.mul(usize, rows, width) or
        y.len != try std.math.mul(usize, rows, outputs)) return error.CpuRowShape;
    projectRange(t, x, y, rows, width, outputs, rounded, 0, outputs);
}

// Whole shapes and byte spans are checked by every caller before this dispatcher.
pub fn projectRange(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    if (sme2.on()) return sme2.projectRange(t, x, y, rows, width, outputs, rounded, lo, hi);
    switch (t.dtype) {
        .bf16 => projectRangeTyped(u16, t.bytes.ptr, x, y, rows, width, outputs, rounded, lo, hi),
        .f32 => projectRangeTyped(u32, t.bytes.ptr, x, y, rows, width, outputs, rounded, lo, hi),
        else => unreachable,
    }
}
fn nativeLittle(comptime T: type, v: T) T {
    return if (@import("builtin").cpu.arch.endian() == .little) v else @byteSwap(v);
}
fn weights8(comptime W: type, p: [*]align(1) const W) @Vector(8, f32) {
    const loaded: @Vector(8, W) = @as(*align(1) const [8]W, @ptrCast(p)).*;
    const little = if (@import("builtin").cpu.arch.endian() == .little) loaded else @byteSwap(loaded);
    if (W == u16) {
        const widened: @Vector(8, u32) = @intCast(little);
        return @bitCast(widened << @splat(16));
    }
    return @bitCast(little);
}
fn projectRangeTyped(comptime W: type, bytes: [*]const u8, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    const weights: [*]align(1) const W = @ptrCast(bytes);
    var r: usize = 0;
    inline for (.{ 4, 2, 1 }) |batch| {
        while (rows - r >= batch) : (r += batch) {
            projectTile(W, batch, weights, x.ptr + r * width, y.ptr + r * outputs, width, outputs, rounded, lo, hi);
        }
    }
}

fn projectTile(comptime W: type, comptime batch: usize, weights: [*]align(1) const W, x: [*]const f32, y: [*]f32, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    const V = @Vector(8, f32);
    const vector_end = width & ~@as(usize, 7);
    for (lo..hi) |n| {
        const row = weights + n * width;
        var sums: [batch]V = @splat(@splat(0));
        // Load and widen each weight once for the tile without changing any dot's accumulation order.
        var i: usize = 0;
        while (i < vector_end) : (i +%= 8) {
            const w = weights8(W, row + i);
            inline for (0..batch) |r| {
                const a: V = @as(*align(1) const [8]f32, @ptrCast(x + r * width + i)).*;
                sums[r] = @mulAdd(V, a, w, sums[r]);
            }
        }
        var tail: [batch]f32 = undefined;
        inline for (0..batch) |r| tail[r] = @reduce(.Add, sums[r]);
        while (i < width) : (i += 1) {
            const bits = nativeLittle(W, row[i]);
            const v: f32 = if (W == u16) rounding.value(bits) else @bitCast(bits);
            inline for (0..batch) |r| tail[r] = @mulAdd(f32, x[r * width + i], v, tail[r]);
        }
        inline for (0..batch) |r| y[r * outputs + n] = if (rounded) round(tail[r]) else tail[r];
    }
}

/// Split output columns only: each dot retains the same reduction order at every thread count.
pub fn projectOn(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, threads: usize) !void {
    if (threads == 0 or threads > 8) return error.CpuThreadCount;
    try check(t, &.{ outputs, width });
    if (rows == 0 or width == 0 or outputs == 0 or x.len != try std.math.mul(usize, rows, width) or y.len != try std.math.mul(usize, rows, outputs)) return error.CpuRowShape;
    const n = @min(threads, outputs);
    var workers: [7]std.Thread = undefined;
    var made: usize = 0;
    defer for (workers[0..made]) |worker| worker.join();
    for (0..n - 1) |i| {
        workers[made] = try std.Thread.spawn(.{}, projectRange, .{ t, x, y, rows, width, outputs, rounded, i * outputs / n, (i + 1) * outputs / n });
        made += 1;
    }
    projectRange(t, x, y, rows, width, outputs, rounded, (n - 1) * outputs / n, outputs);
}

pub fn norm(x: []const f32, w: []const f32, y: []f32, rows: usize, width: usize, eps: f32) !void {
    if (width == 0 or w.len != width or x.len != rows * width or y.len != x.len) return error.CpuRowShape;
    for (0..rows) |r| {
        const row = x[r * width ..][0..width];
        var ss: f32 = 0;
        for (row) |v| ss += v * v;
        const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(width)) + eps);
        for (row, w, y[r * width ..][0..width]) |v, weight, *out| out.* = round(round(v * inv) * weight);
    }
}

test "dense rows reject malformed views and preserve nonfinite inputs" {
    const bytes = [_]u8{ 0x80, 0x3f, 0x00, 0x40 };
    const w = st.Tensor{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 2, 1, 1, 1 }, .bytes = &bytes };
    var out: [1]f32 = undefined;
    try project(w, &.{ 3, 4 }, &out, 1, 2, 1, false);
    try std.testing.expectEqual(@as(f32, 11), out[0]);
    try std.testing.expectError(error.CpuTensorShape, project(w, &.{3}, &out, 1, 1, 1, false));
    try project(w, &.{ std.math.nan(f32), 4 }, &out, 1, 2, 1, false);
    try std.testing.expect(std.math.isNan(out[0]));
}

test "unaligned BF16 vector loads preserve all encodings including signed zero and NaN payloads" {
    var bytes: [17]u8 = undefined;
    const tensor = Tensor{ .dtype = .bf16, .rank = 2, .shape = .{ 1, 8, 1, 1, 1 }, .bytes = bytes[1..] };
    for (0..8192) |group| {
        for (0..8) |lane| std.mem.writeInt(u16, bytes[1 + lane * 2 ..][0..2], @intCast(group * 8 + lane), .little);
        const got: [8]f32 = weights8(u16, @ptrCast(bytes[1..].ptr));
        for (got, 0..) |v, lane| try std.testing.expectEqual(@as(u32, @bitCast(value(tensor, lane))), @as(u32, @bitCast(v)));
    }
}

test "unaligned F32 vector loads preserve exact payload bits" {
    const bits = [_]u32{ 0, 0x80000000, 0x3f800000, 0xbf800000, 0x00000001, 0x7f800000, 0x7fc00123, 0x7f800001 };
    var bytes: [33]u8 = undefined;
    for (bits, 0..) |v, i| std.mem.writeInt(u32, bytes[1 + i * 4 ..][0..4], v, .little);
    const got: [8]f32 = weights8(u32, @ptrCast(bytes[1..].ptr));
    for (got, bits) |v, want| try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
}

test "dense tiles preserve the single-row arithmetic and output range" {
    const width = 37;
    const outputs = 11;
    var rng = std.Random.DefaultPrng.init(0xde20d581);
    const random = rng.random();
    var x: [8 * width]f32 = undefined;
    for (&x) |*v| v.* = random.float(f32) - 0.5;
    x[4] = -0.0;
    inline for (.{ u16, u32 }) |W| {
        var raw: [1 + outputs * width * @sizeOf(W)]u8 = undefined;
        for (0..outputs * width) |i| {
            const v = random.float(f32) - 0.5;
            const bits: u32 = @bitCast(v);
            const encoded: W = if (W == u16) @truncate(bits >> 16) else bits;
            std.mem.writeInt(W, raw[1 + i * @sizeOf(W) ..][0..@sizeOf(W)], encoded, .little);
        }
        const t: Tensor = .{
            .dtype = if (W == u16) .bf16 else .f32,
            .rank = 2,
            .shape = .{ outputs, width, 1, 1, 1 },
            .bytes = raw[1..],
        };
        for ([_]bool{ false, true }) |rounded| {
            var want: [8 * outputs]f32 = @splat(1234);
            for (0..8) |r| projectRange(t, x[r * width ..][0..width], want[r * outputs ..][0..outputs], 1, width, outputs, rounded, 1, outputs - 1);
            for (2..9) |count| {
                var got: [8 * outputs]f32 = @splat(1234);
                projectRange(t, x[0 .. count * width], got[0 .. count * outputs], count, width, outputs, rounded, 1, outputs - 1);
                try std.testing.expectEqualSlices(u8, std.mem.asBytes(&want)[0 .. count * outputs * 4], std.mem.asBytes(&got)[0 .. count * outputs * 4]);
            }
        }
    }
}
