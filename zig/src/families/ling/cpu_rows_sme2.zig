//! TF_LING_SME2=1 (opt-in): four 8-lane accumulators per dot; aarch64 only, reorders cpu_rows.zig's sums (#7459).
const std = @import("std");
const builtin = @import("builtin");
const st = @import("core").safetensors;
const rounding = @import("bf16_round");
const sys = @import("sys");

const arm = builtin.cpu.arch == .aarch64 and builtin.os.tag == .linux;
const hwcap2_sme2: u64 = 1 << 37; // HWCAP2_SME2 in Linux's arch/arm64/include/uapi/asm/hwcap.h
const auxval = if (builtin.link_libc) std.c.getauxval else std.os.linux.getauxval;
pub const Mode = enum(u8) { unread, off, on, no_sme2 };
var mode = std.atomic.Value(Mode).init(.unread);

/// What the setting and AT_HWCAP2 allow: on only when asked on an aarch64 Linux host with SME2.
pub fn modeOf(asked: bool, hwcap2: u64) Mode {
    if (!asked) return .off;
    return if (arm and hwcap2 & hwcap2_sme2 != 0) .on else .no_sme2;
}

/// The setting, decided once per process; only the deciding caller logs.
pub fn on() bool {
    const m = mode.load(.acquire);
    if (m != .unread) return m == .on;
    const asked = sys.environment.read(bool, "TF_LING_SME2", false) catch false; // startup refuses bad text
    const v = modeOf(asked, if (arm) @as(u64, auxval(std.elf.AT.HWCAP2)) else 0);
    if (mode.cmpxchgStrong(.unread, v, .acq_rel, .acquire)) |won| return won == .on;
    switch (v) {
        .on => std.log.info("ling rows: four-way dot accumulators (TF_LING_SME2=1)", .{}),
        .no_sme2 => std.log.warn("TF_LING_SME2=1 needs aarch64 Linux with FEAT_SME2; rows keep the portable path", .{}),
        .unread, .off => {},
    }
    return v == .on;
}

fn weights8(comptime W: type, p: [*]align(1) const W) @Vector(8, f32) {
    const loaded: @Vector(8, W) = @as(*align(1) const [8]W, @ptrCast(p)).*;
    const little = if (builtin.cpu.arch.endian() == .little) loaded else @byteSwap(loaded);
    if (W == u16) {
        const widened: @Vector(8, u32) = @intCast(little);
        return @bitCast(widened << @splat(16));
    }
    return @bitCast(little);
}

fn dot(comptime W: type, row: [*]align(1) const W, input: [*]const f32, width: usize) f32 {
    var sums: [4]@Vector(8, f32) = .{ @splat(0), @splat(0), @splat(0), @splat(0) };
    var i: usize = 0;
    const block_end = width & ~@as(usize, 31);
    while (i < block_end) : (i +%= 32) {
        inline for (0..4) |k| {
            const w = weights8(W, row + i + k * 8);
            const a: @Vector(8, f32) = @as(*align(1) const [8]f32, @ptrCast(input + i + k * 8)).*;
            sums[k] = @mulAdd(@Vector(8, f32), a, w, sums[k]);
        }
    }
    var acc = @reduce(.Add, sums[0] + sums[1] + sums[2] + sums[3]);
    while (i < width) : (i += 1) {
        const bits = row[i];
        const v: f32 = if (W == u16) rounding.value(if (builtin.cpu.arch.endian() == .little) bits else @byteSwap(bits)) else @bitCast(if (builtin.cpu.arch.endian() == .little) bits else @byteSwap(bits));
        acc = @mulAdd(f32, input[i], v, acc);
    }
    return acc;
}

/// Same contract as cpu_rows.projectRangeTyped; the scalar tail keeps input order, the 32-wide blocks do not.
pub fn projectRange(t: st.Tensor, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    switch (t.dtype) {
        .bf16 => typed(u16, t.bytes.ptr, x, y, rows, width, outputs, rounded, lo, hi),
        .f32 => typed(u32, t.bytes.ptr, x, y, rows, width, outputs, rounded, lo, hi),
        else => unreachable,
    }
}

fn typed(comptime W: type, bytes: [*]const u8, x: []const f32, y: []f32, rows: usize, width: usize, outputs: usize, rounded: bool, lo: usize, hi: usize) void {
    const weights: [*]align(1) const W = @ptrCast(bytes);
    for (0..rows) |r| {
        const input = x.ptr + r * width;
        const output = y.ptr + r * outputs;
        for (lo..hi) |n| {
            const acc = dot(W, weights + n * width, input, width);
            output[n] = if (rounded) rounding.round32(acc) else acc;
        }
    }
}

test "mode gate: ask on aarch64-with-SME2 only" {
    const asked = struct {
        fn f(hwcap2: u64) Mode {
            return modeOf(true, hwcap2);
        }
    }.f;
    try std.testing.expectEqual(Mode.off, modeOf(false, hwcap2_sme2));
    try std.testing.expectEqual(Mode.off, modeOf(false, 0));
    const got = asked(hwcap2_sme2);
    if (arm) {
        try std.testing.expectEqual(Mode.on, got);
        try std.testing.expectEqual(Mode.no_sme2, asked(0));
    } else {
        try std.testing.expectEqual(Mode.no_sme2, got);
    }
}

test "four-way dot matches an ordered multiply-accumulate within fp tolerance and exact on exact inputs" {
    const w_bits = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x4080, 0xbf80, 0x0000, 0x3f00, 0x3f80 };
    var weights_bytes: [64 * 2]u8 = undefined;
    var x_in: [64]f32 = undefined;
    for (0..64) |i| x_in[i] = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    const w16: [*]align(1) const u16 = @ptrCast(&weights_bytes);
    for (0..64) |i| std.mem.writeInt(u16, weights_bytes[i * 2 ..][0..2], w_bits[i % 8], .little);
    var want: f32 = 0;
    for (0..64) |i| want = @mulAdd(f32, x_in[i], rounding.value(w16[i]), want);
    try std.testing.expectEqual(want, dot(u16, w16, &x_in, 64));
    const f32_bits = [_]u32{ 0x3f800000, 0x40000000, 0xbf800000, 0x00000001 };
    var f32_bytes: [40 * 4]u8 = undefined;
    const w32: [*]align(1) const u32 = @ptrCast(&f32_bytes);
    for (0..40) |i| std.mem.writeInt(u32, f32_bytes[i * 4 ..][0..4], f32_bits[i % 4], .little);
    var want32: f32 = 0;
    for (0..40) |i| want32 = @mulAdd(f32, x_in[i], @as(f32, @bitCast(f32_bits[i % 4])), want32);
    try std.testing.expectEqual(want32, dot(u32, w32, &x_in, 40));
}

test "projectRange writes every output column" {
    var bytes: [4 * 8]u8 = undefined;
    for (0..4) |i| std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(@as(f32, @floatFromInt(i + 1))), .little);
    const t = st.Tensor{ .dtype = .f32, .rank = 2, .shape = .{ 2, 2, 1, 1, 1 }, .bytes = &bytes };
    const x = [_]f32{ 1, 2 };
    var y = [_]f32{ 0, 0 };
    projectRange(t, &x, &y, 1, 2, 2, false, 0, 2);
    try std.testing.expectEqual(@as(f32, 5), y[0]);
    try std.testing.expectEqual(@as(f32, 11), y[1]);
}
