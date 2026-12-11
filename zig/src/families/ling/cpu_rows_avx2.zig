//! TF_LING_AVX2=1 (opt-in): four 8-lane accumulators per dot; x86_64 Linux only, reorders cpu_rows.zig's sums.
const std = @import("std");
const builtin = @import("builtin");
const st = @import("core").safetensors;
const rounding = @import("bf16_round");
const sys = @import("sys");

const x86 = builtin.cpu.arch == .x86_64 and builtin.os.tag == .linux;
pub const Mode = enum(u8) { unread, off, on, no_avx2 };
var mode = std.atomic.Value(Mode).init(.unread);

/// What the setting and the host's CPUID allow: on only when asked on an x86_64 Linux host with AVX2.
pub fn modeOf(asked: bool, avx2_ok: bool) Mode {
    if (!asked) return .off;
    return if (x86 and avx2_ok) .on else .no_avx2;
}

fn cpuid(leaf: u32, sub: u32) [4]u32 {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [a] "={eax}" (eax),
          [b] "={ebx}" (ebx),
          [c] "={ecx}" (ecx),
          [d] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [sub] "{ecx}" (sub),
    );
    return .{ eax, ebx, ecx, edx };
}

/// AVX2 is usable only when the OS also saves YMM state: OSXSAVE + AVX in leaf 1, XCR0 SSE+YMM set, AVX2 in leaf 7.
pub fn hostAvx2() bool {
    if (x86) {
        const leaf1 = cpuid(1, 0);
        if (leaf1[2] & (1 << 27) == 0 or leaf1[2] & (1 << 28) == 0) return false;
        var lo: u32 = undefined;
        var hi: u32 = undefined;
        asm volatile ("xgetbv"
            : [a] "={eax}" (lo),
              [d] "={edx}" (hi),
            : [c] "{ecx}" (@as(u32, 0)),
        );
        if ((@as(u64, hi) << 32 | lo) & 0x6 != 0x6) return false;
        return cpuid(7, 0)[1] & (1 << 5) != 0;
    }
    return false;
}

/// The setting, decided once per process; only the deciding caller logs.
pub fn on() bool {
    const m = mode.load(.acquire);
    if (m != .unread) return m == .on;
    const asked = sys.environment.read(bool, "TF_LING_AVX2", false) catch false; // startup refuses bad text
    const v = modeOf(asked, x86 and hostAvx2());
    if (mode.cmpxchgStrong(.unread, v, .acq_rel, .acquire)) |won| return won == .on;
    switch (v) {
        .on => std.log.info("ling rows: four-way dot accumulators (TF_LING_AVX2=1)", .{}),
        .no_avx2 => std.log.warn("TF_LING_AVX2=1 needs x86_64 Linux with AVX2; rows keep the portable path", .{}),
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

test "mode gate: ask on x86_64-with-AVX2 only" {
    try std.testing.expectEqual(Mode.off, modeOf(false, true));
    try std.testing.expectEqual(Mode.off, modeOf(false, false));
    if (x86) {
        try std.testing.expectEqual(Mode.on, modeOf(true, true));
        try std.testing.expectEqual(Mode.no_avx2, modeOf(true, false));
    } else {
        try std.testing.expectEqual(Mode.no_avx2, modeOf(true, true));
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
