//! bf16 helpers, and a 640 tile's resized tables in the release's own fp32 steps (measured bit for bit, black box).
const std = @import("std");

pub fn bf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

pub const widen = @import("bf16_round").value;

/// Keys' cubic kernel (a = -0.5) at x >= 0, in fp32 with fused steps, as the release's resize rounds it.
fn cubic(x: f32) f32 {
    const a: f32 = -0.5;
    if (x < 1) return @mulAdd(f32, @mulAdd(f32, a + 2, x, -(a + 3)) * x, x, 1);
    if (x < 2) return @mulAdd(f32, @mulAdd(f32, @mulAdd(f32, a, x, -(5 * a)), x, 8 * a), x, -(4 * a));
    return 0;
}

/// One output's taps: inputs `lo` .. `lo + w.len` with their weights.
const Taps = struct { lo: usize, w: []f32 };

/// Antialiased bicubic shrink taps, all in fp32: output i centred at (i + 0.5) scale, weights divided by their sum.
fn bicubicTaps(a: std.mem.Allocator, n_in: usize, n_out: usize) ![]Taps {
    std.debug.assert(n_out <= n_in);
    const scale = @as(f32, @floatFromInt(n_in)) / @as(f32, @floatFromInt(n_out));
    const support = 2 * scale;
    const inv = 1 / scale;
    const out = try a.alloc(Taps, n_out);
    for (out, 0..) |*t, i| {
        const centre = scale * (@as(f32, @floatFromInt(i)) + 0.5);
        const lo: usize = @intCast(@max(@as(i64, @intFromFloat(centre - support + 0.5)), 0));
        const hi: usize = @intCast(@min(@as(i64, @intFromFloat(centre + support + 0.5)), @as(i64, @intCast(n_in))));
        t.* = .{ .lo = lo, .w = try a.alloc(f32, hi - lo) };
        var total: f32 = 0;
        for (t.w, lo..) |*w, j| {
            w.* = cubic(@abs(@mulAdd(f32, @as(f32, @floatFromInt(j)) - centre, inv, 0.5 * inv)));
            total += w.*;
        }
        for (t.w) |*w| w.* /= total;
    }
    return out;
}

const lanes = std.simd.suggestVectorLength(f32) orelse 1;
const FloatVec = @Vector(lanes, f32);
const BitsVec = @Vector(lanes, u32);

fn scalarValue(v: anytype) f32 {
    return if (@TypeOf(v) == u16) widen(v) else v;
}

fn vectorValues(src: anytype) FloatVec {
    if (@TypeOf(src[0]) == f32) return src[0..lanes].*;
    const halves: @Vector(lanes, u16) = src[0..lanes].*;
    return @bitCast(@as(BitsVec, halves) << @splat(16));
}

fn scalarChannels(src: anytype, step: usize, weights: []const f32, out: anytype) void {
    for (out, 0..) |*dst, c| {
        var sum = scalarValue(src[c]) * weights[0];
        for (weights[1..], 1..) |w, j| sum = @mulAdd(f32, scalarValue(src[j * step + c]), w, sum);
        dst.* = if (@TypeOf(dst.*) == f32) sum else bf16(sum);
    }
}

fn storeFinite(out: anytype, sum: FloatVec, bits: BitsVec) void {
    if (@TypeOf(out[0]) == f32) {
        out[0..lanes].* = sum;
    } else {
        const even = (bits >> @splat(16)) & @as(BitsVec, @splat(1));
        const rounded: @Vector(lanes, u16) = @truncate((bits +% @as(BitsVec, @splat(0x7fff)) +% even) >> @splat(16));
        out[0..lanes].* = rounded;
    }
}

/// A lane owns one channel; all lanes keep the scalar tap order and the fused steps.
fn tapChannels(src: anytype, step: usize, t: Taps, out: anytype) void {
    const first = src[t.lo * step ..];
    var c: usize = 0;
    if (lanes > 1) while (c + lanes <= out.len) : (c += lanes) {
        var sum = vectorValues(first[c..]) * @as(FloatVec, @splat(t.w[0]));
        for (t.w[1..], 1..) |w, j| sum = @mulAdd(FloatVec, vectorValues(first[j * step + c ..]), @splat(w), sum);
        const bits: BitsVec = @bitCast(sum);
        const exponent = bits & @as(BitsVec, @splat(0x7f800000));
        if (@reduce(.Or, exponent == @as(BitsVec, @splat(0x7f800000)))) {
            scalarChannels(first[c..], step, t.w, out[c..][0..lanes]);
        } else {
            storeFinite(out[c..], sum, bits);
        }
    };
    scalarChannels(first[c..], step, t.w, out[c..]);
}

fn gridInto(gpa: std.mem.Allocator, src: []const u16, n_in: usize, n_out: usize, ch: usize, out: anytype) !void {
    std.debug.assert(src.len == n_in * n_in * ch and out.len == n_out * n_out * ch);
    if (out.len == 0) return;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const taps = try bicubicTaps(a, n_in, n_out);
    const s = @intFromPtr(src.ptr);
    const d = @intFromPtr(out.ptr);
    const alias = if (s <= d) d - s < std.mem.sliceAsBytes(src).len else s - d < std.mem.sliceAsBytes(out).len;
    // Keep a small stripe in scratch, except when the whole source must be read before an overlapping write.
    const stripe = if (alias) n_out else @min(n_out, 4);
    const mid = try a.alloc(f32, n_in * stripe * ch);
    var x0: usize = 0;
    while (x0 < n_out) : (x0 += stripe) {
        const width = @min(stripe, n_out - x0);
        for (0..n_in) |y| for (taps[x0..][0..width], 0..) |t, x| {
            tapChannels(src[y * n_in * ch ..], ch, t, mid[(y * width + x) * ch ..][0..ch]);
        };
        for (taps, 0..) |t, y| for (0..width) |x| {
            tapChannels(mid[x * ch ..], width * ch, t, out[(y * n_out + x0 + x) * ch ..][0..ch]);
        };
    }
}

/// Rows [n_in^2, ch] bf16 shrunk to fp32 [n_out^2, ch] by the bicubic taps, along each row first, then down columns.
pub fn bicubicGrid32(gpa: std.mem.Allocator, src: []const u16, n_in: usize, n_out: usize, ch: usize, out: []f32) !void {
    try gridInto(gpa, src, n_in, n_out, ch, out);
}

/// bicubicGrid32, each value then rounded to bf16 (the tables the encoder adds).
pub fn bicubicGrid(gpa: std.mem.Allocator, src: []const u16, n_in: usize, n_out: usize, ch: usize, out: []u16) !void {
    try gridInto(gpa, src, n_in, n_out, ch, out);
}

/// Rows [n_in, ch] bf16 resized linearly to fp32 [n_out, ch]: output i at max(fma(scale, i + 0.5, -0.5), 0), fused.
pub fn linearRows32(src: []const u16, n_in: usize, n_out: usize, ch: usize, out: []f32) void {
    std.debug.assert(src.len == n_in * ch and out.len == n_out * ch);
    const scale = @as(f32, @floatFromInt(n_in)) / @as(f32, @floatFromInt(n_out));
    for (0..n_out) |i| {
        const x = @max(@mulAdd(f32, scale, @as(f32, @floatFromInt(i)) + 0.5, -0.5), 0);
        const lo: usize = @intFromFloat(x);
        const hi = if (lo < n_in - 1) lo + 1 else lo;
        const f1 = x - @as(f32, @floatFromInt(lo));
        const f0 = 1 - f1;
        for (out[i * ch ..][0..ch], 0..) |*o, c| {
            o.* = @mulAdd(f32, widen(src[lo * ch + c]), f0, widen(src[hi * ch + c]) * f1);
        }
    }
}

/// linearRows32, each value then rounded to bf16.
pub fn linearRows(gpa: std.mem.Allocator, src: []const u16, n_in: usize, n_out: usize, ch: usize, out: []u16) !void {
    const wide = try gpa.alloc(f32, out.len);
    defer gpa.free(wide);
    linearRows32(src, n_in, n_out, ch, wide);
    for (out, wide) |*o, v| o.* = bf16(v);
}

/// The test inputs: bf16 bits of mixed signs and magnitudes (2^-7 to 2^8) from a fixed formula.
fn probe(i: usize) u16 {
    return @intCast((i * 7919) % 2 << 15 | (120 + (i * 31) % 16) << 7 | (i * 97) % 128);
}

test "uocr: the tile resizes give the release's fp32 bits (outputs of its resize on these inputs)" {
    const a = std.testing.allocator;
    // a 9 x 9 grid of 2 channels shrunk to 5 x 5; rounding the float64 result once to fp32 misses 47 of these 50
    const cubic_bits = [_]u32{
        0x42da1050, 0xc330c4d0, 0x42077b28, 0xc136b7e0, 0xbd89eb9f, 0x40c69083, 0xc0a210e3, 0xc1399d6a, 0x42723fcf, 0xc35a83b9,
        0x421b757f, 0xc11424d3, 0x3f69afdc, 0x40c5d996, 0xc0e78ef1, 0xc1970b63, 0x423f2169, 0xc32323c4, 0x42d444b4, 0xc2797333,
        0x3ed21167, 0x410cca44, 0xc0d807ef, 0xc1b4f941, 0x42366ec4, 0xc33b1445, 0x428fb517, 0xc292637b, 0x4094e1d6, 0x40615566,
        0xc0c52b32, 0xc1f6e533, 0x424cf01c, 0xc34c55bb, 0x42a7d07c, 0xc279521c, 0x40e8f5f0, 0x409e3179, 0xbf5466a4, 0x40a52bf4,
        0x425e016a, 0xc380e610, 0x42b32dff, 0xc29be992, 0x409ee987, 0x4098fa32, 0xbf727214, 0x40a0c01f, 0x3caa4021, 0xc291bca3,
    };
    var grid: [9 * 9 * 2]u16 = undefined;
    for (&grid, 0..) |*v, i| v.* = probe(i);
    var got: [5 * 5 * 2]f32 = undefined;
    try bicubicGrid32(a, &grid, 9, 5, 2, &got);
    for (cubic_bits, got) |want, v| try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
    // 13 rows of 3 resized to 7; float64 rounded once misses 18 of these 21
    const linear_bits = [_]u32{
        0x3ffa4001, 0xbf4c6db8, 0x3eac524a, 0xc2eecbdd, 0x424b60eb, 0xc1a7ea8d, 0x424e724a, 0xc1b22493, 0x41182001, 0x3f3a0000,
        0xbe9b0000, 0x3e7c0000, 0xbc0edba0, 0xc3c0da8f, 0x43264869, 0xc1672484, 0x40b66dac, 0xc0d5248a, 0xbf33b6e4, 0x3e8b492d,
        0xbdea4932,
    };
    var line: [13 * 3]u16 = undefined;
    for (&line, 0..) |*v, i| v.* = probe(i + 1000);
    var rows: [7 * 3]f32 = undefined;
    linearRows32(&line, 13, 7, 3, &rows);
    for (linear_bits, rows) |want, v| try std.testing.expectEqual(want, @as(u32, @bitCast(v)));
    // the bf16 entry points round those same values
    var half: [5 * 5 * 2]u16 = undefined;
    try bicubicGrid(a, &grid, 9, 5, 2, &half);
    for (half, got) |h, v| try std.testing.expectEqual(bf16(v), h);
}

test "uocr: bicubic vector batches and the channel tail preserve scalar fp32 bits" {
    const n_in = 9;
    const n_out = 5;
    const ch = 2 * lanes + 3;
    var input: [n_in * n_in * ch]u16 = undefined;
    for (&input, 0..) |*v, i| v.* = probe(i * 331 + i / ch);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const taps = try bicubicTaps(arena.allocator(), n_in, n_out);
    var mid: [n_in * n_out * ch]f32 = undefined;
    var want: [n_out * n_out * ch]f32 = undefined;
    for (0..n_in) |y| for (taps, 0..) |t, x| {
        scalarChannels(input[(y * n_in + t.lo) * ch ..], ch, t.w, mid[(y * n_out + x) * ch ..][0..ch]);
    };
    for (taps, 0..) |t, y| for (0..n_out) |x| {
        scalarChannels(mid[(t.lo * n_out + x) * ch ..], n_out * ch, t.w, want[(y * n_out + x) * ch ..][0..ch]);
    };
    var got: [want.len]f32 = undefined;
    try bicubicGrid32(std.testing.allocator, &input, n_in, n_out, ch, &got);
    try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.asBytes(&want)), std.mem.bytesAsSlice(u32, std.mem.asBytes(&got)));
    var half: [want.len]u16 = undefined;
    try bicubicGrid(std.testing.allocator, &input, n_in, n_out, ch, &half);
    for (want, half) |f, h| try std.testing.expectEqual(bf16(f), h);
    try bicubicGrid(std.testing.allocator, &input, n_in, n_out, ch, input[0..half.len]);
    try std.testing.expectEqualSlices(u16, &half, input[0..half.len]);
}
