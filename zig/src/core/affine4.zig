//! CPU affine q4/group64 preparation preserves BF16 metadata and low-bit-first MLX words.
const std = @import("std");
const bf16_round = @import("bf16_round");
pub const Prepared = struct {
    allocator: std.mem.Allocator,
    n: usize,
    k: usize,
    words: []u32,
    scales: []u16,
    biases: []u16,
    pub fn deinit(p: *Prepared) void {
        p.allocator.free(p.words);
        p.allocator.free(p.scales);
        p.allocator.free(p.biases);
        p.* = undefined;
    }
};
pub fn asFloat(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
pub const asBf16 = bf16_round.bits;
pub fn prepare(a: std.mem.Allocator, weights: []const u16, n: usize, k: usize) !Prepared {
    if (n == 0 or k == 0 or k % 64 != 0 or weights.len != try std.math.mul(usize, n, k)) return error.BadAffineShape;
    const words = try a.alloc(u32, weights.len / 8);
    errdefer a.free(words);
    const scales = try a.alloc(u16, weights.len / 64);
    errdefer a.free(scales);
    const biases = try a.alloc(u16, scales.len);
    errdefer a.free(biases);
    // groups are independent: workers take contiguous ranges, so every byte matches one serial pass
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, scales.len / 4096));
    const per = (scales.len + workers - 1) / workers;
    var results: [max_workers]Error!void = @splat({});
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |w| threads[w] = std.Thread.spawn(.{}, run, .{ &results[w], weights, words, scales, biases, w * per, @min(scales.len, (w + 1) * per) }) catch null;
    run(&results[0], weights, words, scales, biases, 0, @min(scales.len, per));
    for (1..workers) |w| if (threads[w]) |t| t.join() else run(&results[w], weights, words, scales, biases, w * per, @min(scales.len, (w + 1) * per));
    for (results[0..workers]) |r| try r;
    return .{ .allocator = a, .n = n, .k = k, .words = words, .scales = scales, .biases = biases };
}
const max_workers = 16;
const Error = error{ NonFiniteAffineInput, NonFiniteAffineRange };
const V8 = @Vector(8, f32);
const I8 = @Vector(8, i32);
const U8 = @Vector(8, u32);
const H8 = @Vector(8, u16);
const H16 = @Vector(16, u16);
const S16 = @Vector(16, i16);
const native_big = @import("builtin").cpu.arch.endian() == .big;

fn run(out: *Error!void, weights: []const u16, words: []u32, scales: []u16, biases: []u16, first: usize, last: usize) void {
    out.* = groups(weights, words, scales, biases, first, last);
}

inline fn bf16Keys(raw: H16) H16 {
    const sign: H16 = @bitCast(@as(S16, @bitCast(raw)) >> @splat(15));
    return raw ^ (sign | @as(H16, @splat(0x8000)));
}

inline fn keyToBf16(key: u16) u16 {
    return if (key >= 0x8000) key ^ 0x8000 else ~key;
}

inline fn quantizeWord(raw: H8, bias_v: V8, scale_v: V8) U8 {
    const zero_v: V8 = @splat(0);
    const max_v: V8 = @splat(15);
    // On [0, 15], adding nextafter(0.5, 0) before truncation equals @round on every IEEE-754 f32 bit pattern.
    const round_bias: V8 = @splat(@bitCast(@as(u32, 0x3effffff)));
    const f: V8 = @bitCast(@as(U8, raw) << @splat(16));
    const q: I8 = @intFromFloat(@min(max_v, @max(zero_v, (f - bias_v) / scale_v)) + round_bias);
    return @bitCast(q);
}

inline fn packPair(lo: U8, hi: U8) [2]u32 {
    const even = @shuffle(u32, lo, hi, [8]i32{ 0, 2, 4, 6, ~@as(i32, 0), ~@as(i32, 2), ~@as(i32, 4), ~@as(i32, 6) });
    const odd = @shuffle(u32, lo, hi, [8]i32{ 1, 3, 5, 7, ~@as(i32, 1), ~@as(i32, 3), ~@as(i32, 5), ~@as(i32, 7) });
    const bytes: @Vector(8, u8) = @truncate(even | (odd << @splat(4)));
    var pair: [2]u32 = @bitCast(bytes);
    if (native_big) {
        pair[0] = @byteSwap(pair[0]);
        pair[1] = @byteSwap(pair[1]);
    }
    return pair;
}

/// Groups [first, last): each group's 64 inputs to one scale, one bias and eight low-bit-first words.
fn groups(weights: []const u16, words: []u32, scales: []u16, biases: []u16, first: usize, last: usize) Error!void {
    const exp_mask: H16 = @splat(0x7f80);
    for (first..last) |group| {
        const values = weights[group * 64 ..][0..64];
        var max_exp: H16 = @splat(0);
        var lo_k: H16 = @splat(0xffff);
        var hi_k: H16 = @splat(0x8000);
        inline for (0..4) |chunk| {
            const raw: H16 = values[chunk * 16 ..][0..16].*;
            max_exp = @max(max_exp, raw & exp_mask);
            const k = bf16Keys(raw);
            lo_k = @min(lo_k, k);
            hi_k = @max(hi_k, k);
        }
        if (@reduce(.Max, max_exp) == 0x7f80) return error.NonFiniteAffineInput;
        const lower = asFloat(keyToBf16(@reduce(.Min, lo_k)));
        const upper = asFloat(keyToBf16(@reduce(.Max, hi_k)));
        var bias: f32 = if (@abs(lower) > @abs(upper)) lower else upper;
        var scale: f32 = @max((upper - lower) / @as(f32, 15), @as(f32, 1e-7));
        if (bias >= 0) scale = -scale;
        const zero = @round(bias / scale);
        if (zero != 0) scale = bias / zero else bias = 0;
        if (!std.math.isFinite(scale) or scale == 0) return error.NonFiniteAffineRange;
        scales[group] = asBf16(scale);
        biases[group] = asBf16(bias);
        const bias_v: V8 = @splat(bias);
        const scale_v: V8 = @splat(scale);
        const dst = words[group * 8 ..][0..8];
        inline for (0..4) |pair| {
            const lo = quantizeWord(values[pair * 16 ..][0..8].*, bias_v, scale_v);
            const hi = quantizeWord(values[pair * 16 + 8 ..][0..8].*, bias_v, scale_v);
            const packed_pair = packPair(lo, hi);
            dst[pair * 2] = packed_pair[0];
            dst[pair * 2 + 1] = packed_pair[1];
        }
    }
}
test "q4 shape and finite input checks occur before preparation" {
    var w: [64]u16 = @splat(0);
    try std.testing.expectError(error.BadAffineShape, prepare(std.testing.allocator, &w, 1, 63));
    w[7] = 0x7fc0;
    try std.testing.expectError(error.NonFiniteAffineInput, prepare(std.testing.allocator, &w, 1, 64));
}
test "a threaded preparation gives the serial pass's bytes" {
    const a = std.testing.allocator;
    const n = 64;
    const k = 4096;
    const w = try a.alloc(u16, n * k);
    defer a.free(w);
    var prng = std.Random.DefaultPrng.init(7);
    for (w) |*x| x.* = asBf16(prng.random().floatNorm(f32));
    var p = try prepare(a, w, n, k);
    defer p.deinit();
    const words = try a.alloc(u32, w.len / 8);
    defer a.free(words);
    const scales = try a.alloc(u16, w.len / 64);
    defer a.free(scales);
    const biases = try a.alloc(u16, scales.len);
    defer a.free(biases);
    try groups(w, words, scales, biases, 0, scales.len);
    try std.testing.expectEqualSlices(u32, words, p.words);
    try std.testing.expectEqualSlices(u16, scales, p.scales);
    try std.testing.expectEqualSlices(u16, biases, p.biases);
}
test "constant positive, negative and tiny groups retain signed scales and exact zero codes" {
    const a = std.testing.allocator;
    var w: [3 * 64]u16 = undefined;
    @memset(w[0..64], 0x3f80);
    @memset(w[64..128], 0xbf80);
    @memset(w[128..], asBf16(1e-20));
    var p = try prepare(a, &w, 3, 64);
    defer p.deinit();
    try std.testing.expectEqual(@as(u16, 0xb3d7), p.scales[0]);
    try std.testing.expectEqual(@as(u16, 0x3d89), p.scales[1]);
    try std.testing.expectEqual(@as(u16, 0), p.biases[2]);
    for (p.words) |word| try std.testing.expectEqual(@as(u32, 0), word);
}
test "bf16Keys orders every finite word strictly and round-trips through keyToBf16" {
    var prev_val: f32 = -std.math.inf(f32);
    var prev_key: u16 = 0;
    var seen: usize = 0;
    var batch: [16]u16 = @splat(0);
    // Walk finite BF16 patterns from -max (0xff7f) down to -0 (0x8000), then +0 (0x0000) up to +max (0x7f7f).
    var ordered: [65280]u16 = undefined;
    var at: usize = 0;
    var neg: u32 = 0xff7f;
    while (neg >= 0x8000) : (neg -= 1) {
        ordered[at] = @intCast(neg);
        at += 1;
    }
    for (0..0x7f80) |pos| {
        ordered[at] = @intCast(pos);
        at += 1;
    }
    try std.testing.expectEqual(@as(usize, 65280), at);
    var i: usize = 0;
    while (i < at) : (i += 16) {
        @memcpy(&batch, ordered[i..][0..16]);
        const keys: [16]u16 = bf16Keys(batch);
        for (batch, keys) |word, k| {
            try std.testing.expectEqual(word, keyToBf16(k));
            const v = asFloat(word);
            if (seen > 0) {
                try std.testing.expect(k > prev_key);
                try std.testing.expect(v >= prev_val);
            }
            prev_val = v;
            prev_key = k;
            seen += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 65280), seen);
}
test "SIMD quantization matches scalar oracle bit for bit across random, edge, tie and nonfinite inputs" {
    const scalar = struct {
        fn runGroups(weights: []const u16, words: []u32, scales: []u16, biases: []u16) Error!void {
            for (0..scales.len) |group| {
                const values = weights[group * 64 ..][0..64];
                for (values) |bits| if (!std.math.isFinite(asFloat(bits))) return error.NonFiniteAffineInput;
                var lower: f32 = std.math.inf(f32);
                var upper: f32 = 0;
                for (values) |bits| {
                    const v = asFloat(bits);
                    lower = @min(lower, v);
                    upper = @max(upper, v);
                }
                var bias: f32 = if (@abs(lower) > @abs(upper)) lower else upper;
                var scale: f32 = @max((upper - lower) / @as(f32, 15), @as(f32, 1e-7));
                if (bias >= 0) scale = -scale;
                const zero = @round(bias / scale);
                if (zero != 0) scale = bias / zero else bias = 0;
                if (!std.math.isFinite(scale) or scale == 0) return error.NonFiniteAffineRange;
                scales[group] = asBf16(scale);
                biases[group] = asBf16(bias);
                @memset(words[group * 8 ..][0..8], 0);
                for (values, 0..) |bits, index| {
                    const code: u32 = @intFromFloat(@min(@as(f32, 15), @max(@as(f32, 0), @round((asFloat(bits) - bias) / scale))));
                    words[group * 8 + index / 8] |= code << @as(u5, @intCast(4 * (index % 8)));
                }
            }
        }
    };
    const a = std.testing.allocator;
    const ngroups = 528;
    const w = try a.alloc(u16, ngroups * 64);
    defer a.free(w);
    // Edge groups covering signed zeros, negative-only, positive-only, subnormals, and exact half-step grids.
    @memset(w[0..64], 0x0000);
    @memset(w[64..128], 0x8000);
    for (w[128..192], 0..) |*x, idx| x.* = if (idx % 2 == 0) 0x8000 else 0x0000;
    for (w[192..256], 0..) |*x, idx| x.* = if (idx == 0) 0x8000 else 0xbf80;
    for (w[256..320], 0..) |*x, idx| x.* = if (idx == 0) 0x8000 else 0x3f80;
    for (w[320..384], 0..) |*x, idx| x.* = @intCast(idx + 1);
    for (w[384..448], 0..) |*x, idx| x.* = @intCast(0x8001 + idx);
    for (w[448..512], 0..) |*x, idx| x.* = asBf16(@as(f32, @floatFromInt(idx % 31)) * 0.5 - 7.5);
    for (w[512..576], 0..) |*x, idx| x.* = asBf16(-@as(f32, @floatFromInt(idx % 16)) - 0.5);
    for (w[576..640], 0..) |*x, idx| x.* = asBf16(@as(f32, @floatFromInt(idx % 16)) + 0.5);
    var prng = std.Random.DefaultPrng.init(0xaff4_2026);
    const rng = prng.random();
    for (10..ngroups) |g| {
        const exp_shift: f32 = std.math.pow(f32, 2, @floatFromInt(rng.intRangeAtMost(i32, -20, 20)));
        for (w[g * 64 ..][0..64]) |*x| {
            const raw: f32 = @floatCast(rng.floatNorm(f64));
            const val: f32 = switch (g % 5) {
                0 => -@abs(raw) * exp_shift,
                1 => @abs(raw) * exp_shift,
                2 => raw * exp_shift,
                3 => @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -30, 30))) * 0.5,
                else => raw * 1e-8,
            };
            x.* = asBf16(val);
        }
    }
    var got = try prepare(a, w, ngroups, 64);
    defer got.deinit();
    const want_words = try a.alloc(u32, w.len / 8);
    defer a.free(want_words);
    const want_scales = try a.alloc(u16, ngroups);
    defer a.free(want_scales);
    const want_biases = try a.alloc(u16, ngroups);
    defer a.free(want_biases);
    try scalar.runGroups(w, want_words, want_scales, want_biases);
    try std.testing.expectEqualSlices(u32, want_words, got.words);
    try std.testing.expectEqualSlices(u16, want_scales, got.scales);
    try std.testing.expectEqualSlices(u16, want_biases, got.biases);
    // Witness nextafter(0.5, 0) (0x3effffff): 1.5 / (3 + 2^-22) hits 0x3effffff, where +0.5 would round up to 1.
    const witness_scale: f32 = @bitCast(@as(u32, 0x4040_0001));
    const q_witness: f32 = asFloat(0x3fc0) / witness_scale;
    try std.testing.expectEqual(@as(u32, 0x3eff_ffff), @as(u32, @bitCast(q_witness)));
    const q_vec: [8]u32 = quantizeWord(@splat(0x3fc0), @splat(0), @splat(witness_scale));
    try std.testing.expectEqual(@as(u32, 0), q_vec[0]);
    try std.testing.expectEqual(@as(u32, 1), @as(u32, @intFromFloat(q_witness + 0.5)));
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @intFromFloat(@round(q_witness))));
    // Finite extreme range whose upper - lower overflows to +inf must still refuse with NonFiniteAffineRange.
    var overflow: [64]u16 = @splat(0x7f7f);
    overflow[63] = 0xff7f;
    try std.testing.expectError(error.NonFiniteAffineRange, prepare(a, &overflow, 1, 64));
    // Every nonfinite bit pattern at every lane 0..63 must refuse with NonFiniteAffineInput.
    for ([_]u16{ 0x7f80, 0xff80, 0x7fc0, 0xff81 }) |bad| {
        for (0..64) |lane| {
            var one: [64]u16 = @splat(0x3f80);
            one[lane] = bad;
            try std.testing.expectError(error.NonFiniteAffineInput, prepare(a, &one, 1, 64));
        }
    }
}
test "q4 asBf16: today's bits on every zero, subnormal, infinity and tie; a NaN stays NaN" {
    const old = struct {
        /// asBf16 as it was spelled before it was core's bits(): the oracle for every non-NaN input.
        fn spelled(value: f32) u16 {
            const bits: u32 = @bitCast(value);
            return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
        }
        fn kept(u: u32) !void {
            const v: f32 = @bitCast(u);
            const h = asBf16(v);
            if (!std.math.isNan(v)) return std.testing.expectEqual(spelled(v), h);
            try std.testing.expect(std.math.isNan(asFloat(h)));
            try std.testing.expectEqual(u >> 31, h >> 15);
        }
    };
    for (0..1 << 25) |i| { // sign, exponent 0 or 255, every mantissa
        const top: u32 = if (i & 1 << 23 != 0) 0x7f80_0000 else 0;
        try old.kept(@as(u32, @intCast(i >> 24)) << 31 | top | @as(u32, @intCast(i & 0x7f_ffff)));
    }
    for (0..1 << 16) |hi| for ([_]u32{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xffff }) |lo| try old.kept(@as(u32, @intCast(hi)) << 16 | lo);
    var prng = std.Random.DefaultPrng.init(1863);
    for (0..1 << 22) |_| try old.kept(prng.random().int(u32));
    try std.testing.expectEqual(@as(u16, 0x7f80), old.spelled(@bitCast(@as(u32, 0x7f800001)))); // the old copy's +Inf
    try std.testing.expectEqual(@as(u16, 0x8000), old.spelled(@bitCast(@as(u32, 0x7fff8001)))); // and its -0
    for ([_]u32{ 0x7f800001, 0x7fff8001, 0xffff8001, 0x7fc00000, 0xffffffff, 0x7fbfffff, 0xffa00000 }) |u| try old.kept(u);
}

pub fn signature() [32]u8 {
    var result: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(@embedFile("affine4.zig"), &result, .{});
    return result;
}
