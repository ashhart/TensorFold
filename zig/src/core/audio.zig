//! Audio shared by families and the server: torchaudio's sinc_interp_hann resample in fp32.
const std = @import("std");

/// torchaudio.functional.resample(x, from, to) for a float32 waveform.
pub fn resample(gpa: std.mem.Allocator, x: []const f32, from: u32, to: u32) ![]f32 {
    if (from == 0 or to == 0) return gpa.alloc(f32, 0);
    if (from == to) return gpa.dupe(f32, x);
    const g = std.math.gcd(from, to);
    const orig: usize = from / g;
    const new: usize = to / g;
    const lpw: f64 = 6;
    const base_freq: f64 = @as(f64, @floatFromInt(@min(orig, new))) * 0.99;
    const width: usize = @intFromFloat(@ceil(lpw * @as(f64, @floatFromInt(orig)) / base_freq));
    const klen = std.math.add(usize, std.math.mul(usize, 2, width) catch return error.OutOfMemory, orig) catch return error.OutOfMemory;
    const kern_len = std.math.mul(usize, new, klen) catch return error.OutOfMemory;
    const kern = try gpa.alloc(f32, kern_len);
    defer gpa.free(kern);
    const bf: f32 = @floatCast(base_freq);
    const pi: f32 = @floatCast(std.math.pi);
    const scale: f32 = @floatCast(base_freq / @as(f64, @floatFromInt(orig)));
    for (0..new) |k| for (0..klen) |m| {
        const idx: f32 = @as(f32, @floatFromInt(@as(i64, @intCast(m)) - @as(i64, @intCast(width)))) / @as(f32, @floatFromInt(orig));
        var t: f32 = -@as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(new)) + idx;
        t *= bf;
        t = std.math.clamp(t, -6.0, 6.0);
        const c = @cos(t * pi / 6.0 / 2.0);
        const window = c * c;
        t *= pi;
        const sinc: f32 = if (t == 0) 1.0 else @sin(t) / t;
        kern[k * klen + m] = sinc * (window * scale);
    };
    const len = x.len;
    const scaled: u128 = @as(u128, new) * @as(u128, len);
    const target = std.math.cast(usize, (scaled + orig - 1) / orig) orelse return error.OutOfMemory;
    const out = try gpa.alloc(f32, target);
    convolve(out, x, kern, orig, new, width, klen);
    return out;
}

fn convolve(out: []f32, x: []const f32, kern: []const f32, orig: usize, new: usize, width: usize, klen: usize) void {
    var frame: usize = 0;
    var written: usize = 0;
    while (written < out.len) : (frame += orig) {
        // All phases in this frame share the same zero-padding boundaries.
        const samples = x[frame -| width..@min(x.len, frame + (klen - width))];
        const skip = width -| frame;
        const phases = @min(new, out.len - written);
        for (out[written..][0..phases], 0..) |*o, k| {
            const taps = kern[k * klen + skip ..][0..samples.len];
            var acc: f32 = 0;
            for (taps, samples) |kv, sample| acc += kv * sample;
            o.* = acc;
        }
        written += phases;
    }
}

test "resampling clips both ends and writes only the requested phases of the last frame" {
    var out: [5]f32 = undefined;
    const samples = [_]f32{ 1, 2, 4 };
    const taps = [_]f32{ 1, 2, 3, 4, -4, -3, -2, -1, 9, 8, 7, 6 };
    convolve(&out, &samples, &taps, 2, 3, 1, 4);
    try std.testing.expectEqualSlices(f32, &.{ 24, -11, 46, 10, -20 }, &out);
}

test "resampling keeps torchaudio's output length and a constant signal's level" {
    const gpa = std.testing.allocator;
    const x = try gpa.alloc(f32, 2400);
    defer gpa.free(x);
    @memset(x, 0.25);
    const y = try resample(gpa, x, 24000, 44100);
    defer gpa.free(y);
    try std.testing.expectEqual(@as(usize, 4410), y.len);
    for (y[200 .. y.len - 200]) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 2e-3);
}

test "resampling preserves sine frequency and amplitude when upsampling and downsampling" {
    const gpa = std.testing.allocator;
    const f0: f64 = 440.0;
    const in_rate: u32 = 44100;
    const out_rate: u32 = 16000;
    const x = try gpa.alloc(f32, in_rate / 2);
    defer gpa.free(x);
    for (x, 0..) |*s, i| s.* = @floatCast(0.5 * @sin(2.0 * std.math.pi * f0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(in_rate))));

    const down = try resample(gpa, x, in_rate, out_rate);
    defer gpa.free(down);
    const expect_len = (out_rate / 2);
    try std.testing.expectEqual(@as(usize, expect_len), down.len);

    var max_err: f32 = 0;
    for (down[400 .. down.len - 400], 400..) |got, i| {
        const ref: f32 = @floatCast(0.5 * @sin(2.0 * std.math.pi * f0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(out_rate))));
        max_err = @max(max_err, @abs(got - ref));
    }
    try std.testing.expect(max_err < 0.01);

    const up = try resample(gpa, down, out_rate, in_rate);
    defer gpa.free(up);
    var up_err: f32 = 0;
    for (up[1000 .. up.len - 1000], 1000..) |got, i| {
        const ref: f32 = @floatCast(0.5 * @sin(2.0 * std.math.pi * f0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(in_rate))));
        up_err = @max(up_err, @abs(got - ref));
    }
    try std.testing.expect(up_err < 0.015);
}

test "resampling maps an impulse to a localized symmetric sinc kernel with expected DC gain" {
    const gpa = std.testing.allocator;
    var x: [101]f32 = @splat(0);
    x[50] = 1.0;
    const y = try resample(gpa, &x, 24000, 48000);
    defer gpa.free(y);
    try std.testing.expectEqual(@as(usize, 202), y.len);
    var sum: f64 = 0;
    var peak_idx: usize = 0;
    var peak_val: f32 = -1;
    for (y, 0..) |v, i| {
        sum += v;
        if (v > peak_val) {
            peak_val = v;
            peak_idx = i;
        }
    }
    try std.testing.expectEqual(@as(usize, 100), peak_idx);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), peak_val, 0.05);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), sum, 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), y[y.len - 1], 1e-6);
}

test "resample handles zero rates and overflowing coprime kernels without panicking" {
    const x = [_]f32{ 0.1, 0.2 };
    const zero = try resample(std.testing.allocator, &x, 0, 16000);
    defer std.testing.allocator.free(zero);
    try std.testing.expectEqual(@as(usize, 0), zero.len);
    const zero_to = try resample(std.testing.allocator, &x, 16000, 0);
    defer std.testing.allocator.free(zero_to);
    try std.testing.expectEqual(@as(usize, 0), zero_to.len);
    try std.testing.expectError(error.OutOfMemory, resample(std.testing.allocator, &x, 4_294_967_295, 4_294_967_294));
}
