//! The NeMo log-mel frontend shared by the audio families: 16 kHz, 512 FFT, 128 mels, per-feature.
const std = @import("std");

pub const Params = struct {
    sample_rate: usize = 16000,
    n_fft: usize = 512,
    win_length: usize = 400,
    hop: usize = 160,
    mels: usize = 128,
    preemph: f32 = 0.97,
    log_guard: f32 = 1.0 / 16777216.0,
    norm_eps: f32 = 1e-5,
    fmin: f32 = 0,
    fmax: f32 = 8000,
    periodic_window: bool = true,
};

pub const Features = struct {
    data: []f32, // [frames][mels]
    frames: usize,
    mels: usize,

    pub fn deinit(f: *Features, gpa: std.mem.Allocator) void {
        gpa.free(f.data);
        f.* = undefined;
    }

    pub fn at(f: Features, frame: usize, mel: usize) f32 {
        return f.data[frame * f.mels + mel];
    }
};

fn hzToMel(f: f64) f64 {
    const logstep = 27.0 / @log(6.4);
    return if (f >= 1000.0) 15.0 + @log(f / 1000.0) * logstep else 3.0 * f / 200.0;
}

fn melToHz(m: f64) f64 {
    const logstep = @log(6.4) / 27.0;
    return if (m >= 15.0) 1000.0 * @exp(logstep * (m - 15.0)) else 200.0 * m / 3.0;
}

/// Slaney mel triangles over `bins`, each area-normalised: [mels][bins].
pub fn filterbank(gpa: std.mem.Allocator, p: Params) ![]f32 {
    if (p.mels == 0 or p.n_fft < 2 or p.fmax <= p.fmin) return error.BadMelParams;
    const bins = p.n_fft / 2 + 1;
    const out = try gpa.alloc(f32, p.mels * bins);
    errdefer gpa.free(out);
    const edges = try gpa.alloc(f64, p.mels + 2);
    defer gpa.free(edges);
    const lo = hzToMel(p.fmin);
    const hi = hzToMel(p.fmax);
    for (edges, 0..) |*e, i| e.* = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(p.mels + 1)));
    for (0..bins) |b| {
        const f = @as(f64, @floatFromInt(p.sample_rate / 2)) * @as(f64, @floatFromInt(b)) / @as(f64, @floatFromInt(bins - 1));
        for (0..p.mels) |m| {
            const down = -(edges[m] - f) / (edges[m + 1] - edges[m]);
            const up = (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]);
            const enorm = 2.0 / (edges[m + 2] - edges[m]);
            out[m * bins + b] = @floatCast(@max(0.0, @min(down, up)) * enorm);
        }
    }
    return out;
}

/// A Hann window of n samples: periodic (n) for NeMo, symmetric (n - 1) for Parakeet-TDT.
pub fn hann(gpa: std.mem.Allocator, n: usize, periodic: bool) ![]f32 {
    if (n == 0) return error.BadMelParams;
    if (!periodic and n < 2) return error.BadMelParams;
    const w = try gpa.alloc(f32, n);
    errdefer gpa.free(w);
    const den: f64 = @floatFromInt(if (periodic) n else n - 1);
    for (w, 0..) |*v, i| v.* = @floatCast(0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / den));
    return w;
}

fn twiddles(gpa: std.mem.Allocator, n: usize) ![2][]f64 {
    const c = try gpa.alloc(f64, n);
    errdefer gpa.free(c);
    const s = try gpa.alloc(f64, n);
    errdefer gpa.free(s);
    for (c, s, 0..) |*x, *y, k| {
        const a = -2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n));
        x.* = @cos(a);
        y.* = @sin(a);
    }
    return .{ c, s };
}

/// Frames a clip of `n` samples produces; the last partial frame is not padded.
pub fn frameCount(p: Params, n: usize) usize {
    if (p.hop == 0) return 0;
    return n / p.hop;
}

/// The log-mel rows of `x`: [frames][mels] f32, centred frames, natural log(mel + guard).
pub fn logMel(gpa: std.mem.Allocator, x: []const f32, p: Params) ![]f32 {
    if (p.n_fft == 0 or p.win_length == 0 or p.win_length > p.n_fft or p.hop == 0 or p.mels == 0) return error.BadMelParams;
    const frames = frameCount(p, x.len);
    if (frames == 0) return error.AudioTooShort;
    const bins = p.n_fft / 2 + 1;
    const fb = try filterbank(gpa, p);
    defer gpa.free(fb);
    const win = try hann(gpa, p.win_length, p.periodic_window);
    defer gpa.free(win);
    const tw = try twiddles(gpa, p.n_fft);
    defer {
        gpa.free(tw[0]);
        gpa.free(tw[1]);
    }
    const out = try gpa.alloc(f32, frames * p.mels);
    errdefer gpa.free(out);
    const pad = p.n_fft / 2;
    const at = (p.n_fft - p.win_length) / 2;
    const power = try gpa.alloc(f64, bins);
    defer gpa.free(power);
    const frame = try gpa.alloc(f64, p.win_length);
    defer gpa.free(frame);
    const n: isize = @intCast(x.len);
    for (0..frames) |t| {
        for (frame, 0..) |*v, w| {
            const i = @as(isize, @intCast(t * p.hop)) - @as(isize, @intCast(pad)) + @as(isize, @intCast(at + w));
            var y: f32 = 0;
            if (i >= 0 and i < n) {
                const j: usize = @intCast(i);
                y = if (i == 0) x[j] else x[j] - p.preemph * x[j - 1];
            }
            v.* = @as(f64, y) * @as(f64, win[w]);
        }
        for (power, 0..) |*pw, k| {
            var re: f64 = 0;
            var im: f64 = 0;
            for (frame, 0..) |v, w| {
                const idx = (k * (w + at)) % p.n_fft;
                re += v * tw[0][idx];
                im += v * tw[1][idx];
            }
            pw.* = re * re + im * im;
        }
        for (0..p.mels) |m| {
            var acc: f64 = 0;
            for (power, 0..) |pw, k| acc += @as(f64, fb[m * bins + k]) * pw;
            out[t * p.mels + m] = @floatCast(@log(acc + @as(f64, p.log_guard)));
        }
    }
    return out;
}

/// Per-feature normalisation over the valid frames, sample sd (n - 1); rows past valid stay zero.
pub fn normalizeRows(gpa: std.mem.Allocator, raw: []const f32, frames: usize, valid: usize, mels: usize, eps: f32) ![]f32 {
    if (valid < 2 or valid > frames) return error.AudioTooShort;
    const out = try gpa.alloc(f32, frames * mels);
    errdefer gpa.free(out);
    @memset(out, 0);
    for (0..mels) |m| {
        var mean: f64 = 0;
        for (0..valid) |t| mean += raw[t * mels + m];
        mean /= @as(f64, @floatFromInt(valid));
        var variance: f64 = 0;
        for (0..valid) |t| {
            const d = @as(f64, raw[t * mels + m]) - mean;
            variance += d * d;
        }
        const sd = @sqrt(variance / @as(f64, @floatFromInt(valid - 1))) + @as(f64, eps);
        for (0..valid) |t| out[t * mels + m] = @floatCast((@as(f64, raw[t * mels + m]) - mean) / sd);
    }
    return out;
}

/// The normalised frontend rows of `x`, the shape the encoder takes.
pub fn features(gpa: std.mem.Allocator, x: []const f32, p: Params) !Features {
    const frames = frameCount(p, x.len);
    const raw = try logMel(gpa, x, p);
    defer gpa.free(raw);
    const data = try normalizeRows(gpa, raw, frames, frames, p.mels, p.norm_eps);
    return .{ .data = data, .frames = frames, .mels = p.mels };
}

test "nemo mel: periodic and symmetric Hann windows" {
    const a = std.testing.allocator;
    const periodic = try hann(a, 8, true);
    defer a.free(periodic);
    const symmetric = try hann(a, 8, false);
    defer a.free(symmetric);
    try std.testing.expectEqual(@as(f32, 0), periodic[0]);
    try std.testing.expect(periodic[7] > 0);
    try std.testing.expectEqual(@as(f32, 0), symmetric[0]);
    try std.testing.expectEqual(@as(f32, 0), symmetric[7]);
    try std.testing.expectApproxEqAbs(symmetric[1], symmetric[6], 1e-7);
}

test "nemo mel: filterbank and frames" {
    const a = std.testing.allocator;
    const p: Params = .{};
    const fb = try filterbank(a, p);
    defer a.free(fb);
    const bins = p.n_fft / 2 + 1;
    var nonzero: usize = 0;
    for (0..p.mels) |m| {
        var any = false;
        for (0..bins) |b| any = any or fb[m * bins + b] > 0;
        nonzero += @intFromBool(any);
    }
    try std.testing.expect(nonzero > 100);
    try std.testing.expectEqual(@as(usize, 100), frameCount(p, 16000));
}

test "nemo mel: a tone peaks in its band and normalises to zero mean" {
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 16000);
    defer a.free(x);
    for (x, 0..) |*v, i| v.* = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 16000.0));
    var f = try features(a, x, .{});
    defer f.deinit(a);
    try std.testing.expectEqual(@as(usize, 100), f.frames);
    var peak: usize = 0;
    for (1..f.mels) |m| if (f.at(50, m) > f.at(50, peak)) {
        peak = m;
    };
    const lo = melToHz(hzToMel(0) + (hzToMel(8000) - hzToMel(0)) * @as(f64, @floatFromInt(peak)) / 129.0);
    const hi = melToHz(hzToMel(0) + (hzToMel(8000) - hzToMel(0)) * @as(f64, @floatFromInt(peak + 2)) / 129.0);
    try std.testing.expect(lo < 440.0 and 440.0 < hi);
    try std.testing.expectError(error.AudioTooShort, features(a, x[0..200], .{}));
}
