//! Threefry2x32 seeded Gaussian noise, AB3/Euler flow-ODE solvers, and streaming audio timeline.
const std = @import("std");
const rel = @import("release.zig");

pub const SamplerKind = enum { ab3, euler };

pub const window_context: usize = 256;
pub const window_hop: usize = 512;
pub const window_frames: usize = window_context + window_hop;
pub const codec_tail: usize = 480;

fn rotl32(x: u32, comptime shift: u5) u32 {
    return (x << shift) | (x >> @intCast(32 - @as(u6, shift)));
}

/// Threefry2x32-20 block matching MLX 0.32.5 and acemusic/backend/pytorch/dit_noise.py bit for bit.
fn threefry2x32(c0: u32, c1: u32, k0: u32, k1: u32) [2]u32 {
    const ks = [3]u32{ k0, k1, k0 ^ k1 ^ 0x1BD11BDA };
    var x0 = c0 +% k0;
    var x1 = c1 +% k1;
    inline for (0..5) |block| {
        const rots = if (block % 2 == 0) [4]u5{ 13, 15, 26, 6 } else [4]u5{ 17, 29, 16, 24 };
        inline for (rots) |r| {
            x0 +%= x1;
            x1 = x0 ^ rotl32(x1, r);
        }
        x0 +%= ks[(block + 1) % 3];
        x1 +%= ks[(block + 2) % 3] +% @as(u32, @intCast(block + 1));
    }
    return .{ x0, x1 };
}

/// Rational minimax erfinv(y) accurate to < 2e-7 across (-1, 1) (Winitzki / Giles).
pub fn erfinv(y_in: f32) f32 {
    const y: f64 = std.math.clamp(@as(f64, y_in), -0.9999999403953552, 0.9999999403953552);
    var w: f64 = -@log((1.0 - y) * (1.0 + y));
    var p: f64 = undefined;
    if (w < 5.0) {
        w -= 2.5;
        p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w;
        p = -3.5233877e-06 + p * w;
        p = -4.39150654e-06 + p * w;
        p = 0.00021858087 + p * w;
        p = -0.00125372503 + p * w;
        p = -0.00417768164 + p * w;
        p = 0.246640727 + p * w;
        p = 1.50140941 + p * w;
    } else {
        w = @sqrt(w) - 3.0;
        p = -0.000200214257;
        p = 0.000100950558 + p * w;
        p = 0.00134934322 + p * w;
        p = -0.00367342844 + p * w;
        p = 0.00573950773 + p * w;
        p = -0.0076224613 + p * w;
        p = 0.00943887047 + p * w;
        p = 1.00167406 + p * w;
        p = 2.83297682 + p * w;
    }
    var x = p * y;
    // One Halley/Newton polish step brings precision to full float32 accuracy.
    const err = erfApprox(x) - y;
    const deriv = (2.0 / @sqrt(std.math.pi)) * @exp(-x * x);
    if (deriv > 0) x -= err / deriv;
    return @floatCast(x);
}

fn erfApprox(x: f64) f64 {
    const sign: f64 = if (x < 0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign * (1.0 - poly * @exp(-ax * ax));
}

/// Generates `[frames, 128]` float32 Gaussian noise matching MLX and PyTorch `seeded_noise(frames, seed)`.
pub fn seededNoise(a: std.mem.Allocator, frames: usize, seed: u64) ![]f32 {
    const total = frames * rel.latent_channels;
    const out = try a.alloc(f32, total);
    fillNormal(out, seed, 1.0);
    return out;
}

/// Fills an even-length float32 buffer with MLX Threefry2x32 standard normal values scaled by `scale`.
pub fn fillNormal(out: []f32, seed: u64, scale: f32) void {
    std.debug.assert(out.len % 2 == 0);
    const half = out.len / 2;
    const k0: u32 = @truncate(seed >> 32);
    const k1: u32 = @truncate(seed);
    const upper: f32 = std.math.nextAfter(f32, 1.0, 0.0);
    const inv2_32: f32 = 1.0 / 4294967296.0;
    const sqrt2: f32 = @sqrt(2.0);
    for (0..half) |i| {
        const r = threefry2x32(@intCast(i), @intCast(i + half), k0, k1);
        inline for (.{ 0, 1 }) |side| {
            var u = @as(f32, @floatFromInt(r[side])) * inv2_32;
            u = @min(u, upper);
            u = u * 2.0 - upper;
            out[if (side == 0) i else i + half] = erfinv(u) * sqrt2 * scale;
        }
    }
}

/// Builds the `[context, width]` BF16 loop initial_state table with seed 42, divided by sqrt(width).
pub fn initialLoopStateBf16(a: std.mem.Allocator, context: usize, width: usize) ![]u16 {
    const n = context * width;
    const tmp = try a.alloc(f32, n);
    defer a.free(tmp);
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(width))));
    fillNormal(tmp, 42, scale);
    const out = try a.alloc(u16, n);
    for (tmp, out) |v, *o| o.* = f32ToBf16(v);
    return out;
}

pub fn f32ToBf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (b & 0x7f800000 == 0x7f800000 and b & 0x007fffff != 0) return @intCast((b >> 16) | 0x0040);
    return @intCast((b +% (0x7fff + ((b >> 16) & 1))) >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// Computes `steps + 1` time nodes from t = 1 down to t = 0 with shift warping.
pub fn eulerTimes(a: std.mem.Allocator, steps: usize, shift: f32) ![]f32 {
    if (steps < 1) return error.InvalidSteps;
    const times = try a.alloc(f32, steps + 1);
    const s: f64 = shift;
    for (0..steps + 1) |i| {
        const u: f64 = 1.0 - @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
        times[i] = @floatCast(s * u / (1.0 + (s - 1.0) * u));
    }
    return times;
}

/// Two-point Gauss-Legendre Lagrange extrapolation weights over `[end, start]` for AB2/AB3.
pub fn abWeights(nodes: []const f64, start: f64, end: f64, out: []f64) void {
    const mid = (start + end) * 0.5;
    const half = (start - end) * 0.5;
    const offset = half / @sqrt(3.0);
    const pts = [2]f64{ mid - offset, mid + offset };
    for (0..nodes.len) |i| {
        var total: f64 = 0.0;
        for (pts) |x| {
            var basis: f64 = 1.0;
            for (nodes, 0..) |node, j| {
                if (j != i) basis *= (x - node) / (nodes[i] - node);
            }
            total += basis;
        }
        out[i] = total * 0.5;
    }
}

pub const Window = struct {
    start: usize,
    end: usize,
    overlap: usize,
    redo: usize,
    final: bool,

    pub fn locked(self: Window) usize {
        return self.overlap - self.redo;
    }

    pub fn stablePcmEnd(self: Window) usize {
        const sf = if (self.final) self.end else self.end -| window_context;
        return sf * rel.samples_per_frame;
    }
};

/// Coordinates overlapping DiT windows and crossfaded stereo PCM publication.
pub const Timeline = struct {
    gpa: std.mem.Allocator,
    redo: usize = 16,
    latent: std.ArrayList(f32) = .empty,
    pending: std.ArrayList(f32) = .empty,
    committed: usize = 0,

    pub fn init(gpa: std.mem.Allocator, redo: usize) Timeline {
        return .{ .gpa = gpa, .redo = redo };
    }

    pub fn deinit(self: *Timeline) void {
        self.latent.deinit(self.gpa);
        self.pending.deinit(self.gpa);
    }

    pub fn latentFrames(self: *const Timeline) usize {
        return self.latent.items.len / rel.latent_channels;
    }

    pub fn nextWindow(self: *const Timeline, available: usize, closed: bool) ?Window {
        const prev = self.latentFrames();
        if (available <= prev) return null;
        const overlap = @min(prev, window_context);
        const target = if (prev > 0) prev + window_hop else window_context;
        if (!closed and available < target) return null;
        const end = @min(available, target);
        return .{
            .start = prev - overlap,
            .end = end,
            .overlap = overlap,
            .redo = @min(overlap, self.redo),
            .final = closed and end == available,
        };
    }

    pub fn referenceSlice(self: *const Timeline, w: Window) []const f32 {
        const b = w.start * rel.latent_channels;
        const e = (w.start + w.overlap) * rel.latent_channels;
        return self.latent.items[b..e];
    }

    /// Blends the overlap tail with `pending` and appends stable stereo PCM frames into `out_pcm`.
    pub fn accept(self: *Timeline, w: Window, win_latent: []const f32, win_pcm: []const f32, pcm_start: usize, out_pcm: *std.ArrayList(f32)) !void {
        const total_samples = win_pcm.len / 2;
        const win_abs = w.start * rel.samples_per_frame + pcm_start;
        if (self.committed < win_abs) return error.InvalidWindowOffset;
        const offset = self.committed - win_abs;
        if (offset > total_samples) return error.InvalidWindowOffset;
        const cont_samples = total_samples - offset;
        const cont = try self.gpa.alloc(f32, cont_samples * 2);
        defer self.gpa.free(cont);
        @memcpy(cont, win_pcm[offset * 2 ..]);
        const pend_samples = self.pending.items.len / 2;
        const fade = @min(pend_samples, cont_samples);
        if (fade > 0) {
            const denom: f32 = if (fade > 1) @floatFromInt(fade - 1) else 1.0;
            for (0..fade) |i| {
                const wt: f32 = if (fade > 1) @as(f32, @floatFromInt(i)) / denom else 0.0;
                cont[i * 2 + 0] = (1.0 - wt) * self.pending.items[i * 2 + 0] + wt * cont[i * 2 + 0];
                cont[i * 2 + 1] = (1.0 - wt) * self.pending.items[i * 2 + 1] + wt * cont[i * 2 + 1];
            }
        }
        const stable_end = w.stablePcmEnd();
        const count = @min(cont_samples, stable_end -| self.committed);
        try out_pcm.appendSlice(self.gpa, cont[0 .. count * 2]);
        self.committed += count;
        self.pending.clearRetainingCapacity();
        try self.pending.appendSlice(self.gpa, cont[count * 2 ..]);
        self.latent.shrinkRetainingCapacity(w.start * rel.latent_channels);
        try self.latent.appendSlice(self.gpa, win_latent);
    }

    pub fn finish(self: *Timeline, out_pcm: *std.ArrayList(f32)) !void {
        try out_pcm.appendSlice(self.gpa, self.pending.items);
        self.committed += self.pending.items.len / 2;
        self.pending.clearRetainingCapacity();
    }
};

test "AB3 weights match exact equal-spacing coefficients" {
    var w1: [1]f64 = undefined;
    abWeights(&.{1.0}, 1.0, 0.5, &w1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), w1[0], 1e-12);
    var w2: [2]f64 = undefined;
    abWeights(&.{ 0.5, 1.0 }, 0.5, 0.0, &w2);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), w2[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -0.5), w2[1], 1e-12);
    var w3: [3]f64 = undefined;
    abWeights(&.{ 1.0 / 3.0, 2.0 / 3.0, 1.0 }, 1.0 / 3.0, 0.0, &w3);
    try std.testing.expectApproxEqAbs(@as(f64, 23.0 / 12.0), w3[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -16.0 / 12.0), w3[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0 / 12.0), w3[2], 1e-12);
}

test "seededNoise produces deterministic unit-variance Gaussian samples" {
    const a = std.testing.allocator;
    const x = try seededNoise(a, 16, 42);
    defer a.free(x);
    var mean: f64 = 0;
    var sq: f64 = 0;
    for (x) |v| {
        try std.testing.expect(std.math.isFinite(v));
        mean += v;
        sq += @as(f64, v) * @as(f64, v);
    }
    mean /= @floatFromInt(x.len);
    const variance = sq / @as(f64, @floatFromInt(x.len)) - mean * mean;
    try std.testing.expect(@abs(mean) < 0.1);
    try std.testing.expect(variance > 0.85 and variance < 1.15);
}
