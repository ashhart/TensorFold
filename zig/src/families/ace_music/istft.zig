//! Centered 4096-point inverse STFT with periodic Hann window, matching torch.istft(center=True).
const std = @import("std");

pub const fft_size: usize = 4096;
pub const hop_size: usize = 480;
pub const freq_bins: usize = fft_size / 2;

pub const Plan = struct {
    window: [fft_size]f64,
    tw_re: [freq_bins]f64,
    tw_im: [freq_bins]f64,
    rev: [fft_size]u16,

    pub fn init() Plan {
        var p: Plan = undefined;
        const two_pi = 2.0 * std.math.pi;
        for (0..fft_size) |n| {
            p.window[n] = 0.5 - 0.5 * @cos(two_pi * @as(f64, @floatFromInt(n)) / @as(f64, fft_size));
        }
        for (0..freq_bins) |k| {
            const ang = two_pi * @as(f64, @floatFromInt(k)) / @as(f64, fft_size);
            p.tw_re[k] = @cos(ang);
            p.tw_im[k] = @sin(ang);
        }
        const bits: u5 = 12;
        for (0..fft_size) |n| {
            var r: u16 = 0;
            for (0..bits) |b| {
                const shift: u4 = @intCast(b);
                const dst: u4 = @intCast(bits - 1 - b);
                r |= @as(u16, @intCast((n >> shift) & 1)) << dst;
            }
            p.rev[n] = r;
        }
        return p;
    }

    fn inverseFft(self: *const Plan, re: *[fft_size]f64, im: *[fft_size]f64) void {
        for (0..fft_size) |i| {
            const j = self.rev[i];
            if (i < j) {
                std.mem.swap(f64, &re[i], &re[j]);
                std.mem.swap(f64, &im[i], &im[j]);
            }
        }
        var half: usize = 1;
        while (half < fft_size) : (half *= 2) {
            const step = fft_size / (2 * half);
            var start: usize = 0;
            while (start < fft_size) : (start += 2 * half) {
                for (0..half) |k| {
                    const tw_r = self.tw_re[k * step];
                    const tw_i = self.tw_im[k * step];
                    const u = start + k;
                    const v = u + half;
                    const odd_r = re[v] * tw_r - im[v] * tw_i;
                    const odd_i = re[v] * tw_i + im[v] * tw_r;
                    re[v] = re[u] - odd_r;
                    im[v] = im[u] - odd_i;
                    re[u] += odd_r;
                    im[u] += odd_i;
                }
            }
        }
    }

    /// Reconstructs one channel from NHWC complex spectrum `[frames, 2048, 2]` into strided `out[i * stride]`.
    pub fn runChannel(
        self: *const Plan,
        a: std.mem.Allocator,
        spectrum_tf2: []const f32,
        frames: usize,
        samples: usize,
        out: []f32,
        stride: usize,
    ) !void {
        if (frames == 0 or samples == 0) return;
        const total = fft_size + hop_size * (frames - 1);
        const sum = try a.alloc(f64, total);
        defer a.free(sum);
        const env = try a.alloc(f64, total);
        defer a.free(env);
        @memset(sum, 0.0);
        @memset(env, 0.0);
        var re: [fft_size]f64 = undefined;
        var im: [fft_size]f64 = undefined;
        const inv_n: f64 = 1.0 / @as(f64, fft_size);
        for (0..frames) |t| {
            const row = spectrum_tf2[t * freq_bins * 2 ..][0 .. freq_bins * 2];
            re[0] = row[0];
            im[0] = 0.0;
            re[freq_bins] = 0.0;
            im[freq_bins] = 0.0;
            for (1..freq_bins) |k| {
                const kr: f64 = row[k * 2];
                const ki: f64 = row[k * 2 + 1];
                re[k] = kr;
                im[k] = ki;
                re[fft_size - k] = kr;
                im[fft_size - k] = -ki;
            }
            self.inverseFft(&re, &im);
            const base = t * hop_size;
            for (0..fft_size) |i| {
                const w = self.window[i];
                sum[base + i] += re[i] * inv_n * w;
                env[base + i] += w * w;
            }
        }
        const center = fft_size / 2;
        for (0..samples) |i| {
            const w = env[center + i];
            out[i * stride] = if (w > 1e-12) @floatCast(sum[center + i] / w) else 0.0;
        }
    }
};

test "iSTFT reconstructs a constant DC spectrum with periodic Hann COLA" {
    const a = std.testing.allocator;
    const plan = Plan.init();
    const frames: usize = 32;
    const samples: usize = 8 * 1920;
    const spec = try a.alloc(f32, frames * freq_bins * 2);
    defer a.free(spec);
    @memset(spec, 0.0);
    for (0..frames) |t| {
        spec[t * freq_bins * 2 + 0] = 0.25 * @as(f32, fft_size);
        spec[t * freq_bins * 2 + 2] = -0.125 * @as(f32, fft_size);
    }
    const pcm = try a.alloc(f32, samples);
    defer a.free(pcm);
    try plan.runChannel(a, spec, frames, samples, pcm, 1);
    for (pcm[2048 .. samples - 2048]) |v| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), v, 1e-5);
    }
}
