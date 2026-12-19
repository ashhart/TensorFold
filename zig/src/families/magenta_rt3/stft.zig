//! Streaming causal 48 kHz stereo STFT/iSTFT (N=960, hop=480, Hann) and stereo WAV I/O for SpectroStream.
const std = @import("std");
const cfg = @import("config.zig");

pub const frame_len = cfg.stft_frame_length; // 960
pub const frame_step = cfg.stft_frame_step; // 480
pub const fft_len = cfg.stft_fft_length; // 960 = 64 * 3 * 5
pub const half_bins = fft_len / 2 + 1; // 481
pub const num_bins = cfg.stft_num_bins; // 480 (bins 0..479 when keep_dc=true, or 1..480 when keep_dc=false)

pub const Complex = struct { re: f32, im: f32 };

/// Periodic Hann window of length 960 matching tensorflow.signal.hann_window / sequence_layers.mlx.signal.hann_window.
pub fn hannWindow() [frame_len]f32 {
    var w: [frame_len]f32 = undefined;
    for (0..frame_len) |i| {
        const theta = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(frame_len));
        w[i] = @floatCast(0.5 - 0.5 * @cos(theta));
    }
    return w;
}

/// Inverse STFT synthesis window: w[n] / sum_k w[n + k*hop]^2 (COLA-exact for 50% overlap Hann -> w[n] / 0.75).
pub fn inverseHannWindow() [frame_len]f32 {
    const w = hannWindow();
    var denom: [frame_step]f64 = @splat(0.0);
    for (0..frame_len) |i| {
        const v: f64 = w[i];
        denom[i % frame_step] += v * v;
    }
    var out: [frame_len]f32 = undefined;
    for (0..frame_len) |i| out[i] = @floatCast(@as(f64, w[i]) / denom[i % frame_step]);
    return out;
}

/// Radix-2 in-place Cooley-Tukey FFT on a power-of-two buffer (length 64 here).
fn fftRadix2(buf: []Complex, inverse: bool) void {
    const n = buf.len;
    var j: usize = 0;
    for (1..n) |i| {
        var bit = n >> 1;
        while (j & bit != 0) : (bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std.mem.swap(Complex, &buf[i], &buf[j]);
    }
    const sign: f64 = if (inverse) 1.0 else -1.0;
    var len: usize = 2;
    while (len <= n) : (len <<= 1) {
        const half = len >> 1;
        const ang = sign * 2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        const wlen_re: f32 = @floatCast(@cos(ang));
        const wlen_im: f32 = @floatCast(@sin(ang));
        var i: usize = 0;
        while (i < n) : (i += len) {
            var wre: f32 = 1.0;
            var wim: f32 = 0.0;
            for (0..half) |k| {
                const u = buf[i + k];
                const v = buf[i + k + half];
                const t_re = v.re * wre - v.im * wim;
                const t_im = v.re * wim + v.im * wre;
                buf[i + k] = .{ .re = u.re + t_re, .im = u.im + t_im };
                buf[i + k + half] = .{ .re = u.re - t_re, .im = u.im - t_im };
                const nre = wre * wlen_re - wim * wlen_im;
                wim = wre * wlen_im + wim * wlen_re;
                wre = nre;
            }
        }
    }
}

/// Exact 960-point complex FFT via 15 x 64 mixed-radix Cooley-Tukey decomposition (15 = 3 x 5, 64 = 2^6).
pub fn fft960(in: *const [fft_len]Complex, out: *[fft_len]Complex, inverse: bool) void {
    const sign: f64 = if (inverse) 1.0 else -1.0;
    var stage1: [15][64]Complex = undefined;
    // Step 1: 15 independent 64-point radix-2 FFTs along stride 15.
    for (0..15) |r| {
        for (0..64) |m| stage1[r][m] = in[15 * m + r];
        fftRadix2(&stage1[r], inverse);
    }
    // Step 2: Twiddle multiply W_960^(r * k2) and 15-point DFT (factored as 3 x 5) for each k2 in 0..63.
    const c5_1: f32 = @floatCast(@cos(2.0 * std.math.pi / 5.0));
    const s5_1: f32 = @floatCast(sign * @sin(2.0 * std.math.pi / 5.0));
    const c5_2: f32 = @floatCast(@cos(4.0 * std.math.pi / 5.0));
    const s5_2: f32 = @floatCast(sign * @sin(4.0 * std.math.pi / 5.0));
    const c3: f32 = -0.5;
    const s3: f32 = @floatCast(sign * @sqrt(3.0) * 0.5);
    var col: [15]Complex = undefined;
    var d3: [3][5]Complex = undefined;
    for (0..64) |k2| {
        for (0..15) |r| {
            const ang = sign * 2.0 * std.math.pi * @as(f64, @floatFromInt(r * k2)) / 960.0;
            const wr: f32 = @floatCast(@cos(ang));
            const wi: f32 = @floatCast(@sin(ang));
            const z = stage1[r][k2];
            col[r] = .{ .re = z.re * wr - z.im * wi, .im = z.re * wi + z.im * wr };
        }
        // 3-point DFTs along stride 5 (5 groups).
        for (0..5) |p| {
            const a = col[p];
            const b = col[p + 5];
            const c = col[p + 10];
            const bc_re = b.re + c.re;
            const bc_im = b.im + c.im;
            const bd_re = b.re - c.re;
            const bd_im = b.im - c.im;
            d3[0][p] = .{ .re = a.re + bc_re, .im = a.im + bc_im };
            d3[1][p] = .{ .re = a.re + c3 * bc_re - s3 * bd_im, .im = a.im + c3 * bc_im + s3 * bd_re };
            d3[2][p] = .{ .re = a.re + c3 * bc_re + s3 * bd_im, .im = a.im + c3 * bc_im - s3 * bd_re };
        }
        // Twiddle W_15^(q * p) and 5-point DFTs for q in 0..2.
        for (0..3) |q| {
            var v: [5]Complex = undefined;
            for (0..5) |p| {
                const ang = sign * 2.0 * std.math.pi * @as(f64, @floatFromInt(q * p)) / 15.0;
                const wr: f32 = @floatCast(@cos(ang));
                const wi: f32 = @floatCast(@sin(ang));
                const z = d3[q][p];
                v[p] = .{ .re = z.re * wr - z.im * wi, .im = z.re * wi + z.im * wr };
            }
            const t1_re = v[1].re + v[4].re;
            const t1_im = v[1].im + v[4].im;
            const t2_re = v[2].re + v[3].re;
            const t2_im = v[2].im + v[3].im;
            const d1_re = v[1].re - v[4].re;
            const d1_im = v[1].im - v[4].im;
            const d2_re = v[2].re - v[3].re;
            const d2_im = v[2].im - v[3].im;
            const y0 = Complex{ .re = v[0].re + t1_re + t2_re, .im = v[0].im + t1_im + t2_im };
            const r1 = v[0].re + c5_1 * t1_re + c5_2 * t2_re;
            const im1 = v[0].im + c5_1 * t1_im + c5_2 * t2_im;
            const ui1 = s5_1 * d1_im + s5_2 * d2_im;
            const w1 = s5_1 * d1_re + s5_2 * d2_re;
            const r2 = v[0].re + c5_2 * t1_re + c5_1 * t2_re;
            const im2 = v[0].im + c5_2 * t1_im + c5_1 * t2_im;
            const ui2 = s5_2 * d1_im - s5_1 * d2_im;
            const w2 = s5_2 * d1_re - s5_1 * d2_re;
            out[k2 + 64 * (q + 0)] = y0;
            out[k2 + 64 * (q + 3)] = .{ .re = r1 - ui1, .im = im1 + w1 };
            out[k2 + 64 * (q + 6)] = .{ .re = r2 - ui2, .im = im2 + w2 };
            out[k2 + 64 * (q + 9)] = .{ .re = r2 + ui2, .im = im2 - w2 };
            out[k2 + 64 * (q + 12)] = .{ .re = r1 + ui1, .im = im1 - w1 };
        }
    }
    if (inverse) {
        const inv: f32 = 1.0 / @as(f32, @floatFromInt(fft_len));
        for (out) |*z| {
            z.re *= inv;
            z.im *= inv;
        }
    }
}

/// Streaming causal stereo STFT (semicausal 480-sample overlap buffer); produces 4 frames per 1920-sample chunk.
pub const StreamStft = struct {
    win: [frame_len]f32,
    prev: [frame_step][2]f32 = @splat(.{ 0, 0 }),
    keep_dc: bool = true,

    pub fn init(keep_dc: bool) StreamStft {
        return .{ .win = hannWindow(), .keep_dc = keep_dc };
    }

    pub fn reset(self: *StreamStft) void {
        self.prev = @splat(.{ 0, 0 });
    }

    /// Encode one 480-sample stereo hop into [480][4] floats (ch0_re, ch0_im, ch1_re, ch1_im per freq bin).
    pub fn stepHop(self: *StreamStft, hop: *const [frame_step][2]f32, out: *[num_bins][4]f32) void {
        var in_c: [fft_len]Complex = undefined;
        var out_c: [fft_len]Complex = undefined;
        const bin0: usize = if (self.keep_dc) 0 else 1;
        for (0..2) |ch| {
            for (0..frame_step) |i| in_c[i] = .{ .re = self.prev[i][ch] * self.win[i], .im = 0 };
            for (0..frame_step) |i| in_c[frame_step + i] = .{ .re = hop[i][ch] * self.win[frame_step + i], .im = 0 };
            fft960(&in_c, &out_c, false);
            for (0..num_bins) |b| {
                out[b][2 * ch + 0] = out_c[bin0 + b].re;
                out[b][2 * ch + 1] = out_c[bin0 + b].im;
            }
        }
        self.prev = hop.*;
    }

    /// Encode one 40 ms token frame (1920 stereo samples) into 4 STFT frames [4][480][4].
    pub fn stepFrame(self: *StreamStft, pcm: *const [cfg.samples_per_frame][2]f32, out: *[4][num_bins][4]f32) void {
        for (0..4) |f| {
            const hop: *const [frame_step][2]f32 = @ptrCast(pcm[f * frame_step ..][0..frame_step]);
            self.stepHop(hop, &out[f]);
        }
    }
};

/// Streaming causal stereo InverseSTFT with overlap-add state (480-sample carry buffer).
pub const StreamIstft = struct {
    inv_win: [frame_len]f32,
    carry: [frame_step][2]f32 = @splat(.{ 0, 0 }),
    keep_dc: bool = true,

    pub fn init(keep_dc: bool) StreamIstft {
        return .{ .inv_win = inverseHannWindow(), .keep_dc = keep_dc };
    }

    pub fn reset(self: *StreamIstft) void {
        self.carry = @splat(.{ 0, 0 });
    }

    /// Decode one STFT frame [480][4] into one 480-sample stereo hop via conjugate-symmetric 960-point IFFT.
    pub fn stepHop(self: *StreamIstft, spec: *const [num_bins][4]f32, out: *[frame_step][2]f32) void {
        var in_c: [fft_len]Complex = undefined;
        var out_c: [fft_len]Complex = undefined;
        const bin0: usize = if (self.keep_dc) 0 else 1;
        for (0..2) |ch| {
            for (0..fft_len) |i| in_c[i] = .{ .re = 0, .im = 0 };
            for (0..num_bins) |b| {
                const k = bin0 + b;
                in_c[k] = .{ .re = spec[b][2 * ch + 0], .im = spec[b][2 * ch + 1] };
            }
            for (1..fft_len / 2) |k| in_c[fft_len - k] = .{ .re = in_c[k].re, .im = -in_c[k].im };
            fft960(&in_c, &out_c, true);
            for (0..frame_step) |i| {
                out[i][ch] = self.carry[i][ch] + out_c[i].re * self.inv_win[i];
                self.carry[i][ch] = out_c[frame_step + i].re * self.inv_win[frame_step + i];
            }
        }
    }

    /// Decode 4 STFT frames into one 40 ms stereo audio frame (1920 stereo samples).
    pub fn stepFrame(self: *StreamIstft, spec: *const [4][num_bins][4]f32, out: *[cfg.samples_per_frame][2]f32) void {
        for (0..4) |f| {
            const hop: *[frame_step][2]f32 = @ptrCast(out[f * frame_step ..][0..frame_step]);
            self.stepHop(&spec[f], hop);
        }
    }
};

/// Stereo RIFF WAVE audio (interleaved [L, R] f32 samples in [-1, 1]).
pub const StereoAudio = struct {
    rate: u32,
    frames: [][2]f32,

    pub fn deinit(self: StereoAudio, gpa: std.mem.Allocator) void {
        gpa.free(self.frames);
    }
};

/// Decode mono or stereo RIFF WAVE (PCM 16/24/32 or IEEE f32); mono inputs duplicate to both stereo channels.
pub fn decodeStereoWav(gpa: std.mem.Allocator, bytes: []const u8) !StereoAudio {
    if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) return error.NotWav;
    var at: usize = 12;
    var tag: u16 = 0;
    var ch: u16 = 0;
    var rate: u32 = 0;
    var bits: u16 = 0;
    var data: ?[]const u8 = null;
    while (at + 8 <= bytes.len) {
        const id = bytes[at..][0..4];
        const len = std.mem.readInt(u32, bytes[at + 4 ..][0..4], .little);
        const body = bytes[at + 8 .. @min(bytes.len, at + 8 + len)];
        if (std.mem.eql(u8, id, "fmt ")) {
            if (body.len < 16) return error.BadWav;
            tag = std.mem.readInt(u16, body[0..2], .little);
            ch = std.mem.readInt(u16, body[2..4], .little);
            rate = std.mem.readInt(u32, body[4..8], .little);
            bits = std.mem.readInt(u16, body[14..16], .little);
            if (tag == 0xFFFE and body.len >= 26) tag = std.mem.readInt(u16, body[24..26], .little);
        } else if (std.mem.eql(u8, id, "data")) data = body;
        at += 8 + @as(usize, len) + (len & 1);
    }
    const d = data orelse return error.BadWav;
    if (ch == 0 or ch > 2 or rate == 0) return error.UnsupportedWav;
    const bps: usize = bits / 8;
    if (!((tag == 1 and (bits == 16 or bits == 24 or bits == 32)) or (tag == 3 and bits == 32))) return error.UnsupportedWav;
    const n = d.len / (bps * ch);
    const out = try gpa.alloc([2]f32, n);
    for (out, 0..) |*o, i| {
        var pair = [2]f32{ 0, 0 };
        for (0..ch) |c| {
            const p = d[(i * ch + c) * bps ..];
            pair[c] = switch (tag) {
                3 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
                else => switch (bits) {
                    16 => @as(f32, @floatFromInt(std.mem.readInt(i16, p[0..2], .little))) / 32768.0,
                    24 => @as(f32, @floatFromInt(std.mem.readInt(i24, p[0..3], .little))) / 8388608.0,
                    else => @as(f32, @floatFromInt(std.mem.readInt(i32, p[0..4], .little))) / 2147483648.0,
                },
            };
        }
        o.* = if (ch == 1) .{ pair[0], pair[0] } else pair;
    }
    return .{ .rate = rate, .frames = out };
}

/// Windowed-sinc stereo resampler (Hann-windowed 16-tap radius with anti-alias cutoff on downsampling).
pub fn resampleStereo(gpa: std.mem.Allocator, src: []const [2]f32, src_rate: u32, dst_rate: u32) ![][2]f32 {
    if (src_rate == 0 or dst_rate == 0) return error.InvalidSampleRate;
    if (src_rate == dst_rate) return gpa.dupe([2]f32, src);
    if (src.len == 0) return gpa.alloc([2]f32, 0);
    const ratio: f64 = @as(f64, @floatFromInt(src_rate)) / @as(f64, @floatFromInt(dst_rate));
    const dst_len: usize = @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(src.len)) / ratio))));
    const out = try gpa.alloc([2]f32, dst_len);
    const cutoff: f64 = @min(1.0, 1.0 / ratio);
    const half_width: f64 = 16.0 / cutoff;
    const hw_i: isize = @intFromFloat(@ceil(half_width));
    const src_len_i: isize = @intCast(src.len);

    for (out, 0..) |*dst, i| {
        const center = (@as(f64, @floatFromInt(i)) + 0.5) * ratio - 0.5;
        const c_idx: isize = @intFromFloat(@floor(center));
        const lo = @max(@as(isize, 0), c_idx - hw_i);
        const hi = @min(src_len_i - 1, c_idx + hw_i);
        var acc0: f64 = 0;
        var acc1: f64 = 0;
        var wsum: f64 = 0;
        var k = lo;
        while (k <= hi) : (k += 1) {
            const x = center - @as(f64, @floatFromInt(k));
            if (@abs(x) >= half_width) continue;
            const win = 0.5 * (1.0 + @cos(std.math.pi * x / half_width));
            const sx = x * cutoff;
            const sinc = if (@abs(sx) < 1e-9) 1.0 else @sin(std.math.pi * sx) / (std.math.pi * sx);
            const w = win * sinc * cutoff;
            const s = src[@intCast(k)];
            acc0 += w * s[0];
            acc1 += w * s[1];
            wsum += w;
        }
        const inv = if (wsum > 1e-9) 1.0 / wsum else 0.0;
        dst.* = .{ @floatCast(acc0 * inv), @floatCast(acc1 * inv) };
    }
    return out;
}

/// Encode 48 kHz stereo PCM16 RIFF WAVE bytes.
pub fn encodeStereoWav16(gpa: std.mem.Allocator, frames: []const [2]f32, rate: u32) ![]u8 {
    const data_len: u32 = @intCast(frames.len * 4);
    const out = try gpa.alloc(u8, 44 + data_len);
    @memcpy(out[0..4], "RIFF");
    std.mem.writeInt(u32, out[4..8], data_len + 36, .little);
    @memcpy(out[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, out[16..20], 16, .little);
    std.mem.writeInt(u16, out[20..22], 1, .little);
    std.mem.writeInt(u16, out[22..24], 2, .little);
    std.mem.writeInt(u32, out[24..28], rate, .little);
    std.mem.writeInt(u32, out[28..32], rate * 4, .little);
    std.mem.writeInt(u16, out[32..34], 4, .little);
    std.mem.writeInt(u16, out[34..36], 16, .little);
    @memcpy(out[36..40], "data");
    std.mem.writeInt(u32, out[40..44], data_len, .little);
    for (frames, 0..) |f, i| {
        const l: i16 = @intFromFloat(@round(std.math.clamp(f[0], -1.0, 1.0) * 32767.0));
        const r: i16 = @intFromFloat(@round(std.math.clamp(f[1], -1.0, 1.0) * 32767.0));
        std.mem.writeInt(i16, out[44 + 4 * i ..][0..2], l, .little);
        std.mem.writeInt(i16, out[44 + 4 * i + 2 ..][0..2], r, .little);
    }
    return out;
}

test "fft960 round-trip and streaming stereo STFT/iSTFT exact reconstruction" {
    const t = std.testing;
    var x: [fft_len]Complex = undefined;
    var f: [fft_len]Complex = undefined;
    var y: [fft_len]Complex = undefined;
    for (0..fft_len) |i| {
        const fi: f64 = @floatFromInt(i);
        x[i] = .{ .re = @floatCast(@sin(2.0 * std.math.pi * 7.0 * fi / 960.0) + 0.3 * @cos(2.0 * std.math.pi * 41.0 * fi / 960.0)), .im = 0 };
    }
    fft960(&x, &f, false);
    fft960(&f, &y, true);
    for (0..fft_len) |i| {
        try t.expectApproxEqAbs(x[i].re, y[i].re, 1e-4);
        try t.expectApproxEqAbs(@as(f32, 0.0), y[i].im, 1e-4);
    }

    // Streaming STFT -> iSTFT reconstructs stereo audio with 1-hop (480-sample) causal delay.
    var stft = StreamStft.init(true);
    var istft = StreamIstft.init(true);
    var in_frame: [cfg.samples_per_frame][2]f32 = undefined;
    var spec: [4][num_bins][4]f32 = undefined;
    var out_frame: [cfg.samples_per_frame][2]f32 = undefined;
    var prev_tail: [frame_step][2]f32 = @splat(.{ 0, 0 });
    for (0..3) |blk| {
        for (0..cfg.samples_per_frame) |i| {
            const s: f64 = @floatFromInt(blk * cfg.samples_per_frame + i);
            in_frame[i] = .{
                @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * s / 48000.0)),
                @floatCast(0.4 * @cos(2.0 * std.math.pi * 880.0 * s / 48000.0)),
            };
        }
        stft.stepFrame(&in_frame, &spec);
        istft.stepFrame(&spec, &out_frame);
        if (blk > 0) {
            for (0..frame_step) |i| {
                try t.expectApproxEqAbs(prev_tail[i][0], out_frame[i][0], 1e-4);
                try t.expectApproxEqAbs(prev_tail[i][1], out_frame[i][1], 1e-4);
            }
            for (frame_step..cfg.samples_per_frame) |i| {
                try t.expectApproxEqAbs(in_frame[i - frame_step][0], out_frame[i][0], 1e-4);
                try t.expectApproxEqAbs(in_frame[i - frame_step][1], out_frame[i][1], 1e-4);
            }
        }
        @memcpy(&prev_tail, in_frame[cfg.samples_per_frame - frame_step ..]);
    }

    const wav = try encodeStereoWav16(t.allocator, &in_frame, 48000);
    defer t.allocator.free(wav);
    const dec = try decodeStereoWav(t.allocator, wav);
    defer dec.deinit(t.allocator);
    try t.expectEqual(@as(u32, 48000), dec.rate);
    try t.expectEqual(cfg.samples_per_frame, dec.frames.len);
    try t.expectApproxEqAbs(in_frame[100][0], dec.frames[100][0], 1e-4);

    // Resampling 44.1 kHz -> 48 kHz preserves a 440 Hz tone accurately.
    var s44: [4410][2]f32 = undefined;
    for (&s44, 0..) |*dst, idx| {
        const v: f32 = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(idx)) / 44100.0));
        dst.* = .{ v, -v };
    }
    const s48 = try resampleStereo(t.allocator, &s44, 44100, 48000);
    defer t.allocator.free(s48);
    try t.expectEqual(@as(usize, 4800), s48.len);
    const mid_expected: f32 = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * 2400.0 / 48000.0));
    try t.expectApproxEqAbs(mid_expected, s48[2400][0], 1e-2);
    try t.expectApproxEqAbs(-mid_expected, s48[2400][1], 1e-2);
}
