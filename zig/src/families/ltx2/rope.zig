//! LTX-2.5 positional embeddings (3D video, 1D audio, cross, connector, Gemma 4) and BWE filter.
const std = @import("std");
const bf16 = @import("core").bf16_round;
const rope_freq = @import("core").rope_freq;
const cfg = @import("config.zig");

const bf16_one: u16 = 0x3f80;
const bf16_zero: u16 = 0x0000;

/// Split-RoPE cosine and sine tables in `[heads, seq_len, half_dim]` BF16 layout.
pub const RopeTable = struct {
    cos_bf16: []u16,
    sin_bf16: []u16,
    heads: usize,
    seq_len: usize,
    half_dim: usize,

    pub fn deinit(self: *RopeTable, a: std.mem.Allocator) void {
        a.free(self.cos_bf16);
        a.free(self.sin_bf16);
        self.* = undefined;
    }
};

/// Standard half-split Gemma 4 RoPE tables in `[seq_len, head_dim]` BF16 layout.
pub const GemmaRopeTable = struct {
    cos_bf16: []u16,
    sin_bf16: []u16,
    seq_len: usize,
    head_dim: usize,

    pub fn deinit(self: *GemmaRopeTable, a: std.mem.Allocator) void {
        a.free(self.cos_bf16);
        a.free(self.sin_bf16);
        self.* = undefined;
    }
};

/// PixArt-Alpha 256-dim sinusoidal timestep embedding (cos first, downscale_freq_shift=0) in BF16.
pub fn sinusoidalTimestep(t: f32, out_bf16: *[256]u16) void {
    const half_dim: usize = 128;
    const neg_log_max: f64 = -@log(@as(f64, 10000.0));
    const denom: f64 = @floatFromInt(half_dim);
    const t32: f32 = t;
    for (0..half_dim) |j| {
        const exp_val: f32 = @floatCast(neg_log_max * @as(f64, @floatFromInt(j)) / denom);
        const angle: f32 = t32 * @exp(exp_val);
        out_bf16[j] = bf16.bits(@cos(angle));
        out_bf16[half_dim + j] = bf16.bits(@sin(angle));
    }
}

/// Alias matching the architecture specification name.
pub const SinusoidalTimestep = sinusoidalTimestep;

/// Matches `generate_freq_grid_np`: `theta ** linspace(0, 1, count)` in f64, scaled by pi/2, as f32.
fn buildFreqGrid(a: std.mem.Allocator, theta: f64, n_dims: usize, dim: usize) ![]f32 {
    const count = dim / (2 * n_dims);
    const grid = try a.alloc(f32, count);
    if (count == 0) return grid;
    const half_pi: f64 = std.math.pi / 2.0;
    if (count == 1) {
        grid[0] = @floatCast(half_pi);
        return grid;
    }
    const denom: f64 = @floatFromInt(count - 1);
    for (0..count) |k| {
        const frac = @as(f64, @floatFromInt(k)) / denom;
        grid[k] = @floatCast(std.math.pow(f64, theta, frac) * half_pi);
    }
    return grid;
}

fn causalVideoBounds(f: usize) struct { start: usize, end: usize } {
    const s_raw = f * cfg.video_vae.scale_t + 1;
    const e_raw = (f + 1) * cfg.video_vae.scale_t + 1;
    return .{
        .start = if (s_raw > cfg.video_vae.scale_t) s_raw - cfg.video_vae.scale_t else 0,
        .end = if (e_raw > cfg.video_vae.scale_t) e_raw - cfg.video_vae.scale_t else 0,
    };
}

fn causalAudioMelBounds(n: usize) struct { start: usize, end: usize } {
    const ds = cfg.audio_vae.downsample_factor;
    const s_raw = n * ds + 1;
    const e_raw = (n + 1) * ds + 1;
    return .{
        .start = if (s_raw > ds) s_raw - ds else 0,
        .end = if (e_raw > ds) e_raw - ds else 0,
    };
}

/// Computes 3D video self-attention split-RoPE tables shaped `[32, f_lat*h_lat*w_lat, 64]`.
pub fn video3dRope(a: std.mem.Allocator, f_lat: usize, h_lat: usize, w_lat: usize, fps: f32) !RopeTable {
    if (!std.math.isFinite(fps) or fps <= 0.0) return error.InvalidFps;
    const heads = cfg.dit.v_heads;
    const dim = cfg.dit.v_dim;
    const half_head = cfg.dit.v_head_dim / 2;
    const expected_freqs = dim / 2;
    const n_dims: usize = 3;
    const m_count = dim / (2 * n_dims);
    const pad_size = expected_freqs - m_count * n_dims;

    const hw = try std.math.mul(usize, h_lat, w_lat);
    const t_v = try std.math.mul(usize, f_lat, hw);
    const total = try std.math.mul(usize, try std.math.mul(usize, heads, t_v), half_head);

    const grid = try buildFreqGrid(a, cfg.dit.rope_theta, n_dims, dim);
    defer a.free(grid);

    const cos_buf = try a.alloc(u16, total);
    errdefer a.free(cos_buf);
    const sin_buf = try a.alloc(u16, total);
    errdefer a.free(sin_buf);

    const max0: f32 = @floatFromInt(cfg.dit.v_max_pos[0]);
    const max1: f32 = @floatFromInt(cfg.dit.v_max_pos[1]);
    const max2: f32 = @floatFromInt(cfg.dit.v_max_pos[2]);
    const sh: f32 = @floatFromInt(cfg.video_vae.scale_h);
    const sw: f32 = @floatFromInt(cfg.video_vae.scale_w);

    var tok: usize = 0;
    for (0..f_lat) |f| {
        const tb = causalVideoBounds(f);
        const t_s: f32 = @as(f32, @floatFromInt(tb.start)) / fps;
        const t_e: f32 = @as(f32, @floatFromInt(tb.end)) / fps;
        const s0: f32 = 2.0 * (((t_s + t_e) / 2.0) / max0) - 1.0;

        for (0..h_lat) |h| {
            const h_s: f32 = @as(f32, @floatFromInt(h)) * sh;
            const h_e: f32 = @as(f32, @floatFromInt(h + 1)) * sh;
            const s1: f32 = 2.0 * (((h_s + h_e) / 2.0) / max1) - 1.0;

            for (0..w_lat) |w| {
                const w_s: f32 = @as(f32, @floatFromInt(w)) * sw;
                const w_e: f32 = @as(f32, @floatFromInt(w + 1)) * sw;
                const s2: f32 = 2.0 * (((w_s + w_e) / 2.0) / max2) - 1.0;
                const scales = [3]f32{ s0, s1, s2 };

                for (0..pad_size) |idx| {
                    const out_idx = ((idx / half_head) * t_v + tok) * half_head + (idx % half_head);
                    cos_buf[out_idx] = bf16_one;
                    sin_buf[out_idx] = bf16_zero;
                }
                for (0..m_count) |k| {
                    const freq = grid[k];
                    inline for (0..3) |d| {
                        const idx = pad_size + k * 3 + d;
                        const angle = freq * scales[d];
                        const out_idx = ((idx / half_head) * t_v + tok) * half_head + (idx % half_head);
                        cos_buf[out_idx] = bf16.bits(@cos(angle));
                        sin_buf[out_idx] = bf16.bits(@sin(angle));
                    }
                }
                tok += 1;
            }
        }
    }

    return .{
        .cos_bf16 = cos_buf,
        .sin_bf16 = sin_buf,
        .heads = heads,
        .seq_len = t_v,
        .half_dim = half_head,
    };
}

/// Computes 1D audio self-attention split-RoPE tables shaped `[32, t_a, 32]`.
pub fn audio1dRope(a: std.mem.Allocator, t_a: usize) !RopeTable {
    const heads = cfg.dit.a_heads;
    const dim = cfg.dit.a_dim;
    const half_head = cfg.dit.a_head_dim / 2;
    const m_count = dim / 2;

    const total = try std.math.mul(usize, try std.math.mul(usize, heads, t_a), half_head);
    const grid = try buildFreqGrid(a, cfg.dit.rope_theta, 1, dim);
    defer a.free(grid);

    const cos_buf = try a.alloc(u16, total);
    errdefer a.free(cos_buf);
    const sin_buf = try a.alloc(u16, total);
    errdefer a.free(sin_buf);

    const max0: f32 = @floatFromInt(cfg.dit.a_max_pos[0]);
    const hop: f32 = @floatFromInt(cfg.audio_vae.hop_length);
    const sr: f32 = @floatFromInt(cfg.audio_vae.sample_rate_in);

    for (0..t_a) |n| {
        const mb = causalAudioMelBounds(n);
        const s_sec: f32 = @as(f32, @floatFromInt(mb.start)) * hop / sr;
        const e_sec: f32 = @as(f32, @floatFromInt(mb.end)) * hop / sr;
        const scale: f32 = 2.0 * (((s_sec + e_sec) / 2.0) / max0) - 1.0;

        for (0..m_count) |k| {
            const angle = grid[k] * scale;
            const out_idx = ((k / half_head) * t_a + n) * half_head + (k % half_head);
            cos_buf[out_idx] = bf16.bits(@cos(angle));
            sin_buf[out_idx] = bf16.bits(@sin(angle));
        }
    }

    return .{
        .cos_bf16 = cos_buf,
        .sin_bf16 = sin_buf,
        .heads = heads,
        .seq_len = t_a,
        .half_dim = half_head,
    };
}

/// Computes temporal-only 1D cross-attention split-RoPE for video tokens `[32, T_v, 32]`.
pub fn videoCross1dRope(a: std.mem.Allocator, f_lat: usize, h_lat: usize, w_lat: usize, fps: f32) !RopeTable {
    if (!std.math.isFinite(fps) or fps <= 0.0) return error.InvalidFps;
    const heads = cfg.dit.a_heads;
    const dim = cfg.dit.a_dim;
    const half_head = cfg.dit.a_head_dim / 2;
    const m_count = dim / 2;

    const hw = try std.math.mul(usize, h_lat, w_lat);
    const t_v = try std.math.mul(usize, f_lat, hw);
    const total = try std.math.mul(usize, try std.math.mul(usize, heads, t_v), half_head);

    const grid = try buildFreqGrid(a, cfg.dit.rope_theta, 1, dim);
    defer a.free(grid);

    const cos_buf = try a.alloc(u16, total);
    errdefer a.free(cos_buf);
    const sin_buf = try a.alloc(u16, total);
    errdefer a.free(sin_buf);

    const max0: f32 = @floatFromInt(cfg.dit.a_max_pos[0]);
    for (0..f_lat) |f| {
        const tb = causalVideoBounds(f);
        const t_s: f32 = @as(f32, @floatFromInt(tb.start)) / fps;
        const t_e: f32 = @as(f32, @floatFromInt(tb.end)) / fps;
        const scale: f32 = 2.0 * (((t_s + t_e) / 2.0) / max0) - 1.0;

        for (0..m_count) |k| {
            const angle = grid[k] * scale;
            const c_bits = bf16.bits(@cos(angle));
            const s_bits = bf16.bits(@sin(angle));
            const h = k / half_head;
            const c = k % half_head;
            const base_tok = f * hw;
            for (0..hw) |sp| {
                const out_idx = (h * t_v + base_tok + sp) * half_head + c;
                cos_buf[out_idx] = c_bits;
                sin_buf[out_idx] = s_bits;
            }
        }
    }

    return .{
        .cos_bf16 = cos_buf,
        .sin_bf16 = sin_buf,
        .heads = heads,
        .seq_len = t_v,
        .half_dim = half_head,
    };
}

/// Computes 1D text-connector split-RoPE shaped `[heads, seq_len, (dim / heads) / 2]`.
pub fn connector1dRope(a: std.mem.Allocator, seq_len: usize, dim: usize, heads: usize) !RopeTable {
    const head_pair = std.math.mul(usize, heads, 2) catch return error.InvalidRopeGeometry;
    if (heads == 0 or dim == 0 or dim % head_pair != 0) return error.InvalidRopeGeometry;
    const half_head = (dim / heads) / 2;
    const m_count = dim / 2;

    const total = try std.math.mul(usize, try std.math.mul(usize, heads, seq_len), half_head);
    const grid = try buildFreqGrid(a, cfg.dit.rope_theta, 1, dim);
    defer a.free(grid);

    const cos_buf = try a.alloc(u16, total);
    errdefer a.free(cos_buf);
    const sin_buf = try a.alloc(u16, total);
    errdefer a.free(sin_buf);

    const max_pos: f32 = @floatFromInt(cfg.dit.connector_max_pos);
    for (0..seq_len) |t| {
        const frac: f32 = @as(f32, @floatFromInt(t)) / max_pos;
        const scale: f32 = 2.0 * frac - 1.0;
        for (0..m_count) |k| {
            const angle = grid[k] * scale;
            const out_idx = ((k / half_head) * seq_len + t) * half_head + (k % half_head);
            cos_buf[out_idx] = bf16.bits(@cos(angle));
            sin_buf[out_idx] = bf16.bits(@sin(angle));
        }
    }

    return .{
        .cos_bf16 = cos_buf,
        .sin_bf16 = sin_buf,
        .heads = heads,
        .seq_len = seq_len,
        .half_dim = half_head,
    };
}

/// Computes Gemma 4 half-split RoPE `[seq_len, head_dim]` in BF16 (sliding and proportional global).
pub fn gemma4Rope(
    a: std.mem.Allocator,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
    partial_rotary_factor: f64,
) !GemmaRopeTable {
    if (head_dim == 0 or (head_dim & 1) != 0) return error.InvalidRopeGeometry;
    if (!std.math.isFinite(theta) or theta <= 0.0) return error.InvalidRopeGeometry;
    if (!std.math.isFinite(partial_rotary_factor) or partial_rotary_factor <= 0.0 or partial_rotary_factor > 1.0) {
        return error.InvalidRopeGeometry;
    }
    const half = head_dim / 2;
    const rotated: usize = @intFromFloat(@round(@as(f64, @floatFromInt(half)) * partial_rotary_factor));

    const inv_freq = try a.alloc(f32, half);
    defer a.free(inv_freq);
    rope_freq.proportional(theta, head_dim, rotated, inv_freq);

    const total = try std.math.mul(usize, seq_len, head_dim);
    const cos_buf = try a.alloc(u16, total);
    errdefer a.free(cos_buf);
    const sin_buf = try a.alloc(u16, total);
    errdefer a.free(sin_buf);

    for (0..seq_len) |pos| {
        const p: f32 = @floatFromInt(pos);
        const row = pos * head_dim;
        for (0..half) |i| {
            const angle: f32 = p * inv_freq[i];
            const c_bits = bf16.bits(@cos(angle));
            const s_bits = bf16.bits(@sin(angle));
            cos_buf[row + i] = c_bits;
            cos_buf[row + half + i] = c_bits;
            sin_buf[row + i] = s_bits;
            sin_buf[row + half + i] = s_bits;
        }
    }

    return .{
        .cos_bf16 = cos_buf,
        .sin_bf16 = sin_buf,
        .seq_len = seq_len,
        .head_dim = head_dim,
    };
}

/// Analytical 43-tap Hann-windowed sinc 3x upsampling filter for Audio BWE skip connection.
pub fn hannSinc3xFilter() [43]f32 {
    const ratio: f64 = 3.0;
    const rolloff: f64 = 0.99;
    const lowpass_width: f64 = 6.0;
    const width: f64 = 7.0;
    var out: [43]f32 = undefined;
    for (0..out.len) |i| {
        const t = (@as(f64, @floatFromInt(i)) / ratio - width) * rolloff;
        const t_clamped = std.math.clamp(t, -lowpass_width, lowpass_width);
        const w_cos = @cos(t_clamped * std.math.pi / lowpass_width / 2.0);
        const window = w_cos * w_cos;
        const sinc = if (t == 0.0) 1.0 else @sin(std.math.pi * t) / (std.math.pi * t);
        out[i] = @floatCast(sinc * window * rolloff / ratio);
    }
    return out;
}

test "rope: sinusoidal timestep places cos before sin and matches exact endpoints" {
    var out: [256]u16 = undefined;
    sinusoidalTimestep(0.0, &out);
    for (0..128) |j| {
        try std.testing.expectEqual(bf16_one, out[j]);
        try std.testing.expectEqual(bf16_zero, out[128 + j]);
    }
    sinusoidalTimestep(1000.0, &out);
    try std.testing.expectApproxEqAbs(@cos(@as(f32, 1000.0)), bf16.value(out[0]), 0.01);
    try std.testing.expectApproxEqAbs(@sin(@as(f32, 1000.0)), bf16.value(out[128]), 0.01);
}

test "rope: video3d, audio1d, videoCross1d, and connector1d shapes and padding" {
    const a = std.testing.allocator;
    var v3 = try video3dRope(a, 2, 2, 3, 24.0);
    defer v3.deinit(a);
    try std.testing.expectEqual(@as(usize, 32 * 12 * 64), v3.cos_bf16.len);
    for (0..12) |tok| {
        try std.testing.expectEqual(bf16_one, v3.cos_bf16[tok * 64 + 0]);
        try std.testing.expectEqual(bf16_one, v3.cos_bf16[tok * 64 + 1]);
        try std.testing.expectEqual(bf16_zero, v3.sin_bf16[tok * 64 + 0]);
        try std.testing.expectEqual(bf16_zero, v3.sin_bf16[tok * 64 + 1]);
    }

    var a1 = try audio1dRope(a, 10);
    defer a1.deinit(a);
    try std.testing.expectEqual(@as(usize, 32 * 10 * 32), a1.cos_bf16.len);

    var vc = try videoCross1dRope(a, 2, 2, 3, 24.0);
    defer vc.deinit(a);
    try std.testing.expectEqual(@as(usize, 32 * 12 * 32), vc.cos_bf16.len);
    try std.testing.expectEqual(vc.cos_bf16[0], vc.cos_bf16[32]);

    var c_vid = try connector1dRope(a, 16, cfg.dit.v_dim, cfg.dit.v_heads);
    defer c_vid.deinit(a);
    try std.testing.expectEqual(@as(usize, 32 * 16 * 64), c_vid.cos_bf16.len);

    var c_aud = try connector1dRope(a, 16, cfg.dit.a_dim, cfg.dit.a_heads);
    defer c_aud.deinit(a);
    try std.testing.expectEqual(@as(usize, 32 * 16 * 32), c_aud.cos_bf16.len);
}

test "rope: gemma4 sliding and proportional global tables and hann-sinc 3x filter" {
    const a = std.testing.allocator;
    var sliding = try gemma4Rope(a, 4, cfg.gemma4.sliding_dim, cfg.gemma4.sliding_theta, 1.0);
    defer sliding.deinit(a);
    try std.testing.expectEqual(@as(usize, 4 * 256), sliding.cos_bf16.len);
    for (0..256) |i| {
        try std.testing.expectEqual(bf16_one, sliding.cos_bf16[i]);
        try std.testing.expectEqual(bf16_zero, sliding.sin_bf16[i]);
    }

    var global = try gemma4Rope(a, 4, cfg.gemma4.global_dim, cfg.gemma4.global_theta, cfg.gemma4.global_partial_rotary);
    defer global.deinit(a);
    try std.testing.expectEqual(@as(usize, 4 * 512), global.cos_bf16.len);
    const pos3 = 3 * 512;
    for (64..256) |i| {
        try std.testing.expectEqual(bf16_one, global.cos_bf16[pos3 + i]);
        try std.testing.expectEqual(bf16_zero, global.sin_bf16[pos3 + i]);
        try std.testing.expectEqual(bf16_one, global.cos_bf16[pos3 + 256 + i]);
        try std.testing.expectEqual(bf16_zero, global.sin_bf16[pos3 + 256 + i]);
    }

    const filt = hannSinc3xFilter();
    try std.testing.expectApproxEqAbs(@as(f32, 0.33), filt[21], 1e-6);
    for (0..21) |i| {
        try std.testing.expectApproxEqAbs(filt[i], filt[42 - i], 1e-7);
    }
}

test "rope: invalid fps, theta, and overflowing connector head geometry are refused" {
    const a = std.testing.allocator;
    inline for (.{ @as(f32, 0.0), @as(f32, -24.0), std.math.nan(f32), std.math.inf(f32) }) |bad_fps| {
        try std.testing.expectError(error.InvalidFps, video3dRope(a, 1, 1, 1, bad_fps));
        try std.testing.expectError(error.InvalidFps, videoCross1dRope(a, 1, 1, 1, bad_fps));
    }
    try std.testing.expectError(error.InvalidRopeGeometry, connector1dRope(a, 4, 64, 0));
    try std.testing.expectError(error.InvalidRopeGeometry, connector1dRope(a, 4, 0, 4));
    try std.testing.expectError(error.InvalidRopeGeometry, connector1dRope(a, 4, 64, std.math.maxInt(usize)));
    inline for (.{ @as(f64, 0.0), @as(f64, -10000.0), std.math.nan(f64), std.math.inf(f64) }) |bad_theta| {
        try std.testing.expectError(error.InvalidRopeGeometry, gemma4Rope(a, 4, 64, bad_theta, 1.0));
    }
}
