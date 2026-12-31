//! LTX-2.5 model constants, distilled schedules, and latent geometry validation.
const std = @import("std");

pub const gemma4 = struct {
    pub const vocab: usize = 262144;
    pub const hidden: usize = 3840;
    pub const layers: usize = 48;
    pub const intermediate: usize = 15360;
    pub const heads: usize = 16;
    pub const sliding_kv_heads: usize = 8;
    pub const global_kv_heads: usize = 1;
    pub const sliding_dim: usize = 256;
    pub const global_dim: usize = 512;
    pub const sliding_window: usize = 1024;
    pub const eps: f32 = 1e-6;
    pub const sliding_theta: f64 = 10000.0;
    pub const global_theta: f64 = 1000000.0;
    pub const global_partial_rotary: f64 = 0.25;
    pub const max_tokens: usize = 1024;
    pub const bos_id: u32 = 2;
    pub const pad_id: u32 = 0;
    pub const eos_id: u32 = 1;

    /// Returns true for full-attention layers (every 6th layer starting at index 5).
    pub fn isGlobal(layer: usize) bool {
        return layer % 6 == 5;
    }
};

pub const dit = struct {
    pub const layers: usize = 48;
    pub const v_dim: usize = 4096;
    pub const v_heads: usize = 32;
    pub const v_head_dim: usize = 128;
    pub const v_in_ch: usize = 128;
    pub const v_out_ch: usize = 128;
    pub const a_dim: usize = 2048;
    pub const a_heads: usize = 32;
    pub const a_head_dim: usize = 64;
    pub const a_in_ch: usize = 128;
    pub const a_out_ch: usize = 128;
    pub const a_z_ch: usize = 8;
    pub const a_mel_bins_lat: usize = 16;
    pub const caption_channels: usize = 3840;
    pub const connector_layers: usize = 8;
    pub const connector_registers: usize = 128;
    pub const connector_max_pos: usize = 4096;
    pub const timestep_scale: f32 = 1000.0;
    pub const av_ca_timestep_scale: f32 = 1000.0;
    pub const eps: f32 = 1e-6;
    pub const rope_theta: f64 = 10000.0;
    pub const v_max_pos = [_]usize{ 20, 2048, 2048 };
    pub const a_max_pos = [_]usize{20};
};

pub const video_vae = struct {
    pub const patch_size: usize = 4;
    pub const latent_channels: usize = 128;
    pub const out_channels: usize = 3;
    pub const scale_t: usize = 8;
    pub const scale_h: usize = 32;
    pub const scale_w: usize = 32;
    pub const conv_eps: f32 = 1e-8;
    pub const diff_head_dim: usize = 64;
    pub const diff_stage_channels = [_]usize{ 2048, 1024, 512, 512, 256 };
    pub const diff_stage_depths = [_]usize{ 4, 6, 4, 2, 8 };
    pub const diff_stage_kernels = [_][3]usize{
        .{ 3, 7, 7 },
        .{ 3, 7, 7 },
        .{ 3, 5, 5 },
        .{ 3, 5, 5 },
        .{ 11, 11, 11 },
    };
};

pub const audio_vae = struct {
    pub const sample_rate_in: u32 = 16000;
    pub const sample_rate_out: u32 = 48000;
    pub const hop_length: usize = 160;
    pub const mel_bins: usize = 64;
    pub const a_lat_fps: f64 = 25.0;
    pub const downsample_factor: usize = 4;
    pub const z_channels: usize = 8;
    pub const lat_mel_bins: usize = 16;
    pub const vae_eps: f32 = 1e-6;
    pub const bwe_hop: usize = 80;
    pub const bwe_n_fft: usize = 512;
    pub const bwe_ratio: usize = 3;
};

pub const distilled_stage1_sigmas = [_]f32{
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
};

pub const distilled_stage2_sigmas = [_]f32{
    0.909375, 0.725, 0.421875, 0.0,
};

pub const ShapeError = error{
    InvalidDimensions,
    InvalidFrameCount,
    InvalidFps,
    ShapeOverflow,
};

/// Validated video and audio latent geometry for single-stage or two-stage generation.
pub const Shape = struct {
    width: usize,
    height: usize,
    frames: usize,
    fps: f32,
    two_stage: bool,
    f_lat: usize,
    h1_lat: usize,
    w1_lat: usize,
    h2_lat: usize,
    w2_lat: usize,
    t_audio: usize,
    v_tokens: usize,
    v_tokens_stage1: usize,
    a_tokens: usize,

    /// Validates pixel dimensions, frame count (8k + 1), and fps, then derives latent grids.
    pub fn init(width: usize, height: usize, frames: usize, fps: f32, two_stage: bool) ShapeError!Shape {
        if (frames < 1 or (frames - 1) % video_vae.scale_t != 0) return error.InvalidFrameCount;
        const align_px: usize = if (two_stage) video_vae.scale_h * 2 else video_vae.scale_h;
        if (width == 0 or height == 0 or width % align_px != 0 or height % align_px != 0) {
            return error.InvalidDimensions;
        }
        if (!std.math.isFinite(fps) or fps <= 0.0) return error.InvalidFps;

        const f_lat = (frames - 1) / video_vae.scale_t + 1;
        const h2_lat = height / video_vae.scale_h;
        const w2_lat = width / video_vae.scale_w;
        const h1_lat = if (two_stage) height / (video_vae.scale_h * 2) else h2_lat;
        const w1_lat = if (two_stage) width / (video_vae.scale_w * 2) else w2_lat;

        const hw2 = std.math.mul(usize, h2_lat, w2_lat) catch return error.ShapeOverflow;
        const v_tokens = std.math.mul(usize, f_lat, hw2) catch return error.ShapeOverflow;
        const hw1 = std.math.mul(usize, h1_lat, w1_lat) catch return error.ShapeOverflow;
        const v_tokens_stage1 = std.math.mul(usize, f_lat, hw1) catch return error.ShapeOverflow;

        const audio_f = @round((@as(f64, @floatFromInt(frames)) / @as(f64, fps)) * audio_vae.a_lat_fps);
        if (!std.math.isFinite(audio_f) or audio_f < 0.0 or audio_f > @as(f64, @floatFromInt(std.math.maxInt(u32)))) {
            return error.ShapeOverflow;
        }
        const t_audio: usize = @intFromFloat(audio_f);

        return .{
            .width = width,
            .height = height,
            .frames = frames,
            .fps = fps,
            .two_stage = two_stage,
            .f_lat = f_lat,
            .h1_lat = h1_lat,
            .w1_lat = w1_lat,
            .h2_lat = h2_lat,
            .w2_lat = w2_lat,
            .t_audio = t_audio,
            .v_tokens = v_tokens,
            .v_tokens_stage1 = v_tokens_stage1,
            .a_tokens = t_audio,
        };
    }
};

test "config: gemma4 global layer cadence and constants" {
    var globals: usize = 0;
    for (0..gemma4.layers) |i| {
        const expected = (i == 5 or i == 11 or i == 17 or i == 23 or i == 29 or i == 35 or i == 41 or i == 47);
        try std.testing.expectEqual(expected, gemma4.isGlobal(i));
        if (gemma4.isGlobal(i)) globals += 1;
    }
    try std.testing.expectEqual(@as(usize, 8), globals);
    try std.testing.expectEqual(@as(usize, 4096), dit.v_heads * dit.v_head_dim);
    try std.testing.expectEqual(@as(usize, 2048), dit.a_heads * dit.a_head_dim);
    try std.testing.expectEqual(@as(usize, 128), dit.a_z_ch * dit.a_mel_bins_lat);
    try std.testing.expectEqual(@as(usize, 9), distilled_stage1_sigmas.len);
    try std.testing.expectEqual(@as(usize, 4), distilled_stage2_sigmas.len);
}

test "config: Shape.init computes two-stage and one-stage latent grids" {
    const s2 = try Shape.init(768, 512, 121, 24.0, true);
    try std.testing.expectEqual(@as(usize, 16), s2.f_lat);
    try std.testing.expectEqual(@as(usize, 8), s2.h1_lat);
    try std.testing.expectEqual(@as(usize, 12), s2.w1_lat);
    try std.testing.expectEqual(@as(usize, 16), s2.h2_lat);
    try std.testing.expectEqual(@as(usize, 24), s2.w2_lat);
    try std.testing.expectEqual(@as(usize, 126), s2.t_audio);
    try std.testing.expectEqual(@as(usize, 16 * 8 * 12), s2.v_tokens_stage1);
    try std.testing.expectEqual(@as(usize, 16 * 16 * 24), s2.v_tokens);
    try std.testing.expectEqual(@as(usize, 126), s2.a_tokens);

    const s1 = try Shape.init(96, 96, 9, 25.0, false);
    try std.testing.expectEqual(@as(usize, 2), s1.f_lat);
    try std.testing.expectEqual(@as(usize, 3), s1.h1_lat);
    try std.testing.expectEqual(@as(usize, 3), s1.w1_lat);
    try std.testing.expectEqual(@as(usize, 3), s1.h2_lat);
    try std.testing.expectEqual(@as(usize, 3), s1.w2_lat);
    try std.testing.expectEqual(@as(usize, 9), s1.t_audio);
    try std.testing.expectEqual(@as(usize, 18), s1.v_tokens);
}

test "config: Shape.init refuses malformed geometry and fps" {
    try std.testing.expectError(error.InvalidFrameCount, Shape.init(512, 512, 0, 24.0, true));
    try std.testing.expectError(error.InvalidFrameCount, Shape.init(512, 512, 10, 24.0, true));
    try std.testing.expectError(error.InvalidDimensions, Shape.init(0, 512, 9, 24.0, true));
    try std.testing.expectError(error.InvalidDimensions, Shape.init(96, 512, 9, 24.0, true));
    try std.testing.expectError(error.InvalidDimensions, Shape.init(512, 96, 9, 24.0, true));
    try std.testing.expectError(error.InvalidDimensions, Shape.init(80, 64, 9, 24.0, false));
    try std.testing.expectError(error.InvalidFps, Shape.init(512, 512, 9, 0.0, true));
    try std.testing.expectError(error.InvalidFps, Shape.init(512, 512, 9, -24.0, true));
    try std.testing.expectError(error.InvalidFps, Shape.init(512, 512, 9, std.math.nan(f32), true));
}
