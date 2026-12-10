//! Magenta RealTime 3 (mrt3_base) architecture geometry, conditioning vocabularies, CFG binning and DAD math.
const std = @import("std");

pub const sample_rate: u32 = 48000;
pub const frame_rate: u32 = 25;
pub const samples_per_frame: usize = sample_rate / frame_rate; // 1920 stereo samples = 40 ms
pub const stft_frame_length: usize = 960;
pub const stft_frame_step: usize = 480;
pub const stft_fft_length: usize = 960;
pub const stft_num_bins: usize = 480;
pub const stft_frames_per_token: usize = samples_per_frame / stft_frame_step; // 4

pub const num_reserved_tokens: usize = 6;
pub const codebook_size: usize = 1024;
pub const per_rvq_vocab_size: usize = codebook_size + num_reserved_tokens + 1; // 1031 with dropout token
pub const num_musiccoca_levels: usize = 12;
pub const num_input_rvq_levels: usize = 8;
pub const num_output_rvq_levels: usize = 12;
pub const num_quantizer_levels: usize = 64;
pub const quantizer_dim: usize = 256;

pub const sos_id: i32 = 0;
pub const forced_use_sample: i32 = -1;
pub const rope_theta: f32 = 10000.0;
pub const norm_eps: f32 = 1e-6;
pub const logit_softcap: f32 = 30.0;
pub const default_dad_rate: f32 = 0.999;
pub const default_dad_alpha: f32 = 0.9;

/// SpectroStream codebook indices of silent 48 kHz stereo audio (first 16 RVQ levels).
pub const silent_spectrostream_tokens = [16]i32{
    681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6, 610, 299, 1009, 348,
};

/// Target accompaniment role; raw token values match ROLE_NAMES in magenta_rt/config.py.
pub const Role = enum(i32) {
    masked = -1,
    bass = 0,
    drums = 1,
    other = 2,
    bass_drums = 3,
    bass_other = 4,
    drums_other = 5,
    bass_drums_other = 6,

    pub fn parse(text: []const u8) !Role {
        const table = .{
            .{ "masked", Role.masked },
            .{ "none", Role.masked },
            .{ "bass", Role.bass },
            .{ "drums", Role.drums },
            .{ "other", Role.other },
            .{ "bass+drums", Role.bass_drums },
            .{ "bass+other", Role.bass_other },
            .{ "drums+other", Role.drums_other },
            .{ "bass+drums+other", Role.bass_drums_other },
        };
        inline for (table) |e| if (std.mem.eql(u8, text, e[0])) return e[1];
        return error.UnknownRole;
    }

    /// Embedded token ID in the role channel (row 6 is the dropout/mask token, rows 7..13 are roles 0..6).
    pub fn channelToken(self: Role) i32 {
        return switch (self) {
            .masked => @intCast(num_reserved_tokens),
            else => @as(i32, @intCast(num_reserved_tokens + 1)) + @intFromEnum(self),
        };
    }
};

/// CFG scale discretization parameters for one guidance modality.
pub const CfgBin = struct {
    min_value: f32,
    step: f32,
    codebook: usize,

    pub fn maxBin(self: CfgBin) usize {
        return self.codebook - 1;
    }

    pub fn maxValue(self: CfgBin) f32 {
        return self.min_value + self.step * @as(f32, @floatFromInt(self.maxBin()));
    }

    /// Matches _discretize_cfg_token in magenta_rt/mlx/export.py (clamped, rounded, plus num_reserved_tokens).
    pub fn discretize(self: CfgBin, value: f32) i32 {
        const clamped = std.math.clamp(value, self.min_value, self.maxValue());
        const raw = @round((clamped - self.min_value) / self.step);
        const bin: i32 = @intFromFloat(std.math.clamp(raw, 0.0, @as(f32, @floatFromInt(self.maxBin()))));
        return bin + @as(i32, @intCast(num_reserved_tokens));
    }

    pub fn vocabSize(self: CfgBin) usize {
        return self.codebook + num_reserved_tokens;
    }
};

pub const cfg_musiccoca = CfgBin{ .min_value = -1.0, .step = 0.2, .codebook = 26 };
pub const cfg_audio = CfgBin{ .min_value = 0.0, .step = 0.1, .codebook = 21 };
pub const cfg_role = CfgBin{ .min_value = -1.0, .step = 0.2, .codebook = 26 };

/// Recommended A2A guidance defaults from google/magenta-realtime-3.
pub const CfgScales = struct {
    musiccoca: f32 = 1.4,
    audio: f32 = 0.6,
    role: f32 = 3.6,
};

/// Sampling settings for the 12-step depth decoder.
pub const Sampling = struct {
    temperature: f32 = 1.0,
    top_k: u32 = 30,
    seed: u64 = 0,
    dropout_alpha: f32 = default_dad_alpha,
};

/// Parameterized Depthformer geometry; `base` is google/magenta-realtime-3 (`mrt3_base`).
pub const Config = struct {
    encoder_layers: usize = 10,
    temporal_layers: usize = 10,
    depth_layers: usize = 6,
    model_dim: usize = 3072,
    ffn_dim: usize = 8192,
    num_heads: usize = 24,
    head_dim: usize = 128,
    depth_dim: usize = 1024,
    depth_ffn_dim: usize = 4096,
    depth_heads: usize = 8,
    depth_head_dim: usize = 128,
    window: usize = 50,
    mulan_dim: usize = 768,
    mulan_channels: usize = num_musiccoca_levels,
    mulan_vocab: usize = num_musiccoca_levels * per_rvq_vocab_size, // 12372
    regular_channels: usize = num_input_rvq_levels + 4, // 8 audio + 1 role + 3 CFG = 12
    regular_vocab: usize = 8448, // 8*1031 + 14 + 32 + 27 + 32 = 8353 padded to multiple of 128
    output_codebooks: usize = num_output_rvq_levels,
    codebook_size: usize = codebook_size,
    reserved_tokens: usize = num_reserved_tokens,
    dad_rate: f32 = default_dad_rate,
    dad_alpha: f32 = default_dad_alpha,
    softcap: f32 = logit_softcap,
    rope_theta: f32 = rope_theta,
    norm_eps: f32 = norm_eps,

    pub const base: Config = .{};

    pub fn decoderVocab(self: Config) usize {
        return self.output_codebooks * self.codebook_size + self.reserved_tokens;
    }

    pub fn embedScale(self: Config) f32 {
        return @sqrt(@as(f32, @floatFromInt(self.model_dim)));
    }

    pub fn validate(self: Config) !void {
        if (self.model_dim == 0 or self.model_dim != self.num_heads * self.head_dim) return error.InvalidConfig;
        if (self.depth_dim == 0 or self.depth_dim != self.depth_heads * self.depth_head_dim) return error.InvalidConfig;
        if (self.head_dim % 2 != 0 or self.depth_head_dim % 2 != 0) return error.InvalidConfig;
        if (self.window == 0 or self.output_codebooks == 0 or self.codebook_size == 0) return error.InvalidConfig;
        if (self.mulan_channels == 0 or self.regular_channels < 4) return error.InvalidConfig;
    }
};

/// Cumulative channel offsets inside `regular_embedder/embedding` for mrt3_base (12 channels, 8353 active rows).
pub const regular_channel_sizes = [12]usize{
    per_rvq_vocab_size, per_rvq_vocab_size, per_rvq_vocab_size, per_rvq_vocab_size,
    per_rvq_vocab_size, per_rvq_vocab_size, per_rvq_vocab_size, per_rvq_vocab_size,
    7 + num_reserved_tokens + 1, // role: 14
    cfg_musiccoca.vocabSize(), // 32
    cfg_audio.vocabSize(), // 27
    cfg_role.vocabSize(), // 32
};

pub fn regularChannelOffsets() [12]u32 {
    var out: [12]u32 = undefined;
    var acc: u32 = 0;
    for (regular_channel_sizes, 0..) |sz, i| {
        out[i] = acc;
        acc += @intCast(sz);
    }
    return out;
}

/// Convert raw per-frame conditioning (12 style, 8 input audio, role, 3 CFG floats) into table-indexed IDs.
pub fn encodeFrameTokens(
    style_tokens: ?[12]i32,
    input_audio_tokens: ?[8]i32,
    role: Role,
    cfg: CfgScales,
    style_rvq_levels: usize,
) struct { mulan: [12]u32, regular: [12]u32 } {
    var mulan: [12]u32 = undefined;
    const active_style = @min(style_rvq_levels, num_musiccoca_levels);
    for (0..12) |i| {
        const base_off: u32 = @intCast(i * per_rvq_vocab_size);
        const tok: u32 = if (style_tokens) |st|
            if (i < active_style and st[i] >= 0 and st[i] < codebook_size)
                @intCast(@as(i32, @intCast(num_reserved_tokens + 1)) + st[i])
            else
                @intCast(num_reserved_tokens)
        else
            @intCast(num_reserved_tokens);
        mulan[i] = base_off + tok;
    }
    const offs = regularChannelOffsets();
    var regular: [12]u32 = undefined;
    for (0..8) |i| {
        const tok: u32 = if (input_audio_tokens) |au|
            if (au[i] >= 0 and au[i] < codebook_size)
                @intCast(@as(i32, @intCast(num_reserved_tokens + 1)) + au[i])
            else
                @intCast(num_reserved_tokens)
        else
            @intCast(num_reserved_tokens);
        regular[i] = offs[i] + tok;
    }
    regular[8] = offs[8] + @as(u32, @intCast(role.channelToken()));
    regular[9] = offs[9] + @as(u32, @intCast(cfg_musiccoca.discretize(cfg.musiccoca)));
    regular[10] = offs[10] + @as(u32, @intCast(cfg_audio.discretize(cfg.audio)));
    regular[11] = offs[11] + @as(u32, @intCast(cfg_role.discretize(cfg.role)));
    return .{ .mulan = mulan, .regular = regular };
}

/// Convert raw codebook indices [0..1023] for output frame into decoder_embedding IDs [6..12293].
pub fn outputCodesToDecoderIds(codes: [12]u32) [12]u32 {
    var ids: [12]u32 = undefined;
    for (0..12) |r| ids[r] = @as(u32, @intCast(num_reserved_tokens + r * codebook_size)) + codes[r];
    return ids;
}

/// Inference-time DistanceAwareDropout keep probability at query-key distance `d` (0 = newest key).
pub fn distanceAwareKeepProb(rate: f64, alpha: f64, distance: usize) f64 {
    if (rate == 0.0) return 1.0;
    const drop = rate - std.math.pow(f64, alpha, @as(f64, @floatFromInt(distance)));
    return 1.0 - @max(0.0, drop);
}

test "mrt3_base config geometry, offsets, CFG binning and DAD keep_prob" {
    const t = std.testing;
    try Config.base.validate();
    try t.expectEqual(@as(usize, 12294), Config.base.decoderVocab());
    try t.expectEqual(@as(usize, 12372), Config.base.mulan_vocab);
    const offs = regularChannelOffsets();
    const total = offs[11] + regular_channel_sizes[11];
    try t.expectEqual(@as(u32, 8353), total);
    try t.expectEqual(@as(usize, 8448), std.mem.alignForward(usize, total, 128));
    try t.expectEqual(@as(i32, 6 + 12), cfg_musiccoca.discretize(1.4));
    try t.expectEqual(@as(i32, 6 + 6), cfg_audio.discretize(0.6));
    try t.expectEqual(@as(i32, 6 + 23), cfg_role.discretize(3.6));
    try t.expectEqual(@as(i32, 6), cfg_musiccoca.discretize(-5.0));
    try t.expectEqual(@as(i32, 6 + 25), cfg_musiccoca.discretize(9.0));
    try t.expectEqual(Role.bass_drums, try Role.parse("bass+drums"));
    try t.expectEqual(@as(i32, 6), Role.masked.channelToken());
    try t.expectEqual(@as(i32, 7), Role.bass.channelToken());
    try t.expectApproxEqAbs(@as(f64, 1.0), distanceAwareKeepProb(0.999, 0.9, 0), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.901), distanceAwareKeepProb(0.999, 0.9, 1), 1e-12);
    try t.expectApproxEqAbs(@as(f64, 0.001 + std.math.pow(f64, 0.9, 49.0)), distanceAwareKeepProb(0.999, 0.9, 49), 1e-12);
}
