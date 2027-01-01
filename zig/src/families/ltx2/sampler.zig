//! LTX-2.5 rectified-flow ancestral Euler sampler, latent noising, and Gemma 4 prompt padding.
const std = @import("std");
const bf16 = @import("core").bf16_round;
const noise_mod = @import("core").diffusion.noise;
const cfg = @import("config.zig");

pub const Twister = noise_mod.Twister;

/// Converts BF16 noisy latent and predicted velocity into FP32 denoised `x0 = x - v * sigma`.
pub fn toDenoisedX0(latent_bf16: []const u16, vel_bf16: []const u16, sigma: f32, out_f32: []f32) void {
    std.debug.assert(latent_bf16.len == vel_bf16.len and latent_bf16.len == out_f32.len);
    for (latent_bf16, vel_bf16, out_f32) |x_h, v_h, *dst| {
        dst.* = bf16.value(x_h) - bf16.value(v_h) * sigma;
    }
}

/// Rectified-flow ancestral Euler step (`eta = 1.0`, `s_noise = 1.0`) matching LTX-2.5 exactly.
pub fn ancestralStep(
    x_f32: []const f32,
    x0_f32: []const f32,
    sigma: f32,
    sigma_next: f32,
    noise_f32: []const f32,
    out_f32: []f32,
) void {
    ancestralStepWith(x_f32, x0_f32, sigma, sigma_next, noise_f32, 1.0, 1.0, out_f32);
}

/// Parameterized rectified-flow ancestral Euler step (`eta` in [0, 1], `s_noise >= 0`).
pub fn ancestralStepWith(
    x_f32: []const f32,
    x0_f32: []const f32,
    sigma: f32,
    sigma_next: f32,
    noise_f32: []const f32,
    eta: f32,
    s_noise: f32,
    out_f32: []f32,
) void {
    std.debug.assert(x_f32.len == x0_f32.len and x_f32.len == out_f32.len);
    if (sigma_next == 0.0) {
        @memcpy(out_f32, x0_f32);
        return;
    }
    std.debug.assert(sigma > 0.0);
    if (eta > 0.0) std.debug.assert(noise_f32.len == x_f32.len);

    const downstep_ratio: f32 = 1.0 + (sigma_next / sigma - 1.0) * eta;
    const sigma_down: f32 = sigma_next * downstep_ratio;
    const sigma_down_ratio: f32 = sigma_down / sigma;
    const one_minus_ratio: f32 = 1.0 - sigma_down_ratio;

    const alpha_next: f32 = 1.0 - sigma_next;
    const alpha_down: f32 = 1.0 - sigma_down;
    const alpha_ratio: f32 = alpha_next / alpha_down;
    const var_term: f32 = @max(
        0.0,
        sigma_next * sigma_next - (sigma_down * sigma_down) * (alpha_next * alpha_next) / (alpha_down * alpha_down),
    );
    const renoise_coeff: f32 = @sqrt(var_term) * s_noise;

    if (eta > 0.0) {
        for (x_f32, x0_f32, noise_f32, out_f32) |x, x0, n, *dst| {
            const x_det = sigma_down_ratio * x + one_minus_ratio * x0;
            dst.* = alpha_ratio * x_det + n * renoise_coeff;
        }
    } else {
        for (x_f32, x0_f32, out_f32) |x, x0, *dst| {
            dst.* = sigma_down_ratio * x + one_minus_ratio * x0;
        }
    }
}

/// Linearly interpolates latent toward noise `(1 - sigma0) * latent + sigma0 * noise` as BF16.
pub fn renoiseLerp(latent_f32: []const f32, noise_f32: []const f32, sigma0: f32, out_bf16: []u16) void {
    std.debug.assert(latent_f32.len == noise_f32.len and latent_f32.len == out_bf16.len);
    const one_minus: f32 = 1.0 - sigma0;
    for (latent_f32, noise_f32, out_bf16) |x, n, *dst| {
        dst.* = bf16.bits(one_minus * x + sigma0 * n);
    }
}

/// Fills `dst` with seeded N(0, 1) draws using TensorFold's PyTorch-compatible MT19937 Twister.
pub fn fillNormal(seed: u64, dst: []f32) void {
    var twister = Twister.init(seed);
    fillNormalWith(&twister, dst);
}

/// Fills `dst` with N(0, 1) draws from an existing `Twister` state.
pub fn fillNormalWith(twister: *Twister, dst: []f32) void {
    if (dst.len == 0) return;
    if (dst.len >= 16) {
        noise_mod.draw(twister, dst);
        return;
    }
    var tmp: [16]f32 = undefined;
    noise_mod.draw(twister, &tmp);
    @memcpy(dst, tmp[0..dst.len]);
}

/// Maximum raw prompt tokens accepted without truncation when BOS (2) must be prepended.
pub const max_raw_prompt_tokens: usize = cfg.gemma4.max_tokens - 1;

/// Left-padded 1024-token Gemma 4 prompt buffer with attention mask and valid token count.
pub const PromptTokens = struct {
    ids: [cfg.gemma4.max_tokens]u32,
    mask: [cfg.gemma4.max_tokens]u8,
    valid_count: usize,
};

/// Prompt token slots `formatPromptTokens` needs (adds 1 when BOS is not already at index 0).
pub fn promptTokenCount(raw_tokens: []const u32) usize {
    const has_bos = raw_tokens.len > 0 and raw_tokens[0] == cfg.gemma4.bos_id;
    return if (has_bos) raw_tokens.len else raw_tokens.len + 1;
}

/// Formats `raw_tokens` with BOS + left-padding and refuses any prompt that would truncate.
pub fn formatPromptTokensExact(raw_tokens: []const u32) error{PromptTooLong}!PromptTokens {
    if (promptTokenCount(raw_tokens) > cfg.gemma4.max_tokens) return error.PromptTooLong;
    return formatPromptTokens(raw_tokens);
}

/// Prepends BOS (2) if missing, truncates to 1024, and left-pads with PAD (0) to 1024 tokens.
pub fn formatPromptTokens(raw_tokens: []const u32) PromptTokens {
    const max_len = cfg.gemma4.max_tokens;
    var out: PromptTokens = .{
        .ids = @splat(cfg.gemma4.pad_id),
        .mask = @splat(0),
        .valid_count = 0,
    };

    const has_bos = raw_tokens.len > 0 and raw_tokens[0] == cfg.gemma4.bos_id;
    const needed = if (has_bos) raw_tokens.len else raw_tokens.len + 1;
    const valid = @min(needed, max_len);
    const pad = max_len - valid;

    if (has_bos) {
        @memcpy(out.ids[pad..][0..valid], raw_tokens[0..valid]);
    } else {
        out.ids[pad] = cfg.gemma4.bos_id;
        if (valid > 1) {
            @memcpy(out.ids[pad + 1 ..][0 .. valid - 1], raw_tokens[0 .. valid - 1]);
        }
    }
    @memset(out.mask[pad..][0..valid], 1);
    out.valid_count = valid;
    return out;
}

test "sampler: toDenoisedX0, ancestralStep, and renoiseLerp" {
    const lat = [_]u16{ bf16.bits(1.5), bf16.bits(-0.5), bf16.bits(0.25), bf16.bits(2.0) };
    const vel = [_]u16{ bf16.bits(0.5), bf16.bits(1.0), bf16.bits(-0.5), bf16.bits(0.25) };
    var x0: [4]f32 = undefined;
    toDenoisedX0(&lat, &vel, 0.5, &x0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), x0[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), x0[1], 1e-6);

    const x = [_]f32{ 1.5, -0.5, 0.25, 2.0 };
    const n = [_]f32{ 0.1, -0.2, 0.3, -0.4 };
    var out: [4]f32 = undefined;
    ancestralStep(&x, &x0, 0.909375, 0.0, &n, &out);
    try std.testing.expectEqualSlices(f32, &x0, &out);

    ancestralStep(&x, &x0, 1.0, 0.909375, &n, &out);
    for (out) |v| try std.testing.expect(std.math.isFinite(v));

    var renoised: [4]u16 = undefined;
    renoiseLerp(&x0, &n, 0.909375, &renoised);
    const expected0 = (1.0 - @as(f32, 0.909375)) * x0[0] + @as(f32, 0.909375) * n[0];
    try std.testing.expectEqual(bf16.bits(expected0), renoised[0]);
}

test "sampler: fillNormal deterministic for both small and large buffers" {
    var a1: [32]f32 = undefined;
    var a2: [32]f32 = undefined;
    fillNormal(42, &a1);
    fillNormal(42, &a2);
    try std.testing.expectEqualSlices(f32, &a1, &a2);

    var small: [5]f32 = undefined;
    fillNormal(42, &small);
    for (small) |v| try std.testing.expect(std.math.isFinite(v));
}

test "sampler: formatPromptTokens prepends BOS, truncates, and left-pads to 1024" {
    const empty = formatPromptTokens(&.{});
    try std.testing.expectEqual(@as(usize, 1), empty.valid_count);
    try std.testing.expectEqual(@as(u32, 0), empty.ids[0]);
    try std.testing.expectEqual(@as(u8, 0), empty.mask[1022]);
    try std.testing.expectEqual(@as(u32, 2), empty.ids[1023]);
    try std.testing.expectEqual(@as(u8, 1), empty.mask[1023]);

    const no_bos = formatPromptTokens(&.{ 10, 20, 30 });
    try std.testing.expectEqual(@as(usize, 4), no_bos.valid_count);
    try std.testing.expectEqualSlices(u32, &.{ 2, 10, 20, 30 }, no_bos.ids[1020..1024]);
    try std.testing.expectEqual(@as(u8, 0), no_bos.mask[1019]);
    try std.testing.expectEqualSlices(u8, &.{ 1, 1, 1, 1 }, no_bos.mask[1020..1024]);

    const with_bos = formatPromptTokens(&.{ 2, 10, 20 });
    try std.testing.expectEqual(@as(usize, 3), with_bos.valid_count);
    try std.testing.expectEqualSlices(u32, &.{ 2, 10, 20 }, with_bos.ids[1021..1024]);

    var long_raw: [1100]u32 = undefined;
    for (0..long_raw.len) |i| long_raw[i] = @intCast(i + 10);
    const trunc = formatPromptTokens(&long_raw);
    try std.testing.expectEqual(@as(usize, 1024), trunc.valid_count);
    try std.testing.expectEqual(@as(u32, 2), trunc.ids[0]);
    try std.testing.expectEqual(@as(u32, 10), trunc.ids[1]);
    try std.testing.expectEqual(@as(u32, 1032), trunc.ids[1023]);
    try std.testing.expectEqual(@as(u8, 1), trunc.mask[0]);

    // Exact formatter enforces BOS budget so a 1024-token raw prompt never drops its final token.
    const exact_1023 = try formatPromptTokensExact(long_raw[0..1023]);
    try std.testing.expectEqual(@as(usize, 1024), exact_1023.valid_count);
    try std.testing.expectEqual(@as(u32, 2), exact_1023.ids[0]);
    try std.testing.expectEqual(long_raw[1022], exact_1023.ids[1023]);
    try std.testing.expectError(error.PromptTooLong, formatPromptTokensExact(long_raw[0..1024]));

    var bos_1024: [1024]u32 = undefined;
    bos_1024[0] = cfg.gemma4.bos_id;
    for (1..1024) |i| bos_1024[i] = @intCast(i + 100);
    const exact_bos = try formatPromptTokensExact(&bos_1024);
    try std.testing.expectEqual(@as(usize, 1024), exact_bos.valid_count);
    try std.testing.expectEqual(bos_1024[1023], exact_bos.ids[1023]);
}
