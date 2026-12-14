//! Classifier-free guidance: the standard combiner, Wan2.2's two-expert boundary and Lin et al.'s rescale.
const std = @import("std");

pub const Error = error{
    LengthMismatch,
    NonFiniteScale,
    NonFiniteInput,
    NonFiniteOutput,
    InvalidGuidance,
    InvalidRescale,
};

/// uncond + scale * (cond - uncond) in FP32.
pub fn apply(cond: []const f32, uncond: []const f32, scale: f32, out: []f32) Error!void {
    if (cond.len != uncond.len or cond.len != out.len) return error.LengthMismatch;
    if (!std.math.isFinite(scale)) return error.NonFiniteScale;
    if (!finite(cond) or !finite(uncond)) return error.NonFiniteInput;
    // Scale 1 and 0 take the copy path: uncond + (cond - uncond) rounds differently from cond.
    if (scale == 1.0) {
        if (out.ptr != cond.ptr) @memcpy(out, cond);
        return;
    }
    if (scale == 0.0) {
        if (out.ptr != uncond.ptr) @memcpy(out, uncond);
        return;
    }
    for (out, cond, uncond) |*o, c, u| {
        o.* = u + scale * (c - u);
        if (!std.math.isFinite(o.*)) return error.NonFiniteOutput;
    }
}

/// The same combiner with `cond` as the output buffer.
pub fn applyInPlace(cond: []f32, uncond: []const f32, scale: f32) Error!void {
    if (cond.len != uncond.len) return error.LengthMismatch;
    if (!std.math.isFinite(scale)) return error.NonFiniteScale;
    if (!finite(cond) or !finite(uncond)) return error.NonFiniteInput;
    if (scale == 1.0) return;
    if (scale == 0.0) {
        if (cond.ptr != uncond.ptr) @memcpy(cond, uncond);
        return;
    }
    for (cond, uncond) |*c, u| {
        c.* = u + scale * (c.* - u);
        if (!std.math.isFinite(c.*)) return error.NonFiniteOutput;
    }
}

pub const ExpertStage = enum { high_noise, low_noise };

/// Wan2.2-T2V's two DiT experts: one guidance scale above the boundary and another below it.
pub const DualExpertConfig = struct {
    guidance_scale: f32 = 1.0,
    guidance_scale_2: f32 = 1.0,
    boundary_timestep: f32 = 0,
};

pub const Decision = struct { scale: f32, stage: ExpertStage };

/// The boundary a `boundary_ratio` sets on a training schedule, as Wan2.2's pipeline computes it.
pub fn boundaryFromRatio(ratio: f32, num_train_timesteps: u32) Error!f32 {
    if (!std.math.isFinite(ratio) or ratio < 0 or ratio > 1) return error.InvalidGuidance;
    return ratio * @as(f32, @floatFromInt(num_train_timesteps));
}

/// The active scale and expert at `timestep`: at and above the boundary the high-noise expert runs.
pub fn guidanceScaleFor(config: DualExpertConfig, timestep: f32) Error!Decision {
    if (!std.math.isFinite(timestep)) return error.NonFiniteInput;
    if (!std.math.isFinite(config.guidance_scale) or !std.math.isFinite(config.guidance_scale_2)) return error.NonFiniteScale;
    if (!std.math.isFinite(config.boundary_timestep)) return error.InvalidGuidance;
    return if (timestep >= config.boundary_timestep)
        .{ .scale = config.guidance_scale, .stage = .high_noise }
    else
        .{ .scale = config.guidance_scale_2, .stage = .low_noise };
}

/// Combine one timestep's outputs with the scale its expert selects.
pub fn applyDualExpert(cond: []const f32, uncond: []const f32, config: DualExpertConfig, timestep: f32, out: []f32) Error!void {
    const decision = try guidanceScaleFor(config, timestep);
    try apply(cond, uncond, decision.scale, out);
}

/// Lin et al.'s CFG rescale with torch.std's FP32 sample deviation and a zero-variance guard.
pub fn applyRescaled(cond: []const f32, uncond: []const f32, scale: f32, phi: f32, out: []f32) Error!void {
    if (cond.len != uncond.len or cond.len != out.len) return error.LengthMismatch;
    if (!std.math.isFinite(phi) or phi < 0 or phi > 1) return error.InvalidRescale;
    if (!std.math.isFinite(scale)) return error.NonFiniteScale;
    if (!finite(cond) or !finite(uncond)) return error.NonFiniteInput;
    const cond_std = stdDev(cond);
    try apply(cond, uncond, scale, out);
    const cfg_std = stdDev(out);
    if (cfg_std == 0 or !std.math.isFinite(cfg_std)) return;
    const factor = cond_std / cfg_std;
    if (!std.math.isFinite(factor)) return;
    for (out) |*v| {
        v.* = phi * (v.* * factor) + (1.0 - phi) * v.*;
        if (!std.math.isFinite(v.*)) return error.NonFiniteOutput;
    }
}

fn stdDev(values: []const f32) f32 {
    if (values.len < 2) return 0;
    var sum: f32 = 0;
    for (values) |v| sum += v;
    const mean = sum / @as(f32, @floatFromInt(values.len));
    var squares: f32 = 0;
    for (values) |v| {
        const delta = v - mean;
        squares += delta * delta;
    }
    return @sqrt(squares / @as(f32, @floatFromInt(values.len - 1)));
}

fn finite(values: []const f32) bool {
    for (values) |v| if (!std.math.isFinite(v)) return false;
    return true;
}
