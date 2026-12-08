//! Standard CFG, Wan2.2's dual-expert boundary and Lin et al.'s rescale in FP32.
const std = @import("std");
const cfg = @import("cfg.zig");

test "scales 0 and 1 take the exact copy paths and 5 / 7.5 follow the CFG line" {
    const cond = [_]f32{ 1, 2 };
    const uncond = [_]f32{ 0, 1 };
    var out: [2]f32 = undefined;
    try cfg.apply(&cond, &uncond, 0, &out);
    try std.testing.expectEqualSlices(f32, &uncond, &out);
    try cfg.apply(&cond, &uncond, 1, &out);
    try std.testing.expectEqualSlices(f32, &cond, &out);
    try cfg.apply(&cond, &uncond, 5, &out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 5, 6 }, &out);
    try cfg.apply(&cond, &uncond, 0.5, &out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 0.5, 1.5 }, &out);
    try cfg.apply(&cond, &uncond, 7.5, &out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 7.5, 8.5 }, &out);
}

test "the exact scales do not round through uncond + (cond - uncond)" {
    // uncond + (cond - uncond) rounds to 0.30000001 for these values; scale 1 must return cond's bits.
    const cond = [_]f32{ 0.3, 0.7, -0.1 };
    const uncond = [_]f32{ 0.1, -0.7, 0.9 };
    var out: [3]f32 = undefined;
    try cfg.apply(&cond, &uncond, 1, &out);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&cond), std.mem.sliceAsBytes(&out));
    try cfg.apply(&cond, &uncond, 0, &out);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&uncond), std.mem.sliceAsBytes(&out));
}

test "in-place and out-of-place combine bit for bit" {
    const cond = [_]f32{ 0.3, 0.7, -0.1, 1.25 };
    const uncond = [_]f32{ 0.1, -0.7, 0.9, -0.5 };
    var out: [4]f32 = undefined;
    var in_place: [4]f32 = cond;
    try cfg.apply(&cond, &uncond, 3.25, &out);
    try cfg.applyInPlace(&in_place, &uncond, 3.25);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&out), std.mem.sliceAsBytes(&in_place));
}

test "an aliased output matches the separate output at every scale" {
    const cond = [_]f32{ 0.3, 0.7, -0.1, 1.25 };
    const uncond = [_]f32{ 0.1, -0.7, 0.9, -0.5 };
    inline for (.{ 0.0, 1.0, 5.0 }) |scale| {
        var want: [4]f32 = undefined;
        try cfg.apply(&cond, &uncond, scale, &want);
        var on_cond: [4]f32 = cond;
        try cfg.apply(&on_cond, &uncond, scale, &on_cond);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&on_cond));
        var on_uncond: [4]f32 = uncond;
        try cfg.apply(&cond, &on_uncond, scale, &on_uncond);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), std.mem.sliceAsBytes(&on_uncond));
    }
    var same: [4]f32 = cond;
    try cfg.applyInPlace(&same, &same, 0.0);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&cond), std.mem.sliceAsBytes(&same));
}

test "the rescale is bit-identical when its output aliases cond" {
    const cond = [_]f32{ 1, 2, 3 };
    const uncond = [_]f32{ 0, 0, 0 };
    var separate: [3]f32 = undefined;
    try cfg.applyRescaled(&cond, &uncond, 2.0, 0.5, &separate);
    var aliased: [3]f32 = cond;
    try cfg.applyRescaled(&aliased, &uncond, 2.0, 0.5, &aliased);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&separate), std.mem.sliceAsBytes(&aliased));
}

test "the dual-expert boundary switches the scale at the boundary" {
    const config: cfg.DualExpertConfig = .{ .guidance_scale = 5.0, .guidance_scale_2 = 3.0, .boundary_timestep = 500 };
    const above = try cfg.guidanceScaleFor(config, 1000);
    try std.testing.expectEqual(cfg.ExpertStage.high_noise, above.stage);
    try std.testing.expectEqual(@as(f32, 5.0), above.scale);
    const at = try cfg.guidanceScaleFor(config, 500);
    try std.testing.expectEqual(cfg.ExpertStage.high_noise, at.stage);
    try std.testing.expectEqual(@as(f32, 5.0), at.scale);
    const below = try cfg.guidanceScaleFor(config, 499.5);
    try std.testing.expectEqual(cfg.ExpertStage.low_noise, below.stage);
    try std.testing.expectEqual(@as(f32, 3.0), below.scale);
    try std.testing.expectEqual(@as(f32, 500), try cfg.boundaryFromRatio(0.5, 1000));
    try std.testing.expectError(error.InvalidGuidance, cfg.boundaryFromRatio(1.5, 1000));
    try std.testing.expectError(error.InvalidGuidance, cfg.boundaryFromRatio(std.math.nan(f32), 1000));
}

test "the dual-expert combiner follows the timestep's expert" {
    const cond = [_]f32{ 1, 2 };
    const uncond = [_]f32{ 0, 1 };
    const config: cfg.DualExpertConfig = .{ .guidance_scale = 5.0, .guidance_scale_2 = 2.0, .boundary_timestep = 500 };
    var out: [2]f32 = undefined;
    try cfg.applyDualExpert(&cond, &uncond, config, 750, &out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 5, 6 }, &out);
    try cfg.applyDualExpert(&cond, &uncond, config, 250, &out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 2, 3 }, &out);
}

test "the rescale moves the CFG standard deviation to the conditional one and guards zero variance" {
    const cond = [_]f32{ 1, 2, 3 };
    const uncond = [_]f32{ 0, 0, 0 };
    var out: [3]f32 = undefined;
    // CFG with scale 2 is 2 * cond, whose sample standard deviation is twice cond's: phi 1 returns cond.
    try cfg.applyRescaled(&cond, &uncond, 2.0, 1.0, &out);
    try std.testing.expectEqualSlices(f32, &cond, &out);
    // Halfway keeps the CFG mean with the conditional deviation.
    try cfg.applyRescaled(&cond, &uncond, 2.0, 0.5, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 3), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.5), out[2], 1e-6);
    // A constant CFG result has zero deviation: the guard leaves it untouched.
    const flat = [_]f32{ 2, 2, 2 };
    try cfg.applyRescaled(&flat, &flat, 5.0, 0.5, &out);
    try std.testing.expectEqualSlices(f32, &flat, &out);
}

test "mismatched lengths and non-finite values are refused" {
    const cond = [_]f32{ 1, 2, 3 };
    const uncond = [_]f32{ 0, 1, 2 };
    var out: [3]f32 = undefined;
    try std.testing.expectError(error.LengthMismatch, cfg.apply(&cond, uncond[0..2], 5, &out));
    try std.testing.expectError(error.NonFiniteScale, cfg.apply(&cond, &uncond, std.math.nan(f32), &out));
    try std.testing.expectError(error.NonFiniteScale, cfg.apply(&cond, &uncond, std.math.inf(f32), &out));
    var bad = uncond;
    bad[0] = std.math.nan(f32);
    try std.testing.expectError(error.NonFiniteInput, cfg.apply(&cond, &bad, 5, &out));
    var mutable = cond;
    try std.testing.expectError(error.LengthMismatch, cfg.applyInPlace(&mutable, uncond[0..2], 5));
    try std.testing.expectError(error.InvalidRescale, cfg.applyRescaled(&cond, &uncond, 2, 1.5, &out));
    try std.testing.expectError(error.InvalidRescale, cfg.applyRescaled(&cond, &uncond, 2, std.math.nan(f32), &out));
    try std.testing.expectError(error.NonFiniteInput, cfg.guidanceScaleFor(.{ .boundary_timestep = 500 }, std.math.nan(f32)));
    try std.testing.expectError(error.InvalidGuidance, cfg.guidanceScaleFor(.{ .boundary_timestep = std.math.nan(f32) }, 1));
    try std.testing.expectError(error.NonFiniteScale, cfg.guidanceScaleFor(.{ .boundary_timestep = 1, .guidance_scale = std.math.inf(f32) }, 1));
}
