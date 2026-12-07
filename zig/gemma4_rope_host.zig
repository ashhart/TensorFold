//! Actual rotary entry points against the frozen main formulas, without a model or GPU.
const std = @import("std");
const cfg = @import("src/families/gemma4/config.zig");
const cuda_cfg = @import("src/families/gemma4/cuda_config.zig");
const qwen = @import("src/vision/qwen_cuda.zig");
const freq = @import("rope_freq");

fn wordsEqual(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}

// Frozen from main's text config; deliberately independent of selected() and its legacy enum.
fn mainText(global: bool, out: []f32) void {
    const dim: f64 = if (global) cfg.global_dim else cfg.sliding_dim;
    const theta = if (global) cfg.global_theta else cfg.sliding_theta;
    for (out, 0..) |*f, i| {
        const rotated = !global or i < cfg.global_rotated;
        f.* = if (rotated) @floatCast(1.0 / std.math.pow(f64, theta, 2.0 * @as(f64, @floatFromInt(i)) / dim)) else 0.0;
    }
}

test "Gemma RoPE: Metal and CUDA text tables preserve frozen main or select canonical explicitly" {
    const canonical = @import("rope_gate").negative or @import("sys").environment.canonicalRope();
    for ([_]bool{ false, true }) |global| {
        var got: [256]f32 = undefined;
        var cuda_got: [256]f32 = undefined;
        var want: [256]f32 = undefined;
        cfg.inverseFrequencies(global, &got);
        cuda_cfg.inverseFrequencies(global, &cuda_got);
        if (canonical) freq.proportional(if (global) cfg.global_theta else cfg.sliding_theta, if (global) cfg.global_dim else cfg.sliding_dim, if (global) cfg.global_rotated else want.len, &want) else mainText(global, &want);
        try wordsEqual(&want, &got);
        try wordsEqual(&want, &cuda_got);
    }
}

test "Gemma RoPE: Qwen CUDA vision preserves frozen FP32 power unless canonical is explicit" {
    const canonical = @import("rope_gate").negative or @import("sys").environment.canonicalRope();
    for ([_]usize{ 64, 72, 128 }) |head_dim| {
        var got: [32]f32 = undefined;
        var want: [32]f32 = undefined;
        const n = head_dim / 4;
        qwen.invFreq(got[0..n], head_dim);
        if (canonical) freq.inverseFrequencies(10000, head_dim / 2, want[0..n]) else {
            const dim: f32 = @floatFromInt(head_dim / 2);
            for (want[0..n], 0..) |*f, j| {
                const exponent: f32 = @as(f32, @floatFromInt(2 * j)) / dim;
                f.* = 1.0 / std.math.pow(f32, 10000.0, exponent);
            }
        }
        try wordsEqual(want[0..n], got[0..n]);
    }
}
