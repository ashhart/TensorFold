//! Actual Gemma text table dispatch and its explicit canonical opt-in, without a model or GPU.
const std = @import("std");
const cfg = @import("src/families/gemma4/config.zig");
const freq = @import("rope_freq");
test "Gemma RoPE: actual text dispatch agrees with the selected canonical or unchanged default words" {
    const canonical = @import("rope_gate").negative or @import("sys").environment.canonicalRope();
    for ([_]bool{ false, true }) |global| {
        var got: [256]f32 = undefined;
        var want: [256]f32 = undefined;
        cfg.inverseFrequencies(global, &got);
        freq.selected(if (global) cfg.global_theta else cfg.sliding_theta, if (global) cfg.global_dim else cfg.sliding_dim, if (global) cfg.global_rotated else got.len, .reciprocal_f64, canonical, &want);
        try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(&want)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(&got)));
    }
}
