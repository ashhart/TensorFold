const std = @import("std");
const shape = @import("cuda_shape.zig");
pub fn NS(comptime S: shape.Shape) type {
    return struct {
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const positions = wt.window + 512;
        pub fn extraBytes() usize {
            if (!(@import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false) catch false)) return 0;
            return positions * wt.half * 2 * 4;
        }
        pub fn words(a: std.mem.Allocator, frequencies: []const f32) !?[]f32 {
            if (!try @import("sys").environment.read(bool, "TF_DRAFT_ROPE_EXACT", false)) return null;
            return try @import("rope_freq").phase.tagged(a, positions, frequencies);
        }
    };
}
