const geom = @import("cuda_shape.zig");
const std = @import("std");
pub fn NS(comptime S: geom.Shape) type {
    return struct {
        pub fn classic(engine: *@import("cuda_prompt.zig").NS(S).Engine) void {
            engine.telemetry = .{};
            engine.scratch_format = .classic;
            engine.exl3_lanes = false;
            engine.head_local_rows = std.math.maxInt(usize);
            engine.store.full_pack = false;
            engine.store.exl3_ops = null;
        }
    };
}
