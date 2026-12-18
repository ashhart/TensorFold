//! Valid parse cases for the Looped Qwen3.8-27B adapter's setting.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_LOOP_ADAPTER", .raw = "/models/looped/ckpt_200.safetensors", .n = 0 },
        } ++ @import("environment_hc_cascade_valid.zig").cases(Case);
    };
}
