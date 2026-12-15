//! Valid parse cases for the HC-Cascade v4.0 environment settings.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_HC_CASCADE_ADAPTER", .raw = "/models/hc_cascade/hc_cascade_v40_qwen4_35b_fp32.safetensors", .n = 0 },
            .{ .name = "TF_HC_CASCADE_PHASE_GATED", .raw = "0", .n = 0 },
            .{ .name = "TF_HC_CASCADE_PHASE_GATED", .raw = "1", .n = 1 },
            .{ .name = "TF_HC_CASCADE_PHASE_GATED", .raw = "false", .n = 0 },
            .{ .name = "TF_HC_CASCADE_PHASE_GATED", .raw = "true", .n = 1 },
        } ++ @import("environment_gemma4_ple_gather_valid.zig").cases(Case);
    };
}
