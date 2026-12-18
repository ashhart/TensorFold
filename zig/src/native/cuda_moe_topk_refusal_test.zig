//! The --moe-top-k refusal in cuda_refusal.zig, split to keep the refusal table under the 600-line cap.
const std = @import("std");
const nemotron = @import("nemotron");
const backend = @import("cuda_refusal.zig").backend;

test "--moe-top-k: MiniMax-M3's CUDA server takes a routed width; every other family refuses it by name" {
    const mm3 = "minimax_m3_vl"; // MiniMax-M3.1-Flash's model_type: its Options take moe_top_k
    try std.testing.expect(backend(.{ .dir = "d", .model_type = mm3, .moe_top_k = 3 }) == null);
    try std.testing.expect(backend(.{ .dir = "d", .model_type = mm3 }) == null);
    const refusal = "--moe-top-k: only MiniMax-M3's CUDA server sets a routed-expert width; serve without --moe-top-k";
    for ([_][]const u8{ nemotron.native.model_type, "glm5_next", "lfm2", "qwen4_moe", "kolibri1" }) |t| {
        try std.testing.expectEqualStrings(refusal, backend(.{ .dir = "d", .model_type = t, .moe_top_k = 3 }).?);
        try std.testing.expect(backend(.{ .dir = "d", .model_type = t }) == null);
    }
}
