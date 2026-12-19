//! Day-0 CUDA fail-closed refusal for Muse Glimmer 1.5 before native CUDA kernels land.
const std = @import("std");
const api = @import("engine_api");

pub const cuda_pending_refusal = "Muse Glimmer 1.5 (muse_glimmer) currently ships native Metal 4 serving; native CUDA GPU serving is not enabled in this build yet";

pub fn check(o: api.Open) ?[]const u8 {
    if (std.mem.eql(u8, o.model_type, "muse_glimmer") or std.mem.eql(u8, o.model_type, "muse_glimmer_text"))
        return cuda_pending_refusal;
    return null;
}

test "muse_glimmer CUDA refusal blocks muse_glimmer variants without affecting other families" {
    for ([_][]const u8{ "muse_glimmer", "muse_glimmer_text" }) |mt| {
        try std.testing.expectEqualStrings(cuda_pending_refusal, check(.{ .dir = "d", .model_type = mt }).?);
    }
    try std.testing.expect(check(.{ .dir = "d", .model_type = "muse_spark" }) == null);
    try std.testing.expect(check(.{ .dir = "d", .model_type = "qwen4_exp" }) == null);
}
