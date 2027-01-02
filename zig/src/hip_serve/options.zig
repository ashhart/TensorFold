//! Native HIP open settings shared by family loaders and the host that admits them.
const api = @import("engine_api");

pub const Options = struct {
    window: usize,
    streams: usize,
    fixed: bool = false,
    rank: u32 = 0,
    world: u32 = 1,
    cache_gib: ?f64 = null,
    cache_over_cap: bool = false,
    embedding_residency: api.EmbeddingResidency = .device,
    vision: ?api.VisionOpen = null,
    /// --drafter: a DFlash2 draft model's directory (null: none), loaded on a lone rank before the streams are sized.
    drafter: ?[]const u8 = null,
    /// --fsr-route-trace: optional tensorfold-fsr-v1 route trace path (qwen3_5_moe, rank 0 alone).
    fsr_trace: ?[]const u8 = null,
};

test "HIP native options: existing callers remain text-only and image limits retain explicit overrides" {
    const std = @import("std");
    const text: Options = .{ .window = 8192, .streams = 2 };
    try std.testing.expect(text.vision == null and !text.fixed and text.world == 1);
    try std.testing.expectEqual(api.EmbeddingResidency.device, text.embedding_residency);
    const image: Options = .{ .window = 8192, .streams = 2, .vision = .{ .image_tokens = 6144, .image_tokens_set = true, .max_images = 2 } };
    try std.testing.expectEqual(@as(u32, 6144), image.vision.?.image_tokens);
    try std.testing.expect(image.vision.?.image_tokens_set);
}
