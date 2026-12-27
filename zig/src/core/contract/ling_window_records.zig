//! Ling's window kernels: sparse attention's three steps, the residual norm, the router on the tensor units.
const std = @import("std");
const M = @import("limits.zig").MetalLaunch;
pub const records = [_]M{
    .{ .name = "metal ling window tf_ling_csa_key_scores", .threads = 256, .tg_memory = 0, .reserved = 256, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ling window tf_ling_csa_key_weights", .threads = 32, .tg_memory = 0, .reserved = 32, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ling window tf_ling_csa_key_sums", .threads = 256, .tg_memory = 0, .reserved = 256, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ling window tf_ling_add_rms_norm", .threads = 256, .tg_memory = 32, .reserved = 256, .m1 = 1024, .m2 = 1024 },
    .{ .name = "metal ling window tf_ling_bf16_nax_ks4_f32", .threads = 128, .tg_memory = 4096, .reserved = 128, .offline = false },
};

test "the Ling window launches fit every Apple family" {
    try std.testing.expectEqual(@as(usize, 0), try @import("registry.zig").checkMetal(std.testing.allocator, &records, true));
}
