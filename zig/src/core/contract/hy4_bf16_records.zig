//! Hy4-flash lossless BF16 launches on Metal (tests/contract/metal_hy4_bf16.zig), M1/M2 limits from --offline.
const M = @import("limits.zig").MetalLaunch;

pub const records = [_]M{
    // Portable BF16 kernels in zig/kernels/metal/hy4_flash/bf16_ops.metal.
    .{ .name = "hy4 bf16 tf_hy4_bf16_embed", .threads = 128, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "hy4 bf16 bad-embed tf_hy4_bf16_embed", .threads = 128, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "hy4 bf16 tf_hy4_bf16_engram_gather", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "hy4 bf16 bad-engram tf_hy4_bf16_engram_gather", .threads = 256, .tg_memory = 0, .m1 = 1024, .m2 = 1024 },
    .{ .name = "hy4 bf16 tf_hy4_bf16_experts_up", .threads = 128, .reserved = 128, .tg_memory = 0, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 bf16 bad-swiglu tf_hy4_bf16_experts_up", .threads = 128, .reserved = 128, .tg_memory = 0, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 bf16 tf_hy4_bf16_experts_down", .threads = 128, .reserved = 128, .tg_memory = 0, .m1 = 128, .m2 = 128 },
    .{ .name = "hy4 bf16 bad-down-sums tf_hy4_bf16_experts_down", .threads = 128, .reserved = 128, .tg_memory = 0, .m1 = 128, .m2 = 128 },
    // Metal 4 NAX BF16 kernels (tensor units only).
    .{ .name = "hy4 units bf16 tf_hy4_bf16_nax_gemm", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "hy4 units bf16 bad-nax-gemm tf_hy4_bf16_nax_gemm", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "hy4 units bf16 tf_hy4_bf16_nax_gemm_sn", .threads = 128, .reserved = 128, .tg_memory = 0, .offline = false },
    .{ .name = "hy4 units bf16 tf_hy4_bf16_nax_experts_up", .threads = 128, .reserved = 128, .tg_memory = 4224, .offline = false },
    .{ .name = "hy4 units bf16 bad-nax-up tf_hy4_bf16_nax_experts_up", .threads = 128, .reserved = 128, .tg_memory = 4224, .offline = false },
    .{ .name = "hy4 units bf16 tf_hy4_bf16_nax_experts_down", .threads = 128, .reserved = 128, .tg_memory = 4224, .offline = false },
    .{ .name = "hy4 units bf16 bad-nax-down tf_hy4_bf16_nax_experts_down", .threads = 128, .reserved = 128, .tg_memory = 4224, .offline = false },
};
