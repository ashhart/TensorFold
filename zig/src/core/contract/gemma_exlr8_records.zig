//! Gemma EXLR8 lookup and activation launches; compiler-specific resources await actual device builds.
const registry = @import("registry.zig");
const limits = @import("limits.zig");
pub const cuda = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "Gemma EXLR8 lookup", .symbol = "tf_gemma4_exlr8_lookup", .image = "gemma4_ple", .threads = 256 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "Gemma EXLR8 BF16 embedding", .symbol = "tf_gemma4_exlr8_embed", .image = "gemma4_ple", .threads = 256 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "Gemma EXLR8 per-layer inputs", .symbol = "tf_gemma4_ple_exlr8", .image = "gemma4_ple", .threads = 64 }, .usage = registry.none, .later_pending = true },
};
pub const metal = [_]limits.MetalLaunch{
    .{ .name = "Gemma EXLR8 embedding gemma_embed", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "Gemma EXLR8 tf_gemma4_exlr8_lookup", .threads = 256, .tg_memory = 0, .offline = false },
    .{ .name = "Gemma EXLR8 tf_gemma4_ple_exlr8", .threads = 64, .tg_memory = 16, .offline = false },
    .{ .name = "Gemma EXLR8 tf_gemma4_exlr8_geglu", .threads = 256, .tg_memory = 0, .offline = false },
};
