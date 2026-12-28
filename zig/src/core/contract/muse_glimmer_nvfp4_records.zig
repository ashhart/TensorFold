//! Muse Glimmer 1.5 CUDA kernel records: ModelOpt NVFP4 embedding rows (nvcc 13.0, sm_80..sm_121) and tree KV rows.
const std = @import("std");
const registry = @import("registry.zig");
const R = registry.CudaRecord;

pub const cuda = [_]R{
    .{
        .launch = .{ .name = "muse_glimmer_nvfp4 tf_mg_embed_nvfp4", .image = "muse_glimmer_nvfp4", .symbol = "tf_mg_embed_nvfp4", .threads = 256 },
        .usage = .{
            .{ .regs = 31, .static = 0, .bound = 256 },
            .{ .regs = 32, .static = 0, .bound = 256 },
            .{ .regs = 32, .static = 0, .bound = 256 },
            .{ .regs = 39, .static = 0, .bound = 256 },
            .{ .regs = 39, .static = 0, .bound = 256 },
        },
    },
    // Measured with nvcc 13.0.88; nvcc 13.3.73 compiles both kernels to the same counts.
    .{
        .launch = .{ .name = "muse_glimmer_nvfp4 tf_mg_kv_rows_write", .image = "muse_glimmer_nvfp4", .symbol = "tf_mg_kv_rows_write", .threads = 256 },
        .usage = .{
            .{ .regs = 32, .static = 0, .bound = 256 },
            .{ .regs = 40, .static = 0, .bound = 256 },
            .{ .regs = 40, .static = 0, .bound = 256 },
            .{ .regs = 40, .static = 0, .bound = 256 },
            .{ .regs = 40, .static = 0, .bound = 256 },
        },
    },
};

test "Muse Glimmer NVFP4 records: the embedding and tree KV rows' launches fit every SM" {
    for (cuda) |r| try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &.{r}, true));
}
