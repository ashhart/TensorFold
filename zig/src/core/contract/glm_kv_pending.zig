//! GLM E4M3 cache write resources from nvcc 13.0; changed chunk kernels require new compiler receipts.
const registry = @import("registry.zig");
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "glm_glue tf_glm_lat_write_fp8", .symbol = "tf_glm_lat_write_fp8", .image = "glm_glue", .threads = 512, .min_sm = 80 }, .usage = .{ .{ .regs = 26, .static = 64, .bound = 512 }, .{ .regs = 28, .static = 64, .bound = 512 }, .{ .regs = 28, .static = 64, .bound = 512 }, .{ .regs = 25, .static = 64, .bound = 512 }, .{ .regs = 25, .static = 64, .bound = 512 } }, .later_pending = true },
} ++ @import("glm_latent_records.zig").changed_fp8;
test "GLM FP8 KV: measured 13.0 launches fit their physical resource limits" {
    const t = @import("std").testing;
    for (records[0..1]) |r| {
        for (r.usage) |u| try t.expect(u.regs > 0);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
