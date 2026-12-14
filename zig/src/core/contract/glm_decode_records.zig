//! New GLM decode launches: resource measurements remain required before qualification.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "GLM decode roce_gather_post", .symbol = "roce_gather_post", .image = "roce_gather", .threads = 512, .min_sm = 80 }, .usage = r.none },
    .{ .launch = .{ .name = "GLM decode separate shared slot", .symbol = "tf_glm_combine_shared", .image = "glm_glue", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 34, .static = 0, .bound = 0 }, .{ .regs = 44, .static = 0, .bound = 0 }, .{ .regs = 44, .static = 0, .bound = 0 }, .{ .regs = 44, .static = 0, .bound = 0 }, .{ .regs = 44, .static = 0, .bound = 0 } } },
};
