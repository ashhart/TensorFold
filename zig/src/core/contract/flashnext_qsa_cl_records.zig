//! fn_qsa_select_cl (sm_90 on): nvcc 13.0 usage on five SMs; 13.3 in measurements/pending_133.zig.
const reg = @import("registry.zig");
pub const cuda = [_]reg.CudaRecord{
    .{ .launch = .{ .name = "flashnext_batch fn_qsa_select_cl", .symbol = "fn_qsa_select_cl", .image = "flashnext_batch", .threads = 1024, .cluster = 8, .min_sm = 90 }, .usage = .{ .{ .regs = 4, .static = 0, .bound = 1024 }, .{ .regs = 4, .static = 0, .bound = 1024 }, .{ .regs = 4, .static = 0, .bound = 1024 }, .{ .regs = 64, .static = 3216, .bound = 1024 }, .{ .regs = 64, .static = 3216, .bound = 1024 } }, .later_pending = true },
};
