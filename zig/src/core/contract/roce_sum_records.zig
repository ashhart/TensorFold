//! Flash Next's TP2 RoCE FP32 rank sum as roce_launch.zig launches it; its compiler receipts remain required.
const r = @import("registry.zig");
pub const records = [_]r.CudaRecord{
    .{ .launch = .{ .name = "Flash Next TP2 roce_sum_f32", .symbol = "roce_sum_f32", .image = "roce_gather", .threads = 512, .min_sm = 80 }, .usage = r.none },
};
