//! NVFP4 up/activation geometry; compiled register/static-memory receipts must be collected per compiler and SM.
const std = @import("std");
const registry = @import("registry.zig");

pub const records = [_]registry.CudaRecord{.{
    .launch = .{
        .name = "qmmf FP4 16-row up activation",
        .symbol = "tf_qmmf_fp4_up_act16",
        .image = "qmmf",
        .threads = 128,
        .dynamic = 17408,
        .min_sm = 80,
    },
    .usage = registry.none,
}};

test "MLP activation contract: launch is registered once and missing resource receipts remain red" {
    const record = records[0];
    try std.testing.expectEqual(@as(u32, 128), record.launch.threads);
    try std.testing.expectEqual(@as(u32, 17408), record.launch.dynamic);
    try std.testing.expect(!record.geometry_pending);
    try std.testing.expectEqual(registry.none.len, try registry.checkCuda(std.testing.allocator, &records, true));
    var count: usize = 0;
    for (registry.all_cuda) |r| if (std.mem.eql(u8, r.launch.symbol, record.launch.symbol)) {
        count += 1;
    };
    try std.testing.expectEqual(@as(usize, 1), count);
}
