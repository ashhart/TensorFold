//! Gate 5 for the TFQ v6 wave32 A16 and A8 MoE kernels (quant/tfq6_moe.hip) across all four RDNA chips.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [4]Record{
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a16", .symbol = "tf_tfq6_moe_gu_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 166, .sgprs = 94, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 165, .sgprs = 94, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 164, .sgprs = 95, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 162, .sgprs = 98, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a16", .symbol = "tf_tfq6_moe_down_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 112, .sgprs = 67, .lds = 4192, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 121, .sgprs = 67, .lds = 4192, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 121, .sgprs = 67, .lds = 4192, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 120, .sgprs = 70, .lds = 4192, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a8", .symbol = "tf_tfq6_moe_gu_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 180, .sgprs = 107, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 179, .sgprs = 102, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 178, .sgprs = 104, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 175, .sgprs = 107, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8", .symbol = "tf_tfq6_moe_down_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 176, .sgprs = 72, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 174, .sgprs = 72, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 174, .sgprs = 72, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 74, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
