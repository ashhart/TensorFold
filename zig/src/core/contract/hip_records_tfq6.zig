//! Gate 5 for the TFQ v6 wave32 A16 and A8 MoE kernels (quant/tfq6_moe.hip) across all four RDNA chips.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a16", .symbol = "tf_tfq6_moe_gu_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 128, .sgprs = 89, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 129, .sgprs = 89, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 121, .sgprs = 90, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 121, .sgprs = 93, .lds = 8304, .private = 0, .bound = 256, .wave = 32 },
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
            .{ .vgprs = 173, .sgprs = 92, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 92, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 92, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 96, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8", .symbol = "tf_tfq6_moe_down_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 111, .sgprs = 70, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 115, .sgprs = 70, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 115, .sgprs = 70, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 113, .sgprs = 72, .lds = 3200, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
