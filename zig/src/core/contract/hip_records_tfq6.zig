//! Gate 5 for the TFQ v6 wave32 A16 and A8 MoE kernels (quant/tfq6_moe.hip) across all four RDNA chips.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [4]Record{
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a16", .symbol = "tf_tfq6_moe_gu_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 179, .sgprs = 88, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 174, .sgprs = 88, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 170, .sgprs = 89, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 170, .sgprs = 92, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a16", .symbol = "tf_tfq6_moe_down_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 131, .sgprs = 62, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 62, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 62, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 130, .sgprs = 65, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a8", .symbol = "tf_tfq6_moe_gu_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 180, .sgprs = 90, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 90, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 166, .sgprs = 91, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 164, .sgprs = 94, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8", .symbol = "tf_tfq6_moe_down_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 137, .sgprs = 64, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 64, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 64, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 130, .sgprs = 67, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
