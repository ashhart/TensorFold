//! Gate 5 for the TFQ v6 wave32 A16 and A8 MoE kernels (quant/tfq6_moe.hip) across all four RDNA chips.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [4]Record{
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a16", .symbol = "tf_tfq6_moe_gu_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 186, .sgprs = 90, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 185, .sgprs = 92, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 184, .sgprs = 92, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 182, .sgprs = 96, .lds = 12432, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a16", .symbol = "tf_tfq6_moe_down_a16", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 128, .sgprs = 68, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 68, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 68, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 131, .sgprs = 70, .lds = 4208, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a8", .symbol = "tf_tfq6_moe_gu_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 203, .sgprs = 98, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 201, .sgprs = 98, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 200, .sgprs = 98, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 198, .sgprs = 100, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8", .symbol = "tf_tfq6_moe_down_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 174, .sgprs = 72, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 172, .sgprs = 72, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 172, .sgprs = 72, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 76, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
