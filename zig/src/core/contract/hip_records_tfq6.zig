//! Gate 5 for the TFQ v6 wave32 A8 Hadamard MoE kernels (quant/tfq6_moe.hip) across all four RDNA chips.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

pub const records = [2]Record{
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a8", .symbol = "tf_tfq6_moe_gu_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 180, .sgprs = 75, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 167, .sgprs = 75, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 166, .sgprs = 76, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 164, .sgprs = 79, .lds = 9392, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8", .symbol = "tf_tfq6_moe_down_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 136, .sgprs = 55, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 55, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 133, .sgprs = 55, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 130, .sgprs = 58, .lds = 5264, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
