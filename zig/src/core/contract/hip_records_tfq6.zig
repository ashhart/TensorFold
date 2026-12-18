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
            .{ .vgprs = 130, .sgprs = 107, .lds = 23152, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 128, .sgprs = 103, .lds = 23152, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 125, .sgprs = 106, .lds = 23152, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 125, .sgprs = 107, .lds = 23152, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8", .symbol = "tf_tfq6_moe_down_a8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 130, .sgprs = 74, .lds = 16736, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 130, .sgprs = 74, .lds = 16736, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 130, .sgprs = 74, .lds = 16736, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 122, .sgprs = 77, .lds = 16736, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_gu_a8_bm8", .symbol = "tf_tfq6_moe_gu_a8_bm8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 142, .sgprs = 107, .lds = 25232, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 140, .sgprs = 107, .lds = 25232, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 132, .sgprs = 107, .lds = 25232, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 132, .sgprs = 107, .lds = 25232, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "tfq6 moe tf_tfq6_moe_down_a8_bm8", .symbol = "tf_tfq6_moe_down_a8_bm8", .image = "tfq6", .threads = 256 },
        .usage = .{
            .{ .vgprs = 143, .sgprs = 78, .lds = 16752, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 141, .sgprs = 78, .lds = 16752, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 141, .sgprs = 78, .lds = 16752, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 135, .sgprs = 81, .lds = 16752, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    // The fused prompt pipeline uses WMMA; gfx1030 carries only trap stubs.
    .{
        .launch = .{
            .name = "tfq6 moe tf_tfq6_moe_prep_gu_a8",
            .symbol = "tf_tfq6_moe_prep_gu_a8",
            .image = "tfq6",
            .threads = 256,
        },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 38, .sgprs = 38, .lds = 80, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 37, .sgprs = 40, .lds = 80, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 37, .sgprs = 39, .lds = 80, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{
            .name = "tfq6 moe tf_tfq6_moe_gu_a8_wmma_fused",
            .symbol = "tf_tfq6_moe_gu_a8_wmma_fused",
            .image = "tfq6",
            .threads = 512,
        },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 141, .sgprs = 98, .lds = 25936, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 171, .sgprs = 93, .lds = 35408, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 143, .sgprs = 94, .lds = 25936, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{
            .name = "tfq6 moe tf_tfq6_moe_down_a8_wmma_fused",
            .symbol = "tf_tfq6_moe_down_a8_wmma_fused",
            .image = "tfq6",
            .threads = 512,
        },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 117, .sgprs = 74, .lds = 26192, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 119, .sgprs = 52, .lds = 35920, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 119, .sgprs = 68, .lds = 26192, .private = 0, .bound = 512, .wave = 32 },
        },
    },
};
