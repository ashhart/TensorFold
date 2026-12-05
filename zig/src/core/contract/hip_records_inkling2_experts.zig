//! Inkling 2's HIP expert launches (the inkling2_experts image), re-derived from the code objects for all four chips.
const std = @import("std");
const hip_records = @import("hip_records.zig");
const limits = @import("limits.zig");
const Record = hip_records.Record;

fn launch(comptime symbol: []const u8, threads: u32) limits.HipLaunch {
    return .{ .name = "inkling2_experts " ++ symbol, .symbol = symbol, .image = "inkling2_experts", .threads = threads };
}

pub const records = [30]Record{
    .{ .launch = launch("tf_ink2_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 146, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 95, .sgprs = 50, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 94, .sgprs = 50, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 94, .sgprs = 50, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 94, .sgprs = 51, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 96, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 95, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 105, .sgprs = 45, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 91, .sgprs = 47, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 91, .sgprs = 47, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 91, .sgprs = 48, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_combine", 64), .usage = .{
        .{ .vgprs = 7, .sgprs = 27, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        .{ .vgprs = 7, .sgprs = 27, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        .{ .vgprs = 7, .sgprs = 27, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        .{ .vgprs = 7, .sgprs = 29, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_act_factors", 256), .usage = .{
        .{ .vgprs = 17, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 17, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 17, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 17, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    // the contract's planted-order controls, one a projection and order
    .{ .launch = launch("tf_ink2_ctl_serial_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 91, .sgprs = 68, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 90, .sgprs = 68, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 90, .sgprs = 68, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 89, .sgprs = 70, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_serial_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 62, .sgprs = 48, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 59, .sgprs = 48, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 59, .sgprs = 48, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 104, .sgprs = 107, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_serial_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 48, .sgprs = 53, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 46, .sgprs = 53, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 46, .sgprs = 53, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 45, .sgprs = 56, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_serial_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 39, .sgprs = 42, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 76, .sgprs = 55, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 76, .sgprs = 55, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 75, .sgprs = 59, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_w32_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 159, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 158, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 158, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 158, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_w32_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 172, .sgprs = 79, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 179, .sgprs = 79, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 179, .sgprs = 79, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 179, .sgprs = 80, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_w32_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 104, .sgprs = 44, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 101, .sgprs = 46, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 101, .sgprs = 44, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 102, .sgprs = 42, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_w32_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 122, .sgprs = 58, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 129, .sgprs = 58, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 129, .sgprs = 58, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 130, .sgprs = 57, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_quarters_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 121, .sgprs = 64, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 119, .sgprs = 64, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 119, .sgprs = 64, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 119, .sgprs = 66, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_quarters_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 135, .sgprs = 60, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 150, .sgprs = 60, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 150, .sgprs = 60, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 150, .sgprs = 62, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_quarters_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 85, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 85, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 85, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 85, .sgprs = 44, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_quarters_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 103, .sgprs = 37, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 101, .sgprs = 37, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 101, .sgprs = 37, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 101, .sgprs = 40, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_seq_join_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 132, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 131, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 131, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 131, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_seq_join_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 157, .sgprs = 56, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 156, .sgprs = 56, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 156, .sgprs = 56, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 156, .sgprs = 57, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_seq_join_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 89, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 88, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 88, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 89, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_seq_join_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 106, .sgprs = 34, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 104, .sgprs = 34, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 104, .sgprs = 34, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 105, .sgprs = 33, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_right_join_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 132, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 131, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 131, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 131, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_right_join_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 157, .sgprs = 56, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 156, .sgprs = 56, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 156, .sgprs = 56, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 156, .sgprs = 57, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_right_join_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 89, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 88, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 88, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 89, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_right_join_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 106, .sgprs = 34, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 104, .sgprs = 34, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 104, .sgprs = 34, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 105, .sgprs = 33, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_unfused_nvfp4_gu", 256), .usage = .{
        .{ .vgprs = 134, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 133, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 133, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 133, .sgprs = 67, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_unfused_mxfp8_gu", 256), .usage = .{
        .{ .vgprs = 156, .sgprs = 89, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 155, .sgprs = 89, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 155, .sgprs = 89, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 155, .sgprs = 90, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_unfused_nvfp4_down", 256), .usage = .{
        .{ .vgprs = 85, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 84, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 84, .sgprs = 43, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 85, .sgprs = 41, .lds = 9224, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = launch("tf_ink2_ctl_unfused_mxfp8_down", 256), .usage = .{
        .{ .vgprs = 106, .sgprs = 26, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 105, .sgprs = 26, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 105, .sgprs = 26, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 119, .sgprs = 24, .lds = 2056, .private = 0, .bound = 256, .wave = 32 },
    } },
};

test "Inkling 2 HIP expert launch records cover gate/up, down, the combine, the factor proof and the order controls on all served chips" {
    try std.testing.expectEqual(@as(usize, 30), records.len);
    try std.testing.expectEqual(@as(usize, 0), try hip_records.check(std.testing.allocator, &records, false));
}
