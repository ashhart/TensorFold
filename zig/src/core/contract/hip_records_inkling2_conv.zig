//! Inkling 2's HIP convs and their rewind (the inkling2_conv image), from the code objects for all four chips.
const std = @import("std");
const hip_records = @import("hip_records.zig");
const limits = @import("limits.zig");
const Record = hip_records.Record;

fn launch(comptime symbol: []const u8, threads: u32) limits.HipLaunch {
    return .{ .name = "inkling2_conv " ++ symbol, .symbol = symbol, .image = "inkling2_conv", .threads = threads };
}

pub const records = [11]Record{
    .{ .launch = launch("tf_ink2_conv", 256), .usage = .{ .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_x_first", 256), .usage = .{ .{ .vgprs = 31, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_reversed", 256), .usage = .{ .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_recip", 256), .usage = .{ .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 28, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 28, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 28, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_unfused", 256), .usage = .{ .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_wsum_bf16", 256), .usage = .{ .{ .vgprs = 33, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 32, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 32, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 32, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_raw_y", 256), .usage = .{ .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_zero_base", 256), .usage = .{ .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 29, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_ctl_state_late", 256), .usage = .{ .{ .vgprs = 31, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 30, .sgprs = 54, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_rewind", 256), .usage = .{ .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 7, .sgprs = 16, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_conv_rewind_ctl_late", 256), .usage = .{ .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 7, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 7, .sgprs = 16, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
};

test "Inkling 2 HIP conv launch records cover the convs, the rewind and their controls on all served chips" {
    try std.testing.expectEqual(@as(usize, 11), records.len);
    try std.testing.expectEqual(@as(usize, 0), try hip_records.check(std.testing.allocator, &records, false));
}
