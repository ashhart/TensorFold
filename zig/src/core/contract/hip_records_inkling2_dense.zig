//! Inkling 2's HIP dense projections (the inkling2_dense image), from the code objects for all four chips.
const std = @import("std");
const hip_records = @import("hip_records.zig");
const limits = @import("limits.zig");
const Record = hip_records.Record;

fn launch(comptime symbol: []const u8, threads: u32) limits.HipLaunch {
    return .{ .name = "inkling2_dense " ++ symbol, .symbol = symbol, .image = "inkling2_dense", .threads = threads };
}

pub const records = [8]Record{
    .{ .launch = launch("tf_ink2_dense", 256), .usage = .{ .{ .vgprs = 123, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_w32", 256), .usage = .{ .{ .vgprs = 59, .sgprs = 50, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 58, .sgprs = 50, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 58, .sgprs = 50, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 58, .sgprs = 52, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_serial", 256), .usage = .{ .{ .vgprs = 26, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 25, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 25, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 25, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_quarters", 256), .usage = .{ .{ .vgprs = 123, .sgprs = 30, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 123, .sgprs = 30, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 123, .sgprs = 30, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 123, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_seq_join", 256), .usage = .{ .{ .vgprs = 124, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 120, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 120, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 120, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_unfused", 256), .usage = .{ .{ .vgprs = 117, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 117, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 117, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 117, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_row_late", 256), .usage = .{ .{ .vgprs = 123, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 25, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_dense_ctl_neighbour", 256), .usage = .{ .{ .vgprs = 123, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 119, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
};

test "Inkling 2 HIP dense launch records cover HIP-DOT-Q4's kernel and its controls on all served chips" {
    try std.testing.expectEqual(@as(usize, 8), records.len);
    try std.testing.expectEqual(@as(usize, 0), try hip_records.check(std.testing.allocator, &records, false));
}
