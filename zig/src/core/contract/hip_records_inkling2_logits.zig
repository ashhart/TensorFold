//! Inkling 2's HIP logits (the inkling2_logits image), from the code objects for all four chips.
const std = @import("std");
const hip_records = @import("hip_records.zig");
const limits = @import("limits.zig");
const Record = hip_records.Record;

fn launch(comptime symbol: []const u8, threads: u32) limits.HipLaunch {
    return .{ .name = "inkling2_logits " ++ symbol, .symbol = symbol, .image = "inkling2_logits", .threads = threads };
}

pub const records = [10]Record{
    .{ .launch = launch("tf_ink2_logits", 256), .usage = .{ .{ .vgprs = 103, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 72, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_logits_ctl_tanhf", 256), .usage = .{ .{ .vgprs = 103, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 69, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_logits_ctl_cap_first", 256), .usage = .{ .{ .vgprs = 103, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 72, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_logits_ctl_recip", 256), .usage = .{ .{ .vgprs = 103, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 61, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 107, .sgprs = 72, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_logits_ctl_w32", 256), .usage = .{ .{ .vgprs = 50, .sgprs = 63, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 50, .sgprs = 63, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 50, .sgprs = 63, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 50, .sgprs = 66, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_top1", 1024), .usage = .{ .{ .vgprs = 32, .sgprs = 21, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 28, .sgprs = 21, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 28, .sgprs = 21, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 22, .sgprs = 20, .lds = 256, .private = 0, .bound = 1024, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_top1_ctl_high_id", 1024), .usage = .{ .{ .vgprs = 32, .sgprs = 22, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 28, .sgprs = 22, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 28, .sgprs = 22, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 22, .sgprs = 21, .lds = 256, .private = 0, .bound = 1024, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_top1_ctl_nan_last", 1024), .usage = .{ .{ .vgprs = 24, .sgprs = 18, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 24, .sgprs = 18, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 24, .sgprs = 18, .lds = 256, .private = 0, .bound = 1024, .wave = 32 }, .{ .vgprs = 24, .sgprs = 18, .lds = 256, .private = 0, .bound = 1024, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_tobf", 256), .usage = .{ .{ .vgprs = 4, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 5, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 5, .sgprs = 13, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 5, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
    .{ .launch = launch("tf_ink2_tobf_ctl_truncate", 256), .usage = .{ .{ .vgprs = 4, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 4, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 4, .sgprs = 13, .lds = 0, .private = 0, .bound = 256, .wave = 32 }, .{ .vgprs = 4, .sgprs = 14, .lds = 0, .private = 0, .bound = 256, .wave = 32 } } },
};

test "Inkling 2 HIP logits launch records cover the unembed, the pick, the bf16 rows and their controls on all served chips" {
    try std.testing.expectEqual(@as(usize, 10), records.len);
    try std.testing.expectEqual(@as(usize, 0), try hip_records.check(std.testing.allocator, &records, false));
}
