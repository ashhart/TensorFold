//! Gate 5's records of Flash Next's indexer block scores and sparse attention on HIP.
const std = @import("std");
const hip_records = @import("hip_records.zig");
const Record = hip_records.Record;

/// Flash Next's lanes sparse attention for `group` query heads a kv head (`early` VGPRs: gfx1030, gfx1100).
fn sparseLanes(comptime group: []const u8, comptime kind: []const u8, comptime threads: u32, comptime early: u32, comptime late: u32, comptime sgpr: [4]u32, comptime lds: u32) Record {
    const symbol = "tf_fn_sparse_lanes" ++ group ++ "_" ++ kind;
    return .{
        .launch = .{ .name = "flashnext " ++ symbol, .symbol = symbol, .image = "flashnext", .threads = threads },
        .usage = .{
            .{ .vgprs = early, .sgprs = sgpr[0], .lds = lds, .private = 0, .bound = threads, .wave = 32 },
            .{ .vgprs = early, .sgprs = sgpr[1], .lds = lds, .private = 0, .bound = threads, .wave = 32 },
            .{ .vgprs = late, .sgprs = sgpr[2], .lds = lds, .private = 0, .bound = threads, .wave = 32 },
            .{ .vgprs = late, .sgprs = sgpr[3], .lds = lds, .private = 0, .bound = threads, .wave = 32 },
        },
    };
}

pub const records = [_]Record{
    .{
        .launch = .{
            .name = "flashnext tf_fn_idx_scores",
            .symbol = "tf_fn_idx_scores",
            .image = "flashnext",
            .threads = 256,
        },
        .usage = .{
            .{ .vgprs = 24, .sgprs = 39, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 39, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 143, .sgprs = 55, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 40, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{
            .name = "flashnext tf_fn_idx_scores_tree",
            .symbol = "tf_fn_idx_scores_tree",
            .image = "flashnext",
            .threads = 256,
        },
        .usage = .{
            .{ .vgprs = 37, .sgprs = 40, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 37, .sgprs = 40, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 143, .sgprs = 54, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 36, .sgprs = 38, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{
            .name = "flashnext tf_fn_idx_scores_wmma_bf16",
            .symbol = "tf_fn_idx_scores_wmma_bf16",
            .image = "flashnext",
            .threads = 256,
        },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 94, .sgprs = 29, .lds = 22528, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 94, .sgprs = 29, .lds = 22528, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 70, .sgprs = 24, .lds = 22528, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{
            .name = "flashnext tf_fn_idx_scores_small_wmma_bf16",
            .symbol = "tf_fn_idx_scores_small_wmma_bf16",
            .image = "flashnext",
            .threads = 128,
        },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 131, .sgprs = 29, .lds = 16384, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 131, .sgprs = 29, .lds = 16384, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 81, .sgprs = 29, .lds = 16384, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    sparseLanes("8", "f16", 64, 152, 152, .{ 60, 60, 59, 60 }, 5728),
    sparseLanes("8", "bf16", 64, 152, 152, .{ 60, 60, 59, 60 }, 5728),
    sparseLanes("12", "f16", 128, 114, 114, .{ 51, 51, 51, 56 }, 6288),
    sparseLanes("12", "bf16", 128, 116, 116, .{ 51, 51, 51, 56 }, 6288),
};

test "tf_fn_idx_scores and tf_fn_sparse_lanes8 carry Gate 5 records fitting every served RDNA chip" {
    for ([_][]const u8{
        "tf_fn_idx_scores",
        "tf_fn_idx_scores_tree",
        "tf_fn_idx_scores_wmma_bf16",
        "tf_fn_idx_scores_small_wmma_bf16",
        "tf_fn_sparse_lanes8_f16",
        "tf_fn_sparse_lanes8_bf16",
    }) |sym| {
        var found: ?Record = null;
        for (hip_records.records) |r| if (std.mem.eql(u8, r.launch.symbol, sym)) {
            found = r;
        };
        const rec = found orelse return error.MissingRecord;
        try std.testing.expectEqual(@as(usize, 0), try hip_records.check(std.testing.allocator, &.{rec}, true));
    }
}
