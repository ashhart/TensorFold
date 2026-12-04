//! Gate 5's records of DeepSeek-V4.1 on HIP: the indexer top-512 (deepseek_v41/topk512.hip) and the route (route.hip).
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

/// A launch of `image` and its (VGPRs, SGPRs, LDS bytes) on each chip, wave32 with no scratch.
fn launch(comptime image: []const u8, comptime symbol: []const u8, threads: u32, u: [limits.rdna.len][3]u32) Record {
    var usage: [limits.rdna.len]U = undefined;
    for (&usage, u) |*x, v| x.* = .{ .vgprs = v[0], .sgprs = v[1], .lds = v[2], .bound = threads };
    const l: limits.HipLaunch = .{ .name = "dsv41 " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = 0 };
    return .{ .launch = l, .usage = usage };
}

pub const records = [_]Record{
    // a 1,024-thread block a row: 2,048 bins, 34 words of picks and two 32-word halves of wave totals in LDS
    launch("dsv41", "tf_dsv41_topk512", 1024, .{ .{ 47, 56, 8584 }, .{ 47, 56, 8584 }, .{ 47, 56, 8584 }, .{ 47, 56, 8584 } }),
    // 8 rows a 256-thread block, a wave a row, no LDS: the backbone (384 experts, 6 picks) and the drafter (128, 3)
    launch("dsv41_route", "tf_dsv41_route_select_backbone", 256, .{ .{ 55, 26, 0 }, .{ 55, 26, 0 }, .{ 55, 26, 0 }, .{ 55, 26, 0 } }),
    launch("dsv41_route", "tf_dsv41_route_select_drafter", 256, .{ .{ 45, 22, 0 }, .{ 45, 22, 0 }, .{ 45, 22, 0 }, .{ 45, 22, 0 } }),
};
