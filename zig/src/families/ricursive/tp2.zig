//! Ripple (model_type ricursive) on two GB10s (sm_121, --tp 2): an ExLlamaV3 pack cut over both ranks.
const std = @import("std");
pub const config = @import("config.zig");
pub const kernels = @import("tp2_kernels.zig");
pub const weights = @import("tp2_weights.zig");
pub const forward = @import("tp2_forward.zig");
pub const Model = forward.Model;
pub const native = @import("tp2_native.zig");
pub const stop = @import("tp2_stop.zig");
/// Rank 1's drafter calls (set as Model.draft_hook before follow).
pub const draftFollow = @import("tp2_draft.zig").follow;

/// Bytes this rank's weights take: its share of the cut matrices, plus the bf16 embedding every rank holds whole.
pub fn placementWeightBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
    _ = drafts;
    const total = try shardBytes(a, io, dir);
    try forward.admit(null, world, rank); // the device's SM is checked when the rank opens it
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20));
    defer a.free(bytes);
    const c = try config.parse(a, bytes);
    return share(total, @as(u64, c.vocab) * c.hidden * 2, world);
}

/// The checkpoint's shard files' bytes.
pub fn shardBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    const core = @import("core");
    const files = try core.checkpoint.shardFiles(a, io, dir);
    defer core.checkpoint.freeShardFiles(a, files);
    var total: u64 = 0;
    for (files) |f| total += (try std.Io.Dir.cwd().statFile(io, f, .{})).size;
    return total;
}

fn share(total: u64, whole: u64, world: usize) u64 {
    if (total < whole) return total;
    return (total - whole) / world + whole;
}

test "ricursive weight share: the cut part halves, the embedding stays whole" {
    try std.testing.expectEqual(@as(u64, 1000), share(1000, 2000, 2));
    try std.testing.expectEqual(@as(u64, 600), share(1000, 200, 2));
}

test "ricursive two-rank admission: sm_121 at exactly two ranks" {
    try forward.admit(121, 2, 0);
    try forward.admit(121, 2, 1);
    for ([_]u32{ 80, 86, 89, 90, 100, 120 }) |sm| try std.testing.expectError(error.RicursiveRequiresSm121, forward.admit(sm, 2, 0));
    for ([_]usize{ 0, 1, 3, 4, 8 }) |w| try std.testing.expectError(error.RicursiveNeedsTwoRanks, forward.admit(121, w, 0));
    try std.testing.expectError(error.RicursiveRankPastWorld, forward.admit(121, 2, 2));
    try forward.admit(null, 2, 1); // placement, before any device is open
    try std.testing.expectError(error.RicursiveNeedsTwoRanks, forward.admit(null, 1, 0));
}

test "ricursive hello: both ranks refuse unless each sent a hello with the same slots and context" {
    const h: forward.Header = .{ .op = @backingInt(forward.Op.hello), .n = 2, .p0 = 4096 };
    try forward.agree(.{ h, h });
    for ([_]forward.Header{ .{ .op = h.op, .n = 3, .p0 = h.p0 }, .{ .op = h.op, .n = h.n, .p0 = 8192 }, .{ .n = h.n, .p0 = h.p0 } }) |x| {
        try std.testing.expectError(error.RicursiveRanksDisagree, forward.agree(.{ h, x }));
        try std.testing.expectError(error.RicursiveRanksDisagree, forward.agree(.{ x, h }));
    }
}

test {
    _ = config;
    _ = kernels;
    _ = weights;
    _ = forward;
    _ = native;
    _ = stop;
    _ = @import("tp2_lanes.zig");
    _ = @import("tp2_draft_load.zig");
    _ = @import("tp2_draft.zig");
}
