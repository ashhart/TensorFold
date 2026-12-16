//! HotBP's expert bytes against the pack's EXL3 parts: core/exl3_layout.zig rank slices under names.zig splits.
const std = @import("std");
const exl3 = @import("core").exl3_layout;
const names = @import("names.zig");
const hotbp = @import("hotbp.zig");
const partition = @import("partition.zig");
const t = std.testing;

/// One expert's bytes on `rank` as the loader slices them: each projection's Group part, summed.
fn partBytes(g: hotbp.Geometry, words: [hotbp.projections]u16, rank: u32) !u64 {
    var sum: u64 = 0;
    for (std.enums.values(names.ExpertProj), words) |p, w| {
        const kn: [2]u32 = if (p == .w2) .{ g.width, g.hidden } else .{ g.hidden, g.width };
        const group = try exl3.Group.fromShape(&.{ kn[0] / 16, kn[1] / 16, w });
        sum += (try group.part(p.split(), rank, g.world)).bytes();
    }
    return sum;
}

test "HotBP layout: expert bytes equal the pack's EXL3 parts on every rank, at every width" {
    for ([_][2]u32{ .{ 5120, 2304 }, .{ 256, 256 }, .{ 1024, 768 }, .{ 128, 48 }, .{ 5120, 2320 } }) |hw| for ([_]u32{ 1, 2, 3, 6 }) |world| {
        const g: hotbp.Geometry = .{ .hidden = hw[0], .width = hw[1], .experts = 384, .k = 6, .world = world };
        if (hw[1] % (world * 128) != 0) {
            try t.expectError(error.HotBPShape, g.expertBytes(@splat(32)));
            try t.expectError(error.SplitNotOnBlocks, partBytes(g, @splat(32), 0));
            if (hw[1] % 128 != 0) try t.expectError(error.SplitNotOnBlocks, partition.share(hw[1], 0, world));
            continue;
        }
        var w: u16 = 16;
        while (w <= 128) : (w += 8) for (0..world) |rank| {
            const mixed: [hotbp.projections]u16 = .{ w, 16 + (w + 8) % 120, 128 - (w - 16) };
            try t.expectEqual(try partBytes(g, @splat(w), @intCast(rank)), try g.expertBytes(@splat(w)));
            try t.expectEqual(try partBytes(g, mixed, @intCast(rank)), try g.expertBytes(mixed));
        };
    };
}
