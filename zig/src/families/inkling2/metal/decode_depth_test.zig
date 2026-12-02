const std = @import("std");
const d = @import("decode_depth.zig");
const p = @import("attention_plan.zig");
const t = std.testing;

test "depth decode keeps 2K on main and shares one stage among three heads at depth" {
    const l = p.Layer.global(65536);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 2047 }, l, 1, 64) == null);
    for ([_]u32{ 8191, 8192, 16383, 16384, 32767, 65535 }) |pos| {
        const stride = p.slotsFor(l, @as(usize, pos) + 1);
        const got = d.select(.{ .rows = 1, .last_pos = pos }, l, stride, 64).?;
        try t.expectEqual([3]u32{ 1, 8, pos / 1024 + 1 }, got.raw_grid);
        try t.expectEqual([3]u32{ 24, 1, 1 }, got.fold_grid);
        try t.expectEqual(stride * 16, got.raw_stride);
        try t.expect(got.raw_stride <= 64 and got.active_subs <= got.raw_stride);
    }
}

test "depth decode refuses insufficient storage and leaves every other route unchanged" {
    const r = p.Rows{ .rows = 1, .last_pos = 16384 };
    const l = p.Layer.global(131072);
    try t.expect(d.select(r, l, 2, 31) == null);
    try t.expect(d.select(r, l, 1, 64) == null);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 65536 }, l, 5, 64) == null);
    try t.expect(d.select(.{ .rows = 2, .last_pos = 16384 }, l, 2, 64) == null);
    try t.expect(d.select(.{ .rows = 1, .last_pos = 16384, .streams = 2 }, l, 2, 64) == null);
    try t.expect(d.select(.{ .rows = 1, .heads = 12, .kv_heads = 4, .last_pos = 16384 }, l, 2, 64) == null);
    try t.expect(d.select(r, p.Layer.sliding(1024, 1), 5, 64) == null);
}

test "depth raw tiles match main's subchunk boundaries and in-place folds cannot overwrite unread states" {
    for (0..65536) |pos_| {
        const pos: u32 = @intCast(pos_);
        const stride = pos / p.global_chunk + 1;
        const got = d.geometry(pos, stride, 64).?;
        var visited: u32 = 0;
        for (0..got.original_chunks) |c_| {
            const c: u32 = @intCast(c_);
            const last: u32 = @min(@as(u32, 15), (pos - c * p.global_chunk) / 1024);
            for (0..last + 1) |u_| {
                const u: u32 = @intCast(u_);
                try t.expectEqual(visited * 1024, c * p.global_chunk + u * 1024);
                try t.expect(c <= c * 16 + u);
                visited += 1;
            }
            try t.expect(c < (c + 1) * 16);
        }
        try t.expectEqual(got.active_subs, visited);
    }
}
