const std = @import("std");
const mtl = @import("metal");
const oqh = @import("oqh.zig");

pub fn check() !void {
    const d = try mtl.Device.init();
    defer d.deinit();
    const q = try d.queue();
    defer q.deinit();
    var p = try oqh.Pipelines.load(d);
    defer p.deinit();
    const buf = try d.buffer(265000, 0);
    defer buf.deinit();
    const ids = buf.slice(u32, 24576);
    const dst = buf.slice(u32, 65000)[25000..];
    for ([_]u32{ 1, 12, 13, 14, 15, 16, 383, 384, 385, 511, 512, 513, 1536, 4608, 4992, 13374, 24576 }) |n| {
        for ([_]u32{ 4, 16 }) |tile| {
            for (0..4) |mode| {
                for (ids[0..n], 0..) |*v, i| v.* = switch (mode) {
                    0 => 383,
                    1 => @intCast(i % 384),
                    3 => if (i % 2 == 0) 384 else std.math.maxInt(u32),
                    else => @intCast((i * 73 + i / 13) % 384),
                };
                const split = if (tile == 16) @min(n / 13, (n + 1152) / 16) * 16 else 0;
                const end = split + @min((n + 1155) / 4 * 4, if (tile == 16) @as(u32, 4608) else n + 1155);
                @memset(dst[0 .. end + 1], 0xdeadbeef);
                const cb = q.commandBuffer();
                const e = cb.compute(.concurrent);
                e.setPipeline(p.tiles);
                e.setBuffer(buf, 0, 0);
                e.setBuffer(buf, 100000, 1);
                e.setValue(n, 2);
                e.setValue(tile, 3);
                e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));
                e.end();
                cb.commit();
                try cb.waitWithin(15000);
                try std.testing.expect(cb.status() == .completed);
                var seen: [24576]bool = @splat(false);
                for (dst[0..end], 0..) |v, i| {
                    if (v == n) continue;
                    try std.testing.expect(v < n and !seen[v]);
                    seen[v] = true;
                    const stride: usize = if (i < split) 16 else 4;
                    const first = dst[i - i % stride];
                    if (i < split) try std.testing.expect(dst[i - i % stride + 12] < n);
                    if (tile == 16 and mode == 0 and n <= 16) try std.testing.expect((i < split) == (n >= 13));
                    try std.testing.expect(first < n and ids[first] == ids[v]);
                }
                try std.testing.expect(std.mem.allEqual(bool, seen[0..n], mode != 3));
                try std.testing.expectEqual(@as(u32, 0xdeadbeef), dst[end]);
            }
        }
    }
}
