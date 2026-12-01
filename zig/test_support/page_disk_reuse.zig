//! Persisted page-only fixture uses the real radix store and page-tier worker with the caller's codec.
const std = @import("std");
const core = @import("core");
const radix = @import("engine_api").prompt_radix;
const disk = radix.PageDisk;
const t = std.testing;
const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
const NoState = struct {
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 0;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, _: u32) !radix.Saved {
        return error.NoState;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: radix.Saved) !void {
        return error.NoState;
    }
    fn drop(_: *anyopaque, _: radix.Saved) void {
        unreachable;
    }
};
pub fn check(root: []const u8, identity: disk.Identity, codec: disk.Codec, pool: *core.kv_pool.Pool, save: bool, expected: u32) !void {
    var state: u8 = 0;
    const family: radix.Snapshots = .{ .ptr = &state, .vtable = &.{ .bytes = NoState.bytes, .save = NoState.save, .restore = NoState.restore, .drop = NoState.drop } };
    var store = try radix.Store.initGroups(t.allocator, family, radix.pagesOf(core.kv_pool.Pool, pool, codec.page_bytes), .{ .page = 4, .grid = 4, .planned = true, .min_gap = 0 }, .{ .legacy = false }, null);
    defer store.deinit();
    store.limit(.{ .pages = 8 });
    const tier = try disk.Tier.open(&store, root, identity, codec, .{ .cap = 1 << 26, .daily = 1 << 27, .floor = 0, .staging = 1 << 20, .reads = 1 << 20 });
    const q = radix.Query.of(&prompt);
    if (save) {
        var ids: [4]u32 = undefined;
        try t.expect(pool.hold(&ids));
        defer for (ids) |id| pool.release(id);
        var path: [4]u32 = undefined;
        try t.expect(store.keep(q, 16, null, &ids, &path).held);
        const until = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
        while (true) {
            tier.flush();
            if (tier.pending.items.len == 0 and tier.worker.idle()) {
                tier.flush();
                break;
            }
            if (std.Io.Clock.awake.now(t.io).toNanoseconds() > until) return error.DiskTimeout;
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
    } else {
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(t.allocator);
        defer for (adopt.items) |id| pool.release(id);
        const plan = try store.begin(t.allocator, q, 0, &.{}, null, &adopt);
        defer plan.deinit(t.allocator);
        try t.expectEqual(expected, plan.from);
        try t.expectEqual(@as(u64, @intFromBool(expected != 0)), tier.counts.restored);
        if (expected != 0) for (adopt.items) |id| {
            var bytes: [32]u8 = undefined;
            try codec.read_page(codec.ctx, id, &bytes);
            try t.expectEqualSlices(u8, &(@as([16]u8, @splat(0xA0))), bytes[0..16]);
            try t.expectEqualSlices(u8, &(@as([16]u8, @splat(0xA1))), bytes[16..32]);
        };
        if (expected == 0) try t.expectEqual(@as(usize, 0), adopt.items.len);
    }
}
