//! #1594 step 2b under a cache salt: a salted repeat weighs a pull against its own tenant's states, keeping on or off.
const std = @import("std");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const fixture = @import("lane_remote_test.zig");
const Kept = fixture.Kept;
const Peer = fixture.Peer;
const six = fixture.six;
const t = std.testing;

var none: u8 = 0;

test "remote prefix salted: a repeat resumes its tenant's deeper state and starts no pull, with keeping on or off" {
    for ([_]bool{ false, true }) |keep| {
        var store = pc.Store.init(t.allocator, .{ .ptr = &none, .vtable = &.{ .bytes = Kept.bytes, .save = Kept.save, .restore = Kept.restore, .drop = Kept.drop } }, .{ .min_prompt = 0 }, 1 << 20);
        defer store.deinit();
        const salted: api.Request = .{ .prompt = &six, .max_tokens = 2, .history_len = 5, .salted = true, .cache_salt = 7 };
        var local: Peer = .{ .at = 0 }; // the first turn has no remote prefix: its own pass keeps 5 under salt 7
        defer local.kept.deinit(t.allocator);
        const first = try fixture.runKeep(&local, &salted, null, &store, .{ .keep = keep });
        try t.expect(!first.remote);
        try t.expectEqual(@as(u64, 1), store.counts.kept);
        var peer: Peer = .{ .at = 4 };
        defer peer.kept.deinit(t.allocator);
        const repeat = try fixture.runKeep(&peer, &salted, null, &store, .{ .keep = keep });
        try t.expect(repeat.restoring and !repeat.remote);
        try t.expectEqual(@as(u32, 5), repeat.at); // its own state, not the shorter remote prefix
        try t.expectEqual(@as(u32, 0), peer.fills); // and no pull that state already beats
        try fixture.unborrowed(&store);
        var other: Peer = .{ .at = 4 };
        defer other.kept.deinit(t.allocator);
        const unsalted = try fixture.runKeep(&other, &.{ .prompt = &six, .max_tokens = 2, .history_len = 5 }, null, &store, .{ .keep = keep });
        try t.expect(unsalted.restoring and unsalted.remote and unsalted.at == 4); // salt 7's state is not this request's
        try t.expectEqual(@as(u32, 1), other.fills);
    }
}
