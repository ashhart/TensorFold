//! --record's Qwen readback: the tap list it accepts, a drafter's list beside it, and the host row layout.
const std = @import("std");
const host = @import("cuda_record_host.zig");
const E = @import("cuda_engine.zig");
const cache_mod = @import("cuda_cache.zig");
const prefill = @import("cuda_prefill.zig");
const lanes = @import("lanes");

const FakeEngine = struct {
    taps: [40]u32 = undefined,
    n_taps: usize = 0,
    pub fn setTaps(e: *FakeEngine, taps: []const u32) !void {
        if (taps.len > e.taps.len) return error.TooManyTaps;
        @memcpy(e.taps[0..taps.len], taps);
        e.n_taps = taps.len;
    }
    fn tapRows(_: *FakeEngine) usize {
        return 64;
    }
};

const Caches = struct {
    n: usize = 0,
    pub fn count(c: *const Caches) usize {
        return c.n;
    }
};

const Pool = struct {
    items: []const u32 = &.{},
};

const Fake = struct {
    e: *FakeEngine,
    caches: Caches = .{},
    pool: Pool = .{},
    draft: ?*u32 = null,
    mtp: ?*u32 = null,
    record_taps: []const u32 = &.{},
    record_on: bool = false,
    record_requested: bool = false,
};

test "a lens layer list above eight is prepared as the taps" {
    const list = try std.testing.allocator.alloc(u32, 23);
    defer std.testing.allocator.free(list);
    for (list, 0..) |*layer, i| layer.* = @intCast(i);
    var engine: FakeEngine = .{};
    var fake: Fake = .{ .e = &engine, .record_requested = true };
    try host.prepare(&fake, list);
    try std.testing.expect(fake.record_on);
    try std.testing.expectEqualSlices(u32, list, fake.record_taps);
    try std.testing.expectEqualSlices(u32, list, engine.taps[0..engine.n_taps]);
}

test "a drafter's own list stays first; the recorder must name the same layers" {
    var engine: FakeEngine = .{};
    var fake: Fake = .{ .e = &engine, .draft = @ptrFromInt(@alignOf(u32)) };
    const drafter = [_]u32{ 5, 19 };
    try host.prepare(&fake, &drafter);
    try std.testing.expect(!fake.record_on);
    fake.record_requested = true;
    try host.prepare(&fake, &drafter);
    try std.testing.expect(fake.record_on);
    try std.testing.expectError(error.RecordTapsDifferFromDrafter, host.prepare(&fake, &.{ 5, 19, 22 }));
}

test "matching taps arm recording after streams are reserved; different taps still refuse" {
    const list = [_]u32{ 5, 19 };
    var engine: FakeEngine = .{};
    @memcpy(engine.taps[0..list.len], &list);
    engine.n_taps = list.len;
    var fake: Fake = .{ .e = &engine, .record_requested = true, .caches = .{ .n = 1 }, .pool = .{ .items = &.{0} } };
    try host.prepare(&fake, &list);
    try std.testing.expect(fake.record_on);
    try std.testing.expectError(error.TapsAfterStreams, host.prepare(&fake, &.{ 5, 19, 22 }));
}

test "a ring shorter than the prompt refuses wrapped rows instead of recording overwritten slots" {
    try std.testing.expect(!host.holds(10, 0, 10, 4));
    try std.testing.expect(host.holds(10, 6, 4, 4));
}

test "a tree keep leaves the target's tap ring to the drafter, without in-place compaction" {
    try std.testing.expect(!@hasDecl(cache_mod.Cache, "tapMove"));
}

test "a tree keep records path rows [0, 2, 3], never compacted rows [0, 1, 2]" {
    const path = [_]u32{ 0, 2, 3 };
    try std.testing.expectEqual(@as(u64, 10), lanes.recorder.keptRow(10, &path, 0));
    try std.testing.expectEqual(@as(u64, 12), lanes.recorder.keptRow(10, &path, 1));
    try std.testing.expectEqual(@as(u64, 13), lanes.recorder.keptRow(10, &path, 2));
}

test "MTP prompt-tap skipping is off while recording and unchanged otherwise" {
    try std.testing.expect(!prefill.mtpPromptTaps(true, true));
    try std.testing.expect(prefill.mtpPromptTaps(true, false));
    try std.testing.expect(!prefill.mtpPromptTaps(false, false));
}

test "a host readback row is every lens tap, tap-major inside each row" {
    try std.testing.expectEqual(@as(usize, 23 * 8 * 2), host.rowBytes(23, 8));
    try std.testing.expectEqual(@as(usize, (2 * 5 + 3) * 6), host.hostOffset(2, 3, 5, 6));
    try std.testing.expectEqual(@as(usize, 0), host.hostOffset(0, 0, 5, 6));
}

test "the engine's tap store is not capped at eight or sixty-four" {
    var e: E.Engine = undefined;
    e.gpa = std.testing.allocator;
    e.n_taps = 0;
    e.g = undefined;
    e.g.layers = 128;
    e.g.whole = 0;
    e.g.loop = null;
    const list = try std.testing.allocator.alloc(u32, 80);
    defer std.testing.allocator.free(list);
    for (list, 0..) |*layer, i| layer.* = @intCast(i);
    try e.setTaps(list);
    try std.testing.expectEqual(@as(usize, 80), e.n_taps);
    try std.testing.expectEqualSlices(u32, list, e.taps[0..e.n_taps]);
    try std.testing.expectError(error.BadTap, e.setTaps(&.{128}));
}
