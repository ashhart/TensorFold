//! Native Inkling 2 DFlash 2 setup, --drafter-bits validation, and prompt-cache eviction tests.
const std = @import("std");
const api = @import("engine_api");
const ink = @import("inkling2.zig");
const st = @import("../families/inkling2/metal/state.zig");
const dflash2 = @import("../families/inkling2/metal/dflash2.zig");
const dflash2_state = @import("../families/inkling2/metal/dflash2_state.zig");
const snapshot = @import("../families/inkling2/metal/snapshot.zig");

test "Inkling native open refuses unsupported --drafter-bits before loading" {
    var problem: []const u8 = "not published";
    for ([_]u8{ 1, 2, 8 }) |bits| {
        const o: api.Open = .{ .dir = "unused", .model_type = "inkling2_loop", .drafter = "unused", .drafter_bits = bits };
        try std.testing.expect((try ink.open(std.testing.allocator, std.testing.allocator, std.testing.io, o, &problem)) == null);
        try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter-bits") != null);
    }
    try std.testing.expect(ink.refusal(.{ .dir = "unused", .model_type = "inkling2_loop", .drafter = "unused", .drafter_bits = 0 }) == null);
    try std.testing.expect(ink.refusal(.{ .dir = "unused", .model_type = "inkling2_loop", .drafter = "unused", .drafter_bits = 4 }) == null);
    try std.testing.expect(ink.refusal(.{ .dir = "unused", .model_type = "inkling2_loop", .drafts = false, .drafter = "unused", .drafter_bits = 8 }) == null);
}

test "Inkling native DFlash2 reservation, prompt_cache_gib bounds, and fitCache eviction" {
    const df: ink.AttachedDrafter = .{ .dflash2 = undefined };
    try std.testing.expectEqual(dflash2.streamBytes(), df.streamFixed());
    try std.testing.expectEqual(@as(u64, 0), df.streamToken());
    try std.testing.expectEqual(@as(u64, 0), df.sharedToken());
    try std.testing.expectEqual(4 * dflash2.streamBytes(), df.reservedBytes(4, 16384));

    const budget = 2 * st.cacheBytes(128) + 2 * df.streamFixed();
    try std.testing.expectEqual(@as(usize, 128), ink.longest(budget, 256, 2, df.streamFixed(), df.streamToken(), df.sharedToken()));
    try std.testing.expectEqual(@as(u64, 0), ink.promptCacheCap(0, budget));
    try std.testing.expectEqual(@as(u64, 2 << 30), ink.promptCacheCap(2.0, budget));
    try std.testing.expectEqual(budget, ink.promptCacheCap(null, budget));

    const SnapMock = struct {
        dropped: usize = 0,
        fn bytes(_: *anyopaque, at: u32) u64 {
            return snapshot.bytes(at) + dflash2_state.Snap.bytes(at);
        }
        fn save(ptr: *anyopaque, _: ?*anyopaque, _: u32) anyerror!*anyopaque {
            return ptr;
        }
        fn restore(_: *anyopaque, _: ?*anyopaque, _: *anyopaque) anyerror!void {}
        fn drop(ptr: *anyopaque, _: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            self.dropped += 1;
        }
    };
    var mock: SnapMock = .{};
    const snap_128 = SnapMock.bytes(&mock, 128);
    const snap_256 = SnapMock.bytes(&mock, 256);
    var host: ink.Host = undefined;
    host.cache_cap = snap_128 + snap_256;
    const rules: api.prompt_cache.Rules = .{ .lookahead = 0, .planned = true, .grid = st.prompt_rows, .min_prompt = 0 };
    host.cache = api.prompt_cache.Store.init(std.testing.allocator, .{
        .ptr = &mock,
        .vtable = &.{ .bytes = SnapMock.bytes, .save = SnapMock.save, .restore = SnapMock.restore, .drop = SnapMock.drop },
    }, rules, host.cache_cap);
    defer host.cache.?.deinit();

    var p1: [192]u32 = undefined;
    var p2: [320]u32 = undefined;
    for (&p1, 0..) |*t, i| t.* = @intCast(i + 1);
    for (&p2, 0..) |*t, i| t.* = @intCast(i + 1000);
    try std.testing.expect(host.cache.?.keep(&p1, 128, null, &.{}, &.{}));
    try std.testing.expect(host.cache.?.keep(&p2, 256, null, &.{}, &.{}));
    try std.testing.expectEqual(snap_128 + snap_256, host.cache.?.held);

    // Tightening available budget triggers fitCache eviction and calls snapDrop cleanly.
    api.cache_room.fit(ink.Host)(&host, snap_256, null, &.{});
    try std.testing.expectEqual(@as(usize, 1), mock.dropped);
    try std.testing.expect(host.cache.?.held <= snap_256);
}
