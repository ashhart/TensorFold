//! Shared prompt-cache room callback and host-store regression fixtures for budgeted native lane hosts.
const std = @import("std");
const prompt_cache = @import("prompt_cache.zig");

/// Callback signature matching `metal.Room.fit`.
pub const FitFn = *const fn (*anyopaque, u64, ?*anyopaque, []const u32) void;

/// Shrinks `Host.cache` to at most `@min(cache_cap, bytes)`, evicting least valuable entries before `restoring`.
pub fn fit(comptime Host: type) FitFn {
    return struct {
        fn call(ctx: *anyopaque, bytes: u64, restoring: ?*anyopaque, prompt: []const u32) void {
            const h: *Host = @ptrCast(@alignCast(ctx));
            const store = if (h.cache) |*owned| owned else return;
            store.budget = @min(h.cache_cap, bytes);
            const Left = struct {
                s: *const prompt_cache.Store,
                pub fn fits(l: @This()) bool {
                    return l.s.held <= l.s.budget;
                }
            };
            _ = store.giveBack(restoring, prompt, Left{ .s = store });
        }
    }.call;
}

const Fixture = struct {
    live: usize = 0,
    fn bytes(_: *anyopaque, at: u32) u64 {
        return 100 + at;
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) !prompt_cache.Saved {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        const held = try std.testing.allocator.create(u32);
        held.* = at;
        self.live += 1;
        return held;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: prompt_cache.Saved) !void {}
    fn drop(ptr: *anyopaque, saved: prompt_cache.Saved) void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        std.testing.allocator.destroy(@as(*u32, @ptrCast(@alignCast(saved))));
        self.live -= 1;
    }
    fn snapshots(self: *@This()) prompt_cache.Snapshots {
        return .{ .ptr = self, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
};

/// Verifies the callback mutates the host's owned store and clamps `budget` to `cache_cap`.
pub fn expectUpdatesOwnedStore(comptime Host: type) !void {
    var f: Fixture = .{};
    var h: Host = undefined;
    h.cache_cap = 500;
    h.cache = prompt_cache.Store.init(std.testing.allocator, f.snapshots(), .{ .min_prompt = 0 }, 500);
    defer h.cache.?.deinit();
    const fitCache = fit(Host);
    fitCache(&h, 200, null, &.{});
    try std.testing.expectEqual(@as(u64, 200), h.cache.?.budget);
    fitCache(&h, 800, null, &.{});
    try std.testing.expectEqual(@as(u64, 500), h.cache.?.budget);
}

/// Verifies the callback evicts non-restored entries while preserving the restored snapshot handle.
pub fn expectEvictsAndPreservesRestored(comptime Host: type) !void {
    var f: Fixture = .{};
    var h: Host = undefined;
    h.cache_cap = 1000;
    h.cache = prompt_cache.Store.init(std.testing.allocator, f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer h.cache.?.deinit();
    const store = &h.cache.?;
    try std.testing.expect(store.keep(&.{ 1, 1, 1, 1, 9 }, 4, null, &.{}, &.{}));
    try std.testing.expect(store.keep(&.{ 2, 2, 2, 2, 2, 2, 9 }, 6, null, &.{}, &.{}));
    try std.testing.expectEqual(@as(u64, 210), store.held);
    const kept = store.entries.items[0].saved;
    const fitCache = fit(Host);
    fitCache(&h, 110, kept, &.{ 1, 1, 1, 1, 9 });
    try std.testing.expectEqual(@as(u64, 110), store.budget);
    try std.testing.expectEqual(@as(u64, 104), store.held);
    try std.testing.expectEqual(@as(usize, 1), store.entries.items.len);
    try std.testing.expect(store.entries.items[0].saved == kept);
    try std.testing.expectEqual(@as(usize, 1), f.live);
    try std.testing.expectEqual(@as(u64, 1), store.counts.evicted);
    fitCache(&h, 110, kept, &.{ 1, 1, 1, 1, 9 });
    try std.testing.expectEqual(@as(u64, 1), store.counts.evicted);
    fitCache(&h, 0, null, &.{});
    try std.testing.expectEqual(@as(u64, 0), store.held);
    try std.testing.expectEqual(@as(usize, 0), store.entries.items.len);
    try std.testing.expectEqual(@as(usize, 0), f.live);
    try std.testing.expectEqual(@as(u64, 2), store.counts.evicted);
}

/// Verifies calling the callback with `cache == null` is a safe no-op.
pub fn expectNoConfiguredCache(comptime Host: type) !void {
    var h: Host = undefined;
    h.cache = null;
    fit(Host)(&h, 0, null, &.{});
    try std.testing.expect(h.cache == null);
}

const FakeHost = struct {
    cache: ?prompt_cache.Store = null,
    cache_cap: u64 = 0,
};

test "cache room: callback updates owned store, evicts, and tolerates null cache" {
    try expectUpdatesOwnedStore(FakeHost);
    try expectEvictsAndPreservesRestored(FakeHost);
    try expectNoConfiguredCache(FakeHost);
}
