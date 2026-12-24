//! Shared startup helpers for lane-host adapters: host RAM query, prompt-cache wiring, and start.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const api = @import("engine_api.zig");
const cache_room = @import("cache_room.zig");

/// Physical host memory in bytes (`hw.memsize` on Darwin), or 0 when unavailable.
pub fn hostRamBytes() u64 {
    var ram: u64 = 0;
    if (comptime builtin.os.tag.isDarwin()) {
        var len: usize = @sizeOf(u64);
        if (sys.sysctlByName("hw.memsize", &ram, &len, null, 0) != 0) ram = 0;
    }
    return ram;
}

/// Convert an optional `--prompt-cache-gib` value to bytes, falling back to `default_bytes`.
pub fn cacheCap(prompt_cache_gib: ?f64, default_bytes: u64) u64 {
    return if (prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else default_bytes;
}

/// Attach prompt cache with a caller-supplied snapshot vtable when `h.cache_cap > 0`.
pub fn attachPromptCacheWithVtable(
    comptime Host: type,
    h: *Host,
    gpa: std.mem.Allocator,
    room_budget: u64,
    vtable: *const api.prompt_cache.Snapshots.VTable,
    rules: api.prompt_cache.Rules,
) void {
    if (h.cache_cap == 0) return;
    h.cache = api.prompt_cache.Store.init(
        gpa,
        .{ .ptr = h.metal, .vtable = vtable },
        rules,
        @min(h.cache_cap, room_budget),
    );
    h.host.cache = &h.cache.?;
    h.host.info_.prompt_cache = true;
    h.metal.room = .{ .ctx = h, .fit = cache_room.fit(Host) };
}

/// Attach prompt cache and room callback when `h.cache_cap > 0` (caller sets `h.cache` and `h.cache_cap`).
pub fn attachPromptCache(
    comptime Host: type,
    h: *Host,
    gpa: std.mem.Allocator,
    room_budget: u64,
    rules: api.prompt_cache.Rules,
) void {
    const M = @TypeOf(h.metal.*);
    const VTable = api.prompt_cache.Snapshots.VTable;
    const Static = struct {
        const table: VTable = .{
            .bytes = M.snapBytes,
            .save = M.snapSave,
            .restore = M.snapRestore,
            .drop = M.snapDrop,
        };
    };
    attachPromptCacheWithVtable(Host, h, gpa, room_budget, &Static.table, rules);
}

/// Wire `h.warm`'s keepalive ticker, start `h.host`, and return the opened engine handle.
pub fn start(h: anytype, close_fn: *const fn (*anyopaque) void) !api.Opened {
    h.host.keepalive_target = .{ .ctx = &h.warm, .tick = @TypeOf(h.warm).tick };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = close_fn, .ctx = h };
}

test "lane_host_setup: cacheCap uses override or default bytes" {
    try std.testing.expectEqual(@as(u64, 1234), cacheCap(null, 1234));
    try std.testing.expectEqual(@as(u64, 0), cacheCap(0.0, 1234));
    try std.testing.expectEqual(@as(u64, 2 << 30), cacheCap(2.0, 1234));
}

test "lane_host_setup: attachPromptCacheWithVtable respects cap, custom vtable, rules, and room" {
    const FakeMetal = struct {
        room: struct { ctx: ?*anyopaque = null, fit: ?cache_room.FitFn = null } = .{},
        fn snapBytes(_: *anyopaque, at: u32) u64 {
            return @as(u64, at) * 4;
        }
        fn snapSave(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
            return @ptrFromInt(16);
        }
        fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
        fn snapDrop(_: *anyopaque, _: api.prompt_cache.Saved) void {}
        fn snapSplice(_: *anyopaque, s: api.prompt_cache.Saved, _: []const api.prompt_cache.splice.Hole) anyerror!api.prompt_cache.Saved {
            return s;
        }
        fn used(_: *const @This()) u64 {
            return 0;
        }
    };
    const FakeHost = struct {
        metal: *FakeMetal,
        cache: ?api.prompt_cache.Store = null,
        cache_cap: u64 = 0,
        host: struct {
            cache: ?*api.prompt_cache.Store = null,
            info_: struct { prompt_cache: bool = false } = .{},
        } = .{},
    };

    var m: FakeMetal = .{};
    const VTable = api.prompt_cache.Snapshots.VTable;
    const spliced_vt: VTable = .{
        .bytes = FakeMetal.snapBytes,
        .save = FakeMetal.snapSave,
        .restore = FakeMetal.snapRestore,
        .drop = FakeMetal.snapDrop,
        .splice = FakeMetal.snapSplice,
    };
    const splice_rules: api.prompt_cache.Rules = .{
        .lookahead = 0,
        .planned = true,
        .grid = 256,
        .min_prompt = 0,
        .splice_min_tail = api.prompt_cache.splice.inkling2_min_tail,
        .splice_zero_test = true,
    };

    // cache_cap == 0 is a no-op.
    var h0: FakeHost = .{ .metal = &m, .cache_cap = 0 };
    attachPromptCacheWithVtable(FakeHost, &h0, std.testing.allocator, 4096, &spliced_vt, splice_rules);
    try std.testing.expect(h0.cache == null);
    try std.testing.expect(h0.host.cache == null);
    try std.testing.expect(!h0.host.info_.prompt_cache);

    // cache_cap > 0 wires custom vtable, splice rules, min(cap, room_budget), and room callback.
    var h1: FakeHost = .{ .metal = &m, .cache_cap = 8192 };
    attachPromptCacheWithVtable(FakeHost, &h1, std.testing.allocator, 4096, &spliced_vt, splice_rules);
    defer if (h1.cache) |*c| c.deinit();
    try std.testing.expect(h1.cache != null);
    try std.testing.expectEqual(&h1.cache.?, h1.host.cache.?);
    try std.testing.expect(h1.host.info_.prompt_cache);
    try std.testing.expectEqual(@as(u64, 4096), h1.cache.?.budget);
    try std.testing.expectEqual(&spliced_vt, h1.cache.?.family.vtable);
    try std.testing.expectEqual(api.prompt_cache.splice.inkling2_min_tail, h1.cache.?.rules.splice_min_tail);
    try std.testing.expect(h1.cache.?.rules.splice_zero_test);
    try std.testing.expect(h1.metal.room.ctx != null);
}
