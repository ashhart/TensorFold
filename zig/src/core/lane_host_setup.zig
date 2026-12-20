//! Shared startup helpers for lane-host adapters: host RAM query, env lookup, prompt cache wiring, and start.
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

/// Read an environment variable as a slice, or null when unset.
pub fn envSpan(name: [:0]const u8) ?[]const u8 {
    return sys.environment.rawText(name);
}

/// Convert an optional `--prompt-cache-gib` value to bytes, falling back to `default_bytes`.
pub fn cacheCap(prompt_cache_gib: ?f64, default_bytes: u64) u64 {
    return if (prompt_cache_gib) |g| @intFromFloat(g * (1 << 30)) else default_bytes;
}

/// Initialize and attach `h.cache`, `h.host.cache`, `h.host.info_.prompt_cache`, and `h.metal.room` when `cap > 0`.
pub fn attachPromptCache(
    comptime Host: type,
    h: *Host,
    gpa: std.mem.Allocator,
    cap: u64,
    room_budget: u64,
    rules: api.prompt_cache.Rules,
) void {
    h.cache = null;
    h.cache_cap = cap;
    if (h.cache_cap == 0) return;
    const M = @TypeOf(h.metal.*);
    h.cache = api.prompt_cache.Store.init(
        gpa,
        .{
            .ptr = h.metal,
            .vtable = &.{
                .bytes = M.snapBytes,
                .save = M.snapSave,
                .restore = M.snapRestore,
                .drop = M.snapDrop,
            },
        },
        rules,
        @min(h.cache_cap, room_budget),
    );
    h.host.cache = &h.cache.?;
    h.host.info_.prompt_cache = true;
    h.metal.room = .{ .ctx = h, .fit = cache_room.fit(Host) };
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
