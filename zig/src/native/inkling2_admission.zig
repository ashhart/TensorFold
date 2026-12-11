//! Inkling context first, then complete stream caches within the same memory allowance.
const std = @import("std");
const st = @import("../families/inkling2/metal/state.zig");
const api = @import("engine_api");
pub fn contextStateBytes(window: usize, streams: u64, draft_fixed: u64, draft_token: u64, draft_shared_token: u64) u64 {
    const tokens: u64 = @intCast(window);
    return streams * (st.cacheBytes(window) + draft_fixed + draft_token * tokens) + draft_shared_token * tokens;
}

pub fn longest(bytes: u64, most: u32, streams: u64, draft_fixed: u64, draft_token: u64, draft_shared_token: u64) usize {
    if (streams == 0 or contextStateBytes(1, streams, draft_fixed, draft_token, draft_shared_token) > bytes) return 0;
    var lo: usize = 1;
    var hi: usize = most;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (contextStateBytes(mid, streams, draft_fixed, draft_token, draft_shared_token) <= bytes) lo = mid else hi = mid - 1;
    }
    return lo;
}

pub const Plan = struct { streams: u64, window: i64, fits: usize };
pub fn plan(bytes: u64, most: u32, o: api.Open, draft_fixed: u64, draft_token: u64, shared: u64) Plan {
    const requested: u64 = @max(1, o.lanes);
    // Automatic omitted context keeps the former one-target and eight-drafter price before fitting full caches.
    const default_streams = if (o.lanes_fixed) requested else 1;
    const draft_count = if (o.lanes_fixed) 1 else @min(requested, 8);
    const default_window = longest(bytes, most, default_streams, draft_count * draft_fixed, draft_count * draft_token, shared);
    const window: i64 = o.context orelse @intCast(default_window);
    const at: usize = if (window >= 1 and window <= most) @intCast(window) else 1;
    const streams = @import("automatic_lanes").fitting(bytes, 0, at, requested, o.lanes_fixed, st.cacheBytes(at) + draft_fixed, draft_token, shared);
    return .{ .streams = streams, .window = window, .fits = longest(bytes, most, streams, draft_fixed, draft_token, shared) };
}

test "Inkling native automatic admission preserves the omitted context before fitting streams" {
    const bytes: u64 = 2 << 30;
    const expected = longest(bytes, 32768, 1, 0, 0, 0);
    const p = plan(bytes, 32768, .{ .dir = "", .model_type = "inkling2_loop", .lanes = 64 }, 0, 0, 0);
    try std.testing.expectEqual(@as(i64, @intCast(expected)), p.window);
    try std.testing.expectEqual(@as(i64, 32768), p.window);
    try std.testing.expectEqual(@as(u64, 1), p.streams);
    const explicit = plan(bytes, 32768, .{ .dir = "", .model_type = "inkling2_loop", .lanes = 8, .lanes_fixed = true, .context = 128 }, 0, 0, 0);
    try std.testing.expectEqual(@as(u64, 8), explicit.streams);
    try std.testing.expectEqual(@as(i64, 128), explicit.window);
    try std.testing.expect(explicit.fits < 128);
}

test "Inkling native automatic admission prices every target cache" {
    const target = st.cacheBytes(128);
    const budget = 8 * target;
    const automatic = @import("automatic_lanes").fitting(budget, 0, 128, 64, false, target, 0, 0);
    try std.testing.expectEqual(@as(u64, 8), automatic);
    try std.testing.expectEqual(budget, contextStateBytes(128, automatic, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 128), longest(budget, 256, 8, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 0), longest(budget, 256, 9, 0, 0, 0));
    const explicit = @import("automatic_lanes").fitting(budget, 0, 128, 64, true, target, 0, 0);
    try std.testing.expectEqual(@as(u64, 64), explicit);
    try std.testing.expectEqual(@as(usize, 0), longest(budget, 256, explicit, 0, 0, 0));
    const none = @import("automatic_lanes").fitting(st.cacheBytes(1) - 1, 0, 128, 64, false, target, 0, 0);
    try std.testing.expectEqual(@as(u64, 1), none);
    try std.testing.expectEqual(@as(usize, 0), longest(st.cacheBytes(1) - 1, 256, none, 0, 0, 0));
}

test "Inkling native automatic omitted context retains the previous default drafter reservation" {
    const window = 32768;
    const budget = st.cacheBytes(window) + 8 * (1234 + 3 * window) + 5 * window;
    const p = plan(budget, 65536, .{ .dir = "", .model_type = "inkling2_loop", .lanes = 64 }, 1234, 3, 5);
    try std.testing.expectEqual(@as(i64, window), p.window);
    try std.testing.expectEqual(@as(u64, 1), p.streams);
}
