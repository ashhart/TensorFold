//! What a MiniMax-M3 load may hold: weights, scratch and every stream's caches under a limit set below the panic line.
const std = @import("std");
const cfg = @import("config.zig");
const st = @import("state.zig");
const load = @import("../../core/load_budget.zig");

/// The default share of RAM: past about 80% wired, macOS stalls until its watchdog restarts the Mac.
pub const default_share = load.default_share;
/// Kept free inside the limit for the command buffers, the keepalive and the host.
pub const margin: u64 = load.margin;

/// Bytes for caches: `ram` times the share (or MINIMAX_LOAD_LIMIT_GB, at most the working set), less the rest.
pub fn caches(ram: u64, working_set: u64, text: ?[]const u8, resident: u64) error{BadLoadLimit}!u64 {
    return load.cachesFrom(try load.limitCapped(ram, working_set, text), resident, margin);
}
/// Draft scratch and per-stream bytes; `base` already owns the checkpoint's draft weights.
pub const Draft = struct { fixed: u64, stream: u64, tap_row: u64 };

pub fn residentBytes(base: u64, streams: u64, draft: ?Draft) u64 {
    const d = draft orelse return base;
    const shared = @as(u64, st.batch_rows + st.prompt_rows) * d.tap_row;
    return base + d.fixed + shared + streams * (d.stream + d.tap_row);
}
/// The longest context one stream's caches fit in `bytes`, at most `most`; backends allocate one extra position.
pub fn longest(c: *const cfg.Config, bytes: u64, most: usize) usize {
    if (most == 0 or st.cacheBytes(c, 2) > bytes) return 0;
    var lo: usize = 1;
    var hi: usize = most;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        if (st.cacheBytes(c, mid + 1) <= bytes) lo = mid else hi = mid - 1;
    }
    return lo;
}

test "minimax_m3 budget: a share of RAM less the weights, a set limit capped at the working set, bad text refused" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(@as(u64, 192 * gib - 24 * gib - margin), try caches(256 * gib, 240 * gib, null, 24 * gib));
    try std.testing.expectEqual(@as(u64, 0), try caches(256 * gib, 240 * gib, null, 191 * gib));
    try std.testing.expectEqual(@as(u64, 64 * gib - 24 * gib - margin), try caches(256 * gib, 240 * gib, "68.719476736", 24 * gib));
    try std.testing.expectError(error.BadLoadLimit, caches(256 * gib, 240 * gib, "lots", 24 * gib));
    try std.testing.expectEqual(@as(u64, 240 * gib - 24 * gib - margin), try caches(256 * gib, 240 * gib, "1e30", 24 * gib));
}
