//! Turn-boundary park: a conversation's own RAM states leave as a backend expiry does; a disk tier keeps them.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Ask = @import("rows_ask.zig").Ask;

pub const Counts = struct { states: u32 = 0, bytes: u64 = 0, floor: u32 = 0 };

/// Whether one state's tokens and a conversation's key lie on one token path, either one the longer.
fn related(tokens: []const u32, key: []const u32) bool {
    return std.mem.startsWith(u32, key, tokens) or std.mem.startsWith(u32, tokens, key);
}

/// The tokens of `key` another conversation's kept state shares; no state at or below them is this key's own.
pub fn floor(s: *const pc.Store, key: []const u32, salt: ?u64) u32 {
    var out: usize = 0;
    for (s.entries.items) |e| {
        if (e.expired or e.salt != salt or related(e.tokens, key)) continue;
        out = @max(out, std.mem.indexOfDiff(u32, e.tokens, key) orelse 0);
    }
    return @intCast(@min(out, std.math.maxInt(u32)));
}

/// Expires `key`'s own states above the shared floor; Store.remove hands each to the disk tier as an expiry.
pub fn park(s: *pc.Store, key: []const u32, salt: ?u64) Counts {
    var out: Counts = .{ .floor = floor(s, key, salt) };
    for (s.entries.items) |e| {
        if (e.expired or e.salt != salt or e.at <= out.floor or !related(e.tokens, key)) continue;
        e.expired = true;
        e.removed_as = .expired;
        e.gone = .expired;
        s.counts.evicted += 1;
        out.states += 1;
        out.bytes += e.bytes;
    }
    if (out.states > 0) s.collectExpired();
    return out;
}

/// The engine thread's answer to a park ask: the states and RAM bytes it released.
pub fn answer(a: *Ask, s: *pc.Store) void {
    if (a.prompt.len == 0) {
        a.failed = error.EmptyPrefix;
        return;
    }
    const c = park(s, a.prompt, a.salt);
    a.dropped = c.states;
    a.ram_freed = c.bytes;
    a.failed = null;
}
