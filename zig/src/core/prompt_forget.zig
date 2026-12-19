//! Prefix-scoped invalidation, after requests finish; borrowed snapshots remain valid until their last release.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Ask = @import("rows_ask.zig").Ask;
const radix = @import("prompt_radix.zig");

pub const Counts = struct { states: u32 = 0, bytes: u64 = 0 };

pub fn matches(tokens: []const u32, prefix: []const u32) bool {
    return prefix.len > 0 and std.mem.startsWith(u32, tokens, prefix);
}

pub fn forget(s: *pc.Store, prefix: []const u32, salt: ?u64) Counts {
    var out: Counts = .{};
    for (s.entries.items) |e| {
        if (e.expired or e.salt != salt or !matches(e.tokens, prefix)) continue;
        e.expired = true;
        e.removed_as = .cleared;
        e.gone = .cleared;
        if (s.disk) |r| pc.rows.write.dropped(r, e);
        out.states += 1;
        out.bytes += e.bytes;
    }
    if (out.states > 0) s.collectExpired();
    return out;
}

pub fn answer(a: *Ask, s: *pc.Store) void {
    a.failed = null;
    if (a.prompt.len == 0) {
        a.failed = error.EmptyPrefix;
        return;
    }
    if (s.disk) |r| {
        const disk = r.forgetPrefix(a.prompt) catch |err| {
            a.failed = err;
            return;
        };
        a.freed = disk.bytes;
        a.disk_dropped = disk.states;
    }
    const ram = s.forgetPrefix(a.prompt, a.salt);
    a.dropped = ram.states;
    a.ram_freed = ram.bytes;
}

pub fn answerShared(a: *Ask, s: *radix.Store) void {
    answerSharedKey(a, s, a.prompt, a.salt);
}

pub fn answerSharedKey(a: *Ask, s: *radix.Store, key: []const u32, salt: ?u64) void {
    a.failed = null;
    const out = s.forgetPrefix(key, salt) catch |err| {
        a.failed = err;
        return;
    };
    a.dropped = @intCast(out.states);
    a.ram_freed = out.bytes;
}
