const std = @import("std");
const api = @import("engine_api");
const suffix = @import("suffix_cut.zig");

pub const Decision = enum { ordinary, lead, skip };

pub const Gate = struct {
    mutex: std.Io.Mutex = .init,
    active: usize = 0,
    tag: u64 = 0,

    pub fn enter(g: *Gate, io: std.Io, r: *const api.Request) Decision {
        if (r.salted or r.scope != 0 or r.background or r.chunks.len != 1) return .ordinary;
        const at = suffix.position(r.prompt.len) orelse return .ordinary;
        if (r.chunks[0] != at or at > r.cacheKey().len) return .ordinary;
        const tag = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(r.cacheKey()[0..at]));
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        if (g.active != 0 and g.tag != tag) return .skip;
        g.active += 1;
        g.tag = tag;
        return .lead;
    }

    pub fn leave(g: *Gate, io: std.Io) void {
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        std.debug.assert(g.active > 0);
        g.active -= 1;
        if (g.active == 0) g.tag = 0;
    }
};

test "turn starts: concurrent raw prompts only speculate for the active prefix" {
    const t = std.testing;
    var gate: Gate = .{};
    var ids: [2048]u32 = @splat(7);
    var r: api.Request = .{ .prompt = &ids, .max_tokens = 8, .chunks = &.{1920} };
    try t.expectEqual(Decision.lead, gate.enter(t.io, &r));
    ids[1920] = 8;
    try t.expectEqual(Decision.lead, gate.enter(t.io, &r));
    ids[1919] = 8;
    try t.expectEqual(Decision.skip, gate.enter(t.io, &r));
    gate.leave(t.io);
    try t.expectEqual(Decision.skip, gate.enter(t.io, &r));
    gate.leave(t.io);
    try t.expectEqual(@as(u64, 0), gate.tag);
    try t.expectEqual(Decision.lead, gate.enter(t.io, &r));
    gate.leave(t.io);
    r.salted = true;
    try t.expectEqual(Decision.ordinary, gate.enter(t.io, &r));
    r.salted = false;
    r.chunks = &.{1921};
    try t.expectEqual(Decision.ordinary, gate.enter(t.io, &r));
    try t.expectEqual(@as(usize, 0), gate.active);
}
