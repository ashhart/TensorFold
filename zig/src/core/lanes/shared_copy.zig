//! Shared-round copy width ramp for lanes windows.
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;

/// Config.shared_copy_ramp: a shared round's copy takes its stream's ramp, to the stream's share of the rows less one.
pub fn width(e: *const Engine, s: *const Stream, fallback: u32) u32 {
    if (e.alone or !e.cfg.shared_copy_ramp) return fallback;
    var live: u32 = 0;
    for (e.live.items) |x| live += @intFromBool(!x.finished and !x.paused);
    return @min(s.copy_width orelse e.cfg.first_copy, @max(e.cfg.first_copy, e.cfg.batch_rows / @max(live, 1) -| 1));
}

fn grouped(p: anytype) bool {
    if (p.kind != .copy or p.recalled) return false;
    const proposer = p.stream.proposer orelse return false;
    return proposer.vtable.require_majority;
}

/// cfg.plain_streams as before (a round that wide drafts no copies); else a majority-asking minority's copies yield.
pub fn admit(plain_at: usize, plans: anytype) void {
    const plain = plain_at != 0 and plans.len >= plain_at;
    if (!plain and plans.len < 2) return;
    if (!plain) {
        var candidates: usize = 0;
        for (plans) |p| candidates += @intFromBool(grouped(p));
        if (candidates == 0 or candidates > plans.len / 2) return;
    }
    for (plans) |*p| {
        if (p.kind != .copy or (!plain and !grouped(p.*))) continue;
        if (!plain) {
            const proposer = p.stream.proposer.?;
            if (proposer.minority_match != 0 and proposer.lastMatch() >= proposer.minority_match) continue;
        }
        p.* = .{ .stream = p.stream, .position = p.position, .kind = .none };
    }
}

test "a shared minority yields without changing forced, recalled or unpriced work" {
    const std = @import("std");
    const Fake = struct {
        const P = struct {
            vtable: struct { require_majority: bool = true } = .{},
            minority_match: u32 = 0,
            matched: i64 = 0,

            fn lastMatch(self: @This()) i64 {
                return self.matched;
            }
        };
        stream: struct { proposer: ?P = .{} } = .{},
        position: u64 = 12,
        kind: enum { none, copy, forced } = .copy,
        recalled: bool = false,
    };
    var plans = [_]Fake{ .{}, .{}, .{ .kind = .forced }, .{ .recalled = true } };
    admit(0, plans[0..]);
    try std.testing.expect(plans[0].kind == .none and plans[1].kind == .none);
    try std.testing.expect(plans[2].kind == .forced and plans[3].kind == .copy);
    try std.testing.expectEqual(12, plans[0].position);
    plans[0] = .{ .stream = .{ .proposer = null } };
    plans[1] = .{};
    admit(0, plans[0..]);
    try std.testing.expect(plans[0].kind == .copy and plans[1].kind == .none);
    plans = @splat(.{});
    plans[3].kind = .none;
    admit(0, plans[0..]);
    try std.testing.expect(plans[1].kind == .copy);
    admit(4, plans[0..]);
    try std.testing.expect(plans[1].kind == .none);
    admit(0, plans[0..0]);
    plans = @splat(.{ .kind = .none });
    plans[0] = .{ .stream = .{ .proposer = .{ .minority_match = 8, .matched = 8 } } };
    plans[1] = .{ .stream = .{ .proposer = .{ .minority_match = 8, .matched = 7 } } };
    admit(0, plans[0..]);
    try std.testing.expect(plans[0].kind == .copy and plans[1].kind == .none);
    admit(4, plans[0..]);
    try std.testing.expect(plans[0].kind == .none);
}
