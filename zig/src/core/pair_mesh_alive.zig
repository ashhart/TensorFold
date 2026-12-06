//! Mesh peer health and heartbeat waits, using the shared sticky failure contract.
const std = @import("std");
const fabric = @import("fabric");
const failure = @import("peer_failure.zig");
const layout = @import("pair_layout.zig");
const spin_limit = @import("../families/flashnext/tp_poll.zig").spin_polls;

pub fn beatFlag(rank: u32) usize {
    return 3072 + @as(usize, rank) * 64;
}

pub fn tick(p: anytype, last_beat: *u64, last_probe: *u64) void {
    const now = fabric.words.checkedNowNs() catch |err| {
        failure.note(p, err);
        return;
    };
    if (now -% last_probe.* >= std.time.ns_per_ms) {
        last_probe.* = now;
        failure.check(p) catch {};
    }
    if (!p.failed.load(.acquire) and (last_beat.* == 0 or now -% last_beat.* >= std.time.ns_per_s)) {
        last_beat.* = now;
        p.beats += 1;
        if (p.rd) |rd| for (p.cfg.links) |link| {
            rd.signal(link.peer, p.l.flags() + beatFlag(p.rank), p.beats) catch |err| failure.note(p, err);
        };
    }
}

pub fn wait(p: anytype, off: usize, value: u64, bounded: bool) !void {
    try failure.checkFailed(p);
    const begin = try fabric.words.checkedNowNs();
    var seen: [8]u64 = @splat(0);
    var heard: [8]u64 = @splat(begin);
    var spins: usize = 0;
    var gate: failure.Gate = .{};
    while (@atomicLoad(u64, p.word64(off), .acquire) < value) {
        if (p.stop.load(.acquire)) return error.PairStopped;
        try failure.checkFailed(p);
        const now = try fabric.words.checkedNowNs();
        if (gate.due(now -% begin)) try failure.check(p);
        if (bounded and now -% begin > 60 * std.time.ns_per_s) return failure.timeout(p);
        for (p.cfg.links) |link| {
            const beat = @atomicLoad(u64, p.word64(p.l.flags() + beatFlag(link.peer)), .acquire);
            if (beat != seen[link.peer]) {
                seen[link.peer] = beat;
                heard[link.peer] = now;
            }
            if (beat != 0 and now -% heard[link.peer] > p.silent_ms * std.time.ns_per_ms) return failure.timeout(p);
        }
        spins += 1;
        if (spins > spin_limit) {
            const ts: @import("sys").c.timespec = .{ .sec = 0, .nsec = 20_000 };
            _ = @import("sys").c.nanosleep(&ts, null);
        } else std.atomic.spinLoopHint();
    }
}

test "pair wire: heartbeat words stay between inventory handshakes" {
    try std.testing.expect(beatFlag(0) >= layout.HELLO_BASE + 8 * 64);
    try std.testing.expect(beatFlag(7) + 8 <= layout.WIRE_BASE);
}
