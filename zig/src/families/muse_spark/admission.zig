//! Cache admission after actual fixed allocations, before any eager stream KV allocation on either rank.
const std = @import("std");
const tp = @import("tp");
pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
const admit_word: i64 = 0x3A5F;

pub fn finish(plan: anytype, room: u64, requested: usize, fixed: bool) !usize {
    var fitting = requested;
    while (fitting > 0 and try plan.bytes(fitting) > room) {
        if (fixed) {
            fitting = 0;
            break;
        }
        fitting -= 1;
    }
    const slots = try plan.agree(fitting);
    if (slots == 0) return if (fixed) error.ParallelPastMemory else error.NoStreamFits;
    if (fixed and slots != requested) return error.ParallelPastMemory;
    try plan.allocate(slots);
    return slots;
}

pub fn agree(session: ?*tp.Session, local: usize) !usize {
    if (comptime @import("builtin").os.tag == .windows) return local;
    const ss = session orelse return local;
    var count: u64 = local;
    if (ss.cfg.rank == 0) {
        for (ss.plan.fds[1..ss.cfg.world]) |fd| {
            var peer: u64 = undefined;
            try tp.sock.recvExact(fd, std.mem.asBytes(&peer), null);
            count = @min(count, peer);
        }
        try ss.plan.send(&.{ admit_word, @intCast(count) });
    } else {
        try tp.sock.sendAll(ss.plan.fds[0], std.mem.asBytes(&count));
        var words: [2]i64 = undefined;
        const got = try ss.plan.recv(&words);
        if (got.len != 2 or got[0] != admit_word or got[1] < 0 or got[1] > local) return error.BadAdmissionPlan;
        count = @intCast(got[1]);
    }
    return @intCast(count);
}

test "Muse admission: fit both ranks before allocating any stream caches" {
    const Fake = struct {
        allocated: usize = 0,
        peer: usize = 32,
        agreed: bool = false,
        fn bytes(_: *@This(), n: usize) !u64 {
            return n * 4;
        }
        fn agree(p: *@This(), n: usize) !usize {
            p.agreed = true;
            return @min(n, p.peer);
        }
        fn allocate(p: *@This(), n: usize) !void {
            try std.testing.expect(p.agreed);
            p.allocated = n;
        }
    };
    var p: Fake = .{ .peer = 3 };
    try std.testing.expectEqual(@as(usize, 3), try finish(&p, 16, 32, false));
    try std.testing.expectEqual(@as(usize, 3), p.allocated);
    p = .{};
    try std.testing.expectError(error.ParallelPastMemory, finish(&p, 16, 32, true));
    try std.testing.expectEqual(@as(usize, 0), p.allocated);
    p = .{};
    try std.testing.expectError(error.NoStreamFits, finish(&p, 3, 32, false));
    try std.testing.expectEqual(@as(usize, 0), p.allocated);
    p = .{};
    try std.testing.expectEqual(@as(usize, 4), try finish(&p, 16, 4, true));
    try std.testing.expectEqual(@as(usize, 4), p.allocated);
}
