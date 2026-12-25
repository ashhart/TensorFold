//! Whose prompt goes next: one order for the lane host's prompt steps and for the round planner.
const std = @import("std");

/// What a waiting prompt's turn depends on.
pub const Turn = struct {
    waited: u64, // choices that passed it over
    background: bool = false,
    left: u64, // prompt rows still to run
};

/// `a` goes before `b`, found first: waits of `aged` or more, longest first; foreground; then fewest rows left.
pub fn before(a: Turn, b: Turn, aged: u64) bool {
    const old = a.waited >= aged;
    if (old != (b.waited >= aged)) return old;
    if (old) return a.waited > b.waited;
    if (a.background != b.background) return b.background;
    return a.left < b.left;
}

test "an aged prompt goes first, then foreground, then the fewest rows left; a tie keeps the one found first" {
    const t = std.testing;
    const long: Turn = .{ .waited = 0, .left = 9000 };
    const short: Turn = .{ .waited = 7, .left = 100 };
    try t.expect(before(short, long, 8) and !before(long, short, 8));
    const old: Turn = .{ .waited = 8, .background = true, .left = 9000 };
    const older: Turn = .{ .waited = 9, .background = true, .left = 9001 };
    try t.expect(before(old, short, 8) and !before(short, old, 8));
    try t.expect(before(older, old, 8) and !before(old, older, 8));
    const back: Turn = .{ .waited = 0, .background = true, .left = 1 };
    try t.expect(before(long, back, 8) and !before(back, long, 8));
    for ([_]Turn{ long, short, old, older, back }) |x| try t.expect(!before(x, x, 8));
}
