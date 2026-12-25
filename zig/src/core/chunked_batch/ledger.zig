//! A round's row budget, with no clock: a chunk no cut fits runs whole, and later rounds pay for its extra rows.
const std = @import("std");

pub const Ledger = struct {
    owed: u64 = 0, // rows earlier rounds ran past their budget
    left: u32 = 0, // rows this round still has for prompts

    /// Opens a round of `budget` rows, `decode` of them taken: prompts get the rest or `floor`, less what is owed.
    pub fn open(l: *Ledger, budget: u32, decode: u32, floor: u32) void {
        const room = @max(floor, budget -| decode);
        const paid: u32 = @intCast(@min(l.owed, room));
        l.owed -= paid;
        l.left = room - paid;
    }

    /// `rows` more ran: those past what was left are owed.
    pub fn charge(l: *Ledger, rows: u64) void {
        const paid: u32 = @intCast(@min(rows, l.left));
        l.left -= paid;
        l.owed +|= rows - paid;
    }
};

test "a round's rows are spent once, and a chunk that ran past them is paid by the rounds after it" {
    const t = std.testing;
    var l: Ledger = .{};
    l.open(2048, 8, 64);
    try t.expectEqual(2040, l.left);
    l.charge(1000);
    try t.expectEqual(1040, l.left);
    l.charge(4096); // indivisible: 3056 rows over
    try t.expectEqualDeep(Ledger{ .owed = 3056, .left = 0 }, l);
    l.open(2048, 8, 64);
    try t.expectEqualDeep(Ledger{ .owed = 1016, .left = 0 }, l);
    l.open(2048, 8, 64);
    try t.expectEqualDeep(Ledger{ .owed = 0, .left = 1024 }, l);
    l.open(2048, 4000, 64); // decoders past the budget still leave prompts the floor
    try t.expectEqual(64, l.left);
    l.charge(std.math.maxInt(u64));
    l.charge(std.math.maxInt(u64));
    try t.expectEqual(std.math.maxInt(u64), l.owed); // saturates
}

test "over any run of rounds, rows stay within the budgets given plus one chunk's extra" {
    var prng = std.Random.DefaultPrng.init(83);
    const r = prng.random();
    for (0..40) |_| {
        const budget = r.intRangeAtMost(u32, 64, 4096);
        const chunk = r.intRangeAtMost(u32, 1, 9000);
        var l: Ledger = .{};
        var ran: u64 = 0;
        var given: u64 = 0;
        for (0..60) |_| {
            const decode = r.intRangeAtMost(u32, 0, budget - 64);
            l.open(budget, decode, 64);
            given += budget;
            ran += decode;
            while (l.left > 0 and r.boolean()) {
                const rows = r.intRangeAtMost(u32, 1, chunk);
                l.charge(rows);
                ran += rows;
            }
            try std.testing.expect(ran <= given + chunk);
        }
    }
}
