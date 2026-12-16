//! A stream's rows the MTP layer has not read yet: a round that drafts nothing for it leaves them here for later.
const std = @import("std");

/// Rows a stream leaves at most before the layer reads them: past this a round reads them even if it drafts nothing.
pub const most = 64;
/// One stream's rows in one pass at most (a verify window's most).
pub const seg_rows = 16;

/// The rows themselves sit in the sequence's `lag_rows`, bf16 [most + seg_rows][hidden].
pub const Lag = struct {
    ids: [most + seg_rows]u32 = undefined, // the token after each row
    at: u64 = 0, // the first row's position
    n: usize = 0,

    /// Rows `rows` at `pos` join the rows left; false when they do not follow them (a new reply: those are gone).
    pub fn join(l: *Lag, pos: u64, rows: usize) bool {
        if (l.n > 0 and l.at + l.n != pos) l.n = 0;
        if (l.n == 0) l.at = pos;
        return l.n + rows <= most + seg_rows;
    }

    /// Whether the rows left can wait for a later round: it drafts nothing and they are no more than `most`.
    pub fn waits(l: *const Lag, depth: usize) bool {
        return depth == 0 and l.n <= most;
    }
};

/// One pass's rows a stream in `take`: seg_rows at most of each `left`, `keep` left for the last pass, `room` in all.
pub fn pass(left: []const usize, keep: []const usize, room: usize, take: []usize) usize {
    var early = false;
    for (left, keep) |l, k| early = early or l > k;
    var rows: usize = 0;
    for (left, keep, take) |l, k, *t| {
        t.* = if (early) @min(@min(l - k, seg_rows), room - rows) else k;
        rows += t.*;
    }
    return rows;
}

/// The rows of a stream's final pass: its newest rows, a fair share of `room` for `streams` streams.
pub fn last(left: usize, room: usize, streams: usize) usize {
    return @min(@min(left, seg_rows), room / streams);
}

test "rows left by rounds without drafts are read once each, the newest in the final pass" {
    const t = std.testing;
    var left = [_]usize{ 65, 3, 40, 1, 0, 17, 64, 2 };
    var keep: [8]usize = undefined;
    var live: usize = 0;
    for (left) |l| live += @intFromBool(l > 0);
    for (left, &keep) |l, *k| k.* = last(l, 64, live);
    var total: usize = 0;
    for (left) |l| total += l;
    var take: [8]usize = undefined;
    var read: usize = 0;
    var passes: usize = 0;
    while (true) : (passes += 1) {
        var lefts: usize = 0;
        for (left) |l| lefts += l;
        if (lefts == 0) break;
        const rows = pass(&left, &keep, 64, &take);
        try t.expect(rows > 0 and rows <= 64);
        for (&left, take) |*l, x| {
            try t.expect(x <= seg_rows and x <= l.*);
            l.* -= x;
        }
        read += rows;
        var early = false;
        for (left, keep) |l, k| early = early or l > k;
        if (!early and read < total) for (left, keep) |l, k| try t.expectEqual(k, l); // only kept rows wait
    }
    try t.expectEqual(total, read);
    try t.expect(passes >= 1 and passes <= 10);
}

test "a round drafting nothing leaves its rows until most are waiting, and a new reply starts over" {
    const t = std.testing;
    var l: Lag = .{};
    try t.expect(l.join(100, 1));
    l.n += 1;
    try t.expect(l.waits(0) and !l.waits(1));
    l.n = most;
    try t.expect(l.join(100 + most, 3) and l.waits(0));
    l.n += 3;
    try t.expect(!l.waits(0)); // past most: this round reads them
    try t.expect(l.join(7, 1) and l.n == 0 and l.at == 7); // rows that do not follow the left ones start over
}
