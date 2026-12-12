//! ERNIE 5.5's L2 prefetch as its driver saw it: each site forked from main, launched on the side stream, then joined.
const std = @import("std");

/// One logged driver call: a kernel launch (its table pointer and row count), an event record, a stream wait.
pub const Op = union(enum) {
    launch: struct { stream: usize, table: u64, rows: u32 },
    record: struct { event: usize, stream: usize },
    wait: struct { stream: usize, event: usize },
};

/// The prefetch's handles: the model's main stream, its side stream, fork and join events, its device table.
pub const Ids = struct { main: usize, side: usize, fork: usize, join: usize, table: u64 };

/// One site's rows of the table (l2pf.Span without its bytes).
pub const Site = struct { at: u32, rows: u32 };

pub const Error = error{ ForkMissing, LaunchMissing, WrongStream, WrongSite, JoinMissing, Unexpected };

/// Whether `op` is the prefetch's: any launch, its two events' records, waits on its side stream or events.
fn mine(ids: Ids, op: Op) bool {
    return switch (op) {
        .launch => true,
        .record => |r| r.event == ids.fork or r.event == ids.join,
        .wait => |w| w.stream == ids.side or w.event == ids.fork or w.event == ids.join,
    };
}

/// The next prefetch op from the front of `log`, the rest of the model's skipped; `missing` when none is left.
fn next(log: *[]const Op, ids: Ids, missing: Error) Error!Op {
    while (log.len > 0) {
        const op = log.*[0];
        log.* = log.*[1..];
        if (mine(ids, op)) return op;
    }
    return missing;
}

fn want(log: *[]const Op, ids: Ids, op: Op, missing: Error) Error!void {
    if (!std.meta.eql(try next(log, ids, missing), op)) return missing;
}

/// One call from the front of `log`: each of `sites` forked from main and launched on side at its rows, then the join.
pub fn call(log: *[]const Op, ids: Ids, sites: []const Site) Error!void {
    for (sites) |s| {
        try want(log, ids, .{ .record = .{ .event = ids.fork, .stream = ids.main } }, error.ForkMissing);
        try want(log, ids, .{ .wait = .{ .stream = ids.side, .event = ids.fork } }, error.ForkMissing);
        const op = try next(log, ids, error.LaunchMissing);
        if (op != .launch) return error.LaunchMissing;
        if (op.launch.stream != ids.side) return error.WrongStream;
        if (op.launch.table != ids.table + @as(u64, s.at) * 16 or op.launch.rows != s.rows) return error.WrongSite;
    }
    try want(log, ids, .{ .record = .{ .event = ids.join, .stream = ids.side } }, error.JoinMissing);
    try want(log, ids, .{ .wait = .{ .stream = ids.main, .event = ids.join } }, error.JoinMissing);
}

/// A run of calls: each `eligible` one is a `call` over `sites` (the table's nonempty ones), the others log nothing.
pub fn run(log: []const Op, ids: Ids, sites: []const Site, eligible: []const bool) Error!void {
    var rest = log;
    for (eligible) |e| if (e) try call(&rest, ids, sites);
    for (rest) |op| if (mine(ids, op)) return error.Unexpected;
}

/// The launches in `log`: with `run` passing, eligible calls times nonempty sites.
pub fn launches(log: []const Op) usize {
    var n: usize = 0;
    for (log) |op| n += @intFromBool(op == .launch);
    return n;
}

pub const TableError = error{ WrongSource, BadRow, BadSites };

/// Rows start uploads and read nonzero 16-byte multiples within them; sites tile the rows, none past `budget`.
pub fn table(rows: []const [2]i64, uploads: []const [2]u64, sites: []const Site, budget: u64) TableError!void {
    for (rows) |r| {
        const up = for (uploads) |u| {
            if (u[0] == @as(u64, @bitCast(r[0]))) break u;
        } else return error.WrongSource;
        if (r[1] <= 0 or @mod(r[1], 16) != 0 or @as(u64, @intCast(r[1])) > up[1]) return error.BadRow;
    }
    var at: u32 = 0;
    for (sites) |s| {
        if (s.at != at or @as(usize, s.at) + s.rows > rows.len) return error.BadSites;
        var bytes: u64 = 0;
        for (rows[s.at..][0..s.rows]) |r| bytes += @intCast(r[1]);
        if (bytes > budget) return error.BadSites;
        at += s.rows;
    }
    if (at != rows.len) return error.BadSites;
}

const t = std.testing;
const fake: Ids = .{ .main = 1, .side = 2, .fork = 3, .join = 4, .table = 0x1000 };
const three = [_]Site{ .{ .at = 0, .rows = 3 }, .{ .at = 3, .rows = 2 }, .{ .at = 5, .rows = 1 } };

/// The log a right prefetch writes for `calls` eligible calls, a model op of its own between each.
fn good(buf: []Op, calls: usize) []Op {
    var n: usize = 0;
    for (0..calls) |_| {
        for (three) |s| {
            for ([_]Op{
                .{ .wait = .{ .stream = fake.main, .event = 9 } }, // the model's own wait on main: not the prefetch's
                .{ .record = .{ .event = fake.fork, .stream = fake.main } },
                .{ .wait = .{ .stream = fake.side, .event = fake.fork } },
                .{ .launch = .{ .stream = fake.side, .table = fake.table + @as(u64, s.at) * 16, .rows = s.rows } },
            }) |op| {
                buf[n] = op;
                n += 1;
            }
        }
        buf[n] = .{ .record = .{ .event = fake.join, .stream = fake.side } };
        buf[n + 1] = .{ .wait = .{ .stream = fake.main, .event = fake.join } };
        n += 2;
    }
    return buf[0..n];
}

test "L2pf log: every site forked, launched on the side stream at its rows and joined passes; each planted fault fails" {
    var buf: [64]Op = undefined;
    const log = good(&buf, 2);
    try run(log, fake, &three, &.{ false, true, false, true, false });
    try t.expectEqual(@as(usize, 6), launches(log));
    // one eligible call too many or too few
    try t.expectError(error.ForkMissing, run(log, fake, &three, &.{ true, true, true }));
    try t.expectError(error.Unexpected, run(log, fake, &three, &.{true}));
    var bad: [64]Op = undefined;
    // the last wait dropped: main never waits for the side stream
    @memcpy(bad[0..log.len], log);
    try t.expectError(error.JoinMissing, run(bad[0 .. log.len - 1], fake, &three, &.{ true, true }));
    // the join recorded on main, not side
    bad[log.len - 2] = .{ .record = .{ .event = fake.join, .stream = fake.main } };
    try t.expectError(error.JoinMissing, run(bad[0..log.len], fake, &three, &.{ true, true }));
    // a launch on main, a launch at the wrong rows, a launch with no fork before it
    @memcpy(bad[0..log.len], log);
    bad[3].launch.stream = fake.main;
    try t.expectError(error.WrongStream, run(bad[0..log.len], fake, &three, &.{ true, true }));
    @memcpy(bad[0..log.len], log);
    bad[7].launch.table += 16;
    try t.expectError(error.WrongSite, run(bad[0..log.len], fake, &three, &.{ true, true }));
    @memcpy(bad[0..log.len], log);
    bad[5] = .{ .wait = .{ .stream = fake.main, .event = 9 } };
    try t.expectError(error.ForkMissing, run(bad[0..log.len], fake, &three, &.{ true, true }));
}

test "L2pf table: rows that start uploads within them pass; a row at another buffer, a bad length or a gap fails" {
    const MiB = 1 << 20;
    const uploads = [_][2]u64{ .{ 0x100, 4 * MiB }, .{ 0x200, MiB }, .{ 0x300, 2 * MiB } };
    var rows = [_][2]i64{ .{ 0x100, 4 * MiB }, .{ 0x200, MiB }, .{ 0x300, 32 }, .{ 0x100, 16 } };
    const tile = [_]Site{ .{ .at = 0, .rows = 2 }, .{ .at = 2, .rows = 0 }, .{ .at = 2, .rows = 2 } };
    try table(&rows, &uploads, &tile, 12 * MiB);
    try t.expectError(error.BadSites, table(&rows, &uploads, &tile, 4 * MiB));
    try t.expectError(error.BadSites, table(&rows, &uploads, tile[0..2], 12 * MiB));
    try t.expectError(error.BadSites, table(&rows, &uploads, &.{ tile[0], .{ .at = 3, .rows = 1 } }, 12 * MiB));
    rows[2][0] = 0x380; // inside an upload, not its start: an activation or an offset pointer
    try t.expectError(error.WrongSource, table(&rows, &uploads, &tile, 12 * MiB));
    rows[2] = .{ 0x300, 24 };
    try t.expectError(error.BadRow, table(&rows, &uploads, &tile, 12 * MiB));
    rows[2] = .{ 0x200, 2 * MiB };
    try t.expectError(error.BadRow, table(&rows, &uploads, &tile, 12 * MiB));
}
