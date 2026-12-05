//! Floor checks precede sliced eviction and count existing write reservations once.
const std = @import("std");
const rows = @import("rows_store.zig");
const slice = @import("rows_slice.zig");
const sync = @import("rows_write_sync.zig");
const fx = @import("rows_async_fixture.zig");
const Fixture = fx.Fixture;
const Hold = fx.Gate;
const t = std.testing;

fn keepQueued(x: *Fixture, tokens: []const u32, at: u32) !void {
    x.f.prompt = tokens;
    x.f.at = at;
    try t.expect(x.s.keep(tokens, at, null, x.f.starts, x.f.spans));
}

test "rows slice: a floor refusal or retry wait preserves disk states before making room" {
    const Space = struct {
        fn none(_: [:0]const u8) ?u64 {
            return 0;
        }
        fn full(_: [:0]const u8) ?u64 {
            return std.math.maxInt(u64);
        }
        fn clock() ?u64 {
            return 100;
        }
    };
    for ([_]bool{ false, true }) |waiting| {
        const x = try Fixture.open("slice-floor", .off, false, 1 << 20);
        defer x.close();
        const tokens = fx.prompt(229);
        try x.keep(&tokens, 300);
        try x.idle(1);
        const first = x.r.states.items[0].name;
        x.r.cap = x.r.held() + 1;
        x.r.admission.free = if (waiting) Space.full else Space.none;
        x.r.admission.clock = Space.clock;
        x.r.admission.retry_at = if (waiting) 101 else 0;
        try keepQueued(x, &tokens, 900);
        _ = rows.write.stepBudget(x.r, 0);
        try t.expectEqual(@as(u64, 0), x.r.counts.evicted);
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
        try t.expectEqualSlices(u8, &first, &x.r.states.items[0].name);
        try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
        try t.expect(x.r.sliced.active == null);
        try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
        try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
    }
}

test "rows slice: a pending write is reserved once when the next save fits the free disk floor" {
    const Space = struct {
        var free_bytes: u64 = 0;
        fn free(_: [:0]const u8) ?u64 {
            return free_bytes;
        }
    };
    const x = try Fixture.open("slice-floor-reserved", .off, false, 1 << 20);
    defer x.close();
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    x.r.file_io = hold.io();
    const tokens = fx.prompt(230);
    try keepQueued(x, &tokens, 300);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    var steps: usize = 0;
    while (x.r.sliced.active != null) : (steps += 1) {
        try t.expect(steps < 16);
        try t.expect(rows.write.stepBudget(x.r, 0));
    }
    const worker = x.r.worker.?;
    const reserved = x.r.admission.reserved;
    try t.expect(reserved > 0);
    try t.expectEqual(reserved, worker.reserved());
    try keepQueued(x, &tokens, 900);
    const q = x.r.queue.pop().?;
    const prepared = (try sync.prepare(x.r, q)).?;
    defer sync.abort(x.r, prepared);
    var promised: rows.write.io.Promised = .empty;
    defer promised.deinit(fx.a);
    try worker.promised(fx.a, &promised);
    const e = prepared.entry;
    const metadata = 4 * (3 + e.tokens.len + 2 * e.decode_spans.len + prepared.starts.len);
    var count: usize = 0;
    const bytes = slice.newBytes(x.r, &promised, prepared, metadata, &count);
    Space.free_bytes = x.r.admission.floor + reserved + bytes;
    x.r.admission.free = Space.free;
    try slice.start(x.r, prepared);
    try t.expect(x.r.sliced.active != null);
    try t.expectEqual(reserved + bytes, x.r.admission.reserved);
    hold.release.store(true, .release);
    try x.idle(2);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(u64, 0), x.r.counts.evicted);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
}
