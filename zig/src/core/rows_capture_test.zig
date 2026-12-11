//! Streams that finish together share one staging permit: peak bytes, exact files, a cancel and a stop (#6603).
const std = @import("std");
const rows = @import("rows_store.zig");
const Peak = @import("rows_peak_allocator.zig").Peak;
const fx = @import("rows_async_fixture.zig");
const Fixture = fx.Fixture;
const Hold = fx.Gate;
const t = std.testing;

const streams = 8;
const at = 1000;
/// The single-save permit: one whole state at `at` fits (15,934 bytes), two do not.
const permit = 20_000;

const Prompts = [streams][1100]u32;

fn prompts(salt: u32) Prompts {
    var p: Prompts = undefined;
    for (&p, 0..) |*x, i| x.* = fx.prompt(salt + @as(u32, @intCast(i)));
    return p;
}

/// Every stream's state kept in the same turn, before the engine steps the writer once.
fn finishTogether(x: *Fixture, p: *const Prompts) !void {
    for (p) |*tokens| {
        x.f.prompt = tokens;
        x.f.at = at;
        try t.expect(x.s.keep(tokens, at, null, x.f.starts, x.f.spans));
    }
}

/// A store whose payloads `peak` measures and whose writer `hold` blocks on its first file.
fn held(tag: []const u8, limit: u64, peak: *Peak, hold: *Hold) !*Fixture {
    const x = try Fixture.open(tag, .off, false, limit);
    x.r.sliced.payload_allocator = peak.allocator();
    x.r.file_io = hold.io();
    return x;
}

fn entryOf(x: *Fixture, e: *const @import("prompt_cache.zig").Entry) usize {
    for (x.s.entries.items, 0..) |k, i| if (k == e) return i;
    unreachable;
}

test "rows capture: eight streams finishing together stage at most the single-save permit, then all eight land (#6603)" {
    var peak: Peak = .{ .child = std.heap.page_allocator };
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    const x = try held("capture-eight", permit, &peak, &hold);
    defer x.close();
    const p = prompts(600);
    try finishTogether(x, &p);
    const window = x.s.entries.items[0].bytes;
    try t.expect(permit >= window and permit < 2 * window);
    // The writer is held on its first file; the engine keeps stepping and stages nothing past the permit.
    for (0..64) |_| _ = rows.write.stepBudget(x.r, 0);
    try Hold.wait(&hold.entered);
    try t.expect(peak.snapshot().peak <= permit);
    try t.expect(x.r.worker.?.slicedUsed() <= permit);
    try t.expect(x.r.queue.items.len >= streams - 2);
    try t.expect(x.r.counts.waited >= 1);
    hold.release.store(true, .release);
    try x.idle(streams);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expect(peak.snapshot().peak <= permit);
    try t.expect(peak.snapshot().peak < streams * window);
    try t.expect(x.r.counts.waited >= 1 and x.r.counts.waited <= streams - 1); // once a save, never the first
}

test "rows capture: saves staged together write the same files, byte for byte, as saves staged one at a time" {
    var peak: Peak = .{ .child = std.heap.page_allocator };
    var hold: Hold = .{ .release = .init(true) };
    const together = try held("capture-together", permit, &peak, &hold);
    defer together.close();
    const alone = try Fixture.open("capture-alone", .off, false, 1 << 20);
    defer alone.close();
    const p = prompts(620);
    try finishTogether(together, &p);
    try together.idle(streams);
    for (&p, 1..) |*tokens, n| {
        alone.f.prompt = tokens;
        alone.f.at = at;
        try t.expect(alone.s.keep(tokens, at, null, alone.f.starts, alone.f.spans));
        try alone.idle(n);
    }
    try t.expectEqual(@as(u64, 0), alone.r.counts.waited);
    var checked: usize = 0;
    var it = alone.r.blocks.keyIterator();
    while (it.next()) |stem| {
        const name = try std.fmt.allocPrint(fx.a, "{s}.blk", .{rows.chain.hex(stem.*)});
        defer fx.a.free(name);
        try t.expectEqual(try fx.digest(alone.r.dir, name), try fx.digest(together.r.dir, name));
        checked += 1;
    }
    for (alone.r.states.items) |s| {
        const name = try std.fmt.allocPrint(fx.a, "{s}.st", .{rows.chain.hex(s.name)});
        defer fx.a.free(name);
        try t.expectEqual(try fx.digest(alone.r.dir, name), try fx.digest(together.r.dir, name));
        checked += 1;
    }
    try t.expect(checked > streams);
    try t.expectEqual(fx.files(alone.r.dir, ".st"), fx.files(together.r.dir, ".st"));
    try t.expectEqual(fx.files(alone.r.dir, ".blk"), fx.files(together.r.dir, ".blk"));
}

test "rows capture: a stream cancelled mid-capture releases its staging and the waiting saves land" {
    var peak: Peak = .{ .child = std.heap.page_allocator };
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    const x = try held("capture-cancel", 6000, &peak, &hold);
    defer x.close();
    const p = prompts(640);
    try finishTogether(x, &p);
    try t.expect(rows.write.stepBudget(x.r, 0));
    try Hold.wait(&hold.entered);
    const act = x.r.sliced.active orelse return error.NoActiveCapture;
    x.s.remove(entryOf(x, act.entry));
    try t.expect(x.r.sliced.active == null);
    try t.expectEqual(@as(u64, 1), x.r.sliced.abandoned);
    hold.release.store(true, .release);
    try x.idle(streams - 1);
    try x.settle();
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expectEqual(@as(u64, 0), x.r.worker.?.bytes());
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(u64, 1), x.r.counts.failed);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".part"));
}

test "rows capture: a stop with saves waiting drops them by count, and a stop with time drains them" {
    var peak: Peak = .{ .child = std.heap.page_allocator };
    var hold: Hold = .{};
    defer hold.release.store(true, .release);
    const x = try held("capture-stop", permit, &peak, &hold);
    defer x.close();
    const p = prompts(660);
    try finishTogether(x, &p);
    for (0..64) |_| _ = rows.write.stepBudget(x.r, 0);
    try Hold.wait(&hold.entered);
    const left = rows.write.drain(x.r, rows.write.nowNs());
    try t.expectEqual(@as(usize, streams), left);
    hold.release.store(true, .release);
    try Hold.wait(&hold.left);
    try t.expect(x.r.stopped and x.r.worker == null);
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(u64, 0), x.r.admission.reserved);
    try t.expectEqual(@as(usize, 0), fx.files(x.r.dir, ".st"));

    var drained_peak: Peak = .{ .child = std.heap.page_allocator };
    var open: Hold = .{ .release = .init(true) };
    const y = try held("capture-drain", permit, &drained_peak, &open);
    defer y.close();
    const q = prompts(680);
    try finishTogether(y, &q);
    try t.expectEqual(@as(usize, 0), rows.write.drain(y.r, @import("rows_test_wait.zig").deadline()));
    try t.expectEqual(@as(usize, streams), y.r.states.items.len);
    try t.expectEqual(@as(usize, 0), drained_peak.snapshot().live);
    try t.expect(drained_peak.snapshot().peak <= permit);
}

test {
    std.testing.refAllDecls(@This());
}
