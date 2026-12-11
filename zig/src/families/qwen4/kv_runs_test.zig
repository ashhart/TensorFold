//! Opt-in Qwen4 KV page runs on the host: whole or no claims, reuse, refusals, threads, a ratio-8 page.
const std = @import("std");
const t = std.testing;
const kv = @import("core").kv_pool;
const runs = @import("kv_runs.zig");
const pages = @import("kv_pages.zig");

/// A pool of `n` one-byte pages and runs for `slots` slots.
const Fixture = struct {
    gpa: std.mem.Allocator,
    pool: kv.Pool,
    runs: runs.Runs,
    leases: [16]kv.Lease = @splat(.{}),

    fn init(f: *Fixture, n: usize, slots: usize) !void {
        try f.initWith(t.allocator, n, slots);
    }

    fn initWith(f: *Fixture, gpa: std.mem.Allocator, n: usize, slots: usize) !void {
        f.* = .{ .gpa = gpa, .pool = try kv.Pool.init(gpa, n, 1), .runs = undefined };
        errdefer f.pool.deinit();
        f.runs = try runs.Runs.init(gpa, &f.pool, slots);
    }

    fn deinit(f: *Fixture) void {
        for (&f.leases) |*l| f.pool.finish(l);
        f.runs.deinit(f.gpa);
        f.pool.deinit();
    }
};

fn fixtureAllocation(gpa: std.mem.Allocator) !void {
    var f: Fixture = undefined;
    try f.initWith(gpa, 8, 2);
    defer f.deinit();
}

test "Qwen4 KV pages: fixture allocation failure releases every successful allocation" {
    try t.checkAllAllocationFailures(t.allocator, fixtureAllocation, .{});
}

fn expectCensus(p: *const kv.Pool, free: usize, promised: usize, leased: usize) !void {
    const c = p.census();
    try t.expectEqual(free, c.free);
    try t.expectEqual(promised, c.promised);
    try t.expectEqual(leased, c.leased);
}

test "Qwen4 KV pages: run claimed whole, the rest of its promise kept, exhaustion refused with nothing held" {
    var f: Fixture = undefined;
    try f.init(8, 4);
    defer f.deinit();
    try t.expectEqual(@as(?u32, 5), try f.runs.claimRun(0, &f.leases[0], 5, 3));
    try t.expectEqual(runs.Run{ .start = 5, .pages = 3 }, f.runs.of(0).?);
    for (5..8) |id| try t.expectEqual(@as(u32, 1), f.pool.refs[id]);
    try t.expectEqual(@as(usize, 2), f.leases[0].promised);
    try expectCensus(&f.pool, 5, 2, 3);
    try t.expectError(error.LaneMemory, f.runs.claimRun(1, &f.leases[1], 4, 4));
    try t.expectEqual(@as(?runs.Run, null), f.runs.of(1));
    try t.expectEqual(@as(usize, 0), f.leases[1].promised);
    try expectCensus(&f.pool, 5, 2, 3);
    try t.expectEqual(@as(?u32, 2), try f.runs.claimRun(1, &f.leases[1], 3, 3));
    try expectCensus(&f.pool, 2, 2, 6);
}

test "Qwen4 KV pages: run with no k free pages in a row is null and undoes its promise" {
    var f: Fixture = undefined;
    try f.init(8, 4);
    defer f.deinit();
    try t.expectEqual(@as(?u32, 6), try f.runs.claimRun(0, &f.leases[0], 2, 2));
    try f.pool.promise(&f.leases[3], 4);
    try f.pool.cover(&f.leases[3], 4, null); // ids 0..3
    try t.expectEqual(@as(?u32, 4), try f.runs.claimRun(1, &f.leases[1], 2, 2));
    f.pool.finish(&f.leases[3]);
    try f.runs.releaseRun(0);
    try f.runs.finish(0, &f.leases[0]);
    try expectCensus(&f.pool, 6, 0, 2); // free 0..3 and 6..7: six pages, none five in a row
    try t.expectEqual(@as(?u32, null), try f.runs.claimRun(2, &f.leases[2], 6, 5));
    try t.expectEqual(@as(?runs.Run, null), f.runs.of(2));
    try t.expectEqual(@as(usize, 0), f.leases[2].promised);
    try t.expectEqual(@as(usize, 0), f.leases[2].ids.items.len);
    try expectCensus(&f.pool, 6, 0, 2);
    try t.expectEqual(@as(?u32, 0), try f.runs.claimRun(2, &f.leases[2], 4, 4));
}

test "Qwen4 KV pages: run released then reused, and a second release refused with nothing changed" {
    var f: Fixture = undefined;
    try f.init(8, 4);
    defer f.deinit();
    const start = (try f.runs.claimRun(0, &f.leases[0], 4, 4)).?;
    try f.runs.releaseRun(0);
    try t.expectEqual(@as(?runs.Run, null), f.runs.of(0));
    try t.expectError(error.Qwen4RunNotHeld, f.runs.releaseRun(0));
    try t.expectError(error.Qwen4RunNotHeld, f.runs.releaseRun(1));
    try t.expectError(error.Qwen4RunNotHeld, f.runs.releaseRun(4));
    try expectCensus(&f.pool, 8, 0, 0);
    try f.runs.finish(0, &f.leases[0]);
    try t.expectEqual(@as(?u32, start), try f.runs.claimRun(1, &f.leases[1], 4, 4));
    try t.expectEqual(@as(?u32, start - 4), try f.runs.claimRun(0, &f.leases[0], 4, 4));
    try expectCensus(&f.pool, 0, 0, 8);
}

test "Qwen4 KV pages: run refusals: a held slot, finish before release, bad sizes, an owner-class pool" {
    var f: Fixture = undefined;
    try f.init(8, 2);
    defer f.deinit();
    _ = try f.runs.claimRun(0, &f.leases[0], 2, 2);
    try t.expectError(error.Qwen4RunHeld, f.runs.claimRun(0, &f.leases[1], 2, 2));
    try t.expectError(error.Qwen4RunHeld, f.runs.finish(0, &f.leases[0]));
    try t.expectEqual(@as(?u32, 6), (f.runs.of(0) orelse return error.TestUnexpectedResult).start);
    try t.expectError(error.BadQwen4Run, f.runs.claimRun(2, &f.leases[1], 2, 2));
    try t.expectError(error.BadQwen4Run, f.runs.claimRun(1, &f.leases[1], 2, 0));
    try t.expectError(error.BadQwen4Run, f.runs.claimRun(1, &f.leases[1], 2, 3));
    try f.pool.promise(&f.leases[1], 1);
    try t.expectError(error.BadQwen4Run, f.runs.claimRun(1, &f.leases[1], 2, 2));
    try expectCensus(&f.pool, 6, 1, 2);
    var classed = try kv.Pool.initClasses(t.allocator, 8, 1, 2);
    defer classed.deinit();
    try t.expectError(error.BadQwen4Run, runs.Runs.init(t.allocator, &classed, 2));
}

test "Qwen4 KV pages: runs of different slots never share a page" {
    var f: Fixture = undefined;
    try f.init(32, 8);
    defer f.deinit();
    var owner: [32]?usize = @splat(null);
    for ([_]usize{ 3, 5, 1, 7, 2, 4 }, 0..) |k, slot| {
        const start = (try f.runs.claimRun(slot, &f.leases[slot], k + 1, k)).?;
        for (start..start + k) |id| {
            try t.expectEqual(@as(?usize, null), owner[id]);
            owner[id] = slot;
            try t.expectEqual(@as(u32, 1), f.pool.refs[id]);
            try t.expectEqual(@as(u32, 1), f.pool.leased[id]);
        }
        try f.pool.cover(&f.leases[slot], 1, null); // its KV page: never a run's
        try t.expectEqual(@as(?usize, null), owner[f.leases[slot].ids.items[0]]);
    }
    try expectCensus(&f.pool, 32 - 22 - 6, 0, 22 + 6);
}

/// Each thread claims and releases its own slot's run again and again, marking the pages it holds.
const Racer = struct {
    f: *Fixture,
    slot: usize,
    marks: *[64]std.atomic.Value(u32),
    rounds: usize,
    claims: usize = 0,
    clashes: usize = 0,
    held_at_end: bool = false,
    done: std.atomic.Value(bool) = .init(false),

    fn go(r: *Racer) void {
        const lease = &r.f.leases[r.slot];
        for (0..r.rounds) |_| {
            const start = (r.f.runs.claimRun(r.slot, lease, 8, 8) catch continue) orelse {
                r.f.runs.finish(r.slot, lease) catch unreachable;
                continue;
            };
            r.claims += 1;
            for (start..start + 8) |id| if (r.marks[id].cmpxchgStrong(0, @intCast(r.slot + 1), .acq_rel, .acquire) != null) {
                r.clashes += 1;
            };
            std.Thread.yield() catch {};
            for (start..start + 8) |id| _ = r.marks[id].cmpxchgStrong(@intCast(r.slot + 1), 0, .acq_rel, .acquire);
            r.f.runs.releaseRun(r.slot) catch unreachable;
            r.f.runs.finish(r.slot, lease) catch unreachable;
        }
        r.held_at_end = r.f.runs.of(r.slot) != null;
        r.done.store(true, .release);
    }
};

const Workers = struct {
    racers: [16]Racer = undefined,
    threads: [16]std.Thread = undefined,
    started: usize = 0,

    fn start(w: *Workers, f: *Fixture, marks: *[64]std.atomic.Value(u32), fail_at: ?usize) !void {
        errdefer w.join();
        for (&w.racers, &w.threads, 0..) |*r, *th, slot| {
            r.* = .{ .f = f, .slot = slot, .marks = marks, .rounds = 400 };
            if (fail_at == slot) return error.InjectedSpawnFailure;
            th.* = try std.Thread.spawn(.{}, Racer.go, .{r});
            w.started += 1;
        }
    }

    fn join(w: *Workers) void {
        for (w.threads[0..w.started]) |th| th.join();
        w.started = 0;
    }
};

test "Qwen4 KV pages: a partial spawn failure joins all started workers before returning" {
    for ([_]usize{ 0, 3, 15 }) |fail_at| {
        var f: Fixture = undefined;
        try f.init(64, 16);
        defer f.deinit();
        var marks: [64]std.atomic.Value(u32) = @splat(.init(0));
        var workers: Workers = .{};
        defer workers.join();
        try t.expectError(error.InjectedSpawnFailure, workers.start(&f, &marks, fail_at));
        try t.expectEqual(@as(usize, 0), workers.started);
        for (workers.racers[0..fail_at]) |*r| try t.expect(r.done.load(.acquire));
        try expectCensus(&f.pool, 64, 0, 0);
        for (&marks) |*mark| try t.expectEqual(@as(u32, 0), mark.load(.acquire));
    }
}

test "Qwen4 KV pages: concurrent run claims from 16 slots on 8 runs' pages: whole, disjoint, all returned" {
    var f: Fixture = undefined;
    try f.init(64, 16);
    defer f.deinit();
    var marks: [64]std.atomic.Value(u32) = @splat(.init(0));
    var workers: Workers = .{};
    defer workers.join();
    try workers.start(&f, &marks, null);
    workers.join();
    var claims: usize = 0;
    for (&workers.racers) |*r| {
        try t.expectEqual(@as(usize, 0), r.clashes);
        try t.expect(!r.held_at_end);
        claims += r.claims;
    }
    try t.expect(claims > 0);
    try expectCensus(&f.pool, 64, 0, 0);
    // Eight at once fill the pool: a ninth is refused whole, before any of its pages is taken.
    for (0..8) |slot| try t.expect((try f.runs.claimRun(slot, &f.leases[slot], 8, 8)) != null);
    try t.expectError(error.LaneMemory, f.runs.claimRun(8, &f.leases[8], 8, 8));
    try expectCensus(&f.pool, 0, 0, 64);
    for (0..8) |slot| try f.runs.releaseRun(slot);
}

test "Qwen4 KV pages: a pooled block maps to page b / (n / RATIO) at ratio 8, not only 4" {
    const page: pages.Page = .{ .tokens = 16, .ratio = 8 };
    try t.expectEqual(@as(usize, 2), page.rows(.pooled));
    const at = page.locate(.pooled, 2);
    try t.expectEqual(@as(usize, 1), at.page); // b / (n / 4) would give page 0
    try t.expectEqual(@as(usize, 0), at.row);
    try t.expectEqual(@as(usize, 3), page.locate(.pooled, 7).page);
    try t.expectEqual(@as(usize, 1), page.locate(.pooled, 7).row);
    try t.expectEqual(@as(usize, 1), page.locate(.key, 16).page);
}

test "Qwen4 KV pages: no served file imports the page runs yet" {
    const served = [_][]const u8{ @embedFile("engine.zig"), @embedFile("native_host.zig"), @embedFile("native_admission.zig"), @embedFile("mapped_admission.zig"), @embedFile("state.zig"), @embedFile("cuda_gpu.zig"), @embedFile("lanes_adapter.zig"), @embedFile("snapshot.zig") };
    for (served) |text| try t.expect(std.mem.indexOf(u8, text, "kv_runs") == null);
}
