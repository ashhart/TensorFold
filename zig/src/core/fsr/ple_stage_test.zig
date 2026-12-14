//! Async PLE row staging against the synchronous gather: ping-pong, fences, races, rollback, eviction, faults.
const std = @import("std");
const rows = @import("rows.zig");
const stage = @import("ple_stage.zig");
const t = std.testing;

const width = [3]usize{ 4, 2, 2 };
const total = 96; // rows: 64 in the first shard, 32 in the second
pub const maximum = 24;

/// One file of every row's three parts, readable while `gate` is 0; `size_shift` moves its size after a check.
pub const File = struct {
    data: [total * 8]u8,
    gate: std.atomic.Value(u32) = .init(0),
    reads: std.atomic.Value(usize) = .init(0),
    entered: std.atomic.Value(usize) = .init(0),
    truncated: ?u64 = null, // the size fileSize reports instead of the whole file
    short_at: ?u64 = null,
    drift: bool = false, // each size check after the first reports one byte more
    checks: std.atomic.Value(usize) = .init(0),

    pub fn init() File {
        var f: File = .{ .data = undefined };
        for (&f.data, 0..) |*v, i| v.* = @truncate(i *% 37 +% 11);
        return f;
    }

    pub fn fileSize(f: *File, _: usize) !u64 {
        const n = f.checks.fetchAdd(1, .monotonic);
        if (f.drift and n > 0) return f.data.len + n;
        return f.truncated orelse f.data.len;
    }

    pub fn readAt(f: *File, _: usize, out: []u8, offset: u64) !usize {
        _ = f.entered.fetchAdd(1, .acq_rel);
        while (f.gate.load(.acquire) != 0) std.Thread.yield() catch {};
        _ = f.reads.fetchAdd(1, .monotonic);
        if (f.short_at) |at| if (at == offset) return 0;
        @memcpy(out, f.data[@intCast(offset)..][0..out.len]);
        return out.len;
    }
};

pub const shards = [_]rows.Shard{
    .{ .rows = 64, .parts = .{ .{ .file = 0, .offset = 0, .length = 64 * 4 }, .{ .file = 0, .offset = 384, .length = 64 * 2 }, .{ .file = 0, .offset = 576, .length = 64 * 2 } } },
    .{ .rows = 32, .parts = .{ .{ .file = 0, .offset = 256, .length = 32 * 4 }, .{ .file = 0, .offset = 512, .length = 32 * 2 }, .{ .file = 0, .offset = 704, .length = 32 * 2 } } },
};

/// Two slab sets (ping and pong) plus one for the synchronous reference.
pub const Slabs = struct {
    bytes: [3][3][maximum * 4]u8 = undefined,

    pub fn set(s: *Slabs, which: usize) [3][]u8 {
        return .{ s.bytes[which][0][0 .. maximum * width[0]], s.bytes[which][1][0 .. maximum * width[1]], s.bytes[which][2][0 .. maximum * width[2]] };
    }
};

pub const Ring = stage.Ring(*File);

/// Waits until a read that began after `before` reads were entered is parked on the file's gate.
pub fn inFlight(f: *File, before: usize) void {
    while (f.entered.load(.acquire) <= before) std.Thread.yield() catch {};
}

pub fn waitCount(r: *Ring) usize {
    r.mutex.lockUncancelable(r.io);
    defer r.mutex.unlock(r.io);
    return r.stats.waits;
}

/// Opens the file's gate from another thread a little later, so a wrongly blocking call fails instead of hanging.
fn openLater(f: *File) !std.Thread {
    const Opener = struct {
        fn run(file: *File) void {
            for (0..20000) |_| std.Thread.yield() catch {};
            file.gate.store(0, .release);
        }
    };
    return std.Thread.spawn(.{}, Opener.run, .{f});
}

/// Bounded retries for the race: a ring that stops making progress fails the test rather than hanging it.
pub const patience = 50_000_000;

fn ring(f: *File, slabs: *Slabs) !*Ring {
    return Ring.create(t.allocator, t.io, f, &shards, maximum, .{ slabs.set(0), slabs.set(1) });
}

/// The staged table equals what the synchronous `--ple-on-ssd` gather writes for the same ids, byte for byte.
pub fn expectSync(got: *const rows.Table, ids: []const u32) !void {
    var f = File.init();
    var slabs: Slabs = .{};
    var sync = try rows.Table.init(t.allocator, &shards, maximum, slabs.set(2));
    defer sync.deinit();
    try sync.gather(&f, ids);
    try t.expectEqual(sync.used, got.used);
    try t.expectEqual(sync.requests, got.requests);
    try t.expectEqualSlices(u32, sync.inverse[0..ids.len], got.inverse[0..ids.len]);
    for (0..3) |part| try t.expectEqualSlices(u8, sync.slabs[part][0 .. sync.used * width[part]], got.slabs[part][0 .. got.used * width[part]]);
}

/// The synchronous gather's error for `ids` on a file faulted like `f`.
fn syncError(fault: File, ids: []const u32) anyerror {
    var f = fault;
    var slabs: Slabs = .{};
    var sync = rows.Table.init(t.allocator, &shards, maximum, slabs.set(2)) catch |err| return err;
    defer sync.deinit();
    sync.gather(&f, ids) catch |err| return err;
    return error.TestExpectedError;
}

test "async PLE stage: ping-pong slots hand off generations with the synchronous bytes" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    const single = [_]u32{7};
    const multi = [_]u32{ 63, 64, 3, 95, 3, 64, 10, 11, 12, 0 }; // duplicates, out of order, across the shard edge
    try r.stage(1, &single);
    try r.stage(2, &multi);
    const one = try r.acquire(1);
    try expectSync(one, &single);
    const two = try r.acquire(2);
    try expectSync(two, &multi);
    try t.expect(one != two);
    try t.expect(one.slabs[0].ptr != two.slabs[0].ptr);
    try r.release(1);
    const three = [_]u32{ 40, 41, 42, 43 };
    try r.stage(3, &three); // the slot generation 1 freed, while 2 is still lent
    try t.expectEqual(@intFromPtr(one), @intFromPtr(try r.acquire(3)));
    try expectSync(one, &three);
    try expectSync(two, &multi); // the lent slot was not written meanwhile
    try r.release(2);
    try r.release(3);
    try t.expectEqual(@as(usize, 3), r.stats.staged);
}

test "async PLE stage: a row set already staged is reused without a second read" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    const ids = [_]u32{ 5, 9, 70 };
    try r.stage(1, &ids);
    try expectSync(try r.acquire(1), &ids);
    try r.release(1);
    const reads = f.reads.load(.monotonic);
    try r.stage(2, &ids);
    try expectSync(try r.acquire(2), &ids);
    try r.release(2);
    try t.expectEqual(reads, f.reads.load(.monotonic));
    try t.expectEqual(@as(usize, 1), r.stats.reused);
    try t.expectEqual(@as(usize, 1), r.stats.staged);
    try r.stage(3, &.{ 5, 9 }); // a different request reads again
    try expectSync(try r.acquire(3), &.{ 5, 9 });
    try r.release(3);
    try t.expect(f.reads.load(.monotonic) > reads);
}

test "async PLE stage: acquire waits on its fence, and a full ring refuses instead of blocking" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    f.gate.store(1, .release);
    try r.stage(1, &.{ 1, 2, 3 });
    inFlight(&f, 0);
    try r.stage(2, &.{4});
    try t.expectError(error.RingFull, r.stage(3, &.{5}));
    const Consumer = struct {
        fn run(rr: *Ring, done: *std.atomic.Value(u32)) void {
            const table = rr.acquire(1) catch return;
            expectSync(table, &.{ 1, 2, 3 }) catch return;
            done.store(1, .release);
        }
    };
    var done: std.atomic.Value(u32) = .init(0);
    const consumer = try std.Thread.spawn(.{}, Consumer.run, .{ r, &done });
    for (0..2000) |_| std.Thread.yield() catch {};
    try t.expectEqual(@as(u32, 0), done.load(.acquire)); // still fenced: its rows are in flight
    f.gate.store(0, .release);
    consumer.join();
    try t.expectEqual(@as(u32, 1), done.load(.acquire));
    try t.expect(waitCount(r) >= 1);
    try r.release(1);
    try expectSync(try r.acquire(2), &.{4});
    try r.release(2);
}

test "async PLE stage: a producer and a consumer race through generations with exact bytes" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    const n = 400;
    const Request = struct {
        fn ids(gen: u64, out: *[maximum]u32) []u32 {
            var x: u64 = gen *% 0x9e3779b97f4a7c15;
            const len = 1 + gen % maximum;
            for (out[0..len]) |*id| {
                x ^= x >> 29;
                x *%= 0xbf58476d1ce4e5b9;
                id.* = @intCast(x % total);
            }
            if (gen % 7 == 0) return out[0..1]; // single-stream steps among the multi-row ones
            return out[0..len];
        }
    };
    const Producer = struct {
        fn run(rr: *Ring, stalled: *std.atomic.Value(u32)) void {
            var buf: [maximum]u32 = undefined;
            var gen: u64 = 1;
            var tries: usize = 0;
            while (gen <= n) : (tries += 1) {
                if (tries > patience or stalled.load(.acquire) != 0) return stalled.store(1, .release);
                rr.stage(gen, Request.ids(gen, &buf)) catch |err| {
                    if (err != error.RingFull) return stalled.store(1, .release);
                    std.Thread.yield() catch {};
                    continue;
                };
                gen += 1;
            }
        }
    };
    var stalled: std.atomic.Value(u32) = .init(0);
    const producer = try std.Thread.spawn(.{}, Producer.run, .{ r, &stalled });
    defer producer.join();
    errdefer stalled.store(1, .release);
    var buf: [maximum]u32 = undefined;
    var gen: u64 = 1;
    var tries: usize = 0;
    while (gen <= n) : (tries += 1) {
        if (tries > patience or stalled.load(.acquire) != 0) return error.RingStalled;
        const table = r.acquire(gen) catch |err| {
            if (err != error.NotStaged) return err;
            std.Thread.yield() catch {};
            continue;
        };
        try expectSync(table, Request.ids(gen, &buf));
        try r.release(gen);
        gen += 1;
    }
    try t.expectEqual(@as(usize, n), r.stats.staged + r.stats.reused);
}

test "async PLE stage: rollback and cancel drop pending generations and leak nothing" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    try r.stage(1, &.{ 1, 2 });
    _ = try r.acquire(1);
    f.gate.store(1, .release);
    const before = f.entered.load(.acquire);
    try r.stage(2, &.{ 3, 4 });
    inFlight(&f, before);
    r.rollback(1); // generation 2 is in flight: it lands and is discarded
    const opener = try openLater(&f);
    try t.expectError(error.NotStaged, r.acquire(2));
    opener.join();
    r.settle();
    try t.expectEqual(@as(usize, 1), r.stats.cancelled);
    try expectSync(&r.slots[0].table, &.{ 1, 2 }); // the lent generation survives the rollback
    try r.release(1);
    try r.stage(2, &.{ 3, 4 }); // the rolled-back generation stages again, from its own read
    try r.stage(3, &.{9});
    r.rollback(0);
    try t.expectError(error.NotStaged, r.acquire(2));
    try t.expectError(error.NotStaged, r.acquire(3));
    r.settle();
    for (r.slots) |slot| try t.expectEqual(stage.State.idle, slot.state);
    f.gate.store(1, .release);
    const last = f.entered.load(.acquire);
    try r.stage(4, &.{ 5, 6 });
    inFlight(&f, last);
    f.gate.store(0, .release); // destroyed straight after, the read still finishing: joined, nothing leaked
}

test "async PLE stage: eviction withdraws reuse, so the next request reads again" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    try r.stage(1, &.{ 8, 9 });
    _ = try r.acquire(1);
    r.evict(); // while lent: the table stays readable
    try expectSync(&r.slots[0].table, &.{ 8, 9 });
    try r.release(1);
    const reads = f.reads.load(.monotonic);
    try r.stage(2, &.{ 8, 9 });
    try expectSync(try r.acquire(2), &.{ 8, 9 });
    try r.release(2);
    try t.expect(f.reads.load(.monotonic) > reads);
    try t.expectEqual(@as(usize, 0), r.stats.reused);
}

test "async PLE stage: planted faults are refused by name, as the synchronous gather refuses them" {
    const Fault = struct { name: []const u8, file: File, ids: []const u32 };
    var truncated = File.init();
    truncated.truncated = 600;
    var short = File.init();
    short.short_at = 576 + 2 * 10;
    var drift = File.init();
    drift.drift = true;
    const faults = [_]Fault{
        .{ .name = "InvalidTensorSpan", .file = truncated, .ids = &.{ 1, 70 } },
        .{ .name = "ShortRead", .file = short, .ids = &.{10} },
        .{ .name = "CheckpointChanged", .file = drift, .ids = &.{ 2, 3 } },
        .{ .name = "InvalidPleRow", .file = File.init(), .ids = &.{ 1, total } },
    };
    for (faults) |fault| {
        const want = syncError(fault.file, fault.ids);
        try t.expectEqualStrings(fault.name, @errorName(want));
        var f = fault.file;
        var slabs: Slabs = .{};
        const r = try ring(&f, &slabs);
        defer r.destroy();
        try r.stage(1, fault.ids);
        try t.expectError(want, r.acquire(1));
        try t.expectError(error.NotStaged, r.acquire(1)); // a failure is handed over once
        f = File.init();
        try r.stage(2, &.{ 4, 5 });
        try expectSync(try r.acquire(2), &.{ 4, 5 });
        try r.release(2);
    }
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    var many: [maximum + 1]u32 = @splat(1);
    try t.expectError(error.InvalidRowCount, r.stage(1, &.{}));
    try t.expectError(error.InvalidRowCount, r.stage(1, &many));
    try t.expectError(error.InvalidGeneration, r.stage(0, &.{1}));
    try t.expectError(error.NotStaged, r.acquire(9));
    try t.expectError(error.NotHeld, r.release(9));
    try r.stage(1, &.{1});
    try t.expectError(error.GenerationStaged, r.stage(1, &.{2}));
    try t.expectError(error.NotHeld, r.release(1)); // staged, not lent
    _ = try r.acquire(1);
    try r.release(1);
    try t.expectError(error.NotHeld, r.release(1)); // released twice
    var bad = shards;
    bad[1].parts[0].length = 32 * 8;
    try t.expectError(error.InconsistentRowWidth, Ring.create(t.allocator, t.io, &f, &bad, maximum, .{ slabs.set(0), slabs.set(1) }));
    const small: [3][]u8 = .{ slabs.bytes[0][0][0..4], slabs.bytes[0][1][0..2], slabs.bytes[0][2][0..2] };
    try t.expectError(error.InvalidRowSlab, Ring.create(t.allocator, t.io, &f, &shards, maximum, .{ slabs.set(0), small }));
}

test "async PLE stage: a rollback while the consumer waits on the fence hands it nothing" {
    var f = File.init();
    var slabs: Slabs = .{};
    const r = try ring(&f, &slabs);
    defer r.destroy();
    f.gate.store(1, .release);
    try r.stage(1, &.{ 1, 2, 3 });
    inFlight(&f, 0);
    const Consumer = struct {
        fn run(rr: *Ring, got: *?anyerror) void {
            _ = rr.acquire(1) catch |err| {
                got.* = err;
                return;
            };
            got.* = error.TestUnexpectedResult; // lent a generation that was rolled back
            rr.release(1) catch {};
        }
    };
    var got: ?anyerror = null;
    const consumer = try std.Thread.spawn(.{}, Consumer.run, .{ r, &got });
    while (waitCount(r) == 0) std.Thread.yield() catch {};
    r.rollback(0);
    f.gate.store(0, .release);
    consumer.join();
    try t.expectEqual(@as(?anyerror, error.NotStaged), got);
    r.settle();
    for (r.slots) |slot| try t.expectEqual(stage.State.idle, slot.state);
}

test {
    _ = @import("ple_stage_race_test.zig");
}
