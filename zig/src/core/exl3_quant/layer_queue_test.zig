//! The layer queue's plan and every schedule of it: serial write order, serial seeds, bytes within the ceiling.
const std = @import("std");
const lq = @import("layer_queue.zig");
const writer = @import("safetensors_writer.zig");

const t = std.testing;
const Job = lq.Job;
const seed: u64 = 0x5446_4558_4C33_0001;

/// Uneven linears with copies between them, in a converter's write order.
const mixed = [_]Job{
    .{ .in = 40, .out = 10, .cost = 9 },
    lq.copy(),
    .{ .in = 10, .out = 30, .cost = 2 },
    .{ .in = 25, .out = 5, .cost = 6 },
    lq.copy(),
    .{ .in = 5, .out = 5, .cost = 1 },
};

const even: [5]Job = @splat(.{ .in = 8, .out = 8, .cost = 4 });

/// Copies after the last linear: the last node still takes them.
const tail = [_]Job{ .{ .in = 1, .out = 1, .cost = 3 }, lq.copy(), .{ .in = 1, .out = 1, .cost = 3 }, lq.copy(), lq.copy() };

/// The serial loop's seeds: quantized linear q (counted from 0, copies skipped) takes seed ^ q.
fn serialSeeds(jobs: []const Job, out: []u64) void {
    var q_count: u64 = 0;
    for (jobs, out) |j, *s| {
        s.* = 0;
        if (j.kind != .quant) continue;
        s.* = seed ^ q_count;
        q_count += 1;
    }
}

test "layer queue: seeds are the serial loop's whatever the workers and nodes" {
    var want: [mixed.len]u64 = undefined;
    serialSeeds(&mixed, &want);
    for (1..lq.max_workers + 1) |w| for (1..lq.max_nodes + 1) |n| {
        var p = try lq.plan(t.allocator, .{ .jobs = &mixed, .workers = @intCast(w), .nodes = @intCast(n), .ceiling = 1 << 20, .seed = seed });
        defer p.deinit(t.allocator);
        try t.expectEqualSlices(u64, &want, p.seeds);
    };
}

test "layer queue: node ranges are contiguous, cover the order and split its cost" {
    for ([_][]const Job{ &mixed, &even, &tail, &.{}, mixed[0..1] }) |jobs| for (1..lq.max_nodes + 1) |n| {
        var p = try lq.plan(t.allocator, .{ .jobs = jobs, .nodes = @intCast(n), .ceiling = 1 << 20, .seed = seed });
        defer p.deinit(t.allocator);
        var q = try lq.plan(t.allocator, .{ .jobs = jobs, .nodes = @intCast(n), .ceiling = 1 << 20, .seed = seed });
        defer q.deinit(t.allocator);
        try t.expectEqual(p.ranges, q.ranges);
        var total: u64 = 0;
        var widest: u64 = 0;
        for (jobs) |j| {
            total += j.cost;
            widest = @max(widest, j.cost);
        }
        var at: u32 = 0;
        for (p.ranges[0..n]) |r| {
            try t.expectEqual(at, r.start);
            try t.expect(r.end >= r.start);
            var cost: u64 = 0;
            for (jobs[r.start..r.end]) |j| cost += j.cost;
            try t.expect(cost * n <= total + widest * n);
            at = r.end;
        }
        try t.expectEqual(@as(u32, @intCast(jobs.len)), at);
    };
}

test "layer queue: refuses workers, nodes and ceilings it cannot run" {
    const a = t.allocator;
    const in: lq.Input = .{ .jobs = &mixed, .workers = 2, .ceiling = 1 << 20, .worker_bytes = 7, .seed = seed };
    for ([_]u32{ 0, lq.max_workers + 1 }) |w| {
        var x = in;
        x.workers = w;
        try t.expectError(error.BadWorkers, lq.plan(a, x));
    }
    for ([_]u32{ 0, lq.max_nodes + 1 }) |n| {
        var x = in;
        x.nodes = n;
        try t.expectError(error.BadNodes, lq.plan(a, x));
    }
    var p = try lq.plan(a, in);
    try t.expectEqual(@as(u64, 14 + 50), p.need);
    p.deinit(a);
    var x = in;
    x.ceiling = 63;
    try t.expectError(error.BudgetTooSmall, lq.plan(a, x));
    x.ceiling = 64;
    var q = try lq.plan(a, x);
    q.deinit(a);
    x.worker_bytes = std.math.maxInt(u64);
    try t.expectError(error.Overflow, lq.plan(a, x));
    try t.expectError(error.Overflow, lq.linear(1 << 32, 1 << 32, 8, false));
    const j = try lq.linear(5120, 2304, 8, true);
    try t.expectEqual(@as(u64, 5120 * 2304 * 4 + 5120 * 5120 * 8), j.in);
    try t.expectEqual(@as(u64, 5120 * 2304 / 2 + (5120 + 2304) * 2), j.out);
}

/// Explores every order of starts, finishes, failures and writes from `q`; checks each state it reaches.
const Walk = struct {
    seen: std.AutoHashMapUnmanaged(u64, void) = .empty,
    fail: bool,
    states: usize = 0,
    widest: u32 = 0,

    fn key(q: *const lq.Queue) u64 {
        var k: u64 = if (q.failed) |f| f + 1 else 0;
        for (q.states) |s| k = k * 8 + @backingInt(s);
        return k;
    }

    fn check(q: *const lq.Queue) !void {
        const p = q.p;
        for (0..p.nodes) |n| {
            var held = p.fixed;
            for (p.ranges[n].start..p.ranges[n].end) |j| held += switch (q.states[j]) {
                .running => p.jobs[j].in + p.jobs[j].out,
                .done => p.jobs[j].out,
                else => 0,
            };
            try t.expectEqual(held, q.held[n]);
            try t.expect(q.held[n] <= p.ceiling and q.peak[n] <= p.ceiling);
        }
        for (q.states, 0..) |s, j| {
            try t.expectEqual(j < q.at, s == .committed);
            if (q.failed) |f| try t.expect(!(s == .committed and j >= f));
        }
    }

    fn run(w: *Walk, q: *const lq.Queue) !void {
        try check(q);
        if ((try w.seen.getOrPut(t.allocator, key(q))).found_existing) return;
        w.states += 1;
        for (q.running[0..q.p.nodes]) |r| w.widest = @max(w.widest, r);
        var moved = false;
        for (0..q.p.nodes) |n| {
            var buf: [8]lq.State = undefined;
            var c = clone(q, &buf);
            const got = c.take(@intCast(n));
            if (q.failed != null) try t.expect(got == null);
            if (got != null) {
                moved = true;
                try w.run(&c);
            }
        }
        for (q.states, 0..) |s, j| if (s == .running) {
            var buf: [8]lq.State = undefined;
            var c = clone(q, &buf);
            try c.finish(@intCast(j));
            moved = true;
            try w.run(&c);
            if (w.fail and q.failed == null) {
                var buf2: [8]lq.State = undefined;
                var d = clone(q, &buf2);
                try d.fail(@intCast(j));
                try w.run(&d);
            }
        };
        var buf: [8]lq.State = undefined;
        var c = clone(q, &buf);
        if (c.commit()) |j| {
            try t.expectEqual(q.at, j);
            moved = true;
            try w.run(&c);
        }
        if (moved) return;
        if (q.failed == null) {
            try t.expect(q.complete());
        } else {
            try t.expect(q.idle());
            c.drop();
            try check(&c);
            for (c.held[0..q.p.nodes]) |h| try t.expectEqual(q.p.fixed, h);
        }
    }

    fn clone(q: *const lq.Queue, buf: *[8]lq.State) lq.Queue {
        var c = q.*;
        @memcpy(buf[0..q.states.len], q.states);
        c.states = buf[0..q.states.len];
        return c;
    }
};

test "layer queue: every schedule on 1-4 workers and nodes writes in order within the ceiling" {
    const a = t.allocator;
    for ([_][]const Job{ &mixed, &even }) |jobs| for (1..lq.max_workers + 1) |w| for (1..lq.max_nodes + 1) |n| {
        for ([_]u64{ 0, 1, 25, 1 << 20 }) |slack| for ([_]bool{ false, true }) |fail| {
            const in: lq.Input = .{ .jobs = jobs, .workers = @intCast(w), .nodes = @intCast(n), .ceiling = 0, .worker_bytes = 3, .seed = seed };
            try t.expectError(error.BudgetTooSmall, lq.plan(a, in));
            var widest_job: u64 = 0;
            for (jobs) |j| widest_job = @max(widest_job, j.in + j.out);
            var sized = in;
            sized.ceiling = 3 * w + widest_job + slack;
            var p = try lq.plan(a, sized);
            defer p.deinit(a);
            var q = try lq.Queue.init(a, &p);
            defer q.deinit(a);
            var walk: Walk = .{ .fail = fail };
            defer walk.seen.deinit(a);
            try walk.run(&q);
            try t.expect(walk.states > jobs.len);
            if (slack == 1 << 20 and jobs.len >= w * n) try t.expectEqual(@as(u32, @intCast(w)), walk.widest);
        };
    };
}

/// A stand-in quantizer: an output that changes with its job's seed and size.
fn output(a: std.mem.Allocator, s: u64, j: Job) ![]u8 {
    const out = try a.alloc(u8, j.out);
    var r = std.Random.DefaultPrng.init(s);
    r.random().bytes(out);
    return out;
}

/// The converter's jobs written through the shard writer: serially, or by the queue finishing the newest job first.
fn write(a: std.mem.Allocator, dir: []const u8, jobs: []const Job, workers: u32, nodes: u32) !writer.FinishInfo {
    var sw = try writer.ShardWriter.init(a, t.io, dir, .{ .max_shard_bytes = 48 });
    defer sw.deinit();
    var p = try lq.plan(a, .{ .jobs = jobs, .workers = workers, .nodes = nodes, .ceiling = 1 << 20, .seed = seed });
    defer p.deinit(a);
    var seeds: [16]u64 = undefined;
    serialSeeds(jobs, seeds[0..jobs.len]);
    var outs: [16]?[]u8 = @splat(null);
    defer for (outs) |o| if (o) |b| a.free(b);
    var q = try lq.Queue.init(a, &p);
    defer q.deinit(a);
    var started: [16]u32 = undefined;
    var ns: usize = 0;
    while (!q.complete()) {
        var any = false;
        for (0..nodes) |n| while (q.take(@intCast(n))) |j| {
            try t.expectEqual(seeds[j], p.seeds[j]);
            outs[j] = try output(a, p.seeds[j], jobs[j]);
            started[ns] = j;
            ns += 1;
            any = true;
        };
        while (q.commit()) |j| {
            var name: [16]u8 = undefined;
            try sw.addTensor(try std.fmt.bufPrint(&name, "t.{d}", .{j}), "U8", &.{jobs[j].out}, outs[j].?);
            any = true;
        }
        if (ns > 0) {
            ns -= 1;
            try q.finish(started[ns]);
            any = true;
        }
        if (!any) return error.Stuck;
    }
    return sw.finish();
}

test "layer queue: out-of-order finishes write the serial shards byte for byte" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(base);
    const jobs = [_]Job{
        .{ .in = 4, .out = 20, .cost = 5 }, .{ .in = 4, .out = 12, .cost = 3 }, .{ .in = 4, .out = 4, .cost = 1 },
        .{ .in = 4, .out = 30, .cost = 7 }, .{ .in = 4, .out = 8, .cost = 2 },  .{ .in = 4, .out = 16, .cost = 4 },
        .{ .in = 4, .out = 24, .cost = 6 },
    };
    const serial = try std.fs.path.join(a, &.{ base, "serial" });
    defer a.free(serial);
    const info = try write(a, serial, &jobs, 1, 1);
    try t.expect(info.num_shards >= 3);
    for ([_][2]u32{ .{ 4, 1 }, .{ 2, 3 }, .{ 3, 4 } }) |wn| {
        const dir = try std.fmt.allocPrint(a, "{s}/w{d}n{d}", .{ base, wn[0], wn[1] });
        defer a.free(dir);
        const got = try write(a, dir, &jobs, wn[0], wn[1]);
        try t.expectEqual(info.num_shards, got.num_shards);
        for (0..info.num_shards + 1) |i| {
            var name: [64]u8 = undefined;
            const file = if (i == info.num_shards) "model.safetensors.index.json" else try std.fmt.bufPrint(&name, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ i + 1, info.num_shards });
            const x = try readAll(a, serial, file);
            defer a.free(x);
            const y = try readAll(a, dir, file);
            defer a.free(y);
            try t.expectEqualSlices(u8, x, y);
        }
    }
}

fn readAll(a: std.mem.Allocator, dir: []const u8, file: []const u8) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, file });
    defer a.free(path);
    return std.Io.Dir.cwd().readFileAlloc(t.io, path, a, .limited(1 << 20));
}

test "layer queue: a take whose bytes would pass u64 refuses with nothing changed, then runs once bytes are written" {
    const a = t.allocator;
    const big = [_]Job{ .{ .in = 1 << 63, .out = 1 << 62, .cost = 1 }, .{ .in = 1 << 63, .out = 1 << 62, .cost = 1 } };
    var p = try lq.plan(a, .{ .jobs = &big, .workers = 2, .ceiling = std.math.maxInt(u64), .seed = seed });
    defer p.deinit(a);
    var q = try lq.Queue.init(a, &p);
    defer q.deinit(a);
    try t.expectEqual(@as(?u32, 0), q.take(0));
    // held 3 << 62 then 1 << 62: each sum with job 1 passes maxInt(u64), the second by one byte
    for ([_]bool{ false, true }) |finished| {
        if (finished) try q.finish(0);
        const held = q.held[0];
        try t.expectEqual(@as(?u32, null), q.take(0));
        try t.expectEqual(lq.State.waiting, q.states[1]);
        try t.expectEqual(@as(u32, if (finished) 0 else 1), q.running[0]);
        try t.expectEqual(held, q.held[0]);
        try t.expectEqual(@as(u64, 3 << 62), q.peak[0]);
        try t.expectEqual(@as(u32, 1), q.next[0]);
    }
    try t.expectEqual(@as(?u32, 0), q.commit());
    try t.expectEqual(@as(?u32, 1), q.take(0));
    try t.expectEqual(@as(u64, 3 << 62), q.held[0]);
}

test "layer queue: a linear's packed bytes are the quantizer's over k and n padded to 128" {
    const params = @import("params.zig");
    const shapes = [_][2]u64{ .{ 5184, 2336 }, .{ 64, 64 }, .{ 4160, 192 }, .{ 5120, 2304 } };
    for (shapes) |s| for ([_]u16{ 3, 8, 16 }) |halves| {
        const kp = try params.pad128(s[0]);
        const np = try params.pad128(s[1]);
        const tiles = (kp / params.tile_dim) * (np / params.tile_dim);
        // trellis i16 words per tile, then the suh and svh f16 scales, as metal_engine retains them
        const want = tiles * (params.Width{ .halves = halves }).tileWords() * 2 + (kp + np) * 2;
        try t.expectEqual(@as(u64, want), (try lq.linear(s[0], s[1], halves, false)).out);
    };
    try t.expect((try lq.linear(5184, 2336, 8, false)).out > 5184 * 2336 / 2 + (5184 + 2336) * 2);
}
