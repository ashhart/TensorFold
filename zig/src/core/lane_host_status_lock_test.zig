//! A status read must never wait for another status read (issue 3200): a slow source read holds no lock.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const LaneHost = @import("lane_host.zig").LaneHost;
const Event = api.Event;
const Request = api.Request;

/// A health source the test parks the reader inside: `read` signals `entered`, then waits for `release`.
const Gate = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    calls: std.atomic.Value(u32) = .init(0),

    fn read(ctx: *anyopaque) bool {
        const g: *Gate = @ptrCast(@alignCast(ctx));
        if (g.calls.fetchAdd(1, .monotonic) != 0) return true; // only the first read parks
        g.entered.store(true, .release);
        // auto-release: under the old code the caller holds the host's lock here, so nothing else can set `release`
        var ms: usize = 0;
        while (!g.release.load(.acquire) and ms < 1500) : (ms += 1)
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        return true;
    }
};

const Tally = struct {
    tokens: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(bool) = .init(false),

    fn event(ctx: *anyopaque, id: api.Id, e: *const Event) void {
        _ = id;
        const t: *@This() = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .tokens => |toks| _ = t.tokens.fetchAdd(toks.len, .monotonic),
            .finished => t.done.store(true, .release),
            else => {},
        }
    }
};

/// Threads that read the status without a pause until `join`; one that fails to start leaves none running.
const Readers = struct {
    threads: [4]std.Thread = undefined,
    up: usize = 0,
    stop: std.atomic.Value(bool) = .init(false),
    reads: std.atomic.Value(u32) = .init(0),
    mixed: std.atomic.Value(u32) = .init(0),

    fn start(r: *Readers, engine: api.Engine) !void {
        while (r.up < r.threads.len) : (r.up += 1) r.threads[r.up] = try std.Thread.spawn(.{}, run, .{ r, engine });
    }
    fn run(r: *Readers, engine: api.Engine) void {
        while (!r.stop.load(.acquire)) {
            var s: api.Status = .{};
            var buf: [8]u32 = undefined;
            engine.status(&s, &buf);
            var same = s.streams == s.generation_tokens % 5; // what the mixed test's writer keeps
            for (buf[0..s.streams]) |x| same = same and x == s.generation_tokens;
            if (!same) _ = r.mixed.fetchAdd(1, .monotonic);
            _ = r.reads.fetchAdd(1, .monotonic);
        }
    }
    fn more(r: *Readers, n: u32) !void {
        const to = r.reads.load(.monotonic) + n;
        for (0..10_000) |_| { // 10 s
            if (r.reads.load(.monotonic) >= to) return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
    fn join(r: *Readers) void {
        r.stop.store(true, .release);
        for (r.threads[0..r.up]) |t| t.join();
        r.up = 0;
    }
};

test "status: a read parked in a slow source read does not block the next read" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var gate: Gate = .{};
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    host.health = .{ .ctx = &gate, .read = Gate.read };
    try host.start();
    defer host.stop();

    // The reader's first status read parks inside health.read: a dashboard polling a slow backend counter.
    const Reader = struct {
        fn run(engine: api.Engine, gated: *Gate) void {
            _ = gated;
            var status: api.Status = .{};
            var stream_tokens: [8]u32 = undefined;
            engine.status(&status, &stream_tokens); // parks inside the gate's read
            engine.status(&status, &stream_tokens); // one more read after the release
        }
    };
    var reader = try std.Thread.spawn(.{}, Reader.run, .{ host.engine(), &gate });
    defer reader.join();

    var waited: usize = 0;
    while (!gate.entered.load(.acquire) and waited < 2000) : (waited += 1)
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    try std.testing.expect(gate.entered.load(.acquire)); // the reader is parked inside health.read

    // The next read must not wait for it: the reader holds no host lock.
    var status: api.Status = .{};
    var stream_tokens: [8]u32 = undefined;
    const began = std.Io.Clock.awake.now(std.testing.io).toNanoseconds();
    host.engine().status(&status, &stream_tokens);
    const waited_ns = std.Io.Clock.awake.now(std.testing.io).toNanoseconds() - began;
    try std.testing.expect(waited_ns < 200 * std.time.ns_per_ms); // it returned while the reader was parked
    try std.testing.expect(status.healthy); // and it read a whole snapshot

    gate.release.store(true, .release);

    // The request still runs and finishes normally.
    var tally: Tally = .{};
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    var request: Request = .{ .prompt = &prompt, .max_tokens = 64 };
    _ = try host.engine().submit(1, &request, .{ .ctx = &tally, .event = Tally.event });
    var deadline: usize = 0;
    while (!tally.done.load(.acquire) and deadline < 8000) : (deadline += 1)
        std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch {};
    try std.testing.expect(tally.done.load(.acquire)); // the request finishes normally
    try std.testing.expect(tally.tokens.load(.monotonic) >= 8); // with its tokens
}

/// A health source every read pays for: the shape of a backend counter that costs the reader time.
const Slow = struct {
    fn read(ctx: *anyopaque) bool {
        _ = ctx;
        std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch {};
        return true;
    }
};

test "status: a reader hammering the status during rounds never makes the round wait" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    host.health = .{ .ctx = &host, .read = Slow.read };
    try host.start();
    defer host.stop();

    var tally: Tally = .{};
    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    var request: Request = .{ .prompt = &prompt, .max_tokens = 64 };
    _ = try host.engine().submit(1, &request, .{ .ctx = &tally, .event = Tally.event });

    // Wait for the request to be running: the baseline counts only the readers' waits.
    var status: api.Status = .{};
    var stream_tokens: [8]u32 = undefined;
    var waited: usize = 0;
    while (waited < 4000) : (waited += 1) {
        host.engine().status(&status, &stream_tokens);
        if (status.running > 0) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch {};
    }
    const baseline = host.st.round_waits.load(.monotonic);

    // Four monitoring clients poll the status as fast as they can while the round runs.
    var readers: Readers = .{};
    defer readers.join();
    try readers.start(host.engine());

    var deadline: usize = 0;
    while (!tally.done.load(.acquire) and deadline < 10000) : (deadline += 1)
        std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch {};
    try std.testing.expect(tally.done.load(.acquire)); // the request finished under the hammering
    try std.testing.expectEqual(baseline, host.st.round_waits.load(.monotonic)); // and no round waited for a reader
}

test "status: idle decode marks expire individually at read time" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();

    const status = @import("lane_host_status.zig");
    var job: LaneHost.Job = undefined;
    job.delivered = 1; // not a first delivery: 4 rows through 5
    status.noteDecoded(&host, &job, 5);
    host.decoded.items[0].at -= std.time.ns_per_s; // stagger the two marks' expiry inside the rolling window
    status.noteDecoded(&host, &job, 5);
    var value: api.Status = .{};
    host.engine().status(&value, &.{});
    try std.testing.expectEqual(@as(f64, 4), value.decode_tokens_per_second);

    std.Io.sleep(std.testing.io, .fromMilliseconds(1100), .awake) catch {};
    host.engine().status(&value, &.{});
    try std.testing.expectEqual(@as(f64, 2), value.decode_tokens_per_second); // only the older mark expired

    std.Io.sleep(std.testing.io, .fromMilliseconds(1100), .awake) catch {};
    host.engine().status(&value, &.{});
    try std.testing.expectEqual(@as(f64, 0), value.decode_tokens_per_second);
}

test "status: a held slot keeps its whole snapshot, and holds off its next writer" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();
    const status = @import("lane_host_status.zig");

    try host.st.live_tokens.append(gpa, 42);
    status.publish(&host);
    const registered = status.front(host.st.seq.load(.acquire));
    _ = host.st.readers[registered].fetchAdd(1, .acq_rel);
    const held = host.st.snaps[registered];
    host.st.live_generated = 7; // the next snapshot differs
    var first_done = std.atomic.Value(bool).init(false);
    var finished = std.atomic.Value(bool).init(false);
    const Writer = struct {
        fn run(h: *LaneHost, first: *std.atomic.Value(bool), done: *std.atomic.Value(bool)) void {
            @import("lane_host_status.zig").publish(h);
            first.store(true, .release);
            @import("lane_host_status.zig").publish(h); // this targets the registered slot and must wait
            done.store(true, .release);
        }
    };
    var writer = try std.Thread.spawn(.{}, Writer.run, .{ &host, &first_done, &finished });
    var waited: usize = 0;
    while (!first_done.load(.acquire) and waited < 2000) : (waited += 1)
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch {};
    const completed_first = first_done.load(.acquire);
    const finished_before_release = finished.load(.acquire);
    const kept = host.st.snaps[registered];
    _ = host.st.readers[registered].fetchSub(1, .acq_rel);
    writer.join();
    try std.testing.expect(completed_first);
    try std.testing.expect(!finished_before_release);
    try std.testing.expectEqualDeep(held, kept);
    try std.testing.expectEqual(@as(u64, 7), host.st.snaps[registered].generation_tokens); // written once let go
    try std.testing.expect(finished.load(.acquire));
    try std.testing.expectEqual(@as(u32, 0), host.st.readers[registered].load(.acquire));
}

test "status: reads under a busy writer are never mixed from two snapshots" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();
    var readers: Readers = .{};
    defer readers.join();
    try readers.start(host.engine());
    try readers.more(50);
    var before: u32 = 0;
    var during: u32 = 0; // reads between the first publish and the last
    var i: usize = 0; // each snapshot's count, number of streams and contexts all follow from i
    while (i < 20_000 or (i < 2_000_000 and during < 1_000)) : (i += 1) {
        during = readers.reads.load(.monotonic) - before;
        host.st.live_generated = i;
        host.st.live_tokens.clearRetainingCapacity();
        try host.st.live_tokens.appendNTimes(gpa, @intCast(i), i % 5);
        @import("lane_host_status.zig").publish(&host);
        if (i == 0) before = readers.reads.load(.monotonic);
    }
    readers.join();
    try std.testing.expect(during >= 1_000);
    try std.testing.expectEqual(@as(u32, 0), readers.mixed.load(.monotonic));
}

test "status: readers that never pause may overlap a stop once nothing submits, and then find the host empty" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    for (0..20) |_| {
        var target: lanes.fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
        defer core.deinit();
        var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
        var stopped = false;
        defer if (!stopped) host.stop();
        for (0..2) |_| { // both slots hold lists
            try host.st.live_tokens.appendNTimes(gpa, 9, 4);
            @import("lane_host_status.zig").noteDecodedBatch(&host, 5, 0);
        }
        var readers: Readers = .{};
        defer readers.join();
        try readers.start(host.engine());
        try readers.more(50);
        host.stop();
        stopped = true;
        try readers.more(50);
        readers.join();
        var s: api.Status = .{};
        var buf: [4]u32 = undefined;
        host.engine().status(&s, &buf);
        try std.testing.expectEqual(@as(usize, 0), s.streams);
        try std.testing.expectEqual(@as(f64, 0), s.decode_tokens_per_second);
    }
}

test "status: terminal close publishes no queued or live work" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();
    const status = @import("lane_host_status.zig");

    var tally: Tally = .{};
    const request: Request = .{ .prompt = &.{ 3, 1, 4 }, .max_tokens = 1 };
    _ = try host.engine().submit(1, &request, .{ .ctx = &tally, .event = Tally.event });
    try host.st.live_tokens.append(gpa, 17);
    host.st.live_generated = 3;
    status.publish(&host);
    var value: api.Status = .{};
    var buf: [1]u32 = undefined;
    host.engine().status(&value, &buf);
    try std.testing.expectEqual(@as(u32, 1), value.waiting);
    try std.testing.expectEqual(@as(usize, 1), value.streams);

    @import("lane_host_end.zig").closeAll(&host);
    host.engine().status(&value, &buf);
    try std.testing.expectEqual(@as(u32, 0), value.running);
    try std.testing.expectEqual(@as(u32, 0), value.waiting);
    try std.testing.expectEqual(@as(usize, 0), value.streams);
    try std.testing.expectEqual(@as(u64, 0), value.generation_tokens);
    try std.testing.expectEqual(@as(?u32, null), value.fill_prompt_tokens);
    try std.testing.expectEqual(@as(?u32, null), value.fill_tokens_left);
    try std.testing.expect(!value.fill_unknown);
    try std.testing.expectEqual(@as(u64, 0), value.fill_run);
    try std.testing.expect(tally.done.load(.acquire));
}

test "status: deliverPending batches one snapshot publish and decode mark per round" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const trace_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/trace.jsonl", .{tmp.sub_path});
    defer gpa.free(trace_path);
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    host.trace = try @import("lane_trace.zig").Trace.open(gpa, std.testing.io, trace_path);
    defer host.stop();

    const FinishProbe = struct {
        host: *LaneHost,
        tokens: usize = 0,
        finished: bool = false,
        running_at_finish: u32 = 99,
        decode_at_finish: u64 = 0,
        rate_at_finish: f64 = 0,

        fn event(ctx: *anyopaque, _: api.Id, e: *const Event) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            switch (e.*) {
                .tokens => |ts| p.tokens += ts.len,
                .finished => {
                    var st: api.Status = .{};
                    p.host.engine().status(&st, &.{});
                    p.running_at_finish = st.running;
                    p.rate_at_finish = st.decode_tokens_per_second;
                    p.decode_at_finish = p.host.load.decode;
                    p.finished = true;
                },
                else => {},
            }
        }
    };
    const prompt = [_]u32{ 3, 1, 4 };
    const req: Request = .{ .prompt = &prompt, .max_tokens = 8 };
    var probes: [4]FinishProbe = .{
        .{ .host = &host },
        .{ .host = &host },
        .{ .host = &host },
        .{ .host = &host },
    };
    var jobs: [4]*LaneHost.Job = undefined;
    for (&jobs, 0..) |*slot, i| {
        const j = try gpa.create(LaneHost.Job);
        j.* = .{ .host = &host, .id = i + 1, .seq = i, .request = &req, .sink = .{ .ctx = &probes[i], .event = FinishProbe.event } };
        j.stream = try lanes.Stream.init(gpa, .{ .id = "s", .prompt = &prompt, .max_new = 8 });
        j.proposer = try lanes.SuffixLookup.init(gpa, .{ .min_match = 4 });
        j.started = true;
        // First two streams deliver their initial token (delivered == 0); last two already delivered 1 token.
        if (i < 2) {
            try j.stream.context.appendSlice(gpa, &.{10});
        } else {
            j.delivered = 1;
            try j.stream.context.appendSlice(gpa, &.{ 10, 11, 12 });
        }
        try host.admitted.append(gpa, j);
        slot.* = j;
    }
    defer for (host.admitted.items) |j| {
        j.stream.deinit(gpa);
        j.proposer.deinit();
        gpa.destroy(j);
    };

    const seq_before = host.st.seq.load(.acquire);
    @import("lane_host_end.zig").deliverPending(&host);
    const seq_after = host.st.seq.load(.acquire);
    try std.testing.expectEqual(@as(u32, 2), seq_after - seq_before); // one publish for all four streams
    try std.testing.expectEqual(@as(usize, 1), host.decoded.items.len);
    try std.testing.expectEqual(@as(u64, 6), host.decoded.items[0].tokens); // 1 + 1 + 2 + 2
    try std.testing.expectEqual(@as(u64, 4), host.load.decode); // 6 total minus 2 first-token deliveries
    var value: api.Status = .{};
    host.engine().status(&value, &.{});
    try std.testing.expectEqual(@as(f64, 3), value.decode_tokens_per_second);

    // Next round: job 0 emits 1 token and finishes; jobs 1..3 emit 1 token each and keep running.
    try jobs[0].stream.context.append(gpa, 20);
    jobs[0].stream.finished = true;
    jobs[0].stream.reason = .length;
    for (jobs[1..]) |j| try j.stream.context.append(gpa, 21);
    const seq_round2 = host.st.seq.load(.acquire);
    @import("lane_host_end.zig").deliverPending(&host);
    try std.testing.expect(probes[0].finished);
    try std.testing.expectEqual(@as(u32, 3), probes[0].running_at_finish); // removed before .finished
    try std.testing.expectEqual(@as(u64, 5), probes[0].decode_at_finish); // final token flushed before .finished
    try std.testing.expectEqual(@as(f64, 3.5), probes[0].rate_at_finish); // (6 + 1) / 2.0
    try std.testing.expectEqual(@as(u64, 8), host.load.decode); // 5 + 3 surviving streams
    try std.testing.expectEqual(@as(u32, 4), host.st.seq.load(.acquire) - seq_round2); // finish + round end

    // Close the trace before reading; every stream's delivery kept its own decode trace line.
    @import("lane_trace.zig").drop(&host.trace);
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, trace_path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    const Line = struct { kind: []const u8, id: u64, rows_from: usize, rows_to: usize };
    var decode_lines: usize = 0;
    var it = std.mem.tokenizeScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const parsed = try std.json.parseFromSlice(Line, gpa, raw, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        if (std.mem.eql(u8, parsed.value.kind, "decode")) decode_lines += 1;
    }
    try std.testing.expectEqual(@as(usize, 8), decode_lines); // 4 streams x 2 rounds
}

test "status: batched delivery preserves order across finishers, cancel, logprobs and status callback" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 4 });
    defer host.stop();

    const Probe = struct {
        engine: api.Engine,
        cancel_after: ?usize = null,
        mutex: std.Io.Mutex = .init,
        prefills: usize = 0,
        tokens: usize = 0,
        logprobs: usize = 0,
        pending_lp: usize = 0,
        order_ok: bool = true,
        status_polls: usize = 0,
        reason: ?api.Reason = null,
        running_at_finish: u32 = 99,

        fn event(ctx: *anyopaque, id: api.Id, e: *const Event) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.mutex.lockUncancelable(std.testing.io);
            defer p.mutex.unlock(std.testing.io);
            var st: api.Status = .{};
            switch (e.*) {
                .prefilled => {
                    if (p.prefills != 0 or p.tokens != 0 or p.logprobs != 0) p.order_ok = false;
                    p.prefills += 1;
                },
                .logprobs => |rows| {
                    if (p.prefills != 1 or p.pending_lp != 0 or p.reason != null) p.order_ok = false;
                    p.logprobs += rows.len;
                    p.pending_lp = rows.len;
                },
                .tokens => |ts| {
                    if (p.prefills != 1 or p.pending_lp != ts.len or p.reason != null) p.order_ok = false;
                    p.pending_lp = 0;
                    p.tokens += ts.len;
                    p.engine.status(&st, &.{});
                    p.status_polls += 1;
                    if (p.cancel_after) |limit| if (p.tokens >= limit) p.engine.cancel(id);
                },
                .finished => |f| {
                    if (p.pending_lp != 0 or p.reason != null) p.order_ok = false;
                    p.engine.status(&st, &.{});
                    p.status_polls += 1;
                    p.running_at_finish = st.running;
                    p.reason = f.reason;
                },
                else => {},
            }
        }
        fn done(p: *@This()) bool {
            p.mutex.lockUncancelable(std.testing.io);
            defer p.mutex.unlock(std.testing.io);
            return p.reason != null;
        }
    };

    const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
    const eng = host.engine();
    var probes = [_]Probe{
        .{ .engine = eng },
        .{ .engine = eng },
        .{ .engine = eng },
        .{ .engine = eng, .cancel_after = 2 },
    };
    const reqs = [_]Request{
        .{ .prompt = &prompt, .max_tokens = 4, .logprobs = 2, .drafts = false },
        .{ .prompt = &prompt, .max_tokens = 4, .logprobs = 2, .drafts = false },
        .{ .prompt = &prompt, .max_tokens = 6, .logprobs = 2, .drafts = false },
        .{ .prompt = &prompt, .max_tokens = 64, .logprobs = 2, .drafts = false },
    };
    for (&reqs, &probes, 0..) |*r, *p, i| {
        try eng.submit(i + 1, r, .{ .ctx = p, .event = Probe.event });
    }
    try host.start();
    var waited: usize = 0;
    while (waited < 5000) : (waited += 1) {
        if (probes[0].done() and probes[1].done() and probes[2].done() and probes[3].done()) break;
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    for (&probes) |*p| {
        try std.testing.expect(p.done());
        try std.testing.expect(p.order_ok);
        try std.testing.expectEqual(p.tokens, p.logprobs);
        try std.testing.expect(p.status_polls >= 2);
    }
    try std.testing.expectEqual(api.Reason.length, probes[0].reason.?);
    try std.testing.expectEqual(api.Reason.length, probes[1].reason.?);
    try std.testing.expectEqual(api.Reason.length, probes[2].reason.?);
    try std.testing.expectEqual(api.Reason.cancelled, probes[3].reason.?);
    try std.testing.expectEqual(@as(usize, 4), probes[0].tokens);
    try std.testing.expectEqual(@as(usize, 4), probes[1].tokens);
    try std.testing.expectEqual(@as(usize, 6), probes[2].tokens);
    try std.testing.expect(probes[3].tokens >= 2 and probes[3].tokens < 64);

    // Final host status and decode counter reflect every delivered post-prefill token.
    host.lock();
    const final_decode = host.load.decode;
    host.unlock();
    var final_st: api.Status = .{};
    eng.status(&final_st, &.{});
    try std.testing.expectEqual(@as(u32, 0), final_st.running);
    try std.testing.expectEqual(@as(u32, 0), final_st.waiting);
    const total_tokens = probes[0].tokens + probes[1].tokens + probes[2].tokens + probes[3].tokens;
    try std.testing.expectEqual(@as(u64, total_tokens - 4), final_decode);
}
