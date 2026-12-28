//! Per-phase request gauges and queue/admission Prometheus rendering tests.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const metrics = @import("metrics.zig");
const load_metrics = @import("load_metrics.zig");
const Metrics = metrics.Metrics;

const RenderStub = struct {
    info_value: api.Info = .{},
    status_value: api.Status = .{ .running = 1, .waiting = 2, .generation_tokens = 3 },
    memory_value: ?api.Memory = null,
};

fn has(body: []const u8, text: []const u8) bool {
    return std.mem.indexOf(u8, body, text) != null;
}

fn checkUniqueFamilies(body: []const u8) !void {
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(std.testing.allocator);
    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "# TYPE ")) continue;
        const name = line["# TYPE ".len..std.mem.lastIndexOfScalar(u8, line, ' ').?];
        if (try seen.fetchPut(std.testing.allocator, name, {}) != null) return error.DuplicateMetricFamily;
    }
}

test "admission metrics name each fixed reason and the reservations held" {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try metrics.renderAdmission(&out.writer, .{
        .inflight = 2,
        .peak = 4,
        .principals = 1,
        .admitted = 10,
        .rejected_global = 3,
        .rejected_key = 5,
        .rejected_capacity = 0,
        .rejected_rate = 7,
        .rate_buckets = 3,
    });
    for ([_][]const u8{
        "tensorfold:admission_inflight 2\n",                              "tensorfold:admission_inflight_peak 4\n",
        "tensorfold:admission_accepted_total 10\n",                       "tensorfold:admission_rejected_total{reason=\"global_limit\"} 3\n",
        "tensorfold:admission_rejected_total{reason=\"key_limit\"} 5\n",  "tensorfold:admission_rejected_total{reason=\"principal_capacity\"} 0\n",
        "tensorfold:admission_rejected_total{reason=\"rate_limit\"} 7\n", "tensorfold:admission_rate_buckets 3\n",
    }) |line| try std.testing.expect(has(out.written(), line));
}

test "the queue phase renders only when phase metrics are on, and adds nothing else" {
    const gpa = std.testing.allocator;
    var off: Metrics = .{ .gpa = gpa };
    var on: Metrics = .{ .gpa = gpa, .phases = true };
    for ([_]*Metrics{ &off, &on }) |m| {
        m.note(std.testing.io, 10, 0, 3, 0, 0, 2, 1.0, null, null, 0.25, null);
        m.noteQueue(std.testing.io, 0.3);
    }
    try std.testing.expectEqual(@as(u64, 0), off.queue.n);
    try std.testing.expectEqual(@as(u64, 1), on.queue.counts[4]);
    const stub: RenderStub = .{};
    var a: std.Io.Writer.Allocating = .init(gpa);
    defer a.deinit();
    var b: std.Io.Writer.Allocating = .init(gpa);
    defer b.deinit();
    try off.render(std.testing.io, &a.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    try on.render(std.testing.io, &b.writer, stub.status_value, &.{}, stub.info_value, stub.memory_value, 4096);
    try std.testing.expect(!has(a.written(), "request_queue"));
    try std.testing.expect(has(b.written(), "tensorfold:request_queue_seconds_sum 0.3\n"));
    try std.testing.expect(has(b.written(), "tensorfold:request_queue_time_seconds_bucket{le=\"0.5\"} 1\n"));
    for ([_]*Metrics{ &off, &on }) |m| {
        var parked: std.Io.Writer.Allocating = .init(gpa);
        defer parked.deinit();
        try m.renderParked(std.testing.io, &parked.writer, .{ .parked = true });
        try std.testing.expectEqual(m.phases, has(parked.written(), "request_queue_seconds_count 1\n"));
        try std.testing.expectEqual(m.phases, has(parked.written(), "request_queue_time_seconds_count 1\n"));
    }
    var kept: [2]std.ArrayList(u8) = .{ .empty, .empty };
    defer for (&kept) |*k| k.deinit(gpa);
    for ([_][]const u8{ a.written(), b.written() }, &kept) |body, *k| {
        var lines = std.mem.splitScalar(u8, body, '\n');
        while (lines.next()) |line| if (!has(line, "request_queue") and !has(line, "process_")) {
            try k.appendSlice(gpa, line);
            try k.append(gpa, '\n');
        };
    }
    try std.testing.expectEqualStrings(kept[0].items, kept[1].items);
}

test "render exposes per-phase gauges with Prometheus HELP, TYPE and compatibility mirrors" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    var idle: std.Io.Writer.Allocating = .init(gpa);
    defer idle.deinit();
    try m.render(std.testing.io, &idle.writer, .{ .running = 0, .prefilling = 0, .decoding = 0, .waiting = 0 }, &.{}, .{}, null, 4096);
    try checkUniqueFamilies(idle.written());
    for ([_][]const u8{
        "# HELP tensorfold:requests_prefilling Requests whose prompt is currently being prefilled.\n# TYPE tensorfold:requests_prefilling gauge\ntensorfold:requests_prefilling 0\n",
        "# HELP tensorfold:requests_decoding Requests past their first token generating output.\n# TYPE tensorfold:requests_decoding gauge\ntensorfold:requests_decoding 0\n",
        "# HELP tensorfold:num_requests_prefilling Requests whose prompt is currently being prefilled. A mirror of tensorfold:requests_prefilling.\n# TYPE tensorfold:num_requests_prefilling gauge\ntensorfold:num_requests_prefilling 0\n",
        "# HELP tensorfold:num_requests_decoding Requests past their first token generating output. A mirror of tensorfold:requests_decoding.\n# TYPE tensorfold:num_requests_decoding gauge\ntensorfold:num_requests_decoding 0\n",
    }) |block| try std.testing.expect(has(idle.written(), block));
    var mixed: std.Io.Writer.Allocating = .init(gpa);
    defer mixed.deinit();
    try m.render(std.testing.io, &mixed.writer, .{ .running = 5, .prefilling = 2, .decoding = 3, .waiting = 1 }, &.{}, .{}, null, 4096);
    try checkUniqueFamilies(mixed.written());
    for ([_][]const u8{
        "tensorfold:requests_running 5\n",
        "tensorfold:requests_prefilling 2\n",
        "tensorfold:requests_decoding 3\n",
        "tensorfold:requests_waiting 1\n",
        "tensorfold:num_requests_running 5\n",
        "tensorfold:num_requests_prefilling 2\n",
        "tensorfold:num_requests_decoding 3\n",
    }) |line| try std.testing.expect(has(mixed.written(), line));
    var unknown: std.Io.Writer.Allocating = .init(gpa);
    defer unknown.deinit();
    try m.render(std.testing.io, &unknown.writer, .{ .running = 2, .prefilling = null, .decoding = null }, &.{}, .{}, null, 4096);
    try std.testing.expect(has(unknown.written(), "tensorfold:requests_running 2\n"));
    for ([_][]const u8{ "requests_prefilling", "requests_decoding", "num_requests_prefilling", "num_requests_decoding" }) |name|
        try std.testing.expect(!has(unknown.written(), name));
}

test "render exposes parked omission and stale resident per-phase gauges" {
    const gpa = std.testing.allocator;
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    var parked: std.Io.Writer.Allocating = .init(gpa);
    defer parked.deinit();
    try m.renderParked(std.testing.io, &parked.writer, .{ .parked = true, .running = 3, .prefilling = 1, .decoding = 2 });
    for ([_][]const u8{ "requests_running", "requests_prefilling", "requests_decoding", "num_requests_prefilling", "num_requests_decoding" }) |name|
        try std.testing.expect(!has(parked.written(), name));
    var stale: std.Io.Writer.Allocating = .init(gpa);
    defer stale.deinit();
    try m.renderParked(std.testing.io, &stale.writer, .{ .parked = false, .running = 3, .prefilling = 1, .decoding = 2, .waiting = 4 });
    try checkUniqueFamilies(stale.written());
    for ([_][]const u8{
        "tensorfold:requests_running 3\n",
        "tensorfold:requests_prefilling 1\n",
        "tensorfold:requests_decoding 2\n",
        "tensorfold:num_requests_prefilling 1\n",
        "tensorfold:num_requests_decoding 2\n",
    }) |line| try std.testing.expect(has(stale.written(), line));
}

const PhaseBox = struct {
    mutex: std.Io.Mutex = .init,
    prefilled: usize = 0,
    done: ?api.Reason = null,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => b.prefilled += 1,
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }

    fn waitPrefilled(b: *@This()) void {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const seen = b.prefilled > 0 or b.done != null;
            b.mutex.unlock(std.testing.io);
            if (seen) return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn wait(b: *@This()) api.Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }

    fn sink(b: *@This()) api.Sink {
        return .{ .ctx = b, .event = event };
    }
};

const PhaseHook = struct {
    hold_entered: std.atomic.Value(bool) = .init(false),
    hold_release: std.atomic.Value(bool) = .init(false),
    paused_stream: ?*lanes.Stream = null,

    fn hook(ctx: *anyopaque, s: *lanes.Stream, chunk: usize) void {
        const h: *@This() = @ptrCast(@alignCast(ctx));
        if (chunk != 0) return;
        if (s.prompt()[0] == 10) {
            s.paused = true;
            h.paused_stream = s;
        } else if (s.prompt()[0] == 20) {
            h.hold_entered.store(true, .release);
            while (!h.hold_release.load(.acquire)) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
    }
};

fn scrapeText(gpa: std.mem.Allocator, m: *Metrics, ledger: *api.load_ledger.Ledger, host: *api.LaneHost) ![]u8 {
    const snap = ledger.read();
    var status: api.Status = .{};
    host.engine().status(&status, &.{});
    if (snap.requests) |r| {
        status.running = r.running;
        status.prefilling = r.prefilling;
        status.decoding = r.decoding;
        status.waiting = r.waiting;
        status.preemptions = r.requeued + r.yields;
    }
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    try m.render(std.testing.io, &out.writer, status, &.{}, .{}, null, 4096);
    try load_metrics.render(&out.writer, snap, .{ .model = "test" });
    return out.toOwnedSlice();
}

test "render exposes live LaneHost prefill-to-decode transition, concurrency and cancel cleanup" {
    const gpa = std.testing.allocator;
    var cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa, .prefill_chunks = 2 };
    defer target.deinit();
    var hook: PhaseHook = .{};
    target.prefill_hook = PhaseHook.hook;
    target.prefill_hook_ctx = &hook;
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(gpa, std.testing.io, &core, .{ .lanes = 2 });
    defer host.stop();
    var ledger: api.load_ledger.Ledger = .init(std.testing.io);
    ledger.attach(host.engine());
    defer ledger.detach(false);
    var m: Metrics = .{ .gpa = gpa };
    defer m.deinit();
    try host.start();
    const idle = try scrapeText(gpa, &m, &ledger, &host);
    defer gpa.free(idle);
    try checkUniqueFamilies(idle);
    try std.testing.expect(has(idle, "tensorfold:requests_running 0\n"));
    try std.testing.expect(has(idle, "tensorfold:requests_prefilling 0\n"));
    try std.testing.expect(has(idle, "tensorfold:requests_decoding 0\n"));
    const p_dec = [_]u32{ 10, 2, 3, 4 };
    const p_pre = [_]u32{ 20, 5, 6, 7 };
    const r_dec: api.Request = .{ .prompt = &p_dec, .max_tokens = 8 };
    const r_pre: api.Request = .{ .prompt = &p_pre, .max_tokens = 8 };
    var b_dec: PhaseBox = .{};
    var b_pre: PhaseBox = .{};
    try host.engine().submit(1, &r_dec, b_dec.sink());
    b_dec.waitPrefilled();
    try host.engine().submit(2, &r_pre, b_pre.sink());
    while (!hook.hold_entered.load(.acquire)) {
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    const mixed = try scrapeText(gpa, &m, &ledger, &host);
    defer gpa.free(mixed);
    try checkUniqueFamilies(mixed);
    for ([_][]const u8{
        "tensorfold:requests_running 2\n",
        "tensorfold:requests_prefilling 1\n",
        "tensorfold:requests_decoding 1\n",
        "tensorfold:num_requests_prefilling 1\n",
        "tensorfold:num_requests_decoding 1\n",
    }) |line| try std.testing.expect(has(mixed, line));
    host.engine().cancel(1);
    host.engine().cancel(2);
    hook.hold_release.store(true, .release);
    try std.testing.expectEqual(api.Reason.cancelled, b_dec.wait());
    try std.testing.expectEqual(api.Reason.cancelled, b_pre.wait());
    while (ledger.read().requests.?.running != 0) {
        std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    const cleared = try scrapeText(gpa, &m, &ledger, &host);
    defer gpa.free(cleared);
    try std.testing.expect(has(cleared, "tensorfold:requests_running 0\n"));
    try std.testing.expect(has(cleared, "tensorfold:requests_prefilling 0\n"));
    try std.testing.expect(has(cleared, "tensorfold:requests_decoding 0\n"));
}

test "render exposes engine round timing only with phase metrics and a reporting host" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |enabled| for ([_]bool{ false, true }) |reports| {
        var m: Metrics = .{ .gpa = gpa, .phases = enabled };
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var status: api.Status = .{};
        if (reports) status.round_metrics = .{
            .step = .{ .calls = 3, .ns = 1_500_000_000 },
            .verify = .{ .calls = 2, .ns = 500_000_000 },
            .draft = .{ .calls = 1, .ns = 1_000_000 },
        };
        try m.render(std.testing.io, &out.writer, status, &.{}, .{}, null, 4096);
        try checkUniqueFamilies(out.written());
        for ([_][]const u8{
            "tensorfold:engine_rounds_total 3\n",
            "tensorfold:engine_step_seconds_sum 1.5\n",
            "tensorfold:engine_verify_calls_total 2\n",
            "tensorfold:engine_verify_seconds_sum 0.5\n",
            "tensorfold:engine_draft_calls_total 1\n",
            "tensorfold:engine_draft_seconds_sum 0.001\n",
        }) |line| try std.testing.expectEqual(enabled and reports, has(out.written(), line));
    };
}
