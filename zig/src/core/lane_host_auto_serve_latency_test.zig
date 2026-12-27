//! auto_serve_tuner live evidence: per-stream latency samples, the locked sample and their prefill decisions.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const host = @import("lane_host.zig");
const tuner = @import("auto_serve_tuner/root.zig");
const latency = @import("lane_host_latency.zig");
const auto_serve = @import("lane_host_auto_serve.zig");
const t = std.testing;
const LaneHost = host.LaneHost;
const Job = LaneHost.Job;

const gib: u64 = 1024 * 1024 * 1024;
const ms: i96 = std.time.ns_per_ms;
const t0: i96 = 100 * std.time.ns_per_s; // every fake stream is admitted here
const prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6 };
const reply: api.Request = .{ .prompt = &prompt, .max_tokens = 64 };
const long_prompt: [4096]u32 = @splat(7);

fn testProfile() tuner.HardwareProfile {
    return .{
        .backend = .cuda,
        .free_memory_bytes = 64 * gib,
        .bandwidth_gbps = 1000,
        .compute_tflops = 200,
        .model_weight_bytes = 16 * gib,
        .kv_bytes_per_token = 65536,
        .vram_headroom_bytes = 4 * gib,
        .min_context_tokens = 2048,
        .max_model_context = 65536,
        .supports_speculative = true,
        .unified_memory = false,
    };
}

fn withHost(comptime body: fn (*LaneHost) anyerror!void) !void {
    const a = t.allocator;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .speculate = true, .drafts = 7 }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, t.io, &core, .{ .lanes = 2, .context_window = 16384 });
    defer {
        @import("lane_host_end.zig").closeAll(&h);
        h.stop();
    }
    try body(&h);
}

/// Fake streams: admitted at `t0`, first token 50 ms later; the recorder sees what the delivery hook would.
const Sim = struct {
    jobs: [16]Job = undefined,
    ptrs: [16]*Job = undefined,
    n: usize = 0,
    rec: latency.Recorder = .{},
    window_tokens: u64 = 0, // tokens delivered inside the window ending at `now`: the aggregate rate's input
    now: i96 = t0 + 3000 * ms,

    fn init(s: *Sim, h: *LaneHost, n: usize, request: *const api.Request) []*Job {
        s.n = n;
        for (0..n) |i| {
            s.jobs[i] = .{ .host = h, .id = i + 1, .request = request, .sink = undefined, .submitted = t0, .admitted_ns = t0 };
            s.ptrs[i] = &s.jobs[i];
        }
        return s.ptrs[0..n];
    }

    fn deliver(s: *Sim, i: usize, tokens: usize, at: i96) void {
        s.rec.delivered(&s.jobs[i], tokens, at);
        if (at >= s.now - latency.window_ns) s.window_tokens += tokens;
    }

    /// Each stream delivers `tokens` every `period` (phases spread); each `slow_every`th gap is `slow` instead.
    fn cadence(s: *Sim, period: i96, tokens: usize, slow_every: usize, slow: i96) void {
        for (0..s.n) |i| {
            var at = t0 + 50 * ms + @divTrunc(period * @as(i96, @intCast(i)), @as(i96, @intCast(s.n)));
            var k: usize = 0;
            while (at <= s.now) : (k += 1) {
                s.deliver(i, tokens, at);
                at += if (slow_every > 0 and k % slow_every == slow_every - 1) slow else period;
            }
        }
    }

    /// The live window for these streams beside a prefill moving at 4000 tok/s with its chunk cap in use.
    fn window(s: *Sim, queued: []const *Job, admitted: []const *Job) tuner.TelemetryWindow {
        const taken: latency.Taken = .{
            .lat = latency.measure(&s.rec, queued, admitted, s.now),
            .admitted = admitted.len,
            .decoded_tokens = s.window_tokens,
            .prefill_rate = 4000,
            .prefill_at = s.now,
        };
        var w = auto_serve.windowOf(taken, s.now);
        w.mixed_traffic = true;
        w.prefill_cap_used = true;
        return w;
    }
};

fn canaryDecision(h: *LaneHost, chunk: u32, w: tuner.TelemetryWindow) !tuner.StepDecision {
    h.share.tokens = chunk;
    try h.auto_serve.enable(.canary, testProfile(), .{}, chunk);
    return (try h.auto_serve.observe(h, w)).?;
}

test "auto_serve_tuner live: p95 TPOT is per stream, so 16 down to 1 streams at 100 ms all shrink 1024 to 512" {
    try withHost(struct {
        fn run(h: *LaneHost) !void {
            var last_samples: u32 = std.math.maxInt(u32);
            for ([_]usize{ 16, 8, 4, 2, 1 }) |n| {
                var sim: Sim = .{};
                const jobs = sim.init(h, n, &reply);
                sim.cadence(100 * ms, 1, 0, 0);
                const w = sim.window(&.{}, jobs);
                const d = try canaryDecision(h, 1024, w);
                try t.expectEqual(@as(u32, 512), h.share.tokens); // 1000 / aggregate tok/s: 6 ms, 2048
                try t.expectEqual(tuner.ActionKind.slo_shrink, d.action);
                try t.expectEqual(@as(u32, 100), w.p95_tpot_ms); // the same at every stream count
                try t.expect(w.tpot_samples >= 19 * n and w.tpot_samples < last_samples);
                try t.expect(w.decode_tok_per_s >= 10 * n); // only aggregate throughput scales with n
                try t.expectEqual(@as(u32, 0), w.stalled_streams);
                last_samples = w.tpot_samples;
            }
        }
    }.run);
}

test "auto_serve_tuner live: speculative bursts count apart and give a per-token interval" {
    var sim: Sim = .{};
    const jobs = sim.init(undefined, 2, &reply);
    sim.cadence(100 * ms, 4, 0, 0);
    const s = latency.measure(&sim.rec, &.{}, jobs, sim.now);
    try t.expectEqual(@as(u32, 25), s.p95_tpot_ms);
    try t.expectEqual(@as(u64, 0), s.singles);
    try t.expect(s.bursts >= 58 and s.burst_tokens == 4 * s.bursts);
}

test "auto_serve_tuner live: a long prefill stalling short decoders shrinks; its own wait is TTFT, not TPOT" {
    try withHost(struct {
        fn run(h: *LaneHost) !void {
            var sim: Sim = .{};
            const decoders = sim.init(h, 4, &reply);
            sim.cadence(20 * ms, 1, 5, 150 * ms); // each fifth gap waits out a prefill chunk
            var long_request = reply;
            long_request.prompt = &long_prompt;
            var long: Job = .{ .host = h, .id = 99, .request = &long_request, .sink = undefined, .submitted = t0, .admitted_ns = t0 };
            const admitted = [_]*Job{ decoders[0], decoders[1], decoders[2], decoders[3], &long };
            const w = sim.window(&.{}, &admitted);
            try t.expectEqual(@as(u32, 150), w.p95_tpot_ms);
            try t.expectEqual(@as(u32, 3000), w.p95_ttft_ms); // the unanswered long prompt's 3 s so far
            const alone = latency.measure(&sim.rec, &.{}, decoders, sim.now);
            try t.expectEqual(alone.tpot_samples, w.tpot_samples); // the filling prompt adds no inter-token sample
            const d = try canaryDecision(h, 1024, w);
            try t.expectEqual(tuner.ActionKind.slo_shrink, d.action);
            try t.expectEqual(@as(u32, 512), h.share.tokens);

            var smooth: Sim = .{};
            _ = smooth.init(h, 4, &reply);
            smooth.cadence(20 * ms, 1, 0, 0);
            const calm = smooth.window(&.{}, &.{});
            try t.expectEqual(@as(u32, 20), calm.p95_tpot_ms);
            try t.expectEqual(tuner.ActionKind.probe_started, (try canaryDecision(h, 1024, calm)).action);
        }
    }.run);
}

test "auto_serve_tuner live: a stalled lane refuses promotion, and alone it is unknown rather than fast" {
    try withHost(struct {
        fn run(h: *LaneHost) !void {
            var sim: Sim = .{};
            const jobs = sim.init(h, 5, &reply);
            sim.n = 4;
            sim.cadence(20 * ms, 1, 0, 0);
            sim.deliver(4, 1, t0 + 50 * ms);
            sim.deliver(4, 1, sim.now - 2100 * ms); // silent since, its last gap before the window
            const healthy = sim.window(&.{}, jobs[0..4]);
            try t.expectEqual(tuner.ActionKind.probe_started, (try canaryDecision(h, 1024, healthy)).action);
            const w = sim.window(&.{}, jobs);
            try t.expectEqual(@as(u32, 1), w.stalled_streams);
            try t.expectEqual(healthy.tpot_samples + 1, w.tpot_samples); // its open 2.1 s gap joins the samples
            try t.expectEqual(@as(u32, 20), w.p95_tpot_ms);
            try t.expectEqual(tuner.ActionKind.steady, (try canaryDecision(h, 1024, w)).action);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);

            var only: Sim = .{};
            const lone = only.init(h, 1, &reply);
            only.deliver(0, 1, t0 + 50 * ms); // its first token, then nothing for 2.95 s
            const quiet = only.window(&.{}, lone);
            try t.expectEqual(@as(u32, 1), quiet.tpot_samples);
            try t.expectEqual(@as(u32, 2950), quiet.p95_tpot_ms);
            try t.expectEqual(tuner.ActionKind.steady, (try canaryDecision(h, 1024, quiet)).action);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
        }
    }.run);
}

test "auto_serve_tuner live: too few samples refuse promotion; none is unknown, not the old 25 ms default" {
    try withHost(struct {
        fn run(h: *LaneHost) !void {
            var sim: Sim = .{};
            _ = sim.init(h, 1, &reply);
            for (0..4) |k| sim.deliver(0, 1, sim.now - 20 * ms + 5 * ms * @as(i96, @intCast(k)));
            const w = sim.window(&.{}, &.{});
            try t.expectEqual(@as(u32, 3), w.tpot_samples);
            try t.expectEqual(@as(u32, 5), w.p95_tpot_ms); // fast-looking, but three gaps prove nothing
            try t.expectEqual(tuner.ActionKind.steady, (try canaryDecision(h, 1024, w)).action);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            var none: Sim = .{};
            const empty = none.window(&.{}, &.{});
            try t.expectEqual(@as(u32, 0), empty.tpot_samples);
            try t.expectEqual(@as(u32, 0), empty.p95_tpot_ms);
            try t.expectEqual(tuner.ActionKind.steady, (try canaryDecision(h, 1024, empty)).action);
        }
    }.run);
}

test "auto_serve_tuner live: queue wait is measured per request, queued ones included" {
    var sim: Sim = .{};
    const jobs = sim.init(undefined, 3, &reply);
    sim.rec.admitted(jobs[0], sim.now - 500 * ms); // waited 2.5 s before admission
    jobs[1].submitted = sim.now - 40 * ms; // still queued
    jobs[2].submitted = sim.now - 4 * ms;
    const s = latency.measure(&sim.rec, jobs[1..3], &.{}, sim.now);
    try t.expectEqual(@as(u32, 3), s.queue_samples);
    try t.expectEqual(@as(u32, 2500), s.p95_queue_ms);
}

test "auto_serve_tuner live: a sample counts the host's real failures and never fabricates health" {
    try withHost(struct {
        fn run(h: *LaneHost) !void {
            h.share.tokens = 512;
            try h.auto_serve.enable(.shadow, testProfile(), .{}, 512);
            h.auto_serve.sample_interval_ns = 0;
            h.load.failures[0] += 2;
            h.auto_serve.tick(h);
            try t.expectEqual(@as(u32, 2), h.auto_serve.last_window.?.error_count);
            h.auto_serve.tick(h);
            try t.expectEqual(@as(u32, 0), h.auto_serve.last_window.?.error_count);
            try t.expectEqual(@as(u32, 0), h.auto_serve.last_window.?.tpot_samples);
            try t.expectEqual(tuner.ActionKind.steady, h.auto_serve.last_decision.?.action);
        }
    }.run);
}

const Tally = struct {
    finished: std.atomic.Value(usize) = .init(0),
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const tally: *Tally = @ptrCast(@alignCast(ctx));
        if (e.* == .finished) _ = tally.finished.fetchAdd(1, .acq_rel);
    }
};

test "auto_serve_tuner live: samples stay consistent under concurrent submit, cancel and sample" {
    const a = t.allocator;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var h = LaneHost.init(a, t.io, &core, .{ .lanes = 2 });
    try h.auto_serve.enable(.shadow, testProfile(), .{}, h.share.tokens);
    h.auto_serve.sample_interval_ns = 0; // the engine thread samples after every round
    try h.start();
    defer h.stop();

    var tally: Tally = .{};
    var accepted = std.atomic.Value(usize).init(0);
    var stop = std.atomic.Value(bool).init(false);
    const request: api.Request = .{ .prompt = &prompt, .max_tokens = 6 };
    const Worker = struct {
        fn submit(e: api.Engine, base: u64, req: *const api.Request, sink: *Tally, ok: *std.atomic.Value(usize)) void {
            for (0..150) |i| {
                if (e.submit(base + i, req, .{ .ctx = sink, .event = Tally.event })) |_| {
                    _ = ok.fetchAdd(1, .acq_rel);
                } else |_| {}
            }
        }
        fn cancel(e: api.Engine, done: *std.atomic.Value(bool)) void {
            var id: u64 = 0;
            while (!done.load(.acquire)) : (id +%= 7) {
                e.cancel(1000 + id % 450);
                if (id % 8 == 0) std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
            }
        }
        fn sample(hp: *LaneHost, done: *std.atomic.Value(bool), seen: *usize) void {
            while (!done.load(.acquire)) {
                const now = std.Io.Clock.awake.now(hp.io).toNanoseconds();
                const taken = latency.take(hp, now);
                std.debug.assert(taken.lat.queue_samples >= taken.queued);
                seen.* = @max(seen.*, taken.queued);
                // unpaced, this loop re-takes the barging host mutex before its woken engine thread runs, starving it
                std.Io.sleep(t.io, .fromMicroseconds(50), .awake) catch {};
            }
        }
    };
    var seen: usize = 0;
    var others: [2]std.Thread = undefined;
    others[0] = try std.Thread.spawn(.{}, Worker.cancel, .{ h.engine(), &stop });
    others[1] = try std.Thread.spawn(.{}, Worker.sample, .{ &h, &stop, &seen });
    var submitters: [3]std.Thread = undefined;
    for (&submitters, 0..) |*th, k| th.* = try std.Thread.spawn(.{}, Worker.submit, .{ h.engine(), 1000 + 150 * k, &request, &tally, &accepted });
    for (submitters) |th| th.join();
    var waited: usize = 0;
    while (tally.finished.load(.acquire) < accepted.load(.acquire) and waited < 10000) : (waited += 1)
        std.Io.sleep(t.io, .fromMilliseconds(2), .awake) catch {};
    stop.store(true, .release);
    for (others) |th| th.join();
    try t.expectEqual(accepted.load(.acquire), tally.finished.load(.acquire));
    try t.expect(accepted.load(.acquire) > 0);
    try t.expect(h.auto_serve.observations > 0);
    h.mutex.lockUncancelable(h.io);
    defer h.mutex.unlock(h.io);
    try t.expect(h.auto_serve.lat.queue.len > 0);
}
