//! lanes.invariance on DeepSeek's lane backend over the CPU twin: a reply alone equals it in any cohort (#8506).
const std = @import("std");
const lanes = @import("lanes");
const inv = lanes.invariance;
const be = lanes.backend;
const Stream = lanes.Stream;
const twin = @import("twin.zig");
const ln = @import("lanes.zig");
const depth = @import("depth.zig");

const gpa = std.testing.allocator;

/// The lane backend settings a run serves with (the #8506 probe's: joint pricing, zero depth, copies, the pass).
pub const Setup = struct {
    joint: u2 = 1,
    skip: bool = true,
    spec: bool = false,
    copies: bool = false,
    plain_streams: usize = 0,
    hybrid: bool = false,
};

/// A planted control: the target's pick for a row moves when the round holds another stream's window.
pub const Fault = enum { none, peer_pick };

const dims: twin.Dims = .{ .vocab = 512, .bigram = 8.0, .head = 0.08 };
const slots: u32 = inv.max_streams;
const prompt_base = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4 };
const ids = [inv.max_streams][]const u8{ "reference", "peer1", "peer2", "peer3", "peer4", "peer5", "peer6", "peer7" };

/// The reference stream's draw positions as the backend sees them (first, queue and every verify row).
const Recorder = struct {
    inner: be.Backend,
    vt: be.Backend.VTable = undefined,
    fault: Fault = .none,
    reference: ?*Stream = null,
    trace: std.ArrayList(u64) = .empty,
    overlap: bool = false,

    fn backend(r: *Recorder) be.Backend {
        r.vt = r.inner.vtable.*;
        r.vt.first = first;
        r.vt.queue = queue;
        r.vt.verify = verify;
        var out = r.inner;
        out.vtable = &r.vt;
        return out;
    }

    fn note(r: *Recorder, s: *Stream, position: u64) !void {
        if (r.reference == s) try r.trace.append(gpa, position);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const r = recording.?;
        try r.note(s, position);
        return r.inner.vtable.first(ptr, s, position);
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const r = recording.?;
        try r.note(s, position);
        return r.inner.vtable.queue(ptr, s, feed, position);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const r = recording.?;
        var has_reference = false;
        for (windows) |w| if (w.stream == r.reference) {
            has_reference = true;
            for (w.positions) |position| try r.trace.append(gpa, position);
        };
        if (has_reference and windows.len > 1) r.overlap = true;
        try r.inner.vtable.verify(ptr, windows, out);
        // the planted control: a peer in the round moves the last row's pick (row-count-dependent arithmetic)
        if (r.fault == .peer_pick and windows.len > 1) for (windows, out) |w, o| {
            if (w.stream == r.reference) o.sampled[o.sampled.len - 1] = (o.sampled[o.sampled.len - 1] + 1) % dims.vocab;
        };
    }
};

/// The one run in flight (the backend's callbacks find their recorder here; runs never overlap).
var recording: ?*Recorder = null;

fn samplingFor(plan: inv.Plan, index: usize) ?lanes.Sampling {
    if (!plan.keyed) return null;
    return .{ .seed = plan.seed +% index, .temperature = 1.0, .top_p = 0.95 };
}

/// The latest token the reference's serial decode first emits within its budget: its natural stop.
fn naturalEos(plan: inv.Plan) !u32 {
    const t = try twin.Twin.init(gpa, dims, 1);
    defer t.deinit();
    const out = try t.serial(0, &prompt_base, plan.reference_max_new, samplingFor(plan, 0), null);
    defer gpa.free(out);
    var i = out.len;
    while (i > 10) : (i -= 1) {
        if (std.mem.indexOfScalar(u32, out[0 .. i - 1], out[i - 1]) == null) return out[i - 1];
    }
    return error.NoNaturalStop;
}

fn addDue(round: u64, e: *lanes.Engine, plan: inv.Plan, streams: []Stream, joins: []u64) !void {
    for (streams, joins, 0..) |*s, *joined, i| {
        if (joined.* != inv.no_round) continue;
        const wanted = plan.joins[i];
        const due = if (wanted == inv.finish_join) streams[0].finished else round >= wanted;
        if (due) {
            joined.* = round;
            try e.addStream(s);
        }
    }
}

fn markLeaves(streams: []Stream, leaves: []u64, round: u64) void {
    for (streams, leaves) |*s, *leave| {
        if (s.finished and leave.* == inv.no_round) leave.* = round;
    }
}

/// The Runner: one plan on a fresh twin, drafter and lane backend, the reference's evidence into `out`.
pub const Dsv41Runner = struct {
    setup: Setup = .{},
    fault: Fault = .none,

    pub fn gate(r: *Dsv41Runner) inv.Runner {
        return .{ .ptr = r, .callback = run };
    }

    fn run(ptr: *anyopaque, plan: inv.Plan, out: *inv.Observation) anyerror!void {
        const r: *Dsv41Runner = @ptrCast(@alignCast(ptr));
        if (plan.restore_at > 0) return error.RestoreUnsupported; // the twin target keeps no prompt cache
        const t = try twin.Twin.init(gpa, dims, slots + 1);
        defer t.deinit();
        const d = try twin.Drafter.init(gpa, t, slots + 1);
        defer d.deinit();
        var c = try @import("lanes_test.zig").servedCosts(gpa);
        defer c.deinit(gpa);
        var set: depth.Settings = .{ .joint = r.setup.joint, .skip = r.setup.skip, .plain_streams = r.setup.plain_streams };
        if (r.setup.hybrid) set.hybrid = .{ .enabled = true, .max_rows = 32 };
        const x = try ln.Lanes.init(gpa, t.target(), d.pass(), c, .{ .shape = d.shape, .slots = slots, .depth = set, .spec = .{ .on = r.setup.spec } });
        defer x.deinit();
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var cfg = try lanes.Config.init(gpa, try x.model(arena.allocator(), 64), 16, 15);
        defer cfg.deinit(gpa);
        cfg.timed = false;
        var clock: lanes.fake.FixedClock = .{};
        var recorder: Recorder = .{ .inner = x.backend(), .fault = if (plan.cohort > 1) r.fault else .none };
        defer recorder.trace.deinit(gpa);
        recording = &recorder;
        defer recording = null;
        var engine = lanes.Engine.init(gpa, &cfg, recorder.backend(), clock.clock());
        defer engine.deinit();
        x.attach(&engine);
        const n: usize = plan.cohort;
        const eos = [_]u32{if (plan.stop == .natural) try naturalEos(plan) else 0};
        var prompts: [inv.max_streams][prompt_base.len]u32 = undefined;
        var streams: [inv.max_streams]Stream = undefined;
        var proposers: [inv.max_streams]lanes.SuffixLookup = undefined;
        var made: usize = 0;
        defer for (streams[0..made], proposers[0..made]) |*s, *p| {
            s.deinit(gpa);
            p.deinit();
        };
        for (0..n) |i| {
            prompts[i] = prompt_base;
            if (i > 0) prompts[i][0] += @intCast(i * 3);
            proposers[i] = try lanes.SuffixLookup.init(gpa, .{ .min_match = 4 });
            streams[i] = Stream.init(gpa, .{
                .id = ids[i],
                .prompt = &prompts[i],
                .max_new = if (i == 0) plan.reference_max_new else plan.peer_max_new[i],
                .eos = if (i == 0 and plan.stop == .natural) &eos else &.{},
                .sampling = samplingFor(plan, i),
                .drafts = plan.drafts,
                .proposer = if (r.setup.copies) proposers[i].proposer() else null,
            }) catch |e| {
                proposers[i].deinit();
                return e;
            };
            made += 1;
        }
        recorder.reference = &streams[0];
        var joins: [inv.max_streams]u64 = @splat(inv.no_round);
        defer for (streams[0..made], joins[0..made]) |*s, joined| {
            if (joined != inv.no_round and !s.finished) engine.discard(s);
        };
        var leaves: [inv.max_streams]u64 = @splat(inv.no_round);
        var round: u64 = 0;
        try addDue(round, &engine, plan, streams[0..n], joins[0..n]);
        markLeaves(streams[0..n], leaves[0..n], round);
        var complete = false;
        while (round < 256 and !complete) : (round += 1) {
            complete = true;
            for (0..n) |i| complete = complete and joins[i] != inv.no_round and leaves[i] != inv.no_round;
            if (complete) break;
            const emitted_before = streams[0].emitted().len;
            const trace_before = recorder.trace.items.len;
            try engine.step();
            // a verify records every row's position before the commit: keep the committed rows' alone
            const kept = trace_before + streams[0].emitted().len - emitted_before;
            if (recorder.trace.items.len < kept) return error.MissingCommittedPositions;
            recorder.trace.items.len = kept;
            try addDue(round + 1, &engine, plan, streams[0..n], joins[0..n]);
            markLeaves(streams[0..n], leaves[0..n], round + 1);
        }
        if (!complete) return error.ScheduleStalled;
        const emitted = streams[0].emitted();
        if (out.tokens.len < emitted.len or out.rng_positions.len < recorder.trace.items.len) return error.ObservationTooSmall;
        @memcpy(out.tokens[0..emitted.len], emitted);
        @memcpy(out.rng_positions[0..recorder.trace.items.len], recorder.trace.items);
        out.token_count = emitted.len;
        out.rng_count = recorder.trace.items.len;
        out.finished = streams[0].finished;
        out.reason = streams[0].reason;
        out.accepted = streams[0].accepted;
        out.cached = streams[0].cached;
        out.overlap = recorder.overlap;
        out.join_rounds = joins;
        out.leave_rounds = leaves;
    }
};

const Buffers = struct {
    tokens_a: [64]u32 = undefined,
    tokens_b: [64]u32 = undefined,
    positions_a: [128]u64 = undefined,
    positions_b: [128]u64 = undefined,
};

/// lanes.invariance.check's matrix without prefix restores over `cohorts`: every phase, drafts, keys and stop.
pub fn checkSetup(setup: Setup, cohorts: []const u8) !void {
    var b: Buffers = .{};
    var solo: inv.Observation = .{ .tokens = &b.tokens_a, .rng_positions = &b.positions_a };
    var batch: inv.Observation = .{ .tokens = &b.tokens_b, .rng_positions = &b.positions_b };
    var runner: Dsv41Runner = .{ .setup = setup };
    for (cohorts) |cohort| for ([_]inv.Phase{ .before, .mid, .finish }) |phase| for ([_]bool{ false, true }) |drafts| {
        for ([_]bool{ false, true }) |keyed| for ([_]inv.Stop{ .length, .natural }) |stop| {
            try inv.checkPlan(runner.gate(), inv.makePlan(cohort, phase, drafts, keyed, false, stop), &solo, &batch);
        };
    };
}

const all_cohorts = [_]u8{ 2, 4, 8 };

test "dsv41 lane invariance: twin cohorts 2, 4 and 8 equal the solo reply, default backend" {
    try checkSetup(.{}, &all_cohorts);
}

test "dsv41 lane invariance: joint pricing with zero depth and copies (#8506's drafted shared rounds)" {
    try checkSetup(.{ .joint = 2, .copies = true }, &all_cohorts);
}

test "dsv41 lane invariance: the speculative pass and the Hybrid Spark copy tail over shared rounds" {
    try checkSetup(.{ .joint = 2, .spec = true }, &all_cohorts);
    try checkSetup(.{ .joint = 2, .hybrid = true }, &all_cohorts);
}

// a plain-switch cohort must fall below the switch before the reference ends, so the batch still keeps drafts
test "dsv41 lane invariance: the plain switch at 2 and 3 streams (the serve default and #8506's workaround)" {
    try checkSetup(.{ .joint = 2, .plain_streams = 2 }, &.{2});
    try checkSetup(.{ .joint = 2, .plain_streams = 3, .copies = true, .spec = true }, &.{ 2, 4 });
}

test "dsv41 lane invariance: a pick that moves with the round's peers is caught as a token mismatch" {
    var b: Buffers = .{};
    var solo: inv.Observation = .{ .tokens = &b.tokens_a, .rng_positions = &b.positions_a };
    var batch: inv.Observation = .{ .tokens = &b.tokens_b, .rng_positions = &b.positions_b };
    var runner: Dsv41Runner = .{ .setup = .{ .joint = 2 }, .fault = .peer_pick };
    for ([_]bool{ false, true }) |drafts| {
        const plan = inv.makePlan(2, .before, drafts, false, false, .length);
        try std.testing.expectError(error.TokenMismatch, inv.checkPlan(runner.gate(), plan, &solo, &batch));
    }
    runner.fault = .none;
    try inv.checkPlan(runner.gate(), inv.makePlan(2, .before, true, false, false, .length), &solo, &batch);
    try std.testing.expectError(error.RestoreUnsupported, runner.gate().run(inv.makePlan(2, .before, true, false, true, .length), &solo));
}
