//! DeepSeek-V4.1 lanes.invariance runner harness: solo vs cohort token and bit-exact top-k logit verifier.
const std = @import("std");
const Allocator = std.mem.Allocator;
const lanes = @import("lanes");
const inv = lanes.invariance;
const be = lanes.backend;
const Stream = lanes.Stream;
const dsv41_lanes = @import("draft/lanes.zig");
const costs_mod = @import("draft/costs.zig");
const bi = @import("batch_invariance.zig");

const model_mod = @import("invariance_model.zig");
const SimTarget = model_mod.SimTarget;
const SimPass = model_mod.SimPass;
const evalRowLogits = model_mod.evalRowLogits;
const selectToken = model_mod.selectToken;
pub const DriftMode = model_mod.DriftMode;
pub const vocab_size = model_mod.vocab_size;
pub const top_k: usize = bi.top_k;
pub const max_steps: usize = 64;
pub const max_cohort = inv.max_streams;
pub const max_history = model_mod.max_history;

pub const StepRecord = bi.StepRecord;
pub const StreamTrace = bi.StreamTrace;
pub const DivergenceKind = bi.DivergenceKind;
pub const Divergence = bi.Divergence;
pub const compareTraces = bi.compareTraces;

const stream_ids = [inv.max_streams][]const u8{
    "reference", "peer1", "peer2", "peer3", "peer4", "peer5", "peer6", "peer7",
};
const base_prompt = model_mod.base_prompt;

const TraceBackend = struct {
    gpa: Allocator,
    inner: be.Backend,
    reference: ?*Stream = null,
    trace: std.ArrayList(u64) = .empty,
    overlap: bool = false,

    fn deinit(self: *TraceBackend) void {
        self.trace.deinit(self.gpa);
    }

    fn backend(self: *TraceBackend) be.Backend {
        return .{ .ptr = self, .vtable = &vtable, .chunk_invariant = self.inner.chunk_invariant };
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefill,
        .first = first,
        .queue = queue,
        .read = read,
        .verify = verify,
        .keep = keep,
        .draft = draft,
        .probabilities = probabilities,
        .tree = heldTree,
        .held = heldChain,
        .release = release,
        .first_masked = firstMasked,
        .first_row = firstRow,
    };

    fn from(ptr: *anyopaque) *TraceBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        return from(ptr).inner.prefill(s);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const self = from(ptr);
        if (self.reference == s) try self.trace.append(self.gpa, position);
        return self.inner.first(s, position);
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const self = from(ptr);
        if (self.reference == s) try self.trace.append(self.gpa, position);
        return self.inner.queue(s, feed, position);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return from(ptr).inner.read(handle);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = from(ptr);
        var has_ref = false;
        for (windows) |w| if (w.stream == self.reference) {
            has_ref = true;
            for (w.positions) |pos| try self.trace.append(self.gpa, pos);
        };
        if (has_ref and windows.len > 1) self.overlap = true;
        return self.inner.verify(windows, out);
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        return from(ptr).inner.keep(windows, paths);
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        return from(ptr).inner.draft(requests);
    }

    fn probabilities(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        return from(ptr).inner.vtable.probabilities.?(from(ptr).inner.ptr, s, out);
    }

    fn heldTree(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?lanes.stream.Held {
        return from(ptr).inner.vtable.tree.?(from(ptr).inner.ptr, s, gpa);
    }

    fn heldChain(ptr: *anyopaque, s: *Stream, out: []u32) anyerror!void {
        return from(ptr).inner.vtable.held.?(from(ptr).inner.ptr, s, out);
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        from(ptr).inner.release(s);
    }

    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) anyerror!u64 {
        const self = from(ptr);
        if (self.reference == s) try self.trace.append(self.gpa, position);
        return self.inner.vtable.first_masked.?(self.inner.ptr, s, position, mask);
    }

    fn firstRow(ptr: *anyopaque, s: *Stream) anyerror!lanes.logprob.Row {
        return from(ptr).inner.vtable.first_row.?(from(ptr).inner.ptr, s);
    }
};

/// Real DeepSeek-V4.1 host invariance harness driving draft/lanes.zig, Depth(joint=2), rowtab and SuffixLookup.
pub const Harness = struct {
    gpa: Allocator,
    policy: bi.Config = .{},
    dispatch_opts: bi.DispatchInput = .{ .r1 = true, .release_fp8 = true, .allow_fp8_grp = true, .joint_mode = 2 },
    drift: DriftMode = .dispatch_sensitive,
    drift_stream: ?usize = null,
    row_cap: u32 = 64,
    joint_mode: u2 = 2,
    plain_streams: usize = 0,
    last_cohort: u8 = 0,
    last_trace: ?*StreamTrace = null,

    pub fn runner(h: *Harness) inv.Runner {
        return .{ .ptr = h, .callback = runCallback };
    }

    fn samplingFor(plan: inv.Plan, idx: usize) ?lanes.Sampling {
        if (!plan.keyed) return null;
        return .{ .seed = plan.seed +% idx, .temperature = 1.0, .top_p = 0.95 };
    }

    fn naturalEos(h: *const Harness, plan: inv.Plan) u32 {
        var hist: [max_history]u32 = undefined;
        @memcpy(hist[0..base_prompt.len], &base_prompt);
        var len: usize = base_prompt.len;
        const canon = bi.resolveDispatch(1, bi.Config.invariant(), h.dispatch_opts);
        var emitted: [24]u32 = undefined;
        for (&emitted) |*tok| {
            const logits = evalRowLogits(hist[0..len], canon, h.drift);
            tok.* = selectToken(&logits, samplingFor(plan, 0), len).token;
            hist[len] = tok.*;
            len += 1;
        }
        for (10..emitted.len) |i| {
            var unique = true;
            for (emitted[0..i]) |earlier| unique = unique and earlier != emitted[i];
            if (unique) return emitted[i];
        }
        return emitted[emitted.len - 1];
    }

    fn runCallback(ptr: *anyopaque, plan: inv.Plan, out: *inv.Observation) anyerror!void {
        const h: *Harness = @ptrCast(@alignCast(ptr));
        try h.execute(plan, out, h.last_trace);
    }

    /// Executes one deterministic `inv.Plan` through DeepSeek-V4.1's `draft/lanes.zig` and `lanes.Engine`.
    pub fn execute(h: *Harness, plan: inv.Plan, out: *inv.Observation, trace_out: ?*StreamTrace) !void {
        try validateCohort(plan);
        try h.executeStream(plan, out, trace_out, 0, false);
    }

    fn executeStream(h: *Harness, original: inv.Plan, out: *inv.Observation, trace_out: ?*StreamTrace, idx: usize, solo: bool) !void {
        var plan = original;
        if (solo) {
            plan.cohort = 1;
            plan.joins[0] = 0;
        }
        const observed = if (solo) 0 else idx;
        h.last_cohort = plan.cohort;
        out.reset();
        if (trace_out) |tr| tr.reset(stream_ids[idx]);
        var verify_ms: [64]f64 = undefined;
        for (&verify_ms, 0..) |*v, r| v.* = 20.0 + 1.5 * @as(f64, @floatFromInt(r));
        const costs: costs_mod.Costs = .{ .verify = &verify_ms, .draft = 2.0, .slot = 0.25 };
        var sim: SimTarget = .{
            .policy = h.policy,
            .dispatch_opts = h.dispatch_opts,
            .drift = h.drift,
            .drift_prompt = if (h.drift_stream) |i| model_mod.promptFor(i)[0] else null,
            .row_cap = h.row_cap,
            .restore_at = plan.restore_at,
            .ref_trace = trace_out,
            .ref_prompt = model_mod.promptFor(idx)[0],
        };
        var pass_impl: SimPass = .{ .target = &sim, .block = 4 };
        const eff_joint: u2 = if (h.policy.batch_invariant and h.policy.disable_joint_width_coupling) 0 else h.joint_mode;
        const eff_plain: usize = if (h.policy.batch_invariant and h.policy.disable_joint_width_coupling) 0 else h.plain_streams;
        const dsv_lanes = try dsv41_lanes.Lanes.init(h.gpa, sim.target(), pass_impl.pass(), costs, .{
            .shape = .{ .block = 4, .candidates = 8 },
            .slots = inv.max_streams,
            .depth = .{ .mode = .cost, .cap = 4, .skip = true, .joint = eff_joint, .plain_streams = eff_plain },
            .plain_streams_default = eff_plain,
        });
        defer dsv_lanes.deinit();
        var model_arena = std.heap.ArenaAllocator.init(h.gpa);
        defer model_arena.deinit();
        var model = try dsv_lanes.model(model_arena.allocator(), h.row_cap);
        if (!plan.drafts) {
            model.mtp = false;
            model.speculate = false;
            model.drafts = 0;
        }
        var cfg = try lanes.Config.init(h.gpa, model, 16, 15);
        defer cfg.deinit(h.gpa);
        cfg.timed = false;
        var clock: lanes.fake.FixedClock = .{};
        var wrapper: TraceBackend = .{ .gpa = h.gpa, .inner = dsv_lanes.backend() };
        defer wrapper.deinit();
        var engine = lanes.Engine.init(h.gpa, &cfg, wrapper.backend(), clock.clock());
        defer engine.deinit();
        dsv_lanes.attach(&engine);
        const n: usize = plan.cohort;
        var streams: [inv.max_streams]Stream = undefined;
        var proposers: [inv.max_streams]lanes.SuffixLookup = undefined;
        var made: usize = 0;
        var made_proposers: usize = 0;
        defer {
            for (streams[0..made]) |*s| s.deinit(h.gpa);
            for (proposers[0..made_proposers]) |*p| p.deinit();
        }
        const eos = [_]u32{h.naturalEos(plan)};
        for (0..n) |i| {
            const identity = if (solo) idx else i;
            const prompt = model_mod.promptFor(identity);
            proposers[i] = try lanes.SuffixLookup.init(h.gpa, .{ .min_match = 3 });
            made_proposers += 1;
            streams[i] = try Stream.init(h.gpa, .{
                .id = stream_ids[identity],
                .prompt = &prompt,
                .max_new = if (identity == 0) plan.reference_max_new else plan.peer_max_new[identity],
                .eos = if (identity == 0 and plan.stop == .natural) &eos else &.{},
                .sampling = samplingFor(plan, identity),
                .drafts = plan.drafts,
                .proposer = proposers[i].proposer(),
            });
            made += 1;
        }
        wrapper.reference = &streams[observed];
        sim.ref_stream = &streams[observed];
        var joins: [inv.max_streams]u64 = @splat(inv.no_round);
        var leaves: [inv.max_streams]u64 = @splat(inv.no_round);
        defer for (streams[0..made], joins[0..made]) |*s, joined| {
            if (joined != inv.no_round and !s.finished) engine.discard(s);
        };
        addDue(0, &engine, plan, streams[0..n], joins[0..n]) catch |err| return sim.recording_error orelse err;
        try sim.checkRecordingError();
        markLeaves(streams[0..n], leaves[0..n], 0);
        var round: u64 = 0;
        var complete = false;
        while (round < 128 and !complete) : (round += 1) {
            complete = true;
            for (0..n) |i| complete = complete and joins[i] != inv.no_round and leaves[i] != inv.no_round;
            if (complete) break;
            const emitted_before = streams[observed].emitted().len;
            const trace_before = wrapper.trace.items.len;
            engine.step() catch |err| return sim.recording_error orelse err;
            try sim.checkRecordingError();
            const kept = trace_before + (streams[observed].emitted().len - emitted_before);
            if (wrapper.trace.items.len < kept) return error.MissingCommittedPositions;
            wrapper.trace.items.len = kept;
            addDue(round + 1, &engine, plan, streams[0..n], joins[0..n]) catch |err| return sim.recording_error orelse err;
            try sim.checkRecordingError();
            markLeaves(streams[0..n], leaves[0..n], round + 1);
        }
        if (!complete) return error.ScheduleStalled;
        try sim.checkRecordingError();
        const emitted = streams[observed].emitted();
        if (trace_out) |tr| {
            if (sim.ref_slot) |rs| try sim.flushPending(rs);
            try sim.checkRecordingError();
            try tr.verifyEmitted(emitted);
            tr.reason_tag = @backingInt(streams[observed].reason);
        }
        if (out.tokens.len < emitted.len or out.rng_positions.len < wrapper.trace.items.len) return error.ObservationTooSmall;
        @memcpy(out.tokens[0..emitted.len], emitted);
        @memcpy(out.rng_positions[0..wrapper.trace.items.len], wrapper.trace.items);
        out.token_count = emitted.len;
        out.rng_count = wrapper.trace.items.len;
        out.finished = streams[observed].finished;
        out.reason = streams[observed].reason;
        out.accepted = streams[observed].accepted;
        out.cached = streams[observed].cached;
        out.overlap = wrapper.overlap;
        out.join_rounds = joins;
        out.leave_rounds = leaves;
    }

    /// Checks every stream against a solo run with its original prompt, sampling identity and stop conditions.
    pub fn checkLogitInvariance(h: *Harness, plan: inv.Plan) !?Divergence {
        try validateCohort(plan);
        var solo_tok: [max_steps]u32 = undefined;
        var batch_tok: [max_steps]u32 = undefined;
        var solo_rng: [max_steps * 2]u64 = undefined;
        var batch_rng: [max_steps * 2]u64 = undefined;
        var solo_obs: inv.Observation = .{ .tokens = &solo_tok, .rng_positions = &solo_rng };
        var batch_obs: inv.Observation = .{ .tokens = &batch_tok, .rng_positions = &batch_rng };
        var solo_steps: [max_steps + 4]StepRecord = undefined;
        var batch_steps: [max_steps + 4]StepRecord = undefined;
        var solo_trace: StreamTrace = .{ .steps = &solo_steps };
        var batch_trace: StreamTrace = .{ .steps = &batch_steps };
        for (0..plan.cohort) |idx| {
            try h.executeStream(plan, &solo_obs, &solo_trace, idx, true);
            try h.executeStream(plan, &batch_obs, &batch_trace, idx, false);
            if (compareTraces(&solo_trace, &batch_trace, plan.cohort)) |d| return d;
        }
        return null;
    }
};

fn validateCohort(plan: inv.Plan) !void {
    if (plan.cohort < 1 or plan.cohort > max_cohort) return error.BadCohort;
}

fn addDue(round: u64, engine: *lanes.Engine, plan: inv.Plan, streams: []Stream, joins: []u64) !void {
    for (streams, joins, 0..) |*s, *joined, i| {
        if (joined.* != inv.no_round) continue;
        const wanted = plan.joins[i];
        const due = if (wanted == inv.finish_join) streams[0].finished else round >= wanted;
        if (due) {
            joined.* = round;
            try engine.addStream(s);
        }
    }
}

fn markLeaves(streams: []Stream, leaves: []u64, round: u64) void {
    for (streams, leaves) |*s, *leave| {
        if (s.finished and leave.* == inv.no_round) leave.* = round;
    }
}

test "invariance runner: solo peers retain prompt seed length and stop identity" {
    var h: Harness = .{ .gpa = std.testing.allocator, .policy = bi.Config.invariant() };
    const p = inv.makePlan(8, .mid, true, true, true, .natural);
    var tokens: [max_steps]u32 = undefined;
    var rng: [max_steps * 2]u64 = undefined;
    var out: inv.Observation = .{ .tokens = &tokens, .rng_positions = &rng };
    var steps: [max_steps]StepRecord = undefined;
    var tr: StreamTrace = .{ .steps = &steps };
    for (1..p.cohort) |idx| {
        try h.executeStream(p, &out, &tr, idx, true);
        try std.testing.expectEqualStrings(stream_ids[idx], tr.stream_id);
        try std.testing.expectEqual(@as(usize, p.peer_max_new[idx]), out.token_count);
        try std.testing.expectEqual(inv.Reason.length, out.reason);
        try std.testing.expectEqual(p.restore_at, out.cached);
        const prompt = model_mod.promptFor(idx);
        const dispatch = bi.resolveDispatch(1, h.policy, h.dispatch_opts);
        const logits = evalRowLogits(&prompt, dispatch, h.drift);
        const first = selectToken(&logits, Harness.samplingFor(p, idx), prompt.len);
        try std.testing.expectEqual(first.token, out.tokens[0]);
        try std.testing.expectEqualSlices(u32, &first.topk_ids, &tr.steps[0].topk_ids);
    }
}
