//! Host tests for LaneHost opt-in auto_serve_tuner + core/autotune (#10584) governor integration.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const host = @import("lane_host.zig");
const tuner = @import("auto_serve_tuner/root.zig");
const autotune = @import("autotune/root.zig");
const gov_bridge = @import("lane_host_governor.zig");
const t = std.testing;

test {
    _ = @import("lane_edit_copy_test.zig");
    _ = @import("lane_host_auto_serve_latency_test.zig");
}

const gib: u64 = 1024 * 1024 * 1024;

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

fn withHost(comptime body: fn (*host.LaneHost) anyerror!void) !void {
    const a = t.allocator;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .speculate = true, .drafts = 7 }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.stepped(), clock.clock());
    defer core.deinit();
    var h = host.LaneHost.init(a, t.io, &core, .{ .lanes = 2, .context_window = 16384 });
    defer {
        @import("lane_host_end.zig").closeAll(&h);
        h.stop();
    }
    try body(&h);
}

/// A window whose errors were counted (none) and whose replies were checked exact.
fn checked(latency_ms: u32) gov_bridge.CanaryMetrics {
    return .{ .p95_latency_ms = latency_ms, .error_count = 0, .exact = .ok };
}

const FakeRunner = struct {
    cur: autotune.CandidateConfig = autotune.CandidateConfig.canonical,
    work: autotune.governor.Work = .warmup,
    drift_chunk: ?autotune.knobs.PrefillChunk = null,
    fast_chunk: autotune.knobs.PrefillChunk = .c1024,
    fast_depth: u8 = 6,

    const ref_toks = [_]u32{ 11, 22, 33, 44 };
    const drift_toks = [_]u32{ 11, 22, 99, 44 };
    const ref_logits = [_]f32{ 3.5, -1.25, 0.5, 2.0 };

    fn runner(self: *FakeRunner) autotune.TrialRunner {
        return .{ .ptr = self, .vtable = &.{ .should_yield = shouldYield, .start = start, .poll = poll, .cancel = cancel } };
    }
    fn shouldYield(_: *anyopaque) bool {
        return false;
    }
    fn start(ptr: *anyopaque, cfg: autotune.CandidateConfig, work: autotune.governor.Work, _: u64) autotune.governor.TrialError!void {
        const self: *FakeRunner = @ptrCast(@alignCast(ptr));
        self.cur = cfg;
        self.work = work;
    }
    fn poll(ptr: *anyopaque, _: u64) autotune.governor.TrialError!autotune.governor.Step {
        const self: *FakeRunner = @ptrCast(@alignCast(ptr));
        if (self.work == .warmup) return .warmed;
        const is_drift = if (self.drift_chunk) |dc| self.cur.prefill_chunk == dc else false;
        const fast = (self.cur.prefill_chunk == self.fast_chunk) or (self.cur.draft_depth.value == self.fast_depth);
        return .{ .measured = .{
            .latency_ns = if (fast) 700_000 else 1_000_000,
            .tokens = if (is_drift) &drift_toks else &ref_toks,
            .logits = autotune.verify_gate.Logits.fromFloats(&ref_logits),
        } };
    }
    fn cancel(_: *anyopaque) void {}
};

test "auto_serve_tuner wiring: off by default makes zero observations and leaves prefill tokens untouched" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            const before = h.share.tokens;
            try t.expectEqual(api.AutoServeMode.off, h.auto_serve.mode);
            const dec = try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 2000, .p95_ttft_ms = 200, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3100 });
            try t.expect(dec == null);
            try t.expectEqual(@as(u64, 0), h.auto_serve.observations);
            try t.expectEqual(before, h.share.tokens);
        }
    }.run);
}

test "auto_serve_tuner wiring: shadow mode records controller probes without mutating live serving knobs" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 512;
            try h.auto_serve.enable(.shadow, testProfile(), .{}, h.share.tokens);
            const dec = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .tpot_samples = 64, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 })).?;
            try t.expectEqual(tuner.ActionKind.probe_started, dec.action);
            try t.expectEqual(@as(u64, 1), h.auto_serve.observations);
            try t.expectEqual(@as(u64, 0), h.auto_serve.applied_changes);
            try t.expectEqual(@as(u32, 512), h.share.tokens);
        }
    }.run);
}

test "auto_serve_tuner wiring: canary mode probes prefill_chunk and rolls back on emergency VRAM pressure" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 512;
            try h.auto_serve.enable(.canary, testProfile(), .{}, h.share.tokens);
            const probe = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .tpot_samples = 64, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2, .prefill_cap_used = true })).?;
            try t.expectEqual(tuner.ActionKind.probe_started, probe.action);
            try t.expectEqual(tuner.KnobKind.prefill_chunk, probe.probed_knob.?);
            try t.expectEqual(probe.active_knobs.prefill_chunk_tokens, h.share.tokens);
            try t.expectEqual(@as(u64, 1), h.auto_serve.applied_changes);

            // Sudden VRAM emergency must trigger automatic rollback back to or below baseline.
            const backoff = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 60, .prefill_tok_per_s = 800, .p95_ttft_ms = 900, .p95_tpot_ms = 40, .vram_used_bytes = 61 * gib, .vram_pressure_bps = 9500, .active_streams = 2 })).?;
            try t.expectEqual(tuner.ActionKind.emergency_backoff, backoff.action);
            try t.expect(h.share.tokens <= 512);
            try t.expect(h.auto_serve.rollbacks_applied >= 1);
        }
    }.run);
}

test "auto_serve_tuner wiring: canary actually serves the baseline for A2" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            const baseline_tokens = 512;
            const candidate_tokens = 1024;
            const baseline: tuner.TelemetryWindow = .{
                .decode_tok_per_s = 120,
                .prefill_tok_per_s = 1800,
                .p95_ttft_ms = 220,
                .p95_tpot_ms = 12,
                .tpot_samples = 64,
                .prefill_cap_used = true,
            };
            var candidate = baseline;
            candidate.prefill_tok_per_s = 2400;

            for ([_]bool{ true, false }) |wins| {
                h.share.tokens = baseline_tokens;
                try h.auto_serve.enable(.canary, testProfile(), .{}, h.share.tokens);
                const a1 = (try h.auto_serve.observe(h, baseline)).?;
                try t.expectEqual(tuner.ActionKind.probe_started, a1.action);
                try t.expectEqual(@as(u32, candidate_tokens), h.share.tokens);
                const b1 = (try h.auto_serve.observe(h, candidate)).?;
                try t.expectEqual(tuner.TrialStage.probe_b2, b1.stage);
                try t.expectEqual(@as(u32, candidate_tokens), h.share.tokens);
                const b2 = (try h.auto_serve.observe(h, candidate)).?;
                try t.expectEqual(tuner.TrialStage.confirm_a2, b2.stage);
                try t.expectEqual(@as(u32, baseline_tokens), h.share.tokens);

                var held_out = baseline;
                if (!wins) held_out.prefill_tok_per_s = 2800;
                const a2 = (try h.auto_serve.observe(h, held_out)).?;
                const expected: tuner.ActionKind = if (wins) .committed else .rolled_back;
                try t.expectEqual(expected, a2.action);
                try t.expectEqual(@as(u32, if (wins) candidate_tokens else baseline_tokens), h.share.tokens);
            }
        }
    }.run);
}

test "auto_serve_tuner wiring: canary cannot measure an out-of-range live baseline" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            for ([_]u32{ tuner.profile.min_chunk_tokens - 1, 1536, tuner.profile.max_chunk_tokens + 1 }) |tokens| {
                h.share.tokens = tokens;
                try t.expectError(error.UnsupportedCanaryPrefillChunk, h.auto_serve.enable(.canary, testProfile(), .{}, tokens));
                try t.expectEqual(api.AutoServeMode.off, h.auto_serve.mode);
                try t.expectEqual(tokens, h.share.tokens);
            }
        }
    }.run);
}

test "auto_serve_tuner wiring: canary config requires a real FCFS cap and learns only from that cap" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            const engine = h.engine();
            const configure = engine.vtable.configure_auto_serve.?;
            try t.expectError(error.UnsupportedCanaryPrefillPath, configure(engine.ctx, .canary));
            h.share.policy = .fcfs;
            h.share.tokens = 512;
            h.core.backend.chunk_invariant = false;
            try t.expectError(error.UnsupportedCanaryPrefillPath, configure(engine.ctx, .canary));
            h.core.backend.chunk_invariant = true;
            try configure(engine.ctx, .canary);

            const prompt: [2048]u32 = @splat(5);
            const request: api.Request = .{ .prompt = &prompt, .max_tokens = 4, .drafts = false };
            try engine.submit(1, &request, .{ .ctx = h, .event = event });
            try t.expect(h.admitOne());
            // The FCFS mixed-traffic branch sets this cap before visiting the oldest long prompt.
            h.share.call_rows = h.share.tokens;
            try t.expectEqual(@as(u64, 512), @import("lane_host_fill.zig").step(h, 0));
            const cap_at = h.auto_serve.cap_at_ns.?;
            try t.expect(h.auto_serve.capUsedAt(cap_at, 2 * std.time.ns_per_s));
            try t.expect(!h.auto_serve.capUsedAt(cap_at + 3 * std.time.ns_per_s, 2 * std.time.ns_per_s));

            const no_cap: tuner.TelemetryWindow = .{
                .prefill_tok_per_s = 1800,
                .decode_tok_per_s = 120,
                .p95_tpot_ms = 12,
                .p95_ttft_ms = 200,
                .queue_wait_ms = 120,
                .tpot_samples = 64,
            };
            const idle = (try h.auto_serve.observe(h, no_cap)).?;
            try t.expectEqual(tuner.ActionKind.steady, idle.action);
            var served = no_cap;
            served.prefill_cap_used = h.auto_serve.capUsedAt(cap_at, 2 * std.time.ns_per_s);
            const probe = (try h.auto_serve.observe(h, served)).?;
            try t.expectEqual(tuner.ActionKind.probe_started, probe.action);
            try t.expectEqual(tuner.KnobKind.prefill_chunk, probe.probed_knob.?);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            const rolled_back = (try h.auto_serve.observe(h, no_cap)).?;
            try t.expectEqual(tuner.ActionKind.rolled_back, rolled_back.action);
            try t.expectEqual(@as(u32, 512), h.share.tokens);
        }
        fn event(_: *anyopaque, _: api.Id, _: *const api.Event) void {}
    }.run);
}

test "core/autotune governor wiring: shadow observes exact winner without mutating live knobs" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            h.core.rule.most_drafts = 4;
            try h.auto_serve.gov.enable(.shadow, 2048, 4, 7);
            var fake = FakeRunner{ .fast_chunk = .c1024, .drift_chunk = .c512 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c512, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
            };
            const out = (try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 })).?;
            try t.expect(out == .completed);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.exactness_blacklists);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.governor_promotions);

            const step = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 120 });
            try t.expectEqual(gov_bridge.StepAction.shadow_logged, step.action);
            try t.expectEqual(@as(u32, 1024), step.proposed_value);
            try t.expectEqual(@as(u32, 2048), h.share.tokens);
            try t.expectEqual(@as(u32, 4), h.core.rule.most_drafts);
        }
    }.run);
}

test "core/autotune governor wiring: single-knob canary commits wins and auto-rolls back on regression" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            h.core.rule.most_drafts = 4;
            try h.auto_serve.gov.enable(.canary, 2048, 4, 7);

            // 1. Promote prefill_chunk=1024 and draft_depth=6 together; canary must apply ONE knob first!
            var fake = FakeRunner{ .fast_chunk = .c1024, .fast_depth = 6 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 6 }, .dispatch = .default, .concurrency = 1 },
            };
            _ = try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 });

            const s1 = h.auto_serve.gov.stepCanary(h, .mixed, checked(100));
            try t.expectEqual(gov_bridge.StepAction.canary_started, s1.action);
            try t.expectEqual(gov_bridge.KnobChoice.prefill_chunk, s1.knob.?);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            try t.expectEqual(@as(u32, 4), h.core.rule.most_drafts);

            // Two clean windows commit prefill_chunk=1024 as the new verified baseline.
            const s2 = h.auto_serve.gov.stepCanary(h, .mixed, checked(85));
            try t.expectEqual(gov_bridge.StepAction.canary_observing, s2.action);
            const s3 = h.auto_serve.gov.stepCanary(h, .mixed, checked(82));
            try t.expectEqual(gov_bridge.StepAction.canary_committed, s3.action);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.canary_commits);

            // 2. Next canary tries the second knob (draft_depth=6) alone, then regresses on latency + exactness!
            const d1 = h.auto_serve.gov.stepCanary(h, .mixed, checked(82));
            try t.expectEqual(gov_bridge.StepAction.canary_started, d1.action);
            try t.expectEqual(gov_bridge.KnobChoice.draft_depth, d1.knob.?);
            try t.expectEqual(@as(u32, 6), h.core.rule.most_drafts);

            const d_rb = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 210, .error_count = 1, .exact = .failed });
            try t.expectEqual(gov_bridge.StepAction.canary_rolled_back, d_rb.action);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            try t.expectEqual(@as(u32, 4), h.core.rule.most_drafts);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.canary_rollbacks);
            try t.expect(h.auto_serve.gov.exactness_blacklists >= 1);

            // Blacklisted candidate must never re-enter canary.
            const d_after = h.auto_serve.gov.stepCanary(h, .mixed, checked(80));
            try t.expectEqual(gov_bridge.StepAction.inactive, d_after.action);
        }
    }.run);
}

test "core/autotune governor hardening: value-moved State stays safe and owns prefill without dual mutation" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            try h.auto_serve.enable(.canary, testProfile(), .{}, h.share.tokens);
            var fake = FakeRunner{ .fast_chunk = .c1024, .fast_depth = 99 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
            };
            _ = try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 });

            // Move governor State by value and write it back; must remain valid with zero interior pointers.
            const moved = h.auto_serve.gov;
            h.auto_serve.gov = moved;
            try t.expect(h.auto_serve.gov.ownsPrefillKnob(.mixed));

            // observeWithHealth lets governor own h.share.tokens without AutoServeController overwriting it.
            _ = try h.auto_serve.observeWithHealth(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 80, .p95_tpot_ms = 12, .tpot_samples = 64, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 }, .ok);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            try t.expectEqual(@as(u64, 0), h.auto_serve.applied_changes);

            // A checked token mismatch must immediately roll back and blacklist the active canary.
            _ = try h.auto_serve.observeWithHealth(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 80, .p95_tpot_ms = 12, .tpot_samples = 64, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 }, .failed);
            try t.expectEqual(@as(u32, 2048), h.share.tokens);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.canary_rollbacks);
            try t.expect(h.auto_serve.gov.exactness_blacklists >= 1);
        }
    }.run);
}

test "core/autotune governor wiring: unchecked health never starts or keeps a canary" {
    try withHost(struct {
        fn run(h: *host.LaneHost) !void {
            h.share.tokens = 2048;
            h.core.rule.most_drafts = 4;
            try h.auto_serve.gov.enable(.canary, 2048, 4, 7);
            var fake = FakeRunner{ .fast_chunk = .c1024, .fast_depth = 99 };
            const cands = [_]autotune.CandidateConfig{
                .{ .prefill_chunk = .c1024, .domain = .mixed, .draft_depth = .{ .value = 4 }, .dispatch = .default, .concurrency = 1 },
            };
            _ = try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 });

            // The defaults are "not checked": no zero-error, exact window is assumed.
            for ([_]gov_bridge.CanaryMetrics{ .{ .p95_latency_ms = 90 }, .{ .p95_latency_ms = 90, .exact = .ok }, .{ .p95_latency_ms = 90, .error_count = 0 } }) |m| {
                const r = h.auto_serve.gov.stepCanary(h, .mixed, m);
                try t.expectEqual(gov_bridge.StepAction.refused_unverified, r.action);
                try t.expectEqual(@as(u32, 2048), h.share.tokens);
            }
            try t.expectEqual(@as(u64, 3), h.auto_serve.gov.unverified_refusals);
            try t.expectEqual(@as(u64, 0), h.auto_serve.gov.canary_starts);

            // A started canary meets an unchecked window: the baseline returns, the candidate is not blacklisted.
            try t.expectEqual(gov_bridge.StepAction.canary_started, h.auto_serve.gov.stepCanary(h, .mixed, checked(90)).action);
            try t.expectEqual(@as(u32, 1024), h.share.tokens);
            const back = h.auto_serve.gov.stepCanary(h, .mixed, .{ .p95_latency_ms = 90, .error_count = 0 });
            try t.expectEqual(gov_bridge.StepAction.canary_rolled_back, back.action);
            try t.expectEqual(@as(u32, 2048), h.share.tokens);
            try t.expectEqual(@as(u64, 0), h.auto_serve.gov.exactness_blacklists);
            try t.expectEqual(gov_bridge.StepAction.canary_started, h.auto_serve.gov.stepCanary(h, .mixed, checked(90)).action);

            // The live path (`observe`) has no token check, so its windows never start the governor's canary.
            h.share.tokens = 2048;
            try h.auto_serve.enable(.canary, testProfile(), .{}, 2048);
            _ = try h.auto_serve.gov.runGovernor(fake.runner(), .mixed, &cands, .{ .warmup_steps = 1, .measured_steps = 3, .min_gain_bps = 150 });
            const w: tuner.TelemetryWindow = .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 80, .p95_tpot_ms = 12, .tpot_samples = 64 };
            _ = try h.auto_serve.observe(h, w);
            try t.expectEqual(@as(u32, 2048), h.share.tokens);
            try t.expectEqual(@as(u64, 0), h.auto_serve.gov.canary_starts);
            try t.expectEqual(@as(u64, 1), h.auto_serve.gov.unverified_refusals);
        }
    }.run);
}
