//! Host tests for LaneHost opt-in auto_serve_tuner integration (off, shadow, canary with rollback).
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const host = @import("lane_host.zig");
const tuner = @import("auto_serve_tuner/root.zig");
const t = std.testing;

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
    var cfg = try lanes.Config.init(a, .{ .exact_width = 1 }, 1, 0);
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
            const dec = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 })).?;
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
            const probe = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2, .prefill_cap_used = true })).?;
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
