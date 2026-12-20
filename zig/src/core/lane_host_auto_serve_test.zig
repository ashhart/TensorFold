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
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var h = host.LaneHost.init(a, t.io, &core, .{ .lanes = 2, .context_window = 16384 });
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
            const probe = (try h.auto_serve.observe(h, .{ .decode_tok_per_s = 120, .prefill_tok_per_s = 1800, .p95_ttft_ms = 220, .p95_tpot_ms = 12, .vram_used_bytes = 20 * gib, .vram_pressure_bps = 3200, .active_streams = 2 })).?;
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
