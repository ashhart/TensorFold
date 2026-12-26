//! auto_serve_tuner: a window moves a knob only on evidence (inter-token samples, no stall, no counted error).
const std = @import("std");
const ast = @import("root.zig");
const t = std.testing;

const gib: u64 = 1024 * 1024 * 1024;

fn hw() ast.HardwareProfile {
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

/// A healthy window that widens the chunk once its latency is known: fast decode, prefill moving, cap in use.
const healthy: ast.TelemetryWindow = .{
    .prefill_tok_per_s = 1800,
    .decode_tok_per_s = 120,
    .p95_ttft_ms = 200,
    .p95_tpot_ms = 12,
    .vram_used_bytes = 20 * gib,
    .vram_pressure_bps = 3200,
    .prefill_cap_used = true,
    .tpot_samples = 64,
};

fn canary(chunk: u32) !ast.AutoServeController {
    var c = try ast.AutoServeController.init(hw(), .{});
    c.prefill_only = true;
    c.baseline.prefill_chunk_tokens = chunk;
    c.baseline.prefill_interleave_budget = @min(c.baseline.prefill_interleave_budget, chunk);
    c.active = c.baseline;
    c.candidate = c.baseline;
    c.best_knobs = c.baseline;
    return c;
}

test "auto_serve_tuner evidence: too few inter-token samples refuse promotion and shrink alike" {
    try t.expectError(error.InvalidRails, ast.AutoServeController.init(hw(), .{ .min_tpot_samples = 0 }));
    for ([_]u32{ 0, 1, 7 }) |n| {
        var c = try canary(1024);
        var w = healthy;
        w.tpot_samples = n;
        if (n == 0) w.p95_tpot_ms = 0; // no delivery measured: zero is "unknown", never "fast"
        const d = try c.ingest(w);
        try t.expectEqual(ast.ActionKind.steady, d.action);
        try t.expectEqual(@as(u32, 1024), d.active_knobs.prefill_chunk_tokens);
        // A breach seen in too few samples is not evidence either: no shrink.
        var breach = w;
        breach.mixed_traffic = true;
        breach.p95_tpot_ms = 100;
        const s = try c.ingest(breach);
        try t.expectEqual(ast.ActionKind.steady, s.action);
        try t.expectEqual(@as(u32, 1024), s.active_knobs.prefill_chunk_tokens);
    }
    var c = try canary(1024);
    const d = try c.ingest(healthy); // the same window with enough samples widens
    try t.expectEqual(ast.ActionKind.probe_started, d.action);
    try t.expectEqual(@as(u32, 2048), d.active_knobs.prefill_chunk_tokens);
}

test "auto_serve_tuner evidence: a trial window short of samples, stalled or failing rolls back" {
    const Bad = enum { samples, stalled, errors };
    for ([_]Bad{ .samples, .stalled, .errors }) |bad| {
        for (0..3) |at| {
            var c = try canary(1024);
            try t.expectEqual(ast.ActionKind.probe_started, (try c.ingest(healthy)).action);
            var better = healthy;
            better.prefill_tok_per_s = 2600;
            var w = if (at == 2) healthy else better; // B1, B2, then the A2 confirmation
            switch (bad) {
                .samples => w.tpot_samples = 3,
                .stalled => w.stalled_streams = 1,
                .errors => w.error_count = 2,
            }
            for (0..at) |_| _ = try c.ingest(better);
            const d = try c.ingest(w);
            try t.expectEqual(ast.ActionKind.rolled_back, d.action);
            try t.expectEqual(@as(u32, 1024), d.active_knobs.prefill_chunk_tokens);
            try t.expectEqual(@as(u64, 0), c.commits);
        }
    }
}

test "auto_serve_tuner evidence: a stalled stream or a counted error refuses a probe but not a measured shrink" {
    for ([_]bool{ true, false }) |stall| {
        var c = try canary(1024);
        var w = healthy;
        if (stall) w.stalled_streams = 1 else w.error_count = 1;
        try t.expectEqual(ast.ActionKind.steady, (try c.ingest(w)).action);
        w.mixed_traffic = true;
        w.p95_tpot_ms = 100;
        const s = try c.ingest(w);
        try t.expectEqual(ast.ActionKind.slo_shrink, s.action);
        try t.expectEqual(@as(u32, 512), s.active_knobs.prefill_chunk_tokens);
    }
}
