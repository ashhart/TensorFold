//! Measured-overhead chunked pipeline-prefill fitter with 5% speedup and explicit parity opt-in gate.
const std = @import("std");

pub const min_chunk_tokens: u32 = 8;
pub const hard_min_speedup: f64 = 0.05;
pub const default_min_speedup: f64 = hard_min_speedup;
pub const max_stages: usize = 64;

pub const Error = error{
    InvalidStages,
    InvalidObservation,
    InvalidOptions,
};

pub const Mode = enum {
    one_pass,
    chunked,
};

pub const Reason = enum {
    selected_chunked,
    parity_opt_in_required,
    below_speedup_threshold,
    single_stage,
    prompt_too_short,
};

/// One measured chunked prefill observation `(chunk_size, wall_ms)`.
pub const MeasuredChunk = struct {
    chunk_size: u32,
    wall_ms: f64,
};

/// Measured --observe timing pair used to fit fixed per-chunk synchronization overhead.
pub const ObserveSample = struct {
    prompt_tokens: u32,
    one_pass_ms: f64,
    observed_chunk: u32,
    observed_ms: f64,
};

pub const FitOptions = struct {
    allow_chunked_parity_opt_in: bool = false,
    min_speedup: f64 = default_min_speedup,
    min_chunk: u32 = min_chunk_tokens,
};

pub const Decision = struct {
    mode: Mode,
    chunk_size: u32,
    one_pass_ms: f64,
    measured_ms: f64,
    measured_speedup: f64,
    advisory_chunk_size: u32,
    advisory_predicted_ms: f64,
    fitted_overhead_ms: f64,
    reason: Reason,
};

/// Parsed --observe CLI switches for measured pipeline-prefill chunk fitting.
pub const ObserveCli = struct {
    enabled: bool = false,
    observed_chunk: ?u32 = null,
    observed_ms: ?f64 = null,
    allow_chunked_parity: bool = false,
};

pub fn parseObserveArgs(args: []const []const u8) Error!ObserveCli {
    var out: ObserveCli = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--observe")) {
            out.enabled = true;
        } else if (std.mem.eql(u8, arg, "--allow-chunked-parity")) {
            out.allow_chunked_parity = true;
        } else if (std.mem.eql(u8, arg, "--observe-chunk") and i + 1 < args.len) {
            i += 1;
            out.observed_chunk = std.fmt.parseInt(u32, args[i], 10) catch return error.InvalidObservation;
        } else if (std.mem.eql(u8, arg, "--observe-ms") and i + 1 < args.len) {
            i += 1;
            out.observed_ms = std.fmt.parseFloat(f64, args[i]) catch return error.InvalidObservation;
        }
    }
    return out;
}

/// Exact critical-path pipeline wall time for `prompt_tokens` split into chunks of `chunk_size`.
pub fn predictPipelineMs(
    stage_shares: []const f64,
    one_pass_ms: f64,
    prompt_tokens: u32,
    chunk_size: u32,
    overhead_ms: f64,
) Error!f64 {
    if (stage_shares.len == 0 or stage_shares.len > max_stages) return error.InvalidStages;
    if (!std.math.isFinite(one_pass_ms) or one_pass_ms <= 0.0) return error.InvalidObservation;
    if (!std.math.isFinite(overhead_ms) or overhead_ms < 0.0) return error.InvalidObservation;
    if (prompt_tokens == 0 or chunk_size == 0) return error.InvalidObservation;

    var max_share: f64 = 0.0;
    for (stage_shares) |w| {
        if (!std.math.isFinite(w) or w <= 0.0) return error.InvalidStages;
        if (w > max_share) max_share = w;
    }
    var scaled_sum: f64 = 0.0;
    for (stage_shares) |w| scaled_sum += w / max_share;
    const eff_chunk: u32 = @min(chunk_size, prompt_tokens);
    if (eff_chunk >= prompt_tokens or stage_shares.len == 1) return one_pass_ms;

    var end: [max_stages]f64 = @splat(0.0);
    const total_toks: f64 = @floatFromInt(prompt_tokens);
    var done: u32 = 0;
    var chunks: u32 = 0;
    while (done < prompt_tokens) : (chunks += 1) {
        const take: u32 = @min(eff_chunk, prompt_tokens - done);
        const frac: f64 = @as(f64, @floatFromInt(take)) / total_toks;
        for (stage_shares, 0..) |w, s| {
            const norm_share = (w / max_share) / scaled_sum;
            const stage_ms = one_pass_ms * norm_share * frac;
            const ready = if (s == 0) end[0] else @max(end[s - 1], end[s]);
            end[s] = ready + stage_ms;
        }
        done += take;
    }
    const extra_chunks: f64 = @floatFromInt(chunks - 1);
    const predicted = end[stage_shares.len - 1] + extra_chunks * overhead_ms;
    if (!std.math.isFinite(predicted)) return error.InvalidObservation;
    return predicted;
}

/// Fit fixed per-chunk synchronization overhead (ms/chunk) from one measured `--observe` chunked run.
pub fn fitChunkOverheadMs(stage_shares: []const f64, sample: ObserveSample) Error!f64 {
    if (sample.prompt_tokens < 2 or sample.observed_chunk == 0 or sample.observed_chunk >= sample.prompt_tokens) {
        return error.InvalidObservation;
    }
    if (!std.math.isFinite(sample.observed_ms) or sample.observed_ms <= 0.0) return error.InvalidObservation;
    const ideal = try predictPipelineMs(
        stage_shares,
        sample.one_pass_ms,
        sample.prompt_tokens,
        sample.observed_chunk,
        0.0,
    );
    const chunks = std.math.divCeil(u32, sample.prompt_tokens, sample.observed_chunk) catch {
        return error.InvalidObservation;
    };
    if (chunks < 2) return error.InvalidObservation;
    const delta = sample.observed_ms - ideal;
    return if (delta <= 0.0) 0.0 else delta / @as(f64, @floatFromInt(chunks - 1));
}

/// Fit advisory overhead from one `--observe` sample; selects chunked ONLY if the measured chunk wins >=5%.
pub fn fitAndSelect(stage_shares: []const f64, sample: ObserveSample, opts: FitOptions) Error!Decision {
    const obs = [_]MeasuredChunk{.{ .chunk_size = sample.observed_chunk, .wall_ms = sample.observed_ms }};
    return fitAndSelectMeasured(stage_shares, sample.prompt_tokens, sample.one_pass_ms, &obs, opts);
}

/// Select chunked ONLY from an actually measured candidate beating baseline by >= max(opts.min_speedup, 0.05).
pub fn fitAndSelectMeasured(
    stage_shares: []const f64,
    prompt_tokens: u32,
    one_pass_ms: f64,
    observations: []const MeasuredChunk,
    opts: FitOptions,
) Error!Decision {
    if (stage_shares.len == 0 or stage_shares.len > max_stages) return error.InvalidStages;
    if (!std.math.isFinite(opts.min_speedup) or opts.min_speedup < 0.0 or opts.min_speedup >= 1.0) {
        return error.InvalidOptions;
    }
    if (opts.min_chunk == 0) return error.InvalidOptions;
    if (!std.math.isFinite(one_pass_ms) or one_pass_ms <= 0.0 or prompt_tokens == 0) {
        return error.InvalidObservation;
    }
    if (observations.len == 0) return error.InvalidObservation;
    if (stage_shares.len == 1) {
        return .{
            .mode = .one_pass,
            .chunk_size = prompt_tokens,
            .one_pass_ms = one_pass_ms,
            .measured_ms = one_pass_ms,
            .measured_speedup = 0.0,
            .advisory_chunk_size = prompt_tokens,
            .advisory_predicted_ms = one_pass_ms,
            .fitted_overhead_ms = 0.0,
            .reason = .single_stage,
        };
    }
    if (@as(u64, prompt_tokens) < @as(u64, opts.min_chunk) * 2) {
        return .{
            .mode = .one_pass,
            .chunk_size = prompt_tokens,
            .one_pass_ms = one_pass_ms,
            .measured_ms = one_pass_ms,
            .measured_speedup = 0.0,
            .advisory_chunk_size = prompt_tokens,
            .advisory_predicted_ms = one_pass_ms,
            .fitted_overhead_ms = 0.0,
            .reason = .prompt_too_short,
        };
    }

    const first = observations[0];
    const overhead = try fitChunkOverheadMs(stage_shares, .{
        .prompt_tokens = prompt_tokens,
        .one_pass_ms = one_pass_ms,
        .observed_chunk = first.chunk_size,
        .observed_ms = first.wall_ms,
    });
    const advisory = try recommendAdvisoryChunk(
        stage_shares,
        prompt_tokens,
        one_pass_ms,
        first.chunk_size,
        overhead,
        opts,
    );

    // Find the fastest actually measured candidate meeting min_chunk; predictions stay strictly advisory.
    var best_measured_chunk: ?u32 = null;
    var best_measured_ms: f64 = std.math.inf(f64);
    for (observations) |obs| {
        if (obs.chunk_size == 0 or obs.chunk_size >= prompt_tokens) return error.InvalidObservation;
        if (!std.math.isFinite(obs.wall_ms) or obs.wall_ms <= 0.0) return error.InvalidObservation;
        if (obs.chunk_size < opts.min_chunk) continue;
        if (obs.wall_ms < best_measured_ms) {
            best_measured_ms = obs.wall_ms;
            best_measured_chunk = obs.chunk_size;
        }
    }

    const chosen_measured_chunk = best_measured_chunk orelse {
        return .{
            .mode = .one_pass,
            .chunk_size = prompt_tokens,
            .one_pass_ms = one_pass_ms,
            .measured_ms = one_pass_ms,
            .measured_speedup = 0.0,
            .advisory_chunk_size = advisory.chunk,
            .advisory_predicted_ms = advisory.ms,
            .fitted_overhead_ms = overhead,
            .reason = .below_speedup_threshold,
        };
    };
    const measured_speedup = (one_pass_ms - best_measured_ms) / one_pass_ms;
    const required_speedup = @max(opts.min_speedup, hard_min_speedup);
    if (measured_speedup < required_speedup) {
        return .{
            .mode = .one_pass,
            .chunk_size = prompt_tokens,
            .one_pass_ms = one_pass_ms,
            .measured_ms = best_measured_ms,
            .measured_speedup = measured_speedup,
            .advisory_chunk_size = advisory.chunk,
            .advisory_predicted_ms = advisory.ms,
            .fitted_overhead_ms = overhead,
            .reason = .below_speedup_threshold,
        };
    }
    if (!opts.allow_chunked_parity_opt_in) {
        return .{
            .mode = .one_pass,
            .chunk_size = prompt_tokens,
            .one_pass_ms = one_pass_ms,
            .measured_ms = best_measured_ms,
            .measured_speedup = measured_speedup,
            .advisory_chunk_size = advisory.chunk,
            .advisory_predicted_ms = advisory.ms,
            .fitted_overhead_ms = overhead,
            .reason = .parity_opt_in_required,
        };
    }
    return .{
        .mode = .chunked,
        .chunk_size = chosen_measured_chunk,
        .one_pass_ms = one_pass_ms,
        .measured_ms = best_measured_ms,
        .measured_speedup = measured_speedup,
        .advisory_chunk_size = advisory.chunk,
        .advisory_predicted_ms = advisory.ms,
        .fitted_overhead_ms = overhead,
        .reason = .selected_chunked,
    };
}

fn recommendAdvisoryChunk(
    stage_shares: []const f64,
    prompt_tokens: u32,
    one_pass_ms: f64,
    observed_chunk: u32,
    overhead: f64,
    opts: FitOptions,
) Error!struct { chunk: u32, ms: f64 } {
    var best_chunk: u32 = prompt_tokens;
    var best_ms: f64 = one_pass_ms;
    var c: u32 = opts.min_chunk;
    while (c < prompt_tokens) {
        const pred = try predictPipelineMs(stage_shares, one_pass_ms, prompt_tokens, c, overhead);
        if (pred < best_ms) {
            best_ms = pred;
            best_chunk = c;
        }
        c = std.math.mul(u32, c, 2) catch break;
    }
    const max_k: u32 = @min(prompt_tokens / opts.min_chunk, 256);
    var k: u32 = 2;
    while (k <= max_k) : (k += 1) {
        const cand = std.math.divCeil(u32, prompt_tokens, k) catch break;
        if (cand < opts.min_chunk or cand >= prompt_tokens) continue;
        const pred = try predictPipelineMs(stage_shares, one_pass_ms, prompt_tokens, cand, overhead);
        if (pred < best_ms) {
            best_ms = pred;
            best_chunk = cand;
        }
    }
    if (observed_chunk >= opts.min_chunk and observed_chunk < prompt_tokens) {
        const pred = try predictPipelineMs(stage_shares, one_pass_ms, prompt_tokens, observed_chunk, overhead);
        if (pred < best_ms) {
            best_ms = pred;
            best_chunk = observed_chunk;
        }
    }
    return .{ .chunk = best_chunk, .ms = best_ms };
}

test "prefill fitter recovers exact per-chunk overhead and enforces measured 5% speedup plus parity opt-in" {
    const stages = [_]f64{ 0.25, 0.25, 0.25, 0.25 };
    const true_overhead: f64 = 1.25;
    const one_pass_ms: f64 = 400.0;
    const prompt_tokens: u32 = 4096;
    const obs_chunk: u32 = 512;
    const obs_ms = try predictPipelineMs(&stages, one_pass_ms, prompt_tokens, obs_chunk, true_overhead);

    const sample: ObserveSample = .{
        .prompt_tokens = prompt_tokens,
        .one_pass_ms = one_pass_ms,
        .observed_chunk = obs_chunk,
        .observed_ms = obs_ms,
    };
    const fitted = try fitChunkOverheadMs(&stages, sample);
    try std.testing.expectApproxEqAbs(true_overhead, fitted, 1e-9);

    // Without explicit parity opt-in, stays one-pass even when measured speedup exceeds 5%.
    const gated = try fitAndSelect(&stages, sample, .{ .allow_chunked_parity_opt_in = false });
    try std.testing.expectEqual(Mode.one_pass, gated.mode);
    try std.testing.expectEqual(Reason.parity_opt_in_required, gated.reason);
    try std.testing.expectEqual(prompt_tokens, gated.chunk_size);
    try std.testing.expect(gated.measured_speedup >= 0.05);

    // With explicit parity opt-in and measured speedup >= 5%, selects the exact measured chunk.
    const chosen = try fitAndSelect(&stages, sample, .{ .allow_chunked_parity_opt_in = true });
    try std.testing.expectEqual(Mode.chunked, chosen.mode);
    try std.testing.expectEqual(Reason.selected_chunked, chosen.reason);
    try std.testing.expectEqual(obs_chunk, chosen.chunk_size);
    try std.testing.expectApproxEqAbs(obs_ms, chosen.measured_ms, 1e-9);
}

test "prefill fitter retains one-pass on measured 8-token slowdown even when model predicts faster unmeasured chunk" {
    const stages = [_]f64{ 0.25, 0.25, 0.25, 0.25 };
    const one_pass_ms: f64 = 100.0;
    const prompt_tokens: u32 = 2048;

    // Observed 8-token chunk takes 110 ms vs 100 ms baseline: model predicts speedup elsewhere, but stays advisory.
    const dec = try fitAndSelect(&stages, .{
        .prompt_tokens = prompt_tokens,
        .one_pass_ms = one_pass_ms,
        .observed_chunk = 8,
        .observed_ms = 110.0,
    }, .{ .allow_chunked_parity_opt_in = true, .min_speedup = 0.01 });
    try std.testing.expectEqual(Mode.one_pass, dec.mode);
    try std.testing.expectEqual(Reason.below_speedup_threshold, dec.reason);
    try std.testing.expectEqual(prompt_tokens, dec.chunk_size);
    try std.testing.expect(dec.measured_speedup < 0.0);
    try std.testing.expect(dec.advisory_chunk_size < prompt_tokens);
    try std.testing.expect(dec.advisory_predicted_ms < one_pass_ms);

    // Hard 5% floor rejects a 4% measured gain even if caller requests min_speedup = 0.01.
    const sub5 = try fitAndSelect(&stages, .{
        .prompt_tokens = prompt_tokens,
        .one_pass_ms = one_pass_ms,
        .observed_chunk = 512,
        .observed_ms = 96.0,
    }, .{ .allow_chunked_parity_opt_in = true, .min_speedup = 0.01 });
    try std.testing.expectEqual(Mode.one_pass, sub5.mode);
    try std.testing.expectEqual(Reason.below_speedup_threshold, sub5.reason);
    try std.testing.expectEqual(prompt_tokens, sub5.chunk_size);

    // Once the advisory chunk is actually measured and wins >= 5%, multi-observation selects it.
    const multi = try fitAndSelectMeasured(&stages, prompt_tokens, one_pass_ms, &.{
        .{ .chunk_size = 8, .wall_ms = 110.0 },
        .{ .chunk_size = 512, .wall_ms = 45.0 },
    }, .{ .allow_chunked_parity_opt_in = true });
    try std.testing.expectEqual(Mode.chunked, multi.mode);
    try std.testing.expectEqual(@as(u32, 512), multi.chunk_size);
    try std.testing.expectApproxEqAbs(@as(f64, 45.0), multi.measured_ms, 1e-12);

    const cli = try parseObserveArgs(&.{
        "--observe",
        "--observe-chunk",
        "256",
        "--observe-ms",
        "62.5",
        "--allow-chunked-parity",
    });
    try std.testing.expect(cli.enabled and cli.allow_chunked_parity);
    try std.testing.expectEqual(@as(?u32, 256), cli.observed_chunk);
    try std.testing.expectApproxEqAbs(@as(f64, 62.5), cli.observed_ms.?, 1e-12);
}

test "prefill fitter handles large min_chunk without u32 overflow and scales 1e308 stage shares" {
    const stages = [_]f64{ 0.5, 0.5 };
    const dec = try fitAndSelect(&stages, .{
        .prompt_tokens = 32,
        .one_pass_ms = 100.0,
        .observed_chunk = 16,
        .observed_ms = 60.0,
    }, .{
        .allow_chunked_parity_opt_in = true,
        .min_chunk = 2_147_483_648,
    });
    try std.testing.expectEqual(Mode.one_pass, dec.mode);
    try std.testing.expectEqual(Reason.prompt_too_short, dec.reason);
    try std.testing.expectEqual(@as(u32, 32), dec.chunk_size);

    const huge = [_]f64{ 1.0e308, 1.0e308 };
    const p_norm = try predictPipelineMs(&stages, 200.0, 1024, 256, 1.0);
    const p_huge = try predictPipelineMs(&huge, 200.0, 1024, 256, 1.0);
    try std.testing.expect(std.math.isFinite(p_huge));
    try std.testing.expectApproxEqAbs(p_norm, p_huge, 1e-9);
}
