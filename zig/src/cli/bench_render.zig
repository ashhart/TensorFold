//! Reproducible Markdown table and terminal renderers for `tensorfold bench`.

const std = @import("std");
const types = @import("bench_types.zig");
const bench_json = @import("bench_json.zig");
const redact = @import("bench_redact.zig");

pub const encodeJsonAlloc = bench_json.encodeJsonAlloc;

fn shaShort(sha: []const u8) []const u8 {
    return if (sha.len >= 12) sha[0..12] else if (sha.len == 0) "-" else sha;
}

/// Renders a reproducible GitHub-Flavored Markdown benchmark summary with zero secrets.
pub fn renderMarkdown(w: *std.Io.Writer, r: types.BenchReport) !void {
    try w.writeAll("# TensorFold Reproducible Benchmark Receipt\n\n");
    try w.print("- **Model:** `{s}`\n", .{if (r.target.model.len > 0) redact.redactModelOrPathValue(r.target.model) else "unknown"});
    try w.print("- **TensorFold CLI / Server:** `{s}` / `{s}`\n", .{ r.tensorfold_version, r.target.version });
    try w.print("- **Backend / Device:** `{s}` / `{s}`\n", .{ r.target.backend, r.target.device });
    if (r.target.revision) |rev| try w.print("- **Model Revision:** `{s}`\n", .{rev});
    if (r.target.quantization) |q| try w.print("- **Precision / Quantization:** `{s}`\n", .{q});
    if (r.target.peak_memory_bytes) |peak| {
        const gib = @as(f64, @floatFromInt(peak)) / @as(f64, 1024.0 * 1024.0 * 1024.0);
        try w.print("- **Peak Engine Memory:** {d:.2} GiB\n", .{gib});
    }
    try w.print("- **Suite / Digest:** `{s}` (`{s}`)\n", .{ r.suite.label(), r.suite_sha256[0..12] });
    try w.print("- **Verdict:** `{s}` (exact=`{s}`, errors=`{d}`, token_sha256=`{s}`)\n\n", .{
        r.verdict,
        if (r.exact) |exact| (if (exact) "true" else "false") else "unavailable",
        r.errors,
        shaShort(r.token_sha256),
    });
    try w.writeAll("## Reproducible Command\n\n```sh\n");
    try w.print("{s}\n```\n\n", .{r.command});

    if (r.prefill.len > 0) {
        try w.writeAll("## Cold Prefill\n\n");
        try w.writeAll("| Case | Prompt Tokens | Cached | TTFT (ms) | Prefill (tok/s) | Timing | Status |\n");
        try w.writeAll("| :--- | ---: | ---: | ---: | ---: | :--- | :--- |\n");
        for (r.prefill) |p| {
            var tokens_buf: [32]u8 = undefined;
            var rate_buf: [32]u8 = undefined;
            try w.print("| `{s}` | {s} | {d} | {d:.1} | {s} | {s} | {s} |\n", .{
                p.name,
                optTokens(p.prompt_tokens, &tokens_buf),
                p.cached_tokens,
                p.ttft_ms,
                optRate(p.prefill_tok_s, &rate_buf),
                p.timing_source,
                if (p.ok) "ok" else (p.error_detail orelse "error"),
            });
        }
        try w.writeByte('\n');
    }
    if (r.decode) |d| {
        try w.writeAll("## Sustained Single-Stream Decode\n\n");
        try w.writeAll("| Case | Tokens | TTFT (ms) | Decode (tok/s) | ITL p50 (ms) | ITL p95 (ms) | Token SHA-256 |\n");
        try w.writeAll("| :--- | ---: | ---: | ---: | ---: | ---: | :--- |\n");
        var buffers: [3][32]u8 = undefined;
        try w.print("| `{s}` | {d} | {d:.1} | {s} | {s} | {s} | `{s}` |\n\n", .{
            d.name,
            d.completion_tokens,
            d.ttft_ms,
            optRate(d.decode_tok_s, &buffers[0]),
            optRate(d.itl_p50_ms, &buffers[1]),
            optRate(d.itl_p95_ms, &buffers[2]),
            shaShort(d.token_sha256),
        });
    }
    if (r.concurrency.len > 0) {
        try w.writeAll("## Concurrent Multi-Stream Throughput\n\n");
        try w.writeAll("| Concurrency | OK / Total | Failed | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) |\n");
        try w.writeAll("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for (r.concurrency) |c| {
            var rate: [32]u8 = undefined;
            try w.print("| {d} | {d}/{d} | {d} | {d:.2} | {s} | {d:.1} | {d:.1} |\n", .{
                c.concurrency,
                c.requests_ok,
                c.requests_total,
                c.requests_failed,
                c.aggregate_tok_s,
                optRate(c.per_stream_tok_s, &rate),
                c.ttft_p50_ms,
                c.ttft_p95_ms,
            });
        }
        try w.writeByte('\n');
    }
    if (r.cache) |c| {
        try w.writeAll("## Multi-Turn Prefix-Cache Reuse\n\n");
        try w.writeAll("| Cold TTFT (ms) | Warm TTFT (ms) | TTFT Speedup | Cached Tokens | Hit Ratio | Exact Parity |\n");
        try w.writeAll("| ---: | ---: | ---: | ---: | ---: | :--- |\n");
        try w.print("| {d:.1} | {d:.1} | {d:.2}x | {d}/{d} | {d:.1}% | {s} |\n\n", .{
            c.cold_ttft_ms,
            c.warm_ttft_ms,
            c.ttft_speedup,
            c.cached_tokens,
            c.prompt_tokens_warm,
            c.cache_hit_ratio * 100.0,
            if (c.token_parity) "EXACT" else "DIFF",
        });
    }
    if (r.exactness) |ex| {
        try w.writeAll("## Bit-Exactness Witness\n\n");
        try w.writeAll("| Check | Status | Tokens | Baseline SHA-256 | Candidate SHA-256 | Speedup |\n");
        try w.writeAll("| :--- | :--- | ---: | :--- | :--- | ---: |\n");
        for (ex.checks) |c| {
            try w.print("| `{s}` | {s} | {d} | `{s}` | `{s}` | ", .{
                c.name,
                c.status,
                c.token_count,
                shaShort(c.baseline_sha256),
                shaShort(c.candidate_sha256),
            });
            if (c.speedup) |sp| try w.print("{d:.2}x |\n", .{sp}) else try w.writeAll("- |\n");
        }
        try w.writeByte('\n');
    }
}

/// Renders a crisp terminal summary to stdout.
pub fn renderTerminal(w: *std.Io.Writer, r: types.BenchReport) !void {
    try w.print("TensorFold Bench v{s} ({s})\n", .{ r.tensorfold_version, r.suite.label() });
    try w.print("Target: {s}  Model: {s}  Backend: {s}  Device: {s}\n", .{
        r.target.url,
        if (r.target.model.len > 0) redact.redactModelOrPathValue(r.target.model) else "unknown",
        r.target.backend,
        r.target.device,
    });
    if (r.prefill.len > 0) {
        try w.writeAll("Cold Prefill:\n");
        for (r.prefill) |p| {
            var tokens_buf: [32]u8 = undefined;
            var rate_buf: [32]u8 = undefined;
            try w.print("  {s:<8} prompt={s:<6} cached={d:<5} ttft={d:>7.1} ms  prefill={s:>8} tok/s  [{s}]\n", .{
                p.name,
                optTokens(p.prompt_tokens, &tokens_buf),
                p.cached_tokens,
                p.ttft_ms,
                optRate(p.prefill_tok_s, &rate_buf),
                if (p.ok) "ok" else "error",
            });
        }
    }
    if (r.decode) |d| {
        var buffers: [3][32]u8 = undefined;
        try w.print(
            "Decode ({s}): {d} tok  {s} tok/s  ttft={d:.1} ms  itl p50/p95={s}/{s} ms  sha={s}\n",
            .{ d.name, d.completion_tokens, optRate(d.decode_tok_s, &buffers[0]), d.ttft_ms, optRate(d.itl_p50_ms, &buffers[1]), optRate(d.itl_p95_ms, &buffers[2]), shaShort(d.token_sha256) },
        );
    }
    if (r.concurrency.len > 0) {
        try w.writeAll("Concurrency:\n");
        for (r.concurrency) |c| {
            var rate: [32]u8 = undefined;
            try w.print("  c={d:<3} ok={d}/{d} fail={d}  agg={d:>8.2} tok/s  stream={s:>7} tok/s  ttft p50/p95={d:.1}/{d:.1} ms\n", .{
                c.concurrency,
                c.requests_ok,
                c.requests_total,
                c.requests_failed,
                c.aggregate_tok_s,
                optRate(c.per_stream_tok_s, &rate),
                c.ttft_p50_ms,
                c.ttft_p95_ms,
            });
        }
    }
    if (r.cache) |c| {
        try w.print(
            "Prefix Cache: cold={d:.1} ms  warm={d:.1} ms  speedup={d:.2}x  cached={d}/{d} ({d:.1}%)  parity={s}\n",
            .{
                c.cold_ttft_ms,
                c.warm_ttft_ms,
                c.ttft_speedup,
                c.cached_tokens,
                c.prompt_tokens_warm,
                c.cache_hit_ratio * 100.0,
                if (c.token_parity) "EXACT" else "DIFF",
            },
        );
    }
    if (r.exactness) |ex| {
        try w.print("Exactness: {d}/{d} passed  token_sha256={s}\n", .{
            ex.checks_passed,
            ex.checks_total,
            shaShort(ex.token_sha256),
        });
        for (ex.checks) |c| {
            try w.print("  [{s}] {s:<24} sha={s}\n", .{
                if (c.passed) "PASS" else "FAIL",
                c.name,
                shaShort(c.baseline_sha256),
            });
        }
    }
    try w.print("Verdict: {s} (exact={s}, errors={d}, token_sha256={s})\n", .{
        r.verdict,
        if (r.exact) |exact| (if (exact) "true" else "false") else "unavailable",
        r.errors,
        shaShort(r.token_sha256),
    });
}

fn optTokens(value: ?u64, buffer: *[32]u8) []const u8 {
    return if (value) |n| std.fmt.bufPrint(buffer, "{d}", .{n}) catch "unavailable" else "unavailable";
}

fn optRate(value: ?f64, buffer: *[32]u8) []const u8 {
    return if (value) |n| std.fmt.bufPrint(buffer, "{d:.1}", .{n}) catch "unavailable" else "unavailable";
}
