//! Canonical JSON encoder for `tensorfold bench`, compatible with TensorFold Web `report_html.py`.

const std = @import("std");
const types = @import("bench_types.zig");
const args_mod = @import("bench_args.zig");
const redact = @import("bench_redact.zig");
const Allocator = std.mem.Allocator;

const WebOverall = struct {
    prompts: u32,
    tokens: u64,
    tps: ?f64 = null,
    tps_paired: ?f64 = null,
    tps_no_drafts: ?f64 = null,
    gain: ?f64 = null,
    gain_pairs: u32 = 0,
    ttft: ?f64 = null,
    prefill_s: ?f64 = null,
    gap_p50: ?f64 = null,
    gap_p95: ?f64 = null,
    acceptance: ?f64 = null,
    checked: u32 = 0,
    exact: u32 = 0,
    errors: u32 = 0,
};

fn jsonWriteStr(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0x08 => try w.writeAll("\\b"),
        0x0c => try w.writeAll("\\f"),
        else => if (ch < 0x20) {
            try w.print("\\u{x:0>4}", .{ch});
        } else {
            try w.writeByte(ch);
        },
    };
    try w.writeByte('"');
}

fn jsonWriteOptStr(w: *std.Io.Writer, val: ?[]const u8) !void {
    if (val) |s| try jsonWriteStr(w, s) else try w.writeAll("null");
}

fn jsonWriteF64(w: *std.Io.Writer, val: f64) !void {
    if (!std.math.isFinite(val)) try w.writeAll("null") else try w.print("{d:.4}", .{val});
}

fn jsonWriteOptF64(w: *std.Io.Writer, val: ?f64) !void {
    if (val) |v| try jsonWriteF64(w, v) else try w.writeAll("null");
}

fn jsonWriteOptU64(w: *std.Io.Writer, val: ?u64) !void {
    if (val) |v| try w.print("{d}", .{v}) else try w.writeAll("null");
}

fn jsonWriteOptU32(w: *std.Io.Writer, val: ?u32) !void {
    if (val) |v| try w.print("{d}", .{v}) else try w.writeAll("null");
}

fn jsonWriteOptBool(w: *std.Io.Writer, val: ?bool) !void {
    if (val) |v| try w.writeAll(if (v) "true" else "false") else try w.writeAll("null");
}

fn webMode(suite: args_mod.SuiteKind) []const u8 {
    return switch (suite) {
        .prefill => "prefill",
        .concurrency => "load",
        else => "profile",
    };
}

fn computeWebOverall(r: types.BenchReport) WebOverall {
    var ov: WebOverall = .{ .prompts = 0, .tokens = 0, .errors = r.errors };
    if (r.decode) |d| {
        ov.prompts += 1;
        if (d.ok) {
            ov.tokens += d.completion_tokens;
            ov.tps = d.decode_tok_s orelse d.server_decode_tok_s;
            ov.ttft = d.ttft_ms / 1000.0;
            ov.gap_p50 = seconds(d.itl_p50_ms);
            ov.gap_p95 = seconds(d.itl_p95_ms);
            if (d.spec_drafted) |dr| if (dr > 0) if (d.spec_accepted) |ac| {
                ov.acceptance = @as(f64, @floatFromInt(ac)) / @as(f64, @floatFromInt(dr));
            };
        }
    }
    if (r.prefill.len > 0) {
        ov.prompts += @intCast(r.prefill.len);
        for (r.prefill) |p| {
            if (p.ok and ov.prefill_s == null) ov.prefill_s = p.prefill_ms / 1000.0;
            if (p.ok and ov.ttft == null) ov.ttft = p.ttft_ms / 1000.0;
        }
    }
    if (r.exactness) |ex| {
        ov.checked = ex.checks_total;
        ov.exact = ex.checks_passed;
        for (ex.checks) |c| {
            if (std.mem.eql(u8, c.name, "draft_vs_plain_parity") and c.passed and c.drafts_active == true) {
                if (c.baseline_tok_s) |plain| if (c.candidate_tok_s) |spec| if (plain > 0 and spec > 0) {
                    ov.tps_no_drafts = plain;
                    ov.tps_paired = spec;
                    ov.gain = (spec - plain) / plain;
                    ov.gain_pairs = 1;
                    if (ov.tps == null) ov.tps = spec;
                };
            }
        }
    }
    return ov;
}

fn writeWebBlock(w: *std.Io.Writer, b: WebOverall) !void {
    try w.print("{{\"prompts\":{d},\"tokens\":{d},\"tps\":", .{ b.prompts, b.tokens });
    try jsonWriteOptF64(w, b.tps);
    try w.writeAll(",\"tps_paired\":");
    try jsonWriteOptF64(w, b.tps_paired);
    try w.writeAll(",\"tps_no_drafts\":");
    try jsonWriteOptF64(w, b.tps_no_drafts);
    try w.writeAll(",\"gain\":");
    try jsonWriteOptF64(w, b.gain);
    try w.print(",\"gain_pairs\":{d},\"ttft\":", .{b.gain_pairs});
    try jsonWriteOptF64(w, b.ttft);
    try w.writeAll(",\"prefill_s\":");
    try jsonWriteOptF64(w, b.prefill_s);
    try w.writeAll(",\"gap_p50\":");
    try jsonWriteOptF64(w, b.gap_p50);
    try w.writeAll(",\"gap_p95\":");
    try jsonWriteOptF64(w, b.gap_p95);
    try w.writeAll(",\"acceptance\":");
    try jsonWriteOptF64(w, b.acceptance);
    try w.print(",\"checked\":{d},\"exact\":{d},\"errors\":{d}}}", .{ b.checked, b.exact, b.errors });
}

fn writeTarget(w: *std.Io.Writer, t: types.TargetInfo) !void {
    try w.writeAll("{\"url\":");
    try jsonWriteStr(w, t.url);
    try w.writeAll(",\"model\":");
    try jsonWriteStr(w, redact.redactModelOrPathValue(t.model));
    try w.writeAll(",\"version\":");
    try jsonWriteStr(w, t.version);
    try w.writeAll(",\"backend\":");
    try jsonWriteStr(w, t.backend);
    try w.writeAll(",\"device\":");
    try jsonWriteStr(w, t.device);
    try w.writeAll(",\"max_batch_size\":");
    try jsonWriteOptU32(w, t.max_batch_size);
    try w.writeAll(",\"peak_memory_bytes\":");
    try jsonWriteOptU64(w, t.peak_memory_bytes);
    try w.writeAll(",\"active_memory_bytes\":");
    try jsonWriteOptU64(w, t.active_memory_bytes);
    try w.writeAll(",\"memory_limit_bytes\":");
    try jsonWriteOptU64(w, t.memory_limit_bytes);
    try w.writeAll(",\"revision\":");
    try jsonWriteOptStr(w, t.revision);
    try w.writeAll(",\"config_sha256\":");
    try jsonWriteOptStr(w, t.config_sha256);
    try w.writeAll(",\"tokenizer_sha256\":");
    try jsonWriteOptStr(w, t.tokenizer_sha256);
    try w.writeAll(",\"quantization\":");
    try jsonWriteOptStr(w, t.quantization);
    try w.writeAll(",\"cpu_model\":");
    try jsonWriteOptStr(w, t.cpu_model);
    try w.writeAll(",\"gpu_name\":");
    try jsonWriteOptStr(w, t.gpu_name);
    try w.writeAll(",\"gpu_count\":");
    try jsonWriteOptU32(w, t.gpu_count);
    try w.writeAll(",\"system_memory_bytes\":");
    try jsonWriteOptU64(w, t.system_memory_bytes);
    try w.print(",\"health_ok\":{s}}}", .{if (t.health_ok) "true" else "false"});
}

fn writePrefillArray(w: *std.Io.Writer, items: []const types.PrefillCase) !void {
    try w.writeByte('[');
    for (items, 0..) |p, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try jsonWriteStr(w, p.name);
        try w.print(",\"target_prompt_tokens\":{d},\"prompt_tokens\":", .{p.target_prompt_tokens});
        try jsonWriteOptU64(w, p.prompt_tokens);
        try w.print(",\"cached_tokens\":{d},\"uncached_prompt_tokens\":", .{p.cached_tokens});
        try jsonWriteOptU64(w, p.uncached_prompt_tokens);
        try w.writeAll(",\"ttft_ms\":");
        try jsonWriteF64(w, p.ttft_ms);
        try w.writeAll(",\"prefill_ms\":");
        try jsonWriteF64(w, p.prefill_ms);
        try w.writeAll(",\"prefill_tok_s\":");
        try jsonWriteOptF64(w, p.prefill_tok_s);
        try w.writeAll(",\"timing_source\":");
        try jsonWriteStr(w, p.timing_source);
        try w.writeAll(",\"token_sha256\":");
        try jsonWriteStr(w, p.token_sha256);
        try w.print(",\"ok\":{s},\"error\":", .{if (p.ok) "true" else "false"});
        try jsonWriteOptStr(w, p.error_detail);
        try w.writeByte('}');
    }
    try w.writeByte(']');
}

fn writeDecodeOpt(w: *std.Io.Writer, dec: ?types.DecodeCase) !void {
    const d = dec orelse return w.writeAll("null");
    try w.writeAll("{\"name\":");
    try jsonWriteStr(w, d.name);
    try w.print(",\"prompt_tokens\":{d},\"completion_tokens\":{d},\"ttft_ms\":", .{
        d.prompt_tokens,
        d.completion_tokens,
    });
    try jsonWriteF64(w, d.ttft_ms);
    try w.writeAll(",\"decode_ms\":");
    try jsonWriteOptF64(w, d.decode_ms);
    try w.writeAll(",\"decode_tok_s\":");
    try jsonWriteOptF64(w, d.decode_tok_s);
    try w.writeAll(",\"server_decode_tok_s\":");
    try jsonWriteOptF64(w, d.server_decode_tok_s);
    try w.writeAll(",\"itl_p50_ms\":");
    try jsonWriteOptF64(w, d.itl_p50_ms);
    try w.writeAll(",\"itl_p95_ms\":");
    try jsonWriteOptF64(w, d.itl_p95_ms);
    try w.writeAll(",\"itl_mean_ms\":");
    try jsonWriteOptF64(w, d.itl_mean_ms);
    try w.writeAll(",\"token_sha256\":");
    try jsonWriteStr(w, d.token_sha256);
    try w.writeAll(",\"content_sha256\":");
    try jsonWriteStr(w, d.content_sha256);
    try w.writeAll(",\"token_evidence\":");
    try jsonWriteStr(w, d.token_evidence.label());
    try w.writeAll(",\"drafts_enabled\":");
    try jsonWriteOptBool(w, d.drafts_enabled);
    try w.writeAll(",\"spec_rounds\":");
    try jsonWriteOptU64(w, d.spec_rounds);
    try w.writeAll(",\"spec_drafted\":");
    try jsonWriteOptU64(w, d.spec_drafted);
    try w.writeAll(",\"spec_accepted\":");
    try jsonWriteOptU64(w, d.spec_accepted);
    try w.print(",\"ok\":{s},\"error\":", .{if (d.ok) "true" else "false"});
    try jsonWriteOptStr(w, d.error_detail);
    try w.writeByte('}');
}

fn writeConcurrencyArray(w: *std.Io.Writer, items: []const types.ConcurrencyLevel) !void {
    try w.writeByte('[');
    for (items, 0..) |c, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print(
            "{{\"concurrency\":{d},\"requests_total\":{d},\"requests_ok\":{d},\"requests_failed\":{d}," ++
                "\"retries\":{d},\"wall_ms\":",
            .{ c.concurrency, c.requests_total, c.requests_ok, c.requests_failed, c.retries },
        );
        try jsonWriteF64(w, c.wall_ms);
        try w.print(",\"total_completion_tokens\":{d},\"aggregate_tok_s\":", .{c.total_completion_tokens});
        try jsonWriteF64(w, c.aggregate_tok_s);
        try w.writeAll(",\"per_stream_tok_s\":");
        try jsonWriteOptF64(w, c.per_stream_tok_s);
        try w.writeAll(",\"ttft_p50_ms\":");
        try jsonWriteF64(w, c.ttft_p50_ms);
        try w.writeAll(",\"ttft_p95_ms\":");
        try jsonWriteF64(w, c.ttft_p95_ms);
        try w.writeAll(",\"e2e_p50_ms\":");
        try jsonWriteF64(w, c.e2e_p50_ms);
        try w.writeAll(",\"e2e_p95_ms\":");
        try jsonWriteF64(w, c.e2e_p95_ms);
        try w.writeAll(",\"first_error\":");
        try jsonWriteOptStr(w, c.first_error);
        try w.writeByte('}');
    }
    try w.writeByte(']');
}

fn writeCacheOpt(w: *std.Io.Writer, cache_opt: ?types.CacheCase) !void {
    const c = cache_opt orelse return w.writeAll("null");
    try w.print(
        "{{\"prompt_tokens_cold\":{d},\"prompt_tokens_warm\":{d},\"cached_tokens\":{d},\"cache_hit_ratio\":",
        .{ c.prompt_tokens_cold, c.prompt_tokens_warm, c.cached_tokens },
    );
    try jsonWriteF64(w, c.cache_hit_ratio);
    try w.writeAll(",\"cold_ttft_ms\":");
    try jsonWriteF64(w, c.cold_ttft_ms);
    try w.writeAll(",\"warm_ttft_ms\":");
    try jsonWriteF64(w, c.warm_ttft_ms);
    try w.writeAll(",\"ttft_speedup\":");
    try jsonWriteF64(w, c.ttft_speedup);
    try w.writeAll(",\"cold_token_sha256\":");
    try jsonWriteStr(w, c.cold_token_sha256);
    try w.writeAll(",\"warm_token_sha256\":");
    try jsonWriteStr(w, c.warm_token_sha256);
    try w.print(
        ",\"token_parity\":{s},\"used_cache_salt\":{s},\"ok\":{s},\"error\":",
        .{
            if (c.token_parity) "true" else "false",
            if (c.used_cache_salt) "true" else "false",
            if (c.ok) "true" else "false",
        },
    );
    try jsonWriteOptStr(w, c.error_detail);
    try w.writeByte('}');
}

fn writeExactnessOpt(w: *std.Io.Writer, ex_opt: ?types.ExactnessSummary) !void {
    const ex = ex_opt orelse return w.writeAll("null");
    try w.print(
        "{{\"exact\":{s},\"checks_total\":{d},\"checks_passed\":{d},\"checks_failed\":{d},\"token_sha256\":",
        .{ if (ex.exact) "true" else "false", ex.checks_total, ex.checks_passed, ex.checks_failed },
    );
    try jsonWriteStr(w, ex.token_sha256);
    try w.writeAll(",\"checks\":[");
    for (ex.checks, 0..) |c, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try jsonWriteStr(w, c.name);
        try w.print(",\"passed\":{s},\"status\":", .{if (c.passed) "true" else "false"});
        try jsonWriteStr(w, c.status);
        try w.print(",\"token_count\":{d},\"baseline_sha256\":", .{c.token_count});
        try jsonWriteStr(w, c.baseline_sha256);
        try w.writeAll(",\"candidate_sha256\":");
        try jsonWriteStr(w, c.candidate_sha256);
        try w.writeAll(",\"baseline_tok_s\":");
        try jsonWriteOptF64(w, c.baseline_tok_s);
        try w.writeAll(",\"candidate_tok_s\":");
        try jsonWriteOptF64(w, c.candidate_tok_s);
        try w.writeAll(",\"speedup\":");
        try jsonWriteOptF64(w, c.speedup);
        try w.writeAll(",\"drafts_active\":");
        try jsonWriteOptBool(w, c.drafts_active);
        try w.writeAll(",\"detail\":");
        try jsonWriteOptStr(w, c.detail);
        try w.writeByte('}');
    }
    try w.writeAll("]}");
}

fn writeWebCompatSections(w: *std.Io.Writer, r: types.BenchReport) !void {
    const ov = computeWebOverall(r);
    const engine_ver = if (!std.mem.eql(u8, r.target.version, "unknown")) r.target.version else r.tensorfold_version;
    var max_c: u32 = 1;
    for (r.concurrency) |c| if (c.concurrency > max_c) {
        max_c = c.concurrency;
    };
    try w.writeAll(",\"id\":");
    try jsonWriteStr(w, r.run_id);
    try w.print(",\"created\":{d},\"finished\":{d},\"mode\":", .{ r.created_at_s, r.finished_at_s });
    try jsonWriteStr(w, webMode(r.suite));
    try w.writeAll(",\"status\":");
    try jsonWriteStr(w, if (std.mem.eql(u8, r.verdict, "PASS")) "done" else "failed");
    try w.writeAll(",\"model\":");
    try jsonWriteStr(w, redact.redactModelOrPathValue(r.target.model));
    try w.writeAll(",\"engine\":\"TensorFold ");
    for (engine_ver) |ch| if (ch != '"' and ch != '\\' and ch >= 0x20) try w.writeByte(ch);
    try w.print("\",\"studio\":\"tensorfold-bench/1\",\"max_concurrency\":{d}", .{max_c});
    try w.writeAll(
        ",\"protocol\":{\"temperature\":0.0,\"top_p\":1.0,\"warmup_tokens\":0," ++
            "\"thinking\":\"off (enable_thinking=false)\",\"output_format\":\"plain text\"}",
    );
    try w.writeAll(",\"machine\":{\"chip\":");
    try jsonWriteStr(w, r.target.gpu_name orelse r.target.device);
    try w.writeAll(",\"backend\":");
    try jsonWriteStr(w, r.target.backend);
    try w.writeAll(",\"ram_bytes\":");
    try jsonWriteOptU64(w, r.target.system_memory_bytes);
    try w.writeAll(",\"tensorfold_version\":");
    try jsonWriteStr(w, engine_ver);
    try w.writeAll("},\"hardware\":null,\"memory\":");
    if (r.target.peak_memory_bytes) |peak| {
        try w.print("{{\"engine_peak_bytes\":{d},\"system_peak_bytes\":null,\"samples\":null}}", .{peak});
    } else {
        try w.writeAll("null");
    }
    try w.writeAll(",\"summary\":{\"overall\":");
    try writeWebBlock(w, ov);
    try w.writeAll(",\"suites\":{");
    if (r.decode != null) {
        try w.writeAll("\"decode\":");
        try writeWebBlock(w, ov);
    }
    try w.writeAll("},\"sweep\":[");
    for (r.prefill, 0..) |p, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{{\"size\":{d},\"prompt_tokens\":", .{p.target_prompt_tokens});
        try jsonWriteOptU64(w, p.prompt_tokens);
        try w.print(",\"cached\":{d},\"prefill_s\":", .{p.cached_tokens});
        try jsonWriteOptF64(w, if (p.ok) p.prefill_ms / 1000.0 else null);
        try w.writeAll(",\"ttft\":");
        try jsonWriteOptF64(w, if (p.ok) p.ttft_ms / 1000.0 else null);
        try w.writeAll(",\"prefill_tps\":");
        try jsonWriteOptF64(w, if (p.ok) p.prefill_tok_s else null);
        try w.writeAll(",\"error\":");
        try jsonWriteOptStr(w, p.error_detail);
        try w.writeByte('}');
    }
    try w.writeAll("],\"load\":[");
    for (r.concurrency, 0..) |c, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{{\"concurrency\":{d},\"requests\":{d},\"errors\":{d},\"total_tps\":", .{
            c.concurrency,
            c.requests_total,
            c.requests_failed,
        });
        try jsonWriteOptF64(w, if (c.requests_ok > 0) c.aggregate_tok_s else null);
        try w.writeAll(",\"per_request_tps\":");
        try jsonWriteOptF64(w, if (c.requests_ok > 0) c.per_stream_tok_s else null);
        try w.writeAll(",\"ttft_p50\":");
        try jsonWriteOptF64(w, if (c.requests_ok > 0) c.ttft_p50_ms / 1000.0 else null);
        try w.writeAll(",\"ttft_p95\":");
        try jsonWriteOptF64(w, if (c.requests_ok > 0) c.ttft_p95_ms / 1000.0 else null);
        try w.writeByte('}');
    }
    try w.writeAll("]},\"results\":[");
    var res_count: usize = 0;
    if (r.decode) |d| {
        try w.writeAll("{\"suite\":\"decode\",\"prompt\":");
        try jsonWriteStr(w, d.name);
        try w.writeAll(",\"draft\":true,\"error\":");
        try jsonWriteOptStr(w, d.error_detail);
        try w.print(",\"text\":\"\",\"same\":null,\"compared_by\":null,\"m\":{{\"tokens\":{d},\"tps\":", .{d.completion_tokens});
        try jsonWriteOptF64(w, if (d.ok) d.decode_tok_s else null);
        try w.writeAll(",\"ttft\":");
        try jsonWriteOptF64(w, if (d.ok) d.ttft_ms / 1000.0 else null);
        try w.writeAll(",\"prefill_s\":null,\"gap_p50\":");
        try jsonWriteOptF64(w, if (d.ok) seconds(d.itl_p50_ms) else null);
        try w.writeAll(",\"gap_p95\":");
        try jsonWriteOptF64(w, if (d.ok) seconds(d.itl_p95_ms) else null);
        try w.writeAll(",\"sha\":");
        try jsonWriteStr(w, d.token_sha256);
        try w.writeAll(",\"runtime\":{\"drafts\":");
        try jsonWriteOptBool(w, d.drafts_enabled);
        try w.writeAll(",\"drafted\":");
        try jsonWriteOptU64(w, d.spec_drafted);
        try w.writeAll(",\"accepted\":");
        try jsonWriteOptU64(w, d.spec_accepted);
        try w.writeAll("}}}");
        res_count += 1;
    }
    for (r.prefill) |p| {
        if (res_count > 0) try w.writeByte(',');
        try w.writeAll("{\"suite\":\"prefill\",\"prompt\":");
        try jsonWriteStr(w, p.name);
        try w.writeAll(",\"draft\":true,\"error\":");
        try jsonWriteOptStr(w, p.error_detail);
        try w.writeAll(",\"text\":\"\",\"m\":{\"tokens\":null,\"tps\":null,\"ttft\":");
        try jsonWriteOptF64(w, if (p.ok) p.ttft_ms / 1000.0 else null);
        try w.writeAll(",\"prefill_s\":");
        try jsonWriteOptF64(w, if (p.ok) p.prefill_ms / 1000.0 else null);
        try w.writeAll(",\"gap_p50\":null,\"gap_p95\":null,\"runtime\":{}}}");
        res_count += 1;
    }
    try w.writeAll("],\"notes\":[");
    for (r.notes, 0..) |note, idx| {
        if (idx > 0) try w.writeByte(',');
        try jsonWriteStr(w, note);
    }
    try w.writeByte(']');
}

/// Encodes `BenchReport` as canonical JSON compatible with TensorFold Web `report_html.py`.
pub fn encodeJsonAlloc(a: Allocator, r: types.BenchReport) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    try w.print("{{\"schema_version\":{d},\"kind\":", .{types.schema_version});
    try jsonWriteStr(w, types.report_kind);
    try w.writeAll(",\"tensorfold_version\":");
    try jsonWriteStr(w, r.tensorfold_version);
    try w.writeAll(",\"suite\":");
    try jsonWriteStr(w, r.suite.label());
    try w.writeAll(",\"suite_sha256\":");
    try jsonWriteStr(w, &r.suite_sha256);
    try w.print(",\"seed\":{d},\"command\":", .{r.seed});
    try jsonWriteStr(w, r.command);
    try w.writeAll(",\"target\":");
    try writeTarget(w, r.target);
    try w.writeAll(",\"compare_url\":");
    try jsonWriteOptStr(w, r.compare_url);
    try w.print(",\"settings\":{{\"max_tokens\":{d},\"timeout_s\":{d},\"seed\":{d}}}", .{
        r.max_tokens,
        r.timeout_s,
        r.seed,
    });
    try w.writeAll(",\"prefill\":");
    try writePrefillArray(w, r.prefill);
    try w.writeAll(",\"decode\":");
    try writeDecodeOpt(w, r.decode);
    try w.writeAll(",\"concurrency\":");
    try writeConcurrencyArray(w, r.concurrency);
    try w.writeAll(",\"cache\":");
    try writeCacheOpt(w, r.cache);
    try w.writeAll(",\"exactness\":");
    try writeExactnessOpt(w, r.exactness);
    try w.print(",\"errors\":{d},\"token_sha256\":", .{r.errors});
    try jsonWriteStr(w, r.token_sha256);
    try w.writeAll(",\"exact\":");
    try jsonWriteOptBool(w, r.exact);
    try w.writeAll(",\"verdict\":");
    try jsonWriteStr(w, r.verdict);
    try writeWebCompatSections(w, r);
    try w.writeByte('}');
    return out.toOwnedSlice();
}

fn seconds(ms: ?f64) ?f64 {
    return if (ms) |value| value / 1000.0 else null;
}
