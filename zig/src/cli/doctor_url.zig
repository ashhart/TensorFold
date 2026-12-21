//! Live serving-stack canary runner for `tensorfold doctor --url <URL>`.

const std = @import("std");
const builtin = @import("builtin");
pub const http = @import("doctor_url_http.zig");
pub const eval = @import("doctor_url_eval.zig");
const checks = @import("doctor_checks.zig");
const Allocator = std.mem.Allocator;

pub const schema_version: u32 = 1;
pub const CheckRow = eval.CheckRow;
pub const TimingBreakdown = eval.TimingBreakdown;
pub const LoadSample = eval.LoadSample;
pub const evaluateTimingConsistency = eval.evaluateTimingConsistency;
pub const evaluateSseFlush = eval.evaluateSseFlush;
pub const evaluatePrefixCache = eval.evaluatePrefixCache;
pub const evaluateHostLoad = eval.evaluateHostLoad;
pub const evaluateToolWireBody = eval.evaluateToolWireBody;
pub const evaluateTemplateReplay = eval.evaluateTemplateReplay;

pub const CanaryOptions = struct {
    url: []const u8,
    model: ?[]const u8 = null,
    api_key: ?[]const u8 = null,
    timeout_s: u32 = http.default_timeout_s,
    strict_load: bool = false,
    json: bool = false,
};

pub const CanaryReport = struct {
    schema_version: u32 = schema_version,
    url: []const u8,
    model: []const u8,
    status: []const u8,
    exit_code: u8,
    stream_buffered: bool = false,
    prefix_cold_ms: f64 = 0.0,
    prefix_warm_ms: f64 = 0.0,
    prefix_delta_ms: f64 = 0.0,
    prefix_cached_tokens: u64 = 0,
    load_1m: ?f64 = null,
    logical_cores: u32 = 1,
    load_ceiling: f64 = 0.2,
    ok_count: u32 = 0,
    warn_count: u32 = 0,
    fail_count: u32 = 0,
    checks: []const CheckRow,
};

const shared_prefix_text =
    "Deterministic serving canary prefix block: verify prompt-cache reuse across repeated turns. " ++
    "Section A states that cold prefill computes all prompt KV entries from scratch while warm " ++
    "resumption reuses identical prefix blocks without changing output tokens. Section B states " ++
    "that streaming responses flush token deltas incrementally rather than buffering the entire reply. " ++
    "Section C confirms exact greedy tool-call wire serialization and template round-trip fidelity.";

fn writeJsonStr(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeByte('"');
    for (text) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}

extern "c" fn getloadavg(loadavg: [*]f64, nelem: c_int) c_int;

/// Probes local 1-minute load average and logical core count cleanly on POSIX hosts.
pub fn sampleLocalLoad() LoadSample {
    const cores: u32 = @intCast(@max(std.Thread.getCpuCount() catch 1, 1));
    if (builtin.os.tag == .windows) return .{ .load_1m = null, .logical_cores = cores };
    var avgs: [3]f64 = .{ 0.0, 0.0, 0.0 };
    if (getloadavg(&avgs, 1) >= 1 and std.math.isFinite(avgs[0]) and avgs[0] >= 0.0) {
        return .{ .load_1m = avgs[0], .logical_cores = cores };
    }
    return .{ .load_1m = null, .logical_cores = cores };
}

fn buildToolPayload(a: Allocator, model: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"model\":");
    try writeJsonStr(w, model);
    try w.writeAll(",\"temperature\":0,\"max_tokens\":64,\"stream\":false," ++
        "\"messages\":[{\"role\":\"user\",\"content\":\"Call echo_checksum with tag tf-probe and n 7.\"}]," ++
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"echo_checksum\"," ++
        "\"description\":\"Return deterministic probe tag and integer.\"," ++
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"tag\":{\"type\":\"string\"}," ++
        "\"n\":{\"type\":\"integer\"}},\"required\":[\"tag\",\"n\"]}}}]," ++
        "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"echo_checksum\"}}}");
    return out.toOwnedSlice();
}

fn buildReplayPayload(a: Allocator, model: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"model\":");
    try writeJsonStr(w, model);
    try w.writeAll(",\"temperature\":0,\"max_tokens\":24,\"stream\":false," ++
        "\"messages\":[{\"role\":\"system\",\"content\":\"Reply concisely.\"}," ++
        "{\"role\":\"user\",\"content\":\"Remember code 42.\"}," ++
        "{\"role\":\"assistant\",\"content\":\"Noted: 42.\"}," ++
        "{\"role\":\"user\",\"content\":\"Repeat the code number only.\"}]}");
    return out.toOwnedSlice();
}

fn buildSsePayload(a: Allocator, model: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"model\":");
    try writeJsonStr(w, model);
    try w.writeAll(",\"temperature\":0,\"max_tokens\":16,\"stream\":true," ++
        "\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 8 separated by spaces.\"}]}");
    return out.toOwnedSlice();
}

fn buildPrefixPayload(a: Allocator, model: []const u8, suffix: []const u8) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    const w = &out.writer;
    try w.writeAll("{\"model\":");
    try writeJsonStr(w, model);
    const msg_prefix = ",\"temperature\":0,\"max_tokens\":16,\"stream\":false," ++
        "\"messages\":[{\"role\":\"user\",\"content\":";
    try w.writeAll(msg_prefix);
    const prompt = try std.fmt.allocPrint(a, "{s}\n{s}", .{ shared_prefix_text, suffix });
    try writeJsonStr(w, prompt);
    try w.writeAll("}]}");
    return out.toOwnedSlice();
}

fn probeErrorRow(a: Allocator, id: []const u8, title: []const u8, prefix: []const u8, err: anyerror) !CheckRow {
    return .{
        .id = id,
        .title = title,
        .status = .fail,
        .summary = try std.fmt.allocPrint(a, "{s}: {s}", .{ prefix, @errorName(err) }),
    };
}

fn probeReplay(
    a: Allocator,
    io: std.Io,
    chat_url: []const u8,
    model: []const u8,
    opts: CanaryOptions,
    timing_opt: *?TimingBreakdown,
) !CheckRow {
    const body = try buildReplayPayload(a, model);
    const r1 = http.requestJson(a, io, .POST, chat_url, body, opts.api_key, opts.timeout_s) catch |e|
        return probeErrorRow(a, "chat_template_replay", "Chat template replay", "replay pass 1 failed", e);
    const r2 = http.requestJson(a, io, .POST, chat_url, body, opts.api_key, opts.timeout_s) catch |e|
        return probeErrorRow(a, "chat_template_replay", "Chat template replay", "replay pass 2 failed", e);
    if (r1.status_code != 200 or r2.status_code != 200) {
        const msg = try std.fmt.allocPrint(a, "replay returned HTTP {d}/{d}", .{ r1.status_code, r2.status_code });
        return .{ .id = "chat_template_replay", .title = "Chat template replay", .status = .fail, .summary = msg };
    }
    if (timing_opt.* == null) {
        if (std.json.parseFromSlice(std.json.Value, a, r1.body, .{})) |p1| {
            if (p1.value == .object) timing_opt.* = eval.extractTiming(p1.value.object);
        } else |_| {}
    }
    return eval.evaluateTemplateReplay(a, r1.body, r2.body);
}

const PrefixOutcome = struct { row: CheckRow, cold_ms: f64 = 0.0, warm_ms: f64 = 0.0, warm_cached: u64 = 0 };

fn probePrefixCache(
    a: Allocator,
    io: std.Io,
    chat_url: []const u8,
    model: []const u8,
    opts: CanaryOptions,
    timing_opt: *?TimingBreakdown,
) !PrefixOutcome {
    const cold_req = try buildPrefixPayload(a, model, "Summarize Section A in five words.");
    const warm_req = try buildPrefixPayload(a, model, "Summarize Section B in five words.");
    const cr = http.requestJson(a, io, .POST, chat_url, cold_req, opts.api_key, opts.timeout_s) catch |e|
        return .{ .row = try probeErrorRow(a, "prefix_cache_delta", "Prefix cache delta", "cold probe failed", e) };
    const wr = http.requestJson(a, io, .POST, chat_url, warm_req, opts.api_key, opts.timeout_s) catch |e|
        return .{ .row = try probeErrorRow(a, "prefix_cache_delta", "Prefix cache delta", "warm probe failed", e) };
    if (cr.status_code != 200 or wr.status_code != 200) {
        const msg = try std.fmt.allocPrint(a, "prefix probe HTTP {d}/{d}", .{ cr.status_code, wr.status_code });
        return .{ .row = .{
            .id = "prefix_cache_delta",
            .title = "Prefix cache delta",
            .status = .fail,
            .summary = msg,
        } };
    }
    var cold_cached: u64 = 0;
    var warm_cached: u64 = 0;
    if (std.json.parseFromSlice(std.json.Value, a, cr.body, .{})) |p| {
        if (p.value == .object) {
            cold_cached = eval.extractCachedTokens(p.value.object);
            if (timing_opt.* == null) timing_opt.* = eval.extractTiming(p.value.object);
        }
    } else |_| {}
    if (std.json.parseFromSlice(std.json.Value, a, wr.body, .{})) |p| {
        if (p.value == .object) warm_cached = eval.extractCachedTokens(p.value.object);
    } else |_| {}
    return .{
        .row = try eval.evaluatePrefixCache(a, cr.elapsed_ms, wr.elapsed_ms, cold_cached, warm_cached),
        .cold_ms = cr.elapsed_ms,
        .warm_ms = wr.elapsed_ms,
        .warm_cached = warm_cached,
    };
}

/// Runs the complete live serving-stack canary against `opts.url` with an injectable host load sample.
pub fn runCanaryWithLoad(a: Allocator, io: std.Io, opts: CanaryOptions, load_sample: LoadSample) !CanaryReport {
    var rows: std.ArrayList(CheckRow) = .empty;
    var selected_model: []const u8 = opts.model orelse "";
    var stream_buffered = false;
    var cold_ms: f64 = 0.0;
    var warm_ms: f64 = 0.0;
    var warm_cached: u64 = 0;
    var timing_opt: ?TimingBreakdown = null;

    const models_url = try http.buildApiUrl(a, opts.url, "/models");
    var reachable = false;
    if (http.requestJson(a, io, .GET, models_url, null, opts.api_key, opts.timeout_s)) |resp| {
        if (resp.status_code >= 200 and resp.status_code < 300) {
            const mp = try eval.parseModelsBody(a, resp.body, opts.model);
            try rows.append(a, mp.row);
            if (mp.model) |m| {
                selected_model = m;
                reachable = true;
            }
        } else {
            try rows.append(a, .{
                .id = "models_endpoint",
                .title = "/v1/models probe",
                .status = .fail,
                .summary = try std.fmt.allocPrint(a, "GET /v1/models returned HTTP {d}", .{resp.status_code}),
                .fix = "Confirm the server is running and accepts the supplied API key.",
            });
        }
    } else |err| {
        try rows.append(a, try probeErrorRow(a, "models_endpoint", "/v1/models probe", "cannot reach /v1/models", err));
    }

    if (reachable) {
        const chat_url = try http.buildApiUrl(a, opts.url, "/chat/completions");

        const tool_body = try buildToolPayload(a, selected_model);
        if (http.requestJson(a, io, .POST, chat_url, tool_body, opts.api_key, opts.timeout_s)) |resp| {
            if (resp.status_code >= 200 and resp.status_code < 300) {
                const tr = try eval.evaluateToolWireBody(a, resp.body);
                if (tr.timing) |tb| timing_opt = tb;
                try rows.append(a, tr.row);
            } else {
                const msg = try std.fmt.allocPrint(a, "tool-call probe HTTP {d}", .{resp.status_code});
                try rows.append(a, .{
                    .id = "tool_call_wire",
                    .title = "Tool-call wire",
                    .status = .fail,
                    .summary = msg,
                });
            }
        } else |err| {
            try rows.append(a, try probeErrorRow(a, "tool_call_wire", "Tool-call wire", "tool-call probe failed", err));
        }

        try rows.append(a, try probeReplay(a, io, chat_url, selected_model, opts, &timing_opt));

        const sse_body = try buildSsePayload(a, selected_model);
        if (http.postSseTimed(a, io, chat_url, sse_body, opts.api_key, opts.timeout_s)) |trace| {
            const sse_eval = try eval.evaluateSseFlush(a, trace);
            stream_buffered = sse_eval.buffered;
            try rows.append(a, sse_eval.row);
        } else |err| {
            try rows.append(a, try probeErrorRow(a, "sse_stream_flush", "SSE stream flush", "SSE probe failed", err));
        }

        const pref = try probePrefixCache(a, io, chat_url, selected_model, opts, &timing_opt);
        cold_ms = pref.cold_ms;
        warm_ms = pref.warm_ms;
        warm_cached = pref.warm_cached;
        try rows.append(a, pref.row);

        try rows.append(a, try eval.evaluateTimingConsistency(a, timing_opt));
    }

    try rows.append(a, try eval.evaluateHostLoad(a, load_sample, opts.strict_load));

    var ok_n: u32 = 0;
    var warn_n: u32 = 0;
    var fail_n: u32 = 0;
    for (rows.items) |r| switch (r.status) {
        .ok => ok_n += 1,
        .warn => warn_n += 1,
        .fail => fail_n += 1,
    };
    const overall: checks.Status = if (fail_n > 0) .fail else if (warn_n > 0) .warn else .ok;
    const cores: u32 = @max(load_sample.logical_cores, 1);
    return .{
        .url = opts.url,
        .model = selected_model,
        .status = overall.jsonName(),
        .exit_code = if (fail_n > 0) 1 else 0,
        .stream_buffered = stream_buffered,
        .prefix_cold_ms = cold_ms,
        .prefix_warm_ms = warm_ms,
        .prefix_delta_ms = cold_ms - warm_ms,
        .prefix_cached_tokens = warm_cached,
        .load_1m = load_sample.load_1m,
        .logical_cores = cores,
        .load_ceiling = eval.load_per_core_ceiling * @as(f64, @floatFromInt(cores)),
        .ok_count = ok_n,
        .warn_count = warn_n,
        .fail_count = fail_n,
        .checks = try rows.toOwnedSlice(a),
    };
}

/// Renders the live serving-stack canary report as human terminal text.
pub fn renderHuman(rep: CanaryReport, out: *std.Io.Writer) !void {
    try out.print("TensorFold Serving Canary ({s})\n", .{rep.url});
    if (rep.model.len > 0) try out.print("Model: {s}\n", .{rep.model});
    for (rep.checks) |c| {
        const pad = if (c.status == .ok) "   " else " ";
        try out.print("{s}{s}{s}: {s}\n", .{ c.status.tag(), pad, c.title, c.summary });
        if (c.detail) |d| try out.print("       {s}\n", .{d});
        if (c.fix) |f| try out.print("       Fix: {s}\n", .{f});
    }
    try out.print("\nSummary: {d} ok, {d} warning(s), {d} failure(s) (exit {d})\n", .{
        rep.ok_count,
        rep.warn_count,
        rep.fail_count,
        rep.exit_code,
    });
}

/// Encodes the live serving-stack canary report as indented JSON.
pub fn renderJsonAlloc(a: Allocator, rep: CanaryReport) ![]u8 {
    return std.json.Stringify.valueAlloc(a, rep, .{ .whitespace = .indent_2 });
}

fn resolveApiKey(explicit: ?[]const u8, env: ?*const std.process.Environ.Map) ?[]const u8 {
    if (explicit) |k| return k;
    const m = env orelse return null;
    const raw = m.get("TENSORFOLD_API_KEY") orelse return null;
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (trimmed.len > 0) return trimmed;
    }
    return null;
}

/// CLI entrypoint for `tensorfold doctor --url <URL>`.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    env: ?*const std.process.Environ.Map,
    opts_in: CanaryOptions,
) !u8 {
    var opts = opts_in;
    opts.api_key = resolveApiKey(opts.api_key, env);
    const rep = try runCanaryWithLoad(a, io, opts, sampleLocalLoad());
    if (opts.json) {
        const json = try renderJsonAlloc(a, rep);
        try out.print("{s}\n", .{json});
    } else {
        try renderHuman(rep, out);
    }
    return rep.exit_code;
}
