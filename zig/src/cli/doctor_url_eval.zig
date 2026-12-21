//! Pure serving-stack canary evaluators for `tensorfold doctor --url`.

const std = @import("std");
const http = @import("doctor_url_http.zig");
const checks = @import("doctor_checks.zig");
const Allocator = std.mem.Allocator;

pub const timing_rel_tolerance: f64 = 0.01;
pub const load_per_core_ceiling: f64 = 0.2;

pub const CheckRow = struct {
    id: []const u8,
    title: []const u8,
    status: checks.Status,
    summary: []const u8,
    detail: ?[]const u8 = null,
    fix: ?[]const u8 = null,
};

pub const TimingBreakdown = struct {
    tokenize_s: f64,
    prefill_s: f64,
    ttft_s: f64,
};

pub const LoadSample = struct {
    load_1m: ?f64,
    logical_cores: u32,
};

const template_leak_markers = [_][]const u8{
    "<|im_start|>",
    "<|im_end|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_of_text|>",
    "<|message_model|>",
    "<s>",
    "</s>",
};

const unparsed_tool_markers = [_][]const u8{
    "<tool_call>",
    "</tool_call>",
    "<|call|>",
    "<function=",
};

fn jsonNumber(val: ?std.json.Value) ?f64 {
    const v = val orelse return null;
    return switch (v) {
        .float => |x| if (std.math.isFinite(x)) x else null,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn jsonU64(val: ?std.json.Value) u64 {
    const v = val orelse return 0;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else 0,
        else => 0,
    };
}

fn findMarker(text: []const u8, markers: []const []const u8) ?[]const u8 {
    for (markers) |m| if (std.mem.indexOf(u8, text, m) != null) return m;
    return null;
}

fn failRow(id: []const u8, title: []const u8, summary: []const u8, fix: ?[]const u8) CheckRow {
    return .{ .id = id, .title = title, .status = .fail, .summary = summary, .fix = fix };
}

/// Extracts `tokenize_s`, `prefill_s`, and `ttft_s` (or `_ms` equivalents) from a JSON completion response.
pub fn extractTiming(root: std.json.ObjectMap) ?TimingBreakdown {
    const obj: std.json.ObjectMap = blk: {
        if (root.get("timings")) |v| if (v == .object) break :blk v.object;
        if (root.get("tensorfold")) |tf| if (tf == .object) {
            if (tf.object.get("timings")) |v| if (v == .object) break :blk v.object;
        };
        if (root.get("usage")) |u| if (u == .object) {
            if (u.object.get("timings")) |v| if (v == .object) break :blk v.object;
        };
        return null;
    };
    const tok_s = jsonNumber(obj.get("tokenize_s")) orelse
        if (jsonNumber(obj.get("tokenize_ms"))) |ms| ms / 1000.0 else return null;
    const pre_s = jsonNumber(obj.get("prefill_s")) orelse
        if (jsonNumber(obj.get("prefill_ms"))) |ms| ms / 1000.0 else return null;
    const ttft_s = jsonNumber(obj.get("ttft_s")) orelse
        if (jsonNumber(obj.get("ttft_ms"))) |ms| ms / 1000.0 else return null;
    return .{ .tokenize_s = tok_s, .prefill_s = pre_s, .ttft_s = ttft_s };
}

/// Extracts `usage.prompt_tokens_details.cached_tokens` from a completion response object.
pub fn extractCachedTokens(root: std.json.ObjectMap) u64 {
    const u_val = root.get("usage") orelse return 0;
    if (u_val != .object) return 0;
    const det = u_val.object.get("prompt_tokens_details") orelse return 0;
    if (det != .object) return 0;
    return jsonU64(det.object.get("cached_tokens"));
}

/// Evaluates whether `tokenize_s + prefill_s == ttft_s` within 1% relative tolerance.
pub fn evaluateTimingConsistency(a: Allocator, timing: ?TimingBreakdown) !CheckRow {
    const tb = timing orelse return .{
        .id = "timing_consistency",
        .title = "Timing consistency",
        .status = .ok,
        .summary = "no tokenize/prefill/ttft breakdown reported",
    };
    const ok_num = std.math.isFinite(tb.tokenize_s) and
        std.math.isFinite(tb.prefill_s) and
        std.math.isFinite(tb.ttft_s);
    if (!ok_num or tb.tokenize_s < 0.0 or tb.prefill_s < 0.0 or tb.ttft_s <= 0.0) {
        return failRow(
            "timing_consistency",
            "Timing consistency",
            "invalid negative or non-finite timing fields",
            "Ensure tokenize_s >= 0, prefill_s >= 0, and ttft_s > 0 in server timings.",
        );
    }
    const sum_s = tb.tokenize_s + tb.prefill_s;
    const rel_err = @abs(sum_s - tb.ttft_s) / tb.ttft_s;
    const detail = try std.fmt.allocPrint(
        a,
        "tokenize_s={d:.6} + prefill_s={d:.6} = {d:.6} vs ttft_s={d:.6} (err={d:.3}%)",
        .{ tb.tokenize_s, tb.prefill_s, sum_s, tb.ttft_s, rel_err * 100.0 },
    );
    if (rel_err <= timing_rel_tolerance) {
        return .{
            .id = "timing_consistency",
            .title = "Timing consistency",
            .status = .ok,
            .summary = "tokenize_s + prefill_s matches ttft_s within 1%",
            .detail = detail,
        };
    }
    return .{
        .id = "timing_consistency",
        .title = "Timing consistency",
        .status = .fail,
        .summary = "tokenize_s + prefill_s deviates from ttft_s by more than 1%",
        .detail = detail,
        .fix = "Audit server TTFT accounting for uncounted queue wait or split prefill timing.",
    };
}

/// Evaluates whether an SSE trace exhibits buffered chunk coalescing (`stream_buffered`).
pub fn evaluateSseFlush(a: Allocator, trace: http.SseTrace) !struct { row: CheckRow, buffered: bool } {
    if (trace.status_code < 200 or trace.status_code >= 300) {
        const msg = try std.fmt.allocPrint(a, "SSE probe returned HTTP {d}", .{trace.status_code});
        return .{
            .buffered = false,
            .row = failRow("sse_stream_flush", "SSE stream flush", msg, "Verify stream=true emits text/event-stream."),
        };
    }
    if (trace.token_events == 0 or !trace.saw_done) {
        const msg = try std.fmt.allocPrint(
            a,
            "incomplete SSE stream ({d} delta events, done={})",
            .{ trace.token_events, trace.saw_done },
        );
        return .{
            .buffered = false,
            .row = failRow("sse_stream_flush", "SSE stream flush", msg, "Emit delta events and finish with [DONE]."),
        };
    }
    const single_burst = trace.token_events >= 4 and trace.distinct_batches <= 1 and trace.ttfb_ms >= 20.0;
    const collapsed = trace.token_events >= 4 and trace.ttfb_ms >= 30.0 and
        trace.stream_span_ms < 0.05 * trace.ttfb_ms and trace.max_events_per_batch * 2 >= trace.token_events;
    const buffered = single_burst or collapsed;
    const detail = try std.fmt.allocPrint(
        a,
        "events={d} batches={d} max_batch={d} ttfb={d:.1}ms span={d:.1}ms",
        .{
            trace.token_events,
            trace.distinct_batches,
            trace.max_events_per_batch,
            trace.ttfb_ms,
            trace.stream_span_ms,
        },
    );
    if (buffered) {
        return .{
            .buffered = true,
            .row = .{
                .id = "sse_stream_flush",
                .title = "SSE stream flush",
                .status = .fail,
                .summary = "stream_buffered detected: SSE token deltas coalesced into a buffered burst",
                .detail = detail,
                .fix = "Disable proxy buffering (X-Accel-Buffering: no) and flush every SSE frame immediately.",
            },
        };
    }
    return .{
        .buffered = false,
        .row = .{
            .id = "sse_stream_flush",
            .title = "SSE stream flush",
            .status = .ok,
            .summary = "SSE deltas streamed incrementally without buffering",
            .detail = detail,
        },
    };
}

/// Evaluates warm vs cold prefix-cache hit delta from token telemetry and wall latency.
pub fn evaluatePrefixCache(
    a: Allocator,
    cold_ms: f64,
    warm_ms: f64,
    cold_cached: u64,
    warm_cached: u64,
) !CheckRow {
    const delta_ms = cold_ms - warm_ms;
    const detail = try std.fmt.allocPrint(
        a,
        "cold={d:.1}ms (cached={d}) warm={d:.1}ms (cached={d}) delta={d:.1}ms",
        .{ cold_ms, cold_cached, warm_ms, warm_cached, delta_ms },
    );
    const hit = warm_cached > cold_cached or warm_cached > 0 or (cold_ms > 5.0 and warm_ms < cold_ms * 0.90);
    if (hit) {
        return .{
            .id = "prefix_cache_delta",
            .title = "Prefix cache delta",
            .status = .ok,
            .summary = "prefix-cache reuse observed on warm turn",
            .detail = detail,
        };
    }
    return .{
        .id = "prefix_cache_delta",
        .title = "Prefix cache delta",
        .status = .warn,
        .summary = "no prefix-cache hit tokens or warm speedup observed",
        .detail = detail,
        .fix = "Enable prompt prefix caching and verify identical prompt prefix hashing across turns.",
    };
}

/// Evaluates host 1-minute load average against the `0.2 * logical_cores` clean-benchmark ceiling.
pub fn evaluateHostLoad(a: Allocator, sample: LoadSample, strict: bool) !CheckRow {
    const cores: u32 = @max(sample.logical_cores, 1);
    const ceiling = load_per_core_ceiling * @as(f64, @floatFromInt(cores));
    const load = sample.load_1m orelse return .{
        .id = "host_load_ceiling",
        .title = "Host load ceiling",
        .status = .ok,
        .summary = try std.fmt.allocPrint(a, "load average unavailable ({d} logical cores)", .{cores}),
    };
    const detail = try std.fmt.allocPrint(
        a,
        "load_1m={d:.2} ceiling={d:.2} (0.2 x {d} logical cores)",
        .{ load, ceiling, cores },
    );
    if (load <= ceiling) {
        return .{
            .id = "host_load_ceiling",
            .title = "Host load ceiling",
            .status = .ok,
            .summary = "host load within 0.2 * logical_cores ceiling",
            .detail = detail,
        };
    }
    return .{
        .id = "host_load_ceiling",
        .title = "Host load ceiling",
        .status = if (strict) .fail else .warn,
        .summary = "host load exceeds 0.2 * logical_cores ceiling",
        .detail = detail,
        .fix = "Quiesce background CPU work before capturing latency or throughput receipts.",
    };
}

/// Parses `/v1/models` JSON and resolves either the requested model id or the first advertised id.
pub fn parseModelsBody(
    a: Allocator,
    body: []const u8,
    wanted: ?[]const u8,
) !struct { row: CheckRow, model: ?[]const u8 } {
    const id = "models_endpoint";
    const title = "/v1/models probe";
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch
        return .{ .model = null, .row = failRow(id, title, "invalid JSON from /v1/models", null) };
    if (parsed.value != .object)
        return .{ .model = null, .row = failRow(id, title, "/v1/models root is not an object", null) };
    const data = parsed.value.object.get("data") orelse
        return .{ .model = null, .row = failRow(id, title, "/v1/models missing data array", null) };
    if (data != .array or data.array.items.len == 0)
        return .{ .model = null, .row = failRow(id, title, "/v1/models returned no models", null) };

    var first_id: ?[]const u8 = null;
    var found_wanted = false;
    for (data.array.items) |item| {
        if (item != .object) continue;
        const id_v = item.object.get("id") orelse continue;
        if (id_v != .string or id_v.string.len == 0) continue;
        if (first_id == null) first_id = id_v.string;
        if (wanted) |w| if (std.mem.eql(u8, id_v.string, w)) {
            found_wanted = true;
        };
    }
    if (wanted) |w| {
        if (!found_wanted) {
            const msg = try std.fmt.allocPrint(a, "requested model '{s}' not listed by /v1/models", .{w});
            return .{ .model = null, .row = failRow(id, title, msg, "Pass a model id advertised by /v1/models.") };
        }
        const ok_msg = try std.fmt.allocPrint(a, "model '{s}' active ({d} advertised)", .{ w, data.array.items.len });
        return .{ .model = try a.dupe(u8, w), .row = .{ .id = id, .title = title, .status = .ok, .summary = ok_msg } };
    }
    const sel = first_id orelse
        return .{ .model = null, .row = failRow(id, title, "/v1/models entries missing id", null) };
    const ok_msg = try std.fmt.allocPrint(a, "selected '{s}' ({d} advertised)", .{ sel, data.array.items.len });
    return .{ .model = try a.dupe(u8, sel), .row = .{ .id = id, .title = title, .status = .ok, .summary = ok_msg } };
}

/// Evaluates a `/v1/chat/completions` response for deterministic tool-call wire round-trip compliance.
pub fn evaluateToolWireBody(a: Allocator, body: []const u8) !struct { row: CheckRow, timing: ?TimingBreakdown } {
    const id = "tool_call_wire";
    const title = "Tool-call wire";
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch
        return .{ .timing = null, .row = failRow(id, title, "invalid JSON from tool-call probe", null) };
    if (parsed.value != .object)
        return .{ .timing = null, .row = failRow(id, title, "tool-call response root not object", null) };
    const root = parsed.value.object;
    const timing = extractTiming(root);
    const choices = root.get("choices") orelse
        return .{ .timing = timing, .row = failRow(id, title, "tool-call response missing choices", null) };
    if (choices != .array or choices.array.items.len == 0 or choices.array.items[0] != .object)
        return .{ .timing = timing, .row = failRow(id, title, "tool-call response empty choices", null) };
    const msg_v = choices.array.items[0].object.get("message") orelse
        return .{ .timing = timing, .row = failRow(id, title, "tool-call choice missing message", null) };
    if (msg_v != .object)
        return .{ .timing = timing, .row = failRow(id, title, "tool-call message is not an object", null) };

    const msg = msg_v.object;
    const content = if (msg.get("content")) |v| if (v == .string) v.string else "" else "";
    const reasoning = if (msg.get("reasoning_content")) |v| if (v == .string) v.string else "" else "";
    if (msg.get("tool_calls")) |tc_v| {
        if (tc_v == .array and tc_v.array.items.len > 0 and tc_v.array.items[0] == .object) {
            const tc0 = tc_v.array.items[0].object;
            const id_v = tc0.get("id");
            const type_v = tc0.get("type");
            const env_ok = id_v != null and id_v.? == .string and id_v.?.string.len > 0 and
                type_v != null and type_v.? == .string and std.mem.eql(u8, type_v.?.string, "function");
            if (!env_ok) {
                return .{
                    .timing = timing,
                    .row = failRow(
                        id,
                        title,
                        "tool_call envelope missing valid id or type='function'",
                        "Emit OpenAI-compatible tool_calls items with non-empty id and type='function'.",
                    ),
                };
            }
            const fn_v = tc0.get("function") orelse
                return .{ .timing = timing, .row = failRow(id, title, "tool_call missing function field", null) };
            if (fn_v == .object) {
                const name_v = fn_v.object.get("name");
                const args_v = fn_v.object.get("arguments");
                const name_ok = name_v != null and name_v.? == .string and
                    std.mem.eql(u8, name_v.?.string, "echo_checksum");
                const args_str = if (args_v != null and args_v.? == .string) args_v.?.string else "";
                const args_doc = std.json.parseFromSlice(std.json.Value, a, args_str, .{}) catch null;
                if (name_ok and args_doc != null and args_doc.?.value == .object) {
                    const ao = args_doc.?.value.object;
                    const tag_v = ao.get("tag");
                    const n_v = ao.get("n");
                    const tag_ok = tag_v != null and tag_v.? == .string and
                        std.mem.eql(u8, tag_v.?.string, "tf-probe");
                    const n_ok = n_v != null and n_v.? == .integer and n_v.?.integer == 7;
                    if (tag_ok and n_ok) {
                        return .{
                            .timing = timing,
                            .row = .{
                                .id = id,
                                .title = title,
                                .status = .ok,
                                .summary = "deterministic tool_call parsed cleanly (echo_checksum)",
                            },
                        };
                    }
                    return .{
                        .timing = timing,
                        .row = failRow(
                            id,
                            title,
                            "tool_call arguments missing or mismatched required fields (tag='tf-probe', n=7)",
                            "Verify tool argument decoding binds required schema fields with exact types.",
                        ),
                    };
                }
            }
            return .{
                .timing = timing,
                .row = failRow(
                    id,
                    title,
                    "tool_call name mismatch or invalid JSON arguments",
                    "Verify tool-call grammar and JSON argument serializer for the served model.",
                ),
            };
        }
    }
    if (findMarker(content, &unparsed_tool_markers) != null or findMarker(reasoning, &unparsed_tool_markers) != null) {
        return .{
            .timing = timing,
            .row = failRow(
                id,
                title,
                "unparsed tool markup leaked in content/reasoning_content instead of tool_calls",
                "Check the model family's tool-call parser wiring.",
            ),
        };
    }
    if (content.len == 0 and reasoning.len > 0) {
        return .{
            .timing = timing,
            .row = failRow(
                id,
                title,
                "answer_in_thinking: response trapped inside reasoning_content with no tool_calls",
                "Ensure thinking termination and tool extraction emit structured tool_calls.",
            ),
        };
    }
    return .{
        .timing = timing,
        .row = failRow(
            id,
            title,
            "server returned no tool_calls for forced tool_choice probe",
            "Verify tool_choice enforcement and grammar runtime availability.",
        ),
    };
}

fn extractAssistantText(a: Allocator, body: []const u8) !struct { content: []const u8, reasoning: []const u8 } {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    if (parsed.value != .object) return error.InvalidResponse;
    const choices = parsed.value.object.get("choices") orelse return error.InvalidResponse;
    if (choices != .array or choices.array.items.len == 0 or choices.array.items[0] != .object) {
        return error.InvalidResponse;
    }
    const msg = choices.array.items[0].object.get("message") orelse return error.InvalidResponse;
    if (msg != .object) return error.InvalidResponse;
    const content = if (msg.object.get("content")) |v| if (v == .string) v.string else "" else "";
    const reasoning = if (msg.object.get("reasoning_content")) |v| if (v == .string) v.string else "" else "";
    return .{ .content = content, .reasoning = reasoning };
}

/// Evaluates two deterministic replay replies for template token leaks and exact replay parity.
pub fn evaluateTemplateReplay(a: Allocator, body1: []const u8, body2: []const u8) !CheckRow {
    const id = "chat_template_replay";
    const title = "Chat template replay";
    const c1 = extractAssistantText(a, body1) catch
        return failRow(id, title, "invalid JSON on first template replay turn", null);
    const c2 = extractAssistantText(a, body2) catch
        return failRow(id, title, "invalid JSON on second template replay turn", null);
    if (c1.content.len == 0 and c1.reasoning.len > 0) {
        return failRow(
            id,
            title,
            "answer_in_thinking: assistant content empty while reasoning_content non-empty",
            "Verify chat template thinking tags close before assistant final content.",
        );
    }
    if (c1.content.len == 0 or c2.content.len == 0) {
        return failRow(id, title, "empty assistant content during multi-turn template replay", null);
    }
    if (findMarker(c1.content, &template_leak_markers)) |mk| {
        const msg = try std.fmt.allocPrint(a, "raw chat-template token leaked in content: {s}", .{mk});
        return failRow(id, title, msg, "Check stop-token stripping and chat-template special token filtering.");
    }
    if (!std.mem.eql(u8, c1.content, c2.content)) {
        return failRow(
            id,
            title,
            "greedy multi-turn template replay diverged across identical passes",
            "Verify deterministic greedy sampling and stateless template rendering.",
        );
    }
    return .{
        .id = id,
        .title = title,
        .status = .ok,
        .summary = "multi-turn template replay deterministic with zero leaked control tokens",
    };
}
