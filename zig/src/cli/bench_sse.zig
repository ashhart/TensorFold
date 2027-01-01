//! Request serialization, SSE stream parsing, and `/health` + manifest JSON parsers for `tensorfold bench`.

const std = @import("std");
const types = @import("bench_types.zig");
const Allocator = std.mem.Allocator;

pub const CallError = error{
    InvalidUrl,
    InvalidApiKey,
    ConnectFailed,
    HttpRefused,
    UnsupportedCacheSalt,
    InvalidResponse,
    TokenShaMismatch,
    ResponseTooLarge,
    Timeout,
    DeadlineUnavailable,
    OutOfMemory,
};

pub const ChatRequest = struct {
    model: []const u8,
    messages: []const types.Message,
    max_tokens: u32,
    temperature: f64 = 0.0,
    draft: ?bool = null,
    cache_salt: ?[]const u8 = null,
    ignore_eos: bool = false,
    return_token_ids: bool = true,
    case_tag: []const u8 = "",
    lane_index: u32 = 0,
};

pub const StreamReply = struct {
    content: []const u8 = "",
    token_ids: []const u32 = &.{},
    token_sha256: [64]u8 = @splat('0'),
    content_sha256: [64]u8 = @splat('0'),
    token_evidence: types.TokenEvidence = .content_only,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    ttft_ms: f64 = 0,
    decode_span_ms: ?f64 = null,
    wall_ms: f64 = 0,
    gaps_ms: []const f64 = &.{},
    deliveries: u32 = 0,
    server_prefill_ms: ?f64 = null,
    server_decode_ms: ?f64 = null,
    server_decode_tps: ?f64 = null,
    server_ttft_ms: ?f64 = null,
    drafts_enabled: ?bool = null,
    spec_rounds: ?u64 = null,
    spec_drafted: ?u64 = null,
    spec_accepted: ?u64 = null,
    finish_reason: ?[]const u8 = null,
};

pub const ChatOutcome = struct {
    reply: ?StreamReply = null,
    err: ?CallError = null,
    detail: ?[]const u8 = null,
};

fn writeJsonString(w: *std.Io.Writer, text: []const u8) !void {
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

/// Serializes one deterministic streaming `/v1/chat/completions` JSON request body.
pub fn buildChatBody(a: Allocator, req: ChatRequest) Allocator.Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    w.writeAll("{\"model\":") catch return error.OutOfMemory;
    writeJsonString(w, req.model) catch return error.OutOfMemory;
    w.writeAll(",\"messages\":[") catch return error.OutOfMemory;
    for (req.messages, 0..) |m, idx| {
        if (idx > 0) w.writeByte(',') catch return error.OutOfMemory;
        w.writeAll("{\"role\":") catch return error.OutOfMemory;
        writeJsonString(w, m.role) catch return error.OutOfMemory;
        w.writeAll(",\"content\":") catch return error.OutOfMemory;
        writeJsonString(w, m.content) catch return error.OutOfMemory;
        w.writeByte('}') catch return error.OutOfMemory;
    }
    w.print(
        "],\"max_tokens\":{d},\"temperature\":{d},\"top_p\":1.0,\"stream\":true," ++
            "\"stream_options\":{{\"include_usage\":true}},\"return_token_ids\":{s},\"ignore_eos\":{s}",
        .{
            req.max_tokens,
            req.temperature,
            if (req.return_token_ids) "true" else "false",
            if (req.ignore_eos) "true" else "false",
        },
    ) catch return error.OutOfMemory;
    w.writeAll(",\"presence_penalty\":0,\"frequency_penalty\":0") catch return error.OutOfMemory;
    w.writeAll(",\"chat_template_kwargs\":{\"enable_thinking\":false}") catch return error.OutOfMemory;
    if (req.draft) |d| {
        w.print(",\"draft\":{s}", .{if (d) "true" else "false"}) catch return error.OutOfMemory;
    }
    if (req.cache_salt) |salt| {
        w.writeAll(",\"cache_salt\":") catch return error.OutOfMemory;
        writeJsonString(w, salt) catch return error.OutOfMemory;
    }
    w.writeByte('}') catch return error.OutOfMemory;
    return out.toOwnedSlice();
}

pub fn jsonU64(val: ?std.json.Value) ?u64 {
    const v = val orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else null,
        else => null,
    };
}

pub fn jsonF64(val: ?std.json.Value) ?f64 {
    const v = val orelse return null;
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |n| @floatFromInt(n),
        else => return null,
    };
    return if (std.math.isFinite(f) and f >= 0) f else null;
}

pub fn jsonStr(val: ?std.json.Value) ?[]const u8 {
    const v = val orelse return null;
    return if (v == .string and v.string.len > 0) v.string else null;
}

fn spanMs(start_ns: i96, end_ns: i96, floor_ns: i96) f64 {
    const diff: i96 = if (end_ns <= start_ns)
        floor_ns
    else
        std.math.sub(i96, end_ns, start_ns) catch std.math.maxInt(i64);
    const clamped = std.math.clamp(diff, floor_ns, std.math.maxInt(i64));
    return @as(f64, @floatFromInt(@as(i64, @intCast(clamped)))) / 1e6;
}

/// Incremental SSE event accumulator tracking TTFT, inter-token gaps, usage, and SHA-256 evidence.
pub const StreamAcc = struct {
    a: Allocator,
    content: std.ArrayList(u8) = .empty,
    token_ids: std.ArrayList(u32) = .empty,
    gaps_ms: std.ArrayList(f64) = .empty,
    saw_token_ids: bool = false,
    server_sha256: ?[]const u8 = null,
    server_sha_short: ?[]const u8 = null,
    prompt_tokens: u64 = 0,
    completion_tokens: u64 = 0,
    cached_tokens: u64 = 0,
    first_ns: ?i96 = null,
    last_ns: ?i96 = null,
    deliveries: u32 = 0,
    server_prefill_ms: ?f64 = null,
    server_decode_ms: ?f64 = null,
    server_decode_tps: ?f64 = null,
    server_ttft_ms: ?f64 = null,
    drafts_enabled: ?bool = null,
    spec_rounds: ?u64 = null,
    spec_drafted: ?u64 = null,
    spec_accepted: ?u64 = null,
    finish_reason: ?[]const u8 = null,

    pub fn ingestChunk(self: *StreamAcc, text: []const u8, arrived_ns: i96) CallError!void {
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, text, .{}) catch {
            return error.InvalidResponse;
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidResponse;
        const root = parsed.value.object;
        if (root.get("error")) |e| if (e != .null) return error.HttpRefused;

        if (root.get("usage")) |u| if (u == .object) {
            if (jsonU64(u.object.get("prompt_tokens"))) |n| self.prompt_tokens = n;
            if (jsonU64(u.object.get("completion_tokens"))) |n| self.completion_tokens = n;
            if (u.object.get("prompt_tokens_details")) |d| if (d == .object) {
                if (jsonU64(d.object.get("cached_tokens"))) |n| self.cached_tokens = n;
            };
        };

        const tf_val = root.get("tensorfold") orelse root.get("runtime");
        if (tf_val) |rv| if (rv == .object) {
            const ro = rv.object;
            if (ro.get("token_ids")) |ids_v| if (ids_v == .array) {
                self.saw_token_ids = true;
                self.token_ids.clearRetainingCapacity();
                for (ids_v.array.items) |item| {
                    if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u32)) {
                        return error.InvalidResponse;
                    }
                    try self.token_ids.append(self.a, @intCast(item.integer));
                }
            };
            if (jsonStr(ro.get("token_sha256"))) |s| {
                if (!types.isLowerHex64(s)) return error.InvalidResponse;
                self.server_sha256 = try self.a.dupe(u8, s);
            }
            if (jsonStr(ro.get("token_sha"))) |s| {
                if (s.len >= 12) self.server_sha_short = try self.a.dupe(u8, s);
            }
            if (jsonF64(ro.get("prefill_seconds") orelse ro.get("prefill_s"))) |s| {
                const ms = s * 1000.0;
                if (std.math.isFinite(ms)) self.server_prefill_ms = ms;
            }
            if (jsonF64(ro.get("decode_seconds") orelse ro.get("decode_s"))) |s| {
                const ms = s * 1000.0;
                if (std.math.isFinite(ms)) self.server_decode_ms = ms;
            }
            if (jsonF64(ro.get("tokens_per_second") orelse ro.get("decode_tps"))) |tps| {
                self.server_decode_tps = tps;
            }
            if (jsonF64(ro.get("time_to_first_token"))) |ttft_s| {
                const ms = ttft_s * 1000.0;
                if (std.math.isFinite(ms)) self.server_ttft_ms = ms;
            }
            if (ro.get("drafts")) |dv| if (dv == .bool) {
                self.drafts_enabled = dv.bool;
            };
            if (jsonU64(ro.get("cached_tokens") orelse ro.get("cached"))) |ct| {
                if (self.cached_tokens == 0) self.cached_tokens = ct;
            }
        };

        if (root.get("speculative")) |sv| if (sv == .object) {
            if (jsonU64(sv.object.get("rounds"))) |n| self.spec_rounds = n;
            if (jsonU64(sv.object.get("drafted"))) |n| self.spec_drafted = n;
            if (jsonU64(sv.object.get("accepted"))) |n| self.spec_accepted = n;
        };

        if (root.get("choices")) |cv| if (cv == .array and cv.array.items.len > 0) {
            const ch0 = cv.array.items[0];
            if (ch0 == .object) {
                var emitted = false;
                if (ch0.object.get("delta")) |dv| if (dv == .object) {
                    if (jsonStr(dv.object.get("content"))) |piece| {
                        try self.content.appendSlice(self.a, piece);
                        emitted = true;
                    }
                    if (jsonStr(dv.object.get("reasoning_content"))) |piece| {
                        try self.content.appendSlice(self.a, piece);
                        emitted = true;
                    }
                };
                if (ch0.object.get("message")) |mv| if (mv == .object) {
                    if (jsonStr(mv.object.get("content"))) |piece| {
                        try self.content.appendSlice(self.a, piece);
                        emitted = true;
                    }
                };
                if (jsonStr(ch0.object.get("text"))) |piece| {
                    try self.content.appendSlice(self.a, piece);
                    emitted = true;
                }
                if (emitted) {
                    if (self.first_ns == null) {
                        self.first_ns = arrived_ns;
                    } else if (self.last_ns) |prev| {
                        try self.gaps_ms.append(self.a, spanMs(prev, arrived_ns, 0));
                    }
                    self.last_ns = arrived_ns;
                    self.deliveries +|= 1;
                }
                if (jsonStr(ch0.object.get("finish_reason"))) |fr| {
                    self.finish_reason = try self.a.dupe(u8, fr);
                }
            }
        };
    }

    pub fn finalize(self: *StreamAcc, start_ns: i96, end_ns: i96) CallError!StreamReply {
        if (self.finish_reason == null or self.completion_tokens == 0) return error.InvalidResponse;
        if (self.saw_token_ids and self.token_ids.items.len != self.completion_tokens) return error.InvalidResponse;
        if (self.content.items.len == 0 and !self.saw_token_ids and self.server_sha256 == null)
            return error.InvalidResponse;
        const content_slice = try self.content.toOwnedSlice(self.a);
        const content_sha = types.sha256Hex(content_slice);
        const ids_slice = try self.token_ids.toOwnedSlice(self.a);
        var token_sha: [64]u8 = content_sha;
        var evidence: types.TokenEvidence = .content_only;
        if (self.saw_token_ids and ids_slice.len > 0) {
            token_sha = types.tokenIdsSha256Hex(ids_slice);
            if (self.server_sha256) |s64| {
                if (!std.mem.eql(u8, s64, &token_sha)) return error.TokenShaMismatch;
            }
            if (self.server_sha_short) |s12| {
                const n = @min(s12.len, token_sha.len);
                if (!std.mem.eql(u8, s12[0..n], token_sha[0..n])) return error.TokenShaMismatch;
            }
            evidence = .token_ids;
        } else if (self.server_sha256) |s64| {
            token_sha = s64[0..64].*;
            evidence = .canonical_hash;
        }
        const wall_ms = spanMs(start_ns, end_ns, 1);
        const ttft_ms: f64 = if (self.first_ns) |f|
            spanMs(start_ns, f, 1)
        else if (self.server_ttft_ms) |st|
            st
        else
            wall_ms;
        const decode_span_ms: ?f64 = if (self.deliveries >= 2 and self.first_ns != null and self.last_ns != null and self.last_ns.? > self.first_ns.?)
            spanMs(self.first_ns.?, self.last_ns.?, 0)
        else if (self.server_decode_ms) |sd|
            (if (std.math.isFinite(sd) and sd > 0) sd else null)
        else
            null;
        return .{
            .content = content_slice,
            .token_ids = ids_slice,
            .token_sha256 = token_sha,
            .content_sha256 = content_sha,
            .token_evidence = evidence,
            .prompt_tokens = self.prompt_tokens,
            .completion_tokens = self.completion_tokens,
            .cached_tokens = self.cached_tokens,
            .ttft_ms = ttft_ms,
            .decode_span_ms = decode_span_ms,
            .wall_ms = wall_ms,
            .gaps_ms = try self.gaps_ms.toOwnedSlice(self.a),
            .deliveries = self.deliveries,
            .server_prefill_ms = self.server_prefill_ms,
            .server_decode_ms = self.server_decode_ms,
            .server_decode_tps = self.server_decode_tps,
            .server_ttft_ms = self.server_ttft_ms,
            .drafts_enabled = self.drafts_enabled,
            .spec_rounds = self.spec_rounds,
            .spec_drafted = self.spec_drafted,
            .spec_accepted = self.spec_accepted,
            .finish_reason = self.finish_reason,
        };
    }
};

pub fn parseHealthJson(a: Allocator, body: []const u8, info: *types.TargetInfo) void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const root = parsed.value.object;
    if (jsonStr(root.get("status"))) |st| info.health_ok = std.mem.eql(u8, st, "ok");
    if (jsonStr(root.get("model"))) |m| info.model = a.dupe(u8, m) catch info.model;
    if (info.model.len == 0) {
        if (root.get("model_ids")) |ids| if (ids == .array and ids.array.items.len > 0) {
            if (jsonStr(ids.array.items[0])) |m| info.model = a.dupe(u8, m) catch info.model;
        };
    }
    if (jsonStr(root.get("version"))) |v| info.version = a.dupe(u8, v) catch info.version;
    if (jsonStr(root.get("backend"))) |b| info.backend = a.dupe(u8, b) catch info.backend;
    if (jsonStr(root.get("device"))) |d| info.device = a.dupe(u8, d) catch info.device;
    if (jsonU64(root.get("max_batch_size"))) |mb| {
        if (mb <= std.math.maxInt(u32)) info.max_batch_size = @intCast(mb);
    }
    if (root.get("memory")) |mv| if (mv == .object) {
        if (jsonU64(mv.object.get("peak"))) |p| info.peak_memory_bytes = p;
        if (jsonU64(mv.object.get("active"))) |ac| info.active_memory_bytes = ac;
        if (jsonU64(mv.object.get("limit"))) |lm| info.memory_limit_bytes = lm;
    };
}

pub fn parseModelsJson(a: Allocator, body: []const u8, info: *types.TargetInfo) void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const data = parsed.value.object.get("data") orelse return;
    if (data != .array or data.array.items.len == 0) return;
    const first = data.array.items[0];
    if (first != .object) return;
    if (jsonStr(first.object.get("id"))) |id| info.model = a.dupe(u8, id) catch info.model;
}

pub fn parseManifestJson(a: Allocator, body: []const u8, info: *types.TargetInfo) void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch return;
    defer parsed.deinit();
    if (parsed.value != .object) return;
    const root = parsed.value.object;
    if (root.get("runtime")) |rv| if (rv == .object) {
        if (std.mem.eql(u8, info.version, "unknown")) {
            if (jsonStr(rv.object.get("tensorfold_version"))) |v| info.version = a.dupe(u8, v) catch info.version;
        }
        if (std.mem.eql(u8, info.backend, "unknown")) {
            if (jsonStr(rv.object.get("backend"))) |b| info.backend = a.dupe(u8, b) catch info.backend;
        }
    };
    if (root.get("model")) |mv| if (mv == .object) {
        if (jsonStr(mv.object.get("revision"))) |r| info.revision = a.dupe(u8, r) catch null;
        if (jsonStr(mv.object.get("config_sha256"))) |c| info.config_sha256 = a.dupe(u8, c) catch null;
        if (jsonStr(mv.object.get("tokenizer_sha256"))) |t| info.tokenizer_sha256 = a.dupe(u8, t) catch null;
        if (jsonStr(mv.object.get("quantization"))) |q| info.quantization = a.dupe(u8, q) catch null;
    };
    if (root.get("hardware")) |hv| if (hv == .object) {
        if (jsonStr(hv.object.get("cpu_model"))) |c| info.cpu_model = a.dupe(u8, c) catch null;
        if (jsonU64(hv.object.get("system_memory_bytes"))) |m| info.system_memory_bytes = m;
        if (jsonU64(hv.object.get("gpu_count"))) |n| {
            if (n <= std.math.maxInt(u32)) info.gpu_count = @intCast(n);
        }
        if (hv.object.get("gpus")) |gv| if (gv == .array and gv.array.items.len > 0) {
            if (gv.array.items[0] == .object) {
                if (jsonStr(gv.array.items[0].object.get("name"))) |g| {
                    if (a.dupe(u8, g)) |copy| {
                        info.gpu_name = copy;
                        if (std.mem.eql(u8, info.device, "unknown")) info.device = copy;
                    } else |_| {}
                }
            }
        };
    };
}

test "bench_sse bounds timestamps, scaled floats, and manifest OOM without panicking" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var acc: StreamAcc = .{ .a = a };
    const chunk1 = "{\"runtime\":{\"prefill_seconds\":1e307,\"decode_seconds\":1e307,\"time_to_first_token\":1e307},\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}";
    const chunk2 = "{\"usage\":{\"completion_tokens\":1},\"choices\":[{\"delta\":{\"content\":\"!\"},\"finish_reason\":\"stop\"}]}";
    const far: i96 = @as(i96, std.math.maxInt(i64)) * 4;
    try acc.ingestChunk(chunk1, 0);
    try acc.ingestChunk(chunk2, far);
    try std.testing.expect(acc.server_prefill_ms == null);
    try std.testing.expect(acc.server_decode_ms == null);
    try std.testing.expect(acc.server_ttft_ms == null);
    const reply = try acc.finalize(-far, far);
    try std.testing.expect(std.math.isFinite(reply.wall_ms));
    try std.testing.expect(std.math.isFinite(reply.ttft_ms));
    try std.testing.expect(reply.decode_span_ms != null and std.math.isFinite(reply.decode_span_ms.?));
    for (0..16) |idx| {
        var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = idx });
        var info: types.TargetInfo = .{ .url = "http://127.0.0.1:8080" };
        parseManifestJson(fail.allocator(), "{\"hardware\":{\"gpus\":[{\"name\":\"GPU0\"}]}}", &info);
    }
}
