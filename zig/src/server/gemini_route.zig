//! Gemini v1beta route matching, path validation, scope classification and error envelopes.
const std = @import("std");
const json = @import("json");
const admission = @import("request_admission.zig");
const request_gate = @import("request_gate.zig");
const wait = @import("wait_reason.zig");
const http_body = @import("http_body.zig");
const log = @import("log.zig");
const percentDecode = @import("tool_kinds.zig").percentDecode;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

pub const models_path = "/v1beta/models";
pub const model_prefix = "/v1beta/models/";

pub const Action = enum { generate_content, stream_generate_content };
pub const ParsedPost = struct { model: []const u8, action: Action };

pub const PostMatch = union(enum) {
    none,
    ok: ParsedPost,
    invalid: []const u8,
    unknown_action: []const u8,
};

pub const LookupMatch = union(enum) {
    none,
    ok: []const u8,
    invalid: []const u8,
};

pub const ScopeKind = enum { none, read_or_infer, infer };

pub const unauthenticated_body =
    "{\"error\": {\"code\": 401, \"message\": \"A valid API key is required\", \"status\": \"UNAUTHENTICATED\"}}";

const permission_denied_body =
    "{\"error\": {\"code\": 403, \"message\": \"This API key does not permit this operation\", \"status\": \"PERMISSION_DENIED\"}}";

fn stripRoutePath(raw: []const u8) []const u8 {
    const q = std.mem.indexOfScalar(u8, raw, '?') orelse raw.len;
    return std.mem.trimEnd(u8, raw[0..q], "/");
}

pub fn isGeminiPath(raw_path: []const u8) bool {
    const route = stripRoutePath(raw_path);
    return std.mem.eql(u8, route, models_path) or std.mem.startsWith(u8, route, model_prefix);
}

pub fn isModelsList(route: []const u8) bool {
    return std.mem.eql(u8, route, models_path);
}

pub fn isModelSubpath(route: []const u8) bool {
    return std.mem.startsWith(u8, route, model_prefix);
}

/// Validates a decoded model id: nonempty, bounded, no control chars, no dot or empty path segments.
pub fn validModelId(id: []const u8) bool {
    if (id.len == 0 or id.len > 512) return false;
    if (id[0] == '/' or id[id.len - 1] == '/') return false;
    var segs = std.mem.splitScalar(u8, id, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
        for (seg) |ch| {
            if (ch < 0x21 or ch == 0x7f or ch == '\\' or ch == ':') return false;
        }
    }
    return true;
}

/// Validates an encoded model id slice in place without allocating (for auth_scope).
fn validEncodedModel(raw: []const u8) bool {
    if (raw.len == 0 or raw.len > 1536) return false;
    var buf: [512]u8 = undefined;
    var n: usize = 0;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        if (n >= buf.len) return false;
        if (raw[i] != '%') {
            buf[n] = raw[i];
            n += 1;
            continue;
        }
        if (i + 2 >= raw.len) return false;
        const hi = std.fmt.charToDigit(raw[i + 1], 16) catch return false;
        const lo = std.fmt.charToDigit(raw[i + 2], 16) catch return false;
        buf[n] = hi * 16 + lo;
        n += 1;
        i += 2;
    }
    return validModelId(buf[0..n]);
}

/// Parses GET /v1beta/models/{model}; rejects colons, traversal, bad percent escapes and empty ids.
pub fn parseLookup(a: Allocator, route: []const u8) Allocator.Error!LookupMatch {
    if (!isModelSubpath(route)) return .none;
    const raw = route[model_prefix.len..];
    if (raw.len == 0) return .{ .invalid = "model name must be nonempty" };
    if (std.mem.indexOfScalar(u8, raw, ':') != null) return .{ .invalid = "invalid Gemini model path for GET" };
    const decoded = (try percentDecode(a, raw)) orelse return .{ .invalid = "malformed percent encoding in model path" };
    if (!validModelId(decoded)) return .{ .invalid = "invalid model name in path" };
    return .{ .ok = decoded };
}

/// Parses POST /v1beta/models/{model}:generateContent and :streamGenerateContent.
pub fn parsePost(a: Allocator, route: []const u8) Allocator.Error!PostMatch {
    if (std.mem.eql(u8, route, models_path)) return .{ .invalid = "POST requires a model action (:generateContent or :streamGenerateContent)" };
    if (!isModelSubpath(route)) return .none;
    const rest = route[model_prefix.len..];
    const colon = std.mem.lastIndexOfScalar(u8, rest, ':') orelse
        return .{ .invalid = "Gemini POST path must end with :generateContent or :streamGenerateContent" };
    const raw_model = rest[0..colon];
    const action_name = rest[colon + 1 ..];
    const decoded = (try percentDecode(a, raw_model)) orelse
        return .{ .invalid = "malformed percent encoding in model path" };
    if (!validModelId(decoded)) return .{ .invalid = "invalid model name in path" };
    if (std.mem.eql(u8, action_name, "generateContent")) return .{ .ok = .{ .model = decoded, .action = .generate_content } };
    if (std.mem.eql(u8, action_name, "streamGenerateContent")) return .{ .ok = .{ .model = decoded, .action = .stream_generate_content } };
    return .{ .unknown_action = "unsupported Gemini model method" };
}

/// Scope classification used by auth_scope.allows: exact routes only, never suffix matches.
pub fn scopeKind(method: []const u8, route: []const u8) ScopeKind {
    if (std.mem.eql(u8, method, "GET")) {
        if (std.mem.eql(u8, route, models_path)) return .read_or_infer;
        if (!isModelSubpath(route)) return .none;
        const raw = route[model_prefix.len..];
        if (std.mem.indexOfScalar(u8, raw, ':') != null) return .none;
        return if (validEncodedModel(raw)) .read_or_infer else .none;
    }
    if (std.mem.eql(u8, method, "POST")) {
        if (!isModelSubpath(route)) return .none;
        const rest = route[model_prefix.len..];
        const colon = std.mem.lastIndexOfScalar(u8, rest, ':') orelse return .none;
        const action_name = rest[colon + 1 ..];
        if (!std.mem.eql(u8, action_name, "generateContent") and !std.mem.eql(u8, action_name, "streamGenerateContent"))
            return .none;
        return if (validEncodedModel(rest[0..colon])) .infer else .none;
    }
    return .none;
}

/// Canonical Google API status string for an HTTP status code.
pub fn statusText(code: u16) []const u8 {
    return switch (code) {
        400 => "INVALID_ARGUMENT",
        401 => "UNAUTHENTICATED",
        403 => "PERMISSION_DENIED",
        404 => "NOT_FOUND",
        429 => "RESOURCE_EXHAUSTED",
        501 => "UNIMPLEMENTED",
        503 => "UNAVAILABLE",
        else => "INTERNAL",
    };
}

/// Gemini error JSON envelope: {"error": {"code": N, "message": "...", "status": "..."}}.
pub fn errorValue(a: Allocator, code: u16, message: []const u8) Allocator.Error!Value {
    const inner = try json.newObject(a);
    try inner.put(a, "code", try json.intValue(a, code));
    try inner.put(a, "message", .{ .string = message });
    try inner.put(a, "status", .{ .string = statusText(code) });
    const o = try json.newObject(a);
    try o.put(a, "error", .{ .object = inner });
    return .{ .object = o };
}

pub fn sendError(conn: *Conn, a: Allocator, code: u16, message: []const u8) void {
    const payload = errorValue(a, code, message) catch return;
    const body = json.stringify(a, payload, .{}) catch return;
    conn.sendJson(code, body);
}

/// Sends a 403 scope denial in Gemini error format, closing the connection.
pub fn denyScope(conn: *Conn) void {
    conn.close = true;
    conn.startResponse(403, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{permission_denied_body.len}) catch unreachable) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(if (std.mem.eql(u8, conn.method, "HEAD")) "" else permission_denied_body) catch {};
}

/// Sends a request_gate refusal in Gemini error format with Retry-After where applicable.
pub fn refuse(conn: *Conn, a: Allocator, refusal: request_gate.Refusal, body_read: bool) void {
    if (!body_read and refusal != .overloaded) _ = http_body.read(conn, a, http_body.limit) catch {};
    switch (refusal) {
        .draining => sendRetryable(conn, a, 503, wait.restarting.message, 30),
        .switching => sendRetryable(conn, a, 503, wait.engine_switching.message, 30),
        .overloaded => |r| sendRetryable(conn, a, 429, admission.message(r.reason), r.retry_after_s),
        .model_kind => |body| {
            const msg = extractErrorMessage(a, body) orelse "model does not support text generation";
            sendError(conn, a, 400, msg);
        },
        .waiting => |w| {
            log.line("idle reload failed: {s}", .{w.problem});
            sendRetryable(conn, a, 503, w.wait.message, 30);
        },
    }
}

fn extractErrorMessage(a: Allocator, raw: []const u8) ?[]const u8 {
    const parsed = json.parse(a, raw) catch return null;
    if (parsed != .ok or parsed.ok != .object) return null;
    const err = parsed.ok.get("error") orelse return null;
    return if (err == .object) err.strField("message") else err.str();
}

fn sendRetryable(conn: *Conn, a: Allocator, code: u16, message: []const u8, retry_after_s: u32) void {
    const payload = errorValue(a, code, message) catch return;
    const body = json.stringify(a, payload, .{}) catch return;
    conn.close = true;
    conn.startResponse(code, null) catch return;
    conn.addHeader("Content-Type", "application/json") catch return;
    var retry: [16]u8 = undefined;
    conn.addHeader("Retry-After", std.fmt.bufPrint(&retry, "{d}", .{retry_after_s}) catch unreachable) catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch unreachable) catch return;
    conn.addHeader("Connection", "close") catch return;
    conn.finish(body) catch {};
}
