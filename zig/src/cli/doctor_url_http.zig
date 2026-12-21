//! Bounded HTTP and streaming SSE transport helpers for `tensorfold doctor --url`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const user_agent = "TensorFold-doctor/1";
pub const max_response_bytes: usize = 4 << 20;
pub const default_timeout_s: u32 = 30;
pub const max_timeout_s: u32 = 600;

pub const HttpError = error{
    InvalidUrl,
    InvalidApiKey,
    ConnectFailed,
    ResponseTooLarge,
    Timeout,
    DeadlineUnavailable,
    OutOfMemory,
};

pub const HttpResponse = struct {
    status_code: u16,
    body: []u8,
    elapsed_ms: f64,
};

pub const SseTrace = struct {
    status_code: u16,
    token_events: u32 = 0,
    distinct_batches: u32 = 0,
    max_events_per_batch: u32 = 0,
    ttfb_ms: f64 = 0.0,
    stream_span_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
    saw_done: bool = false,
};

/// Validates an HTTP or HTTPS base URL without embedded credentials, query, fragment, or control bytes.
pub fn isValidHttpUrl(text: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, text, "/");
    const uri = std.Uri.parse(trimmed) catch return false;
    const is_http = std.ascii.eqlIgnoreCase(uri.scheme, "http") or std.ascii.eqlIgnoreCase(uri.scheme, "https");
    if (!is_http or uri.user != null or uri.password != null) return false;
    const host = (uri.host orelse return false).percent_encoded;
    if (host.len == 0 or uri.query != null or uri.fragment != null) return false;
    for (trimmed) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    return true;
}

/// Joins a validated base URL with an API suffix such as "/models" or "/chat/completions", adding "/v1" if needed.
pub fn buildApiUrl(a: Allocator, base_url: []const u8, suffix: []const u8) HttpError![]u8 {
    if (!isValidHttpUrl(base_url)) return error.InvalidUrl;
    const trimmed = std.mem.trimEnd(u8, base_url, "/");
    if (std.mem.endsWith(u8, trimmed, "/v1")) {
        return std.fmt.allocPrint(a, "{s}{s}", .{ trimmed, suffix });
    }
    return std.fmt.allocPrint(a, "{s}/v1{s}", .{ trimmed, suffix });
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn nsToMs(delta: i96) f64 {
    if (delta <= 0) return 0.0;
    return @as(f64, @floatFromInt(delta)) / 1_000_000.0;
}

fn formatAuth(api_key: ?[]const u8, buf: *[520]u8) HttpError!std.http.Client.Request.Headers.Value {
    const key = api_key orelse return .default;
    if (key.len == 0) return .default;
    for (key) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidApiKey;
    const bearer = std.fmt.bufPrint(buf, "Bearer {s}", .{key}) catch return error.InvalidApiKey;
    return .{ .override = bearer };
}

const PlainCall = struct {
    a: Allocator,
    io: std.Io,
    method: std.http.Method,
    uri: std.Uri,
    payload: ?[]const u8,
    auth: std.http.Client.Request.Headers.Value,
    done: std.atomic.Value(bool) = .init(false),
    out: HttpError!HttpResponse = error.ConnectFailed,

    fn run(self: *PlainCall) void {
        defer self.done.store(true, .release);
        self.out = self.exec();
    }

    fn exec(self: *PlainCall) HttpError!HttpResponse {
        const start_ns = nowNs(self.io);
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = self.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();

        var req = client.request(self.method, self.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .content_type = if (self.payload != null) .{ .override = "application/json" } else .default,
                .accept_encoding = .{ .override = "identity" },
                .user_agent = .{ .override = user_agent },
                .authorization = self.auth,
            },
        }) catch return error.ConnectFailed;
        defer req.deinit();

        if (self.payload) |body| {
            req.sendBodyComplete(@constCast(body)) catch return error.ConnectFailed;
        } else {
            req.sendBodiless() catch return error.ConnectFailed;
        }
        var resp = req.receiveHead(&.{}) catch return error.ConnectFailed;
        var transfer: [16 << 10]u8 = undefined;
        const reader = resp.reader(&transfer);
        const raw = reader.allocRemaining(self.a, .limited(max_response_bytes)) catch |e| switch (e) {
            error.StreamTooLong => return error.ResponseTooLarge,
            else => return error.ConnectFailed,
        };
        const end_ns = nowNs(self.io);
        return .{
            .status_code = @backingInt(resp.head.status),
            .body = raw,
            .elapsed_ms = nsToMs(end_ns - start_ns),
        };
    }
};

/// Executes a bounded HTTP GET or POST request and returns status, body, and wall latency in milliseconds.
pub fn requestJson(
    a: Allocator,
    io: std.Io,
    method: std.http.Method,
    url: []const u8,
    payload: ?[]const u8,
    api_key: ?[]const u8,
    timeout_s: u32,
) HttpError!HttpResponse {
    if (timeout_s == 0) return error.DeadlineUnavailable;
    const uri = std.Uri.parse(url) catch return error.InvalidUrl;
    var auth_buf: [520]u8 = undefined;
    const auth = try formatAuth(api_key, &auth_buf);

    var call: PlainCall = .{
        .a = a,
        .io = io,
        .method = method,
        .uri = uri,
        .payload = payload,
        .auth = auth,
    };
    const deadline = nowNs(io) + @as(i96, timeout_s) * std.time.ns_per_s;
    var fut = io.concurrent(PlainCall.run, .{&call}) catch return error.DeadlineUnavailable;
    while (!call.done.load(.acquire)) {
        if (nowNs(io) >= deadline) {
            fut.cancel(io);
            return error.Timeout;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch {
            fut.cancel(io);
            return error.Timeout;
        };
    }
    fut.await(io);
    return call.out;
}

fn sseLineHasDelta(a: Allocator, json_payload: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, json_payload, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const choices = parsed.value.object.get("choices") orelse return false;
    if (choices != .array or choices.array.items.len == 0) return false;
    const c0 = choices.array.items[0];
    if (c0 != .object) return false;
    const delta = c0.object.get("delta") orelse return false;
    if (delta != .object) return false;
    if (delta.object.get("content")) |v| if (v == .string and v.string.len > 0) return true;
    if (delta.object.get("reasoning_content")) |v| if (v == .string and v.string.len > 0) return true;
    return false;
}

const SseCall = struct {
    a: Allocator,
    io: std.Io,
    uri: std.Uri,
    payload: []const u8,
    auth: std.http.Client.Request.Headers.Value,
    done: std.atomic.Value(bool) = .init(false),
    out: HttpError!SseTrace = error.ConnectFailed,

    fn run(self: *SseCall) void {
        defer self.done.store(true, .release);
        self.out = self.exec();
    }

    fn exec(self: *SseCall) HttpError!SseTrace {
        const start_ns = nowNs(self.io);
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = self.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();

        var req = client.request(.POST, self.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .content_type = .{ .override = "application/json" },
                .accept_encoding = .{ .override = "identity" },
                .user_agent = .{ .override = user_agent },
                .authorization = self.auth,
            },
        }) catch return error.ConnectFailed;
        defer req.deinit();

        req.sendBodyComplete(@constCast(self.payload)) catch return error.ConnectFailed;
        var resp = req.receiveHead(&.{}) catch return error.ConnectFailed;
        const status_code: u16 = @backingInt(resp.head.status);
        if (resp.head.status.class() != .success) {
            return .{ .status_code = status_code, .total_ms = nsToMs(nowNs(self.io) - start_ns) };
        }

        var transfer: [16 << 10]u8 = undefined;
        const reader = resp.reader(&transfer);
        var trace: SseTrace = .{ .status_code = status_code };
        var first_tok_ns: ?i96 = null;
        var last_tok_ns: ?i96 = null;
        var batch_events: u32 = 0;
        var total_bytes: usize = 0;

        while (true) {
            const had_buffered = std.mem.indexOfScalar(u8, reader.buffered(), '\n') != null;
            const raw_line = reader.takeDelimiterInclusive('\n') catch |e| switch (e) {
                error.EndOfStream => break,
                else => return error.ConnectFailed,
            };
            total_bytes += raw_line.len;
            if (total_bytes > max_response_bytes) return error.ResponseTooLarge;
            const line = std.mem.trimEnd(u8, raw_line, "\r\n");
            if (!std.mem.startsWith(u8, line, "data:")) continue;
            const payload = std.mem.trim(u8, line["data:".len..], " \t");
            if (std.mem.eql(u8, payload, "[DONE]")) {
                trace.saw_done = true;
                break;
            }
            if (!sseLineHasDelta(self.a, payload)) continue;
            const ts = nowNs(self.io);
            if (first_tok_ns == null) first_tok_ns = ts;
            last_tok_ns = ts;
            trace.token_events += 1;
            if (!had_buffered or trace.distinct_batches == 0) {
                trace.distinct_batches += 1;
                batch_events = 1;
            } else {
                batch_events += 1;
            }
            if (batch_events > trace.max_events_per_batch) trace.max_events_per_batch = batch_events;
        }

        const end_ns = nowNs(self.io);
        if (first_tok_ns) |t0| {
            trace.ttfb_ms = nsToMs(t0 - start_ns);
            if (last_tok_ns) |t1| trace.stream_span_ms = nsToMs(t1 - t0);
        }
        trace.total_ms = nsToMs(end_ns - start_ns);
        return trace;
    }
};

/// Posts an SSE streaming completion request and records per-batch arrival timing to detect proxy/server buffering.
pub fn postSseTimed(
    a: Allocator,
    io: std.Io,
    url: []const u8,
    payload: []const u8,
    api_key: ?[]const u8,
    timeout_s: u32,
) HttpError!SseTrace {
    if (timeout_s == 0) return error.DeadlineUnavailable;
    const uri = std.Uri.parse(url) catch return error.InvalidUrl;
    var auth_buf: [520]u8 = undefined;
    const auth = try formatAuth(api_key, &auth_buf);

    var call: SseCall = .{ .a = a, .io = io, .uri = uri, .payload = payload, .auth = auth };
    const deadline = nowNs(io) + @as(i96, timeout_s) * std.time.ns_per_s;
    var fut = io.concurrent(SseCall.run, .{&call}) catch return error.DeadlineUnavailable;
    while (!call.done.load(.acquire)) {
        if (nowNs(io) >= deadline) {
            fut.cancel(io);
            return error.Timeout;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch {
            fut.cancel(io);
            return error.Timeout;
        };
    }
    fut.await(io);
    return call.out;
}
