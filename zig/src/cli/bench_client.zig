//! Bounded HTTP transport and abstract Transport vtable for `tensorfold bench`.

const std = @import("std");
const types = @import("bench_types.zig");
const args_mod = @import("bench_args.zig");
pub const sse = @import("bench_sse.zig");
const Allocator = std.mem.Allocator;

pub const CallError = sse.CallError;
pub const ChatRequest = sse.ChatRequest;
pub const StreamReply = sse.StreamReply;
pub const ChatOutcome = sse.ChatOutcome;
pub const buildChatBody = sse.buildChatBody;

pub const user_agent = "TensorFold-bench/1";
pub const max_health_bytes: usize = 256 << 10;
pub const max_stream_bytes: usize = 8 << 20;
pub const max_error_bytes: usize = 4 << 10;

/// Abstract transport vtable implemented by HttpTransport and in-process host tests.
pub const Transport = struct {
    ctx: *anyopaque,
    probe_fn: *const fn (*anyopaque, Allocator) types.TargetInfo,
    chat_fn: *const fn (*anyopaque, Allocator, ChatRequest) ChatOutcome,

    pub fn probe(self: Transport, a: Allocator) types.TargetInfo {
        return self.probe_fn(self.ctx, a);
    }

    pub fn chat(self: Transport, a: Allocator, req: ChatRequest) ChatOutcome {
        return self.chat_fn(self.ctx, a, req);
    }
};

fn buildEndpoint(a: Allocator, base_url: []const u8, suffix: []const u8) CallError![]u8 {
    const trimmed = std.mem.trimEnd(u8, base_url, "/");
    if (!args_mod.isValidHttpUrl(trimmed)) return error.InvalidUrl;
    if (std.mem.endsWith(u8, trimmed, "/v1") and std.mem.startsWith(u8, suffix, "/v1/")) {
        return std.fmt.allocPrint(a, "{s}{s}", .{ trimmed, suffix[3..] }) catch return error.OutOfMemory;
    }
    return std.fmt.allocPrint(a, "{s}{s}", .{ trimmed, suffix }) catch return error.OutOfMemory;
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn buildAuthHeader(buf: *[520]u8, api_key: ?[]const u8) CallError!std.http.Client.Request.Headers.Value {
    const key = api_key orelse return .default;
    if (key.len == 0) return .default;
    for (key) |ch| if (ch < 0x20 or ch == 0x7f) return error.InvalidApiKey;
    const bearer = std.fmt.bufPrint(buf, "Bearer {s}", .{key}) catch return error.InvalidApiKey;
    return .{ .override = bearer };
}

pub fn formatHttpErrorDetail(a: Allocator, status: u16, body: []const u8, secrets: []const []const u8) []const u8 {
    var raw_msg: []const u8 = "";
    const parsed = std.json.parseFromSlice(std.json.Value, a, body, .{}) catch null;
    defer if (parsed) |value| value.deinit();
    if (parsed) |value| {
        if (value.value == .object) {
            if (value.value.object.get("error")) |ev| {
                if (ev == .object) {
                    if (sse.jsonStr(ev.object.get("message"))) |m| raw_msg = m;
                } else if (ev == .string) raw_msg = ev.string;
            } else if (sse.jsonStr(value.value.object.get("message"))) |m| raw_msg = m;
        }
    } else {
        const trimmed = std.mem.trim(u8, body, " \t\r\n");
        if (trimmed.len > 0 and trimmed[0] != '<') raw_msg = trimmed;
    }
    const clean = @import("bench_redact.zig").text(a, raw_msg, secrets) catch return "HTTP error";
    defer a.free(clean);
    if (clean.len > 0)
        return std.fmt.allocPrint(a, "HTTP {d}: {s}", .{ status, clean[0..@min(clean.len, 180)] }) catch "HTTP error";
    return std.fmt.allocPrint(a, "HTTP {d}", .{status}) catch "HTTP error";
}

const GetExchange = struct {
    a: Allocator,
    io: std.Io,
    uri: std.Uri,
    auth: std.http.Client.Request.Headers.Value,
    done: std.atomic.Value(bool) = .init(false),
    body: ?[]u8 = null,

    fn run(self: *GetExchange) void {
        defer self.done.store(true, .release);
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = self.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();
        var req = client.request(.GET, self.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .accept_encoding = .{ .override = "identity" },
                .user_agent = .{ .override = user_agent },
                .authorization = self.auth,
            },
        }) catch return;
        defer req.deinit();
        req.sendBodiless() catch return;
        var resp = req.receiveHead(&.{}) catch return;
        if (resp.head.status.class() != .success) return;
        var transfer: [16 << 10]u8 = undefined;
        const reader = resp.reader(&transfer);
        self.body = reader.allocRemaining(self.a, .limited(max_health_bytes)) catch null;
    }
};

fn fetchBoundedGet(
    a: Allocator,
    io: std.Io,
    url: []const u8,
    auth: std.http.Client.Request.Headers.Value,
    timeout_s: u32,
) ?[]u8 {
    const uri = std.Uri.parse(url) catch return null;
    var x: GetExchange = .{ .a = a, .io = io, .uri = uri, .auth = auth };
    const deadline = nowNs(io) + @as(i96, @min(timeout_s, 15)) * std.time.ns_per_s;
    var fut = io.concurrent(GetExchange.run, .{&x}) catch return null;
    while (!x.done.load(.acquire)) {
        if (nowNs(io) >= deadline) {
            fut.cancel(io);
            return null;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch {
            fut.cancel(io);
            return null;
        };
    }
    fut.await(io);
    return x.body;
}

const ChatExchange = struct {
    a: Allocator,
    io: std.Io,
    uri: std.Uri,
    payload: []const u8,
    auth: std.http.Client.Request.Headers.Value,
    secrets: []const []const u8,
    done: std.atomic.Value(bool) = .init(false),
    outcome: ChatOutcome = .{ .err = error.ConnectFailed },

    fn run(self: *ChatExchange) void {
        defer self.done.store(true, .release);
        self.outcome = self.execute();
    }

    fn execute(self: *ChatExchange) ChatOutcome {
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = self.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();

        const start_ns = nowNs(self.io);
        var http_req = client.request(.POST, self.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .content_type = .{ .override = "application/json" },
                .accept_encoding = .{ .override = "identity" },
                .user_agent = .{ .override = user_agent },
                .authorization = self.auth,
            },
        }) catch return .{ .err = error.ConnectFailed, .detail = "connect failed" };
        defer http_req.deinit();

        http_req.sendBodyComplete(@constCast(self.payload)) catch {
            return .{ .err = error.ConnectFailed, .detail = "request send failed" };
        };
        var resp = http_req.receiveHead(&.{}) catch {
            return .{ .err = error.ConnectFailed, .detail = "failed to read response headers" };
        };

        var transfer: [16 << 10]u8 = undefined;
        const reader = resp.reader(&transfer);
        if (resp.head.status.class() != .success) {
            const err_body = reader.allocRemaining(self.a, .limited(max_error_bytes)) catch "";
            const status_code: u16 = @backingInt(resp.head.status);
            if (status_code == 400 and std.mem.indexOf(u8, err_body, "cache_salt") != null) {
                return .{ .err = error.UnsupportedCacheSalt, .detail = "cache_salt unsupported" };
            }
            return .{
                .err = error.HttpRefused,
                .detail = formatHttpErrorDetail(self.a, status_code, err_body, self.secrets),
            };
        }

        var acc: sse.StreamAcc = .{ .a = self.a };
        var total_bytes: usize = 0;
        var event_buf: std.ArrayList(u8) = .empty;
        var raw_json_mode = false;
        var stream_done = false;
        var raw_json: std.ArrayList(u8) = .empty;

        while (true) {
            var eof = false;
            const line = reader.takeDelimiterInclusive('\n') catch |err| switch (err) {
                error.EndOfStream => blk: {
                    eof = true;
                    const rest = reader.buffered();
                    reader.toss(rest.len);
                    break :blk rest;
                },
                error.StreamTooLong => return .{ .err = error.ResponseTooLarge, .detail = "response line too long" },
                else => return .{ .err = error.ConnectFailed, .detail = "stream read failed" },
            };
            total_bytes += line.len;
            if (total_bytes > max_stream_bytes) {
                return .{ .err = error.ResponseTooLarge, .detail = "response exceeded 8 MiB limit" };
            }
            const trimmed = std.mem.trimEnd(u8, line, "\r\n");
            if (!raw_json_mode and total_bytes == line.len and trimmed.len > 0 and trimmed[0] == '{') {
                raw_json_mode = true;
            }
            if (raw_json_mode) {
                raw_json.appendSlice(self.a, line) catch return .{ .err = error.OutOfMemory };
                if (eof) break;
                continue;
            }
            if (trimmed.len == 0) {
                if (event_buf.items.len > 0) {
                    const data = std.mem.trim(u8, event_buf.items, " \t\r\n");
                    if (std.mem.eql(u8, data, "[DONE]")) {
                        stream_done = true;
                        break;
                    }
                    if (data.len > 0) {
                        acc.ingestChunk(data, nowNs(self.io)) catch |e| {
                            return .{ .err = e, .detail = @errorName(e) };
                        };
                    }
                    event_buf.clearRetainingCapacity();
                }
                if (eof) break;
                continue;
            }
            if (std.mem.startsWith(u8, trimmed, "data:")) {
                var val = trimmed[5..];
                if (val.len > 0 and val[0] == ' ') val = val[1..];
                if (event_buf.items.len > 0) {
                    event_buf.append(self.a, '\n') catch return .{ .err = error.OutOfMemory };
                }
                event_buf.appendSlice(self.a, val) catch return .{ .err = error.OutOfMemory };
            }
            if (eof) {
                if (event_buf.items.len > 0) {
                    const data = std.mem.trim(u8, event_buf.items, " \t\r\n");
                    if (std.mem.eql(u8, data, "[DONE]")) stream_done = true;
                    if (data.len > 0 and !stream_done) {
                        acc.ingestChunk(data, nowNs(self.io)) catch |e| {
                            return .{ .err = e, .detail = @errorName(e) };
                        };
                    }
                }
                break;
            }
        }

        if (raw_json_mode and raw_json.items.len > 0) {
            acc.ingestChunk(raw_json.items, nowNs(self.io)) catch |e| {
                return .{ .err = e, .detail = @errorName(e) };
            };
        }
        if (!raw_json_mode and !stream_done) return .{ .err = error.InvalidResponse, .detail = "incomplete SSE stream" };
        const reply = acc.finalize(start_ns, nowNs(self.io)) catch |e| {
            return .{ .err = e, .detail = @errorName(e) };
        };
        return .{ .reply = reply };
    }
};

/// Live HTTP transport talking to a running TensorFold OpenAI-compatible server.
pub const HttpTransport = struct {
    io: std.Io,
    base_url: []const u8,
    api_key: ?[]const u8 = null,
    timeout_s: u32 = args_mod.default_timeout_s,
    secrets: []const []const u8 = &.{},

    pub fn transport(self: *HttpTransport) Transport {
        return .{ .ctx = self, .probe_fn = probeImpl, .chat_fn = chatImpl };
    }

    fn probeImpl(ctx: *anyopaque, a: Allocator) types.TargetInfo {
        const self: *HttpTransport = @ptrCast(@alignCast(ctx));
        var info: types.TargetInfo = .{ .url = self.base_url };
        var auth_buf: [520]u8 = undefined;
        const auth = buildAuthHeader(&auth_buf, self.api_key) catch return info;
        if (buildEndpoint(a, self.base_url, "/health")) |h_url| {
            if (fetchBoundedGet(a, self.io, h_url, auth, self.timeout_s)) |body| {
                sse.parseHealthJson(a, body, &info);
            }
        } else |_| {}
        if (info.model.len == 0) {
            if (buildEndpoint(a, self.base_url, "/v1/models")) |m_url| {
                if (fetchBoundedGet(a, self.io, m_url, auth, self.timeout_s)) |body| {
                    sse.parseModelsJson(a, body, &info);
                }
            } else |_| {}
        }
        if (buildEndpoint(a, self.base_url, "/v1/benchmark/manifest")) |mf_url| {
            if (fetchBoundedGet(a, self.io, mf_url, auth, self.timeout_s)) |body| {
                sse.parseManifestJson(a, body, &info);
            }
        } else |_| {}
        return info;
    }

    fn chatImpl(ctx: *anyopaque, a: Allocator, req: ChatRequest) ChatOutcome {
        const self: *HttpTransport = @ptrCast(@alignCast(ctx));
        if (self.timeout_s == 0) return .{ .err = error.DeadlineUnavailable, .detail = "zero timeout" };
        const endpoint = buildEndpoint(a, self.base_url, "/v1/chat/completions") catch |e| {
            return .{ .err = e, .detail = @errorName(e) };
        };
        const uri = std.Uri.parse(endpoint) catch return .{ .err = error.InvalidUrl, .detail = "invalid url" };
        const payload = buildChatBody(a, req) catch return .{ .err = error.OutOfMemory };
        var auth_buf: [520]u8 = undefined;
        const auth = buildAuthHeader(&auth_buf, self.api_key) catch |e| {
            return .{ .err = e, .detail = @errorName(e) };
        };
        var x: ChatExchange = .{
            .a = a,
            .io = self.io,
            .uri = uri,
            .payload = payload,
            .auth = auth,
            .secrets = self.secrets,
        };
        const deadline = nowNs(self.io) + @as(i96, self.timeout_s) * std.time.ns_per_s;
        var fut = self.io.concurrent(ChatExchange.run, .{&x}) catch {
            return .{ .err = error.DeadlineUnavailable, .detail = "deadline unavailable" };
        };
        while (!x.done.load(.acquire)) {
            if (nowNs(self.io) >= deadline) {
                fut.cancel(self.io);
                return .{ .err = error.Timeout, .detail = "request timed out" };
            }
            self.io.sleep(.fromMilliseconds(10), .awake) catch {
                fut.cancel(self.io);
                return .{ .err = error.Timeout, .detail = "request timed out" };
            };
        }
        fut.await(self.io);
        return x.outcome;
    }
};

test "bench V2 HTTP diagnostics scrub complete secrets before the display boundary" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const secret = "fixture-key-crossing-display-boundary";
    const padding = try a.alloc(u8, 170);
    @memset(padding, 'x');
    const raw = try std.fmt.allocPrint(a, "{s}{s} suffix", .{ padding, secret });
    const json = try std.fmt.allocPrint(a, "{{\"error\":{{\"message\":\"{s}\"}}}}", .{raw});
    for ([_][]const u8{ raw, json }) |body| {
        const detail = formatHttpErrorDetail(a, 403, body, &.{secret});
        try std.testing.expect(std.mem.indexOf(u8, detail, "fixture-key") == null);
        try std.testing.expect(std.mem.indexOf(u8, detail, "[REDACTED]") != null);
    }
}
