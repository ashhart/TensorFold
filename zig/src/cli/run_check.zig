//! Loopback host parsing and bounded check-and-stop HTTP verification for `tensorfold run`.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const Allocator = std.mem.Allocator;

/// Token budget for check-and-stop replies, matching `tensorfold start --check`.
pub const check_max_tokens: u32 = 256;

const check_prompt = "Reply with a short confirmation that the server is ready.";
const max_reply_bytes: usize = 256 << 10;

extern "kernel32" fn WaitForSingleObject(process: std.os.windows.HANDLE, milliseconds: u32) callconv(.winapi) u32;

const posix_wait = struct {
    extern "c" fn waitid(idtype: c_uint, id: c_uint, info: *sys.c.siginfo_t, options: c_int) c_int;
    const p_pid: c_uint = 1;
    const exited: c_int = if (builtin.os.tag == .linux) std.os.linux.W.EXITED else 0x4;
    const no_wait: c_int = if (builtin.os.tag == .linux) std.os.linux.W.NOWAIT else 0x20;
};

/// Returns the first non-blank key from a comma-separated key list, or null when empty.
pub fn firstKey(raw: []const u8) ?[]const u8 {
    var it = std.mem.splitScalar(u8, raw, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n\x0b\x0c");
        if (trimmed.len > 0) return trimmed;
    }
    return null;
}

/// Strips outer RFC 3986 brackets from an IPv6 literal.
pub fn unwrapBracketedHost(host: []const u8) []const u8 {
    if (host.len >= 3 and host[0] == '[' and host[host.len - 1] == ']') {
        const inner = host[1 .. host.len - 1];
        if (std.mem.indexOfAny(u8, inner, "[]") == null and std.mem.indexOfScalar(u8, inner, ':') != null) return inner;
    }
    return host;
}

/// Formats an HTTP `/v1` endpoint URL for the given host and port, bracketing bare IPv6 literals.
pub fn formatEndpointUrl(a: Allocator, host: []const u8, port: u16) ![]u8 {
    if (host.len > 0 and host[0] != '[' and std.mem.indexOfScalar(u8, host, ':') != null) {
        return std.fmt.allocPrint(a, "http://[{s}]:{d}/v1", .{ host, port });
    }
    return std.fmt.allocPrint(a, "http://{s}:{d}/v1", .{ host, port });
}

/// Formats an HTTP `/v1` endpoint preview for an ephemeral (`<auto>`) bound port.
pub fn formatAutoEndpointUrl(a: Allocator, host: []const u8) ![]u8 {
    if (host.len > 0 and host[0] != '[' and std.mem.indexOfScalar(u8, host, ':') != null) {
        return std.fmt.allocPrint(a, "http://[{s}]:<auto>/v1", .{host});
    }
    return std.fmt.allocPrint(a, "http://{s}:<auto>/v1", .{host});
}

/// Strict canonical loopback host check matching `zig/src/server/loopback_auth.zig`.
pub fn isLoopbackHost(host: []const u8) bool {
    if (host.len == 0 or host.len > 253) return false;
    for (host) |ch| {
        if (ch < 0x21 or ch >= 0x7f) return false;
        switch (ch) {
            '/', '?', '#', '@', '%', '*', ',', ';', '\\' => return false,
            else => {},
        }
    }
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    if (host[0] == '[') {
        if (host.len < 3 or host[host.len - 1] != ']') return false;
        const inner = host[1 .. host.len - 1];
        if (std.mem.indexOfAny(u8, inner, "[]") != null or std.mem.indexOfScalar(u8, inner, ':') == null) return false;
        return isLoopbackIp6Text(inner);
    }
    if (std.mem.indexOfAny(u8, host, "[]") != null) return false;
    if (std.mem.indexOfScalar(u8, host, ':') != null) return isLoopbackIp6Text(host);
    const v4 = parseIpv4(host) orelse return false;
    return v4[0] == 127;
}

fn parseIpv4(text: []const u8) ?[4]u8 {
    var out: [4]u8 = undefined;
    var it = std.mem.splitScalar(u8, text, '.');
    var idx: usize = 0;
    while (it.next()) |octet| : (idx += 1) {
        if (idx >= 4 or octet.len == 0 or octet.len > 3 or (octet.len > 1 and octet[0] == '0')) return null;
        var val: u16 = 0;
        for (octet) |ch| {
            if (!std.ascii.isDigit(ch)) return null;
            val = val * 10 + (ch - '0');
        }
        if (val > 255) return null;
        out[idx] = @intCast(val);
    }
    return if (idx == 4) out else null;
}

fn isLoopbackIp6Text(inner: []const u8) bool {
    for (inner) |ch| if (!(std.ascii.isHex(ch) or ch == ':' or ch == '.')) return false;
    if (std.mem.indexOfScalar(u8, inner, '.') != null) {
        const last_colon = std.mem.lastIndexOfScalar(u8, inner, ':') orelse return false;
        const v4 = parseIpv4(inner[last_colon + 1 ..]) orelse return false;
        if (v4[0] != 127) return false;
    }
    if (std.Io.net.IpAddress.parseIp6(inner, 0)) |addr| {
        const loopback_v6 = [16]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
        if (std.mem.eql(u8, &addr.ip6.bytes, &loopback_v6)) return true;
        const mapped = [12]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff };
        return std.mem.eql(u8, addr.ip6.bytes[0..12], &mapped) and addr.ip6.bytes[12] == 127;
    } else |_| {}
    const prefix = "::ffff:";
    if (inner.len <= prefix.len or !std.ascii.eqlIgnoreCase(inner[0..prefix.len], prefix)) return false;
    const rest = inner[prefix.len..];
    const colon = std.mem.indexOfScalar(u8, rest, ':') orelse return false;
    if (std.mem.lastIndexOfScalar(u8, rest, ':') != colon) return false;
    const hi = parseHex16(rest[0..colon]) orelse return false;
    _ = parseHex16(rest[colon + 1 ..]) orelse return false;
    return @as(u8, @truncate(hi >> 8)) == 127;
}

fn parseHex16(part: []const u8) ?u16 {
    if (part.len == 0 or part.len > 4) return null;
    var val: u16 = 0;
    for (part) |ch| val = (val << 4) | @as(u16, std.fmt.charToDigit(ch, 16) catch return null);
    return val;
}

/// Parses `[tensorfold] serving <served_name> at http://<host>:<port>/v1` emitted by `serve`.
pub fn parseServingPort(line: []const u8, served_name: []const u8, expected_host: []const u8) ?u16 {
    const marker = "[tensorfold] serving ";
    const tail = " at http://";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, line, pos, marker)) |at| : (pos = at + 1) {
        const after = line[at + marker.len ..];
        if (!std.mem.startsWith(u8, after, served_name)) continue;
        const after_name = after[served_name.len..];
        if (!std.mem.startsWith(u8, after_name, tail)) continue;
        const url_rest = after_name[tail.len..];
        const v1_idx = std.mem.indexOf(u8, url_rest, "/v1") orelse continue;
        if (v1_idx + 3 < url_rest.len and url_rest[v1_idx + 3] != ' ') continue;
        const authority = url_rest[0..v1_idx];
        const colon = std.mem.lastIndexOfScalar(u8, authority, ':') orelse continue;
        const announced_host = authority[0..colon];
        if (expected_host.len > 0 and !hostsMatch(announced_host, expected_host)) continue;
        const port_text = authority[colon + 1 ..];
        const port = std.fmt.parseInt(u16, port_text, 10) catch continue;
        if (port > 0) return port;
    }
    return null;
}

fn hostsMatch(announced: []const u8, expected: []const u8) bool {
    return std.ascii.eqlIgnoreCase(unwrapBracketedHost(announced), unwrapBracketedHost(expected));
}

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn deadlineAfterMs(io: std.Io, timeout_ms: u64) i96 {
    return nowNs(io) + @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
}

/// Non-blocking child exit check without reaping so `child.kill(io)` stays race-free.
pub fn childHasExited(child: *const std.process.Child) bool {
    const id = child.id orelse return true;
    if (comptime builtin.os.tag == .windows) return WaitForSingleObject(id, 0) == 0;
    var info: sys.c.siginfo_t = undefined;
    @memset(std.mem.asBytes(&info), 0);
    const rc = posix_wait.waitid(posix_wait.p_pid, @intCast(id), &info, posix_wait.exited | posix_wait.no_wait | sys.c.W.NOHANG);
    if (rc < 0) return sys.posix.errno(rc) == .CHILD;
    const got = if (builtin.os.tag == .linux) info.fields.common.first.piduid.pid else info.pid;
    return got == id;
}

fn probeConnectUrl(a: Allocator, host: []const u8, port: u16, path: []const u8) ![]u8 {
    const clean = unwrapBracketedHost(host);
    if (std.mem.eql(u8, clean, "0.0.0.0") or std.ascii.eqlIgnoreCase(clean, "localhost")) {
        return std.fmt.allocPrint(a, "http://127.0.0.1:{d}{s}", .{ port, path });
    }
    if (std.mem.eql(u8, clean, "::")) return std.fmt.allocPrint(a, "http://[::1]:{d}{s}", .{ port, path });
    if (std.mem.indexOfScalar(u8, clean, ':') != null) {
        return std.fmt.allocPrint(a, "http://[{s}]:{d}{s}", .{ clean, port, path });
    }
    return std.fmt.allocPrint(a, "http://{s}:{d}{s}", .{ clean, port, path });
}

const HttpError = error{ ConnectFailed, ResponseTooLarge, Timeout, DeadlineUnavailable, ChildExited };

const HttpReply = struct { status: std.http.Status, body: []u8 };

const Exchange = struct {
    io: std.Io,
    method: std.http.Method,
    uri: std.Uri,
    payload: ?[]const u8 = null,
    bearer_header: ?[]const u8 = null,
    done: std.atomic.Value(bool) = .init(false),
    result: HttpError!HttpReply = error.ConnectFailed,

    fn run(x: *Exchange) void {
        defer x.done.store(true, .release);
        x.result = x.send();
    }

    fn deinitReply(x: *Exchange) void {
        if (x.result) |r| {
            std.heap.smp_allocator.free(r.body);
            x.result = error.ConnectFailed;
        } else |_| {}
    }

    fn send(x: *Exchange) HttpError!HttpReply {
        var client: std.http.Client = .{ .allocator = std.heap.smp_allocator, .io = x.io };
        client.connection_pool.free_size = 0;
        defer client.deinit();
        var req = client.request(x.method, x.uri, .{
            .redirect_behavior = .unhandled,
            .headers = .{
                .content_type = if (x.payload != null) .{ .override = "application/json" } else .omit,
                .accept_encoding = .{ .override = "identity" },
                .authorization = if (x.bearer_header) |h| .{ .override = h } else .omit,
            },
        }) catch return error.ConnectFailed;
        defer req.deinit();
        if (x.payload) |body| {
            req.sendBodyComplete(@constCast(body)) catch return error.ConnectFailed;
        } else {
            req.sendBodiless() catch return error.ConnectFailed;
        }
        var resp = req.receiveHead(&.{}) catch return error.ConnectFailed;
        var transfer: [8 << 10]u8 = undefined;
        const body = resp.reader(&transfer).allocRemaining(std.heap.smp_allocator, .limited(max_reply_bytes)) catch |err| switch (err) {
            error.StreamTooLong => return error.ResponseTooLarge,
            else => return error.ConnectFailed,
        };
        return .{ .status = resp.head.status, .body = body };
    }
};

fn exchangeBounded(io: std.Io, x: *Exchange, deadline_ns: i96, child: ?*const std.process.Child) HttpError!HttpReply {
    if (nowNs(io) >= deadline_ns) return error.Timeout;
    var fut = io.concurrent(Exchange.run, .{x}) catch return error.DeadlineUnavailable;
    while (!x.done.load(.acquire)) {
        if (child) |c| if (childHasExited(c)) {
            fut.cancel(io);
            x.deinitReply();
            return error.ChildExited;
        };
        if (nowNs(io) >= deadline_ns) {
            fut.cancel(io);
            x.deinitReply();
            return error.Timeout;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch {
            fut.cancel(io);
            x.deinitReply();
            return error.Timeout;
        };
    }
    fut.await(io);
    return x.result;
}

/// Validates a `/v1/chat/completions` JSON body, requiring real non-empty assistant answer content.
pub fn validateCompletionReply(a: Allocator, json_body: []const u8) ?[]const u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, a, json_body, .{}) catch {
        return "check failed: /v1/chat/completions body is not valid JSON";
    };
    defer parsed.deinit();
    if (parsed.value != .object) return "check failed: /v1/chat/completions reply is not a JSON object";
    const choices = parsed.value.object.get("choices") orelse return "check failed: /v1/chat/completions reply lacks choices";
    if (choices != .array or choices.array.items.len == 0) return "check failed: /v1/chat/completions returned empty choices";
    const first = choices.array.items[0];
    if (first != .object) return "check failed: /v1/chat/completions choice is not an object";
    const msg = first.object.get("message") orelse return "check failed: /v1/chat/completions choice lacks message";
    if (msg != .object) return "check failed: /v1/chat/completions choice message is invalid";
    const content_val = msg.object.get("content");
    if (content_val) |cv| switch (cv) {
        .string => |s| if (std.mem.trim(u8, s, " \t\r\n").len > 0) return null,
        .null => {},
        else => return "check failed: /v1/chat/completions choice message content is invalid",
    };
    if (hasReasoningText(msg.object)) {
        return "check failed: model only produced reasoning within 256 tokens; no answer content";
    }
    return "check failed: /v1/chat/completions returned empty answer content";
}

fn hasReasoningText(msg: std.json.ObjectMap) bool {
    for ([_][]const u8{ "reasoning_content", "reasoning" }) |field| {
        if (msg.get(field)) |v| if (v == .string and std.mem.trim(u8, v.string, " \t\r\n").len > 0) return true;
    }
    return false;
}

/// Polls `/health` then proves one non-empty `/v1/chat/completions` answer under one monotonic deadline.
pub fn probeEndpoint(a: Allocator, io: std.Io, host: []const u8, port: u16, served_name: []const u8, bearer_key: ?[]const u8, timeout_ms: u64) !?[]const u8 {
    if (timeout_ms == 0) return "check failed: check timeout must be positive";
    return probeEndpointAtDeadline(a, io, host, port, served_name, bearer_key, deadlineAfterMs(io, timeout_ms), null);
}

fn probeEndpointAtDeadline(a: Allocator, io: std.Io, host: []const u8, port: u16, served_name: []const u8, bearer_key: ?[]const u8, deadline_ns: i96, child: ?*const std.process.Child) !?[]const u8 {
    const health_url = try probeConnectUrl(a, host, port, "/health");
    const health_uri = std.Uri.parse(health_url) catch return "check failed: invalid health endpoint URL";
    var healthy = false;
    while (nowNs(io) < deadline_ns) {
        if (child) |c| if (childHasExited(c)) return "check failed: server exited before completing check";
        var hx: Exchange = .{ .io = io, .method = .GET, .uri = health_uri };
        if (exchangeBounded(io, &hx, deadline_ns, child)) |reply| {
            defer std.heap.smp_allocator.free(reply.body);
            if (reply.status == .ok) {
                healthy = true;
                break;
            }
        } else |err| switch (err) {
            error.Timeout => return "check failed: timed out waiting for HTTP 200 on /health",
            error.DeadlineUnavailable => return "check failed: bounded timeout runtime unavailable",
            error.ChildExited => return "check failed: server exited before completing check",
            error.ConnectFailed, error.ResponseTooLarge => {},
        }
        if (nowNs(io) >= deadline_ns) break;
        io.sleep(.fromMilliseconds(25), .awake) catch break;
    }
    if (!healthy) return "check failed: timed out waiting for HTTP 200 on /health";

    const chat_url = try probeConnectUrl(a, host, port, "/v1/chat/completions");
    const chat_uri = std.Uri.parse(chat_url) catch return "check failed: invalid chat endpoint URL";
    var body_buf: std.Io.Writer.Allocating = .init(a);
    try std.json.Stringify.value(.{
        .model = served_name,
        .messages = [_]struct { role: []const u8, content: []const u8 }{.{ .role = "user", .content = check_prompt }},
        .max_tokens = check_max_tokens,
        .temperature = 0,
    }, .{}, &body_buf.writer);
    const bearer_hdr = if (bearer_key) |k| try std.fmt.allocPrint(a, "Bearer {s}", .{k}) else null;
    var cx: Exchange = .{
        .io = io,
        .method = .POST,
        .uri = chat_uri,
        .payload = body_buf.written(),
        .bearer_header = bearer_hdr,
    };
    const reply = exchangeBounded(io, &cx, deadline_ns, child) catch |err| switch (err) {
        error.Timeout => return "check failed: /v1/chat/completions timed out before completing",
        error.DeadlineUnavailable => return "check failed: bounded timeout runtime unavailable",
        error.ChildExited => return "check failed: server exited before completing check",
        error.ResponseTooLarge => return "check failed: /v1/chat/completions reply exceeded size limit",
        error.ConnectFailed => return "check failed: /v1/chat/completions request failed",
    };
    defer std.heap.smp_allocator.free(reply.body);
    if (reply.status != .ok) return "check failed: /v1/chat/completions returned a non-200 status";
    return validateCompletionReply(a, reply.body);
}

const PipeCapture = struct {
    io: std.Io,
    file: std.Io.File,
    served_name: []const u8,
    expected_host: []const u8,
    bearer_key: ?[]const u8,
    announced_port: std.atomic.Value(u16) = .init(0),
    eof: std.atomic.Value(bool) = .init(false),
    last_len: usize = 0,
    last_buf: [256]u8 = undefined,

    fn drain(self: *PipeCapture) void {
        defer self.eof.store(true, .release);
        var line_buf: [1024]u8 = undefined;
        var line_len: usize = 0;
        var chunk: [512]u8 = undefined;
        while (true) {
            const n = self.file.readStreaming(self.io, &.{&chunk}) catch break;
            if (n == 0) break;
            for (chunk[0..n]) |b| {
                if (b == '\n') {
                    self.handleLine(line_buf[0..line_len]);
                    line_len = 0;
                } else if (line_len < line_buf.len) {
                    line_buf[line_len] = b;
                    line_len += 1;
                }
            }
        }
        if (line_len > 0) self.handleLine(line_buf[0..line_len]);
    }

    fn handleLine(self: *PipeCapture, raw: []const u8) void {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) return;
        if (self.served_name.len > 0 and self.announced_port.load(.acquire) == 0) {
            if (parseServingPort(line, self.served_name, self.expected_host)) |p| {
                self.announced_port.store(p, .release);
            }
        }
        if (self.bearer_key) |k| if (k.len > 0 and std.mem.indexOf(u8, line, k) != null) return;
        const copy_len = @min(line.len, self.last_buf.len);
        @memcpy(self.last_buf[0..copy_len], line[0..copy_len]);
        self.last_len = copy_len;
    }

    fn lastLine(self: *const PipeCapture) []const u8 {
        return self.last_buf[0..self.last_len];
    }
};

/// Spawns `serve`, proves readiness from that child, checks health + reply, and stops the child.
pub fn runCheckChild(a: Allocator, io: std.Io, out: *std.Io.Writer, err_out: *std.Io.Writer, env: ?*const std.process.Environ.Map, argv: []const []const u8, host: []const u8, expected_port: u16, served_name: []const u8, bearer_key: ?[]const u8, timeout_ms: u64) !u8 {
    if (timeout_ms == 0) {
        try err_out.writeAll("tensorfold run: check failed: check timeout must be positive\n");
        return 1;
    }
    const deadline_ns = deadlineAfterMs(io, timeout_ms);
    var child = try std.process.spawn(io, .{ .argv = argv, .environ_map = env, .stdin = .ignore, .stdout = .pipe, .stderr = .pipe });
    var stdout_cap: PipeCapture = .{ .io = io, .file = child.stdout.?, .served_name = served_name, .expected_host = host, .bearer_key = bearer_key };
    var stderr_cap: PipeCapture = .{ .io = io, .file = child.stderr.?, .served_name = "", .expected_host = "", .bearer_key = bearer_key };
    var out_fut = io.concurrent(PipeCapture.drain, .{&stdout_cap}) catch {
        child.kill(io);
        try err_out.writeAll("tensorfold run: check failed: bounded timeout runtime unavailable\n");
        return 1;
    };
    var err_fut = io.concurrent(PipeCapture.drain, .{&stderr_cap}) catch {
        out_fut.cancel(io);
        child.kill(io);
        try err_out.writeAll("tensorfold run: check failed: bounded timeout runtime unavailable\n");
        return 1;
    };
    var cleaned = false;
    defer if (!cleaned) {
        out_fut.cancel(io);
        err_fut.cancel(io);
        child.kill(io);
    };

    var bound_port: u16 = 0;
    while (nowNs(io) < deadline_ns) {
        bound_port = stdout_cap.announced_port.load(.acquire);
        if (bound_port != 0) break;
        if (childHasExited(&child)) {
            const settle = @min(deadline_ns, nowNs(io) + 100 * std.time.ns_per_ms);
            while (!stderr_cap.eof.load(.acquire) and nowNs(io) < settle) io.sleep(.fromMilliseconds(5), .awake) catch break;
            out_fut.cancel(io);
            err_fut.cancel(io);
            child.kill(io);
            cleaned = true;
            const detail = if (stderr_cap.lastLine().len > 0) stderr_cap.lastLine() else stdout_cap.lastLine();
            if (detail.len > 0) {
                try err_out.print("tensorfold run: check failed: server exited before becoming ready ({s})\n", .{detail});
            } else {
                try err_out.writeAll("tensorfold run: check failed: server exited before becoming ready\n");
            }
            return 1;
        }
        io.sleep(.fromMilliseconds(10), .awake) catch break;
    }
    if (bound_port == 0) {
        try err_out.writeAll("tensorfold run: check failed: timed out waiting for spawned server to bind\n");
        return 1;
    }
    if (expected_port != 0 and bound_port != expected_port) {
        try err_out.print("tensorfold run: check failed: spawned server bound port {d}, expected {d}\n", .{ bound_port, expected_port });
        return 1;
    }
    if (try probeEndpointAtDeadline(a, io, host, bound_port, served_name, bearer_key, deadline_ns, &child)) |problem| {
        try err_out.print("tensorfold run: {s}\n", .{problem});
        return 1;
    }
    out_fut.cancel(io);
    err_fut.cancel(io);
    child.kill(io);
    cleaned = true;
    try out.print("Check passed: {s} answered /health and /v1/chat/completions; server stopped\n", .{try formatEndpointUrl(a, host, bound_port)});
    return 0;
}
