const std = @import("std");
const mtl = @import("metal4.zig");
const model_mod = @import("model.zig");
const tok_mod = @import("tokenizer.zig");
const spec_mod = @import("speculate.zig");
const draft_mod = @import("drafter.zig");
const cross_mod = @import("cross_draft.zig");
const samp_mod = @import("sampler.zig");
const batch_mod = @import("batch.zig");
const pcache_mod = @import("prefix_cache.zig");
const vision_mod = @import("vision.zig");
const qwen4 = @import("server_qwen4.zig");
const http_frame = @import("server_http_frame.zig");
const origin = @import("server_origin.zig");

const Model = model_mod.Model;
pub const Tokenizer = tok_mod.Tokenizer;
pub const nowMs = model_mod.nowMs;

// Minimal POSIX socket declarations (macOS arm64 ABI)
const SockAddrIn = extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = 2, // AF_INET
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8 = @splat(0),
};

extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, len: u32) c_int;
extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
extern "c" fn accept(fd: c_int, addr: ?*anyopaque, len: ?*u32) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn signal(sig: c_int, handler: usize) usize;

const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 0xffff;
const SO_REUSEADDR: c_int = 0x0004;
const SO_SNDTIMEO: c_int = 0x1005;
const SO_RCVTIMEO: c_int = 0x1006;
const SO_NOSIGPIPE: c_int = 0x1022;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 1;
const SIGPIPE: c_int = 13;
const SIG_IGN: usize = 1;

pub const DraftKind = enum { none, dflash2, cross_model };

pub const StopMatcher = struct {
    stops: [8][]const u8 = undefined,
    count: usize = 0,
    max_len: usize = 0,

    pub fn parse(obj: std.json.ObjectMap) StopMatcher {
        var sm = StopMatcher{};
        const sv = obj.get("stop") orelse return sm;
        switch (sv) {
            .string => |s| {
                if (s.len > 0) {
                    sm.stops[0] = s;
                    sm.count = 1;
                    sm.max_len = s.len;
                }
            },
            .array => |arr| {
                for (arr.items) |item| {
                    if (sm.count >= 8) break;
                    if (item == .string and item.string.len > 0) {
                        sm.stops[sm.count] = item.string;
                        sm.count += 1;
                        if (item.string.len > sm.max_len) sm.max_len = item.string.len;
                    }
                }
            },
            else => {},
        }
        return sm;
    }

    /// Return earliest index where any stop sequence occurs in `text`, or null.
    pub fn findEarliest(self: StopMatcher, text: []const u8) ?usize {
        var best: ?usize = null;
        const n = @min(self.count, self.stops.len);
        for (self.stops[0..n]) |st| {
            if (st.len == 0) continue;
            if (std.mem.indexOf(u8, text, st)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }

    /// Whether a stop sequence ends past `old_len`, given none occurs in `text[0..old_len]`; scans only that tail.
    pub fn endsAfter(self: StopMatcher, text: []const u8, old_len: usize) bool {
        const n = @min(self.count, self.stops.len);
        if (n == 0) return false;
        var span = self.max_len;
        if (span == 0) {
            for (self.stops[0..n]) |st| span = @max(span, st.len);
            if (span == 0) return false;
        }
        return self.findEarliest(text[@min(old_len, text.len) -| (span - 1)..]) != null;
    }
};

pub const ServerEngine = struct {
    a: std.mem.Allocator,
    /// Which Host and Origin a request may carry; `serveHost` sets it from the address it listens on.
    origin: origin.Policy = .{},
    /// Both are null when `qwen4` serves through the native Metal engine instead of an mlx_tf model.
    ctx: ?*mtl.Context,
    model: ?*Model,
    qwen4: ?qwen4.Backend = null,
    /// A chat request's `enable_thinking` when it names none; Qwen4 takes the native server's default.
    default_thinking: bool = false,
    tok: *Tokenizer,
    model_name: []const u8,
    draft_kind: DraftKind = .none,
    dflash_dec: ?*draft_mod.HybridDFlashDecoder = null,
    cross_dec: ?*cross_mod.CrossModelDecoder = null,
    copy_dec: spec_mod.AdaptiveSpecDecoder,
    prefix_cache: ?pcache_mod.HybridPrefixCache = null,
    fork_engine: ?batch_mod.ForkBatchEngine = null,
    vision: ?*vision_mod.VisionEncoder = null,
    max_streams: usize = 0,
    max_suffix: u32 = 2048,

    pub fn init(
        a: std.mem.Allocator,
        ctx: *mtl.Context,
        model: *Model,
        tok: *Tokenizer,
        model_name: []const u8,
        dflash_dec: ?*draft_mod.HybridDFlashDecoder,
        cross_dec: ?*cross_mod.CrossModelDecoder,
        vision: ?*vision_mod.VisionEncoder,
        max_streams: usize,
    ) !ServerEngine {
        return initWithPrefixCache(a, ctx, model, tok, model_name, dflash_dec, cross_dec, vision, max_streams, true);
    }

    pub fn initWithPrefixCache(
        a: std.mem.Allocator,
        ctx: *mtl.Context,
        model: *Model,
        tok: *Tokenizer,
        model_name: []const u8,
        dflash_dec: ?*draft_mod.HybridDFlashDecoder,
        cross_dec: ?*cross_mod.CrossModelDecoder,
        vision: ?*vision_mod.VisionEncoder,
        max_streams: usize,
        enable_prefix_cache: bool,
    ) !ServerEngine {
        var im_end_id: u32 = 0;
        if (tok.encode(a, tok.turnEndToken())) |ids| {
            defer a.free(ids);
            if (ids.len == 1) im_end_id = ids[0];
        } else |_| {}

        const cache_slots: usize = if (model.w.total_bytes > 8 * 1024 * 1024 * 1024) 4 else 8;
        const pcache: ?pcache_mod.HybridPrefixCache = if (!enable_prefix_cache or model.c.arch == .nemotron_h or model.c.arch == .ergo)
            null
        else
            (pcache_mod.HybridPrefixCache.init(a, model, cache_slots, im_end_id) catch null);

        return .{
            .a = a,
            .ctx = ctx,
            .model = model,
            .tok = tok,
            .model_name = model_name,
            .draft_kind = if (dflash_dec != null) .dflash2 else if (cross_dec != null) .cross_model else .none,
            .dflash_dec = dflash_dec,
            .cross_dec = cross_dec,
            .copy_dec = try spec_mod.AdaptiveSpecDecoder.init(a, 127),
            .prefix_cache = pcache,
            .vision = vision,
            .max_streams = max_streams,
        };
    }

    /// `tok` decodes replies; `backend` encodes prompts and generates, so no mlx_tf model or context is opened.
    pub fn initQwen4(a: std.mem.Allocator, backend: qwen4.Backend, tok: *Tokenizer, model_name: []const u8, thinking: bool) !ServerEngine {
        return .{ .a = a, .ctx = null, .model = null, .qwen4 = backend, .default_thinking = thinking, .tok = tok, .model_name = model_name, .copy_dec = try spec_mod.AdaptiveSpecDecoder.init(a, 127), .max_streams = 1 };
    }

    fn arch(self: *const ServerEngine) []const u8 {
        return if (self.qwen4 != null) "qwen4_moe" else @tagName(self.model.?.c.arch);
    }

    pub fn maxContext(self: *const ServerEngine) u32 {
        return if (self.qwen4) |q| q.context else self.model.?.max_context;
    }

    fn deviceName(self: *const ServerEngine) []const u8 {
        return if (self.qwen4) |q| q.device else self.ctx.?.deviceName();
    }

    fn tensorOps(self: *const ServerEngine) bool {
        return if (self.ctx) |c| c.has_tensor_ops else false;
    }

    pub fn deinit(self: *ServerEngine) void {
        if (self.prefix_cache) |*pc| pc.deinit();
        if (self.fork_engine) |*fe| fe.deinit();
        self.copy_dec.deinit();
    }

    pub fn ensureForkEngine(self: *ServerEngine, n: usize) !*batch_mod.ForkBatchEngine {
        if (self.fork_engine == null) {
            self.fork_engine = try batch_mod.ForkBatchEngine.init(self.a, self.model.?, n, self.max_suffix);
        }
        try self.fork_engine.?.ensureCapacity(n);
        return &self.fork_engine.?;
    }

    pub fn serve(self: *ServerEngine, port: u16) !void {
        return self.serveHost("127.0.0.1", port);
    }

    pub fn serveHost(self: *ServerEngine, host: []const u8, port: u16) !void {
        const ipv4 = try listenIpv4(host);
        _ = signal(SIGPIPE, SIG_IGN);

        const srv_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) return error.SocketFailed;
        defer _ = close(srv_fd);

        const one: c_int = 1;
        _ = setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, @sizeOf(c_int));

        const addr = SockAddrIn{
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = std.mem.nativeToBig(u32, ipv4),
        };
        if (bind(srv_fd, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
        const cors_setting: []const u8 = if (std.c.getenv("MLX_TF_CORS_ORIGIN")) |text| std.mem.span(text) else "";
        self.origin = .{ .loopback = (ipv4 >> 24) == 127, .allowed = origin.allow(cors_setting) };
        if (cors_setting.len != 0 and self.origin.allowed.len == 0)
            std.debug.print("MLX_TF_CORS_ORIGIN is not an origin such as http://localhost:3000; no other origin is allowed\n", .{});
        if (listen(srv_fd, 64) < 0) return error.ListenFailed;

        std.debug.print("TensorFold mlx_tf HTTP server listening on http://{s}:{d} (model={s}, arch={s}, chat={s}, vision={}, draft={s}, m5_tensor_ops={}, max_context={d}, max_streams={d})\n", .{
            host, port, self.model_name, self.arch(), @tagName(self.tok.chat_style), self.vision != null, @tagName(self.draft_kind), self.tensorOps(), self.maxContext(), self.max_streams,
        });

        while (true) {
            const client_fd = accept(srv_fd, null, null);
            if (client_fd < 0) continue;
            _ = setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
            _ = setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
            const rcv_tv: std.c.timeval = .{ .sec = 5, .usec = 0 };
            const snd_tv: std.c.timeval = .{ .sec = 30, .usec = 0 };
            _ = setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, @sizeOf(std.c.timeval));
            _ = setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, @sizeOf(std.c.timeval));
            self.handleClient(client_fd) catch |err| {
                std.debug.print("HTTP request error: {}\n", .{err});
                if (err == error.OutOfMemory or err == error.BufferAllocFailed or err == error.StreamMemoryBudgetExceeded) {
                    sendError(client_fd, 503, "stream_memory_budget_exceeded", "stream memory/KV admission failed");
                } else if (err == error.StreamKvBudgetExceeded) {
                    sendError(client_fd, 400, "stream_kv_budget_exceeded", "stream delta exceeds suffix KV capacity");
                } else if (err == error.InvalidImage or err == error.ImageDecodeFailed or err == error.InvalidDataUri) {
                    sendError(client_fd, 400, "invalid_request_error", "invalid image input");
                } else sendError(client_fd, 500, "internal_error", "internal server error");
            };
            _ = close(client_fd);
        }
    }

    pub fn handleClient(self: *ServerEngine, fd: c_int) !void {
        var req_buf: std.ArrayList(u8) = .empty;
        defer req_buf.deinit(self.a);

        const FdReader = struct {
            fd: c_int,
            timed_out: bool = false,
            pub fn readSome(r: *@This(), dst: []u8) usize {
                const n = read(r.fd, dst.ptr, dst.len);
                if (n < 0) {
                    if (std.posix.errno(n) == .AGAIN) r.timed_out = true;
                    return 0;
                }
                return if (n == 0) 0 else @intCast(n);
            }
        };
        const Clock = struct {
            fn now(_: void) f64 {
                return nowMs();
            }
        };

        var reader: FdReader = .{ .fd = fd };
        const framed = (http_frame.readRequestWithDeadline(
            self.a,
            &reader,
            &req_buf,
            http_frame.max_request_bytes,
            http_frame.request_timeout_ms,
            {},
            Clock.now,
        ) catch |err| {
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.PayloadTooLarge => sendError(fd, 413, "payload_too_large", "request body exceeds 16 MiB limit"),
                error.RequestTooLarge => sendError(fd, 413, "payload_too_large", "request exceeds 16 MiB limit"),
                error.RequestTimeout => sendError(fd, 400, "request_timeout", "HTTP request timed out"),
                error.UnsupportedTransferEncoding => sendError(fd, 400, "invalid_request_error", "Transfer-Encoding is not supported"),
                else => sendError(fd, 400, "invalid_request_error", "malformed HTTP request head"),
            }
            return;
        }) orelse return;
        if (reader.timed_out) {
            sendError(fd, 400, "request_timeout", "HTTP request timed out");
            return;
        }

        const body = framed.body(req_buf.items);
        const method = framed.method(req_buf.items);
        const path = framed.path(req_buf.items);

        if (self.origin.refuses(req_buf.items[0..framed.header_end])) |why| {
            sendError(fd, 403, "forbidden", why.message());
            return;
        }

        if (std.mem.eql(u8, method, "OPTIONS")) {
            var options_head: [origin.head_max]u8 = undefined;
            _ = writeAll(fd, origin.preflight(&options_head));
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            const txt = try healthJson(self.a, .{
                .device = self.deviceName(),
                .arch = self.arch(),
                .chat_style = @tagName(self.tok.chat_style),
                .vision = self.vision != null,
                .tensor_ops = self.tensorOps(),
                .model = self.model_name,
                .drafter = @tagName(self.draft_kind),
                .max_context = self.maxContext(),
                .max_streams = self.max_streams,
            });
            defer self.a.free(txt);
            sendJson(fd, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            const txt = try modelsJson(self.a, self.model_name, self.arch(), self.vision != null, self.maxContext());
            defer self.a.free(txt);
            sendJson(fd, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/v1/completions"))) {
            const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
            try self.handleCompletion(fd, body, is_chat);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/stream-parallel")) {
            if (self.qwen4 != null) {
                sendError(fd, 400, "invalid_request_error", "Qwen4 on mlx_tf runs one request at a time");
                return;
            }
            if (self.model.?.c.arch == .nemotron_h or self.model.?.c.arch == .ergo) {
                sendError(fd, 400, "invalid_request_error", "stream-parallel is currently supported on hybrid GDN and dense architectures");
                return;
            }
            try self.handleStreamParallel(fd, body);
            return;
        }

        sendError(fd, 404, "not_found_error", "endpoint not found");
    }

    pub const handleCompletion = @import("server_completion.zig").handleCompletion;

    pub const handleStreamParallel = @import("server_stream.zig").handleStreamParallel;
};

/// The fields `GET /health` reports.
pub const Health = struct {
    device: []const u8,
    arch: []const u8,
    chat_style: []const u8,
    vision: bool,
    tensor_ops: bool,
    model: []const u8,
    drafter: []const u8,
    max_context: u32,
    max_streams: usize,
};

/// The model name comes from `--name`, the directory or the C caller, so it and the device are JSON-escaped.
pub fn healthJson(a: std.mem.Allocator, h: Health) ![]u8 {
    const device = try jsonEscapedAlloc(a, h.device);
    defer a.free(device);
    const model = try jsonEscapedAlloc(a, h.model);
    defer a.free(model);
    return std.fmt.allocPrint(a, "{{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.4.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"vision\":{},\"m5_tensor_ops\":{},\"model\":\"{s}\",\"drafter\":\"{s}\",\"max_context\":{d},\"max_streams\":{d}}}", .{
        device, h.arch, h.chat_style, h.vision, h.tensor_ops, model, h.drafter, h.max_context, h.max_streams,
    });
}

pub fn modelsJson(a: std.mem.Allocator, model_name: []const u8, arch_name: []const u8, vision: bool, max_context: u32) ![]u8 {
    const id = try jsonEscapedAlloc(a, model_name);
    defer a.free(id);
    return std.fmt.allocPrint(a, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"vision\":{},\"context_length\":{d}}}]}}", .{
        id, arch_name, vision, max_context,
    });
}

fn jsonEscapedAlloc(a: std.mem.Allocator, s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try appendJsonEscaped(a, &out, s);
    return out.toOwnedSlice(a);
}

fn listenIpv4(host: []const u8) error{InvalidHost}!u32 {
    return parseIpv4(host) orelse error.InvalidHost;
}

fn parseIpv4(host: []const u8) ?u32 {
    if (std.mem.eql(u8, host, "localhost")) return 0x7F000001;
    var parts = std.mem.splitScalar(u8, host, '.');
    var out: u32 = 0;
    var count: usize = 0;
    while (parts.next()) |p| {
        if (count >= 4 or p.len == 0 or p.len > 3) return null;
        for (p) |ch| if (!std.ascii.isDigit(ch)) return null;
        const v = std.fmt.parseInt(u8, p, 10) catch return null;
        out = (out << 8) | @as(u32, v);
        count += 1;
    }
    return if (count == 4) out else null;
}

pub fn writeAll(fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

pub fn sendError(fd: c_int, status: u16, err_type: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = http_frame.formatErrorJson(&buf, err_type, msg);
    sendJson(fd, status, body);
}

const writeAllFd = writeAll;

const FdWriter = struct {
    fd: c_int,

    pub fn writeAll(self: FdWriter, data: []const u8) bool {
        return writeAllFd(self.fd, data);
    }
};

pub fn sendJson(fd: c_int, status: u16, body: []const u8) void {
    http_frame.sendJsonWith(std.heap.c_allocator, FdWriter{ .fd = fd }, status, body);
}

pub fn appendJsonEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(a, "\\\""),
            '\\' => try out.appendSlice(a, "\\\\"),
            '\n' => try out.appendSlice(a, "\\n"),
            '\r' => try out.appendSlice(a, "\\r"),
            '\t' => try out.appendSlice(a, "\\t"),
            0x00...0x08, 0x0B, 0x0C, 0x0E...0x1F => {
                var esc: [6]u8 = undefined;
                const e = std.fmt.bufPrint(&esc, "\\u{x:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(a, e);
            },
            else => try out.append(a, ch),
        }
    }
}

pub fn getJsonUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return http_frame.jsonSafeUsize(v, fallback);
}

pub fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return http_frame.jsonSafeF32(v, fallback);
}

pub fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}

test "server: a listen host that is not dotted-decimal IPv4 or localhost refuses instead of binding" {
    for ([_][]const u8{ "::", "example.local", "1.2.3", "1.2.3.", "", "+127.0.0.1", "127.0.0.1_0", "127.0.0.0001", "127.0.0.256" }) |host| {
        try std.testing.expectEqual(@as(?u32, null), parseIpv4(host));
        try std.testing.expectError(error.InvalidHost, listenIpv4(host));
    }
    try std.testing.expectEqual(@as(u32, 0x7F000001), try listenIpv4("localhost"));
    try std.testing.expectEqual(@as(u32, 0x7F000001), try listenIpv4("127.0.0.1"));
}

test "server: /health and /v1/models stay valid JSON for a model name or device with quotes, backslashes or controls" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "team \"a\\b\"\n", "C:\\models\\q\x01", "Qwen3-8B" }) |name| {
        const device = "Apple \"M5\"";
        const health = try healthJson(a, .{ .device = device, .arch = "qwen35_hybrid", .chat_style = "chatml", .vision = true, .tensor_ops = false, .model = name, .drafter = "none", .max_context = 4096, .max_streams = 8 });
        defer a.free(health);
        const h = try std.json.parseFromSlice(std.json.Value, a, health, .{});
        defer h.deinit();
        try std.testing.expectEqualStrings(name, h.value.object.get("model").?.string);
        try std.testing.expectEqualStrings(device, h.value.object.get("device").?.string);
        try std.testing.expectEqual(@as(i64, 8), h.value.object.get("max_streams").?.integer);
        const models = try modelsJson(a, name, "qwen35_hybrid", false, 4096);
        defer a.free(models);
        const m = try std.json.parseFromSlice(std.json.Value, a, models, .{});
        defer m.deinit();
        const entry = m.value.object.get("data").?.array.items[0].object;
        try std.testing.expectEqualStrings(name, entry.get("id").?.string);
        try std.testing.expectEqual(@as(i64, 4096), entry.get("context_length").?.integer);
    }
    const plain = try modelsJson(a, "Qwen3-8B", "qwen2_dense", true, 32768);
    defer a.free(plain);
    try std.testing.expectEqualStrings("{\"object\":\"list\",\"data\":[{\"id\":\"Qwen3-8B\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"qwen2_dense\",\"vision\":true,\"context_length\":32768}]}", plain);
    const plain_health = try healthJson(a, .{ .device = "Apple M5", .arch = "qwen2_dense", .chat_style = "chatml", .vision = false, .tensor_ops = true, .model = "Qwen3-8B", .drafter = "dflash2", .max_context = 32768, .max_streams = 4 });
    defer a.free(plain_health);
    try std.testing.expectEqualStrings("{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.4.0\",\"device\":\"Apple M5\",\"arch\":\"qwen2_dense\",\"chat_style\":\"chatml\",\"vision\":false,\"m5_tensor_ops\":true,\"model\":\"Qwen3-8B\",\"drafter\":\"dflash2\",\"max_context\":32768,\"max_streams\":4}", plain_health);
}
