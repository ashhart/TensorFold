//! Native zero-dependency Zig OpenAI HTTP/SSE & `/v1/stream-parallel` server for TensorFold mlx_tf.
//!
//! Endpoints:
//!   GET  /health
//!   GET  /v1/models
//!   POST /v1/chat/completions  (streaming SSE + non-streaming JSON, stop sequences, penalties, stream_options)
//!   POST /v1/completions       (streaming SSE + non-streaming JSON, stop sequences, penalties, stream_options)
//!   POST /v1/stream-parallel   (zero-copy prefix-forked lockstep multi-stream wave, SSE + JSON)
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
        for (self.stops[0..self.count]) |st| {
            if (std.mem.indexOf(u8, text, st)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }
};

pub const ServerEngine = struct {
    a: std.mem.Allocator,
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
    max_streams: usize = 16,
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
        var im_end_id: u32 = 0;
        if (tok.encode(a, tok.turnEndToken())) |ids| {
            defer a.free(ids);
            if (ids.len == 1) im_end_id = ids[0];
        } else |_| {}

        const cache_slots: usize = if (model.w.total_bytes > 8 * 1024 * 1024 * 1024) 4 else 8;
        const pcache: ?pcache_mod.HybridPrefixCache = if (model.c.arch == .nemotron_h or model.c.arch == .ergo)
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
            .max_streams = @max(1, @min(max_streams, batch_mod.max_streams)),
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

    pub fn ensureForkEngine(self: *ServerEngine) !*batch_mod.ForkBatchEngine {
        if (self.fork_engine == null) {
            self.fork_engine = try batch_mod.ForkBatchEngine.init(self.a, self.model.?, self.max_streams, self.max_suffix);
        }
        return &self.fork_engine.?;
    }

    pub fn serve(self: *ServerEngine, port: u16) !void {
        return self.serveHost("127.0.0.1", port);
    }

    pub fn serveHost(self: *ServerEngine, host: []const u8, port: u16) !void {
        _ = signal(SIGPIPE, SIG_IGN);

        const srv_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (srv_fd < 0) return error.SocketFailed;
        defer _ = close(srv_fd);

        const one: c_int = 1;
        _ = setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &one, @sizeOf(c_int));

        const ipv4 = parseIpv4(host) orelse 0x7F000001;
        const addr = SockAddrIn{
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = std.mem.nativeToBig(u32, ipv4),
        };
        if (bind(srv_fd, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
        if (listen(srv_fd, 64) < 0) return error.ListenFailed;

        std.debug.print("TensorFold mlx_tf HTTP server listening on http://{s}:{d} (model={s}, arch={s}, chat={s}, vision={}, draft={s}, m5_tensor_ops={}, max_context={d}, max_streams={d})\n", .{
            host, port, self.model_name, self.arch(), @tagName(self.tok.chat_style), self.vision != null, @tagName(self.draft_kind), self.tensorOps(), self.maxContext(), self.max_streams,
        });

        while (true) {
            const client_fd = accept(srv_fd, null, null);
            if (client_fd < 0) continue;
            _ = setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
            _ = setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
            self.handleClient(client_fd) catch |err| {
                std.debug.print("HTTP request error: {}\n", .{err});
                sendError(client_fd, 500, "internal_error", "internal server error");
            };
            _ = close(client_fd);
        }
    }

    pub fn handleClient(self: *ServerEngine, fd: c_int) !void {
        var req_buf: std.ArrayList(u8) = .empty;
        defer req_buf.deinit(self.a);

        var chunk: [8192]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;

        while (true) {
            const n = read(fd, &chunk, chunk.len);
            if (n <= 0) break;
            try req_buf.appendSlice(self.a, chunk[0..@intCast(n)]);
            if (header_end == null) {
                if (std.mem.indexOf(u8, req_buf.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(req_buf.items[0..pos]);
                }
            }
            if (header_end) |he| {
                if (req_buf.items.len >= he + content_len) break;
            }
            if (req_buf.items.len > 16 * 1024 * 1024) return error.RequestTooLarge;
        }

        const he = header_end orelse return;
        const header_text = req_buf.items[0..he];
        const body = req_buf.items[he..@min(req_buf.items.len, he + content_len)];

        const line_end = std.mem.indexOf(u8, header_text, "\r\n") orelse return;
        const first_line = header_text[0..line_end];
        var parts = std.mem.splitScalar(u8, first_line, ' ');
        const method = parts.next() orelse return;
        const raw_path = parts.next() orelse return;
        const path = if (std.mem.indexOfScalar(u8, raw_path, '?')) |q| raw_path[0..q] else raw_path;

        if (std.mem.eql(u8, method, "OPTIONS")) {
            _ = writeAll(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
            const txt = try std.fmt.allocPrint(self.a, "{{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.4.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"vision\":{},\"m5_tensor_ops\":{},\"model\":\"{s}\",\"drafter\":\"{s}\",\"max_context\":{d},\"max_streams\":{d}}}", .{
                self.deviceName(), self.arch(), @tagName(self.tok.chat_style), self.vision != null, self.tensorOps(), self.model_name, @tagName(self.draft_kind), self.maxContext(), self.max_streams,
            });
            defer self.a.free(txt);
            sendJson(fd, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            const txt = try std.fmt.allocPrint(self.a, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"vision\":{},\"context_length\":{d}}}]}}", .{
                self.model_name, self.arch(), self.vision != null, self.maxContext(),
            });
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

fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

fn parseIpv4(host: []const u8) ?u32 {
    if (std.mem.eql(u8, host, "localhost")) return 0x7F000001;
    var parts = std.mem.splitScalar(u8, host, '.');
    var out: u32 = 0;
    var count: usize = 0;
    while (parts.next()) |p| {
        if (count >= 4) return null;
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
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\"}}}}", .{ msg, err_type }) catch
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
    sendJson(fd, status, body);
}

pub fn sendJson(fd: c_int, status: u16, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const status_txt = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        else => "Internal Server Error",
    };
    const hdr = std.fmt.bufPrint(&hdr_buf, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", .{
        status, status_txt, body.len,
    }) catch return;
    _ = writeAll(fd, hdr);
    _ = writeAll(fd, body);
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
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        else => fallback,
    };
}

pub fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

pub fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}
