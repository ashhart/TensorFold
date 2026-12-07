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
const ergo_dspark_mod = @import("ergo_dspark.zig");
const cross_mod = @import("cross_draft.zig");
const samp_mod = @import("sampler.zig");
const batch_mod = @import("batch.zig");
const pcache_mod = @import("prefix_cache.zig");
const vision_mod = @import("vision.zig");

const Model = model_mod.Model;
const Tokenizer = tok_mod.Tokenizer;
const nowMs = model_mod.nowMs;

// Minimal POSIX socket declarations (macOS arm64 ABI)
const SockAddrIn = extern struct {
    sin_len: u8 = @sizeOf(SockAddrIn),
    sin_family: u8 = 2, // AF_INET
    sin_port: u16,
    sin_addr: u32,
    sin_zero: [8]u8 = @splat(0),
};

const PollFd = extern struct {
    fd: c_int,
    events: i16,
    revents: i16 = 0,
};

extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, len: u32) c_int;
extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
extern "c" fn accept(fd: c_int, addr: ?*anyopaque, len: ?*u32) c_int;
extern "c" fn poll(fds: [*]PollFd, nfds: u32, timeout_ms: c_int) c_int;
extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
extern "c" fn recv(fd: c_int, buf: [*]u8, count: usize, flags: c_int) isize;
extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn signal(sig: c_int, handler: usize) usize;
extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;

const AF_INET: c_int = 2;
const SOCK_STREAM: c_int = 1;
const SOL_SOCKET: c_int = 0xffff;
const SO_REUSEADDR: c_int = 0x0004;
const SO_NOSIGPIPE: c_int = 0x1022;
const IPPROTO_TCP: c_int = 6;
const TCP_NODELAY: c_int = 1;
const SIGPIPE: c_int = 13;
const SIG_IGN: usize = 1;
const POLLIN: i16 = 0x0001;
const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const POLLNVAL: i16 = 0x0020;
const MSG_PEEK: c_int = 0x0002;
const MSG_DONTWAIT: c_int = 0x0080;
const F_GETFL: c_int = 3;
const F_SETFL: c_int = 4;
const O_NONBLOCK: c_int = 0x0004;
const EAGAIN_DARWIN: c_int = 35;

fn setNonBlocking(fd: c_int, nonblock: bool) void {
    const flags = fcntl(fd, F_GETFL, @as(c_int, 0));
    if (flags < 0) return;
    const next_flags = if (nonblock) (flags | O_NONBLOCK) else (flags & ~O_NONBLOCK);
    _ = fcntl(fd, F_SETFL, next_flags);
}

fn isClientDisconnected(fd: c_int) bool {
    var pfd = [1]PollFd{.{ .fd = fd, .events = POLLIN }};
    const pr = poll(&pfd, 1, 0);
    if (pr <= 0) return false;
    if ((pfd[0].revents & (POLLHUP | POLLERR | POLLNVAL)) != 0) return true;
    if ((pfd[0].revents & POLLIN) != 0) {
        var b: [1]u8 = undefined;
        const n = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true; // Peer closed socket (CLOSE_WAIT)
    }
    return false;
}

pub const DraftKind = enum { none, dflash2, ergo_dspark, cross_model };

const StopMatcher = struct {
    stops: [8][]const u8 = undefined,
    count: usize = 0,
    max_len: usize = 0,

    fn parse(obj: std.json.ObjectMap) StopMatcher {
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
    fn findEarliest(self: StopMatcher, text: []const u8) ?usize {
        var best: ?usize = null;
        for (self.stops[0..self.count]) |st| {
            if (std.mem.indexOf(u8, text, st)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }

    fn cloneOwned(self: StopMatcher, a: std.mem.Allocator) !OwnedStopMatcher {
        var owned = OwnedStopMatcher{ .a = a };
        errdefer owned.deinit();
        for (self.stops[0..self.count]) |st| {
            const dup = try a.dupe(u8, st);
            owned.bufs[owned.count] = dup;
            owned.count += 1;
        }
        owned.max_len = self.max_len;
        return owned;
    }
};

const OwnedStopMatcher = struct {
    a: std.mem.Allocator,
    bufs: [8][]u8 = undefined,
    count: usize = 0,
    max_len: usize = 0,

    fn deinit(self: *OwnedStopMatcher) void {
        for (self.bufs[0..self.count]) |b| self.a.free(b);
        self.count = 0;
    }

    fn asMatcher(self: *const OwnedStopMatcher) StopMatcher {
        var sm = StopMatcher{ .count = self.count, .max_len = self.max_len };
        for (0..self.count) |i| sm.stops[i] = self.bufs[i];
        return sm;
    }
};

const ErgoOutMode = enum { reasoning, content, tool_call };

const SseCtx = struct {
    a: std.mem.Allocator,
    fd: c_int,
    tok: *Tokenizer,
    model_name: []const u8,
    is_chat: bool,
    is_ergo_chat: bool,
    req_id: u64,
    ctrl0: u32,
    ctrl1: u32,
    ctrl2: u32,
    ctrl3: u32,
    ctrl4: u32,
    ctrl100: u32,
    ergo_mode: ErgoOutMode,
    tool_buf: std.ArrayList(u8) = .empty,
    tool_call_count: usize = 0,
    stops: StopMatcher,
    pending: std.ArrayList(u8) = .empty,
    hit_stop: bool = false,

    fn deinit(s: *@This()) void {
        s.pending.deinit(s.a);
        s.tool_buf.deinit(s.a);
    }

    fn writeFieldDelta(s: *@This(), field: []const u8, text: []const u8) void {
        if (text.len == 0) return;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(s.a);
        if (s.is_chat) {
            buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
            appendJsonEscaped(s.a, &buf, s.model_name) catch return;
            buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"") catch return;
            buf.appendSlice(s.a, field) catch return;
            buf.appendSlice(s.a, "\":\"") catch return;
            appendJsonEscaped(s.a, &buf, text) catch return;
            buf.appendSlice(s.a, "\"},\"finish_reason\":null}]}\n\n") catch return;
        } else {
            buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
            appendJsonEscaped(s.a, &buf, s.model_name) catch return;
            buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
            appendJsonEscaped(s.a, &buf, text) catch return;
            buf.appendSlice(s.a, "\",\"finish_reason\":null}]}\n\n") catch return;
        }
        if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
    }

    fn writeDelta(s: *@This(), text: []const u8) void {
        s.writeFieldDelta("content", text);
    }

    fn emitToolCall(s: *@This()) void {
        const raw = std.mem.trim(u8, s.tool_buf.items, " \t\r\n");
        if (raw.len == 0) return;
        var call_json: std.ArrayList(u8) = .empty;
        defer call_json.deinit(s.a);
        if (!formatErgoToolCallJson(s.a, &call_json, raw, s.req_id, s.tool_call_count, true)) return;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(s.a);
        buf.appendSlice(s.a, "data: {\"id\":\"mlx_tf\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
        appendJsonEscaped(s.a, &buf, s.model_name) catch return;
        buf.appendSlice(s.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[") catch return;
        buf.appendSlice(s.a, call_json.items) catch return;
        buf.appendSlice(s.a, "]},\"finish_reason\":null}]}\n\n") catch return;
        s.tool_call_count += 1;
        if (!writeAll(s.fd, buf.items)) s.hit_stop = true;
    }

    fn emit(raw: ?*anyopaque, tok_id: u32) void {
        const s: *@This() = @ptrCast(@alignCast(raw.?));
        if (s.hit_stop) return;
        if (s.is_ergo_chat) {
            if (tok_id == s.ctrl2) {
                s.ergo_mode = .content;
                return;
            }
            if (tok_id == s.ctrl3) {
                s.flushRemainder();
                s.tool_buf.clearRetainingCapacity();
                s.ergo_mode = .tool_call;
                return;
            }
            if (tok_id == s.ctrl4) {
                if (s.ergo_mode == .tool_call) s.emitToolCall();
                s.tool_buf.clearRetainingCapacity();
                s.ergo_mode = .content;
                return;
            }
            if (tok_id == s.ctrl0 or tok_id == s.ctrl1 or tok_id == s.ctrl100) return;
            const piece = s.tok.decodeToken(tok_id);
            switch (s.ergo_mode) {
                .tool_call => {
                    s.tool_buf.appendSlice(s.a, piece) catch {};
                    return;
                },
                .reasoning => {
                    s.writeFieldDelta("reasoning_content", piece);
                    return;
                },
                .content => {},
            }
        }
        const piece = s.tok.decodeToken(tok_id);
        if (s.stops.count == 0) {
            s.writeDelta(piece);
            return;
        }
        s.pending.appendSlice(s.a, piece) catch return;
        if (s.stops.findEarliest(s.pending.items)) |pos| {
            s.writeDelta(s.pending.items[0..pos]);
            s.pending.clearRetainingCapacity();
            s.hit_stop = true;
            return;
        }
        const hold = s.stops.max_len - 1;
        if (s.pending.items.len > hold) {
            const flush_n = s.pending.items.len - hold;
            s.writeDelta(s.pending.items[0..flush_n]);
            std.mem.copyForwards(u8, s.pending.items[0..hold], s.pending.items[flush_n..]);
            s.pending.items.len = hold;
        }
    }

    fn shouldStop(raw: ?*anyopaque) bool {
        const s: *@This() = @ptrCast(@alignCast(raw.?));
        if (s.hit_stop) return true;
        if (isClientDisconnected(s.fd)) {
            s.hit_stop = true;
            return true;
        }
        return false;
    }

    fn flushRemainder(s: *@This()) void {
        if (!s.hit_stop and s.pending.items.len > 0) {
            s.writeDelta(s.pending.items);
            s.pending.clearRetainingCapacity();
        }
    }
};

pub const ServerEngine = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    model: *Model,
    tok: *Tokenizer,
    model_name: []const u8,
    draft_kind: DraftKind = .none,
    dflash_dec: ?*draft_mod.HybridDFlashDecoder = null,
    ergo_dspark_dec: ?*ergo_dspark_mod.ErgoDSparkDecoder = null,
    cross_dec: ?*cross_mod.CrossModelDecoder = null,
    copy_dec: spec_mod.AdaptiveSpecDecoder,
    prefix_cache: ?pcache_mod.HybridPrefixCache = null,
    ergo_cache: ?pcache_mod.ErgoPrefixCache = null,
    fork_engine: ?batch_mod.ForkBatchEngine = null,
    vision: ?*vision_mod.VisionEncoder = null,
    max_streams: usize = 16,
    max_suffix: u32 = 2048,
    req_counter: u64 = 0,
    ergo_ctrl0: u32 = 0xFFFFFFFF,
    ergo_ctrl1: u32 = 0xFFFFFFFF,
    ergo_ctrl2: u32 = 0xFFFFFFFF,
    ergo_ctrl3: u32 = 0xFFFFFFFF,
    ergo_ctrl4: u32 = 0xFFFFFFFF,
    ergo_ctrl100: u32 = 0xFFFFFFFF,

    fn lookupSingleTok(a: std.mem.Allocator, tok: *Tokenizer, s: []const u8) u32 {
        if (tok.encode(a, s)) |ids| {
            defer a.free(ids);
            if (ids.len == 1) return ids[0];
        } else |_| {}
        return 0xFFFFFFFF;
    }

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
        const ecache: ?pcache_mod.ErgoPrefixCache = if (model.c.arch == .ergo)
            (pcache_mod.ErgoPrefixCache.init(a, model, 8, im_end_id) catch null)
        else
            null;

        const is_ergo = (tok.chat_style == .ergo);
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
            .ergo_cache = ecache,
            .vision = vision,
            .max_streams = @max(1, @min(max_streams, batch_mod.max_streams)),
            .ergo_ctrl0 = if (is_ergo) lookupSingleTok(a, tok, "<ctrl0>") else 0xFFFFFFFF,
            .ergo_ctrl1 = if (is_ergo) lookupSingleTok(a, tok, "<ctrl1>") else 0xFFFFFFFF,
            .ergo_ctrl2 = if (is_ergo) lookupSingleTok(a, tok, "<ctrl2>") else 0xFFFFFFFF,
            .ergo_ctrl3 = if (is_ergo) lookupSingleTok(a, tok, "<ctrl3>") else 0xFFFFFFFF,
            .ergo_ctrl4 = if (is_ergo) lookupSingleTok(a, tok, "<ctrl4>") else 0xFFFFFFFF,
            .ergo_ctrl100 = if (is_ergo) lookupSingleTok(a, tok, "<ctrl100>") else 0xFFFFFFFF,
        };
    }

    pub fn setErgoDSpark(self: *ServerEngine, dec: ?*ergo_dspark_mod.ErgoDSparkDecoder) void {
        self.ergo_dspark_dec = dec;
        if (dec != null) self.draft_kind = .ergo_dspark;
    }

    pub fn deinit(self: *ServerEngine) void {
        if (self.prefix_cache) |*pc| pc.deinit();
        if (self.ergo_cache) |*ec| ec.deinit();
        if (self.fork_engine) |*fe| fe.deinit();
        self.copy_dec.deinit();
    }

    fn ensureForkEngine(self: *ServerEngine) !*batch_mod.ForkBatchEngine {
        if (self.fork_engine == null) {
            self.fork_engine = try batch_mod.ForkBatchEngine.init(self.a, self.model, self.max_streams, self.max_suffix);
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

        std.debug.print("TensorFold mlx_tf HTTP server listening on http://{s}:{d} (model={s}, arch={s}, chat={s}, vision={}, draft={s}, m5_tensor_ops={}, max_context={d}, kv_cache={s}, max_streams={d})\n", .{
            host, port, self.model_name, @tagName(self.model.c.arch), @tagName(self.tok.chat_style), self.vision != null, @tagName(self.draft_kind), self.ctx.has_tensor_ops, self.model.max_context, if (self.model.ergo_kv_i8) "int8" else "bf16", self.max_streams,
        });

        const use_keepalive = (self.model.c.arch == .ergo and self.ctx.has_metal4);
        var last_keepalive_ms = nowMs();
        if (use_keepalive) {
            const tw0 = nowMs();
            self.model.keepResidencyWarm();
            last_keepalive_ms = nowMs();
            std.debug.print("Pinned Metal 4 residency set wired on boot ({d:.1} ms)\n", .{last_keepalive_ms - tw0});
        }

        if (self.model.c.arch == .ergo and self.model.ergo_max_slots > 1) {
            return self.serveErgoContinuous(srv_fd, last_keepalive_ms);
        }

        while (true) {
            if (use_keepalive) {
                var pfd = [1]PollFd{.{ .fd = srv_fd, .events = POLLIN }};
                const pr = poll(&pfd, 1, 1000);
                if (pr <= 0) {
                    if (nowMs() - last_keepalive_ms >= 900.0) {
                        self.model.keepResidencyWarm();
                        last_keepalive_ms = nowMs();
                    }
                    continue;
                }
            }
            const client_fd = accept(srv_fd, null, null);
            if (client_fd < 0) continue;
            _ = setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
            _ = setsockopt(client_fd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
            self.handleClient(client_fd) catch |err| {
                std.debug.print("HTTP request error: {}\n", .{err});
                sendError(client_fd, 500, "internal_error", "internal server error");
            };
            _ = close(client_fd);
            if (use_keepalive and nowMs() - last_keepalive_ms >= 900.0) {
                self.model.keepResidencyWarm();
                last_keepalive_ms = nowMs();
            }
        }
    }

    fn handleClient(self: *ServerEngine, fd: c_int) !void {
        var req_buf: std.ArrayList(u8) = .empty;
        defer req_buf.deinit(self.a);

        var chunk: [8192]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;
        var is_chunked = false;

        while (true) {
            const n = read(fd, &chunk, chunk.len);
            if (n <= 0) break;
            try req_buf.appendSlice(self.a, chunk[0..@intCast(n)]);
            if (header_end == null) {
                if (std.mem.indexOf(u8, req_buf.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(req_buf.items[0..pos]);
                    is_chunked = hasChunkedTransferEncoding(req_buf.items[0..pos]);
                }
            }
            if (header_end) |he| {
                if (is_chunked) {
                    if (std.mem.indexOf(u8, req_buf.items[he..], "\r\n0\r\n\r\n") != null or
                        std.mem.startsWith(u8, req_buf.items[he..], "0\r\n\r\n")) break;
                } else if (req_buf.items.len >= he + content_len) {
                    break;
                }
            }
            if (req_buf.items.len > 32 * 1024 * 1024) return error.RequestTooLarge;
        }

        const he = header_end orelse return;
        const header_text = req_buf.items[0..he];
        var decoded_chunked: ?[]u8 = null;
        defer if (decoded_chunked) |b| self.a.free(b);
        const body: []const u8 = if (is_chunked) blk: {
            decoded_chunked = try decodeChunkedBody(self.a, req_buf.items[he..]);
            break :blk decoded_chunked.?;
        } else req_buf.items[he..@min(req_buf.items.len, he + content_len)];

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
            const pinned_toks: u32 = if (self.ergo_cache) |*ec| ec.pinnedTokens() else 0;
            const cached_max: u32 = if (self.ergo_cache) |*ec| ec.maxCachedTokens() else 0;
            const kv_dtype: []const u8 = if (self.model.ergo_kv_i8) "int8" else "bf16";
            const txt = try std.fmt.allocPrint(self.a, "{{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.4.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"vision\":{},\"m5_tensor_ops\":{},\"model\":\"{s}\",\"drafter\":\"{s}\",\"max_context\":{d},\"kv_cache\":\"{s}\",\"max_streams\":{d},\"pinned_prefix_tokens\":{d},\"cached_prefix_tokens\":{d}}}", .{
                self.ctx.deviceName(), @tagName(self.model.c.arch), @tagName(self.tok.chat_style), self.vision != null, self.ctx.has_tensor_ops, self.model_name, @tagName(self.draft_kind), self.model.max_context, kv_dtype, self.max_streams, pinned_toks, cached_max,
            });
            defer self.a.free(txt);
            sendJson(fd, 200, txt);
            return;
        }

        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            const txt = try std.fmt.allocPrint(self.a, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"vision\":{},\"context_length\":{d}}}]}}", .{
                self.model_name, @tagName(self.model.c.arch), self.vision != null, self.model.max_context,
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
            if (self.model.c.arch == .nemotron_h or self.model.c.arch == .ergo) {
                sendError(fd, 400, "invalid_request_error", "stream-parallel is currently supported on hybrid GDN and dense architectures");
                return;
            }
            try self.handleStreamParallel(fd, body);
            return;
        }

        sendError(fd, 404, "not_found_error", "endpoint not found");
    }

    fn handleCompletion(self: *ServerEngine, fd: c_int, body: []const u8, is_chat: bool) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        self.req_counter += 1;
        const req_id = self.req_counter;

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 256));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = (self.tok.chat_style == .ergo);
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", enable_thinking);
        }
        if (obj.get("reasoning_effort")) |rev| {
            if (rev == .string) {
                enable_thinking = !std.mem.eql(u8, rev.string, "none") and !std.mem.eql(u8, rev.string, "off");
            }
        }
        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const freq_pen = getJsonF32(obj, "frequency_penalty", 0.0);
        const pres_pen = getJsonF32(obj, "presence_penalty", 0.0);
        const has_penalties = (rep_pen != 1.0 and rep_pen > 0.0) or freq_pen != 0.0 or pres_pen != 0.0;

        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = @intCast(getJsonUsize(obj, "top_k", 0)),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = freq_pen,
            .presence_penalty = pres_pen,
        };
        const stop_matcher = StopMatcher.parse(obj);

        var all_vis_embs: std.ArrayList(u16) = .empty;
        defer all_vis_embs.deinit(self.a);
        var has_images = false;

        const prompt_ids: []u32 = if (is_chat) blk: {
            const msgs_val = obj.get("messages") orelse return sendJson(fd, 400, "{\"error\":\"missing messages\"}");
            if (self.tok.chat_style == .ergo) {
                const rendered = try renderErgoChatPrompt(self.a, msgs_val.array.items, obj.get("tools"), enable_thinking);
                defer self.a.free(rendered);
                break :blk try self.tok.encode(self.a, rendered);
            }
            // Check if any message contains multimodal content arrays with image_url/image parts
            for (msgs_val.array.items) |item| {
                if (item.object.get("content")) |cv| {
                    if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part == .object) {
                                const pt = if (part.object.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                                if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                    has_images = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if (!has_images) {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, msgs_val.array.items.len);
                defer self.a.free(msgs);
                var tmp_strs: std.ArrayList([]u8) = .empty;
                defer {
                    for (tmp_strs.items) |s| self.a.free(s);
                    tmp_strs.deinit(self.a);
                }
                for (msgs_val.array.items, 0..) |item, i| {
                    const mo = item.object;
                    const role = mo.get("role").?.string;
                    var content: []const u8 = "";
                    if (mo.get("content")) |cv| {
                        if (cv == .string) {
                            content = cv.string;
                        } else if (cv == .array) {
                            var txt_acc: std.ArrayList(u8) = .empty;
                            errdefer txt_acc.deinit(self.a);
                            for (cv.array.items) |part| {
                                if (part == .object) {
                                    if (part.object.get("text")) |tv| {
                                        if (tv == .string) try txt_acc.appendSlice(self.a, tv.string);
                                    }
                                }
                            }
                            const owned = try txt_acc.toOwnedSlice(self.a);
                            try tmp_strs.append(self.a, owned);
                            content = owned;
                        }
                    }
                    msgs[i] = .{ .role = role, .content = content };
                }
                const rendered = try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
                defer self.a.free(rendered);
                break :blk try self.tok.encode(self.a, rendered);
            }

            // Multimodal chat prompt construction (Qwen3.5-VL & Gemma 3-VL)
            const ve = self.vision orelse return sendError(fd, 400, "invalid_request_error", "model does not include a vision encoder");
            var ids_acc: std.ArrayList(u32) = .empty;
            errdefer ids_acc.deinit(self.a);
            const is_gemma = (ve.c.kind == .gemma3_siglip);
            if (is_gemma) {
                const bos = try self.tok.encode(self.a, "<bos>");
                defer self.a.free(bos);
                try ids_acc.appendSlice(self.a, bos);
            }
            for (msgs_val.array.items) |item| {
                const mo = item.object;
                const role = mo.get("role").?.string;
                const hdr = if (is_gemma)
                    try std.fmt.allocPrint(self.a, "<start_of_turn>{s}\n", .{if (std.mem.eql(u8, role, "assistant")) "model" else role})
                else
                    try std.fmt.allocPrint(self.a, "<|im_start|>{s}\n", .{role});
                defer self.a.free(hdr);
                const h_ids = try self.tok.encode(self.a, hdr);
                defer self.a.free(h_ids);
                try ids_acc.appendSlice(self.a, h_ids);

                if (mo.get("content")) |cv| {
                    if (cv == .string) {
                        const t_ids = try self.tok.encode(self.a, cv.string);
                        defer self.a.free(t_ids);
                        try ids_acc.appendSlice(self.a, t_ids);
                    } else if (cv == .array) {
                        for (cv.array.items) |part| {
                            if (part != .object) continue;
                            const po = part.object;
                            const pt = if (po.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
                            if (std.mem.eql(u8, pt, "image_url") or std.mem.eql(u8, pt, "image")) {
                                var url_opt: ?[]const u8 = null;
                                if (po.get("image_url")) |iu| {
                                    if (iu == .object) {
                                        if (iu.object.get("url")) |uv| if (uv == .string) {
                                            url_opt = uv.string;
                                        };
                                    } else if (iu == .string) {
                                        url_opt = iu.string;
                                    }
                                } else if (po.get("image")) |iv| {
                                    if (iv == .string) url_opt = iv.string;
                                }
                                if (url_opt) |url| {
                                    const enc_img = try ve.encodeImage(self.a, url);
                                    defer enc_img.deinit(self.a);
                                    try all_vis_embs.appendSlice(self.a, enc_img.embs);
                                    try ids_acc.append(self.a, ve.c.vision_start_token_id);
                                    for (0..enc_img.num_tokens) |_| try ids_acc.append(self.a, ve.c.image_token_id);
                                    try ids_acc.append(self.a, ve.c.vision_end_token_id);
                                }
                            } else if (po.get("text")) |tv| {
                                if (tv == .string and tv.string.len > 0) {
                                    const t_ids = try self.tok.encode(self.a, tv.string);
                                    defer self.a.free(t_ids);
                                    try ids_acc.appendSlice(self.a, t_ids);
                                }
                            }
                        }
                    }
                }
                const ftr = if (is_gemma) "<end_of_turn>\n" else "<|im_end|>\n";
                const f_ids = try self.tok.encode(self.a, ftr);
                defer self.a.free(f_ids);
                try ids_acc.appendSlice(self.a, f_ids);
            }
            const gen_hdr = if (is_gemma)
                "<start_of_turn>model\n"
            else if (enable_thinking)
                "<|im_start|>assistant\n<think>\n"
            else
                "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            const g_ids = try self.tok.encode(self.a, gen_hdr);
            defer self.a.free(g_ids);
            try ids_acc.appendSlice(self.a, g_ids);
            break :blk try ids_acc.toOwnedSlice(self.a);
        } else blk: {
            const p = obj.get("prompt") orelse return sendError(fd, 400, "invalid_request_error", "missing prompt");
            break :blk try self.tok.encode(self.a, p.string);
        };
        defer self.a.free(prompt_ids);

        if (prompt_ids.len == 0) {
            sendError(fd, 400, "invalid_request_error", "empty prompt");
            return;
        }
        if (prompt_ids.len >= self.model.max_context) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, self.model.max_context });
            defer self.a.free(msg);
            sendError(fd, 400, "invalid_request_error", msg);
            return;
        }
        const avail_tokens: usize = @as(usize, self.model.max_context) - prompt_ids.len;
        const max_tokens_clamped: usize = @min(max_tokens, avail_tokens);

        const is_ergo_chat = is_chat and (self.tok.chat_style == .ergo);

        var sse_ctx = SseCtx{
            .a = self.a,
            .fd = fd,
            .tok = self.tok,
            .model_name = self.model_name,
            .is_chat = is_chat,
            .is_ergo_chat = is_ergo_chat,
            .req_id = req_id,
            .ctrl0 = self.ergo_ctrl0,
            .ctrl1 = self.ergo_ctrl1,
            .ctrl2 = self.ergo_ctrl2,
            .ctrl3 = self.ergo_ctrl3,
            .ctrl4 = self.ergo_ctrl4,
            .ctrl100 = self.ergo_ctrl100,
            .ergo_mode = if (is_ergo_chat and enable_thinking) .reasoning else .content,
            .stops = stop_matcher,
        };
        defer sse_ctx.deinit();
        if (stream) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        var out_ids: std.ArrayList(u32) = .empty;
        defer out_ids.deinit(self.a);
        const cb: ?*const fn (?*anyopaque, u32) void = if (stream) SseCtx.emit else null;
        const stop_cb: ?*const fn (?*anyopaque) bool = SseCtx.shouldStop;

        var stats = spec_mod.SpecStats{};
        var cached_tokens: usize = 0;
        var prefill_ms: f64 = 0.0;
        var restore_ms: f64 = 0.0;
        var hit_stop_seq = false;

        // Use token-by-token loop whenever images, stop sequences, penalties, Nemotron-H, undrafted Ergo, or sampling without cross-draft are active
        const use_direct_loop = has_images or (self.model.c.arch == .nemotron_h) or (self.model.c.arch == .ergo and self.ergo_dspark_dec == null) or has_penalties or (stop_matcher.count > 0) or
            (sampling.temperature > 1e-6 and self.cross_dec == null);

        if (!use_direct_loop and sampling.temperature <= 1e-6) {
            if (self.ergo_dspark_dec) |ed| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                if (self.ergo_cache) |*ec| {
                    const pr = try ec.prefillCached(prompt_ids, ed.drafter, 8192, false);
                    cached_tokens = pr.cached_tokens;
                    prefill_ms = pr.prefill_ms;
                    restore_ms = pr.restore_ms;
                    stats = try ed.generateFromPrefilled(prompt_ids, pr.next_tok, max_tokens_clamped, true, &out_ids, self.a, cb, stop_cb, &sse_ctx);
                    try ec.commitGenerated(out_ids.items, ed.drafter);
                } else {
                    stats = try ed.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
                }
            } else if (self.dflash_dec) |dd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try dd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.cross_dec) |cd| {
                if (self.prefix_cache) |*pc| pc.invalidate();
                stats = try cd.generate(prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, false);
                cached_tokens = pr.cached_tokens;
                stats = try self.copy_dec.generateFromPrefilled(self.model, prompt_ids, pr.next_tok, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
                try pc.commitGenerated(out_ids.items, 0);
            } else {
                self.model.reset();
                stats = try self.copy_dec.generate(self.model, prompt_ids, max_tokens_clamped, true, &out_ids, self.a, cb, &sse_ctx);
            }
        } else if (!use_direct_loop and self.cross_dec != null) {
            if (self.prefix_cache) |*pc| pc.invalidate();
            stats = try self.cross_dec.?.generateSampled(prompt_ids, max_tokens_clamped, true, sampling, &out_ids, self.a, cb, &sse_ctx);
        } else {
            // Direct prefill + token loop supporting penalties, stop sequences, sampling, Nemotron-H, and prefix cache!
            var rng = samp_mod.Rng.init(sampling.seed);
            const need_logits = (sampling.temperature > 1e-6) or has_penalties;
            var counts = std.AutoHashMap(u32, u32).init(self.a);
            defer counts.deinit();
            if (has_penalties) {
                for (prompt_ids) |pid| {
                    const gop = try counts.getOrPut(pid);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
            }

            const ergo_dr_opt: ?*ergo_dspark_mod.ErgoDSpark = if (self.ergo_dspark_dec) |ed| ed.drafter else null;
            var next_tok: u32 = 0;
            if (has_images) {
                if (self.prefix_cache) |*pc| pc.invalidate();
                if (self.ergo_cache) |*ec| ec.invalidate();
                self.model.reset();
                next_tok = try self.model.prefillWithEmbeddings(prompt_ids, all_vis_embs.items, self.vision.?.c.image_token_id, 128);
            } else if (self.ergo_cache) |*ec| {
                const pr = try ec.prefillCached(prompt_ids, ergo_dr_opt, 8192, need_logits);
                cached_tokens = pr.cached_tokens;
                prefill_ms = pr.prefill_ms;
                restore_ms = pr.restore_ms;
                next_tok = pr.next_tok;
            } else if (self.prefix_cache) |*pc| {
                const pr = try pc.prefillCached(prompt_ids, 128, need_logits);
                cached_tokens = pr.cached_tokens;
                next_tok = pr.next_tok;
            } else {
                self.model.reset();
                next_tok = try self.model.prefill(prompt_ids, if (self.model.c.arch == .ergo) 8192 else if (self.model.c.arch == .nemotron_h) 64 else 128);
            }
            if (need_logits) {
                next_tok = try self.model.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
            }

            var running_text: std.ArrayList(u8) = .empty;
            defer running_text.deinit(self.a);
            const td0 = nowMs();
            while (stats.tokens_generated < max_tokens_clamped) {
                if (self.model.c.isEos(next_tok)) break;
                if (has_penalties) {
                    const gop = try counts.getOrPut(next_tok);
                    gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
                }
                try out_ids.append(self.a, next_tok);
                if (cb) |f| f(&sse_ctx, next_tok);
                stats.tokens_generated += 1;
                stats.rounds += 1;
                if (sse_ctx.hit_stop or isClientDisconnected(fd)) {
                    hit_stop_seq = true;
                    break;
                }
                if (!stream and stop_matcher.count > 0) {
                    try running_text.appendSlice(self.a, self.tok.decodeToken(next_tok));
                    if (stop_matcher.findEarliest(running_text.items) != null) {
                        hit_stop_seq = true;
                        break;
                    }
                }
                if (stats.tokens_generated >= max_tokens_clamped) break;
                if (need_logits) {
                    _ = try self.model.stepWithLogits(next_tok);
                    if (ergo_dr_opt) |dr| {
                        dr.absorbContiguous(1);
                        try dr.flushAnePending();
                    }
                    next_tok = try self.model.sampleRowWithPenalties(0, sampling, &rng, if (has_penalties) &counts else null);
                } else {
                    next_tok = try self.model.step(next_tok);
                    if (ergo_dr_opt) |dr| {
                        dr.absorbContiguous(1);
                        try dr.flushAnePending();
                    }
                }
            }
            stats.decode_ms = nowMs() - td0;
            if (!has_images) {
                if (self.ergo_cache) |*ec| try ec.commitGenerated(out_ids.items, ergo_dr_opt);
                if (self.prefix_cache) |*pc| try pc.commitGenerated(out_ids.items, 0);
            }
        }

        // Count tool calls for non-streaming Ergo responses too
        var non_stream_tool_cnt: usize = 0;
        var ergo_reasoning: std.ArrayList(u8) = .empty;
        defer ergo_reasoning.deinit(self.a);
        var ergo_content: std.ArrayList(u8) = .empty;
        defer ergo_content.deinit(self.a);
        var ergo_tools_json: std.ArrayList(u8) = .empty;
        defer ergo_tools_json.deinit(self.a);
        if (!stream and is_ergo_chat) {
            var mode: ErgoOutMode = if (enable_thinking) .reasoning else .content;
            var tbuf: std.ArrayList(u8) = .empty;
            defer tbuf.deinit(self.a);
            for (out_ids.items) |tid| {
                if (tid == self.ergo_ctrl2) {
                    mode = .content;
                } else if (tid == self.ergo_ctrl3) {
                    tbuf.clearRetainingCapacity();
                    mode = .tool_call;
                } else if (tid == self.ergo_ctrl4) {
                    if (mode == .tool_call) {
                        const raw = std.mem.trim(u8, tbuf.items, " \t\r\n");
                        var one: std.ArrayList(u8) = .empty;
                        defer one.deinit(self.a);
                        if (formatErgoToolCallJson(self.a, &one, raw, req_id, non_stream_tool_cnt, false)) {
                            if (non_stream_tool_cnt > 0) try ergo_tools_json.append(self.a, ',');
                            try ergo_tools_json.appendSlice(self.a, one.items);
                            non_stream_tool_cnt += 1;
                        }
                    }
                    tbuf.clearRetainingCapacity();
                    mode = .content;
                } else if (tid == self.ergo_ctrl0 or tid == self.ergo_ctrl1 or tid == self.ergo_ctrl100) {
                    continue;
                } else {
                    const p = self.tok.decodeToken(tid);
                    switch (mode) {
                        .reasoning => try ergo_reasoning.appendSlice(self.a, p),
                        .content => try ergo_content.appendSlice(self.a, p),
                        .tool_call => try tbuf.appendSlice(self.a, p),
                    }
                }
            }
        }

        const total_tool_calls = if (stream) sse_ctx.tool_call_count else non_stream_tool_cnt;
        const finish_reason: []const u8 = if (total_tool_calls > 0)
            "tool_calls"
        else if (hit_stop_seq or stats.tokens_generated < max_tokens_clamped)
            "stop"
        else
            "length";

        const rep_tps: f64 = if (stats.tokens_generated > 1 and stats.decode_ms >= 0.5) stats.tokPerSec() else 0.0;
        if (self.model.c.arch == .ergo) {
            std.debug.print("[ergo #{d}] prompt={d} cached={d} prefill={d:.1}ms restore={d:.1}ms gen={d} tok/s={d:.1} tok/rnd={d:.2} tools={d} think={} finish={s}\n", .{
                req_id, prompt_ids.len, cached_tokens, prefill_ms, restore_ms, stats.tokens_generated, rep_tps, stats.avgTokensPerRound(), total_tool_calls, enable_thinking, finish_reason,
            });
        }

        if (stream) {
            sse_ctx.flushRemainder();
            const obj_kind = if (is_chat) "chat.completion.chunk" else "text_completion";
            if (include_usage) {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind,
                    finish_reason,
                    prompt_ids.len,
                    stats.tokens_generated,
                    prompt_ids.len + stats.tokens_generated,
                    cached_tokens,
                    rep_tps,
                });
                defer self.a.free(done_chunk);
                _ = writeAll(fd, done_chunk);
            } else {
                const done_chunk = try std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason,
                });
                defer self.a.free(done_chunk);
                _ = writeAll(fd, done_chunk);
            }
            return;
        }

        // Assemble full response text (and trim at first stop sequence if triggered)
        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(self.a);
        if (!is_ergo_chat) {
            for (out_ids.items) |tid| try text_buf.appendSlice(self.a, self.tok.decodeToken(tid));
        }
        var final_text = if (is_ergo_chat) ergo_content.items else text_buf.items;
        if (stop_matcher.count > 0) {
            if (stop_matcher.findEarliest(final_text)) |pos| final_text = final_text[0..pos];
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (is_chat) {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"chat.completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.append(self.a, '"');
            if (is_ergo_chat and ergo_reasoning.items.len > 0) {
                try json_buf.appendSlice(self.a, ",\"reasoning_content\":\"");
                try appendJsonEscaped(self.a, &json_buf, ergo_reasoning.items);
                try json_buf.append(self.a, '"');
            }
            if (is_ergo_chat and non_stream_tool_cnt > 0) {
                try json_buf.appendSlice(self.a, ",\"tool_calls\":[");
                try json_buf.appendSlice(self.a, ergo_tools_json.items);
                try json_buf.append(self.a, ']');
            }
            try json_buf.appendSlice(self.a, "},\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        } else {
            try json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"");
            try appendJsonEscaped(self.a, &json_buf, self.model_name);
            try json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, final_text);
            try json_buf.appendSlice(self.a, "\",\"finish_reason\":\"");
            try json_buf.appendSlice(self.a, finish_reason);
            try json_buf.appendSlice(self.a, "\"}]");
        }
        const usage = try std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1},\"tok_per_round\":{d:.2}}}}}", .{
            prompt_ids.len, stats.tokens_generated, prompt_ids.len + stats.tokens_generated, cached_tokens, rep_tps, stats.avgTokensPerRound(),
        });
        defer self.a.free(usage);
        try json_buf.appendSlice(self.a, usage);
        sendJson(fd, 200, json_buf.items);
    }

    fn handleStreamParallel(self: *ServerEngine, fd: c_int, body: []const u8) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;

        const stream_sse = getJsonBool(obj, "stream", false);
        const enable_thinking = getJsonBool(obj, "enable_thinking", false);
        const default_max = getJsonUsize(obj, "max_tokens", 256);
        const default_temp = getJsonF32(obj, "temperature", 0.0);

        const streams_val = obj.get("streams") orelse return sendError(fd, 400, "invalid_request_error", "missing streams array");
        const n = streams_val.array.items.len;
        if (n == 0 or n > self.max_streams) {
            return sendError(fd, 400, "invalid_request_error", "streams count must be between 1 and max_streams");
        }

        const shared_text = if (obj.get("shared_messages")) |sm| blk: {
            var msgs = try self.a.alloc(Tokenizer.ChatMessage, sm.array.items.len);
            defer self.a.free(msgs);
            for (sm.array.items, 0..) |item, i| {
                const mo = item.object;
                msgs[i] = .{
                    .role = mo.get("role").?.string,
                    .content = if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "",
                };
            }
            break :blk try self.tok.formatChatStyleMessages(self.a, msgs, false, enable_thinking);
        } else if (obj.get("shared_prompt")) |sp|
            try self.a.dupe(u8, sp.string)
        else
            try self.a.dupe(u8, "");
        defer self.a.free(shared_text);

        const shared_ids = try self.tok.encode(self.a, shared_text);
        defer self.a.free(shared_ids);

        var specs = try self.a.alloc(batch_mod.StreamSpec, n);
        defer self.a.free(specs);
        var stream_labels = try self.a.alloc([]const u8, n);
        defer self.a.free(stream_labels);
        var delta_allocs = try self.a.alloc([]u32, n);
        defer {
            for (delta_allocs) |d| self.a.free(d);
            self.a.free(delta_allocs);
        }

        for (streams_val.array.items, 0..) |item, i| {
            const so = item.object;
            stream_labels[i] = if (so.get("id")) |idv| idv.string else "stream";
            const d_text = if (so.get("delta_messages")) |dm| blk: {
                var msgs = try self.a.alloc(Tokenizer.ChatMessage, dm.array.items.len);
                defer self.a.free(msgs);
                for (dm.array.items, 0..) |mi, k| {
                    const mo = mi.object;
                    msgs[k] = .{
                        .role = mo.get("role").?.string,
                        .content = if (mo.get("content")) |cv| (if (cv == .string) cv.string else "") else "",
                    };
                }
                break :blk try self.tok.formatChatStyleMessages(self.a, msgs, true, enable_thinking);
            } else if (so.get("delta_prompt")) |dp|
                try self.a.dupe(u8, dp.string)
            else
                try self.a.dupe(u8, "");
            defer self.a.free(d_text);

            delta_allocs[i] = try self.tok.encode(self.a, d_text);
            specs[i] = .{
                .delta_tokens = delta_allocs[i],
                .max_tokens = getJsonUsize(so, "max_tokens", default_max),
                .sampling = .{
                    .temperature = getJsonF32(so, "temperature", default_temp),
                    .top_p = getJsonF32(so, "top_p", 1.0),
                    .top_k = @intCast(getJsonUsize(so, "top_k", 0)),
                    .min_p = getJsonF32(so, "min_p", 0.0),
                    .seed = @intCast(getJsonUsize(so, "seed", 42 + i)),
                },
            };
        }

        if (self.prefix_cache) |*pc| pc.invalidate();
        const fe = try self.ensureForkEngine();

        const WaveSseCtx = struct {
            a: std.mem.Allocator,
            fd: c_int,
            tok: *Tokenizer,
            labels: []const []const u8,
            fn emit(raw: ?*anyopaque, sidx: usize, tok_id: u32) void {
                const s: *@This() = @ptrCast(@alignCast(raw.?));
                const piece = s.tok.decodeToken(tok_id);
                var buf: std.ArrayList(u8) = .empty;
                defer buf.deinit(s.a);
                const hdr = std.fmt.allocPrint(s.a, "data: {{\"stream_index\":{d},\"id\":\"", .{sidx}) catch return;
                defer s.a.free(hdr);
                buf.appendSlice(s.a, hdr) catch return;
                appendJsonEscaped(s.a, &buf, s.labels[sidx]) catch return;
                buf.appendSlice(s.a, "\",\"delta\":\"") catch return;
                appendJsonEscaped(s.a, &buf, piece) catch return;
                buf.appendSlice(s.a, "\"}\n\n") catch return;
                _ = writeAll(s.fd, buf.items);
            }
        };

        var ws_ctx = WaveSseCtx{ .a = self.a, .fd = fd, .tok = self.tok, .labels = stream_labels };
        if (stream_sse) {
            _ = writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }

        const out_lists = try self.a.alloc(std.ArrayList(u32), n);
        for (out_lists) |*l| l.* = .empty;
        defer {
            for (out_lists) |*l| l.deinit(self.a);
            self.a.free(out_lists);
        }

        const cb: ?batch_mod.StreamTokenCallback = if (stream_sse) WaveSseCtx.emit else null;
        const stats = try fe.runWave(shared_ids, specs, out_lists, self.a, cb, &ws_ctx);

        if (stream_sse) {
            const summary = try std.fmt.allocPrint(self.a, "data: {{\"done\":true,\"num_streams\":{d},\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"decode_tok_per_sec\":{d:.1},\"e2e_tok_per_sec\":{d:.1}}}\n\ndata: [DONE]\n\n", .{
                stats.num_streams, stats.prefix_tokens, stats.cached_tokens, stats.total_generated, stats.decodeTokPerSec(), stats.e2eTokPerSec(),
            });
            defer self.a.free(summary);
            _ = writeAll(fd, summary);
            return;
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        try json_buf.appendSlice(self.a, "{\"object\":\"stream_parallel.wave\",\"streams\":[");
        for (0..n) |i| {
            if (i > 0) try json_buf.append(self.a, ',');
            var tb: std.ArrayList(u8) = .empty;
            defer tb.deinit(self.a);
            for (out_lists[i].items) |tid| try tb.appendSlice(self.a, self.tok.decodeToken(tid));

            const pre = try std.fmt.allocPrint(self.a, "{{\"index\":{d},\"id\":\"", .{i});
            defer self.a.free(pre);
            try json_buf.appendSlice(self.a, pre);
            try appendJsonEscaped(self.a, &json_buf, stream_labels[i]);
            try json_buf.appendSlice(self.a, "\",\"text\":\"");
            try appendJsonEscaped(self.a, &json_buf, tb.items);
            const post = try std.fmt.allocPrint(self.a, "\",\"completion_tokens\":{d}}}", .{stats.per_stream_tokens[i]});
            defer self.a.free(post);
            try json_buf.appendSlice(self.a, post);
        }
        const foot = try std.fmt.allocPrint(self.a, "],\"usage\":{{\"num_streams\":{d},\"prefix_tokens\":{d},\"cached_tokens\":{d},\"total_generated\":{d},\"prefill_ms\":{d:.2},\"fork_ms\":{d:.2},\"delta_prefill_ms\":{d:.2},\"decode_ms\":{d:.2},\"decode_tok_per_sec\":{d:.1},\"e2e_tok_per_sec\":{d:.1}}}}}", .{
            stats.num_streams,
            stats.prefix_tokens,
            stats.cached_tokens,
            stats.total_generated,
            stats.prefill_ms,
            stats.fork_ms,
            stats.delta_prefill_ms,
            stats.decode_ms,
            stats.decodeTokPerSec(),
            stats.e2eTokPerSec(),
        });
        defer self.a.free(foot);
        try json_buf.appendSlice(self.a, foot);
        sendJson(fd, 200, json_buf.items);
    }

    // ========================================================================
    // True Continuous-Batched Concurrent Ergo Server (c = 1..4 Active Streams)
    //   - Async non-blocking HTTP intake thread (instant /health & /v1/models!)
    //   - Zero-regression solo c=1 fast path (full 262K ErgoPrefixCache + Block-2)
    //   - Instant mid-flight promotion to c=2..4 GPU-batched verify + shared 32-core ANE
    //   - Zero-copy shared-prefix fork when concurrent prompts share >= 64 prefix tokens
    //   - 100% 0-ULP bit-exact greedy parity with independent c=1 execution!
    // ========================================================================
    const PendingHttpReq = struct {
        fd: c_int,
        is_chat: bool,
        body: []u8, // owned by std.heap.c_allocator
    };

    const ErgoIntakeQueue = struct {
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        pending: std.ArrayList(PendingHttpReq) = .empty,
        wake_wr_fd: c_int,
        srv_fd: c_int,
        stop_flag: std.atomic.Value(bool) = .init(false),
        health_active_slots: u32 = 0,
        health_pinned_tokens: u32 = 0,
        health_cached_tokens: u32 = 0,
        server: *ServerEngine,

        fn deinit(q: *ErgoIntakeQueue) void {
            _ = std.c.pthread_mutex_lock(&q.mu);
            for (q.pending.items) |req| {
                _ = close(req.fd);
                std.heap.c_allocator.free(req.body);
            }
            q.pending.deinit(std.heap.c_allocator);
            _ = std.c.pthread_mutex_unlock(&q.mu);
            _ = std.c.pthread_mutex_destroy(&q.mu);
        }

        fn pushPending(q: *ErgoIntakeQueue, req: PendingHttpReq) void {
            _ = std.c.pthread_mutex_lock(&q.mu);
            q.pending.append(std.heap.c_allocator, req) catch {
                _ = std.c.pthread_mutex_unlock(&q.mu);
                sendError(req.fd, 503, "server_error", "request queue full");
                _ = close(req.fd);
                std.heap.c_allocator.free(req.body);
                return;
            };
            _ = std.c.pthread_mutex_unlock(&q.mu);
            const b = [1]u8{1};
            _ = write(q.wake_wr_fd, &b, 1);
        }

        fn hasPending(q: *ErgoIntakeQueue) bool {
            _ = std.c.pthread_mutex_lock(&q.mu);
            const has = (q.pending.items.len > 0);
            _ = std.c.pthread_mutex_unlock(&q.mu);
            return has;
        }

        fn popPending(q: *ErgoIntakeQueue) ?PendingHttpReq {
            _ = std.c.pthread_mutex_lock(&q.mu);
            defer _ = std.c.pthread_mutex_unlock(&q.mu);
            if (q.pending.items.len == 0) return null;
            return q.pending.orderedRemove(0);
        }

        fn updateHealth(q: *ErgoIntakeQueue, active_slots: u32, pinned: u32, cached: u32) void {
            _ = std.c.pthread_mutex_lock(&q.mu);
            q.health_active_slots = active_slots;
            q.health_pinned_tokens = pinned;
            q.health_cached_tokens = cached;
            _ = std.c.pthread_mutex_unlock(&q.mu);
        }
    };

    const ReaderConn = struct {
        fd: c_int,
        buf: std.ArrayList(u8) = .empty,
        header_end: ?usize = null,
        content_len: usize = 0,
        is_chunked: bool = false,
        last_active_ms: f64,

        fn closeAndFree(r: *ReaderConn) void {
            _ = close(r.fd);
            r.buf.deinit(std.heap.c_allocator);
        }
    };

    fn ergoHttpIntakeThread(q: *ErgoIntakeQueue) void {
        const ca = std.heap.c_allocator;
        const max_readers: usize = 32;
        var readers: [max_readers]?ReaderConn = @splat(null);
        defer {
            for (&readers) |*slot| {
                if (slot.*) |*r| r.closeAndFree();
            }
        }
        var pfds: [max_readers + 1]PollFd = undefined;
        var pfd_map: [max_readers]usize = undefined;
        var chunk: [8192]u8 = undefined;
        const one: c_int = 1;

        while (!q.stop_flag.load(.acquire)) {
            var n_pfds: u32 = 1;
            pfds[0] = .{ .fd = q.srv_fd, .events = POLLIN };
            for (readers, 0..) |r_opt, ri| {
                if (r_opt) |r| {
                    pfds[n_pfds] = .{ .fd = r.fd, .events = POLLIN };
                    pfd_map[n_pfds - 1] = ri;
                    n_pfds += 1;
                }
            }

            const pr = poll(&pfds, n_pfds, 50);
            const now = nowMs();

            if (pr > 0 and (pfds[0].revents & POLLIN) != 0) {
                // Accept all immediately queued connections into free reader slots
                while (true) {
                    var free_ri: ?usize = null;
                    for (readers, 0..) |r_opt, ri| {
                        if (r_opt == null) {
                            free_ri = ri;
                            break;
                        }
                    }
                    if (free_ri == null) break;
                    const cfd = accept(q.srv_fd, null, null);
                    if (cfd < 0) break;
                    _ = setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, @sizeOf(c_int));
                    _ = setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, @sizeOf(c_int));
                    setNonBlocking(cfd, true);
                    readers[free_ri.?] = .{ .fd = cfd, .last_active_ms = now };
                }
            }

            var pi: u32 = 1;
            while (pi < n_pfds) : (pi += 1) {
                const ri = pfd_map[pi - 1];
                var r = &(readers[ri] orelse continue);
                var drop_close = false;
                var complete = false;

                if ((pfds[pi].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0) {
                    while (true) {
                        const n = read(r.fd, &chunk, chunk.len);
                        if (n > 0) {
                            r.last_active_ms = now;
                            r.buf.appendSlice(ca, chunk[0..@intCast(n)]) catch {
                                drop_close = true;
                                break;
                            };
                            if (r.header_end == null) {
                                if (std.mem.indexOf(u8, r.buf.items, "\r\n\r\n")) |pos| {
                                    r.header_end = pos + 4;
                                    r.content_len = parseContentLength(r.buf.items[0..pos]);
                                    r.is_chunked = hasChunkedTransferEncoding(r.buf.items[0..pos]);
                                }
                            }
                            if (r.header_end) |he| {
                                if (r.is_chunked) {
                                    if (std.mem.indexOf(u8, r.buf.items[he..], "\r\n0\r\n\r\n") != null or
                                        std.mem.startsWith(u8, r.buf.items[he..], "0\r\n\r\n"))
                                    {
                                        complete = true;
                                        break;
                                    }
                                } else if (r.buf.items.len >= he + r.content_len) {
                                    complete = true;
                                    break;
                                }
                            }
                            if (r.buf.items.len > 32 * 1024 * 1024) {
                                sendError(r.fd, 400, "invalid_request_error", "request too large");
                                drop_close = true;
                                break;
                            }
                        } else if (n == 0) {
                            if (r.header_end != null) {
                                complete = true;
                            } else {
                                drop_close = true;
                            }
                            break;
                        } else {
                            if (std.c._errno().* == EAGAIN_DARWIN) break;
                            drop_close = true;
                            break;
                        }
                    }
                } else if (now - r.last_active_ms > 30_000.0) {
                    drop_close = true;
                }

                if (drop_close) {
                    r.closeAndFree();
                    readers[ri] = null;
                    continue;
                }
                if (!complete) continue;

                const fd = r.fd;
                setNonBlocking(fd, false);
                const he = r.header_end.?;
                const header_text = r.buf.items[0..he];
                const line_end = std.mem.indexOf(u8, header_text, "\r\n") orelse {
                    r.closeAndFree();
                    readers[ri] = null;
                    continue;
                };
                const first_line = header_text[0..line_end];
                var parts = std.mem.splitScalar(u8, first_line, ' ');
                const method = parts.next() orelse "";
                const raw_path = parts.next() orelse "";
                const path = if (std.mem.indexOfScalar(u8, raw_path, '?')) |qpos| raw_path[0..qpos] else raw_path;

                if (std.mem.eql(u8, method, "OPTIONS")) {
                    _ = writeAll(fd, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n");
                    r.closeAndFree();
                    readers[ri] = null;
                    continue;
                }
                if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
                    _ = std.c.pthread_mutex_lock(&q.mu);
                    const active_s = q.health_active_slots;
                    const queued_s = q.pending.items.len;
                    const pinned_toks = q.health_pinned_tokens;
                    const cached_max = q.health_cached_tokens;
                    _ = std.c.pthread_mutex_unlock(&q.mu);
                    const srv = q.server;
                    const kv_dtype: []const u8 = if (srv.model.ergo_kv_i8) "int8" else "bf16";
                    const txt = std.fmt.allocPrint(ca, "{{\"status\":\"ok\",\"engine\":\"tensorfold-mlx_tf\",\"version\":\"0.5.0\",\"device\":\"{s}\",\"arch\":\"{s}\",\"chat_style\":\"{s}\",\"vision\":{},\"m5_tensor_ops\":{},\"model\":\"{s}\",\"drafter\":\"{s}\",\"max_context\":{d},\"kv_cache\":\"{s}\",\"max_streams\":{d},\"max_ergo_slots\":{d},\"active_streams\":{d},\"queued_requests\":{d},\"pinned_prefix_tokens\":{d},\"cached_prefix_tokens\":{d}}}", .{
                        srv.ctx.deviceName(), @tagName(srv.model.c.arch), @tagName(srv.tok.chat_style), srv.vision != null, srv.ctx.has_tensor_ops, srv.model_name, @tagName(srv.draft_kind), srv.model.max_context, kv_dtype, srv.max_streams, srv.model.ergo_max_slots, active_s, queued_s, pinned_toks, cached_max,
                    }) catch null;
                    if (txt) |t| {
                        defer ca.free(t);
                        sendJson(fd, 200, t);
                    }
                    r.closeAndFree();
                    readers[ri] = null;
                    continue;
                }
                if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
                    const srv = q.server;
                    const txt = std.fmt.allocPrint(ca, "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"tensorfold\",\"arch\":\"{s}\",\"vision\":{},\"context_length\":{d}}}]}}", .{
                        srv.model_name, @tagName(srv.model.c.arch), srv.vision != null, srv.model.max_context,
                    }) catch null;
                    if (txt) |t| {
                        defer ca.free(t);
                        sendJson(fd, 200, t);
                    }
                    r.closeAndFree();
                    readers[ri] = null;
                    continue;
                }
                if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/chat/completions") or std.mem.eql(u8, path, "/v1/completions"))) {
                    const is_chat = std.mem.eql(u8, path, "/v1/chat/completions");
                    const body_owned: []u8 = if (r.is_chunked)
                        decodeChunkedBody(ca, r.buf.items[he..]) catch {
                            sendError(fd, 400, "invalid_request_error", "malformed chunked body");
                            r.closeAndFree();
                            readers[ri] = null;
                            continue;
                        }
                    else
                        ca.dupe(u8, r.buf.items[he..@min(r.buf.items.len, he + r.content_len)]) catch {
                            sendError(fd, 500, "internal_error", "out of memory");
                            r.closeAndFree();
                            readers[ri] = null;
                            continue;
                        };
                    r.buf.deinit(ca);
                    readers[ri] = null;
                    q.pushPending(.{ .fd = fd, .is_chat = is_chat, .body = body_owned });
                    continue;
                }
                if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/stream-parallel")) {
                    sendError(fd, 400, "invalid_request_error", "stream-parallel is currently supported on hybrid GDN and dense architectures; use concurrent /v1/chat/completions on Ergo");
                } else {
                    sendError(fd, 404, "not_found_error", "endpoint not found");
                }
                r.closeAndFree();
                readers[ri] = null;
            }
        }
    }

    const ParsedErgoReq = struct {
        fd: c_int,
        req_id: u64,
        is_chat: bool,
        stream: bool,
        include_usage: bool,
        enable_thinking: bool,
        max_tokens: usize,
        sampling: samp_mod.SamplingParams,
        has_penalties: bool,
        need_logits: bool,
        owned_stops: OwnedStopMatcher,
        prompt_ids: []u32,

        fn deinit(self: *ParsedErgoReq, a: std.mem.Allocator) void {
            self.owned_stops.deinit();
            a.free(self.prompt_ids);
        }
    };

    const ErgoSlot = struct {
        a: std.mem.Allocator,
        slot_id: u32,
        req_id: u64,
        fd: c_int,
        is_chat: bool,
        is_ergo_chat: bool,
        stream: bool,
        include_usage: bool,
        enable_thinking: bool,
        max_tokens: usize,
        sampling: samp_mod.SamplingParams,
        has_penalties: bool,
        need_logits: bool,
        can_speculate: bool,
        used_prefix_cache: bool = false,
        owned_stops: OwnedStopMatcher,
        prompt_ids: []u32,
        out_ids: std.ArrayList(u32) = .empty,
        running_text: std.ArrayList(u8) = .empty,
        counts: std.AutoHashMap(u32, u32),
        rng: samp_mod.Rng,
        sse_ctx: SseCtx,
        suffix: spec_mod.SuffixIndex,
        solo_suffix_len: usize = 0,
        batched_suffix_len: usize = 0,
        acc_sum: [ergo_dspark_mod.block_size]f64 = @splat(0),
        conf_sum: [ergo_dspark_mod.block_size]f64 = @splat(0),

        prefix_len: u32 = 0,
        suffix_base: u32 = 0,
        max_pos: u32 = 0,
        pos: u32 = 0,
        pending_tok: u32 = 0,
        cached_tokens: usize = 0,
        prefill_ms: f64 = 0.0,
        restore_ms: f64 = 0.0,
        decode_t0: f64 = 0.0,
        hit_stop_seq: bool = false,
        finished: bool = false,
        max_conc_seen: usize = 1,
        stats: spec_mod.SpecStats = .{},

        // Per-round transient batching state
        round_row_start: usize = 0,
        round_n_rows: usize = 0,
        round_k_draft: usize = 0,
        round_used_dspark: bool = false,
        round_draft: [32]u32 = @splat(0),
        round_confs: [ergo_dspark_mod.block_size]f32 = @splat(0),
        round_kept: [32]u32 = @splat(0),
        round_kept_len: usize = 0,

        fn deinit(s: *ErgoSlot) void {
            s.sse_ctx.deinit();
            s.out_ids.deinit(s.a);
            s.running_text.deinit(s.a);
            s.counts.deinit();
            s.suffix.deinit();
            s.owned_stops.deinit();
            s.a.free(s.prompt_ids);
        }

        fn emitToken(s: *ErgoSlot, tok: *Tokenizer, tok_id: u32) !bool {
            if (s.has_penalties) {
                const gop = try s.counts.getOrPut(tok_id);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
            try s.out_ids.append(s.a, tok_id);
            if (s.stream) SseCtx.emit(&s.sse_ctx, tok_id);
            s.stats.tokens_generated += 1;
            if (s.sse_ctx.hit_stop or isClientDisconnected(s.fd)) {
                s.hit_stop_seq = true;
                return false;
            }
            if (!s.stream and s.owned_stops.count > 0) {
                try s.running_text.appendSlice(s.a, tok.decodeToken(tok_id));
                if (s.owned_stops.asMatcher().findEarliest(s.running_text.items) != null) {
                    s.hit_stop_seq = true;
                    return false;
                }
            }
            return s.stats.tokens_generated < s.max_tokens;
        }
    };

    fn parseErgoPendingReq(self: *ServerEngine, raw_req: PendingHttpReq) !?ParsedErgoReq {
        defer std.heap.c_allocator.free(raw_req.body);
        const parsed = std.json.parseFromSlice(std.json.Value, self.a, raw_req.body, .{}) catch {
            sendError(raw_req.fd, 400, "invalid_request_error", "invalid JSON body");
            _ = close(raw_req.fd);
            return null;
        };
        defer parsed.deinit();
        if (parsed.value != .object) {
            sendError(raw_req.fd, 400, "invalid_request_error", "JSON body must be an object");
            _ = close(raw_req.fd);
            return null;
        }
        const obj = parsed.value.object;

        self.req_counter += 1;
        const req_id = self.req_counter;

        const max_tokens: usize = getJsonUsize(obj, "max_tokens", getJsonUsize(obj, "max_completion_tokens", 256));
        const stream = getJsonBool(obj, "stream", false);
        var include_usage = true;
        if (obj.get("stream_options")) |so| {
            if (so == .object) include_usage = getJsonBool(so.object, "include_usage", true);
        }
        var enable_thinking = (self.tok.chat_style == .ergo);
        if (obj.get("chat_template_kwargs")) |ctk| {
            if (ctk == .object) enable_thinking = getJsonBool(ctk.object, "enable_thinking", enable_thinking);
        }
        if (obj.get("reasoning_effort")) |rev| {
            if (rev == .string) {
                enable_thinking = !std.mem.eql(u8, rev.string, "none") and !std.mem.eql(u8, rev.string, "off");
            }
        }
        const rep_pen = getJsonF32(obj, "repetition_penalty", 1.0);
        const freq_pen = getJsonF32(obj, "frequency_penalty", 0.0);
        const pres_pen = getJsonF32(obj, "presence_penalty", 0.0);
        const has_penalties = (rep_pen != 1.0 and rep_pen > 0.0) or freq_pen != 0.0 or pres_pen != 0.0;

        const sampling = samp_mod.SamplingParams{
            .temperature = getJsonF32(obj, "temperature", 0.0),
            .top_p = getJsonF32(obj, "top_p", 1.0),
            .top_k = @intCast(getJsonUsize(obj, "top_k", 0)),
            .min_p = getJsonF32(obj, "min_p", 0.0),
            .seed = @intCast(getJsonUsize(obj, "seed", 42)),
            .repetition_penalty = if (rep_pen > 0.0) rep_pen else 1.0,
            .frequency_penalty = freq_pen,
            .presence_penalty = pres_pen,
        };
        const sm = StopMatcher.parse(obj);
        var owned_stops = try sm.cloneOwned(self.a);
        errdefer owned_stops.deinit();

        const prompt_ids: []u32 = if (raw_req.is_chat) blk: {
            const msgs_val = obj.get("messages") orelse {
                sendJson(raw_req.fd, 400, "{\"error\":\"missing messages\"}");
                _ = close(raw_req.fd);
                owned_stops.deinit();
                return null;
            };
            if (msgs_val != .array) {
                sendError(raw_req.fd, 400, "invalid_request_error", "messages must be an array");
                _ = close(raw_req.fd);
                owned_stops.deinit();
                return null;
            }
            const rendered = try renderErgoChatPrompt(self.a, msgs_val.array.items, obj.get("tools"), enable_thinking);
            defer self.a.free(rendered);
            break :blk try self.tok.encode(self.a, rendered);
        } else blk: {
            const p = obj.get("prompt") orelse {
                sendError(raw_req.fd, 400, "invalid_request_error", "missing prompt");
                _ = close(raw_req.fd);
                owned_stops.deinit();
                return null;
            };
            if (p != .string) {
                sendError(raw_req.fd, 400, "invalid_request_error", "prompt must be a string");
                _ = close(raw_req.fd);
                owned_stops.deinit();
                return null;
            }
            break :blk try self.tok.encode(self.a, p.string);
        };
        errdefer self.a.free(prompt_ids);

        if (prompt_ids.len == 0) {
            sendError(raw_req.fd, 400, "invalid_request_error", "empty prompt");
            _ = close(raw_req.fd);
            owned_stops.deinit();
            self.a.free(prompt_ids);
            return null;
        }
        if (prompt_ids.len >= self.model.max_context) {
            const msg = try std.fmt.allocPrint(self.a, "prompt length ({d} tokens) exceeds max_context ({d})", .{ prompt_ids.len, self.model.max_context });
            defer self.a.free(msg);
            sendError(raw_req.fd, 400, "invalid_request_error", msg);
            _ = close(raw_req.fd);
            owned_stops.deinit();
            self.a.free(prompt_ids);
            return null;
        }

        const avail_tokens: usize = @as(usize, self.model.max_context) - prompt_ids.len;
        const need_logits = (sampling.temperature > 1e-6) or has_penalties;
        return .{
            .fd = raw_req.fd,
            .req_id = req_id,
            .is_chat = raw_req.is_chat,
            .stream = stream,
            .include_usage = include_usage,
            .enable_thinking = enable_thinking,
            .max_tokens = @min(max_tokens, avail_tokens),
            .sampling = sampling,
            .has_penalties = has_penalties,
            .need_logits = need_logits,
            .owned_stops = owned_stops,
            .prompt_ids = prompt_ids,
        };
    }

    fn commonPrefixTokens(a_toks: []const u32, b_toks: []const u32) usize {
        const n = @min(a_toks.len, b_toks.len);
        var i: usize = 0;
        while (i < n and a_toks[i] == b_toks[i]) : (i += 1) {}
        return i;
    }

    fn finalizeErgoSlot(self: *ServerEngine, s: *ErgoSlot) void {
        defer _ = close(s.fd);
        s.stats.decode_ms = nowMs() - s.decode_t0;

        if (s.slot_id == 0 and s.used_prefix_cache) {
            if (self.ergo_cache) |*ec| {
                const dr_opt: ?*ergo_dspark_mod.ErgoDSpark = if (self.ergo_dspark_dec) |ed| ed.drafter else null;
                self.model.pos = s.pos;
                ec.commitGenerated(s.out_ids.items, dr_opt) catch {};
            }
        }

        var non_stream_tool_cnt: usize = 0;
        var ergo_reasoning: std.ArrayList(u8) = .empty;
        defer ergo_reasoning.deinit(self.a);
        var ergo_content: std.ArrayList(u8) = .empty;
        defer ergo_content.deinit(self.a);
        var ergo_tools_json: std.ArrayList(u8) = .empty;
        defer ergo_tools_json.deinit(self.a);

        if (!s.stream and s.is_ergo_chat) {
            var mode: ErgoOutMode = if (s.enable_thinking) .reasoning else .content;
            var tbuf: std.ArrayList(u8) = .empty;
            defer tbuf.deinit(self.a);
            for (s.out_ids.items) |tid| {
                if (tid == self.ergo_ctrl2) {
                    mode = .content;
                } else if (tid == self.ergo_ctrl3) {
                    tbuf.clearRetainingCapacity();
                    mode = .tool_call;
                } else if (tid == self.ergo_ctrl4) {
                    if (mode == .tool_call) {
                        const raw = std.mem.trim(u8, tbuf.items, " \t\r\n");
                        var one: std.ArrayList(u8) = .empty;
                        defer one.deinit(self.a);
                        if (formatErgoToolCallJson(self.a, &one, raw, s.req_id, non_stream_tool_cnt, false)) {
                            if (non_stream_tool_cnt > 0) ergo_tools_json.append(self.a, ',') catch {};
                            ergo_tools_json.appendSlice(self.a, one.items) catch {};
                            non_stream_tool_cnt += 1;
                        }
                    }
                    tbuf.clearRetainingCapacity();
                    mode = .content;
                } else if (tid == self.ergo_ctrl0 or tid == self.ergo_ctrl1 or tid == self.ergo_ctrl100) {
                    continue;
                } else {
                    const p = self.tok.decodeToken(tid);
                    switch (mode) {
                        .reasoning => ergo_reasoning.appendSlice(self.a, p) catch {},
                        .content => ergo_content.appendSlice(self.a, p) catch {},
                        .tool_call => tbuf.appendSlice(self.a, p) catch {},
                    }
                }
            }
        }

        const total_tool_calls = if (s.stream) s.sse_ctx.tool_call_count else non_stream_tool_cnt;
        const finish_reason: []const u8 = if (total_tool_calls > 0)
            "tool_calls"
        else if (s.hit_stop_seq or s.stats.tokens_generated < s.max_tokens)
            "stop"
        else
            "length";

        const rep_tps: f64 = if (s.stats.tokens_generated > 1 and s.stats.decode_ms >= 0.5) s.stats.tokPerSec() else 0.0;
        std.debug.print("[ergo #{d} slot={d} c={d}] prompt={d} cached={d} prefill={d:.1}ms restore={d:.1}ms gen={d} tok/s={d:.1} tok/rnd={d:.2} tools={d} think={} finish={s}\n", .{
            s.req_id, s.slot_id, s.max_conc_seen, s.prompt_ids.len, s.cached_tokens, s.prefill_ms, s.restore_ms, s.stats.tokens_generated, rep_tps, s.stats.avgTokensPerRound(), total_tool_calls, s.enable_thinking, finish_reason,
        });

        if (s.stream) {
            s.sse_ctx.flushRemainder();
            const obj_kind = if (s.is_chat) "chat.completion.chunk" else "text_completion";
            if (s.include_usage) {
                const done_chunk = std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1}}}}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason, s.prompt_ids.len, s.stats.tokens_generated, s.prompt_ids.len + s.stats.tokens_generated, s.cached_tokens, rep_tps,
                }) catch return;
                defer self.a.free(done_chunk);
                _ = writeAll(s.fd, done_chunk);
            } else {
                const done_chunk = std.fmt.allocPrint(self.a, "data: {{\"id\":\"mlx_tf\",\"object\":\"{s}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{s}\"}}]}}\n\ndata: [DONE]\n\n", .{
                    obj_kind, finish_reason,
                }) catch return;
                defer self.a.free(done_chunk);
                _ = writeAll(s.fd, done_chunk);
            }
            return;
        }

        var text_buf: std.ArrayList(u8) = .empty;
        defer text_buf.deinit(self.a);
        if (!s.is_ergo_chat) {
            for (s.out_ids.items) |tid| text_buf.appendSlice(self.a, self.tok.decodeToken(tid)) catch {};
        }
        var final_text = if (s.is_ergo_chat) ergo_content.items else text_buf.items;
        if (s.owned_stops.count > 0) {
            if (s.owned_stops.asMatcher().findEarliest(final_text)) |pos| final_text = final_text[0..pos];
        }

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.a);
        if (s.is_chat) {
            json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"chat.completion\",\"model\":\"") catch return;
            appendJsonEscaped(self.a, &json_buf, self.model_name) catch return;
            json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"") catch return;
            appendJsonEscaped(self.a, &json_buf, final_text) catch return;
            json_buf.append(self.a, '"') catch return;
            if (s.is_ergo_chat and ergo_reasoning.items.len > 0) {
                json_buf.appendSlice(self.a, ",\"reasoning_content\":\"") catch return;
                appendJsonEscaped(self.a, &json_buf, ergo_reasoning.items) catch return;
                json_buf.append(self.a, '"') catch return;
            }
            if (s.is_ergo_chat and non_stream_tool_cnt > 0) {
                json_buf.appendSlice(self.a, ",\"tool_calls\":[") catch return;
                json_buf.appendSlice(self.a, ergo_tools_json.items) catch return;
                json_buf.append(self.a, ']') catch return;
            }
            json_buf.appendSlice(self.a, "},\"finish_reason\":\"") catch return;
            json_buf.appendSlice(self.a, finish_reason) catch return;
            json_buf.appendSlice(self.a, "\"}]") catch return;
        } else {
            json_buf.appendSlice(self.a, "{\"id\":\"mlx_tf\",\"object\":\"text_completion\",\"model\":\"") catch return;
            appendJsonEscaped(self.a, &json_buf, self.model_name) catch return;
            json_buf.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":\"") catch return;
            appendJsonEscaped(self.a, &json_buf, final_text) catch return;
            json_buf.appendSlice(self.a, "\",\"finish_reason\":\"") catch return;
            json_buf.appendSlice(self.a, finish_reason) catch return;
            json_buf.appendSlice(self.a, "\"}]") catch return;
        }
        const usage = std.fmt.allocPrint(self.a, ",\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}},\"tok_per_sec\":{d:.1},\"tok_per_round\":{d:.2}}}}}", .{
            s.prompt_ids.len, s.stats.tokens_generated, s.prompt_ids.len + s.stats.tokens_generated, s.cached_tokens, rep_tps, s.stats.avgTokensPerRound(),
        }) catch return;
        defer self.a.free(usage);
        json_buf.appendSlice(self.a, usage) catch return;
        sendJson(s.fd, 200, json_buf.items);
    }

    fn startErgoSlot(
        self: *ServerEngine,
        slot_id: u32,
        req: ParsedErgoReq,
        slots: *[model_mod.max_ergo_slots]?ErgoSlot,
        shared_pin_len: u32,
    ) !bool {
        const dr_opt: ?*ergo_dspark_mod.ErgoDSpark = if (self.ergo_dspark_dec) |ed| ed.drafter else null;
        if (dr_opt) |dr| {
            // Ensure any pending Slot-0 ANE rows are safely written before prefill overwrites ane_kv_out_buf!
            try dr.flushAnePending();
        }

        const slot_cap = self.model.ergo_slot_cap;
        const is_ergo_chat = req.is_chat and (self.tok.chat_style == .ergo);
        const can_spec = (self.ergo_dspark_dec != null and !req.need_logits and req.owned_stops.count == 0);

        var slot = ErgoSlot{
            .a = self.a,
            .slot_id = slot_id,
            .req_id = req.req_id,
            .fd = req.fd,
            .is_chat = req.is_chat,
            .is_ergo_chat = is_ergo_chat,
            .stream = req.stream,
            .include_usage = req.include_usage,
            .enable_thinking = req.enable_thinking,
            .max_tokens = req.max_tokens,
            .sampling = req.sampling,
            .has_penalties = req.has_penalties,
            .need_logits = req.need_logits,
            .can_speculate = can_spec,
            .owned_stops = req.owned_stops,
            .prompt_ids = req.prompt_ids,
            .counts = std.AutoHashMap(u32, u32).init(self.a),
            .rng = samp_mod.Rng.init(req.sampling.seed),
            .sse_ctx = .{
                .a = self.a,
                .fd = req.fd,
                .tok = self.tok,
                .model_name = self.model_name,
                .is_chat = req.is_chat,
                .is_ergo_chat = is_ergo_chat,
                .req_id = req.req_id,
                .ctrl0 = self.ergo_ctrl0,
                .ctrl1 = self.ergo_ctrl1,
                .ctrl2 = self.ergo_ctrl2,
                .ctrl3 = self.ergo_ctrl3,
                .ctrl4 = self.ergo_ctrl4,
                .ctrl100 = self.ergo_ctrl100,
                .ergo_mode = if (is_ergo_chat and req.enable_thinking) .reasoning else .content,
                .stops = req.owned_stops.asMatcher(),
            },
            .suffix = try spec_mod.SuffixIndex.init(self.a),
            .suffix_base = self.model.ergoSuffixBase(slot_id),
            .max_pos = if (slot_id == 0) self.model.max_context else slot_cap,
        };
        var moved = false;
        errdefer if (!moved) {
            slot.deinit();
            _ = close(req.fd);
        };

        if (slot.has_penalties) {
            for (slot.prompt_ids) |pid| {
                const gop = try slot.counts.getOrPut(pid);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }
        try slot.suffix.appendSlice(slot.prompt_ids);
        slot.batched_suffix_len = slot.prompt_ids.len;

        // Prefill Slot `slot_id`
        const tp0 = nowMs();
        var next_tok: u32 = 0;
        if (slot_id == 0) {
            if (self.ergo_cache != null and shared_pin_len == 0) {
                const pr = try self.ergo_cache.?.prefillCached(slot.prompt_ids, dr_opt, 8192, slot.need_logits);
                slot.cached_tokens = pr.cached_tokens;
                slot.prefill_ms = pr.prefill_ms;
                slot.restore_ms = pr.restore_ms;
                slot.pos = self.model.pos;
                slot.used_prefix_cache = true;
                next_tok = pr.next_tok;
            } else {
                if (dr_opt) |dr| dr.resetSlot(0);
                var off: usize = 0;
                while (off < slot.prompt_ids.len) {
                    const n: u32 = @intCast(@min(slot.prompt_ids.len - off, @min(@as(usize, 8192), self.model.max_rows)));
                    const is_last = (off + n == slot.prompt_ids.len);
                    next_tok = try self.model.prefillErgoSlotChunk(0, @intCast(off), 0, slot.prompt_ids[off..][0..n], is_last);
                    if (dr_opt) |dr| try dr.absorbSlotContiguous(0, n);
                    off += n;
                }
                slot.pos = @intCast(slot.prompt_ids.len);
                self.model.pos = slot.pos;
                slot.prefill_ms = nowMs() - tp0;
            }
        } else {
            // Check zero-copy shared-prefix fork from live Slot 0 (snaps to <ctrl100> turn boundary when >= 32,
            // covering Ergo's 40-token default system prompt for both ~50% faster prefill and 100% c=1 parity!)
            var fork_lcp: u32 = 0;
            if (slots[0]) |*s0| {
                const raw_lcp = commonPrefixTokens(s0.prompt_ids, slot.prompt_ids);
                var lcp = raw_lcp;
                if (self.ergo_ctrl100 != 0xFFFFFFFF and raw_lcp >= 32) {
                    var snapped: usize = 0;
                    var j: usize = raw_lcp;
                    while (j > 0) {
                        j -= 1;
                        if (slot.prompt_ids[j] == self.ergo_ctrl100) {
                            snapped = j + 1;
                            break;
                        }
                    }
                    if (snapped >= 32) lcp = snapped;
                }
                if (lcp >= 32 and lcp < slot.prompt_ids.len and lcp <= slot_cap and s0.pos >= lcp) {
                    const dr_ok = if (dr_opt) |dr| (dr.slotCursor(0).ctx_end >= lcp and dr.slotCursor(0).ctx_begin <= lcp) else true;
                    if (dr_ok) fork_lcp = @intCast(lcp);
                }
            }
            if (fork_lcp > 0) {
                const tr0 = nowMs();
                try self.model.copyErgoLocalRingSlot(0, slot_id, fork_lcp);
                const dr_copied = if (dr_opt) |dr| dr.copyPrefixKvToSlot(0, slot_id, fork_lcp) else true;
                if (dr_copied) {
                    slot.prefix_len = fork_lcp;
                    slot.cached_tokens = fork_lcp;
                    slot.restore_ms = nowMs() - tr0;
                    const tpf0 = nowMs();
                    var off: usize = fork_lcp;
                    while (off < slot.prompt_ids.len) {
                        const cap_chunk: usize = if (slot.prompt_ids.len <= self.model.ergo_kv_deq_max_seq) 512 else 32;
                        const n: u32 = @intCast(@min(slot.prompt_ids.len - off, cap_chunk));
                        const is_last = (off + n == slot.prompt_ids.len);
                        next_tok = try self.model.prefillErgoSlotChunk(slot_id, @intCast(off), fork_lcp, slot.prompt_ids[off..][0..n], is_last);
                        if (dr_opt) |dr| try dr.absorbSlotContiguous(slot_id, n);
                        off += n;
                    }
                    slot.pos = @intCast(slot.prompt_ids.len);
                    slot.prefill_ms = nowMs() - tpf0;
                } else {
                    fork_lcp = 0;
                }
            }
            if (fork_lcp == 0) {
                if (dr_opt) |dr| dr.resetSlot(slot_id);
                var off: usize = 0;
                while (off < slot.prompt_ids.len) {
                    const n: u32 = @intCast(@min(slot.prompt_ids.len - off, 512));
                    const is_last = (off + n == slot.prompt_ids.len);
                    next_tok = try self.model.prefillErgoSlotChunk(slot_id, @intCast(off), 0, slot.prompt_ids[off..][0..n], is_last);
                    if (dr_opt) |dr| try dr.absorbSlotContiguous(slot_id, n);
                    off += n;
                }
                slot.pos = @intCast(slot.prompt_ids.len);
                slot.prefill_ms = nowMs() - tp0;
            }
        }

        if (slot.need_logits) {
            next_tok = try self.model.sampleRowWithPenalties(0, slot.sampling, &slot.rng, if (slot.has_penalties) &slot.counts else null);
        }

        if (slot.stream) {
            _ = writeAll(slot.fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
        }
        slot.decode_t0 = nowMs();

        if (slot.max_tokens == 0 or self.model.c.isEos(next_tok)) {
            moved = true;
            self.finalizeErgoSlot(&slot);
            slot.deinit();
            return false;
        }

        // Move slot into fixed array BEFORE emitting so &slots[slot_id].?.sse_ctx has stable address!
        slots[slot_id] = slot;
        moved = true;
        const sp = &slots[slot_id].?;
        const keep_going = sp.emitToken(self.tok, next_tok) catch |err| {
            _ = close(sp.fd);
            sp.deinit();
            slots[slot_id] = null;
            return err;
        };
        sp.pending_tok = next_tok;
        if (!keep_going) {
            self.finalizeErgoSlot(sp);
            sp.deinit();
            slots[slot_id] = null;
            return false;
        }
        return true;
    }

    fn intakeHasPendingCb(raw: ?*anyopaque) bool {
        const q: *ErgoIntakeQueue = @ptrCast(@alignCast(raw.?));
        return q.hasPending();
    }

    fn serveErgoContinuous(self: *ServerEngine, srv_fd: c_int, initial_keepalive_ms: f64) !void {
        setNonBlocking(srv_fd, true);
        var wake_pipe: [2]c_int = undefined;
        if (std.c.pipe(&wake_pipe) != 0) return error.PipeFailed;
        defer {
            _ = close(wake_pipe[0]);
            _ = close(wake_pipe[1]);
        }
        setNonBlocking(wake_pipe[0], true);
        setNonBlocking(wake_pipe[1], true);

        var intake = ErgoIntakeQueue{
            .wake_wr_fd = wake_pipe[1],
            .srv_fd = srv_fd,
            .server = self,
        };
        defer intake.deinit();

        const intake_thread = try std.Thread.spawn(.{}, ergoHttpIntakeThread, .{&intake});
        defer {
            intake.stop_flag.store(true, .release);
            intake_thread.join();
        }

        const n_slots: usize = @min(@as(usize, self.model.ergo_max_slots), model_mod.max_ergo_slots);
        const slot_cap: u32 = self.model.ergo_slot_cap;
        const use_keepalive = self.ctx.has_metal4;
        var last_keepalive_ms = initial_keepalive_ms;

        std.debug.print("Ergo continuous-batching scheduler active (slots={d}, slot_cap={d}, solo_max_context={d})\n", .{
            n_slots, slot_cap, self.model.max_context,
        });

        var slots: [model_mod.max_ergo_slots]?ErgoSlot = @splat(null);
        defer {
            for (&slots) |*so| {
                if (so.*) |*s| {
                    _ = close(s.fd);
                    s.deinit();
                }
            }
        }
        var deferred_giant: ?ParsedErgoReq = null;
        defer if (deferred_giant) |*dg| {
            _ = close(dg.fd);
            dg.deinit(self.a);
        };

        var drain_buf: [64]u8 = undefined;
        var batch_toks: [32]u32 = undefined;
        var batch_pos: [32]u32 = undefined;
        var batch_kv_slots: [32]u32 = undefined;
        var batch_descs: [32]model_mod.ErgoRowKvDesc = undefined;
        var batch_commits: [model_mod.max_ergo_slots]ergo_dspark_mod.BatchAneCommit = undefined;

        while (true) {
            // Drain wake pipe
            while (read(wake_pipe[0], &drain_buf, drain_buf.len) > 0) {}

            // 1. Admit pending requests into free slots (prefer Slot 0 when unpinned, else Slots 1..3)
            while (true) {
                var active_cnt: usize = 0;
                var slot0_giant = false;
                var shared_pin_len: u32 = 0;
                for (0..n_slots) |si| {
                    if (slots[si]) |*s| {
                        active_cnt += 1;
                        if (si == 0 and s.pos >= slot_cap) slot0_giant = true;
                        if (si > 0 and s.prefix_len > shared_pin_len) shared_pin_len = s.prefix_len;
                    }
                }
                if (slot0_giant) break;

                // Admit deferred >64K giant request as soon as the GPU is completely idle
                if (deferred_giant != null) {
                    if (active_cnt == 0) {
                        const dg = deferred_giant.?;
                        deferred_giant = null;
                        _ = self.startErgoSlot(0, dg, &slots, 0) catch |err| {
                            std.debug.print("Ergo giant request error: {}\n", .{err});
                        };
                        continue;
                    }
                    break;
                }

                // Choose next free slot without clobbering any active forked shared prefix in Slot 0
                var free_slot: ?u32 = null;
                if (slots[0] == null and shared_pin_len == 0) {
                    free_slot = 0;
                } else {
                    for (1..n_slots) |si| {
                        if (slots[si] == null) {
                            free_slot = @intCast(si);
                            break;
                        }
                    }
                }
                if (free_slot == null) break;

                const raw_req = intake.popPending() orelse break;
                const parsed_opt = self.parseErgoPendingReq(raw_req) catch |err| {
                    std.debug.print("Ergo HTTP parse error: {}\n", .{err});
                    continue;
                };
                const parsed_req = parsed_opt orelse continue;

                // If a giant (>64K) prompt arrives while another stream is active, defer until solo Slot 0 is free
                if (parsed_req.prompt_ids.len >= slot_cap and (active_cnt > 0 or free_slot.? != 0)) {
                    deferred_giant = parsed_req;
                    break;
                }

                const target_slot: u32 = if (parsed_req.prompt_ids.len >= slot_cap) 0 else free_slot.?;
                const pinned_now: u32 = if (self.ergo_cache) |*ec| ec.pinnedTokens() else 0;
                const cached_now: u32 = if (self.ergo_cache) |*ec| ec.maxCachedTokens() else 0;
                intake.updateHealth(@intCast(active_cnt + 1), pinned_now, cached_now);
                _ = self.startErgoSlot(target_slot, parsed_req, &slots, shared_pin_len) catch |err| {
                    std.debug.print("Ergo slot start error: {}\n", .{err});
                };
            }

            // Recompute active count & update max_conc_seen + /health counters
            var active_cnt: usize = 0;
            for (0..n_slots) |si| {
                if (slots[si] != null) active_cnt += 1;
            }
            for (0..n_slots) |si| {
                if (slots[si]) |*s| {
                    if (active_cnt > s.max_conc_seen) s.max_conc_seen = active_cnt;
                }
            }
            const pinned_toks: u32 = if (self.ergo_cache) |*ec| ec.pinnedTokens() else 0;
            const cached_max: u32 = if (self.ergo_cache) |*ec| ec.maxCachedTokens() else 0;
            intake.updateHealth(@intCast(active_cnt), pinned_toks, cached_max);

            // 2. Idle sleep on wake pipe (with 900 ms Metal 4 residency keepalive)
            if (active_cnt == 0) {
                var wpfd = [1]PollFd{.{ .fd = wake_pipe[0], .events = POLLIN }};
                _ = poll(&wpfd, 1, 900);
                if (use_keepalive and nowMs() - last_keepalive_ms >= 900.0) {
                    self.model.keepResidencyWarm();
                    last_keepalive_ms = nowMs();
                }
                continue;
            }
            last_keepalive_ms = nowMs();

            // 3. Zero-regression solo c=1 speculative fast path on Slot 0!
            //    Runs full ErgoDSparkDecoder (Block-2 k=16, SuffixIndex copy fast-path, EMA, 262K ctx),
            //    yielding cleanly at the next round boundary (<120 ms) if a 2nd HTTP request arrives!
            if (active_cnt == 1 and slots[0] != null and slots[0].?.can_speculate and
                self.ergo_dspark_dec != null and !intake.hasPending() and deferred_giant == null)
            {
                const ed = self.ergo_dspark_dec.?;
                const s0 = &slots[0].?;
                self.model.pos = s0.pos;

                // Keep ErgoDSparkDecoder's SuffixIndex synced with Slot 0 (handles seamless c=1 -> c=2 -> c=1 transitions!)
                if (s0.solo_suffix_len == 0) {
                    try ed.resetSession(s0.prompt_ids);
                    const committed_gen = s0.pos -| @as(u32, @intCast(s0.prompt_ids.len));
                    const take_gen = @min(@as(usize, committed_gen), s0.out_ids.items.len);
                    if (take_gen > 0) try ed.suffix.appendSlice(s0.out_ids.items[0..take_gen]);
                    s0.solo_suffix_len = s0.pos;
                } else if (s0.pos > s0.solo_suffix_len) {
                    const prev_gen = s0.solo_suffix_len -| s0.prompt_ids.len;
                    const cur_gen = s0.pos -| @as(u32, @intCast(s0.prompt_ids.len));
                    const end_gen = @min(@as(usize, cur_gen), s0.out_ids.items.len);
                    if (end_gen > prev_gen) try ed.suffix.appendSlice(s0.out_ids.items[prev_gen..end_gen]);
                    s0.solo_suffix_len = s0.pos;
                }

                const cb: ?*const fn (?*anyopaque, u32) void = if (s0.stream) SseCtx.emit else null;
                const stop_cb: ?*const fn (?*anyopaque) bool = SseCtx.shouldStop;
                const finished = try ed.runSoloRounds(
                    &s0.pending_tok,
                    &s0.stats,
                    s0.max_tokens,
                    true,
                    &s0.out_ids,
                    self.a,
                    cb,
                    stop_cb,
                    &s0.sse_ctx,
                    intakeHasPendingCb,
                    &intake,
                );
                s0.pos = self.model.pos;
                s0.solo_suffix_len = s0.pos;
                if (s0.sse_ctx.hit_stop) s0.hit_stop_seq = true;

                if (finished) {
                    self.finalizeErgoSlot(s0);
                    s0.deinit();
                    slots[0] = null;
                }
                continue;
            }

            // 4. True GPU-Batched Multi-Slot Round (c = 1..4 active streams simultaneously!)
            const dr_opt: ?*ergo_dspark_mod.ErgoDSpark = if (self.ergo_dspark_dec) |ed| ed.drafter else null;
            if (dr_opt) |dr| {
                // Flush any pending Slot-0 ANE rows from a prior solo round before drafting
                try dr.flushAnePending();
            }

            // With on-load W8 dense (w8_nax_sk4_32x64_k2048_nt), dense weights are read STRICTLY ONCE up to M=32!
            const per_slot_row_cap: usize = @min(@as(usize, 9), @max(@as(usize, 1), @as(usize, 32) / active_cnt));
            var batch_rows: usize = 0;

            for (0..n_slots) |si| {
                const s = &(slots[si] orelse continue);
                const rem_budget = s.max_tokens -| s.stats.tokens_generated;
                const eff_max_pos: u32 = if (active_cnt > 1) @min(s.max_pos, slot_cap) else s.max_pos;
                const ctx_room: usize = if (s.pos < eff_max_pos) @intCast(eff_max_pos - s.pos) else 0;
                if (rem_budget == 0 or ctx_room == 0 or s.sse_ctx.hit_stop or isClientDisconnected(s.fd)) {
                    s.finished = true;
                    s.round_n_rows = 0;
                    continue;
                }

                // Keep slot's own SuffixIndex synced if Slot 0 previously ran solo rounds
                if (s.pos > s.batched_suffix_len) {
                    const prev_gen = s.batched_suffix_len -| s.prompt_ids.len;
                    const cur_gen = s.pos -| @as(u32, @intCast(s.prompt_ids.len));
                    const end_gen = @min(@as(usize, cur_gen), s.out_ids.items.len);
                    if (end_gen > prev_gen) try s.suffix.appendSlice(s.out_ids.items[prev_gen..end_gen]);
                    s.batched_suffix_len = s.pos;
                }

                var k_draft: usize = 0;
                s.round_used_dspark = false;
                if (s.can_speculate and dr_opt != null) {
                    const max_k = @min(
                        per_slot_row_cap - 1,
                        @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0),
                    );
                    if (max_k > 0) {
                        const copy_prop = s.suffix.propose(s.pending_tok, max_k);
                        if (copy_prop.match_len >= 8 and copy_prop.len >= 4) {
                            k_draft = copy_prop.len;
                            @memcpy(s.round_draft[0..k_draft], copy_prop.tokens[0..k_draft]);
                        } else {
                            const prop = try dr_opt.?.proposeSlot(s.slot_id, s.pending_tok);
                            const dk = ergo_dspark_mod.ErgoDSpark.chooseBatchedDraftLen(
                                prop,
                                @min(max_k, ergo_dspark_mod.block_size),
                                active_cnt,
                                &s.acc_sum,
                                &s.conf_sum,
                            );
                            k_draft = dk;
                            if (dk > 0) {
                                @memcpy(s.round_draft[0..dk], prop.tokens[0..dk]);
                                for (0..ergo_dspark_mod.block_size) |bi| s.round_confs[bi] = prop.confs[bi];
                                s.round_used_dspark = true;
                            }
                        }
                    }
                }

                const n_rows_s = 1 + k_draft;
                s.round_row_start = batch_rows;
                s.round_n_rows = n_rows_s;
                s.round_k_draft = k_draft;
                s.round_kept_len = 0;

                const local_base = self.model.ergoLocalBase(s.slot_id);
                const local_ring = self.model.ergoLocalRing(s.slot_id);
                for (0..n_rows_s) |j| {
                    const r = batch_rows + j;
                    const p: u32 = s.pos + @as(u32, @intCast(j));
                    const sl: u32 = p + 1;
                    batch_toks[r] = if (j == 0) s.pending_tok else s.round_draft[j - 1];
                    batch_pos[r] = p;
                    batch_kv_slots[r] = Model.ergoPhysGlobalSlot(p, s.prefix_len, s.suffix_base);
                    batch_descs[r] = .{
                        .prefix_len = s.prefix_len,
                        .suffix_base = s.suffix_base,
                        .local_base = local_base,
                        .seq_len = sl,
                        .local_ring = local_ring,
                        .split_chunk = Model.ergoSplitChunk(sl),
                    };
                }
                batch_rows += n_rows_s;
            }

            if (batch_rows > 0) {
                // ONE single batched GPU forward pass + ONE shared 32-core Dual-Die ANE pass across ALL active slots!
                const picks = try self.model.forwardErgoBatch(
                    batch_toks[0..batch_rows],
                    batch_pos[0..batch_rows],
                    batch_kv_slots[0..batch_rows],
                    batch_descs[0..batch_rows],
                );

                var n_commits: usize = 0;
                for (0..n_slots) |si| {
                    const s = &(slots[si] orelse continue);
                    if (s.round_n_rows == 0) continue;

                    s.stats.rounds += 1;
                    const r0 = s.round_row_start;
                    const k_draft = s.round_k_draft;

                    if (k_draft == 0) {
                        const emitted = if (s.need_logits)
                            try self.model.sampleRowWithPenalties(r0, s.sampling, &s.rng, if (s.has_penalties) &s.counts else null)
                        else
                            picks[r0];

                        try s.suffix.append(s.pending_tok);
                        s.pos += 1;
                        s.batched_suffix_len = s.pos;
                        if (s.slot_id == 0) self.model.pos = s.pos;
                        s.round_kept[0] = @intCast(r0);
                        s.round_kept_len = 1;
                        batch_commits[n_commits] = .{ .slot_id = s.slot_id, .rows = s.round_kept[0..1] };
                        n_commits += 1;

                        if (self.model.c.isEos(emitted)) {
                            s.finished = true;
                        } else {
                            const keep_going = try s.emitToken(self.tok, emitted);
                            s.pending_tok = emitted;
                            if (!keep_going) s.finished = true;
                        }
                    } else {
                        s.stats.spec_rounds += 1;
                        s.stats.drafts_proposed += k_draft;

                        var accepted: usize = 0;
                        var hit_done = false;
                        var next_pending = picks[r0];
                        s.round_kept[0] = @intCast(r0);
                        try s.suffix.append(s.pending_tok);

                        for (0..k_draft) |i| {
                            const emitted = picks[r0 + i];
                            const matched = (emitted == s.round_draft[i]);
                            if (s.round_used_dspark and i < ergo_dspark_mod.block_size) {
                                s.conf_sum[i] += s.round_confs[i];
                                if (matched) s.acc_sum[i] += 1.0;
                            }
                            if (self.model.c.isEos(emitted)) {
                                hit_done = true;
                                break;
                            }
                            const keep_going = try s.emitToken(self.tok, emitted);
                            if (!keep_going) {
                                hit_done = true;
                                break;
                            }
                            if (matched) {
                                accepted += 1;
                                s.round_kept[accepted] = @intCast(r0 + i + 1);
                                try s.suffix.append(emitted);
                                next_pending = picks[r0 + i + 1];
                            } else {
                                next_pending = emitted;
                                break;
                            }
                        }
                        if (!hit_done and accepted == k_draft and s.stats.tokens_generated < s.max_tokens) {
                            const bonus = picks[r0 + k_draft];
                            if (self.model.c.isEos(bonus)) {
                                hit_done = true;
                            } else {
                                const keep_going = try s.emitToken(self.tok, bonus);
                                next_pending = bonus;
                                if (!keep_going) hit_done = true;
                            }
                        }

                        s.stats.drafts_accepted += accepted;
                        s.pos += @intCast(1 + accepted);
                        s.batched_suffix_len = s.pos;
                        if (s.slot_id == 0) self.model.pos = s.pos;
                        s.round_kept_len = 1 + accepted;
                        batch_commits[n_commits] = .{ .slot_id = s.slot_id, .rows = s.round_kept[0..s.round_kept_len] };
                        n_commits += 1;
                        s.pending_tok = next_pending;
                        if (hit_done) s.finished = true;
                    }
                }

                // Commit ALL active slots' accepted ANE rows into their 5-layer DSpark KV rings in ONE GPU CB!
                if (dr_opt) |dr| {
                    try dr.commitBatchAccepted(@intCast(batch_rows), batch_commits[0..n_commits]);
                }
            }

            // 5. Finalize and release any completed slots immediately
            for (0..n_slots) |si| {
                if (slots[si]) |*s| {
                    if (s.finished) {
                        self.finalizeErgoSlot(s);
                        s.deinit();
                        slots[si] = null;
                    }
                }
            }
        }
    }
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

fn writeAll(fd: c_int, data: []const u8) bool {
    var off: usize = 0;
    while (off < data.len) {
        const n = write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return false;
        off += @intCast(n);
    }
    return true;
}

fn sendError(fd: c_int, status: u16, err_type: []const u8, msg: []const u8) void {
    var buf: [512]u8 = undefined;
    const body = std.fmt.bufPrint(&buf, "{{\"error\":{{\"message\":\"{s}\",\"type\":\"{s}\"}}}}", .{ msg, err_type }) catch
        "{\"error\":{\"message\":\"request error\",\"type\":\"invalid_request_error\"}}";
    sendJson(fd, status, body);
}

fn sendJson(fd: c_int, status: u16, body: []const u8) void {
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

fn appendJsonEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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

fn getJsonUsize(obj: std.json.ObjectMap, key: []const u8, fallback: usize) usize {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else fallback,
        else => fallback,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => fallback,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}

fn hasChunkedTransferEncoding(headers: []const u8) bool {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 18 and std.ascii.eqlIgnoreCase(line[0..18], "transfer-encoding:")) {
            const val = std.mem.trim(u8, line[18..], " \t");
            if (val.len >= 7) {
                for (0..val.len - 6) |i| {
                    if (std.ascii.eqlIgnoreCase(val[i .. i + 7], "chunked")) return true;
                }
            }
        }
    }
    return false;
}

fn decodeChunkedBody(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var pos: usize = 0;
    while (pos < raw.len) {
        const crlf = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse break;
        var sz_str = std.mem.trim(u8, raw[pos..crlf], " \t");
        if (std.mem.indexOfScalar(u8, sz_str, ';')) |semi| sz_str = sz_str[0..semi];
        const sz = std.fmt.parseInt(usize, sz_str, 16) catch break;
        pos = crlf + 2;
        if (sz == 0) break;
        const end = @min(pos + sz, raw.len);
        try out.appendSlice(a, raw[pos..end]);
        pos = @min(end + 2, raw.len);
    }
    return out.toOwnedSlice(a);
}

fn appendJsonValue(a: std.mem.Allocator, out: *std.ArrayList(u8), val: std.json.Value) !void {
    switch (val) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| {
            var buf: [32]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable);
        },
        .float => |f| {
            var buf: [64]u8 = undefined;
            try out.appendSlice(a, std.fmt.bufPrint(&buf, "{d}", .{f}) catch unreachable);
        },
        .number_string => |s| try out.appendSlice(a, s),
        .string => |s| {
            try out.append(a, '"');
            try appendJsonEscaped(a, out, s);
            try out.append(a, '"');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(a, ',');
                try appendJsonValue(a, out, item);
            }
            try out.append(a, ']');
        },
        .object => |map| {
            try out.append(a, '{');
            var it = map.iterator();
            var first = true;
            while (it.next()) |entry| {
                if (!first) try out.append(a, ',');
                first = false;
                try out.append(a, '"');
                try appendJsonEscaped(a, out, entry.key_ptr.*);
                try out.appendSlice(a, "\":");
                try appendJsonValue(a, out, entry.value_ptr.*);
            }
            try out.append(a, '}');
        },
    }
}

fn appendErgoTextOf(a: std.mem.Allocator, out: *std.ArrayList(u8), val_opt: ?std.json.Value) !void {
    const val = val_opt orelse return;
    switch (val) {
        .string => |s| try out.appendSlice(a, s),
        .array => |arr| {
            for (arr.items) |part| {
                switch (part) {
                    .string => |s| try out.appendSlice(a, s),
                    .object => |po| {
                        if (po.get("text")) |tv| {
                            if (tv == .string) try out.appendSlice(a, tv.string);
                        }
                    },
                    else => {},
                }
            }
        },
        else => {},
    }
}

fn appendErgoToolDefinitions(a: std.mem.Allocator, out: *std.ArrayList(u8), tools_arr: []const std.json.Value) !void {
    if (tools_arr.len == 0) return;
    try out.appendSlice(a, "\nThe tool definition is:\n\n```json\n[");
    var emitted: usize = 0;
    for (tools_arr) |tool| {
        if (tool != .object) continue;
        const fn_val = tool.object.get("function") orelse continue;
        if (fn_val != .object) continue;
        const fo = fn_val.object;
        const name_v = fo.get("name") orelse continue;
        if (name_v != .string) continue;
        const desc: []const u8 = if (fo.get("description")) |dv| (if (dv == .string) dv.string else "") else "";

        if (emitted > 0) try out.append(a, ',');
        emitted += 1;
        try out.appendSlice(a, "{\"type\":\"function\",\"function\":{\"name\":\"");
        try appendJsonEscaped(a, out, name_v.string);
        try out.appendSlice(a, "\",\"description\":\"");
        try appendJsonEscaped(a, out, desc);
        try out.appendSlice(a, "\",\"parameters\":{");

        var first_k = true;
        if (fo.get("parameters")) |pv| {
            if (pv == .object) {
                const po = pv.object;
                const has_type = (po.get("type") != null);
                const has_props = (po.get("properties") != null);
                if (!has_type) {
                    try out.appendSlice(a, "\"type\":\"object\"");
                    first_k = false;
                    if (!has_props) {
                        try out.appendSlice(a, ",\"properties\":{}");
                    }
                }
                var it = po.iterator();
                while (it.next()) |entry| {
                    if (!first_k) try out.append(a, ',');
                    first_k = false;
                    try out.append(a, '"');
                    try appendJsonEscaped(a, out, entry.key_ptr.*);
                    try out.appendSlice(a, "\":");
                    try appendJsonValue(a, out, entry.value_ptr.*);
                    if (std.mem.eql(u8, entry.key_ptr.*, "type") and !has_props) {
                        try out.appendSlice(a, ",\"properties\":{}");
                    }
                }
            } else {
                try out.appendSlice(a, "\"type\":\"object\",\"properties\":{}");
            }
        } else {
            try out.appendSlice(a, "\"type\":\"object\",\"properties\":{}");
        }
        try out.appendSlice(a, "}}}");
    }
    try out.appendSlice(a, "]\n```");
}

fn appendErgoMessageTurn(
    a: std.mem.Allocator,
    out: *std.ArrayList(u8),
    mo: std.json.ObjectMap,
    started: *bool,
    tools_remaining: *?[]const std.json.Value,
) !void {
    const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
    const is_sys = std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer");
    const is_asst = std.mem.eql(u8, role, "assistant");
    const is_tool = std.mem.eql(u8, role, "tool") or std.mem.eql(u8, role, "function");
    const label: []const u8 = if (is_sys) "System" else if (is_asst) "Assistant" else if (is_tool) "CodeExecutor" else "User";

    if (started.*) try out.append(a, '\n');
    started.* = true;
    try out.appendSlice(a, label);
    try out.appendSlice(a, "<ctrl0>");

    if (is_asst) {
        try out.appendSlice(a, "<ctrl1>");
        try appendErgoTextOf(a, out, mo.get("reasoning_content") orelse mo.get("reasoning"));
        try out.appendSlice(a, "<ctrl2>");
        try appendErgoTextOf(a, out, mo.get("content"));
        if (mo.get("tool_calls")) |tcv| {
            if (tcv == .array) {
                for (tcv.array.items) |call| {
                    if (call != .object) continue;
                    const fn_v = call.object.get("function") orelse continue;
                    if (fn_v != .object) continue;
                    const name_v = fn_v.object.get("name") orelse continue;
                    if (name_v != .string) continue;
                    try out.appendSlice(a, "<ctrl3>{\"name\":\"");
                    try appendJsonEscaped(a, out, name_v.string);
                    try out.appendSlice(a, "\",\"arguments\":");
                    if (fn_v.object.get("arguments")) |av| {
                        switch (av) {
                            .string => |s| {
                                const trimmed = std.mem.trim(u8, s, " \t\r\n");
                                try out.appendSlice(a, if (trimmed.len > 0) trimmed else "{}");
                            },
                            else => try appendJsonValue(a, out, av),
                        }
                    } else {
                        try out.appendSlice(a, "{}");
                    }
                    try out.appendSlice(a, "}<ctrl4>");
                }
            }
        }
    } else {
        try appendErgoTextOf(a, out, mo.get("content"));
        if (is_sys) {
            if (tools_remaining.*) |tools_arr| {
                try appendErgoToolDefinitions(a, out, tools_arr);
                tools_remaining.* = null;
            }
        }
    }
    try out.appendSlice(a, "<ctrl100>");
}

/// Exact Amazon-FMR/Ergo `chat_template.jinja` renderer (tools, reasoning_content, tool_calls, CodeExecutor).
fn renderErgoChatPrompt(
    a: std.mem.Allocator,
    messages: []const std.json.Value,
    tools_opt: ?std.json.Value,
    enable_thinking: bool,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

    var tools_remaining: ?[]const std.json.Value = null;
    if (tools_opt) |tv| {
        if (tv == .array and tv.array.items.len > 0) tools_remaining = tv.array.items;
    }

    var has_sys = false;
    for (messages) |m| {
        if (m != .object) continue;
        const r = if (m.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
        if (std.mem.eql(u8, r, "system") or std.mem.eql(u8, r, "developer")) {
            has_sys = true;
            break;
        }
    }

    var started = false;
    if (!has_sys) {
        try out.appendSlice(a, "System<ctrl0>You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.");
        if (tools_remaining) |tarr| {
            try appendErgoToolDefinitions(a, &out, tarr);
            tools_remaining = null;
        }
        try out.appendSlice(a, "<ctrl100>");
        started = true;
    }

    var i: usize = 0;
    while (i < messages.len) {
        if (messages[i] != .object) {
            i += 1;
            continue;
        }
        const mo = messages[i].object;
        try appendErgoMessageTurn(a, &out, mo, &started, &tools_remaining);

        // If assistant turn has tool_calls, match and order immediately following tool results by tool_call_id
        const role = if (mo.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
        if (std.mem.eql(u8, role, "assistant")) {
            if (mo.get("tool_calls")) |tcv| {
                if (tcv == .array and tcv.array.items.len > 0) {
                    var j: usize = i + 1;
                    while (j < messages.len and messages[j] == .object) : (j += 1) {
                        const tr = if (messages[j].object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
                        if (!std.mem.eql(u8, tr, "tool") and !std.mem.eql(u8, tr, "function")) break;
                    }
                    if (j > i + 1) {
                        const res_slice = messages[i + 1 .. j];
                        var emitted_flags = try a.alloc(bool, res_slice.len);
                        defer a.free(emitted_flags);
                        @memset(emitted_flags, false);

                        for (tcv.array.items) |call| {
                            if (call != .object) continue;
                            const cid_v = call.object.get("id") orelse continue;
                            if (cid_v != .string) continue;
                            for (res_slice, 0..) |rm, ri| {
                                if (emitted_flags[ri]) continue;
                                const rcid = if (rm.object.get("tool_call_id")) |v| (if (v == .string) v.string else "") else "";
                                if (std.mem.eql(u8, rcid, cid_v.string)) {
                                    try appendErgoMessageTurn(a, &out, rm.object, &started, &tools_remaining);
                                    emitted_flags[ri] = true;
                                }
                            }
                        }
                        for (res_slice, 0..) |rm, ri| {
                            if (!emitted_flags[ri]) {
                                try appendErgoMessageTurn(a, &out, rm.object, &started, &tools_remaining);
                            }
                        }
                        i = j;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    try out.appendSlice(a, "\nAssistant<ctrl0><ctrl1>");
    if (!enable_thinking) try out.appendSlice(a, "<ctrl2>");
    return out.toOwnedSlice(a);
}

/// Parse one Ergo `<ctrl3>{"name":"...","arguments":...}<ctrl4>` payload into OpenAI tool_call JSON.
fn formatErgoToolCallJson(
    a: std.mem.Allocator,
    out: *std.ArrayList(u8),
    raw_json: []const u8,
    req_id: u64,
    call_idx: usize,
    include_index: bool,
) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const obj = parsed.value.object;
    const name_v = obj.get("name") orelse return false;
    if (name_v != .string) return false;

    var args_buf: std.ArrayList(u8) = .empty;
    defer args_buf.deinit(a);
    if (obj.get("arguments")) |av| {
        switch (av) {
            .string => |s| args_buf.appendSlice(a, s) catch return false,
            else => appendJsonValue(a, &args_buf, av) catch return false,
        }
    } else {
        args_buf.appendSlice(a, "{}") catch return false;
    }

    var id_buf: [64]u8 = undefined;
    const id_str = std.fmt.bufPrint(&id_buf, "call_ergo_{d}_{d}", .{ req_id, call_idx }) catch return false;
    out.append(a, '{') catch return false;
    if (include_index) {
        var idx_buf: [32]u8 = undefined;
        const idx_s = std.fmt.bufPrint(&idx_buf, "\"index\":{d},", .{call_idx}) catch return false;
        out.appendSlice(a, idx_s) catch return false;
    }
    out.appendSlice(a, "\"id\":\"") catch return false;
    out.appendSlice(a, id_str) catch return false;
    out.appendSlice(a, "\",\"type\":\"function\",\"function\":{\"name\":\"") catch return false;
    appendJsonEscaped(a, out, name_v.string) catch return false;
    out.appendSlice(a, "\",\"arguments\":\"") catch return false;
    appendJsonEscaped(a, out, args_buf.items) catch return false;
    out.appendSlice(a, "\"}}") catch return false;
    return true;
}
