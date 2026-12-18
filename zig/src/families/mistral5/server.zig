//! OpenAI-compatible HTTP + SSE streaming server for tf-mistral5 (Zero-Python).
//! Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions
const std = @import("std");
const cuda = @import("cuda");
const tekken_mod = @import("tekken.zig");
const engine_mod = @import("engine.zig");
const Allocator = std.mem.Allocator;

const c = struct {
    pub const AF_INET: c_int = 2;
    pub const SOCK_STREAM: c_int = 1;
    pub const SOL_SOCKET: c_int = 1;
    pub const SO_REUSEADDR: c_int = 2;
    pub const IPPROTO_TCP: c_int = 6;
    pub const TCP_NODELAY: c_int = 1;

    pub const SockAddrIn = extern struct {
        family: u16,
        port: u16,
        addr: u32,
        zero: [8]u8 = @splat(0),
    };

    pub extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
    pub extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
    pub extern "c" fn bind(fd: c_int, addr: *const anyopaque, addrlen: u32) c_int;
    pub extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
    pub extern "c" fn accept(fd: c_int, addr: ?*anyopaque, addrlen: ?*u32) c_int;
    pub extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
    pub extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    pub extern "c" fn close(fd: c_int) c_int;
};

fn writeAll(fd: c_int, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = c.write(fd, data.ptr + off, data.len - off);
        if (n <= 0) return error.WriteFailed;
        off += @intCast(n);
    }
}

fn appendJsonEscaped(out: *std.ArrayListUnmanaged(u8), gpa: Allocator, s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0x08 => try out.appendSlice(gpa, "\\b"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => {
                if (ch < 0x20) {
                    var tmp: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&tmp, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(gpa, esc);
                } else {
                    try out.append(gpa, ch);
                }
            },
        }
    }
}

fn utf8CompletePrefix(bytes: []const u8) usize {
    var i: usize = 0;
    while (i < bytes.len) {
        const b = bytes[i];
        const seq_len: usize = if (b < 0x80) 1 else if ((b & 0xE0) == 0xC0) 2 else if ((b & 0xF0) == 0xE0) 3 else if ((b & 0xF8) == 0xF0) 4 else 1;
        if (i + seq_len > bytes.len) break;
        i += seq_len;
    }
    return i;
}

const SimpleMutex = struct {
    state: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    pub fn lock(self: *SimpleMutex) void {
        while (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.Thread.yield() catch {};
        }
    }
    pub fn unlock(self: *SimpleMutex) void {
        self.state.store(0, .release);
    }
};

const ServerState = struct {
    gpa: Allocator,
    driver: *const cuda.Driver,
    ctx_handle: cuda.abi.Context,
    model_id: []const u8,
    tok: *const tekken_mod.Tekken,
    eng: *engine_mod.Engine,
    mtp_depth: usize,
    mu: SimpleMutex = .{},
    req_counter: std.atomic.Value(u64) = std.atomic.Value(u64).init(1),
};

const StreamEmitter = struct {
    gpa: Allocator,
    fd: c_int,
    model_id: []const u8,
    req_id: u64,
    tok: *const tekken_mod.Tekken,
    stream: bool,
    in_think: bool = false,
    pending_utf8: std.ArrayListUnmanaged(u8) = .empty,
    acc_reasoning: std.ArrayListUnmanaged(u8) = .empty,
    acc_content: std.ArrayListUnmanaged(u8) = .empty,
    line_buf: std.ArrayListUnmanaged(u8) = .empty,
    completion_tokens: usize = 0,
    write_err: bool = false,

    fn deinit(self: *StreamEmitter) void {
        self.pending_utf8.deinit(self.gpa);
        self.acc_reasoning.deinit(self.gpa);
        self.acc_content.deinit(self.gpa);
        self.line_buf.deinit(self.gpa);
    }

    fn flushText(self: *StreamEmitter, text: []const u8, is_reasoning: bool) void {
        if (text.len == 0 or self.write_err) return;
        if (!self.stream) {
            if (is_reasoning) {
                self.acc_reasoning.appendSlice(self.gpa, text) catch {};
            } else {
                self.acc_content.appendSlice(self.gpa, text) catch {};
            }
            return;
        }
        self.line_buf.clearRetainingCapacity();
        var buf_id: [32]u8 = undefined;
        const id_s = std.fmt.bufPrint(&buf_id, "chatcmpl-{d}", .{self.req_id}) catch "chatcmpl-0";
        self.line_buf.appendSlice(self.gpa, "data: {\"id\":\"") catch return;
        self.line_buf.appendSlice(self.gpa, id_s) catch return;
        self.line_buf.appendSlice(self.gpa, "\",\"object\":\"chat.completion.chunk\",\"model\":\"") catch return;
        appendJsonEscaped(&self.line_buf, self.gpa, self.model_id) catch return;
        if (is_reasoning) {
            self.line_buf.appendSlice(self.gpa, "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"") catch return;
        } else {
            self.line_buf.appendSlice(self.gpa, "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"") catch return;
        }
        appendJsonEscaped(&self.line_buf, self.gpa, text) catch return;
        self.line_buf.appendSlice(self.gpa, "\"},\"finish_reason\":null}]}\n\n") catch return;
        writeAll(self.fd, self.line_buf.items) catch {
            self.write_err = true;
        };
    }

    fn onToken(ctx: *anyopaque, tok_id: u32) void {
        const self: *StreamEmitter = @ptrCast(@alignCast(ctx));
        if (self.write_err) return;
        self.completion_tokens += 1;

        if (tok_id == 34) { // [THINK]
            if (self.pending_utf8.items.len > 0) {
                self.flushText(self.pending_utf8.items, self.in_think);
                self.pending_utf8.clearRetainingCapacity();
            }
            self.in_think = true;
            return;
        }
        if (tok_id == 35) { // [/THINK]
            if (self.pending_utf8.items.len > 0) {
                self.flushText(self.pending_utf8.items, self.in_think);
                self.pending_utf8.clearRetainingCapacity();
            }
            self.in_think = false;
            return;
        }
        if (tok_id < self.tok.num_special) return;

        const piece = self.tok.tokenBytes(tok_id);
        if (piece.len == 0) return;
        self.pending_utf8.appendSlice(self.gpa, piece) catch return;
        const complete = utf8CompletePrefix(self.pending_utf8.items);
        if (complete > 0) {
            self.flushText(self.pending_utf8.items[0..complete], self.in_think);
            const rem = self.pending_utf8.items.len - complete;
            if (rem > 0) {
                std.mem.copyForwards(u8, self.pending_utf8.items[0..rem], self.pending_utf8.items[complete..]);
            }
            self.pending_utf8.items.len = rem;
        }
    }
};

fn readHttpRequest(gpa: Allocator, fd: c_int) ![]u8 {
    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(gpa);
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var content_len: usize = 0;

    while (true) {
        const n = c.read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try buf.appendSlice(gpa, tmp[0..@intCast(n)]);
        if (header_end == null) {
            if (std.mem.indexOf(u8, buf.items, "\r\n\r\n")) |pos| {
                header_end = pos + 4;
                const hdr = buf.items[0..pos];
                var it = std.mem.splitSequence(u8, hdr, "\r\n");
                while (it.next()) |line| {
                    if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
                        const val = std.mem.trim(u8, line[15..], " \t");
                        content_len = std.fmt.parseInt(usize, val, 10) catch 0;
                    }
                }
            }
        }
        if (header_end) |he| {
            if (buf.items.len >= he + content_len) break;
        }
        if (buf.items.len > 4 * 1024 * 1024) return error.RequestTooLarge;
    }
    return try buf.toOwnedSlice(gpa);
}

fn sendJson(fd: c_int, status: []const u8, body: []const u8) void {
    var hdr_buf: [256]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body.len },
    ) catch return;
    writeAll(fd, hdr) catch return;
    writeAll(fd, body) catch return;
}

fn handleChatCompletions(st: *ServerState, fd: c_int, body: []const u8) !void {
    var parsed = std.json.parseFromSlice(std.json.Value, st.gpa, body, .{}) catch {
        sendJson(fd, "400 Bad Request", "{\"error\":\"invalid json\"}");
        return;
    };
    defer parsed.deinit();
    if (parsed.value != .object) {
        sendJson(fd, "400 Bad Request", "{\"error\":\"body must be object\"}");
        return;
    }
    const obj = parsed.value.object;

    var max_tokens: usize = 512;
    if (obj.get("max_tokens")) |v| {
        if (v == .integer and v.integer > 0) max_tokens = @intCast(v.integer);
    } else if (obj.get("max_completion_tokens")) |v| {
        if (v == .integer and v.integer > 0) max_tokens = @intCast(v.integer);
    }
    if (max_tokens > 8192) max_tokens = 8192;

    var stream_mode = false;
    if (obj.get("stream")) |v| {
        if (v == .bool) stream_mode = v.bool;
    }
    var include_usage = false;
    if (obj.get("stream_options")) |so| {
        if (so == .object) {
            if (so.object.get("include_usage")) |iu| {
                if (iu == .bool) include_usage = iu.bool;
            }
        }
    }

    var reasoning_effort: ?[]const u8 = null;
    if (obj.get("reasoning_effort")) |re| {
        if (re == .string) reasoning_effort = re.string;
    }

    var msgs: std.ArrayListUnmanaged(tekken_mod.Tekken.ChatMessage) = .empty;
    defer msgs.deinit(st.gpa);
    var owned_strings: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_strings.items) |os| st.gpa.free(os);
        owned_strings.deinit(st.gpa);
    }

    if (obj.get("messages")) |mv| {
        if (mv == .array) {
            for (mv.array.items) |item| {
                if (item != .object) continue;
                const role_v = item.object.get("role") orelse continue;
                if (role_v != .string) continue;
                const cont_v = item.object.get("content") orelse continue;
                if (cont_v == .string) {
                    try msgs.append(st.gpa, .{ .role = role_v.string, .content = cont_v.string });
                } else if (cont_v == .array) {
                    var joined: std.ArrayListUnmanaged(u8) = .empty;
                    for (cont_v.array.items) |part| {
                        if (part == .object) {
                            if (part.object.get("text")) |tv| {
                                if (tv == .string) try joined.appendSlice(st.gpa, tv.string);
                            }
                        }
                    }
                    const s_owned = try joined.toOwnedSlice(st.gpa);
                    try owned_strings.append(st.gpa, s_owned);
                    try msgs.append(st.gpa, .{ .role = role_v.string, .content = s_owned });
                }
            }
        }
    }

    const prompt_ids = try st.tok.encodeMessages(msgs.items, reasoning_effort);
    defer st.gpa.free(prompt_ids);
    if (prompt_ids.len == 0 or prompt_ids.len + max_tokens > st.eng.max_seq) {
        sendJson(fd, "400 Bad Request", "{\"error\":\"prompt empty or exceeds max_seq\"}");
        return;
    }

    const req_id = st.req_counter.fetchAdd(1, .monotonic);
    var emitter = StreamEmitter{
        .gpa = st.gpa,
        .fd = fd,
        .model_id = st.model_id,
        .req_id = req_id,
        .tok = st.tok,
        .stream = stream_mode,
    };
    defer emitter.deinit();

    if (stream_mode) {
        try writeAll(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    }

    const out_ids = try st.gpa.alloc(u32, max_tokens);
    defer st.gpa.free(out_ids);

    var n_gen: usize = 0;
    var hit_eos = false;
    {
        st.mu.lock();
        defer st.mu.unlock();
        try st.driver.check(st.driver.api.cuCtxSetCurrent(st.ctx_handle), "cuCtxSetCurrent");

        try st.eng.reset();
        const use_mtp_now = (st.mtp_depth > 0) and st.eng.w.mtp.loaded;

        // Chunked prefill (supports arbitrarily long prompts up to max_seq, e.g. 4k+!)
        const first_tok = try st.eng.prefillPrompt(prompt_ids, use_mtp_now);
        if (use_mtp_now) {
            var stats: engine_mod.MtpStats = .{};
            n_gen = try st.eng.decodeMtpKStreaming(st.mtp_depth, prompt_ids, first_tok, st.tok.eos_id, out_ids, &stats, &emitter, StreamEmitter.onToken);
        } else {
            out_ids[0] = first_tok;
            StreamEmitter.onToken(&emitter, first_tok);
            n_gen = 1;
            var cur = first_tok;
            while (n_gen < max_tokens and cur != st.tok.eos_id and st.eng.seq_pos + 1 < st.eng.max_seq) {
                cur = try st.eng.forwardStep(&[_]u32{cur}, null);
                out_ids[n_gen] = cur;
                n_gen += 1;
                if (cur != st.tok.eos_id) StreamEmitter.onToken(&emitter, cur);
            }
        }
        if (n_gen > 0 and out_ids[n_gen - 1] == st.tok.eos_id) hit_eos = true;
    }

    if (emitter.pending_utf8.items.len > 0) {
        emitter.flushText(emitter.pending_utf8.items, emitter.in_think);
        emitter.pending_utf8.clearRetainingCapacity();
    }

    const finish_reason = if (hit_eos) "stop" else "length";
    const comp_toks = if (hit_eos and n_gen > 0) n_gen - 1 else n_gen;

    if (stream_mode) {
        var fin: std.ArrayListUnmanaged(u8) = .empty;
        defer fin.deinit(st.gpa);
        var buf_id: [32]u8 = undefined;
        const id_s = std.fmt.bufPrint(&buf_id, "chatcmpl-{d}", .{req_id}) catch "chatcmpl-0";
        try fin.appendSlice(st.gpa, "data: {\"id\":\"");
        try fin.appendSlice(st.gpa, id_s);
        try fin.appendSlice(st.gpa, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
        try appendJsonEscaped(&fin, st.gpa, st.model_id);
        try fin.appendSlice(st.gpa, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
        try fin.appendSlice(st.gpa, finish_reason);
        try fin.appendSlice(st.gpa, "\"}]}\n\n");
        if (include_usage) {
            var ubuf: [256]u8 = undefined;
            const us = try std.fmt.bufPrint(
                &ubuf,
                "data: {{\"id\":\"{s}\",\"object\":\"chat.completion.chunk\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}\n\n",
                .{ id_s, prompt_ids.len, comp_toks, prompt_ids.len + comp_toks },
            );
            try fin.appendSlice(st.gpa, us);
        }
        try fin.appendSlice(st.gpa, "data: [DONE]\n\n");
        writeAll(fd, fin.items) catch {};
    } else {
        var resp: std.ArrayListUnmanaged(u8) = .empty;
        defer resp.deinit(st.gpa);
        var buf_id: [32]u8 = undefined;
        const id_s = std.fmt.bufPrint(&buf_id, "chatcmpl-{d}", .{req_id}) catch "chatcmpl-0";
        try resp.appendSlice(st.gpa, "{\"id\":\"");
        try resp.appendSlice(st.gpa, id_s);
        try resp.appendSlice(st.gpa, "\",\"object\":\"chat.completion\",\"model\":\"");
        try appendJsonEscaped(&resp, st.gpa, st.model_id);
        try resp.appendSlice(st.gpa, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
        try appendJsonEscaped(&resp, st.gpa, emitter.acc_content.items);
        if (emitter.acc_reasoning.items.len > 0) {
            try resp.appendSlice(st.gpa, "\",\"reasoning_content\":\"");
            try appendJsonEscaped(&resp, st.gpa, emitter.acc_reasoning.items);
        }
        var tail_buf: [256]u8 = undefined;
        const tail = try std.fmt.bufPrint(
            &tail_buf,
            "\"}},\"finish_reason\":\"{s}\"}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
            .{ finish_reason, prompt_ids.len, comp_toks, prompt_ids.len + comp_toks },
        );
        try resp.appendSlice(st.gpa, tail);
        sendJson(fd, "200 OK", resp.items);
    }
}

fn handleConn(st: *ServerState, fd: c_int) void {
    defer _ = c.close(fd);
    const nodelay: c_int = 1;
    _ = c.setsockopt(fd, c.IPPROTO_TCP, c.TCP_NODELAY, &nodelay, @sizeOf(c_int));

    const req = readHttpRequest(st.gpa, fd) catch return;
    defer st.gpa.free(req);
    if (req.len == 0) return;

    const line_end = std.mem.indexOf(u8, req, "\r\n") orelse return;
    const req_line = req[0..line_end];
    var it = std.mem.splitScalar(u8, req_line, ' ');
    const method = it.next() orelse return;
    const path = it.next() orelse return;

    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) {
        sendJson(fd, "200 OK", "{\"status\":\"ok\"}");
        return;
    }
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
        var b: std.ArrayListUnmanaged(u8) = .empty;
        defer b.deinit(st.gpa);
        b.appendSlice(st.gpa, "{\"object\":\"list\",\"data\":[{\"id\":\"") catch return;
        appendJsonEscaped(&b, st.gpa, st.model_id) catch return;
        b.appendSlice(st.gpa, "\",\"object\":\"model\"}]}") catch return;
        sendJson(fd, "200 OK", b.items);
        return;
    }
    if (std.mem.eql(u8, method, "POST") and std.mem.startsWith(u8, path, "/v1/chat/completions")) {
        const hdr_end = std.mem.indexOf(u8, req, "\r\n\r\n") orelse {
            sendJson(fd, "400 Bad Request", "{\"error\":\"malformed http\"}");
            return;
        };
        handleChatCompletions(st, fd, req[hdr_end + 4 ..]) catch |err| {
            std.debug.print("[serve] error handling request: {}\n", .{err});
            sendJson(fd, "500 Internal Server Error", "{\"error\":\"internal error\"}");
        };
        return;
    }
    sendJson(fd, "404 Not Found", "{\"error\":\"not found\"}");
}

pub fn runServer(
    gpa: Allocator,
    driver: *const cuda.Driver,
    ctx_handle: cuda.abi.Context,
    model_id: []const u8,
    port: u16,
    tok: *const tekken_mod.Tekken,
    eng: *engine_mod.Engine,
    mtp_depth: usize,
) !void {
    const sfd = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (sfd < 0) return error.SocketFailed;
    defer _ = c.close(sfd);

    const opt: c_int = 1;
    _ = c.setsockopt(sfd, c.SOL_SOCKET, c.SO_REUSEADDR, &opt, @sizeOf(c_int));

    var addr = c.SockAddrIn{
        .family = @intCast(c.AF_INET),
        .port = std.mem.nativeToBig(u16, port),
        .addr = 0, // 0.0.0.0
    };
    if (c.bind(sfd, &addr, @sizeOf(c.SockAddrIn)) < 0) return error.BindFailed;
    if (c.listen(sfd, 64) < 0) return error.ListenFailed;

    var state = ServerState{
        .gpa = gpa,
        .driver = driver,
        .ctx_handle = ctx_handle,
        .model_id = model_id,
        .tok = tok,
        .eng = eng,
        .mtp_depth = mtp_depth,
    };

    std.debug.print("[tf-mistral5] Listening on http://0.0.0.0:{d} (model={s}, mtp={d})\n", .{ port, model_id, mtp_depth });

    while (true) {
        const cfd = c.accept(sfd, null, null);
        if (cfd < 0) continue;
        const th = std.Thread.spawn(.{}, handleConn, .{ &state, cfd }) catch {
            _ = c.close(cfd);
            continue;
        };
        th.detach();
    }
}
