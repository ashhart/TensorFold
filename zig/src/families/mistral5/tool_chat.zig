//! Mistral Tekken v15 OpenAI tool-call JSON serializer and streaming/non-streaming ChatEmitter parser.
const std = @import("std");
const chat_mod = @import("chat.zig");
const http = @import("http_util.zig");
const tekken = @import("tekken");
const Allocator = std.mem.Allocator;

pub fn appendJsonValue(a: Allocator, out: *std.ArrayList(u8), val: std.json.Value, strip_strict: bool) !void {
    switch (val) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| {
            var b: [32]u8 = undefined;
            try out.appendSlice(a, try std.fmt.bufPrint(&b, "{d}", .{i}));
        },
        .float => |f| {
            if (std.math.isNan(f) or std.math.isInf(f)) {
                try out.appendSlice(a, "null");
            } else {
                var b: [64]u8 = undefined;
                const af = @abs(f);
                const s = if (af == 0 or (af >= 1e-6 and af < 1e20))
                    try std.fmt.bufPrint(&b, "{d}", .{f})
                else
                    try std.fmt.bufPrint(&b, "{e}", .{f});
                try out.appendSlice(a, s);
            }
        },
        .number_string => |s| try out.appendSlice(a, s),
        .string => |s| try http.appendJsonEscaped(a, out, s),
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(a, ',');
                try appendJsonValue(a, out, item, strip_strict);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            try out.append(a, '{');
            var first = true;
            var it = obj.iterator();
            while (it.next()) |e| {
                if (strip_strict and std.mem.eql(u8, e.key_ptr.*, "strict")) continue;
                if (!first) try out.append(a, ',');
                first = false;
                try http.appendJsonEscaped(a, out, e.key_ptr.*);
                try out.append(a, ':');
                const child_strip = strip_strict and std.mem.eql(u8, e.key_ptr.*, "function");
                try appendJsonValue(a, out, e.value_ptr.*, child_strip);
            }
            try out.append(a, '}');
        },
    }
}

pub fn serializeToolsJson(a: Allocator, tools_val: std.json.Value) !?[]u8 {
    if (tools_val != .array or tools_val.array.items.len == 0) return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '[');
    for (tools_val.array.items, 0..) |item, i| {
        if (i > 0) try out.append(a, ',');
        try appendJsonValue(a, &out, item, true);
    }
    try out.append(a, ']');
    return try out.toOwnedSlice(a);
}

pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments: []u8,
};

/// Stateful Tekken v15 chat/tool-call emitter for both streaming SSE and non-streaming JSON responses.
pub const ChatEmitter = struct {
    a: Allocator,
    req_id: u64,
    model_id: []const u8,
    is_chat: bool,
    stream: bool,
    mode: enum { normal, think, tool_name, tool_call_id, tool_args } = .normal,
    cur_name: std.ArrayList(u8) = .empty,
    cur_id: std.ArrayList(u8) = .empty,
    cur_args: std.ArrayList(u8) = .empty,
    stream_header_sent: bool = false,
    stream_args_emitted: bool = false,
    tool_index: u32 = 0,
    gen_content: std.ArrayList(u8) = .empty,
    gen_reason: std.ArrayList(u8) = .empty,
    sse_buf: std.ArrayList(u8) = .empty,
    tool_calls: std.ArrayList(ParsedToolCall) = .empty,

    pub fn init(a: Allocator, req_id: u64, model_id: []const u8, is_chat: bool, stream: bool) ChatEmitter {
        return .{ .a = a, .req_id = req_id, .model_id = model_id, .is_chat = is_chat, .stream = stream };
    }

    pub fn deinit(self: *ChatEmitter) void {
        self.cur_name.deinit(self.a);
        self.cur_id.deinit(self.a);
        self.cur_args.deinit(self.a);
        self.gen_content.deinit(self.a);
        self.gen_reason.deinit(self.a);
        self.sse_buf.deinit(self.a);
        for (self.tool_calls.items) |tc| {
            self.a.free(tc.id);
            self.a.free(tc.name);
            self.a.free(tc.arguments);
        }
        self.tool_calls.deinit(self.a);
    }

    pub fn hasToolCalls(self: *const ChatEmitter) bool {
        return self.tool_index > 0;
    }

    fn writeOut(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8), data: []const u8) !void {
        if (sink) |s| try s.appendSlice(self.a, data);
        if (fd_opt) |fd| try http.writeAll(fd, data);
    }

    fn emitSseText(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8), field: []const u8, piece: []const u8) !void {
        var chunk: std.ArrayList(u8) = .empty;
        defer chunk.deinit(self.a);
        var idb: [24]u8 = undefined;
        try chunk.appendSlice(self.a, "data: {\"id\":\"cmpl-");
        try chunk.appendSlice(self.a, try std.fmt.bufPrint(&idb, "{d}", .{self.req_id}));
        if (self.is_chat) {
            try chunk.appendSlice(self.a, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
            try chunk.appendSlice(self.a, self.model_id);
            try chunk.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"");
            try chunk.appendSlice(self.a, field);
            try chunk.appendSlice(self.a, "\":");
            try http.appendJsonEscaped(self.a, &chunk, piece);
            try chunk.appendSlice(self.a, "},\"finish_reason\":null}]}\n\n");
        } else {
            try chunk.appendSlice(self.a, "\",\"object\":\"text_completion\",\"model\":\"");
            try chunk.appendSlice(self.a, self.model_id);
            try chunk.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"text\":");
            try http.appendJsonEscaped(self.a, &chunk, piece);
            try chunk.appendSlice(self.a, ",\"finish_reason\":null}]}\n\n");
        }
        try self.writeOut(fd_opt, sink, chunk.items);
    }

    fn emitSseToolHeader(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8), idx: u32, id: []const u8, name: []const u8, init_args: []const u8) !void {
        var chunk: std.ArrayList(u8) = .empty;
        defer chunk.deinit(self.a);
        var idb: [24]u8 = undefined;
        var ixb: [16]u8 = undefined;
        try chunk.appendSlice(self.a, "data: {\"id\":\"cmpl-");
        try chunk.appendSlice(self.a, try std.fmt.bufPrint(&idb, "{d}", .{self.req_id}));
        try chunk.appendSlice(self.a, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
        try chunk.appendSlice(self.a, self.model_id);
        try chunk.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
        try chunk.appendSlice(self.a, try std.fmt.bufPrint(&ixb, "{d}", .{idx}));
        try chunk.appendSlice(self.a, ",\"id\":");
        try http.appendJsonEscaped(self.a, &chunk, id);
        try chunk.appendSlice(self.a, ",\"type\":\"function\",\"function\":{\"name\":");
        try http.appendJsonEscaped(self.a, &chunk, name);
        try chunk.appendSlice(self.a, ",\"arguments\":");
        try http.appendJsonEscaped(self.a, &chunk, init_args);
        try chunk.appendSlice(self.a, "}}]},\"finish_reason\":null}]}\n\n");
        try self.writeOut(fd_opt, sink, chunk.items);
    }

    fn emitSseToolArgs(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8), idx: u32, piece: []const u8) !void {
        var chunk: std.ArrayList(u8) = .empty;
        defer chunk.deinit(self.a);
        var idb: [24]u8 = undefined;
        var ixb: [16]u8 = undefined;
        try chunk.appendSlice(self.a, "data: {\"id\":\"cmpl-");
        try chunk.appendSlice(self.a, try std.fmt.bufPrint(&idb, "{d}", .{self.req_id}));
        try chunk.appendSlice(self.a, "\",\"object\":\"chat.completion.chunk\",\"model\":\"");
        try chunk.appendSlice(self.a, self.model_id);
        try chunk.appendSlice(self.a, "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":");
        try chunk.appendSlice(self.a, try std.fmt.bufPrint(&ixb, "{d}", .{idx}));
        try chunk.appendSlice(self.a, ",\"function\":{\"arguments\":");
        try http.appendJsonEscaped(self.a, &chunk, piece);
        try chunk.appendSlice(self.a, "}}]},\"finish_reason\":null}]}\n\n");
        try self.writeOut(fd_opt, sink, chunk.items);
    }

    fn makeCallId(self: *const ChatEmitter, idx: u32, buf: *[32]u8) ![]const u8 {
        const trimmed = std.mem.trim(u8, self.cur_id.items, " \t\r\n");
        if (trimmed.len > 0) return trimmed;
        return std.fmt.bufPrint(buf, "call_{d}_{d}", .{ self.req_id, idx });
    }

    fn recordToolCall(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8), id: []const u8, name: []const u8, args: []const u8) !void {
        if (self.stream) {
            try self.emitSseToolHeader(fd_opt, sink, self.tool_index, id, name, args);
        } else {
            const id_d = try self.a.dupe(u8, id);
            errdefer self.a.free(id_d);
            const name_d = try self.a.dupe(u8, name);
            errdefer self.a.free(name_d);
            const args_d = try self.a.dupe(u8, args);
            errdefer self.a.free(args_d);
            try self.tool_calls.append(self.a, .{ .id = id_d, .name = name_d, .arguments = args_d });
        }
        self.tool_index += 1;
    }

    fn finishCurrentTool(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8)) !void {
        const name = std.mem.trim(u8, self.cur_name.items, " \t\r\n");
        if (self.mode == .tool_args) {
            if (self.stream) {
                if (self.stream_header_sent) {
                    if (!self.stream_args_emitted) try self.emitSseToolArgs(fd_opt, sink, self.tool_index, "{}");
                    self.tool_index += 1;
                }
            } else if (name.len > 0) {
                var cid_buf: [32]u8 = undefined;
                const cid = try self.makeCallId(self.tool_index, &cid_buf);
                const args_t = std.mem.trim(u8, self.cur_args.items, " \t\r\n");
                try self.recordToolCall(fd_opt, sink, cid, name, if (args_t.len > 0) args_t else "{}");
            }
        } else if (name.len > 0) {
            if (name[0] == '[') {
                if (std.json.parseFromSlice(std.json.Value, self.a, name, .{})) |p| {
                    defer p.deinit();
                    if (p.value == .array) {
                        for (p.value.array.items) |item| {
                            if (item != .object) continue;
                            const fn_n = if (item.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                            if (fn_n.len == 0) continue;
                            var cid_buf: [32]u8 = undefined;
                            const cid = if (item.object.get("id")) |iv| (if (iv == .string and iv.string.len > 0) iv.string else try std.fmt.bufPrint(&cid_buf, "call_{d}_{d}", .{ self.req_id, self.tool_index })) else try std.fmt.bufPrint(&cid_buf, "call_{d}_{d}", .{ self.req_id, self.tool_index });
                            var abuf: std.ArrayList(u8) = .empty;
                            defer abuf.deinit(self.a);
                            if (item.object.get("arguments")) |av| {
                                if (av == .string) try abuf.appendSlice(self.a, av.string) else try appendJsonValue(self.a, &abuf, av, false);
                            } else try abuf.appendSlice(self.a, "{}");
                            try self.recordToolCall(fd_opt, sink, cid, fn_n, abuf.items);
                        }
                        self.clearCur();
                        return;
                    }
                } else |_| {}
            }
            var cid_buf: [32]u8 = undefined;
            const cid = try self.makeCallId(self.tool_index, &cid_buf);
            try self.recordToolCall(fd_opt, sink, cid, name, "{}");
        }
        self.clearCur();
    }

    fn clearCur(self: *ChatEmitter) void {
        self.cur_name.clearRetainingCapacity();
        self.cur_id.clearRetainingCapacity();
        self.cur_args.clearRetainingCapacity();
        self.stream_header_sent = false;
        self.stream_args_emitted = false;
    }

    pub fn feedToken(self: *ChatEmitter, fd_opt: ?c_int, tk: *const tekken.Tekken, tok: u32, sink: ?*std.ArrayList(u8)) !void {
        if (self.is_chat) {
            if (tok == chat_mod.Special.think) {
                if (self.mode != .normal and self.mode != .think) try self.finishCurrentTool(fd_opt, sink);
                self.mode = .think;
                return;
            }
            if (tok == chat_mod.Special.think_end) {
                if (self.mode == .think) self.mode = .normal;
                return;
            }
            if (tok == chat_mod.Special.tool_calls) {
                if (self.mode != .normal and self.mode != .think) try self.finishCurrentTool(fd_opt, sink);
                self.clearCur();
                self.mode = .tool_name;
                return;
            }
            if (tok == chat_mod.Special.call_id and self.mode == .tool_name) {
                self.mode = .tool_call_id;
                return;
            }
            if (tok == chat_mod.Special.args and (self.mode == .tool_name or self.mode == .tool_call_id)) {
                self.mode = .tool_args;
                if (self.stream) {
                    const name = std.mem.trim(u8, self.cur_name.items, " \t\r\n");
                    if (name.len > 0) {
                        var cid_buf: [32]u8 = undefined;
                        const cid = try self.makeCallId(self.tool_index, &cid_buf);
                        try self.emitSseToolHeader(fd_opt, sink, self.tool_index, cid, name, "");
                        self.stream_header_sent = true;
                    }
                }
                return;
            }
        }
        const piece = tk.tokenBytes(tok, true);
        if (piece.len == 0) return;
        switch (self.mode) {
            .normal => if (self.stream) try self.emitSseText(fd_opt, sink, "content", piece) else try self.gen_content.appendSlice(self.a, piece),
            .think => if (self.stream) try self.emitSseText(fd_opt, sink, "reasoning_content", piece) else try self.gen_reason.appendSlice(self.a, piece),
            .tool_name => try self.cur_name.appendSlice(self.a, piece),
            .tool_call_id => try self.cur_id.appendSlice(self.a, piece),
            .tool_args => if (self.stream) {
                if (self.stream_header_sent) {
                    try self.emitSseToolArgs(fd_opt, sink, self.tool_index, piece);
                    self.stream_args_emitted = true;
                }
            } else try self.cur_args.appendSlice(self.a, piece),
        }
    }

    /// Appends one token's SSE output into `self.sse_buf` so an entire MTP round flushes in 1 syscall.
    pub fn feedTokenBuffered(self: *ChatEmitter, tk: *const tekken.Tekken, tok: u32) !void {
        if (self.stream) {
            try self.feedToken(null, tk, tok, &self.sse_buf);
        } else {
            try self.feedToken(null, tk, tok, null);
        }
    }

    pub fn flushSse(self: *ChatEmitter, fd: c_int) !void {
        if (!self.stream or self.sse_buf.items.len == 0) return;
        defer self.sse_buf.clearRetainingCapacity();
        try http.writeAll(fd, self.sse_buf.items);
    }

    pub fn finish(self: *ChatEmitter, fd_opt: ?c_int, sink: ?*std.ArrayList(u8)) !void {
        if (self.mode != .normal and self.mode != .think) try self.finishCurrentTool(fd_opt, sink);
        self.mode = .normal;
    }

    pub fn appendToolCallsJson(self: *const ChatEmitter, out: *std.ArrayList(u8)) !void {
        try out.appendSlice(self.a, ",\"tool_calls\":[");
        for (self.tool_calls.items, 0..) |tc, i| {
            if (i > 0) try out.append(self.a, ',');
            try out.appendSlice(self.a, "{\"id\":");
            try http.appendJsonEscaped(self.a, out, tc.id);
            try out.appendSlice(self.a, ",\"type\":\"function\",\"function\":{\"name\":");
            try http.appendJsonEscaped(self.a, out, tc.name);
            try out.appendSlice(self.a, ",\"arguments\":");
            try http.appendJsonEscaped(self.a, out, tc.arguments);
            try out.appendSlice(self.a, "}}");
        }
        try out.append(self.a, ']');
    }
};

test "tool_chat: ChatEmitter parses Tekken v15 tool calls in streaming and non-streaming modes" {
    const a = std.testing.allocator;
    const tk_json =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":45},
        \\"special_tokens":[],
        \\"vocab":[
        \\{"rank":0,"token_bytes":"cmVhZA=="},
        \\{"rank":1,"token_bytes":"eyJwIjoiYSJ9"},
        \\{"rank":2,"token_bytes":"aGk="},
        \\{"rank":3,"token_bytes":"Y2lkMQ=="},
        \\{"rank":4,"token_bytes":"e30="}]}
    ;
    var tk = try tekken.Tekken.parse(a, tk_json);
    defer tk.deinit();
    const seq = [_]u32{ 34, 42, 35, 9, 40, 32, 41, 9, 40, 33, 43, 32, 44 };

    var ns = ChatEmitter.init(a, 7, "m", true, false);
    defer ns.deinit();
    for (seq) |t| try ns.feedToken(null, &tk, t, null);
    try ns.finish(null, null);
    try std.testing.expectEqualStrings("hi", ns.gen_reason.items);
    try std.testing.expectEqual(@as(usize, 2), ns.tool_calls.items.len);
    try std.testing.expectEqualStrings("call_7_0", ns.tool_calls.items[0].id);
    try std.testing.expectEqualStrings("read", ns.tool_calls.items[0].name);
    try std.testing.expectEqualStrings("{\"p\":\"a\"}", ns.tool_calls.items[0].arguments);
    try std.testing.expectEqualStrings("cid1", ns.tool_calls.items[1].id);
    try std.testing.expectEqualStrings("{}", ns.tool_calls.items[1].arguments);

    var ss = ChatEmitter.init(a, 7, "m", true, true);
    defer ss.deinit();
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(a);
    for (seq) |t| try ss.feedToken(null, &tk, t, &sse);
    try ss.finish(null, &sse);
    try std.testing.expect(ss.hasToolCalls());
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"reasoning_content\":\"hi\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"id\":\"call_7_0\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"\"}") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"index\":0,\"function\":{\"arguments\":\"{\\\"p\\\":\\\"a\\\"}\"}") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"index\":1,\"id\":\"cid1\"") != null);
}

test "tool_chat: serializeToolsJson strips function.strict and preserves schema" {
    const a = std.testing.allocator;
    const raw =
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"strict\":true," ++
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"maximum\":1e308,\"minimum\":0.5}}}}} ]";
    var p = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer p.deinit();
    const out = (try serializeToolsJson(a, p.value)).?;
    defer a.free(out);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"strict\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"name\":\"bash\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "1e308") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "0.5") != null);
}

test "tool_chat: streaming empty ARGS emits {} and ignores stray [/THINK]" {
    const a = std.testing.allocator;
    const tk_json =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":42},
        \\"special_tokens":[],
        \\"vocab":[{"rank":0,"token_bytes":"cGluZw=="},{"rank":1,"token_bytes":"eyJhIjoxfQ=="}]}
    ;
    var tk = try tekken.Tekken.parse(a, tk_json);
    defer tk.deinit();
    // [TOOL_CALLS] ping [ARGS] [TOOL_CALLS] ping [ARGS] [/THINK] {"a":1}
    const seq = [_]u32{ 9, 40, 32, 9, 40, 32, 35, 41 };
    var ss = ChatEmitter.init(a, 9, "m", true, true);
    defer ss.deinit();
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(a);
    for (seq) |t| try ss.feedToken(null, &tk, t, &sse);
    try ss.finish(null, &sse);
    try std.testing.expectEqual(@as(u32, 2), ss.tool_index);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"index\":0,\"function\":{\"arguments\":\"{}\"}") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse.items, "\"index\":1,\"function\":{\"arguments\":\"{\\\"a\\\":1}\"}") != null);
}

test "tool_chat: coalesced SSE headers + Token #0 flush in one single TCP payload" {
    const a = std.testing.allocator;
    const tk_json =
        \\{"config":{"default_num_special_tokens":40,"default_vocab_size":41},
        \\"special_tokens":[],
        \\"vocab":[{"rank":0,"token_bytes":"SGVsbG8="}]}
    ;
    var tk = try tekken.Tekken.parse(a, tk_json);
    defer tk.deinit();
    var em = ChatEmitter.init(a, 42, "NemoChonk-Nano-95B", true, true);
    defer em.deinit();
    try em.sse_buf.appendSlice(a, http.sse_headers);
    try em.feedTokenBuffered(&tk, 40);
    try std.testing.expect(std.mem.startsWith(u8, em.sse_buf.items, http.sse_headers));
    try std.testing.expect(std.mem.indexOf(u8, em.sse_buf.items, "\"content\":\"Hello\"") != null);
    try std.testing.expect(std.mem.endsWith(u8, em.sse_buf.items, "\n\n"));
}
