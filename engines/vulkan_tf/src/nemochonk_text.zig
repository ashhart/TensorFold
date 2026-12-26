//! NemoChonk (Mistral 5 Nano) Tekken v15 tokenizer, chat renderer, and thinking/tool parser for vulkan_tf.
const std = @import("std");
const tekken = @import("nemochonk_tekken.zig");
const os = @import("os.zig");
const server_req = @import("server_request.zig");

pub const Tekken = tekken.Tekken;
pub const ParsedToolCall = server_req.ParsedToolCall;

pub const BOS_ID: u32 = 1; // <s>
pub const EOS_ID: u32 = 2; // </s>

pub const NemochonkTokenizer = struct {
    a: std.mem.Allocator,
    tok: Tekken,

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !NemochonkTokenizer {
        const path = try std.fs.path.join(a, &.{ model_dir, "tekken.json" });
        defer a.free(path);
        const mapped = try os.mapFile(a, path);
        defer os.unmapFile(mapped);
        return .{
            .a = a,
            .tok = try Tekken.parse(a, mapped),
        };
    }

    pub fn deinit(self: *NemochonkTokenizer) void {
        self.tok.deinit();
    }

    pub fn vocabSize(self: *const NemochonkTokenizer) u32 {
        return self.tok.vocab_size;
    }

    pub fn isEos(_: *const NemochonkTokenizer, id: u32) bool {
        return id == EOS_ID;
    }

    pub fn encode(self: *const NemochonkTokenizer, a: std.mem.Allocator, text: []const u8, add_bos: bool) ![]u32 {
        const body = try self.tok.encodeAlloc(a, text, true);
        if (!add_bos or (body.len > 0 and body[0] == BOS_ID)) return body;
        defer a.free(body);
        const out = try a.alloc(u32, body.len + 1);
        out[0] = BOS_ID;
        @memcpy(out[1..], body);
        return out;
    }

    pub fn encodePlain(self: *const NemochonkTokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        return self.tok.encodeAlloc(a, text, false);
    }

    /// Return printable bytes for one token ID, including structural control tags for streaming parsing.
    pub fn tokenPiece(self: *const NemochonkTokenizer, id: u32) []const u8 {
        if (self.tok.tokenBytes(id)) |bytes| return bytes;
        if (id < self.tok.num_special) {
            const s = self.tok.specials[id].str;
            if (std.mem.eql(u8, s, "[THINK]") or
                std.mem.eql(u8, s, "[/THINK]") or
                std.mem.eql(u8, s, "[TOOL_CALLS]") or
                std.mem.eql(u8, s, "[ARGS]") or
                std.mem.eql(u8, s, "[CALL_ID]"))
            {
                return s;
            }
        }
        return "";
    }

    /// Decode a slice of token IDs to UTF-8 text (stripping control tokens except tool markers).
    pub fn decode(self: *const NemochonkTokenizer, a: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| {
            const piece = self.tokenPiece(id);
            if (piece.len > 0) try out.appendSlice(a, piece);
        }
        return out.toOwnedSlice(a);
    }

    fn appendContentText(a: std.mem.Allocator, out: *std.ArrayList(u8), val: ?std.json.Value) !void {
        const v = val orelse return;
        switch (v) {
            .string => |s| try out.appendSlice(a, s),
            .array => |arr| {
                for (arr.items) |part| {
                    if (part == .object) {
                        if (part.object.get("text")) |tv| if (tv == .string) {
                            try out.appendSlice(a, tv.string);
                        };
                    } else if (part == .string) {
                        try out.appendSlice(a, part.string);
                    }
                }
            },
            else => {},
        }
    }

    fn appendCompactJson(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
        switch (v) {
            .null => try out.appendSlice(a, "null"),
            .bool => |bv| try out.appendSlice(a, if (bv) "true" else "false"),
            .integer => |iv| {
                var nb: [32]u8 = undefined;
                try out.appendSlice(a, std.fmt.bufPrint(&nb, "{d}", .{iv}) catch unreachable);
            },
            .float => |fv| {
                var nb: [48]u8 = undefined;
                try out.appendSlice(a, std.fmt.bufPrint(&nb, "{d}", .{fv}) catch unreachable);
            },
            .number_string => |ns| try out.appendSlice(a, ns),
            .string => |s| {
                try out.append(a, '"');
                try server_req.appendJsonEscaped(a, out, s);
                try out.append(a, '"');
            },
            .array => |arr| {
                try out.append(a, '[');
                for (arr.items, 0..) |it, idx| {
                    if (idx > 0) try out.append(a, ',');
                    try appendCompactJson(a, out, it);
                }
                try out.append(a, ']');
            },
            .object => |obj| {
                try out.append(a, '{');
                var idx: usize = 0;
                var it = obj.iterator();
                while (it.next()) |e| {
                    if (idx > 0) try out.append(a, ',');
                    try out.append(a, '"');
                    try server_req.appendJsonEscaped(a, out, e.key_ptr.*);
                    try out.appendSlice(a, "\":");
                    try appendCompactJson(a, out, e.value_ptr.*);
                    idx += 1;
                }
                try out.append(a, '}');
            },
        }
    }

    fn appendSeg(self: *const NemochonkTokenizer, a: std.mem.Allocator, out: *std.ArrayList(u32), text: []const u8, allow_special: bool) !void {
        if (text.len == 0) return;
        const ids = try self.tok.encodeAlloc(a, text, allow_special);
        defer a.free(ids);
        try out.appendSlice(a, ids);
    }

    /// Encode a chat-completions `/v1/chat/completions` JSON object into exact Mistral 5 / Tekken v15 token IDs.
    pub fn encodeChatRequest(
        self: *const NemochonkTokenizer,
        a: std.mem.Allocator,
        obj: std.json.ObjectMap,
        enable_thinking: bool,
    ) ![]u32 {
        const messages_v = obj.get("messages") orelse return error.MissingMessages;
        if (messages_v != .array) return error.InvalidMessages;
        const items = messages_v.array.items;

        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        try out.append(a, BOS_ID);

        // Leading system / developer messages
        var start_idx: usize = 0;
        var sys_buf: std.ArrayList(u8) = .empty;
        defer sys_buf.deinit(a);
        while (start_idx < items.len) : (start_idx += 1) {
            const m = items[start_idx];
            if (m != .object) break;
            const role = if (m.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
            if (!std.mem.eql(u8, role, "system") and !std.mem.eql(u8, role, "developer")) break;
            var txt: std.ArrayList(u8) = .empty;
            defer txt.deinit(a);
            try appendContentText(a, &txt, m.object.get("content"));
            if (txt.items.len > 0) {
                if (sys_buf.items.len > 0) try sys_buf.appendSlice(a, "\n\n");
                try sys_buf.appendSlice(a, txt.items);
            }
        }
        if (sys_buf.items.len > 0) {
            try self.appendSeg(a, &out, "[SYSTEM_PROMPT]", true);
            try self.appendSeg(a, &out, sys_buf.items, false);
            try self.appendSeg(a, &out, "[/SYSTEM_PROMPT]", true);
        }

        // Model settings (reasoning_effort: low / high / max; xhigh->max, none omits block)
        const effort_str: ?[]const u8 = if (obj.get("reasoning_effort")) |ev| (if (ev == .string) ev.string else null) else null;
        const effort_none = if (effort_str) |e| (std.mem.eql(u8, e, "none") or std.mem.eql(u8, e, "off")) else false;
        if (!effort_none and (enable_thinking or effort_str != null)) {
            const eff = if (effort_str) |e| blk: {
                if (std.mem.eql(u8, e, "low") or std.mem.eql(u8, e, "minimal")) break :blk "low";
                if (std.mem.eql(u8, e, "max") or std.mem.eql(u8, e, "xhigh")) break :blk "max";
                break :blk "high";
            } else "high";
            var sbuf: [64]u8 = undefined;
            const settings = std.fmt.bufPrint(&sbuf, "{{\"reasoning_effort\":\"{s}\"}}", .{eff}) catch unreachable;
            try self.appendSeg(a, &out, "[MODEL_SETTINGS]", true);
            try self.appendSeg(a, &out, settings, false);
            try self.appendSeg(a, &out, "[/MODEL_SETTINGS]", true);
        }

        // Available tools
        if (obj.get("tools")) |tools| {
            if (tools == .array and tools.array.items.len > 0) {
                var tbuf: std.ArrayList(u8) = .empty;
                defer tbuf.deinit(a);
                try appendCompactJson(a, &tbuf, tools);
                try self.appendSeg(a, &out, "[AVAILABLE_TOOLS]", true);
                try self.appendSeg(a, &out, tbuf.items, false);
                try self.appendSeg(a, &out, "[/AVAILABLE_TOOLS]", true);
            }
        }

        // Conversation turns
        var i: usize = start_idx;
        while (i < items.len) : (i += 1) {
            const m = items[i];
            if (m != .object) return error.InvalidMessages;
            const role = if (m.object.get("role")) |rv| (if (rv == .string) rv.string else "") else "";
            var txt: std.ArrayList(u8) = .empty;
            defer txt.deinit(a);
            try appendContentText(a, &txt, m.object.get("content"));

            if (std.mem.eql(u8, role, "user")) {
                try self.appendSeg(a, &out, "[INST]", true);
                try self.appendSeg(a, &out, txt.items, false);
                try self.appendSeg(a, &out, "[/INST]", true);
            } else if (std.mem.eql(u8, role, "assistant")) {
                var rbuf: std.ArrayList(u8) = .empty;
                defer rbuf.deinit(a);
                try appendContentText(a, &rbuf, m.object.get("reasoning_content") orelse m.object.get("reasoning"));
                if (rbuf.items.len > 0) {
                    try self.appendSeg(a, &out, "[THINK]", true);
                    try self.appendSeg(a, &out, rbuf.items, false);
                    try self.appendSeg(a, &out, "[/THINK]", true);
                }
                if (txt.items.len > 0) try self.appendSeg(a, &out, txt.items, false);
                if (m.object.get("tool_calls")) |tcs| if (tcs == .array) {
                    for (tcs.array.items) |tc| if (tc == .object) {
                        const fn_obj = tc.object.get("function") orelse continue;
                        if (fn_obj != .object) continue;
                        const name = if (fn_obj.object.get("name")) |nv| (if (nv == .string) nv.string else "") else "";
                        var abuf: std.ArrayList(u8) = .empty;
                        defer abuf.deinit(a);
                        const args: []const u8 = if (fn_obj.object.get("arguments")) |av| switch (av) {
                            .string => |st| blk: {
                                const trimmed = std.mem.trim(u8, st, " \t\r\n");
                                break :blk if (trimmed.len > 0) trimmed else "{}";
                            },
                            .null => "{}",
                            else => blk: {
                                try appendCompactJson(a, &abuf, av);
                                break :blk abuf.items;
                            },
                        } else "{}";
                        try self.appendSeg(a, &out, "[TOOL_CALLS]", true);
                        try self.appendSeg(a, &out, name, false);
                        try self.appendSeg(a, &out, "[ARGS]", true);
                        try self.appendSeg(a, &out, args, false);
                    };
                };
                try out.append(a, EOS_ID);
            } else if (std.mem.eql(u8, role, "tool")) {
                try self.appendSeg(a, &out, "[TOOL_RESULTS]", true);
                try self.appendSeg(a, &out, txt.items, false);
                try self.appendSeg(a, &out, "[/TOOL_RESULTS]", true);
            } else if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
                try self.appendSeg(a, &out, "[SYSTEM_PROMPT]", true);
                try self.appendSeg(a, &out, txt.items, false);
                try self.appendSeg(a, &out, "[/SYSTEM_PROMPT]", true);
            }
        }
        return out.toOwnedSlice(a);
    }
};

fn skipWs(s: []const u8, start: usize) usize {
    var i = start;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
    return i;
}

const JsonScan = union(enum) { end: usize, broken: usize, incomplete };

/// Scan balanced JSON from `start`, aborting at a subsequent `[TOOL_CALLS]` boundary outside strings.
fn scanJson(s: []const u8, start: usize) JsonScan {
    if (start >= s.len) return .incomplete;
    const open_ch = s[start];
    const close_ch: u8 = switch (open_ch) {
        '{' => '}',
        '[' => ']',
        else => return .{ .broken = start },
    };
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    var i = start;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                in_str = false;
            }
        } else {
            if (depth > 0 and std.mem.startsWith(u8, s[i..], "[TOOL_CALLS]")) return .{ .broken = i };
            if (ch == '"') {
                in_str = true;
            } else if (ch == open_ch) {
                depth += 1;
            } else if (ch == close_ch) {
                depth -= 1;
                if (depth == 0) return .{ .end = i + 1 };
            }
        }
    }
    return .incomplete;
}

fn stripGluedCallId(name: []const u8) []const u8 {
    if (std.mem.indexOf(u8, name, "call_")) |pos| {
        if (pos > 0 and name.len - pos >= 12) return std.mem.trim(u8, name[0..pos], " \t\r\n");
    }
    return name;
}

/// Parse `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}`, `[TOOL_CALLS]name({...})`, or `[TOOL_CALLS]name{...}`.
pub fn parseOneMistralToolCall(
    a: std.mem.Allocator,
    buf: []const u8,
    next_call_idx: usize,
) !?struct { call: ParsedToolCall, consumed: usize } {
    const open_tag = "[TOOL_CALLS]";
    const args_tag = "[ARGS]";
    const id_tag = "[CALL_ID]";

    if (!std.mem.startsWith(u8, buf, open_tag)) return null;
    var start: usize = 0;
    while (true) {
        const body_start = skipWs(buf, start + open_tag.len);
        if (body_start >= buf.len) return null;

        const next_tag = std.mem.indexOfPos(u8, buf, body_start, open_tag);
        const search_end = next_tag orelse buf.len;
        // Pick whichever delimiter comes first before any next [TOOL_CALLS]: [ARGS], '(', or '{'.
        const args_pos = std.mem.indexOfPos(u8, buf[0..search_end], body_start, args_tag);
        const paren_pos = std.mem.indexOfScalarPos(u8, buf[0..search_end], body_start, '(');
        const brace_pos = std.mem.indexOfScalarPos(u8, buf[0..search_end], body_start, '{');

        var best: usize = search_end;
        var mode: u8 = 0; // 1=[ARGS], 2=paren, 3=bare
        if (args_pos) |p| if (p < best) {
            best = p;
            mode = 1;
        };
        if (paren_pos) |p| if (p < best) {
            best = p;
            mode = 2;
        };
        if (brace_pos) |p| if (p < best) {
            best = p;
            mode = 3;
        };
        if (mode == 0) {
            start = next_tag orelse return null;
            continue;
        }

        var name_end = best;
        var call_id_slice: []const u8 = "";
        if (std.mem.indexOfPos(u8, buf[0..best], body_start, id_tag)) |id_pos| {
            name_end = id_pos;
            call_id_slice = std.mem.trim(u8, buf[id_pos + id_tag.len .. best], " \t\r\n");
        }
        const name_slice = stripGluedCallId(std.mem.trim(u8, buf[body_start..name_end], " \t\r\n"));
        if (name_slice.len == 0) {
            start = next_tag orelse return null;
            continue;
        }

        const json_start = switch (mode) {
            1 => skipWs(buf, best + args_tag.len),
            2 => skipWs(buf, best + 1),
            else => best,
        };
        if (json_start >= buf.len) return null;
        const json_end = switch (scanJson(buf, json_start)) {
            .end => |v| v,
            .broken => |at| {
                start = std.mem.indexOfPos(u8, buf, at, open_tag) orelse return null;
                continue;
            },
            .incomplete => return null,
        };
        var consumed = json_end;
        if (mode == 2) {
            const close_p = skipWs(buf, json_end);
            if (close_p >= buf.len) return null;
            if (buf[close_p] != ')') {
                start = std.mem.indexOfPos(u8, buf, close_p, open_tag) orelse return null;
                continue;
            }
            consumed = close_p + 1;
        }

        const id_owned = if (call_id_slice.len > 0)
            try a.dupe(u8, call_id_slice)
        else
            try std.fmt.allocPrint(a, "call_{d}", .{next_call_idx});
        errdefer a.free(id_owned);

        const name_owned = try a.dupe(u8, name_slice);
        errdefer a.free(name_owned);

        const args_owned = try a.dupe(u8, buf[json_start..json_end]);
        errdefer a.free(args_owned);

        return .{
            .call = .{ .id = id_owned, .name = name_owned, .args_json = args_owned },
            .consumed = consumed,
        };
    }
}

fn testTekken(a: std.mem.Allocator) !NemochonkTokenizer {
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(a);
    try j.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":16,\"default_vocab_size\":272},\"special_tokens\":[");
    const specs = [_][]const u8{
        "<unk>",          "<s>",             "</s>",             "[INST]",
        "[/INST]",        "[TOOL_CALLS]",    "[ARGS]",           "[CALL_ID]",
        "[TOOL_RESULTS]", "[TOOL_CONTENT]",  "[/TOOL_RESULTS]",  "[THINK]",
        "[/THINK]",       "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]",
    };
    for (specs, 0..) |s, idx| {
        if (idx > 0) try j.append(a, ',');
        var buf: [96]u8 = undefined;
        const row = std.fmt.bufPrint(&buf, "{{\"rank\":{d},\"token_str\":\"{s}\",\"is_control\":true}}", .{ idx, s }) catch unreachable;
        try j.appendSlice(a, row);
    }
    try j.appendSlice(a, "],\"vocab\":[");
    var b64: [4]u8 = undefined;
    for (0..256) |b| {
        if (b > 0) try j.append(a, ',');
        const single = [_]u8{@intCast(b)};
        const enc = std.base64.standard.Encoder.encode(&b64, &single);
        var buf: [64]u8 = undefined;
        const row = std.fmt.bufPrint(&buf, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, enc }) catch unreachable;
        try j.appendSlice(a, row);
    }
    try j.appendSlice(a, "]}");
    return .{ .a = a, .tok = try Tekken.parse(a, j.items) };
}

test "encodeChatRequest serializes object, string, and null tool_calls arguments" {
    const a = std.testing.allocator;
    var nt = try testTekken(a);
    defer nt.deinit();

    const body =
        \\{"messages":[
        \\{"role":"user","content":"weather?"},
        \\{"role":"assistant","content":"","tool_calls":[
        \\{"id":"c1","type":"function","function":{"name":"lookup","arguments":{"city":"Paris","days":3,"ok":true}}},
        \\{"id":"c2","type":"function","function":{"name":"ping","arguments":"{\"host\":\"a\\\"b\"}"}},
        \\{"id":"c3","type":"function","function":{"name":"empty_str","arguments":""}},
        \\{"id":"c4","type":"function","function":{"name":"null_arg","arguments":null}}
        \\]}
        \\]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();

    const ids = try nt.encodeChatRequest(a, parsed.value.object, false);
    defer a.free(ids);
    const rendered = try nt.decode(a, ids);
    defer a.free(rendered);

    const want =
        "weather?" ++
        "[TOOL_CALLS]lookup[ARGS]{\"city\":\"Paris\",\"days\":3,\"ok\":true}" ++
        "[TOOL_CALLS]ping[ARGS]{\"host\":\"a\\\"b\"}" ++
        "[TOOL_CALLS]empty_str[ARGS]{}" ++
        "[TOOL_CALLS]null_arg[ARGS]{}";
    try std.testing.expectEqualStrings(want, rendered);
}

test "parseOneMistralToolCall round-trips serialized tool calls" {
    const a = std.testing.allocator;
    const raw = "[TOOL_CALLS]lookup[ARGS]{\"city\":\"Paris\",\"days\":3}";
    const res = (try parseOneMistralToolCall(a, raw, 0)).?;
    defer {
        a.free(res.call.id);
        a.free(res.call.name);
        a.free(res.call.args_json);
    }
    try std.testing.expectEqualStrings("lookup", res.call.name);
    try std.testing.expectEqualStrings("{\"city\":\"Paris\",\"days\":3}", res.call.args_json);
    try std.testing.expectEqual(raw.len, res.consumed);
}

test "parseOneMistralToolCall recovers subsequent call after unbalanced JSON containers" {
    const a = std.testing.allocator;
    const broken_first = "[TOOL_CALLS]eval[ARGS]{\"a\":[{\"x\":\"1\"}[TOOL_CALLS]read[ARGS]{\"path\":\"package.json\"}";
    const res = (try parseOneMistralToolCall(a, broken_first, 0)).?;
    defer {
        a.free(res.call.id);
        a.free(res.call.name);
        a.free(res.call.args_json);
    }
    try std.testing.expectEqualStrings("read", res.call.name);
    try std.testing.expectEqualStrings("{\"path\":\"package.json\"}", res.call.args_json);
    try std.testing.expectEqual(broken_first.len, res.consumed);

    const broken_paren = "[TOOL_CALLS]eval({\"a\":[{\"x\":\"1\"}[TOOL_CALLS]read[ARGS]{\"path\":\"main.zig\"}";
    const res2 = (try parseOneMistralToolCall(a, broken_paren, 1)).?;
    defer {
        a.free(res2.call.id);
        a.free(res2.call.name);
        a.free(res2.call.args_json);
    }
    try std.testing.expectEqualStrings("read", res2.call.name);
    try std.testing.expectEqualStrings("{\"path\":\"main.zig\"}", res2.call.args_json);
    try std.testing.expectEqual(broken_paren.len, res2.consumed);
}

test "parseOneMistralToolCall preserves literal [TOOL_CALLS] inside JSON string arguments" {
    const a = std.testing.allocator;
    const tag_in_str = "[TOOL_CALLS]read[ARGS]{\"path\":\"a[TOOL_CALLS]b\"}";
    const res = (try parseOneMistralToolCall(a, tag_in_str, 0)).?;
    defer {
        a.free(res.call.id);
        a.free(res.call.name);
        a.free(res.call.args_json);
    }
    try std.testing.expectEqualStrings("read", res.call.name);
    try std.testing.expectEqualStrings("{\"path\":\"a[TOOL_CALLS]b\"}", res.call.args_json);
    try std.testing.expectEqual(tag_in_str.len, res.consumed);
}

test "encodeChatRequest omits [TOOL_CONTENT] in Tekken v15 tool results" {
    const a = std.testing.allocator;
    var nt = try testTekken(a);
    defer nt.deinit();

    const body =
        \\{"messages":[
        \\{"role":"user","content":"Check both"},
        \\{"role":"assistant","tool_calls":[
        \\{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},
        \\{"id":"b","type":"function","function":{"name":"grep","arguments":"{}"}}
        \\]},
        \\{"role":"tool","tool_call_id":"a","content":"one"},
        \\{"role":"tool","tool_call_id":"b","content":"two"}
        \\]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();

    const ids = try nt.encodeChatRequest(a, parsed.value.object, true);
    defer a.free(ids);

    const tool_res: u32 = 8;
    const tool_content: u32 = 9;
    const tool_res_end: u32 = 10;
    try std.testing.expectEqualStrings("[TOOL_RESULTS]", nt.tok.specials[tool_res].str);
    try std.testing.expectEqualStrings("[TOOL_CONTENT]", nt.tok.specials[tool_content].str);
    try std.testing.expectEqualStrings("[/TOOL_RESULTS]", nt.tok.specials[tool_res_end].str);
    try std.testing.expect(std.mem.indexOfScalar(u32, ids, tool_content) == null);
    const one = try nt.encodePlain(a, "one");
    defer a.free(one);
    const two = try nt.encodePlain(a, "two");
    defer a.free(two);
    var suffix: std.ArrayList(u32) = .empty;
    defer suffix.deinit(a);
    try suffix.append(a, tool_res);
    try suffix.appendSlice(a, one);
    try suffix.append(a, tool_res_end);
    try suffix.append(a, tool_res);
    try suffix.appendSlice(a, two);
    try suffix.append(a, tool_res_end);
    try std.testing.expect(std.mem.endsWith(u32, ids, suffix.items));
}
