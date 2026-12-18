//! Vulkan request JSON, stops and Inkling chat/tool payloads.
const std = @import("std");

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

    pub fn findEarliest(self: StopMatcher, text: []const u8) ?usize {
        var best: ?usize = null;
        const n = @min(self.count, self.stops.len);
        for (self.stops[0..n]) |s| {
            if (s.len == 0) continue;
            if (std.mem.indexOf(u8, text, s)) |pos| {
                if (best == null or pos < best.?) best = pos;
            }
        }
        return best;
    }
};

const Utf8Span = struct { len: usize, ok: bool };

// Bytes of the sequence led by `s[0]` (>= 0x80), or of its maximal ill-formed subpart if it is not well formed.
fn utf8Span(s: []const u8) Utf8Span {
    const Lead = struct { need: usize, lo: u8, hi: u8 };
    const lead: Lead = switch (s[0]) {
        0xC2...0xDF => .{ .need = 1, .lo = 0x80, .hi = 0xBF },
        0xE0 => .{ .need = 2, .lo = 0xA0, .hi = 0xBF },
        0xE1...0xEC, 0xEE, 0xEF => .{ .need = 2, .lo = 0x80, .hi = 0xBF },
        0xED => .{ .need = 2, .lo = 0x80, .hi = 0x9F },
        0xF0 => .{ .need = 3, .lo = 0x90, .hi = 0xBF },
        0xF1...0xF3 => .{ .need = 3, .lo = 0x80, .hi = 0xBF },
        0xF4 => .{ .need = 3, .lo = 0x80, .hi = 0x8F },
        else => return .{ .len = 1, .ok = false },
    };
    var lo = lead.lo;
    var hi = lead.hi;
    var n: usize = 1;
    while (n <= lead.need) : (n += 1) {
        if (n >= s.len or s[n] < lo or s[n] > hi) return .{ .len = n, .ok = false };
        lo = 0x80;
        hi = 0xBF;
    }
    return .{ .len = n, .ok = true };
}

pub fn appendJsonEscaped(a: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (ch >= 0x80) {
            // Model text can stop inside a character; JSON must be UTF-8, so ill-formed bytes become U+FFFD.
            const span = utf8Span(s[i..]);
            try out.appendSlice(a, if (span.ok) s[i..][0..span.len] else &std.unicode.replacement_character_utf8);
            i += span.len - 1;
            continue;
        }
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
        .integer => |i| if (i >= 0) (std.math.cast(usize, i) orelse std.math.maxInt(usize)) else fallback,
        else => fallback,
    };
}

pub fn getJsonU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) u32 {
    return std.math.cast(u32, getJsonUsize(obj, key, fallback)) orelse std.math.maxInt(u32);
}

pub fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, fallback: f32) f32 {
    const v = obj.get(key) orelse return fallback;
    const out: f32 = switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => return fallback,
    };
    return if (std.math.isFinite(out)) out else fallback;
}

pub fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, fallback: bool) bool {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .bool => |b| b,
        else => fallback,
    };
}

pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    args_json: []u8,

    pub fn deinit(self: *ParsedToolCall, a: std.mem.Allocator) void {
        a.free(self.id);
        a.free(self.name);
        a.free(self.args_json);
    }
};

const max_json_depth: usize = 64;

fn appendCompactJson(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, sort_keys: bool) !void {
    return appendCompactJsonDepth(a, out, v, sort_keys, 0);
}

fn appendCompactJsonDepth(a: std.mem.Allocator, out: *std.ArrayList(u8), v: std.json.Value, sort_keys: bool, depth: usize) !void {
    if (depth > max_json_depth) return error.JsonTooDeep;
    switch (v) {
        .null => try out.appendSlice(a, "null"),
        .bool => |b| try out.appendSlice(a, if (b) "true" else "false"),
        .integer => |i| try out.print(a, "{d}", .{i}),
        .float => |f| if (std.math.isFinite(f)) try out.print(a, "{d}", .{f}) else try out.appendSlice(a, "null"),
        .number_string => |ns| try out.appendSlice(a, ns),
        .string => |s| {
            try out.append(a, '"');
            try appendJsonEscaped(a, out, s);
            try out.append(a, '"');
        },
        .array => |arr| {
            try out.append(a, '[');
            for (arr.items, 0..) |it, idx| {
                if (idx > 0) try out.append(a, ',');
                try appendCompactJsonDepth(a, out, it, sort_keys, depth + 1);
            }
            try out.append(a, ']');
        },
        .object => |obj| {
            try out.append(a, '{');
            if (sort_keys and obj.count() > 1) {
                var keys = try a.alloc([]const u8, obj.count());
                defer a.free(keys);
                var ki: usize = 0;
                var it = obj.iterator();
                while (it.next()) |e| {
                    keys[ki] = e.key_ptr.*;
                    ki += 1;
                }
                std.mem.sort([]const u8, keys, {}, struct {
                    fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.order(u8, lhs, rhs) == .lt;
                    }
                }.lt);
                for (keys, 0..) |k, idx| {
                    if (idx > 0) try out.append(a, ',');
                    try out.append(a, '"');
                    try appendJsonEscaped(a, out, k);
                    try out.appendSlice(a, "\":");
                    try appendCompactJsonDepth(a, out, obj.get(k).?, sort_keys, depth + 1);
                }
            } else {
                var idx: usize = 0;
                var it = obj.iterator();
                while (it.next()) |e| {
                    if (idx > 0) try out.append(a, ',');
                    try out.append(a, '"');
                    try appendJsonEscaped(a, out, e.key_ptr.*);
                    try out.appendSlice(a, "\":");
                    try appendCompactJsonDepth(a, out, e.value_ptr.*, sort_keys, depth + 1);
                    idx += 1;
                }
            }
            try out.append(a, '}');
        },
    }
}

/// Server tool-call ids restart at call_0 in every reply, so the nearest earlier assistant call with the id wins.
fn lookupToolNameById(earlier: []const std.json.Value, tool_call_id: []const u8) ?[]const u8 {
    var i = earlier.len;
    while (i > 0) {
        i -= 1;
        const item = earlier[i];
        if (item != .object) continue;
        const mo = item.object;
        const rv = mo.get("role") orelse continue;
        if (rv != .string or !std.mem.eql(u8, rv.string, "assistant")) continue;
        const tcs = mo.get("tool_calls") orelse continue;
        if (tcs != .array) continue;
        for (tcs.array.items) |tc| {
            if (tc != .object) continue;
            const idv = tc.object.get("id") orelse continue;
            if (idv != .string or !std.mem.eql(u8, idv.string, tool_call_id)) continue;
            const fnv = tc.object.get("function") orelse continue;
            if (fnv != .object) continue;
            const nv = fnv.object.get("name") orelse continue;
            if (nv == .string and nv.string.len > 0) return nv.string;
        }
    }
    return null;
}

pub fn formatInkling2ChatRequest(a: std.mem.Allocator, obj: std.json.ObjectMap, msgs: []const std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);

    if (obj.get("tools")) |tv| {
        if (tv == .array and tv.array.items.len > 0) {
            try out.appendSlice(a, "<|message_system|>tool_declare<|content_xml|>[");
            var emitted_tools: usize = 0;
            for (tv.array.items) |t_item| {
                if (t_item != .object) continue;
                const to = t_item.object;
                const fn_obj = if (to.get("function")) |fv| (if (fv == .object) fv.object else to) else to;
                const name_v = fn_obj.get("name") orelse continue;
                if (name_v != .string or name_v.string.len == 0) continue;
                const desc_s: []const u8 = if (fn_obj.get("description")) |dv| (if (dv == .string) dv.string else "") else "";
                const type_s: []const u8 = if (to.get("type")) |ty| (if (ty == .string and ty.string.len > 0) ty.string else "function") else "function";
                if (emitted_tools > 0) try out.append(a, ',');
                try out.appendSlice(a, "{\"description\":\"");
                try appendJsonEscaped(a, &out, desc_s);
                try out.appendSlice(a, "\",\"name\":\"");
                try appendJsonEscaped(a, &out, name_v.string);
                try out.appendSlice(a, "\",\"parameters\":");
                if (fn_obj.get("parameters")) |pv| {
                    try appendCompactJson(a, &out, pv, true);
                } else {
                    try out.appendSlice(a, "{}");
                }
                try out.appendSlice(a, ",\"type\":\"");
                try appendJsonEscaped(a, &out, type_s);
                try out.appendSlice(a, "\"}");
                emitted_tools += 1;
            }
            try out.appendSlice(a, "]<|end_message|>");
        }
    }

    var eff_buf: @import("inkling2_effort.zig").Buffer = undefined;
    const effort = @import("inkling2_effort.zig").resolve(obj, &eff_buf);
    var effort_emitted = false;

    for (msgs, 0..) |item, mi| {
        if (item != .object) continue;
        const mo = item.object;
        const rv = mo.get("role") orelse continue;
        if (rv != .string) continue;
        const raw_role = rv.string;
        const is_sys = std.mem.eql(u8, raw_role, "system") or std.mem.eql(u8, raw_role, "developer");
        const is_asst = std.mem.eql(u8, raw_role, "assistant") or std.mem.eql(u8, raw_role, "model");
        const is_tool = std.mem.eql(u8, raw_role, "tool");

        if (!effort_emitted and !is_sys) {
            try out.appendSlice(a, "<|message_system|><|content_text|>Thinking effort level: ");
            try out.appendSlice(a, effort);
            try out.appendSlice(a, "<|end_message|>");
            effort_emitted = true;
        }

        const rtok: []const u8 = if (is_sys)
            "<|message_system|>"
        else if (is_asst)
            "<|message_model|>"
        else if (is_tool)
            "<|message_tool|>"
        else
            "<|message_user|>";

        var header_name: []const u8 = "";
        if (is_tool) {
            if (mo.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) header_name = nv.string;
            }
            if (header_name.len == 0) {
                if (mo.get("tool_call_id")) |idv| {
                    if (idv == .string and idv.string.len > 0) {
                        header_name = lookupToolNameById(msgs[0..mi], idv.string) orelse "";
                    }
                }
            }
        } else if (is_asst) {
            if (mo.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) header_name = nv.string;
            }
        }

        const has_rc = is_asst and blk: {
            const rc = mo.get("reasoning_content") orelse break :blk false;
            break :blk (rc == .string and rc.string.len > 0);
        };
        const has_tcs = is_asst and blk: {
            const tc = mo.get("tool_calls") orelse break :blk false;
            break :blk (tc == .array and tc.array.items.len > 0);
        };

        if (has_rc) {
            try out.appendSlice(a, rtok);
            try out.appendSlice(a, header_name);
            try out.appendSlice(a, "<|content_thinking|>");
            try out.appendSlice(a, mo.get("reasoning_content").?.string);
            try out.appendSlice(a, "<|end_message|>");
        }

        if (mo.get("content")) |cv| {
            if (cv == .string) {
                if (cv.string.len > 0 or !(is_asst and (has_tcs or has_rc))) {
                    try out.appendSlice(a, rtok);
                    try out.appendSlice(a, header_name);
                    try out.appendSlice(a, "<|content_text|>");
                    try out.appendSlice(a, cv.string);
                    try out.appendSlice(a, "<|end_message|>");
                }
            } else if (cv == .array) {
                for (cv.array.items) |part| {
                    if (part == .string) {
                        try out.appendSlice(a, rtok);
                        try out.appendSlice(a, header_name);
                        try out.appendSlice(a, "<|content_text|>");
                        try out.appendSlice(a, part.string);
                        try out.appendSlice(a, "<|end_message|>");
                    } else if (part == .object) {
                        if (part.object.get("text")) |tv| {
                            if (tv == .string) {
                                try out.appendSlice(a, rtok);
                                try out.appendSlice(a, header_name);
                                try out.appendSlice(a, "<|content_text|>");
                                try out.appendSlice(a, tv.string);
                                try out.appendSlice(a, "<|end_message|>");
                            }
                        }
                    }
                }
            } else if (!(is_asst and (has_tcs or has_rc))) {
                try out.appendSlice(a, rtok);
                try out.appendSlice(a, header_name);
                try out.appendSlice(a, "<|content_text|><|end_message|>");
            }
        } else if (!(is_asst and (has_tcs or has_rc))) {
            try out.appendSlice(a, rtok);
            try out.appendSlice(a, header_name);
            try out.appendSlice(a, "<|content_text|><|end_message|>");
        }

        if (has_tcs) {
            for (mo.get("tool_calls").?.array.items) |tc_val| {
                if (tc_val != .object) continue;
                const fn_v = tc_val.object.get("function") orelse continue;
                if (fn_v != .object) continue;
                const fn_name_v = fn_v.object.get("name") orelse continue;
                if (fn_name_v != .string or fn_name_v.string.len == 0) continue;
                try out.appendSlice(a, "<|message_model|>");
                try out.appendSlice(a, fn_name_v.string);
                try out.appendSlice(a, "<|content_invoke_tool_json|>{\"name\":\"");
                try appendJsonEscaped(a, &out, fn_name_v.string);
                try out.appendSlice(a, "\",\"args\":");
                if (fn_v.object.get("arguments")) |av| {
                    if (av == .string) {
                        const parsed_args = std.json.parseFromSlice(std.json.Value, a, av.string, .{}) catch null;
                        if (parsed_args) |pa| {
                            defer pa.deinit();
                            try appendCompactJson(a, &out, pa.value, true);
                        } else {
                            try out.appendSlice(a, "{}");
                        }
                    } else if (av == .object) {
                        try appendCompactJson(a, &out, av, true);
                    } else {
                        try out.appendSlice(a, "{}");
                    }
                } else {
                    try out.appendSlice(a, "{}");
                }
                try out.appendSlice(a, "}<|end_message|>");
            }
        }

        if (is_asst) {
            try out.appendSlice(a, "<|content_model_end_sampling|>");
        }
    }

    if (!effort_emitted) {
        try out.appendSlice(a, "<|message_system|><|content_text|>Thinking effort level: ");
        try out.appendSlice(a, effort);
        try out.appendSlice(a, "<|end_message|>");
    }

    return out.toOwnedSlice(a);
}

pub fn parseInkling2ToolPayload(a: std.mem.Allocator, index: usize, header_name: []const u8, payload: []const u8) !ParsedToolCall {
    const trimmed = std.mem.trim(u8, payload, " \t\r\n");
    const hdr_trimmed = std.mem.trim(u8, header_name, " \t\r\n");
    var name_owned: ?[]u8 = null;
    errdefer if (name_owned) |no| a.free(no);
    var args_owned: ?[]u8 = null;
    errdefer if (args_owned) |ao| a.free(ao);

    if (std.json.parseFromSlice(std.json.Value, a, trimmed, .{})) |parsed| {
        defer parsed.deinit();
        if (parsed.value == .object) {
            const o = parsed.value.object;
            if (o.get("name")) |nv| {
                if (nv == .string and nv.string.len > 0) {
                    name_owned = try a.dupe(u8, nv.string);
                }
            }
            if (o.get("args") orelse o.get("arguments")) |av| {
                if (av == .string) {
                    args_owned = try a.dupe(u8, av.string);
                } else {
                    var ab: std.ArrayList(u8) = .empty;
                    errdefer ab.deinit(a);
                    try appendCompactJson(a, &ab, av, false);
                    args_owned = try ab.toOwnedSlice(a);
                }
            } else {
                var ab: std.ArrayList(u8) = .empty;
                errdefer ab.deinit(a);
                try appendCompactJson(a, &ab, parsed.value, false);
                args_owned = try ab.toOwnedSlice(a);
            }
        }
    } else |_| {}

    const id_s = try std.fmt.allocPrint(a, "call_{d}", .{index});
    errdefer a.free(id_s);
    const name_s = name_owned orelse try a.dupe(u8, if (hdr_trimmed.len > 0) hdr_trimmed else "tool");
    name_owned = null;
    errdefer a.free(name_s);
    const args_s = args_owned orelse try a.dupe(u8, if (trimmed.len > 0) trimmed else "{}");
    return .{ .id = id_s, .name = name_s, .args_json = args_s };
}

test "inkling2 chat request formatting and tool call payload parsing" {
    const a = std.testing.allocator;
    const req_json =
        \\{"reasoning_effort":"medium","tools":[{"type":"function","function":{"name":"read","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Read a.txt"},{"role":"assistant","reasoning_content":"Check a.txt","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.txt\"}"}}]},{"role":"tool","tool_call_id":"call_0","content":"hello"}]}
    ;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, req_json, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const rendered = try formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items);
    defer a.free(rendered);

    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_system|>tool_declare<|content_xml|>[") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_model|><|content_thinking|>Check a.txt<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.txt\"}}<|end_message|><|content_model_end_sampling|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_tool|>read<|content_text|>hello<|end_message|>") != null);

    var tc = try parseInkling2ToolPayload(a, 0, "read", "{\"name\":\"read\",\"args\":{\"path\":\"a.txt\"}}");
    defer tc.deinit(a);
    try std.testing.expectEqualStrings("call_0", tc.id);
    try std.testing.expectEqualStrings("read", tc.name);
    try std.testing.expectEqualStrings("{\"path\":\"a.txt\"}", tc.args_json);
}

test "request JSON numbers wider than u32 clamp instead of panicking" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"top_k\":5000000000,\"max_tokens\":9999999999,\"seed\":42,\"arr\":[16,5000000000,32]}", .{});
    defer parsed.deinit();
    const obj = parsed.value.object;

    // In-range values pass through; wider-than-u32 values clamp to u32 max.
    try std.testing.expectEqual(@as(u32, 42), getJsonU32(obj, "seed", 0));
    try std.testing.expectEqual(std.math.maxInt(u32), getJsonU32(obj, "top_k", 0));
    try std.testing.expectEqual(std.math.maxInt(u32), getJsonU32(obj, "max_tokens", 128));
    // Missing keys still fall back.
    try std.testing.expectEqual(@as(u32, 7), getJsonU32(obj, "absent", 7));

    // Per-stream max_tokens entries skip ids wider than u32.
    const items = obj.get("arr").?.array.items;
    var kept: usize = 0;
    for (items) |it| {
        if (it == .integer and it.integer >= 0) {
            const v = std.math.cast(u32, it.integer) orelse continue;
            try std.testing.expect(v == 16 or v == 32);
            kept += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), kept);
}

test "getJsonF32 falls back on non-finite floats and StopMatcher guards count and empty stops" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        a,
        "{\"temperature\":1e300,\"presence_penalty\":-1e300,\"top_p\":0.9,\"min_p\":1}",
        .{},
    );
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqual(@as(f32, 0.7), getJsonF32(obj, "temperature", 0.7));
    try std.testing.expectEqual(@as(f32, 0.0), getJsonF32(obj, "presence_penalty", 0.0));
    try std.testing.expectEqual(@as(f32, 0.9), getJsonF32(obj, "top_p", 1.0));
    try std.testing.expectEqual(@as(f32, 1.0), getJsonF32(obj, "min_p", 0.0));

    var empty_stop: StopMatcher = .{ .count = 1, .max_len = 1 };
    empty_stop.stops[0] = "";
    try std.testing.expectEqual(@as(?usize, null), empty_stop.findEarliest("hello"));

    var wide_count: StopMatcher = .{ .count = 12, .max_len = 3 };
    for (&wide_count.stops) |*slot| slot.* = "";
    wide_count.stops[0] = "END";
    try std.testing.expectEqual(@as(?usize, 3), wide_count.findEarliest("abcEND"));
}

test "appendJsonEscaped replaces ill-formed UTF-8 so a reply cut inside a character stays valid JSON" {
    const a = std.testing.allocator;
    const fffd = "\xEF\xBF\xBD";
    const cases = [_]struct { in: []const u8, want: []const u8 }{
        .{ .in = "ok\xF0\x9F", .want = "ok" ++ fffd },
        .{ .in = "a\xC3(b", .want = "a" ++ fffd ++ "(b" },
        .{ .in = "\x80\xFF", .want = fffd ++ fffd },
        .{ .in = "\xED\xA0\x80", .want = fffd ++ fffd ++ fffd },
        .{ .in = "\xC0\xAF\xF4\x90\x80\x80", .want = fffd ++ fffd ++ fffd ++ fffd ++ fffd ++ fffd },
        .{ .in = "\xE2\x82\xAC \xF0\x9F\x98\x80 \xC3\xA9\x7F\"\n", .want = "\xE2\x82\xAC \xF0\x9F\x98\x80 \xC3\xA9\x7F\\\"\\n" },
    };
    for (cases) |c| {
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try out.append(a, '"');
        try appendJsonEscaped(a, &out, c.in);
        try out.append(a, '"');
        try std.testing.expectEqualStrings(c.want, out.items[1 .. out.items.len - 1]);
        const parsed = try std.json.parseFromSlice([]const u8, a, out.items, .{});
        defer parsed.deinit();
    }
}
