//! Bounded request-local schema patterns; proposals are guesses accepted only by the lane target verifier.
const std = @import("std");
const json = @import("json");
const lanes = @import("lanes");
const Allocator = std.mem.Allocator;
const Value = json.Value;

pub const max_patterns = 64;
pub const max_tokens = 8192;
pub const max_pattern_tokens = 256;
pub const max_text_bytes = 1024;
pub const max_tools = 32;
pub const max_keys = 16;

pub const Options = struct { enabled: bool = false, min_match: usize = 6 };

pub const Draft = struct {
    a: Allocator,
    patterns: [max_patterns][]const u32 = undefined,
    count: usize = 0,
    tokens: usize = 0,
    matched: usize = 0,
    minimum: usize = 6,

    pub fn init(a: Allocator, tools: []const Value, codec: lanes.proposer.TextCodec, options: Options) !Draft {
        var s: Draft = .{ .a = a, .minimum = @max(1, options.min_match) };
        if (!options.enabled or tools.len == 0) return s;
        errdefer s.deinit();
        var ordered: [max_tools]Value = undefined;
        const count = @min(tools.len, ordered.len);
        @memcpy(ordered[0..count], tools[0..count]);
        std.mem.sort(Value, ordered[0..count], {}, toolLess);
        for ([_][]const u8{ "<tool_call>", "</tool_call>", "}}\n</tool_call>" }) |text|
            try s.add(codec, text);
        for (ordered[0..count]) |tool| {
            const function = tool.get("function") orelse tool;
            const name = toolName(tool);
            if (name.len == 0 or name.len > 256) continue;
            const quoted = try json.stringify(a, .{ .string = name }, .{ .ascii = false });
            defer a.free(quoted);
            var buf: [max_text_bytes]u8 = undefined;
            for ([_][]const u8{ "", "<tool_call>\n" }) |prefix| {
                const compact = std.fmt.bufPrint(&buf, "{s}{{\"name\":{s},\"arguments\":{{", .{ prefix, quoted }) catch continue;
                try s.add(codec, compact);
                const spaced = std.fmt.bufPrint(&buf, "{s}{{\"name\": {s}, \"arguments\": {{", .{ prefix, quoted }) catch continue;
                try s.add(codec, spaced);
            }
            const parameters = function.get("parameters") orelse continue;
            const required = parameters.get("required") orelse continue;
            if (required != .array) continue;
            var keys: [max_keys][]const u8 = undefined;
            var n: usize = 0;
            for (required.array[0..@min(required.array.len, max_keys)]) |key| {
                if (key != .string or key.string.len == 0 or key.string.len > 256) continue;
                keys[n] = key.string;
                n += 1;
            }
            std.mem.sort([]const u8, keys[0..n], {}, textLess);
            for (keys[0..n]) |key| {
                const qkey = try json.stringify(a, .{ .string = key }, .{ .ascii = false });
                defer a.free(qkey);
                const properties = parameters.get("properties") orelse .null;
                const property = properties.get(key) orelse .null;
                const string = if (property.typeIs("string")) "\"" else "";
                for ([_][]const u8{ "", " " }) |space| {
                    const field = std.fmt.bufPrint(&buf, "{s}:{s}{s}", .{ qkey, space, string }) catch continue;
                    try s.add(codec, field);
                    const envelope = std.fmt.bufPrint(&buf, "{{\"name\":{s},\"arguments\":{{{s}:{s}{s}", .{ quoted, qkey, space, string }) catch continue;
                    try s.add(codec, envelope);
                }
            }
        }
        return s;
    }

    pub fn deinit(s: *Draft) void {
        for (s.patterns[0..s.count]) |ids| s.a.free(ids);
        s.count = 0;
        s.tokens = 0;
    }

    fn add(s: *Draft, codec: lanes.proposer.TextCodec, text: []const u8) !void {
        if (s.count == max_patterns or s.tokens == max_tokens or text.len > max_text_bytes) return;
        const ids = codec.encode(codec.ctx, s.a, text) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return,
        };
        errdefer s.a.free(ids);
        if (ids.len == 0 or ids.len > max_pattern_tokens or ids.len > max_tokens - s.tokens) {
            s.a.free(ids);
            return;
        }
        for (s.patterns[0..s.count]) |prior| if (std.mem.eql(u32, prior, ids)) {
            s.a.free(ids);
            return;
        };
        s.patterns[s.count] = ids;
        s.count += 1;
        s.tokens += ids.len;
    }

    pub fn proposer(s: *Draft) lanes.proposer.Proposer {
        return .{ .ptr = s, .vtable = &.{ .propose = proposeFn, .propose_after = afterFn, .last_match = lastMatch } };
    }

    pub fn propose(s: *Draft, history: []const u32, tail: []const u32, limit: usize) []const u32 {
        s.matched = 0;
        if (s.count == 0 or limit == 0) return &.{};
        const total = history.len + tail.len;
        var best: []const u32 = &.{};
        for (s.patterns[0..s.count]) |pattern| {
            for (1..pattern.len) |end| {
                var n: usize = 0;
                while (n < @min(end, total)) : (n += 1) {
                    const at = total - n - 1;
                    const token = if (at < history.len) history[at] else tail[at - history.len];
                    if (token != pattern[end - n - 1]) break;
                }
                if (n >= s.minimum and n > s.matched) {
                    s.matched = n;
                    best = pattern[end..][0..@min(limit, pattern.len - end)];
                }
            }
        }
        return best;
    }

    fn proposeFn(ptr: *anyopaque, history: []const u32, limit: i64) anyerror![]const u32 {
        return afterFn(ptr, history, &.{}, limit);
    }

    fn afterFn(ptr: *anyopaque, history: []const u32, tail: []const u32, limit: i64) anyerror![]const u32 {
        const s: *Draft = @ptrCast(@alignCast(ptr));
        return s.propose(history, tail, @intCast(@max(0, limit)));
    }

    fn lastMatch(ptr: *anyopaque) i64 {
        const s: *Draft = @ptrCast(@alignCast(ptr));
        return @intCast(s.matched);
    }
};

fn toolName(tool: Value) []const u8 {
    return std.mem.trim(u8, (tool.get("function") orelse tool).strField("name") orelse "", " \t\r\n");
}

fn toolLess(_: void, a: Value, b: Value) bool {
    return std.mem.lessThan(u8, toolName(a), toolName(b));
}

fn textLess(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

pub fn enabled(cx: *@import("errors.zig").Cx, fields: Value) @import("errors.zig").Refused!bool {
    const v = fields.get("tool_boilerplate_draft") orelse return false;
    if (v != .bool) return cx.refuse("tool_boilerplate_draft must be a boolean");
    return v.bool;
}
