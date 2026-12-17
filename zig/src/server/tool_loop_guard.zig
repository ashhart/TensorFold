//! Completed-call repetition stops at the response boundary; no prompt or engine state is reachable here.
const std = @import("std");
const json = @import("json");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Sha = std.crypto.hash.sha2.Sha256;

pub const max_window = 128;
pub const max_argument_bytes = 65536;
pub const max_depth = 32;
pub const max_members = 128;
pub const max_nodes = 4096;
pub const code = "tool_call_loop";

pub const Guard = struct {
    threshold: u32 = 0,
    previous: ?[32]u8 = null,
    consecutive: u32 = 0,

    pub fn reset(s: *Guard) void {
        s.previous = null;
        s.consecutive = 0;
    }

    pub fn observe(s: *Guard, a: Allocator, name: []const u8, arguments: Value) Allocator.Error!bool {
        if (s.threshold == 0) return false;
        const key = (try identity(a, name, arguments)) orelse {
            s.reset();
            return false;
        };
        const same = if (s.previous) |old| std.mem.eql(u8, &old, &key) else false;
        s.consecutive = if (same) s.consecutive +| 1 else 1;
        s.previous = key;
        return s.consecutive >= s.threshold;
    }

    pub fn call(s: *Guard, a: Allocator, value: Value) Allocator.Error!bool {
        if (s.threshold == 0) return false;
        const function = value.get("function") orelse value;
        const name = function.strField("name") orelse {
            s.reset();
            return false;
        };
        return s.observe(a, name, function.get("arguments") orelse .null);
    }

    pub fn history(s: *Guard, a: Allocator, messages: Value) Allocator.Error!void {
        if (s.threshold == 0 or messages != .array) return;
        var first = messages.array.len;
        var skip: usize = 0;
        var calls: usize = 0;
        while (first > 0) {
            const message = messages.array[first - 1];
            const role = message.strField("role") orelse "";
            if (!std.mem.eql(u8, role, "assistant") and !std.mem.eql(u8, role, "tool")) break;
            if (std.mem.eql(u8, role, "assistant")) {
                const list = message.get("tool_calls") orelse break;
                if (list != .array or list.array.len == 0) break;
                const take = @min(list.array.len, max_window - calls);
                skip = list.array.len - take;
                calls += take;
            }
            first -= 1;
            if (calls == max_window or messages.array.len - first == max_window * 2) break;
        }
        for (messages.array[first..], first..) |message, i| {
            if (!std.mem.eql(u8, message.strField("role") orelse "", "assistant")) continue;
            const list = message.get("tool_calls") orelse continue;
            if (list != .array) continue;
            for (list.array[if (i == first) skip else 0..]) |c| _ = try s.call(a, c);
        }
    }
};

pub fn threshold(fields: Value) u32 {
    const n = (fields.get("tool_loop_threshold") orelse return 0).int64() orelse return 0;
    return if (n >= 2 and n <= max_window) @intCast(n) else 0;
}

pub fn validate(cx: *@import("errors.zig").Cx, fields: Value) @import("errors.zig").Refused!void {
    const v = fields.get("tool_loop_threshold") orelse return;
    const n = v.int64() orelse return cx.refuse("tool_loop_threshold must be 0 or an integer from 2 to 128");
    if (n != 0 and (n < 2 or n > max_window)) return cx.refuse("tool_loop_threshold must be 0 or an integer from 2 to 128");
}

pub fn identity(a: Allocator, name: []const u8, arguments: Value) Allocator.Error!?[32]u8 {
    const canonical_name = std.mem.trim(u8, name, " \t\r\n");
    if (canonical_name.len == 0 or canonical_name.len > 256) return null;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const args = if (arguments == .string) blk: {
        if (arguments.string.len > max_argument_bytes) return null;
        const parsed = try json.parse(arena.allocator(), arguments.string);
        break :blk if (parsed == .ok) parsed.ok else return null;
    } else arguments;
    var h: Canonical = .{};
    if (!h.bytes(canonical_name) or !h.value(args, 0)) return null;
    return h.hash.finalResult();
}

const Canonical = struct {
    hash: Sha = .init(.{}),
    nodes: usize = 0,
    remaining: usize = max_argument_bytes,

    fn bytes(s: *Canonical, text: []const u8) bool {
        if (text.len > s.remaining) return false;
        s.remaining -= text.len;
        var length: [8]u8 = undefined;
        std.mem.writeInt(u64, &length, @intCast(text.len), .little);
        s.hash.update(&length);
        s.hash.update(text);
        return true;
    }

    fn value(s: *Canonical, v: Value, depth: usize) bool {
        s.nodes += 1;
        if (depth > max_depth or s.nodes > max_nodes or !s.bytes(@tagName(v))) return false;
        switch (v) {
            .null => {},
            .bool => |b| if (!s.bytes(if (b) "true" else "false")) return false,
            .int => |n| if (!s.bytes(if (std.mem.eql(u8, n, "-0")) "0" else n)) return false,
            .float => |n| {
                var buf: [40]u8 = undefined;
                if (!s.bytes(json.floatRepr(&buf, n))) return false;
            },
            .string => |text| if (!s.bytes(text)) return false,
            .array => |items| {
                for (items) |item| if (!s.value(item, depth + 1)) return false;
            },
            .object => |object| {
                if (object.count() > max_members) return false;
                var keys: [max_members][]const u8 = undefined;
                const count = object.count();
                @memcpy(keys[0..count], object.keys());
                std.mem.sort([]const u8, keys[0..count], {}, less);
                for (keys[0..count]) |key| {
                    if (!s.bytes(key) or !s.value(object.get(key).?, depth + 1)) return false;
                }
            },
        }
        return s.bytes("end");
    }
};

fn less(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

pub fn filter(r: anytype, reply: anytype, calls: []Value, cut: ?*json.Object) Allocator.Error!?[]Value {
    const n = threshold(r.plan.input.fields);
    if (n == 0) return calls;
    reply.tool_calls_streamed = false;
    var guard: Guard = .{ .threshold = n };
    try guard.history(r.a, r.plan.input.logical_messages orelse r.plan.input.messages);
    for (calls) |call| {
        if (cut != null and call == .object and call.object == cut.?) break;
        if (try guard.call(r.a, call)) {
            reply.finish_reason = "content_filter";
            if (reply.runtime == .object) {
                const error_body = try json.newObject(r.a);
                try error_body.put(r.a, "code", .{ .string = code });
                try error_body.put(r.a, "consecutive", try json.intValue(r.a, guard.consecutive));
                try reply.runtime.object.put(r.a, "tool_loop_guard", .{ .object = error_body });
            }
            return null;
        }
    }
    return calls;
}

pub fn holdDelta(fields: Value, delta: Value) void {
    if (threshold(fields) != 0 and delta == .object) _ = delta.object.orderedRemove("tool_calls");
}
