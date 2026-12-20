//! One tool-result order for native prompt blocks and their image payloads.
const std = @import("std");
const json = @import("json");
const Value = json.Value;

fn role(m: Value, name: []const u8) bool {
    if (m != .object) return false;
    const r = m.get("role") orelse return false;
    return r == .string and std.mem.eql(u8, r.string, name);
}

fn callId(c: Value) []const u8 {
    if (c != .object) return "";
    if (c.get("id")) |id| if (id.truthy() and id == .string) return id.string;
    if (c.get("function")) |f| if (f == .object) if (f.get("id")) |id| if (id == .string) return id.string;
    return "";
}

const Ranked = struct { message: Value, rank: usize };

/// Sort only tool positions within each merged user/tool turn; user positions stay fixed and ties stay stable.
pub fn messages(a: std.mem.Allocator, input: Value) std.mem.Allocator.Error!Value {
    if (input != .array) return input;
    const out = try a.dupe(Value, input.array);
    errdefer a.free(out);
    var order: std.StringHashMapUnmanaged(usize) = .empty;
    defer order.deinit(a);
    var tools: std.ArrayList(Ranked) = .empty;
    defer tools.deinit(a);
    var i: usize = 0;
    while (i < out.len) {
        const m = out[i];
        if (role(m, "assistant")) if (m.get("tool_calls")) |calls| if (calls == .array and calls.array.len > 0) {
            order.clearRetainingCapacity();
            for (calls.array, 0..) |call, k| {
                const id = callId(call);
                if (id.len > 0) try order.put(a, id, k);
            }
        };
        if (!role(m, "user") and !role(m, "tool")) {
            i += 1;
            continue;
        }
        const first = i;
        tools.clearRetainingCapacity();
        while (i < out.len and (role(out[i], "user") or role(out[i], "tool"))) : (i += 1) {
            if (!role(out[i], "tool")) continue;
            const id = out[i].get("tool_call_id") orelse Value.null;
            const key = if (id == .string) id.string else if (id.truthy())
                (json.stringify(a, id, .{ .ascii = false }) catch return error.OutOfMemory)
            else
                "";
            defer if (id != .string and id.truthy()) a.free(key);
            try tools.append(a, .{ .message = out[i], .rank = order.get(key) orelse 0 });
        }
        if (order.count() == 0 or tools.items.len < 2) continue;
        std.sort.insertion(Ranked, tools.items, {}, struct {
            fn less(_: void, x: Ranked, y: Ranked) bool {
                return x.rank < y.rank;
            }
        }.less);
        var k: usize = 0;
        for (out[first..i]) |*item| if (role(item.*, "tool")) {
            item.* = tools.items[k].message;
            k += 1;
        };
    }
    return .{ .array = out };
}
