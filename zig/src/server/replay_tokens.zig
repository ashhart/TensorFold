const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");

pub fn parse(cx: *errors.Cx, fields: json.Value, vocab: u32) errors.Refused![]const u32 {
    const ids = fields.get("draft_token_ids") orelse return &.{};
    if (ids != .array or ids.array.len == 0 or ids.array.len > 8192) return cx.refuse("draft_token_ids needs 1 to 8192 token ids");
    const out = try cx.a.alloc(u32, ids.array.len);
    for (ids.array, out) |v, *dst| {
        if (v != .int) return cx.refuse("draft_token_ids must contain integer ids");
        const n = v.int64() orelse -1;
        if (n < 0 or n >= vocab) return cx.refuse("draft_token_ids contains an out-of-vocabulary id");
        dst.* = @intCast(n);
    }
    return out;
}

pub fn counters(a: std.mem.Allocator, spec: *json.Object, stats: @import("engine_api").Stats) !void {
    const counts = stats.replay orelse return;
    const obj = try json.newObject(a);
    try obj.put(a, "checked", try json.intValue(a, counts.checked));
    try obj.put(a, "kept", try json.intValue(a, counts.kept));
    try spec.put(a, "replay", .{ .object = obj });
}
