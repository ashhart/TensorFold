const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;
const Value = json.Value;

/// One chunk's logprobs: ``content`` always, as OpenAI clients read it, and ``key``'s entries.
fn rowsOf(a: Allocator, key: []const u8, entries: Value) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "content", .{ .array = &.{} });
    try o.put(a, key, entries);
    return .{ .object = o };
}

/// `d`'s logprobs: the `key` entries `settled` holds and, for a token stream, their raw token positions.
pub fn putRows(a: Allocator, d: Value, settled: Value, key: []const u8) Allocator.Error!void {
    try d.object.put(a, "logprobs", try rowsOf(a, key, settled.get(key).?));
    if (settled.get("positions")) |at| try d.object.put(a, "logprob_positions", try rowsOf(a, key, at.get(key).?));
}
