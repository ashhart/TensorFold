//! A routed tiny Qwen4 config with chosen MTP fields, for MTP admission and loader tests.
const std = @import("std");
const tiny = @embedFile("fixtures/tiny-dense.json");

/// The tiny fixture as a routed pack (256 experts, top 8, width 512) with `fields` appended to its object.
pub fn config(a: std.mem.Allocator, fields: []const u8) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, tiny, .{});
    var object = doc.object;
    try object.put(mem, "model_type", .{ .string = "qwen4_moe" });
    _ = object.swapRemove("intermediate_size");
    const names = [_][]const u8{ "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size" };
    for (names, [_]i64{ 256, 8, 512, 512 }) |key, value| try object.put(mem, key, .{ .integer = value });
    const json = try std.json.Stringify.valueAlloc(mem, std.json.Value{ .object = object }, .{});
    return std.fmt.allocPrint(a, "{s}, {s}}}", .{ json[0 .. json.len - 1], fields });
}
