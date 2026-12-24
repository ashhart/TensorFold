//! The checkpoints mlx_tf hands to the native Qwen4 family: those whose config.json names one of the family's types.
const std = @import("std");

/// The model types qwen4/config.zig admits, including Flash Next's `qwen4_exp` EXL3 checkpoints.
const tags = [_][]const u8{ "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "qwen4", "qwen4_text" };

pub fn tagged(a: std.mem.Allocator, config: []const u8) bool {
    const document = std.json.parseFromSlice(std.json.Value, a, config, .{}) catch return false;
    defer document.deinit();
    if (document.value != .object) return false;
    const model_type = document.value.object.get("model_type") orelse return false;
    if (model_type != .string) return false;
    for (tags) |tag| if (std.mem.eql(u8, model_type.string, tag)) return true;
    return false;
}

pub fn matches(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return false;
    defer a.free(text);
    return tagged(a, text);
}

const t = std.testing;

fn retagged(mem: std.mem.Allocator, model_type: []const u8) ![]u8 {
    var doc = try std.json.parseFromSliceLeaky(std.json.Value, mem, @embedFile("src/families/qwen4/fixtures/tiny-dense.json"), .{});
    try doc.object.put(mem, "model_type", .{ .string = model_type });
    if (std.mem.eql(u8, model_type, "qwen4_moe") or std.mem.eql(u8, model_type, "qwen4_moe_text") or std.mem.eql(u8, model_type, "qwen4_exp") or std.mem.eql(u8, model_type, "qwen4_exp_text")) {
        _ = doc.object.swapRemove("intermediate_size");
        const fields = [_][]const u8{ "num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size" };
        for (fields, [_]i64{ 256, 8, 512, 512 }) |key, value| try doc.object.put(mem, key, .{ .integer = value });
    }
    return std.json.Stringify.valueAlloc(mem, doc, .{});
}

test "mlx_tf Qwen4 routing: a model type routes exactly when the family's parser admits it" {
    const cfg = @import("src/families/qwen4/config.zig");
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    for ([_][]const u8{ "qwen4_moe", "qwen4", "qwen4_text", "qwen4_exp", "qwen4_exp_text", "qwen3_5_moe", "qwen4_moe_text" }) |model_type| {
        const json = try retagged(mem, model_type);
        var p: cfg.Problem = .{};
        const admitted = if (cfg.parse(t.allocator, json, &p)) |parsed| blk: {
            var c = parsed;
            c.deinit();
            break :blk true;
        } else |_| !std.mem.eql(u8, p.name(), "model_type");
        try t.expectEqual(admitted, tagged(t.allocator, json));
    }
}

test "mlx_tf Qwen4 routing: the released routed and dense configs route; other files stay with mlx_tf" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    try t.expect(tagged(t.allocator, try retagged(arena.allocator(), "qwen4_moe")));
    try t.expect(tagged(t.allocator, @embedFile("src/families/qwen4/fixtures/released-dense.json")));
    for ([_][]const u8{ "", "[]", "{\"model_type\":7}", "{\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}", "{\"model_type\":\"qwen4_moe\"" }) |json|
        try t.expect(!tagged(t.allocator, json));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", arena.allocator());
    try t.expect(!matches(t.allocator, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_moe\"}" });
    try t.expect(matches(t.allocator, t.io, dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5_moe\"}" });
    try t.expect(!matches(t.allocator, t.io, dir));
}
