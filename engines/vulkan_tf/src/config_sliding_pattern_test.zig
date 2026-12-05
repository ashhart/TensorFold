//! A zero pattern refuses only the Gemma schedule that divides by it.
const std = @import("std");
const ModelConfig = @import("config.zig").ModelConfig;
const fields = "\"num_hidden_layers\":2,\"hidden_size\":128,\"num_attention_heads\":4,\"vocab_size\":1000";

fn parse(a: std.mem.Allocator, model: []const u8, extra: []const u8) !ModelConfig {
    const body = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",{s},\"sliding_window_pattern\":0{s}}}", .{ model, fields, extra });
    return ModelConfig.parseJsonBytes(a, body);
}

test "zero pattern: an unused non-Gemma key does not refuse" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "llama", "qwen2", "qwen3" }) |model| {
        const c = try parse(arena.allocator(), model, "");
        try std.testing.expectEqual(@as(usize, 2), c.num_layers);
        try std.testing.expect(!c.layer_is_sliding[0] and !c.layer_is_sliding[1]);
    }
}

test "zero pattern: explicit Gemma layer types do not divide" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "gemma2", "gemma3", "gemma4" }) |model| {
        const c = try parse(arena.allocator(), model, ",\"layer_types\":[\"sliding_attention\",\"full_attention\"]");
        try std.testing.expect(c.layer_is_sliding[0]);
        try std.testing.expect(!c.layer_is_sliding[1]);
    }
}

test "zero pattern: Gemma2 keeps its fixed alternating schedule" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = try parse(arena.allocator(), "gemma2", "");
    try std.testing.expect(c.layer_is_sliding[0] and !c.layer_is_sliding[1]);
}

test "zero pattern: an implicit Gemma divisor still refuses by name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{ "gemma3", "gemma4" }) |model|
        try std.testing.expectError(error.InvalidConfig, parse(arena.allocator(), model, ""));
}
