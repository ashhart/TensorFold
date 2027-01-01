//! Agnes 3.1 Pro's config.json: Flash Next's fields under its own names, with YaRN x4 at every length.
const std = @import("std");
const config = @import("config.zig");
const rope_config = @import("rope_config");

pub fn is(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "agnes_pro") or std.mem.eql(u8, model_type, "agnes_pro_text");
}

/// A layer's kind under Agnes's names or Qwen's; null for any other name.
pub fn layerKind(name: []const u8, agnes: bool) ?config.Kind {
    if (std.mem.eql(u8, name, if (agnes) "agnes_delta_attention" else "linear_attention")) return .linear_attention;
    if (agnes) return if (std.mem.eql(u8, name, "agnes_global_attention")) .sparse_attention else null;
    return if (std.mem.eql(u8, name, "sparse_attention") or std.mem.eql(u8, name, "full_attention")) .sparse_attention else null;
}

/// Whether the RoPE block is Agnes's own: YaRN x4 over 262,144 positions, transformers' default betas and scale.
pub fn yarn(text: std.json.ObjectMap, rope: std.json.ObjectMap) bool {
    if (rope_config.legacy(text)) return false;
    var named = false;
    for ([_][]const u8{ "rope_type", "type" }) |key| if (rope.get(key)) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "yarn")) return false;
        named = true;
    };
    for ([_][]const u8{ "attention_factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim", "truncate" }) |key| if (rope.get(key)) |v| if (v != .null) return false;
    const factor = config.number(rope.get("factor") orelse return false) catch return false;
    const trained = config.integer(rope.get("original_max_position_embeddings") orelse return false) catch return false;
    return named and factor == 4 and trained == 262_144;
}

test "agnes_pro: 56 layers under Agnes's own layer names, YaRN x4 at every length; other scalings and names stay refused" {
    const a = std.testing.allocator;
    const fixture = @embedFile("fixtures/agnes_31_pro_config.json");
    var c = try config.parse(a, fixture);
    defer c.deinit();
    const s = try @import("flashnext_memory").shape.matchConfig(&c);
    try std.testing.expectEqual(.agnes_198b, s.id);
    try std.testing.expectEqual([3]usize{ 56, 4, 0 }, [3]usize{ c.layers, c.yarn, c.mtp.layers });
    const Edit = struct { []const u8, []const u8, anyerror };
    for ([_]Edit{
        .{ "\"factor\": 4.0", "\"factor\": 2.0", error.UnsupportedFlashRope },
        .{ "\"factor\": 4.0", "\"factor\": 4.0, \"beta_fast\": 16", error.UnsupportedFlashRope },
        .{ "\"factor\": 4.0", "\"factor\": 4.0, \"mscale\": 1.0", error.UnsupportedFlashRope },
        .{ "\"original_max_position_embeddings\": 262144", "\"original_max_position_embeddings\": 131072", error.UnsupportedFlashRope },
        .{ "\"model_type\": \"agnes_pro\"", "\"model_type\": \"qwen4_exp\"", error.UnsupportedFlashRope },
        .{ "agnes_delta_attention", "linear_attention", error.InvalidFlashLayers },
    }) |e| {
        const other = try std.mem.replaceOwned(u8, a, fixture, e[0], e[1]);
        defer a.free(other);
        try std.testing.expectError(e[2], config.parse(a, other));
    }
    const plain = try std.mem.replaceOwned(u8, a, fixture, "\"type\": \"yarn\"", "\"type\": \"default\"");
    defer a.free(plain);
    for ([_][]const u8{ fixture, plain }) |bytes| try std.testing.expectError(error.NotFlashNext, config.parseHip(a, bytes));
    var p = try config.parse(a, plain);
    defer p.deinit();
    try std.testing.expectEqualStrings("rope_parameters", @import("flashnext_memory").shape.firstMismatch(&p, s).?);
}
