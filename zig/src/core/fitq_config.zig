//! The checked folder config and its digest before a FITQ 2.0 converter added its annotation.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

model_type: []const u8,
sha256: [32]u8,
parsed: std.json.Parsed(std.json.Value),

/// Hash two-space JSON without the validated annotation and keep the key order and number tokens.
pub fn matchesOriginal(cfg: @This(), expected: [32]u8) bool {
    if (cfg.parsed.value != .object) return false;
    const root = cfg.parsed.value.object;
    if (!root.contains("quantization_config")) return false;
    var buf: [4096]u8 = undefined;
    var hash: std.Io.Writer.Hashing(Sha256) = .init(&buf);
    var out: std.json.Stringify = .{ .writer = &hash.writer, .options = .{ .whitespace = .indent_2, .escape_unicode = true } };
    out.beginObject() catch return false;
    var it = root.iterator();
    while (it.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "quantization_config")) continue;
        if (!withinDepth(entry.value_ptr.*, 1)) return false;
        out.objectField(entry.key_ptr.*) catch return false;
        out.write(entry.value_ptr.*) catch return false;
    }
    out.endObject() catch return false;
    hash.writer.flush() catch return false;
    if (std.mem.eql(u8, &hash.hasher.peek(), &expected)) return true;
    hash.hasher.update("\n");
    return std.mem.eql(u8, &hash.hasher.finalResult(), &expected);
}

// Bound recursion before handing a subtree to the JSON writer.
fn withinDepth(value: std.json.Value, depth: usize) bool {
    const children = switch (value) {
        .object => |obj| obj.values(),
        .array => |arr| arr.items,
        else => return true,
    };
    if (depth >= 128) return false;
    for (children) |child| if (!withinDepth(child, depth + 1)) return false;
    return true;
}

test "matchesOriginal refuses non-object JSON values without panicking" {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "null", .{});
    defer parsed.deinit();
    const cfg: @This() = .{ .model_type = "qwen3", .sha256 = @splat(0), .parsed = parsed };
    try std.testing.expect(!cfg.matchesOriginal(@splat(0)));
}
