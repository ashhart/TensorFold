//! Synthetic metadata exercises file-selected codebooks, mixed ids, geometry, widths and native stores.
const std = @import("std");
const ex = @import("exlr8.zig");
const a = std.testing.allocator;

fn file(arena: std.mem.Allocator, metadata: []const u8, entries: []const u8, data: []const u8) ![]const u8 {
    const header = try std.fmt.allocPrint(arena, "{{\"__metadata__\":{s}{s}{s}}}", .{ metadata, if (entries.len == 0) "" else ",", entries });
    const memory = try arena.alloc(u8, 8 + header.len + data.len);
    std.mem.writeInt(u64, memory[0..8], header.len, .little);
    @memcpy(memory[8..][0..header.len], header);
    @memcpy(memory[8 + header.len ..], data);
    return memory;
}
test "EXLR8 v4 metadata: every width and native store has its specified byte count" {
    if (comptime @hasDecl(ex, "metadata")) try stores() else return error.MissingExlr8V4Stores;
}
fn stores() !void {
    const m = ex.metadata;
    for (1..13) |h| {
        const store: m.Store = .{ .trellis = @intCast(h) };
        var buf: [16]u8 = undefined;
        const parsed = try m.Store.named(try store.name(&buf));
        try std.testing.expectEqual(h, parsed.trellis);
        try std.testing.expectEqual(h * 1024, try parsed.unitBytes(128));
    }
    try std.testing.expectEqual(@as(usize, 8704), try (try m.Store.named("mxfp4")).unitBytes(128));
    try std.testing.expectEqual(@as(usize, 16400), try (try m.Store.named("fp8b32")).unitBytes(128));
    try std.testing.expectError(error.UnsupportedExlr8Store, m.Store.named("native-unknown"));
    try std.testing.expectError(error.UnsupportedExlr8Width, m.width(.{ .float = 1.25 }));
}
test "EXLR8 v4 metadata: tensor suffix selects each width codebook and rejects missing definitions" {
    if (comptime @hasDecl(ex, "metadata")) try selections() else return error.MissingExlr8V4Selection;
}
fn selections() !void {
    const m = ex.metadata;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const entries = "\"trellis.gate.mul1\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}";
    const v = try m.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v4\",\"codebook\":\"mul1 0x83DCD12D, E4M3 rounding\"}", entries, &.{0}));
    try std.testing.expectEqual(ex.codec.Trellis.Book.mul1, (try v.resolve(gpa, "trellis.gate", 4, 1)).single.book);
    const other = try m.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v4\",\"codebook\":\"pmcgx 0xCBAC1FED 0xBCA14C51\"}", entries, &.{0}));
    try std.testing.expectError(error.MissingExlr8Codebook, other.resolve(gpa, "trellis.gate", 4, 1));
    const bare = "\"trellis.gate\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}";
    const old = try m.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v2\"}", bare, &.{0}));
    try std.testing.expectEqual(ex.codec.Trellis.Book.mcg, (try old.resolve(gpa, "trellis.gate", 4, 1)).single.book);
}
test "EXLR8 v4 metadata: mixed codebooks bind every expert id and reject invalid widths and ids" {
    if (comptime @hasDecl(ex, "metadata")) try mixed() else return error.MissingExlr8V4MixedCodebooks;
}
fn mixed() !void {
    const m = ex.metadata;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const entries = "\"trellis.gate.mix\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]},\"trellis.codebook\":{\"dtype\":\"U8\",\"shape\":[2],\"data_offsets\":[1,3]}";
    const metadata = "{\"format\":\"exlr8-v4\",\"codebook\":\"mix\",\"codebooks\":\"mcg 0xCBAC1FED, E4M3 rounding; pmcgx V2 L20 0xCBAC1FED 0xBCA14C51, E4M3 rounding\"}";
    const v = try m.View.parse(gpa, try file(gpa, metadata, entries, &.{ 0, 0, 1 }));
    const selected = try v.resolve(gpa, "trellis.gate", 4, 2);
    try std.testing.expectEqual(ex.codec.Trellis.Book.mcg, (try selected.trellis(0)).book);
    try std.testing.expectEqual(ex.codec.Trellis.Book.pmcgx, (try selected.trellis(1)).book);
    try std.testing.expectError(error.UnsupportedExlr8Width, v.resolve(gpa, "trellis.gate", 3, 2));
    const bad = try m.View.parse(gpa, try file(gpa, metadata, entries, &.{ 0, 0, 2 }));
    try std.testing.expectError(error.BadExlr8CodebookId, bad.resolve(gpa, "trellis.gate", 4, 2));
}
test "EXLR8 v4 metadata: model geometry and cyclic expert/shared ownership are independent of GLM" {
    if (comptime @hasDecl(ex, "metadata")) try geometry() else return error.MissingExlr8V4Geometry;
}
fn geometry() !void {
    const m = ex.metadata;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const v = try m.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v4\",\"hidden_size\":\"2048\",\"moe_intermediate_size\":\"512\",\"n_routed_experts\":\"256\",\"num_hidden_layers\":\"40\",\"first_moe_layer\":\"0\"}", "", &.{}));
    try std.testing.expectEqual(@as(usize, 4), v.geometry.units());
    for (0..257) |expert| for (0..4) |unit| {
        try std.testing.expectEqual((4 * expert + unit + 7) % 3, try v.geometry.owner(7, expert, unit, 3));
    };
    var independent = v.geometry;
    independent.shared_intermediate = 1024;
    try std.testing.expectEqual(@as(usize, (4 * 256 + 7 + 7) % 3), try independent.owner(7, 256, 7, 3));
    try std.testing.expectError(error.BadExlr8Shard, independent.owner(7, 0, 7, 3));
    try std.testing.expectError(error.BadExlr8Shard, independent.owner(7, 256, 8, 3));
    try std.testing.expectError(error.BadExlr8Shard, v.geometry.owner(0, 0, 0, 0));
    try std.testing.expectError(error.BadExlr8Geometry, m.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v4\",\"hidden_size\":\"129\"}", "", &.{})));
    try std.testing.expectError(error.UnsupportedExlr8Version, m.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v5\"}", "", &.{})));
}

test "EXLR8 metadata: dense-only geometry may declare zero expert dimensions" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const v = try ex.metadata.View.parse(gpa, try file(gpa, "{\"format\":\"exlr8-v4\",\"hidden_size\":\"2048\",\"moe_intermediate_size\":\"0\",\"n_routed_experts\":\"0\",\"num_hidden_layers\":\"40\",\"first_moe_layer\":\"40\"}", "", &.{}));
    try std.testing.expectEqual(@as(usize, 0), v.geometry.units());
    try std.testing.expectError(error.BadExlr8Shard, v.geometry.owner(0, 0, 0, 2));
}
