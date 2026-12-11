//! Profiles cover dynamic dimensions, native stores, v4 requirements and Qwen4's scalar v2 form.
const std = @import("std");
const mf = @import("exlr8_manifest.zig");
const meta = @import("exlr8_metadata.zig");
const a = std.testing.allocator;
const full =
    \\{"format":"exlr8-v4-manifest","name":"mixed","set_id":"one",
    \\ "requires":{"trellis":["k1p5 pmul1x-f16","k2 mcg","k4p5 pmcgx","k5 mcg"],"stores":["mxfp4"],"mixing":"width"},
    \\ "layers":{"7":{"gate":[[1.5,2],[4.5,5]],"up":[[2,2],[2,2]],"down":["mxfp4",2],
    \\ "shared":{"gate":[2,2],"up":[2,2],"down":2}}},"dense":{"7":{"q_proj":4.5}}}
;
test "EXLR8 profiles: per-unit v4 widths, stores and dense choices are independent of GLM" {
    if (comptime @hasDecl(mf, "Document")) try choices() else return error.MissingExlr8V4Profiles;
}
fn choices() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const d = try mf.Document.parse(arena.allocator(), full);
    try std.testing.expectEqual(@as(u8, 3), (try d.selected(7, 0, .gate, 0)).trellis);
    try std.testing.expectEqual(@as(u8, 9), (try d.selected(7, 1, .gate, 0)).trellis);
    try std.testing.expect(try d.selected(7, 0, .down, 0) == .mxfp4);
    try std.testing.expectEqual(@as(u8, 4), (try d.selected(7, null, .up, 1)).trellis);
    try std.testing.expectEqual(@as(u8, 9), try d.denseWidth(7, "q_proj"));
    try std.testing.expectError(error.BadExlr8Expert, d.selected(7, 2, .gate, 0));
    try std.testing.expectError(error.MissingExlr8DenseWidth, d.denseWidth(7, "absent"));
}
test "EXLR8 profiles: Qwen4 v2 scalar widths apply to every expert and unit" {
    if (comptime @hasDecl(mf, "Document")) try scalars() else return error.MissingExlr8ScalarProfiles;
}
fn scalars() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const text = "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}";
    const d = try mf.Document.parse(arena.allocator(), text);
    for (0..256) |expert| for (0..4) |unit| {
        try std.testing.expectEqual(@as(u8, 8), (try d.selected(0, expert, .gate, unit)).trellis);
        try std.testing.expectEqual(@as(u8, 8), (try d.selected(0, expert, .up, unit)).trellis);
        try std.testing.expectEqual(@as(u8, 8), (try d.selected(0, expert, .down, unit)).trellis);
    };
}
test "EXLR8 profiles: requires refuses undefined codebooks, widths, stores and mixing" {
    if (comptime @hasDecl(mf, "Document")) try refusals() else return error.MissingExlr8Requires;
}
fn refusals() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    inline for (.{
        .{ "pmul1x-f16", "undefined", error.UnsupportedExlr8Codebook },
        .{ "k1p5 pmul1x-f16", "k1p5 mcg", error.UnsupportedExlr8Width },
        .{ "mxfp4", "int2", error.UnsupportedExlr8Store },
        .{ "\"width\"", "\"runtime\"", error.UnsupportedExlr8Mixing },
    }) |case| {
        try std.testing.expectError(case[2], mf.Document.parse(gpa, try std.mem.replaceOwned(u8, gpa, full, case[0], case[1])));
    }
    try std.testing.expectError(error.MissingExlr8Requirements, mf.Document.parse(gpa, "{\"format\":\"exlr8-v4-manifest\",\"name\":\"x\",\"layers\":{}}"));
}
test "EXLR8 profiles: safetensors manifest binds name and set id and retains overlay payload" {
    if (comptime @hasDecl(mf, "Document")) try container() else return error.MissingExlr8SafetensorsManifest;
}
fn container() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const header = try std.json.Stringify.valueAlloc(gpa, .{ .__metadata__ = .{
        .format = "exlr8-v4-manifest",
        .name = "mixed",
        .set_id = "one",
        .manifest = full,
    } }, .{});
    const memory = try gpa.alloc(u8, 8 + header.len);
    std.mem.writeInt(u64, memory[0..8], header.len, .little);
    @memcpy(memory[8..], header);
    var view = try meta.View.parse(gpa, memory);
    const d = try mf.Document.fromView(gpa, view);
    try std.testing.expect(d.payload != null);
    try view.meta.put(gpa, "name", .{ .string = "wrong" });
    try std.testing.expectError(error.Exlr8ManifestIdentity, mf.Document.fromView(gpa, view));
    try view.meta.put(gpa, "name", .{ .string = "mixed" });
    try view.meta.put(gpa, "set_id", .{ .string = "wrong" });
    try std.testing.expectError(error.Exlr8ManifestIdentity, mf.Document.fromView(gpa, view));
}
test "EXLR8 profiles: Ergo ungated projections and independent shared unit count" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const d = try mf.Document.parse(gpa, "{\"format\":\"exlr8-v4-manifest\",\"name\":\"k4\",\"requires\":{\"trellis\":[\"k4 mul1\"],\"stores\":[],\"mixing\":\"none\"},\"layers\":{\"1\":{\"up\":[[4],[4]],\"down\":[4,4],\"shared\":{\"up\":[4,4],\"down\":4}}}}");
    try std.testing.expectEqual(@as(u8, 8), (try d.selected(1, 1, .up, 0)).trellis);
    try std.testing.expectEqual(@as(u8, 8), (try d.selected(1, null, .up, 1)).trellis);
    try std.testing.expectError(error.MissingExlr8Projection, d.selected(1, 0, .gate, 0));
    const fixture = @import("exlr8_layer_fixture.zig");
    const ex = @import("exlr8_experts.zig");
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.layerFormat(gpa, tmp.dir, 256, 128, 2, try @import("exlr8_codec.zig").Trellis.init(8, .mul1), false, 2);
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", gpa);
    var layer = try ex.Layer.open(a, std.testing.io, root, 0);
    defer layer.close(std.testing.io);
    try std.testing.expectEqual(@as(usize, 2), layer.projections);
    try std.testing.expect((try layer.half(0, .up, 0, 4)).verify());
    try std.testing.expect((try layer.half(1, .down, 0, 4)).verify());
    try std.testing.expectError(error.UnsupportedExlr8Gate, layer.half(0, .gate, 0, 4));
}
