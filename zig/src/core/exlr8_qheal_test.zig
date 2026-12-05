//! Base-first overlay controls deliberately distinguish valid qheal from a checksum over already-healed values.
const std = @import("std");
const mf = @import("exlr8_manifest.zig");
const dense = @import("exlr8_dense.zig");
const f = @import("exlr8_fixture.zig");
const xxh = @import("xxhash64.zig");
const a = std.testing.allocator;
test "EXLR8 qheal: base checksum precedes substitution and a wrong overlay order is detected" {
    if (comptime @hasDecl(mf, "Overlay")) try order() else return error.MissingExlr8Qheal;
}
fn order() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const rec = try f.record(gpa, .{ 3, 1, 32, 0, 0, 0, 0, 0 });
    const q: [32]u8 = @splat(0x38);
    const exponent: [1]u8 = .{128};
    const healed: [1]u8 = .{127};
    var h = xxh.Hasher.init(0);
    h.update(&q);
    h.update(&exponent);
    var sum: [1]u64 = .{h.final()};
    const base = try f.view(gpa, .{ .format = "exlr8-v4" }, &.{
        .{ .name = "m.record", .dtype = "I64", .shape = &.{8}, .bytes = rec },
        .{ .name = "m.fp8", .dtype = "U8", .shape = &.{ 1, 32 }, .bytes = &q },
        .{ .name = "m.e8m0", .dtype = "U8", .shape = &.{ 1, 1 }, .bytes = &exponent },
        .{ .name = "m.checksum", .dtype = "U64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&sum) },
    });
    const payload = try f.view(gpa, .{ .format = "exlr8-v4-manifest" }, &.{
        .{ .name = "vocab.m.e8m0", .dtype = "U8", .shape = &.{ 1, 1 }, .bytes = &healed },
    });
    const overlay = try mf.Overlay.init(payload);
    const m = try dense.Matrix.fromView(base, gpa, "m");
    var values: [32]f32 = undefined;
    const updated = try overlay.matrix(base, "vocab", m);
    try updated.rows(0, 1, &values);
    for (values) |v| try std.testing.expectEqual(@as(f32, 1), v);
    try std.testing.expectEqual(@as(u8, 128), m.data[1].bytes[0]);
    h = xxh.Hasher.init(0);
    h.update(&q);
    h.update(&healed);
    sum[0] = h.final();
    // Plant the hash of healed bytes into the base: a decoder that substitutes before hashing would accept it.
    @memcpy(@constCast(m.checksum.?.bytes), std.mem.sliceAsBytes(&sum));
    try std.testing.expectError(error.Exlr8ChecksumMismatch, overlay.matrix(base, "vocab", m));
}
test "EXLR8 qheal: protected codes, absent targets, shapes and nonfinite values refuse" {
    if (comptime @hasDecl(mf, "Overlay")) try invalid() else return error.MissingExlr8QhealValidation;
}
fn invalid() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const one: [1]f32 = .{1};
    const inf: [1]f32 = .{std.math.inf(f32)};
    const base = try f.view(gpa, .{ .format = "exlr8-v4" }, &.{
        .{ .name = "norm.weight", .dtype = "F32", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&one) },
    });
    const payload = try f.view(gpa, .{ .format = "exlr8-v4-manifest" }, &.{
        .{ .name = "dense.L007.norm.weight", .dtype = "F32", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&inf) },
    });
    const overlay = try mf.Overlay.init(payload);
    try std.testing.expectError(error.NonfiniteExlr8Overlay, overlay.validate(base, "dense.L007"));
    try std.testing.expectError(error.Exlr8OverlayTargetMissing, overlay.replace(base, "dense.L007", "absent"));
    for ([_][]const u8{ "vocab.m.trellis.pmcgx", "vocab.m.record", "experts.L007.signs.in", "experts.L007.k2.err_gate" }) |name| {
        const bad = try f.view(gpa, .{ .format = "exlr8-v4-manifest" }, &.{
            .{ .name = name, .dtype = "U8", .shape = &.{1}, .bytes = &.{0} },
        });
        try std.testing.expectError(error.IneligibleExlr8Overlay, mf.Overlay.init(bad));
    }
}
test "EXLR8 manifests: owned scalar profile and duplicate JSON/safetensors identity refusal" {
    if (comptime @hasDecl(mf, "File")) try owned() else return error.MissingExlr8OwnedManifest;
}
fn owned() !void {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "manifests");
    const text = "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "manifests/exlr8-manifest-k4.json", .data = text });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var profile = try mf.File.open(a, io, root, "k4");
    defer profile.deinit(io);
    try std.testing.expectEqual(@as(u8, 8), (try profile.document.selected(0, 255, .gate, 3)).trellis);
    try tmp.dir.writeFile(io, .{ .sub_path = "manifests/exlr8-manifest-k4.safetensors", .data = "" });
    try std.testing.expectError(error.AmbiguousExlr8Manifest, mf.File.open(a, io, root, "k4"));
    try std.testing.expectError(error.BadExlr8ProfileName, mf.File.open(a, io, root, "../k4"));
}
