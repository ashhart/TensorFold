//! Release defaults and immutable PLE bytes are checked before any device work.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const source = @import("exlr8_experts.zig");
const cfg = @import("config.zig");
const fixture = @import("exlr8_fixture.zig");
const Reader = @import("reader.zig").Reader;

test "Qwen4 EXLR8 experts: multi-width release defaults to supported JSON and unknown names fail" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "manifests");
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "manifests/exlr8-manifest-k2.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "manifests/exlr8-manifest-k4.safetensors", .data = "{}" });
    var p: cfg.Problem = .{};
    const selected = try source.profile(a, t.io, root, null, &p);
    defer a.free(selected);
    try t.expectEqualStrings("k2", selected);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "manifests/exlr8-manifest-k3.json", .data = "{}" });
    const preferred = try source.profile(a, t.io, root, null, &p);
    defer a.free(preferred);
    try t.expectEqualStrings("k3", preferred);
    for ([_][]const u8{ "absent", "../k4", "", "k4/ignored" }) |bad| {
        try t.expectError(error.UnsupportedQwen4, source.profile(a, t.io, root, bad, &p));
        try t.expect(std.mem.indexOf(u8, p.name(), "FORMAT.md") != null);
    }
}

test "Qwen4 EXLR8 experts: selected PLE refuses a changed byte and malformed digest" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try fixture.config(&p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fixture.folders(tmp, mem, &c, .bf16);
    const side = "release/" ++ fixture.sidecar;
    const path = "release/ple/exlr8-ple-L000.bin";
    const binary = try tmp.dir.readFileAlloc(t.io, path, mem, .limited(1 << 20));
    const text = try tmp.dir.readFileAlloc(t.io, side, mem, .limited(1 << 20));
    var old = try std.json.parseFromSliceLeaky(std.json.Value, mem, text, .{});
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(binary, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    old.object.getPtr("sha256").?.* = .{ .string = &hex };
    const valid = try std.json.Stringify.valueAlloc(mem, old, .{});
    try fixture.write(tmp, side, valid);
    var good = try Reader.open(a, t.io, f.release, &c, &p);
    good.close();
    binary[0] ^= 1;
    try fixture.write(tmp, path, binary);
    try refused(f.release, &c, &p);
    try t.expect(std.mem.indexOf(u8, p.name(), "exlr8-ple-L000.bin") != null);
    try t.expect(std.mem.indexOf(u8, p.name(), "SHA256") != null);
    binary[0] ^= 1;
    try fixture.write(tmp, path, binary);
    try fixture.write(tmp, side, try std.mem.replaceOwned(u8, mem, valid, &std.fmt.bytesToHex(digest, .lower), "invalid"));
    try refused(f.release, &c, &p);
}

fn refused(path: []const u8, c: *const cfg.Config, p: *cfg.Problem) !void {
    if (Reader.open(a, t.io, path, c, p)) |value| {
        var opened = value;
        opened.close();
        return error.CorruptPleAccepted;
    } else |err| try t.expectEqual(error.UnsupportedQwen4, err);
}

test "Qwen4 EXLR8 experts: selected packed manifest refuses undefined full matrix by file and tensor name" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/exlr8/q4-config.json"), &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "manifests");
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    const image = @import("reader_fixture.zig").image;
    const item = [_]@import("reader_fixture.zig").Item{.{ .name = "dense.L000.mlp.shared_expert.down_proj.weight", .shape = .{ .rank = 2, .dims = .{ 1, 2, 1 } }, .bytes = &.{ 0, 0, 0, 0 }, .dtype = "BF16" }};
    for ([_][]const u8{ "k4", "k4.5" }) |name| {
        const rel = try std.fmt.allocPrint(mem, "manifests/exlr8-manifest-{s}.safetensors", .{name});
        try tmp.dir.writeFile(t.io, .{ .sub_path = rel, .data = try image(mem, &item, "{\"format\":\"exlr8-v4-manifest\"}") });
        if (source.open(a, t.io, root, name, &c, &p)) |value| {
            var opened = value;
            opened.deinit();
            return error.UndefinedOverlayAccepted;
        } else |err| try t.expectEqual(error.UnsupportedQwen4, err);
        try t.expect(std.mem.indexOf(u8, p.name(), rel) != null);
        try t.expect(std.mem.indexOf(u8, p.name(), item[0].name) != null);
        try t.expect(std.mem.indexOf(u8, p.name(), "FORMAT.md Manifest safetensors") != null);
    }
}

test "Qwen4 EXLR8 experts: packed-only default refuses before opening weights" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "manifests/exlr8-manifest-k4.safetensors", .data = "{}" });
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    var p: cfg.Problem = .{};
    try t.expectError(error.UnsupportedQwen4, source.profile(a, t.io, root, null, &p));
    try t.expect(std.mem.indexOf(u8, p.name(), "unsupported") != null);
    const explicit = try source.profile(a, t.io, root, "k4", &p);
    defer a.free(explicit);
    try t.expectEqualStrings("k4", explicit);
}
