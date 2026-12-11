//! The pinned Qwen4 tokenizer over kindlingai/Qwen4-35B-A3B-exlr8-k4@6f8a404e9c's published folder, tiny stand-ins.
const std = @import("std");
const assets = @import("qwen4_release_assets.zig");
const t = std.testing;

const top = [_][]const u8{ ".gitattributes", "LICENSE", "README.md", "SHA256SUMS", "dense/exlr8-dense.safetensors", "dense/exlr8-extra-vision.safetensors", "dense/exlr8-mtp.safetensors", "dense/exlr8-vocab.safetensors", "encoding_qwen4.py", "generation_config.json", "manifests/exlr8-manifest-k4.json", "preprocessor_config.json", "tokenization_qwen4.py", "tokenizer-compat/merges.txt", "tokenizer-compat/tokenizer_config.json", "tokenizer-compat/vocab.json", "video_preprocessor_config.json" };

/// The stand-in bytes of each pinned file, and pins made from them.
const Files = struct {
    const config = "config";
    const tokenizer_config = "tokenizer_config";
    const ranks = "ranks";
    const json = "tokenizer";
    const jinja = "template";
};

fn hex(comptime bytes: []const u8) [64]u8 {
    @setEvalBranchQuota(100_000);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

const pin_config = hex(Files.config);
const pin_tokenizer_config = hex(Files.tokenizer_config);
const pin_ranks = hex(Files.ranks);
const pin_json = hex(Files.json);
const pin_jinja = hex(Files.jinja);
const pins: assets.Pins = .{ .config = &pin_config, .tokenizer_config = &pin_tokenizer_config, .ranks = &pin_ranks, .tokenizer = &pin_json, .template = &pin_jinja };

/// All 107 paths of the release: tokenizer.json and its template only under tokenizer-compat/, none at the top.
fn writeRelease(dir: std.Io.Dir, io: std.Io) !void {
    for ([_][]const u8{ "dense", "experts", "manifests", "tokenizer-compat" }) |sub| try dir.createDirPath(io, sub);
    for (top) |name| try dir.writeFile(io, .{ .sub_path = name, .data = "x" });
    var buf: [64]u8 = undefined;
    for (0..40) |layer| for ([_][]const u8{ "index", "k4" }) |kind|
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "experts/exlr8-layer-{d:0>3}.{s}.safetensors", .{ layer, kind }), .data = "x" });
    for (1..6) |shard| try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&buf, "ple-fp8-{d:0>5}-of-00005.safetensors", .{shard}), .data = "x" });
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = Files.config });
    try dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = Files.tokenizer_config });
    try dir.writeFile(io, .{ .sub_path = "tiktoken.model", .data = Files.ranks });
    try dir.writeFile(io, .{ .sub_path = "tokenizer-compat/tokenizer.json", .data = Files.json });
    try dir.writeFile(io, .{ .sub_path = "tokenizer-compat/chat_template.jinja", .data = Files.jinja });
}

/// The bundled files an archive installs beside bin/, under `dir`.
fn writeBundled(dir: std.Io.Dir, io: std.Io, json: []const u8) !void {
    try dir.createDirPath(io, "share/tensorfold/tokenizers/qwen4-ultra");
    try dir.writeFile(io, .{ .sub_path = "share/tensorfold/tokenizers/qwen4-ultra/tokenizer.json", .data = json });
    try dir.writeFile(io, .{ .sub_path = "share/tensorfold/tokenizers/qwen4-ultra/chat_template.jinja", .data = Files.jinja });
}

test "Qwen4 release assets: the EXLR8 k4 release's tokenizer-compat copies serve when they have the pinned bytes" {
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    var model = try tmp.dir.openDir(io, "model", .{});
    defer model.close(io);
    try writeRelease(model, io);
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const dir = try std.fs.path.join(a, &.{ root, "model" });
    // no share/ beside the executable, as in a build tree
    const exe = try std.fs.path.join(a, &.{ root, "bin", "tensorfold-native" });
    var why: assets.Why = .{};
    const bundle = (try assets.loadAt(a, io, dir, exe, pins, &why)).?;
    try t.expectEqualStrings(Files.json, bundle.json);
    try t.expectEqualStrings(Files.jinja, bundle.jinja);
    try t.expectEqual(@as(usize, 0), why.path.len);
}

test "Qwen4 release assets: a tokenizer-compat copy with other bytes is refused by name and pin, bundled files or not" {
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    var model = try tmp.dir.openDir(io, "model", .{});
    defer model.close(io);
    try writeRelease(model, io);
    try writeBundled(tmp.dir, io, Files.json);
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const dir = try std.fs.path.join(a, &.{ root, "model" });
    const exe = try std.fs.path.join(a, &.{ root, "bin", "tensorfold-native" });
    for ([_][]const u8{ "tokenizer.json", "chat_template.jinja" }, [_][]const u8{ &pin_json, &pin_jinja }) |file, pin| {
        const name = try std.fs.path.join(a, &.{ "tokenizer-compat", file });
        try model.writeFile(io, .{ .sub_path = name, .data = "other bytes" });
        var why: assets.Why = .{};
        try t.expectError(error.Qwen4TokenizerDigest, assets.loadAt(a, io, dir, exe, pins, &why));
        try t.expect(std.mem.endsWith(u8, why.path, name));
        try t.expectEqualStrings(pin, why.pin);
        const text = try assets.refusal(a, error.Qwen4TokenizerDigest, why);
        try t.expect(std.mem.indexOf(u8, text, name) != null and std.mem.indexOf(u8, text, pin) != null);
        try writeRelease(model, io);
    }
}

test "Qwen4 release assets: a pack with no tokenizer-compat reads the bundled files beside the executable as before" {
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "model");
    var model = try tmp.dir.openDir(io, "model", .{});
    defer model.close(io);
    try model.writeFile(io, .{ .sub_path = "config.json", .data = Files.config });
    try model.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = Files.tokenizer_config });
    try model.writeFile(io, .{ .sub_path = "tiktoken.model", .data = Files.ranks });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    const dir = try std.fs.path.join(a, &.{ root, "model" });
    const exe = try std.fs.path.join(a, &.{ root, "bin", "tensorfold-native" });
    var why: assets.Why = .{};
    try t.expectError(error.FileNotFound, assets.loadAt(a, io, dir, exe, pins, &why));
    const bundled = try std.fs.path.join(a, &.{ "share", "tensorfold", "tokenizers", "qwen4-ultra", "tokenizer.json" });
    try t.expect(std.mem.endsWith(u8, why.path, bundled));
    try writeBundled(tmp.dir, io, Files.json);
    const bundle = (try assets.loadAt(a, io, dir, exe, pins, &why)).?;
    try t.expectEqualStrings(Files.json, bundle.json);
    try t.expectEqualStrings(Files.jinja, bundle.jinja);
    // another config is not the pinned pack: no bundle, and the ordinary tokenizer refusal stays the caller's
    try model.writeFile(io, .{ .sub_path = "config.json", .data = "another" });
    try t.expect(try assets.loadAt(a, io, dir, exe, pins, &why) == null);
    try t.expectEqualStrings("cannot load pinned Qwen4 Ultra release tokenizer assets (FileNotFound)", try assets.refusal(a, error.FileNotFound, .{}));
}
