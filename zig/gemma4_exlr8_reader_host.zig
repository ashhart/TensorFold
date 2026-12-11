//! Actual manifest probes, owned-file failure paths and published hash controls for the Gemma reader.
const std = @import("std");
const shared = @import("qwen_exlr8");
const plan = @import("src/families/gemma4/exlr8_plan.zig");
const ex = @import("src/core/exlr8.zig");
const R = shared.ReaderFor(ex, plan);
const inputs = @import("gemma4_exlr8_inputs");
const a = std.testing.allocator;
fn root(tmp: *std.testing.TmpDir) ![]u8 {
    return std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}
test "Gemma EXLR8 reader leaves roots without a new manifest on the legacy path" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try root(&tmp);
    defer a.free(path);
    var why: plan.Problem = .{};
    try std.testing.expect(!try R.probe(a, std.testing.io, path));
    try std.testing.expect((try R.open(a, std.testing.io, path, "bit217", &why)) == null);
    try tmp.dir.createDirPath(std.testing.io, "manifests");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-old.json", .data = "{\"format\":\"legacy-exlr8\",\"name\":\"old\"}" });
    try std.testing.expect(!try R.probe(a, std.testing.io, path));
}
test "Gemma EXLR8 reader names an unsupported manifest profile before any weight file exists" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "manifests");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-unsupported.json", .data = "{\"format\":\"exlr8-v4-manifest\",\"name\":\"unsupported\"}" });
    const path = try root(&tmp);
    defer a.free(path);
    var why: plan.Problem = .{};
    try std.testing.expectError(error.QwenExlr8Profile, R.open(a, std.testing.io, path, "unsupported", &why));
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "unsupported") != null);
    try std.testing.expect(std.mem.indexOf(u8, why.text(), "Gemma") != null);
}
test "Gemma EXLR8 reader names a corrupt selected file and frees its partial ownership" {
    if (inputs.dir.len == 0) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, "manifests");
    try tmp.dir.createDirPath(std.testing.io, "dense");
    const source = try std.fs.path.join(a, &.{ inputs.dir, "g4e4b-exlr8-manifest-bit217.json" });
    defer a.free(source);
    const manifest = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, source, a, .limited(1 << 20));
    defer a.free(manifest);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "manifests/exlr8-manifest-bit217.json", .data = manifest });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "dense/exlr8-dense-000.safetensors", .data = "corrupt" });
    const path = try root(&tmp);
    defer a.free(path);
    var why: plan.Problem = .{};
    const result = R.open(a, std.testing.io, path, "bit217", &why) catch {
        try std.testing.expect(std.mem.indexOf(u8, why.text(), "dense/exlr8-dense-000.safetensors") != null);
        return;
    };
    if (result) |r| r.deinit(std.testing.io);
    return error.TestExpectedError;
}
test "Gemma EXLR8 published file hashes bind the exact path bytes or size" {
    const body = "Gemma EXLR8 synthetic file";
    const path = "dense/exlr8-dense-000.safetensors";
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(body, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    var why: plan.Problem = .{};
    const line = try std.fmt.allocPrint(a, "{s}  {s}\n", .{ hex, path });
    defer a.free(line);
    try shared.verifyHash(line, path, body, &why);
    try std.testing.expectError(error.QwenExlr8Hash, shared.verifyHash(line, "dense/wrong.safetensors", body, &why));
    try std.testing.expectError(error.QwenExlr8Hash, shared.verifyHash(line, path, "changed bytes", &why));
    const sized = try std.fmt.allocPrint(a, "{s} {d}\n", .{ hex, body.len });
    defer a.free(sized);
    try shared.verifyHash(sized, path, body, &why);
}
