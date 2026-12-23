//! Serialized GGUF family checks run the same adapter exported by the native family.
test {
    _ = @import("src/families/qwen27/gguf_test.zig");
}

test "Qwen27 GGUF: actual model resolver admits valid GGUF checkpoints and fails closed on missing or invalid ones" {
    const std = @import("std");
    const hub = @import("server_hub");
    const fixture = @import("src/families/qwen27/gguf_fixture.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var p: []const u8 = "";

    // Missing GGUF files fail closed with explicit file-not-found diagnostic (no legacy blanket refusal).
    for ([_][]const u8{ "missing.gguf", "missing.GGUF", "/not-a-model/qwen.gguf" }) |path| {
        try std.testing.expectEqual(@as(?[]const u8, null), try hub.resolve(a, io, null, path, &p));
        try std.testing.expect(std.mem.indexOf(u8, p, "not found") != null);
        try std.testing.expect(std.mem.indexOf(u8, p, "GGUF serving is coming") == null);
    }

    // Valid Qwen3.5 GGUF v3 checkpoint on disk is admitted by hub.resolve.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try fixture.image(gpa, .q4_k, "qwen35");
    defer gpa.free(bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "qwen35-q4k.gguf", .data = bytes });
    const valid_path = try tmp.dir.realPathFileAlloc(io, "qwen35-q4k.gguf", a);
    const resolved = (try hub.resolve(a, io, null, valid_path, &p)) orelse return error.ExpectedAdmittedGguf;
    try std.testing.expectEqualStrings(valid_path, resolved);
    try std.testing.expectEqualStrings("", p);

    // Unsupported architecture fails closed naming the architecture.
    const bad_arch = try fixture.image(gpa, .q4_k, "unknown_arch");
    defer gpa.free(bad_arch);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad-arch.gguf", .data = bad_arch });
    const bad_path = try tmp.dir.realPathFileAlloc(io, "bad-arch.gguf", a);
    try std.testing.expectEqual(@as(?[]const u8, null), try hub.resolve(a, io, null, bad_path, &p));
    try std.testing.expect(std.mem.indexOf(u8, p, "unknown_arch") != null);
}
