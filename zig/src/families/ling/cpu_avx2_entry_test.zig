//! The real GGUF setup must reject an invalid setting before touching the requested file.
const std = @import("std");
const t = std.testing;
const sys = @import("sys");
const name: [:0]const u8 = "TF_LING_AVX2";
const Env = struct {
    old: ?[:0]u8,
    fn save() !Env {
        return .{ .old = if (sys.environment.rawText(name)) |s| try t.allocator.dupeSentinel(u8, s, 0) else null };
    }
    fn restore(e: Env) void {
        if (e.old) |s| {
            _ = sys.env.setenv(name.ptr, s.ptr, 1);
            t.allocator.free(s);
        } else _ = sys.env.unsetenv(name.ptr);
    }
};

test "Ling AVX2 setup: blanks, whitespace and malformed values are refused by name" {
    for ([_][]const u8{ "", " ", "\t", "\n", "2", "true", " 1", "1 " }) |raw| {
        try t.expectError(error.InvalidEnvironment, sys.environment.value(bool, name, raw, false));
        const why = try sys.environment.describe(t.allocator, name, raw);
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, name) != null);
    }
    try t.expect(!try sys.environment.value(bool, name, null, false));
    try t.expect(!try sys.environment.value(bool, name, "0", false));
    try t.expect(try sys.environment.value(bool, name, "1", false));
}

test "Ling AVX2 setup: actual File.open propagates invalid environment before its file open" {
    const saved = try Env.save();
    defer saved.restore();
    _ = sys.env.setenv(name.ptr, "2", 1);
    try t.expectError(error.InvalidEnvironment, @import("cpu_gguf.zig").File.open(t.allocator, t.io, "fxslice3-file-must-not-open.gguf"));
}
