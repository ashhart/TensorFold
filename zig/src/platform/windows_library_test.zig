const std = @import("std");
const library = @import("windows_library.zig");
const t = std.testing;
const u = std.unicode.utf8ToUtf16LeStringLiteral;
const Fake = struct {
    pub const Handle = usize;
    var result: ?usize = null;
    var full: []const u16 = &.{};
    var fail_load = false;
    var resolves: usize = 0;
    var loads: usize = 0;
    var absolute_loads: usize = 0;
    var asked: [1024]u16 = undefined;
    var asked_len: usize = 0;
    var loaded: [1024]u16 = undefined;
    var loaded_len: usize = 0;
    var dropped: usize = 0;
    var loads_before_drop: usize = 0;
    fn reset() void {
        result = null;
        full = &.{};
        fail_load = false;
        resolves = 0;
        loads = 0;
        absolute_loads = 0;
        dropped = 0;
        loads_before_drop = 0;
    }
    pub fn withoutWorkingDirectory() void {
        dropped += 1;
    }
    pub fn fullPath(path: [:0]const u16, out: []u16) usize {
        resolves += 1;
        asked_len = path.len;
        @memcpy(asked[0..asked_len], path);
        const n = result orelse full.len;
        if (n > 0 and n < out.len) @memcpy(out[0..n], full[0..n]);
        return n;
    }
    pub fn load(path: [:0]const u16) ?Handle {
        if (dropped == 0) loads_before_drop += 1;
        loads += 1;
        loaded_len = path.len;
        @memcpy(loaded[0..loaded_len], path);
        std.debug.assert(path[path.len] == 0);
        return if (fail_load) null else 7;
    }
    pub fn loadAbsolute(path: [:0]const u16) ?Handle {
        absolute_loads += 1;
        return load(path);
    }
};
test "Windows DLL: explicit paths use the resolver and absolute loader" {
    const cases = .{
        .{ "runtime/cublasLt.dll", u("runtime\\cublasLt.dll"), u("C:\\project\\runtime\\cublasLt.dll") },
        .{ "C:\\CUDA\\cublas.dll", u("C:\\CUDA\\cublas.dll"), u("C:\\CUDA\\cublas.dll") },
        .{ "runtime/音𝄞.dll", u("runtime\\音𝄞.dll"), u("C:\\project\\runtime\\音𝄞.dll") },
        .{ ".\\sub\\a.dll", u(".\\sub\\a.dll"), u("C:\\project\\sub\\a.dll") },
        .{ "./sub/a.dll", u(".\\sub\\a.dll"), u("C:\\project\\sub\\a.dll") },
        .{ "C:a.dll", u("C:a.dll"), u("C:\\project\\a.dll") },
        .{ "//server/share/a.dll", u("\\\\server\\share\\a.dll"), u("\\\\server\\share\\a.dll") },
    };
    inline for (cases) |c| {
        Fake.reset();
        Fake.full = c[2];
        try t.expectEqual(@as(usize, 7), try library.open(Fake, c[0]));
        try t.expectEqual(@as(usize, 1), Fake.resolves);
        try t.expectEqual(@as(usize, 1), Fake.loads);
        try t.expectEqual(@as(usize, 1), Fake.absolute_loads);
        try t.expectEqualSlices(u16, c[1], Fake.asked[0..Fake.asked_len]);
        try t.expectEqualSlices(u16, c[2], Fake.loaded[0..Fake.loaded_len]);
    }
}
test "Windows DLL: bare names use the existing loader without resolution" {
    Fake.reset();
    _ = try library.open(Fake, "nvcuda.dll");
    try t.expectEqual(@as(usize, 0), Fake.resolves);
    try t.expectEqual(@as(usize, 0), Fake.absolute_loads);
    try t.expectEqual(@as(usize, 1), Fake.loads);
    try t.expectEqualSlices(u16, u("nvcuda.dll"), Fake.loaded[0..Fake.loaded_len]);
}
test "Windows DLL: failed or oversized resolution does not load an unresolved path" {
    for ([_]usize{ 0, 1024, 2048 }) |n| {
        Fake.reset();
        Fake.result = n;
        const expected = if (n == 0) error.FileNotFound else error.NameTooLong;
        try t.expectError(expected, library.open(Fake, "runtime/cublas.dll"));
        try t.expectEqual(@as(usize, 1), Fake.resolves);
        try t.expectEqual(@as(usize, 0), Fake.loads);
    }
}
test "Windows DLL: failed loads and invalid or oversized input return their errors" {
    Fake.reset();
    Fake.full = u("C:\\runtime\\missing.dll");
    Fake.fail_load = true;
    try t.expectError(error.FileNotFound, library.open(Fake, "runtime/missing.dll"));
    try t.expectEqual(@as(usize, 1), Fake.loads);
    Fake.reset();
    try t.expectError(error.NameTooLong, library.open(Fake, &@as([1024]u8, @splat('a'))));
    try t.expectError(error.InvalidWtf8, library.open(Fake, &.{0xff}));
    try t.expectEqual(@as(usize, 0), Fake.loads);
    try t.expectEqual(@as(usize, 0), Fake.resolves);
}
test "security: the working directory is out of the DLL search before any name or path is loaded" {
    for ([_][]const u8{ "turbojpeg.dll", "runtime/cublasLt.dll", "C:\\CUDA\\cublas.dll" }) |path| {
        Fake.reset();
        Fake.full = u("C:\\project\\runtime\\cublasLt.dll");
        _ = try library.open(Fake, path);
        try t.expectEqual(@as(usize, 1), Fake.loads);
        try t.expect(Fake.dropped >= 1);
        try t.expectEqual(@as(usize, 0), Fake.loads_before_drop);
    }
}
