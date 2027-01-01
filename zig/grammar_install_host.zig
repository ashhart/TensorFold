//! Check development install destinations and, when built, load the installed grammar library.
const std = @import("std");
const layout = @import("grammar_layout");

test "grammar install: Linux uses each development server's sibling lib directory" {
    try siblings(layout.linux);
}

test "grammar install: macOS uses each development server's sibling lib directory" {
    try siblings(layout.macos);
}

test "grammar install: Windows uses each development server's sibling lib directory" {
    try siblings(layout.windows);
}

fn siblings(dirs: []const []const u8) !void {
    const a = std.testing.allocator;
    for (layout.server_dirs, 0..) |server_dir, i| {
        if (i >= dirs.len) {
            std.debug.print("missing grammar install destination for {s}\n", .{server_dir});
            return error.MissingGrammarInstall;
        }
        for ([_][]const u8{ "zig-out", "/opt/tensorfold", "custom prefix" }) |prefix| {
            const expected = try std.fs.path.resolve(a, &.{ prefix, server_dir, "..", "lib" });
            defer a.free(expected);
            const actual = try std.fs.path.resolve(a, &.{ prefix, dirs[i] });
            defer a.free(actual);
            try std.testing.expectEqualStrings(expected, actual);
        }
    }
    try std.testing.expectEqual(layout.server_dirs.len, dirs.len);
}

test "grammar installed: every development server can load the required symbols from ../lib" {
    const grammar = @import("lanes").grammar;
    const a = std.testing.allocator;
    const prefix = try std.process.currentPathAlloc(std.testing.io, a);
    defer a.free(prefix);
    for (layout.server_dirs) |server_dir| {
        const path = try std.fs.path.resolve(a, &.{ prefix, server_dir, "..", "lib", grammar.library });
        defer a.free(path);
        var lib = try @import("sys").DynLib.open(path);
        defer lib.close();
        const info = @typeInfo(grammar.Library).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            if (@typeInfo(T) != .optional) try std.testing.expect(lib.lookup(T, "tfg_" ++ name) != null);
        }
    }
}

test "grammar cpu: -Dcpu=x86_64_v3 drops AVX-512 and host tests require matching host CPU" {
    try std.testing.expect(!layout.v3_has_avx512f);
    try std.testing.expect(layout.v4_has_avx512f);
    try std.testing.expect(layout.v3_matches_v3);
    try std.testing.expect(!layout.v4_matches_v3);
    try std.testing.expect(!layout.v3_matches_v4);
}
