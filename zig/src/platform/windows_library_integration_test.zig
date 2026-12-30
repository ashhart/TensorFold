const std = @import("std");
const DynLib = @import("sys.zig").DynLib;

const sibling = "sibling/tf_windows_library_parent.dll";

fn expectValue(opened: DynLib, symbol: [:0]const u8) !void {
    var lib = opened;
    defer lib.close();
    const value = lib.lookup(*const fn () callconv(.c) c_int, symbol) orelse return error.MissingFixtureExport;
    try std.testing.expectEqual(@as(c_int, 10), value());
}

test "Windows DLL fixture: an explicit path resolves its sibling import" {
    const a = std.testing.allocator;
    const cwd = try std.process.currentPathAlloc(std.testing.io, a);
    defer a.free(cwd);
    const path = try std.fs.path.join(a, &.{ cwd, sibling });
    defer a.free(path);
    try expectValue(try DynLib.open(path), "dllParentValue");
    try expectValue(try DynLib.open("./" ++ sibling), "dllParentValue");
}

test "Windows DLL fixture: a CWD-only DLL satisfies neither imports nor bare names" {
    try expectValue(try DynLib.open("./tf_windows_library_child.dll"), "dllChildValue");
    try std.testing.expectError(error.FileNotFound, DynLib.open("./missing/tf_windows_library_parent.dll"));
    try std.testing.expectError(error.FileNotFound, DynLib.open("tf_windows_library_child.dll"));
}

test "Windows DLL fixture: restricted explicit paths still resolve sibling imports" {
    try expectValue(try DynLib.openRestricted("./" ++ sibling), "dllParentValue");
}
