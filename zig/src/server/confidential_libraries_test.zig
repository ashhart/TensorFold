//! --confidential's loader policy: the engine's folder, fixed system folders and listed GPU runtime names only.
const std = @import("std");
const builtin = @import("builtin");
const sys = @import("sys");
const policy = sys.load_policy;
const t = std.testing;

const engine = [_][]const u8{ "/opt/tf/bin", "/opt/tf/lib" };

/// A real engine tree in a temporary folder: `bin` and `lib` with a library, and an `outside` folder beside them.
const Tree = struct {
    tmp: t.TmpDir,
    root: [:0]u8,
    bin: []u8,
    lib: []u8,

    fn init() !Tree {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        for ([_][]const u8{ "engine/bin", "engine/lib", "engine/libx", "outside/sub" }) |d| try tmp.dir.createDirPath(t.io, d);
        for ([_][]const u8{ "engine/lib/libtfgrammar.so", "engine/lib/libtfvideo.dylib", "engine/libx/libtfgrammar.so", "outside/libtfgrammar.so" }) |f|
            try tmp.dir.writeFile(t.io, .{ .sub_path = f, .data = f });
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        return .{ .tmp = tmp, .root = root, .bin = try std.fs.path.join(t.allocator, &.{ root, "engine", "bin" }), .lib = try std.fs.path.join(t.allocator, &.{ root, "engine", "lib" }) };
    }
    fn deinit(x: *Tree) void {
        t.allocator.free(x.root);
        for ([_][]u8{ x.bin, x.lib }) |p| t.allocator.free(p);
        x.tmp.cleanup();
    }
    fn at(x: *const Tree, buf: []u8, rest: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ x.root, rest });
    }
};

test "confidential: a library loads from the engine's folder, never from Homebrew, a relative path or a .. escape" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var x = try Tree.init();
    defer x.deinit();
    const folders = [_][]const u8{ x.bin, x.lib };
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    for ([_][]const u8{ "engine/lib/libtfgrammar.so", "engine/bin/../lib/libtfgrammar.so" }) |rest|
        try t.expect(policy.allowedIn(&folders, try x.at(&buf, rest)));
    try t.expect(policy.allowedIn(&folders, "@executable_path/../lib/libtfvideo.dylib"));
    for ([_][]const u8{ "engine/lib/../../outside/libtfgrammar.so", "engine/libx/libtfgrammar.so", "engine/lib" }) |rest|
        try t.expect(!policy.allowedIn(&folders, try x.at(&buf, rest))); // libx only starts like the engine's lib
    for ([_][]const u8{
        "/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.0.dylib",
        "/usr/local/opt/webp/lib/libwebpdecoder.3.dylib",
        "/usr/local/lib/libmcdma-rpc.dylib",
        "@executable_path/../../outside/libtfgrammar.so",
        "lib/libtfgrammar.so",
        "./libtfgrammar.so",
        "",
    }) |path| try t.expect(!policy.allowedIn(&folders, path));
}

test "confidential: a bare name loads only when it is a listed GPU runtime, a codec's never" {
    for ([_][]const u8{ "libcuda.so.1", "libnvidia-ml.so.1", "libnccl.so.2", "libcublas.so.13", "libcublasLt.so.13", "libc.so.6" }) |name|
        try t.expect(policy.allowedIn(&engine, name));
    for ([_][]const u8{ "libturbojpeg.so.0", "libwebpdecoder.so.3", "libpdfium.so", "libtfvideo.so", "libtfgrammar.so", "librocblas.so.5", "libm.so.6" }) |name|
        try t.expect(!policy.allowedIn(&engine, name));
}

test "confidential: macOS system libraries load from their fixed folders, Linux has none" {
    const darwin = comptime builtin.os.tag.isDarwin();
    try t.expectEqual(darwin, policy.allowedIn(&engine, "/usr/lib/libSystem.B.dylib"));
    try t.expectEqual(darwin, policy.allowedIn(&engine, "/System/Library/PrivateFrameworks/X.framework/X"));
    try t.expect(!policy.allowedIn(&engine, "/usr/lib/../local/lib/libturbojpeg.0.dylib"));
}

test "confidential: without the flag every load is the loader's, as before" {
    try t.expect(!policy.isConfined());
    try t.expect(policy.allows("/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.0.dylib"));
    try t.expect(policy.allows("libm.so.6"));
}

test "confidential: once confined, the real loader refuses a library it would otherwise open" {
    if (builtin.os.tag != .linux) return error.SkipZigTest; // macOS resolves bare names into /usr/lib, which is allowed
    var before = try sys.DynLib.open("libm.so.6");
    before.close();
    policy.confine();
    defer policy.release();
    try t.expectError(error.FileNotFound, sys.DynLib.open("libm.so.6"));
    var libc = try sys.DynLib.open("libc.so.6");
    libc.close();
}

test "confidential: once confined on macOS, the real loader refuses a path outside the system and engine folders" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    policy.confine();
    defer policy.release();
    // a dylib that exists outside the allowed folders is not guaranteed on every Mac, so check the refusal comes first
    try t.expect(!policy.allows("/opt/homebrew/opt/jpeg-turbo/lib/libturbojpeg.0.dylib"));
    var system = try sys.DynLib.open("libSystem.B.dylib");
    system.close();
}

test "confidential: a symlink inside the engine's folder is judged by its target, so one pointing out is refused" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "engine/lib");
    try tmp.dir.createDirPath(t.io, "outside");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "engine/lib/libtfgrammar.so", .data = "in" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "outside/libevil.so", .data = "out" });
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const outside = try std.fs.path.join(t.allocator, &.{ root, "outside", "libevil.so" });
    defer t.allocator.free(outside);
    try tmp.dir.symLink(t.io, outside, "engine/lib/libescape.so", .{});
    try tmp.dir.symLink(t.io, "libtfgrammar.so", "engine/lib/libalias.so", .{});
    const folder = try std.fs.path.join(t.allocator, &.{ root, "engine", "lib" });
    defer t.allocator.free(folder);
    const here = [_][]const u8{folder};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const at = struct {
        fn path(b: []u8, dir: []const u8, name: []const u8) ![]const u8 {
            return std.fmt.bufPrint(b, "{s}/{s}", .{ dir, name });
        }
    };
    try t.expect(policy.allowedIn(&here, try at.path(&buf, folder, "libtfgrammar.so")));
    try t.expect(policy.allowedIn(&here, try at.path(&buf, folder, "libalias.so"))); // a link that stays inside
    try t.expect(!policy.allowedIn(&here, try at.path(&buf, folder, "libescape.so")));
    // a folder link then `..`: the text says lib/libtfgrammar.so, the loader opens outside/libtfgrammar.so
    try tmp.dir.writeFile(t.io, .{ .sub_path = "outside/libtfgrammar.so", .data = "out" });
    try tmp.dir.createDirPath(t.io, "outside/sub");
    const sub = try std.fs.path.join(t.allocator, &.{ root, "outside", "sub" });
    defer t.allocator.free(sub);
    try tmp.dir.symLink(t.io, sub, "engine/lib/door", .{ .is_directory = true });
    try t.expect(!policy.allowedIn(&here, try at.path(&buf, folder, "door/../libtfgrammar.so")));
}

test "confidential libraries: --encrypt-link adds the verbs library's name on Linux, and nothing else" {
    policy.release();
    defer policy.release();
    try t.expect(!policy.allowedIn(&.{}, "libibverbs.so.1"));
    policy.allowVerbs();
    try t.expectEqual(@import("builtin").os.tag == .linux, policy.allowedIn(&.{}, "libibverbs.so.1"));
    try t.expect(!policy.allowedIn(&.{}, "libmlx5.so.1"));
    try t.expect(!policy.allowedIn(&.{}, "/tmp/libibverbs.so.1"));
}
