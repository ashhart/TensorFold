//! Host-side HIP compiler and device library discovery without running the driver.
const std = @import("std");
const Os = std.Target.Os.Tag;
const Dir = std.Io.Dir;
const String = []const u8;

fn regular(dir: Dir, io: std.Io, file: String) bool {
    const stat = dir.statFile(io, file, .{}) catch return false;
    return stat.kind == .file;
}

const extensions = [_]String{ ".exe", ".bat", ".cmd" };

pub const Search = struct {
    host_os: Os,
    cwd: Dir,
    io: std.Io,
    arena: std.mem.Allocator,

    fn join(s: Search, dir: String, name: String) String {
        return std.fs.path.join(s.arena, &.{ dir, name }) catch @panic("OOM");
    }

    fn inDir(s: Search, path: String, name: String) ?String {
        if (s.host_os != .windows) {
            const file = s.join(path, name);
            if (!regular(s.cwd, s.io, file)) return null;
            s.cwd.access(s.io, file, .{ .execute = true }) catch return null;
            return file;
        }
        var dir = s.cwd.openDir(s.io, path, .{ .iterate = true }) catch return null;
        defer dir.close(s.io);
        const exact = std.fs.path.extension(name).len != 0;
        var entries = dir.iterate();
        var best: ?String = null;
        var rank: usize = extensions.len;
        while (entries.next(s.io) catch return null) |entry| {
            const file = entry.name;
            if (exact) {
                if (std.ascii.eqlIgnoreCase(file, name) and regular(dir, s.io, file)) return s.join(path, file);
                continue;
            }
            if (!std.ascii.startsWithIgnoreCase(file, name)) continue;
            for (extensions[0..rank], 0..) |ext, i| {
                if (!std.ascii.eqlIgnoreCase(file[name.len..], ext) or !regular(dir, s.io, file)) continue;
                best = s.join(path, file);
                rank = i;
                if (i == 0) return best;
                break;
            }
        }
        return best;
    }

    pub fn compiler(s: Search, given: ?String, prefixes: []const String, path: String, roots: []const ?String) ?String {
        const name = given orelse "hipcc";
        if (std.fs.path.dirname(name)) |dir| return s.inDir(dir, std.fs.path.basename(name));
        for (prefixes) |prefix| {
            if (s.inDir(s.join(prefix, "bin"), name)) |found| return found;
        }
        var dirs = std.mem.tokenizeScalar(u8, path, if (s.host_os == .windows) ';' else ':');
        while (dirs.next()) |dir| {
            if (s.inDir(dir, name)) |found| return found;
        }
        if (s.host_os == .windows and given == null) {
            for (roots) |root| {
                const sdk = root orelse continue;
                if (sdk.len != 0) if (s.inDir(s.join(sdk, "bin"), name)) |found| return found;
            }
        }
        return null;
    }

    fn deviceLib(s: Search, root: String, arch: String) ?String {
        if (!std.mem.startsWith(u8, arch, "gfx")) return null;
        const id = std.mem.sliceTo(arch[3..], ':');
        const isa = std.fmt.allocPrint(s.arena, "oclc_isa_version_{s}.bc", .{id}) catch @panic("OOM");
        for ([_]String{ "amdgcn/bitcode", "lib/llvm/amdgcn/bitcode" }) |layout| {
            const path = s.join(root, layout);
            var dir = s.cwd.openDir(s.io, path, .{}) catch continue;
            defer dir.close(s.io);
            if (!present(dir, s.io, isa)) continue;
            for (required) |name| {
                if (!present(dir, s.io, name)) break;
            } else return path;
        }
        return null;
    }

    pub fn environment(s: Search, root: String, arch: String, override: ?String) ?Environment {
        if (s.host_os != .windows) return null;
        return .{ .hip_path = root, .device_lib = override orelse s.deviceLib(root, arch) };
    }
};

const Environment = struct { hip_path: String, device_lib: ?String };

fn present(dir: Dir, io: std.Io, name: String) bool {
    const stat = dir.statFile(io, name, .{}) catch return false;
    return stat.kind == .file and stat.size != 0;
}

const required = [_]String{
    "ocml.bc",
    "ockl.bc",
    "hip.bc",
    "opencl.bc",
    "oclc_abi_version_600.bc",
    "oclc_wavefrontsize64_on.bc",
    "oclc_wavefrontsize64_off.bc",
    "oclc_daz_opt_on.bc",
    "oclc_daz_opt_off.bc",
    "oclc_finite_only_on.bc",
    "oclc_finite_only_off.bc",
    "oclc_unsafe_math_on.bc",
    "oclc_unsafe_math_off.bc",
    "oclc_correctly_rounded_sqrt_on.bc",
    "oclc_correctly_rounded_sqrt_off.bc",
};

pub fn command(arena: std.mem.Allocator, host_os: Os, cc: String) []const String {
    const batch = std.ascii.endsWithIgnoreCase(cc, ".bat") or std.ascii.endsWithIgnoreCase(cc, ".cmd");
    const argv: []const String = if (host_os == .windows and batch) &.{ "cmd", "/c", "call", cc } else &.{cc};
    return arena.dupe(String, argv) catch @panic("OOM");
}

const testing = std.testing;

fn fixture(arena: *std.heap.ArenaAllocator, dir: Dir, host_os: Os) Search {
    return .{ .host_os = host_os, .cwd = dir, .io = testing.io, .arena = arena.allocator() };
}

test "POSIX skips searchable hipcc directories and never searches Windows SDK roots" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = fixture(&arena, tmp.dir, .linux);
    try tmp.dir.createDirPath(s.io, "first/hipcc");
    try tmp.dir.createDirPath(s.io, "second");
    try tmp.dir.writeFile(s.io, .{ .sub_path = "second/hipcc", .data = "#!/bin/sh\n", .flags = .{ .permissions = .executable_file } });
    try testing.expectEqualStrings(s.join("second", "hipcc"), s.compiler(null, &.{}, "first:second", &.{}).?);
    try tmp.dir.createDirPath(s.io, "sdk/bin");
    try tmp.dir.writeFile(s.io, .{ .sub_path = "sdk/bin/hipcc.exe", .data = "exe" });
    try testing.expect(s.compiler(null, &.{}, "first", &.{"sdk"}) == null);
    try testing.expect(s.environment("sdk", "gfx1201", "override") == null);
    try testing.expectEqualStrings("hipcc.BAT", (command(s.arena, .linux, "hipcc.BAT"))[0]);
}

test "Windows finds mixed-case launchers in a spaced SDK and runs scripts through cmd" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = fixture(&arena, tmp.dir, .windows);
    try tmp.dir.createDirPath(s.io, "HIP SDK/bin");
    const roots = [_]?String{ null, "HIP SDK" };
    try testing.expect(s.compiler(null, &.{}, "", &roots) == null);
    for ([_]String{ "hipcc.CMD", "hipcc.BAT", "hipcc.EXE" }, 0..) |name, i| {
        const expected = s.join(s.join("HIP SDK", "bin"), name);
        try tmp.dir.writeFile(s.io, .{ .sub_path = expected, .data = "driver" });
        const cc = s.compiler(null, &.{}, "", &roots).?;
        try testing.expectEqualStrings(expected, cc);
        const argv = command(s.arena, .windows, cc);
        const want: []const String = if (i < 2) &.{ "cmd", "/c", "call", expected } else &.{expected};
        try testing.expectEqual(want.len, argv.len);
        for (want, argv) |arg, actual| try testing.expectEqualStrings(arg, actual);
    }
    const explicit = s.join(s.join("HIP SDK", "bin"), "hipcc.CMD");
    try testing.expectEqualStrings(explicit, s.compiler(explicit, &.{}, "HIP SDK/bin", &roots).?);
    try tmp.dir.createDirPath(s.io, "front/hipcc.exe");
    try tmp.dir.writeFile(s.io, .{ .sub_path = "front/hipcc.CmD", .data = "driver" });
    const from_path = s.compiler(null, &.{}, "front;HIP SDK/bin", &roots).?;
    try testing.expectEqualStrings(s.join("front", "hipcc.CmD"), from_path);
    try testing.expectEqual(@as(usize, 4), command(s.arena, s.host_os, from_path).len);
}

fn populate(dir: Dir, io: std.Io) !void {
    for (required) |name| try dir.writeFile(io, .{ .sub_path = name, .data = "bc" });
    try dir.writeFile(io, .{ .sub_path = "oclc_isa_version_1201.bc", .data = "isa" });
}

test "Windows skips a partial root and keeps the complete LLVM device library path intact" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const s = fixture(&arena, tmp.dir, .windows);
    const root = "HIP SDK";
    const top = s.join(root, "amdgcn/bitcode");
    const llvm = s.join(root, "lib/llvm/amdgcn/bitcode");
    var partial = try tmp.dir.createDirPathOpen(s.io, top, .{});
    defer partial.close(s.io);
    try partial.writeFile(s.io, .{ .sub_path = "ocml.bc", .data = "bc" });
    try testing.expect(s.environment(root, "gfx1201", null).?.device_lib == null);
    var fallback = try tmp.dir.createDirPathOpen(s.io, llvm, .{});
    defer fallback.close(s.io);
    try populate(fallback, s.io);
    const env = s.environment(root, "gfx1201", null).?;
    try testing.expectEqualStrings(root, env.hip_path);
    try testing.expectEqualStrings(llvm, env.device_lib.?);
    try fallback.writeFile(s.io, .{ .sub_path = "oclc_isa_version_942.bc", .data = "isa" });
    try testing.expectEqualStrings(llvm, s.environment(root, "gfx942:sramecc+:xnack-", null).?.device_lib orelse "");
    try populate(partial, s.io);
    try testing.expectEqualStrings(top, s.environment(root, "gfx1201", null).?.device_lib.?);
    try testing.expect(s.environment(root, "gfx1100", null).?.device_lib == null);
    try partial.deleteFile(s.io, "ockl.bc");
    try partial.createDirPath(s.io, "ockl.bc");
    try testing.expectEqualStrings(llvm, s.environment(root, "gfx1201", null).?.device_lib.?);
    try testing.expectEqualStrings("manual path", s.environment(root, "gfx1201", "manual path").?.device_lib.?);
    try fallback.writeFile(s.io, .{ .sub_path = "hip.bc", .data = "" });
    try testing.expect(s.environment(root, "gfx1201", null).?.device_lib == null);
}
