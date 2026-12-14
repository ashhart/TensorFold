//! Opt in through `zig build test-digest-remount`: real disk images, remounted without sudo, keep their volume records.
const std = @import("std");
const builtin = @import("builtin");
const cache = @import("digest_cache.zig");
const descriptor = @import("digest_key.zig");
const t = std.testing;

const Reader = struct {
    calls: *usize,
    pub fn read(r: Reader, file: std.Io.File, size: u64) !cache.Value {
        r.calls.* += 1;
        var bytes: [64]u8 = undefined;
        const n = try file.readPositionalAll(t.io, bytes[0..@intCast(size)], 0);
        var value: cache.Value = .{ .sha256 = undefined };
        std.crypto.hash.sha2.Sha256.hash(bytes[0..n], &value.sha256, .{});
        return value;
    }
};

/// Disk images in one test folder, each mounted on its own folder there; a failed hdiutil step skips the test.
const Images = struct {
    a: std.mem.Allocator,
    dir: []const u8,

    fn path(d: Images, name: []const u8, suffix: []const u8) ![]const u8 {
        return std.fmt.allocPrint(d.a, "{s}/{s}{s}", .{ d.dir, name, suffix });
    }

    fn create(d: Images, name: []const u8, fs: []const u8) !void {
        try hdiutil(d.a, &.{ "hdiutil", "create", "-size", "64m", "-fs", fs, "-volname", name, try d.path(name, ".dmg") });
    }

    fn attach(d: Images, name: []const u8) ![]const u8 {
        const mount = try d.path(name, "");
        std.Io.Dir.cwd().createDirPath(t.io, mount) catch {};
        try hdiutil(d.a, &.{ "hdiutil", "attach", "-nobrowse", "-mountpoint", mount, try d.path(name, ".dmg") });
        return mount;
    }

    fn detach(d: Images, name: []const u8) !void {
        try hdiutil(d.a, &.{ "hdiutil", "detach", try d.path(name, "") });
    }

    fn eject(d: Images, name: []const u8) void {
        const mount = d.path(name, "") catch return;
        _ = std.process.run(d.a, t.io, .{ .argv = &.{ "hdiutil", "detach", "-force", mount }, .timeout = limit }) catch return;
    }
};

const limit: std.Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(60), .clock = .awake } };

fn hdiutil(a: std.mem.Allocator, argv: []const []const u8) !void {
    const run = std.process.run(a, t.io, .{ .argv = argv, .timeout = limit }) catch |err| {
        std.debug.print("SKIP {s} {s}: {s}\n", .{ argv[0], argv[1], @errorName(err) });
        return error.SkipZigTest;
    };
    if (run.term == .exited and run.term.exited == 0) return;
    std.debug.print("SKIP {s} {s}: {s}\n", .{ argv[0], argv[1], run.stderr });
    return error.SkipZigTest;
}

/// The file's key and volume UUID, and the cached digest that `get` returns for it.
fn probe(c: cache.Cache, a: std.mem.Allocator, path: []const u8, calls: *usize) !struct { cache.Key, ?[16]u8, bool } {
    const file = try std.Io.Dir.cwd().openFile(t.io, path, .{});
    defer file.close(t.io);
    const got = try c.get(a, t.io, path, false, Reader{ .calls = calls });
    return .{ try cache.Key.of(file, t.io), try descriptor.volume(file), got.hit };
}

fn model(a: std.mem.Allocator, mount: []const u8) ![]const u8 {
    const path = try std.fs.path.join(a, &.{ mount, "model.safetensors" });
    try std.Io.Dir.cwd().writeFile(t.io, .{ .sub_path = path, .data = "weights" });
    return path;
}

test "digest remount: an apfs remount keeps its records, another image and fat32 never borrow them" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const d: Images = .{ .a = a, .dir = try tmp.dir.realPathFileAlloc(t.io, ".", a) };
    const c: cache.Cache = .{ .root = try d.path("cache", "") };
    var calls: usize = 0;
    defer for ([_][]const u8{ "a", "b", "f" }) |name| d.eject(name);
    try d.create("a", "APFS");
    try d.create("b", "APFS");
    try d.create("f", "MS-DOS FAT32");

    const on_a = try model(a, try d.attach("a"));
    const first = try probe(c, a, on_a, &calls);
    try t.expect(first[1] != null and !first[2] and calls == 1);
    try d.detach("a");
    const on_b = try model(a, try d.attach("b"));
    _ = try d.attach("a");
    const again = try probe(c, a, on_a, &calls);
    const other = try probe(c, a, on_b, &calls);
    std.debug.print("remount st_dev {d} -> {d}, image b {d}\n", .{ first[0].device, again[0].device, other[0].device });
    if (again[0].device == first[0].device) {
        std.debug.print("SKIP the remounted image kept st_dev {d}, nothing to prove\n", .{first[0].device});
        return error.SkipZigTest;
    }
    try t.expectEqual(first[0].inode, again[0].inode);
    try t.expectEqual(first[1], again[1]);
    try t.expect(again[2]);
    try t.expect(other[1] != null and !std.meta.eql(other[1], first[1]));
    try t.expect(!other[2] and calls == 2);

    const on_f = try model(a, try d.attach("f"));
    try t.expect((try probe(c, a, on_f, &calls))[1] == null and calls == 3);
    try t.expect((try probe(c, a, on_f, &calls))[2] and calls == 3);
    try std.Io.Dir.cwd().access(t.io, try d.path("cache", "/index.bin"), .{});
}
