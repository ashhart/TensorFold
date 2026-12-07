const std = @import("std");
const platform = @import("sys");
const Imprint = @import("prompt_imprint.zig").Imprint;
const imp = @import("prompt_imprint.zig");
const dirs = @import("lanes").learned_dirs;
const Allocator = std.mem.Allocator;
const builtin = @import("builtin");

threadlocal var failed_parent_open: ?[]const u8 = null;

extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
fn systemCall(comptime T: type, name: [*:0]const u8) T {
    const next: *anyopaque = @ptrFromInt(std.math.maxInt(usize));
    return @ptrCast(@alignCast(dlsym(next, name) orelse unreachable));
}
fn refusedOpen(path: [*:0]const u8) bool {
    const target = failed_parent_open orelse return false;
    if (!std.mem.eql(u8, std.mem.sliceTo(path, 0), target)) return false;
    failed_parent_open = null;
    return true;
}
fn openFixed(path: [*:0]const u8, flags: platform.c.O, mode: platform.c.mode_t) callconv(.c) c_int {
    if (refusedOpen(path)) return -1;
    if (comptime builtin.os.tag == .windows) return platform.c.open(path, flags, mode);
    const Call = *const fn ([*:0]const u8, platform.c.O, platform.c.mode_t) callconv(.c) c_int;
    return systemCall(Call, "open")(path, flags, mode);
}
/// Darwin passes open's mode on the stack (variadic); a fixed third parameter would read a register.
fn openVariadic(path: [*:0]const u8, flags: platform.c.O, ...) callconv(.c) c_int {
    var ap = @cVaStart();
    const mode = @cVaArg(&ap, c_uint);
    @cVaEnd(&ap);
    if (refusedOpen(path)) return -1;
    const Call = *const fn ([*:0]const u8, platform.c.O, ...) callconv(.c) c_int;
    return systemCall(Call, "open")(path, flags, mode);
}
comptime {
    if (builtin.os.tag.isDarwin()) @export(&openVariadic, .{ .name = "open" }) else @export(&openFixed, .{ .name = "open" });
}

const Tracked = struct {
    storage: [16384]u8 = undefined,
    backing: std.heap.FixedBufferAllocator = undefined,
    records: [64]struct { address: usize, live: bool } = undefined,
    count: usize = 0,
    duplicate_frees: usize = 0,

    fn allocator(t: *Tracked) Allocator {
        t.backing = .init(&t.storage);
        return .{ .ptr = t, .vtable = &.{ .alloc = alloc, .resize = Allocator.noResize, .remap = Allocator.noRemap, .free = free } };
    }
    fn alloc(ptr: *anyopaque, len: usize, alignment: std.mem.Alignment, ret: usize) ?[*]u8 {
        const t: *Tracked = @ptrCast(@alignCast(ptr));
        if (t.count == t.records.len) return null;
        const memory = t.backing.allocator().rawAlloc(len, alignment, ret) orelse return null;
        t.records[t.count] = .{ .address = @intFromPtr(memory), .live = true };
        t.count += 1;
        return memory;
    }
    fn free(ptr: *anyopaque, memory: []u8, _: std.mem.Alignment, _: usize) void {
        const t: *Tracked = @ptrCast(@alignCast(ptr));
        for (t.records[0..t.count]) |*record| if (record.address == @intFromPtr(memory.ptr)) {
            if (!record.live) t.duplicate_frees += 1;
            record.live = false;
            return;
        };
        unreachable;
    }
    fn outstanding(t: *const Tracked) usize {
        var n: usize = 0;
        for (t.records[0..t.count]) |record| if (record.live) {
            n += 1;
        };
        return n;
    }
};
fn scratch(buf: []u8, suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "/tmp/tf-imprint-fault-{s}-{d}", .{ suffix, platform.c.getpid() });
}
fn word(path: [:0]const u8, n: u64) !void {
    const fd = platform.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.TestFile;
    defer _ = platform.c.close(fd);
    try imp.writeAll(fd, std.mem.asBytes(&n));
}
test "Imprint failed open releases each allocation once after another identity scan" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "ownership");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var old = try Imprint.open(a, root, 1, 1 << 20);
    defer old.deinit();
    var path: [256]u8 = undefined;
    const unreadable = try std.fmt.bufPrintSentinel(&path, "{s}/unreadable", .{old.dir}, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(unreadable, 0o700));
    defer _ = platform.c.rmdir(unreadable);
    var tracked: Tracked = .{};
    try std.testing.expectError(error.ImprintRead, Imprint.openReclaiming(tracked.allocator(), root, 2, 1 << 20, true));
    try std.testing.expectEqual(@as(usize, 0), tracked.duplicate_frees);
    try std.testing.expectEqual(@as(usize, 0), tracked.outstanding());
}
test "Imprint allocation failures keep transferred path ownership singular" {
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "allocations");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    {
        var seeded = try Imprint.open(std.testing.allocator, root, 1, 1 << 20);
        defer seeded.deinit();
        try seeded.add(Imprint.keyOf(&.{ 1, 2 }), 1, &.{ 1, 2 }, &.{}, 100);
    }
    const Trial = struct {
        fn run(a: Allocator, r: []const u8) !void {
            var m = try Imprint.open(a, r, 1, 1 << 20);
            defer m.deinit();
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Trial.run, .{root});
}
test "a legacy temporary directory cannot block atomic stamp replacement" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "stamp");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var m = try Imprint.open(a, root, 1, 1 << 20);
    defer m.deinit();
    var path: [256]u8 = undefined;
    try word(try std.fmt.bufPrintSentinel(&path, "{s}/used", .{m.dir}, 0), 42);
    const part = try std.fmt.bufPrintSentinel(&path, "{s}/used.part", .{m.dir}, 0);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(part, 0o700));
    defer _ = platform.c.rmdir(part);
    var reopened = try Imprint.open(a, root, 1, 1 << 20);
    defer reopened.deinit();
    try std.testing.expect((try dirs.used(root, 1)) != 42);
}
test "used stamp reads still refuse an actual I/O error" {
    const a = std.testing.allocator;
    var buf: [128]u8 = undefined;
    const root = try scratch(&buf, "io");
    defer @import("prompt_imprint_test.zig").rmTree(root);
    var m = try Imprint.open(a, root, 1, 1 << 20);
    defer m.deinit();
    var path: [256]u8 = undefined;
    const used = try std.fmt.bufPrintSentinel(&path, "{s}/used", .{m.dir}, 0);
    try dirs.unlink(used);
    try std.testing.expectEqual(@as(c_int, 0), platform.c.mkdir(used, 0o700));
    defer _ = platform.c.rmdir(used);
    try std.testing.expectError(error.LearnedDirectoryRead, dirs.used(root, 1));
}

test "an existing learned directory retries the parent sync that failed on its first open" {
    if (platform.windows) return error.SkipZigTest;
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(base);
    const root = try std.fmt.allocPrint(a, "{s}/first/second/learned", .{base});
    defer a.free(root);
    const Probe = struct {
        var target: []const u8 = "";
        var syncs: usize = 0;
        fn observe(path: []const u8) void {
            if (std.mem.eql(u8, path, target)) syncs += 1;
        }
    };
    Probe.target = root;
    Probe.syncs = 0;
    platform.atomic_file.testing.observer = &Probe.observe;
    defer platform.atomic_file.testing.observer = null;
    failed_parent_open = std.fs.path.dirname(root).?;
    defer failed_parent_open = null;
    try std.testing.expectError(error.ImprintDir, Imprint.open(a, root, 1, 1 << 20));
    try std.testing.expectEqual(@as(usize, 1), Probe.syncs);
    const stat = try std.Io.Dir.cwd().statFile(std.testing.io, root, .{});
    try std.testing.expectEqual(std.Io.File.Kind.directory, stat.kind);
    var m = try Imprint.open(a, root, 1, 1 << 20);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 2), Probe.syncs);
}
