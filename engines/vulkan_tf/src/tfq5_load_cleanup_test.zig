//! TFQ shard loading releases what it took on failure: a refused MoE shard's mapping, and a listed name on OOM.
const builtin = @import("builtin");
const std = @import("std");
const gpu = @import("gpu.zig");
const tfq3 = @import("tfq3.zig");
const tfq5 = @import("tfq5.zig");
const t = std.testing;

fn tmpPath(tmp: *t.TmpDir, name: []const u8) ![]u8 {
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    return std.fs.path.join(t.allocator, &.{ dir, name });
}

/// Live mappings of `path` in this process (Linux). /proc files report size 0, so this reads until EOF.
fn liveMappings(path: []const u8) !usize {
    const fd = std.c.open("/proc/self/maps", .{});
    if (fd < 0) return error.SkipZigTest;
    defer _ = std.c.close(fd);
    var maps: std.ArrayList(u8) = .empty;
    defer maps.deinit(t.allocator);
    var buf: [1 << 16]u8 = undefined;
    while (true) {
        const n = std.c.read(fd, &buf, buf.len);
        if (n <= 0) break;
        try maps.appendSlice(t.allocator, buf[0..@intCast(n)]);
    }
    try t.expect(maps.items.len > 0);
    var n: usize = 0;
    var lines = std.mem.splitScalar(u8, maps.items, '\n');
    while (lines.next()) |line| {
        if (std.mem.endsWith(u8, line, path)) n += 1;
    }
    return n;
}

test "TFQ load cleanup: a refused MoE shard leaves no mapping behind" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // Not a TFP5 shard: the magic check refuses it right after the file is mapped.
    const junk: [4096]u8 = @splat(0xab);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = &junk });
    const path = try tmpPath(&tmp, "moe_L00.tffp5");
    defer t.allocator.free(path);
    // Nothing reaches the device before the parse refuses the file.
    var ctx: gpu.Context = undefined;
    for (0..8) |_| {
        if (tfq5.Tfq5MoeLayer.loadFromFile(t.allocator, &ctx, path, 0, false, true)) |layer| {
            var owned = layer;
            owned.deinit();
            return error.TestUnexpectedResult;
        } else |_| {}
    }
    try t.expectEqual(@as(usize, 0), try liveMappings(path));
}

fn listBoth(a: std.mem.Allocator, dir: []const u8) !void {
    for ([_]*const fn (std.mem.Allocator, []const u8) anyerror![][]u8{ tfq5.listTffp5Files, tfq3.listTffpwFiles }) |list| {
        const names = try list(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        try t.expectEqual(@as(usize, 2), names.len);
    }
}

test "TFQ load cleanup: shard listings free every name at each allocation failure" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "moe_L00.tffp5", "moe_L01.tffp5", "a.tffpw", "b.tffpw", "skip.bin" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "x" });
    }
    const dir = try tmpPath(&tmp, "");
    defer t.allocator.free(dir);
    try t.checkAllAllocationFailures(t.allocator, listBoth, .{dir});
}
