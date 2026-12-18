//! GGUF tensor-table admission: a declared tensor count the file cannot hold refuses before the table is allocated.
const std = @import("std");
const gguf = @import("gguf.zig");
const t = std.testing;

/// Refuses any one request above `cap` bytes, so an up-front table sized by a forged count fails here.
const Capped = struct {
    child: std.mem.Allocator,
    cap: usize,
    largest: usize = 0,

    fn allocator(self: *Capped) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    fn alloc(ctx: *anyopaque, len: usize, al: std.mem.Alignment, ret: usize) ?[*]u8 {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        self.largest = @max(self.largest, len);
        if (len > self.cap) return null;
        return self.child.rawAlloc(len, al, ret);
    }

    fn resize(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ret: usize) bool {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        self.largest = @max(self.largest, new_len);
        if (new_len > self.cap) return false;
        return self.child.rawResize(mem, al, new_len, ret);
    }

    fn remap(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, new_len: usize, ret: usize) ?[*]u8 {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        self.largest = @max(self.largest, new_len);
        if (new_len > self.cap) return null;
        return self.child.rawRemap(mem, al, new_len, ret);
    }

    fn free(ctx: *anyopaque, mem: []u8, al: std.mem.Alignment, ret: usize) void {
        const self: *Capped = @ptrCast(@alignCast(ctx));
        self.child.rawFree(mem, al, ret);
    }
};

fn put(buf: *std.ArrayList(u8), comptime T: type, v: T) !void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    try buf.appendSlice(t.allocator, &b);
}

/// A GGUF v3 file declaring `declared` tensors with no metadata, holding `real` f32[4] tensors and their data.
fn build(declared: u64, real: usize, pad: usize) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(t.allocator);
    try buf.appendSlice(t.allocator, "GGUF");
    try put(&buf, u32, 3);
    try put(&buf, u64, declared);
    try put(&buf, u64, 0);
    for (0..real) |i| {
        var name: [8]u8 = undefined;
        const n = try std.fmt.bufPrint(&name, "t{d}", .{i});
        try put(&buf, u64, n.len);
        try buf.appendSlice(t.allocator, n);
        try put(&buf, u32, 1);
        try put(&buf, u64, 4);
        try put(&buf, u32, 0);
        try put(&buf, u64, i * 16);
    }
    while (buf.items.len % 32 != 0) try buf.append(t.allocator, 0);
    for (0..real * 4) |i| try put(&buf, u32, @bitCast(@as(f32, @floatFromInt(i))));
    try buf.appendNTimes(t.allocator, 0, pad);
    return buf.toOwnedSlice(t.allocator);
}

fn openBytes(a: std.mem.Allocator, bytes: []const u8) !gguf.GgufFile {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "c.gguf", .data = bytes });
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "c.gguf" });
    defer t.allocator.free(path);
    return gguf.GgufFile.open(a, path);
}

test "GGUF count: a tensor count the file cannot hold refuses before an oversized table allocation" {
    // 64 KiB of padding admits at most ~2700 entries, but the file declares one per byte.
    const bytes = try build(64 * 1024, 0, 64 * 1024);
    defer t.allocator.free(bytes);
    var cap: Capped = .{ .child = t.allocator, .cap = 1 << 20 };
    try t.expectError(error.UnexpectedEof, openBytes(cap.allocator(), bytes));
    // Never more than the reader's 256 KiB header buffer: the 5 MiB table is never requested.
    try t.expect(cap.largest <= 256 * 1024);
}

test "GGUF count: well-formed files keep every tensor, offset and byte" {
    for ([_]usize{ 1, 3, 17 }) |n| {
        const bytes = try build(n, n, 0);
        defer t.allocator.free(bytes);
        var cap: Capped = .{ .child = t.allocator, .cap = 1 << 20 };
        var gf = try openBytes(cap.allocator(), bytes);
        defer gf.close();
        try t.expectEqual(@as(usize, n), gf.tensors.count());
        for (0..n) |i| {
            var name: [8]u8 = undefined;
            const ti = gf.getTensor(try std.fmt.bufPrint(&name, "t{d}", .{i})).?;
            try t.expectEqual(@as(u64, 16), ti.byte_len);
            try t.expectEqual(gf.tensor_data_offset + i * 16, ti.data_offset);
        }
    }
}
