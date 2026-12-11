//! TF_QWEN4_RESIDENT_Q8_FILE (with TF_QWEN4_RESIDENT_Q8=1).
const std = @import("std");
const sys = @import("sys");

pub const file_name = "tf-resident-q8.bin";
pub const file_name_q4 = "tf-resident-q4.bin";
/// Apple's arm64 page; a multiple of every smaller page this runs on.
pub const page: usize = 16384;
pub const parts = 3;
const magic = "TFQ8RES1".*;
const version: u32 = 1;

pub const Region = extern struct { offset: u64 = 0, len: u64 = 0 };
pub const Entry = extern struct { name: u64, check: u64, parts: [parts]Region };
const Header = extern struct { magic: [8]u8, version: u32, page: u32, count: u64, table: u64, size: u64 };

/// The configured path, or null when the switch is unset. `dir`: the checkpoint's directory.
pub fn path(a: std.mem.Allocator, dir: []const u8, four: bool) !?[:0]u8 {
    const raw = (try sys.environment.path("TF_QWEN4_RESIDENT_Q8_FILE", sys.environment.rawText("TF_QWEN4_RESIDENT_Q8_FILE"))) orelse return null;
    if (std.mem.eql(u8, raw, "0")) return null;
    if (std.mem.eql(u8, raw, "1")) return try std.fs.path.joinZ(a, &.{ dir, if (four) file_name_q4 else file_name });
    return try a.dupeSentinel(u8, raw, 0);
}
pub fn configured() bool {
    const raw = (sys.environment.path("TF_QWEN4_RESIDENT_Q8_FILE", sys.environment.rawText("TF_QWEN4_RESIDENT_Q8_FILE")) catch null) orelse return false;
    return !std.mem.eql(u8, raw, "0");
}

pub fn copies() bool {
    return !(sys.environment.read(bool, "TF_QWEN4_RESIDENT_Q8_MAP", true) catch true);
}

pub const Store = struct {
    a: std.mem.Allocator,
    final: [:0]u8,
    tmp: [:0]u8,
    fd: std.c.fd_t = -1,
    writing: bool = false,
    entries: std.AutoHashMapUnmanaged(u64, Entry) = .empty,
    /// Write mode: where the next part goes.
    end: u64 = page,
    maps: std.ArrayList([]align(std.heap.page_size_min) u8) = .empty,
    mapped: u64 = 0,

    /// Takes `final`. A file that is whole and of this version is read; anything else is written anew.
    pub fn open(a: std.mem.Allocator, final: [:0]u8) !Store {
        var s: Store = .{ .a = a, .final = final, .tmp = try std.fmt.allocPrintSentinel(a, "{s}.tmp", .{final}, 0) };
        errdefer s.close();
        s.read() catch {
            s.entries.clearRetainingCapacity();
            try s.rewrite();
        };
        return s;
    }
    fn read(s: *Store) !void {
        s.fd = std.c.open(s.final.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
        if (s.fd < 0) return error.Qwen4ResidentFile;
        var h: Header = undefined;
        try get(s.fd, std.mem.asBytes(&h), 0);
        const size = std.c.lseek(s.fd, 0, std.c.SEEK.END);
        if (!std.mem.eql(u8, &h.magic, &magic) or h.version != version or h.page != page or size < 0 or h.size != @as(u64, @intCast(size))) return error.Qwen4ResidentFile;
        if (h.count > 1 << 20 or h.table % page != 0 or h.table > h.size or h.count * @sizeOf(Entry) > h.size - h.table) return error.Qwen4ResidentFile;
        const table = try s.a.alloc(Entry, @intCast(h.count));
        defer s.a.free(table);
        try get(s.fd, std.mem.sliceAsBytes(table), h.table);
        try s.entries.ensureTotalCapacity(s.a, @intCast(h.count));
        for (table) |e| {
            for (e.parts) |r| if (r.offset % page != 0 or r.offset < page or r.offset > h.table or r.len > h.table - r.offset) return error.Qwen4ResidentFile;
            s.entries.putAssumeCapacity(e.name, e);
        }
    }
    /// Start the file over (the one on disk is missing, damaged, or from another checkpoint).
    pub fn rewrite(s: *Store) !void {
        if (s.maps.items.len != 0) return error.Qwen4ResidentFile;
        if (s.fd >= 0) _ = std.c.close(s.fd);
        s.entries.clearRetainingCapacity();
        s.fd = std.c.open(s.tmp.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, @as(std.c.mode_t, 0o644));
        if (s.fd < 0) return error.Qwen4ResidentFileCreate;
        s.writing = true;
        s.end = page;
    }
    fn key(name: []const u8) u64 {
        return std.hash.Wyhash.hash(version, name);
    }
    pub fn find(s: *const Store, name: []const u8, check: u64) ?Entry {
        const e = s.entries.get(key(name)) orelse return null;
        return if (e.check == check) e else null;
    }
    /// Write mode: the matrix's parts, each at a page boundary and padded to one.
    pub fn add(s: *Store, name: []const u8, check: u64, bytes: [parts][]const u8) !Entry {
        if (!s.writing) return error.Qwen4ResidentFile;
        var e: Entry = .{ .name = key(name), .check = check, .parts = undefined };
        for (&e.parts, bytes) |*r, b| {
            r.* = .{ .offset = s.end, .len = b.len };
            try put(s.fd, b, s.end);
            s.end += std.mem.alignForward(u64, b.len, page);
        }
        if (std.c.ftruncate(s.fd, @intCast(s.end)) != 0) return error.Qwen4ResidentFileWrite;
        try s.entries.put(s.a, e.name, e);
        return e;
    }
    /// Whole pages over one part; they stay mapped until `close`.
    pub fn map(s: *Store, r: Region) ![]align(std.heap.page_size_min) u8 {
        if (r.len == 0) return error.Qwen4ResidentFile;
        const m = try std.posix.mmap(null, std.mem.alignForward(usize, @intCast(r.len), page), .{ .READ = true }, .{ .TYPE = .PRIVATE }, s.fd, r.offset);
        errdefer std.posix.munmap(m);
        try s.maps.append(s.a, m);
        s.mapped += m.len;
        return m;
    }
    /// One part's bytes, read into `out` (the caller's own memory: nothing stays mapped).
    pub fn readPart(s: *Store, r: Region, out: []u8) !void {
        if (out.len != r.len) return error.Qwen4ResidentFile;
        try get(s.fd, out, r.offset);
    }
    /// Write mode: the table and the header, then the file takes its name.
    pub fn finish(s: *Store) !void {
        if (!s.writing) return;
        const table = try s.a.alloc(Entry, s.entries.count());
        defer s.a.free(table);
        var it = s.entries.valueIterator();
        var i: usize = 0;
        while (it.next()) |e| : (i += 1) table[i] = e.*;
        const at = s.end;
        try put(s.fd, std.mem.sliceAsBytes(table), at);
        const size = at + std.mem.alignForward(u64, table.len * @sizeOf(Entry), page);
        if (std.c.ftruncate(s.fd, @intCast(size)) != 0) return error.Qwen4ResidentFileWrite;
        const h: Header = .{ .magic = magic, .version = version, .page = @intCast(page), .count = table.len, .table = at, .size = size };
        try put(s.fd, std.mem.asBytes(&h), 0);
        if (std.c.fsync(s.fd) != 0) return error.Qwen4ResidentFileWrite;
        if (std.c.rename(s.tmp.ptr, s.final.ptr) != 0) return error.Qwen4ResidentFileWrite;
        s.writing = false;
    }
    /// After every device buffer over the mappings has been released.
    pub fn close(s: *Store) void {
        for (s.maps.items) |m| std.posix.munmap(m);
        s.maps.deinit(s.a);
        s.entries.deinit(s.a);
        if (s.fd >= 0) _ = std.c.close(s.fd);
        s.a.free(s.tmp);
        s.a.free(s.final);
        s.* = undefined;
    }
    fn get(fd: std.c.fd_t, out: []u8, at: u64) !void {
        var done: usize = 0;
        while (done < out.len) {
            const n = std.c.pread(fd, out.ptr + done, out.len - done, @intCast(at + done));
            if (n <= 0) return error.Qwen4ResidentFile;
            done += @intCast(n);
        }
    }
    fn put(fd: std.c.fd_t, bytes: []const u8, at: u64) !void {
        var done: usize = 0;
        while (done < bytes.len) {
            const n = std.c.pwrite(fd, bytes.ptr + done, bytes.len - done, @intCast(at + done));
            if (n <= 0) return error.Qwen4ResidentFileWrite;
            done += @intCast(n);
        }
    }
};

test "a written file is read back part for part, and another checkpoint's check is not found" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const name = try std.fmt.allocPrintSentinel(t.allocator, ".zig-cache/tmp/{s}/q8.bin", .{tmp.sub_path}, 0);
    defer t.allocator.free(name);
    const codes = try t.allocator.alloc(u8, 40000);
    defer t.allocator.free(codes);
    for (codes, 0..) |*c, i| c.* = @truncate(i * 7);
    const scales = [_]u8{ 1, 2, 3, 4 };
    const biases = [_]u8{ 9, 8, 7, 6, 5 };
    {
        var s = try Store.open(t.allocator, try t.allocator.dupeSentinel(u8, name, 0));
        defer s.close();
        try t.expect(s.writing);
        try t.expectEqual(null, s.find("a.weight", 11));
        const e = try s.add("a.weight", 11, .{ codes, &scales, &biases });
        try t.expectEqual(@as(u64, page), e.parts[0].offset);
        try t.expectEqual(@as(u64, 4 * page), e.parts[1].offset);
        // A part is readable through its mapping before the file is finished.
        const m = try s.map(e.parts[0]);
        try t.expectEqual(3 * page, m.len);
        try t.expectEqualSlices(u8, codes, m[0..codes.len]);
        _ = try s.add("b.weight", 12, .{ &biases, &scales, codes });
        try s.finish();
    }
    {
        var s = try Store.open(t.allocator, try t.allocator.dupeSentinel(u8, name, 0));
        defer s.close();
        try t.expect(!s.writing);
        try t.expectEqual(null, s.find("a.weight", 12));
        try t.expectEqual(null, s.find("c.weight", 11));
        const e = s.find("b.weight", 12).?;
        try t.expectEqual(@as(u64, codes.len), e.parts[2].len);
        try t.expectEqualSlices(u8, codes, (try s.map(e.parts[2]))[0..codes.len]);
        try t.expectEqualSlices(u8, &scales, (try s.map(e.parts[1]))[0..scales.len]);
        var back: [5]u8 = undefined;
        try s.readPart(e.parts[0], &back);
        try t.expectEqualSlices(u8, &biases, &back);
        try t.expectError(error.Qwen4ResidentFile, s.readPart(e.parts[1], &back));
        try t.expectError(error.Qwen4ResidentFile, s.add("c.weight", 1, .{ codes, &scales, &biases }));
        // A stale file is started over, and is then in write mode.
        var again = try Store.open(t.allocator, try t.allocator.dupeSentinel(u8, name, 0));
        defer again.close();
        try again.rewrite();
        try t.expect(again.writing);
        try t.expectEqual(null, again.find("b.weight", 12));
    }
}
test "a truncated file is written anew" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const name = try std.fmt.allocPrintSentinel(t.allocator, ".zig-cache/tmp/{s}/q8.bin", .{tmp.sub_path}, 0);
    defer t.allocator.free(name);
    const bytes = [_]u8{ 1, 2, 3 };
    {
        var s = try Store.open(t.allocator, try t.allocator.dupeSentinel(u8, name, 0));
        defer s.close();
        _ = try s.add("a", 1, .{ &bytes, &bytes, &bytes });
        try s.finish();
    }
    const fd = std.c.open(name.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
    try t.expect(fd >= 0);
    try t.expectEqual(0, std.c.ftruncate(fd, @intCast(2 * page)));
    _ = std.c.close(fd);
    var s = try Store.open(t.allocator, try t.allocator.dupeSentinel(u8, name, 0));
    defer s.close();
    try t.expect(s.writing);
}
