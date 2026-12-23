//! In-memory disk with a byte quota, one-shot fault injection and replace-or-keep writes, for spill tests.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Owns every key and value; `env_seam.DiskOps.of(&fs)` exposes it to seam-aware code.
pub const MemFs = struct {
    gpa: Allocator,
    files: std.StringHashMapUnmanaged([]u8) = .empty,
    /// Total stored bytes allowed; a write past it fails with `error.NoSpaceLeft`, like a full disk or spill cap.
    max_bytes: u64 = std.math.maxInt(u64),
    used_bytes: u64 = 0,
    /// Returned by the next write instead of writing, then cleared.
    fail_next_write: ?anyerror = null,
    /// Returned by the next read instead of reading, then cleared.
    fail_next_read: ?anyerror = null,

    pub fn init(gpa: Allocator, max_bytes: u64) MemFs {
        return .{ .gpa = gpa, .max_bytes = max_bytes };
    }

    pub fn deinit(fs: *MemFs) void {
        var it = fs.files.iterator();
        while (it.next()) |entry| {
            fs.gpa.free(entry.key_ptr.*);
            fs.gpa.free(entry.value_ptr.*);
        }
        fs.files.deinit(fs.gpa);
        fs.* = undefined;
    }

    /// The caller owns the returned copy.
    pub fn readAlloc(fs: *MemFs, gpa: Allocator, path: []const u8) anyerror![]u8 {
        if (fs.fail_next_read) |err| {
            fs.fail_next_read = null;
            return err;
        }
        const bytes = fs.files.get(path) orelse return error.FileNotFound;
        return gpa.dupe(u8, bytes);
    }

    /// Every failure, planted or real, returns before the map changes, so an existing entry keeps its bytes.
    pub fn writeAtomic(fs: *MemFs, path: []const u8, bytes: []const u8) anyerror!void {
        if (path.len == 0) return error.BadPathName;
        if (fs.fail_next_write) |err| {
            fs.fail_next_write = null;
            return err;
        }
        const old = fs.files.getPtr(path);
        const old_len: u64 = if (old) |slot| slot.len else 0;
        const after = std.math.add(u64, fs.used_bytes - old_len, bytes.len) catch return error.NoSpaceLeft;
        if (after > fs.max_bytes) return error.NoSpaceLeft;
        const copy = try fs.gpa.dupe(u8, bytes);
        if (old) |slot| {
            fs.gpa.free(slot.*);
            slot.* = copy;
        } else {
            errdefer fs.gpa.free(copy);
            const key = try fs.gpa.dupe(u8, path);
            errdefer fs.gpa.free(key);
            try fs.files.ensureUnusedCapacity(fs.gpa, 1);
            fs.files.putAssumeCapacityNoClobber(key, copy);
        }
        fs.used_bytes = after;
    }

    pub fn remove(fs: *MemFs, path: []const u8) anyerror!void {
        const entry = fs.files.fetchRemove(path) orelse return error.FileNotFound;
        fs.used_bytes -= entry.value.len;
        fs.gpa.free(entry.key);
        fs.gpa.free(entry.value);
    }

    pub fn exists(fs: *MemFs, path: []const u8) bool {
        return fs.files.contains(path);
    }

    pub fn totalBytes(fs: *MemFs) u64 {
        return fs.used_bytes;
    }
};

const testing = std.testing;

fn expectEntry(fs: *MemFs, path: []const u8, want: []const u8) !void {
    const got = try fs.readAlloc(testing.allocator, path);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(want, got);
}

test "env seam MemFs: reads return independent copies and missing paths fail cleanly" {
    var fs: MemFs = .init(testing.allocator, 1024);
    defer fs.deinit();
    try fs.writeAtomic("a", "hello");
    const copy = try fs.readAlloc(testing.allocator, "a");
    defer testing.allocator.free(copy);
    copy[0] = 'J';
    try expectEntry(&fs, "a", "hello");
    try testing.expectError(error.FileNotFound, fs.readAlloc(testing.allocator, "b"));
    try testing.expectError(error.FileNotFound, fs.remove("b"));
    try testing.expectError(error.BadPathName, fs.writeAtomic("", "x"));
    try fs.writeAtomic("empty", "");
    try testing.expect(fs.exists("empty"));
    try testing.expectEqual(@as(u64, 5), fs.totalBytes());
}

test "env seam MemFs: the quota counts a replacement by its size change and refuses one byte past it" {
    var fs: MemFs = .init(testing.allocator, 10);
    defer fs.deinit();
    try fs.writeAtomic("a", "0123456789");
    try testing.expectError(error.NoSpaceLeft, fs.writeAtomic("b", "x"));
    try testing.expect(!fs.exists("b"));
    try fs.writeAtomic("a", "abcdefghij");
    try testing.expectError(error.NoSpaceLeft, fs.writeAtomic("a", "abcdefghijk"));
    try expectEntry(&fs, "a", "abcdefghij");
    try fs.writeAtomic("a", "abc");
    try fs.writeAtomic("b", "1234567");
    try testing.expectEqual(@as(u64, 10), fs.totalBytes());
}

test "env seam MemFs: planted read and write faults fire once and change nothing" {
    var fs: MemFs = .init(testing.allocator, 64);
    defer fs.deinit();
    try fs.writeAtomic("a", "old");
    fs.fail_next_read = error.InputOutput;
    try testing.expectError(error.InputOutput, fs.readAlloc(testing.allocator, "a"));
    try testing.expectEqual(@as(?anyerror, null), fs.fail_next_read);
    try expectEntry(&fs, "a", "old");
    fs.fail_next_write = error.InputOutput;
    try testing.expectError(error.InputOutput, fs.writeAtomic("a", "new"));
    try testing.expectEqual(@as(?anyerror, null), fs.fail_next_write);
    try expectEntry(&fs, "a", "old");
    try fs.writeAtomic("a", "new");
    try expectEntry(&fs, "a", "new");
}

fn writesUnderAllocationFailure(gpa: Allocator) !void {
    var fs: MemFs = .init(gpa, 64);
    defer fs.deinit();
    try fs.writeAtomic("keep", "resident");
    fs.writeAtomic("keep", "replaced!") catch |err| {
        try expectEntry(&fs, "keep", "resident");
        try testing.expectEqual(@as(u64, 8), fs.totalBytes());
        return err;
    };
    fs.writeAtomic("new", "spill") catch |err| {
        try testing.expect(!fs.exists("new"));
        try expectEntry(&fs, "keep", "replaced!");
        try testing.expectEqual(@as(u64, 9), fs.totalBytes());
        return err;
    };
    try testing.expectEqual(@as(u64, 14), fs.totalBytes());
}

test "env seam MemFs: every allocation failure leaves prior entries and the byte count intact, without leaks" {
    try testing.checkAllAllocationFailures(testing.allocator, writesUnderAllocationFailure, .{});
}
