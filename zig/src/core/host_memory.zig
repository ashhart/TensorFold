//! Shared host-RAM snapshot and headroom policy for mapped backend allocations.
const std = @import("std");
const builtin = @import("builtin");

pub const MemInfo = struct { total: u64, available: u64 };

/// Keep one GiB or one thirty-second of physical RAM available to the host.
pub fn reserveBytes(total: u64) u64 {
    return @max(@as(u64, 1 << 30), total / 32);
}

/// Current MemAvailable already reflects existing pinned allocations.
pub fn additionalRoom(info: MemInfo) u64 {
    return info.available -| reserveBytes(info.total);
}

/// Read current physical RAM without adding free pages parked on Linux per-CPU lists.
pub fn currentInfo(a: std.mem.Allocator, io: std.Io) ?MemInfo {
    if (builtin.os.tag == .windows) return windowsMem();
    const text = procText(a, io) orelse return null;
    defer a.free(text);
    return parse(text);
}

pub fn parse(text: []const u8) ?MemInfo {
    var total: ?u64 = null;
    var available: ?u64 = null;
    var rows = std.mem.tokenizeScalar(u8, text, '\n');
    while (rows.next()) |row| {
        var words = std.mem.tokenizeAny(u8, row, ": \t");
        const key = words.next() orelse continue;
        const is_total = std.mem.eql(u8, key, "MemTotal");
        if (!is_total and !std.mem.eql(u8, key, "MemAvailable")) continue;
        const kib = std.fmt.parseInt(u64, words.next() orelse return null, 10) catch return null;
        if (!std.mem.eql(u8, words.next() orelse return null, "kB") or words.next() != null) return null;
        const bytes = std.math.mul(u64, kib, 1024) catch return null;
        if (is_total) {
            if (total != null) return null;
            total = bytes;
        } else {
            if (available != null) return null;
            available = bytes;
        }
    }
    const t = total orelse return null;
    const a = available orelse return null;
    return if (t > 0 and a <= t) .{ .total = t, .available = a } else null;
}

fn procText(a: std.mem.Allocator, io: std.Io) ?[]u8 {
    var file = std.Io.Dir.cwd().openFile(io, "/proc/meminfo", .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var reader = file.readerStreaming(io, &buf);
    return reader.interface.allocRemaining(a, .limited(1 << 20)) catch null;
}

fn windowsMem() ?MemInfo {
    var status: MemoryStatusEx = std.mem.zeroes(MemoryStatusEx);
    status.dwLength = @sizeOf(MemoryStatusEx);
    if (GlobalMemoryStatusEx(&status) == 0) return null;
    return if (status.ullTotalPhys > 0 and status.ullAvailPhys <= status.ullTotalPhys)
        .{ .total = status.ullTotalPhys, .available = status.ullAvailPhys }
    else
        null;
}

const BOOL = c_int;
const MemoryStatusEx = extern struct {
    dwLength: u32,
    dwMemoryLoad: u32,
    ullTotalPhys: u64,
    ullAvailPhys: u64,
    ullTotalPageFile: u64,
    ullAvailPageFile: u64,
    ullTotalVirtual: u64,
    ullAvailVirtual: u64,
    ullAvailExtendedVirtual: u64,
};
extern "kernel32" fn GlobalMemoryStatusEx(lpBuffer: *MemoryStatusEx) BOOL;

test "host memory parser reads MemTotal and MemAvailable exactly" {
    const gib: u64 = 1 << 30;
    const info = parse("MemAvailable: 8388608 kB\nMemTotal: 33554432 kB\n") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u64, 32 * gib), info.total);
    try std.testing.expectEqual(@as(u64, 8 * gib), info.available);
}

test "host memory reserve uses the shared floor and proportional share" {
    const gib: u64 = 1 << 30;
    try std.testing.expectEqual(gib, reserveBytes(16 * gib));
    try std.testing.expectEqual(gib, reserveBytes(32 * gib));
    try std.testing.expectEqual(2 * gib, reserveBytes(64 * gib));
    try std.testing.expectEqual(7 * gib, additionalRoom(.{ .total = 32 * gib, .available = 8 * gib }));
}

test "host memory snapshot reads system availability" {
    const info = currentInfo(std.testing.allocator, std.testing.io) orelse return error.SkipZigTest;
    try std.testing.expect(info.total > 0 and info.available <= info.total);
}
