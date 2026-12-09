//! Host RAM availability and preflight for mapped CUDA allocations.
const std = @import("std");
const device_memory = @import("memory.zig");
const gib: f64 = 1 << 30;

/// What /proc/meminfo or GlobalMemoryStatusEx says about physical RAM.
pub const MemInfo = struct { total: u64, available: u64 };

/// The persistent mapped table and temporary mapped staging held together during loading.
pub const HostEmbeddingPlan = struct {
    persistent: u64 = 0,
    staging: u64 = 0,

    pub fn peak(p: HostEmbeddingPlan) error{SizeOverflow}!u64 {
        return std.math.add(u64, p.persistent, p.staging) catch error.SizeOverflow;
    }
};

/// Keep 1 GiB or one thirty-second of physical RAM available to the rest of the host.
pub fn hostReserveBytes(total: u64) u64 {
    return @max(1 << 30, total / 32);
}

/// Host bytes available for another commitment after retaining the common host reserve.
pub fn hostRoom(host: MemInfo) u64 {
    return host.available -| hostReserveBytes(host.total);
}

pub fn meminfo(text: []const u8) ?MemInfo {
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

/// Current physical RAM availability for a new pinned allocation; existing pins already reduce this reading.
pub fn hostMemoryInfo(a: std.mem.Allocator, io: std.Io) error{HostMemoryUnavailable}!MemInfo {
    if (@import("builtin").os.tag == .windows) {
        const info = windowsMem() orelse return error.HostMemoryUnavailable;
        return if (info.total > 0 and info.available <= info.total) info else error.HostMemoryUnavailable;
    }
    const text = procText(a, io, "/proc/meminfo") orelse return error.HostMemoryUnavailable;
    defer a.free(text);
    return meminfo(text) orelse error.HostMemoryUnavailable;
}

/// Compare planned mapped allocations with current availability; this preflight does not reserve host RAM.
pub fn admitHostEmbedding(a: std.mem.Allocator, plan: HostEmbeddingPlan, host: MemInfo, pinned: u64, unified: bool, problem: *[]const u8) !bool {
    if (unified) {
        problem.* = "mapped host embedding requires separate host and device memory; this CUDA device uses unified memory";
        return false;
    }
    const peak = plan.peak() catch {
        problem.* = "mapped host embedding size overflows the host allocation budget";
        return false;
    };
    const reserve = hostReserveBytes(host.total);
    const host_room = host.available -| reserve;
    if (peak <= host_room) return true;
    problem.* = try std.fmt.allocPrint(a, "mapped host embedding needs {d:.2} GiB persistent plus {d:.2} GiB staging ({d:.2} GiB peak); {d:.2} GiB is already pinned, while system MemAvailable is {d:.2} GiB with a {d:.2} GiB host reserve", .{
        @as(f64, @floatFromInt(plan.persistent)) / gib,
        @as(f64, @floatFromInt(plan.staging)) / gib,
        @as(f64, @floatFromInt(peak)) / gib,
        @as(f64, @floatFromInt(pinned)) / gib,
        @as(f64, @floatFromInt(host.available)) / gib,
        @as(f64, @floatFromInt(reserve)) / gib,
    });
    return false;
}

/// Preflight immediately before loading. Existing pinned bytes are diagnostic only, not subtracted twice.
pub fn admitHostLoad(a: std.mem.Allocator, io: std.Io, plan: HostEmbeddingPlan, unified: bool, problem: *[]const u8) !bool {
    const peak = plan.peak() catch {
        problem.* = "mapped host embedding size overflows the host allocation budget";
        return false;
    };
    if (peak == 0) return true;
    if (unified) return admitHostEmbedding(a, plan, .{ .total = 0, .available = 0 }, device_memory.usage(false).host, true, problem);
    const host = hostMemoryInfo(a, io) catch {
        problem.* = "cannot read system physical-memory availability for mapped host embedding admission";
        return false;
    };
    return admitHostEmbedding(a, plan, host, device_memory.usage(false).host, false, problem);
}

/// Stream a small procfs file; procfs reports size zero, so positional readFileAlloc stops immediately.
pub fn procText(a: std.mem.Allocator, io: std.Io, path: []const u8) ?[]u8 {
    var file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var r = file.readerStreaming(io, &buf);
    return r.interface.allocRemaining(a, .limited(1 << 20)) catch null;
}

/// What GlobalMemoryStatusEx says about physical memory, in bytes (Windows; null where the call fails).
pub fn windowsMem() ?MemInfo {
    var s: MemoryStatusEx = std.mem.zeroes(MemoryStatusEx);
    s.dwLength = @sizeOf(MemoryStatusEx);
    if (GlobalMemoryStatusEx(&s) == 0) return null;
    return .{ .total = s.ullTotalPhys, .available = s.ullAvailPhys };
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
