//! A lazily opened safetensors file's tensor mappings: one read-only map per tensor, made on first use, dropped by age.
const std = @import("std");
const builtin = @import("builtin");

const Map = []align(std.heap.page_size_min) u8;
const View = struct { map: Map, tick: u64 };
const empty: [0]u8 align(std.heap.page_size_min) = .{};

/// One file's mapped tensors by header name, in the order they were mapped. Not thread-safe, as Checkpoint.used is not.
pub const Views = struct {
    views: std.StringArrayHashMapUnmanaged(View) = .empty,
    /// This file's own count of mappings made; `clock` points here until a checkpoint shares one count among its files.
    ticks: u64 = 0,
    clock: *u64 = undefined,
    /// The file's length when it was opened, as a whole map's own length is.
    size: usize = 0,

    /// Per-tensor maps go through POSIX mmap; a Windows build refuses the lazy open by name.
    pub const supported = builtin.os.tag != .windows;
    /// What a lazy file's whole-file mapping holds: no bytes.
    pub const none: Map = @constCast(&empty);

    /// `len` bytes at file offset `at` of tensor `key` (a name the header owns), mapped on its first use.
    pub fn view(l: *Views, gpa: std.mem.Allocator, fd: std.posix.fd_t, key: []const u8, at: usize, len: usize) ![]const u8 {
        if (comptime !supported) return error.LazyMapsUnsupported;
        if (len == 0) return &.{};
        const page = std.heap.pageSize();
        const lo = std.mem.alignBackward(usize, at, page);
        if (l.views.get(key)) |v| return v.map[at - lo ..][0..len];
        try l.views.ensureUnusedCapacity(gpa, 1);
        const span = std.mem.alignForward(usize, at + len, page) - lo;
        const map = try std.posix.mmap(null, span, .{ .READ = true }, .{ .TYPE = .SHARED }, fd, lo);
        l.views.putAssumeCapacity(key, .{ .map = map, .tick = l.clock.* });
        l.clock.* += 1;
        return map[at - lo ..][0..len];
    }

    /// Unmaps every tensor mapped at tick `since` or later; a later `view` maps it again.
    pub fn unmap(l: *Views, since: u64) void {
        if (comptime !supported) return;
        while (l.views.count() > 0 and l.views.values()[l.views.count() - 1].tick >= since) {
            std.posix.munmap(l.views.pop().?.value.map);
        }
    }

    pub fn deinit(l: *Views, gpa: std.mem.Allocator) void {
        l.unmap(0);
        l.views.deinit(gpa);
    }
};
