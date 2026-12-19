//! Reusable Metal 4 Private|untracked GPU storage helpers and 16 MiB small-tensor slab arena.
const std = @import("std");
const types = @import("types.zig");
const objc = @import("objc.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("device.zig").Buffer;
const Queue = @import("command.zig").Queue;

pub const default_slab_bytes: usize = 16 * 1024 * 1024;
pub const align_bytes: usize = 256;

pub const Slice = struct {
    buf: Buffer,
    off: usize,
    len: usize,
};

pub fn alignUp(n: usize, alignment: usize) error{ InvalidAlignment, Overflow }!usize {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
    const added = std.math.add(usize, n, alignment - 1) catch return error.Overflow;
    return added & ~(alignment - 1);
}

/// Stage immutable bytes into a Private|untracked GPU buffer via synchronous blit copy.
pub fn stagePrivateBuffer(device: Device, queue: Queue, src: []const u8) !Buffer {
    const n = @max(src.len, 16);
    const dst = try device.buffer(n, types.ResourceOptions.private_untracked);
    errdefer dst.deinit();
    if (src.len == 0) {
        try fillZeroSync(queue, dst, n);
        return dst;
    }

    const stg = try device.buffer(n, types.ResourceOptions.shared_untracked);
    defer stg.deinit();
    const stg_bytes = stg.contents()[0..n];
    @memcpy(stg_bytes[0..src.len], src);
    if (src.len < n) @memset(stg_bytes[src.len..n], 0);

    const pool = objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const bl = cb.blit();
    bl.copy(stg, 0, dst, 0, n);
    bl.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
    return dst;
}

/// Zero-fill a Private|untracked GPU buffer synchronously via blit encoder.
pub fn fillZeroSync(queue: Queue, dst: Buffer, len: usize) !void {
    if (len == 0) return;
    const pool = objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const bl = cb.blit();
    bl.fill(dst, 0, len, 0);
    bl.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;
}

/// Sub-allocates small read-only tensors (norms, biases, routers) inside 16 MiB Private|untracked slabs.
pub const PrivateSmallArena = struct {
    gpa: std.mem.Allocator,
    device: Device,
    queue: Queue,
    slab_bytes: usize,
    slabs: std.ArrayList(Buffer) = .empty,
    cur_stg: ?Buffer = null,
    cur_priv: ?Buffer = null,
    cur_used: usize = 0,

    pub fn init(gpa: std.mem.Allocator, device: Device, queue: Queue, slab_bytes: usize) !PrivateSmallArena {
        return .{
            .gpa = gpa,
            .device = device,
            .queue = queue,
            .slab_bytes = try alignUp(@max(slab_bytes, align_bytes), align_bytes),
        };
    }

    pub fn deinit(self: *PrivateSmallArena) void {
        if (self.cur_stg) |s| s.deinit();
        for (self.slabs.items) |b| b.deinit();
        self.slabs.deinit(self.gpa);
    }

    pub fn flush(self: *PrivateSmallArena) !void {
        const stg = self.cur_stg orelse return;
        const dst = self.cur_priv orelse return;
        defer {
            stg.deinit();
            self.cur_stg = null;
            self.cur_priv = null;
            self.cur_used = 0;
        }
        if (self.cur_used > 0) {
            const pool = objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            const bl = cb.blit();
            bl.copy(stg, 0, dst, 0, self.cur_used);
            bl.end();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.GpuFailed;
        }
    }

    pub fn stage(self: *PrivateSmallArena, src: []const u8) !Slice {
        const padded = try alignUp(@max(src.len, 16), align_bytes);
        if (padded > self.slab_bytes) {
            const dedicated = try stagePrivateBuffer(self.device, self.queue, src);
            errdefer dedicated.deinit();
            try self.slabs.append(self.gpa, dedicated);
            return .{ .buf = dedicated, .off = 0, .len = src.len };
        }
        if (self.cur_stg == null or padded > self.slab_bytes - self.cur_used) {
            try self.flush();
            const priv = try self.device.buffer(self.slab_bytes, types.ResourceOptions.private_untracked);
            errdefer priv.deinit();
            const stg = try self.device.buffer(self.slab_bytes, types.ResourceOptions.shared_untracked);
            errdefer stg.deinit();
            try self.slabs.append(self.gpa, priv);
            self.cur_priv = priv;
            self.cur_stg = stg;
            self.cur_used = 0;
        }
        const off = self.cur_used;
        const stg_bytes = self.cur_stg.?.contents()[off .. off + padded];
        if (src.len > 0) @memcpy(stg_bytes[0..src.len], src);
        @memset(stg_bytes[src.len..padded], 0);
        self.cur_used += padded;
        return .{ .buf = self.cur_priv.?, .off = off, .len = src.len };
    }
};

test "turbo_arena: alignUp and ResourceOptions private_untracked / shared_untracked bitflags" {
    try std.testing.expectEqual(@as(usize, 0), try alignUp(0, align_bytes));
    try std.testing.expectEqual(@as(usize, 256), try alignUp(1, align_bytes));
    try std.testing.expectEqual(@as(usize, 256), try alignUp(256, align_bytes));
    try std.testing.expectEqual(@as(usize, 512), try alignUp(257, align_bytes));
    try std.testing.expectError(error.InvalidAlignment, alignUp(16, 0));
    try std.testing.expectError(error.InvalidAlignment, alignUp(16, 3));
    try std.testing.expectError(error.Overflow, alignUp(std.math.maxInt(usize), align_bytes));
    try std.testing.expectEqual(
        types.ResourceOptions.private | types.ResourceOptions.untracked,
        types.ResourceOptions.private_untracked,
    );
    try std.testing.expectEqual(
        types.ResourceOptions.shared | types.ResourceOptions.untracked,
        types.ResourceOptions.shared_untracked,
    );
}
