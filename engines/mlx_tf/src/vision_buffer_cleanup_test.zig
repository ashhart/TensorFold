const std = @import("std");
const load = @import("vision_load.zig");
const Buffer = @import("metal4.zig").Buffer;
const t = std.testing;

const Context = struct {
    storage: [32][128]u16 = undefined,
    active: [32]bool = @splat(false),
    live: usize = 0,

    pub fn allocBuffer(self: *@This(), bytes: usize) !Buffer {
        for (&self.active, 0..) |*used, i| {
            if (used.*) continue;
            used.* = true;
            self.live += 1;
            const data = std.mem.sliceAsBytes(&self.storage[i]);
            @memset(data, 0xa5);
            return .{ .id = @ptrCast(data.ptr), .gpu_addr = i, .ptr = data.ptr, .len = @max(bytes, 16) };
        }
        return error.BufferAllocFailed;
    }

    pub fn freeBuffer(self: *@This(), buffer: Buffer) void {
        std.debug.assert(self.active[buffer.gpu_addr]);
        self.active[buffer.gpu_addr] = false;
        self.live -= 1;
    }
};

const Owner = struct {
    a: std.mem.Allocator,
    ctx: *Context,
    bufs: std.ArrayList(Buffer) = .empty,

    fn release(self: *@This()) void {
        for (self.bufs.items) |buffer| self.ctx.freeBuffer(buffer);
        self.bufs.clearRetainingCapacity();
    }

    fn deinit(self: *@This()) void {
        self.release();
        self.bufs.deinit(self.a);
    }
};

fn firstAppendFailure(zero: bool) !void {
    var context: Context = .{};
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var owner: Owner = .{ .a = failing.allocator(), .ctx = &context };
    defer owner.deinit();
    const result = if (zero) load.allocZerosBf16(&owner, 4) else load.allocUploadBf16(&owner, &.{ 7, 11 });
    try t.expectError(error.OutOfMemory, result);
    try t.expectEqual(@as(usize, 0), context.live);
}

test "vision cleanup: failed upload ownership registration frees the buffer" {
    try firstAppendFailure(false);
}

test "vision cleanup: failed zero-buffer ownership registration frees the buffer" {
    try firstAppendFailure(true);
}

fn exercise(a: std.mem.Allocator) !void {
    var context: Context = .{};
    var owner: Owner = .{ .a = a, .ctx = &context };
    defer owner.deinit();
    for (0..20) |i| {
        const buffer = (if (i % 2 == 0) load.allocUploadBf16(&owner, &.{ 7, 11 }) else load.allocZerosBf16(&owner, 0)) catch |err| {
            owner.release();
            try t.expectEqual(@as(usize, 0), context.live);
            return err;
        };
        if (i % 2 == 0) {
            try t.expectEqualSlices(u16, &.{ 7, 11 }, buffer.slice(u16, 2));
        } else {
            for (buffer.ptr[0..buffer.len]) |byte| try t.expectEqual(@as(u8, 0), byte);
        }
    }
    try t.expectEqual(owner.bufs.items.len, context.live);
    owner.release();
    try t.expectEqual(@as(usize, 0), context.live);
}

test "vision cleanup: allocation sweep preserves uploaded bytes and releases earlier buffers" {
    try t.checkAllAllocationFailures(t.allocator, exercise, .{});
}
