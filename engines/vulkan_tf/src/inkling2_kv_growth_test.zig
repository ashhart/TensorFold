//! CPU storage exercises the production KV transaction, including failed growth.
const std = @import("std");
const growth = @import("inkling2_kv_growth.zig");
const a = std.testing.allocator;
const Shape = struct {
    pub const NUM_VISITS = 2;
    pub const NUM_KV_HEADS = 2;
    pub const HEAD_DIM = 64;
    pub fn visitSchedule(_: usize) struct { is_global: bool } {
        return .{ .is_global = true };
    }
};
const Buffer = struct {
    data: []u8,
    pub fn view(self: Buffer, offset: usize) []u8 {
        return self.data[offset..];
    }
};
const Context = struct {
    live: usize = 0,
    peak: usize = 0,
    budget: usize = std.math.maxInt(usize),
    calls: usize = 0,
    fail_at: ?usize = null,
    fail_commit: bool = false,
    required: u64 = 0,
    pub fn requireDeviceMemory(self: *Context, _: anytype, _: u32, bytes: u64) !void {
        self.required = bytes;
        if (bytes > self.budget -| self.live) return error.OutOfDeviceMemory;
    }
    pub fn allocDeviceBuffer(self: *Context, len: usize) !Buffer {
        self.calls += 1;
        if (self.fail_at == self.calls) return error.OutOfDeviceMemory;
        const data = try a.alloc(u8, len);
        @memset(data, 0xcd);
        self.live += len;
        self.peak = @max(self.peak, self.live);
        return .{ .data = data };
    }
    pub fn freeBuffer(self: *Context, buf: Buffer) void {
        self.live -= buf.data.len;
        a.free(buf.data);
    }
    const Command = struct {
        ctx: *Context,
        pub fn copyBuffer(_: Command, dst: Buffer, d: u64, src: Buffer, s: u64, len: u64) void {
            @memcpy(dst.data[@intCast(d)..][0..@intCast(len)], src.data[@intCast(s)..][0..@intCast(len)]);
        }
        pub fn commit(self: Command) !void {
            if (self.ctx.fail_commit) return error.SubmitFailed;
        }
    };
    pub fn beginCommandBuffer(self: *Context) Command {
        return .{ .ctx = self };
    }
    pub fn waitIdle(_: *Context) !void {}
};
const Model = struct {
    a: std.mem.Allocator = a,
    ctx: *Context,
    max_context: u32 = 100,
    global_ring: u32 = 4,
    pos: u32 = 3,
    global_kv_bufs: std.ArrayList(Buffer) = .empty,
    visit_k_buf: [2]Buffer = undefined,
    visit_v_buf: [2]Buffer = undefined,
    visit_k_off: [2]usize = @splat(0),
    visit_v_off: [2]usize = @splat(0),
    visit_k_cache: [2][]u8 = undefined,
    visit_v_cache: [2][]u8 = undefined,
    fn init(ctx: *Context) !Model {
        var model: Model = .{ .ctx = ctx };
        errdefer model.deinit();
        for (0..4) |i| {
            const buf = try ctx.allocDeviceBuffer(1024);
            errdefer ctx.freeBuffer(buf);
            for (buf.data, 0..) |*v, index| v.* = @truncate(index * 37 + i * 53);
            try model.global_kv_bufs.append(a, buf);
        }
        for (0..2) |i| {
            model.visit_k_buf[i] = model.global_kv_bufs.items[2 * i];
            model.visit_v_buf[i] = model.global_kv_bufs.items[2 * i + 1];
            model.visit_k_cache[i] = model.visit_k_buf[i].data;
            model.visit_v_cache[i] = model.visit_v_buf[i].data;
        }
        return model;
    }
    fn deinit(self: *Model) void {
        for (self.global_kv_bufs.items) |buf| self.ctx.freeBuffer(buf);
        self.global_kv_bufs.deinit(a);
    }
};

test "Inkling memory: growth uses requested rows and preserves all K/V head bytes and references" {
    var ctx: Context = .{};
    var model = try Model.init(&ctx);
    defer model.deinit();
    ctx.budget = 4096 + 4 * 1280;
    try growth.grow(&model, 5, Shape);
    try std.testing.expectEqual(@as(u32, 5), model.global_ring);
    try std.testing.expectEqual(@as(usize, 4096 + 5120), ctx.peak);
    try std.testing.expectEqual(@as(usize, 5120), ctx.live);
    for (model.global_kv_bufs.items, 0..) |buf, i| {
        for (0..2) |head| for (0..3 * 128) |index| {
            const want: u8 = @truncate((head * 4 * 128 + index) * 37 + i * 53);
            try std.testing.expectEqual(want, buf.data[head * 5 * 128 + index]);
        };
    }
    try std.testing.expectEqual(model.global_kv_bufs.items[0].data.ptr, model.visit_k_cache[0].ptr);
    try std.testing.expectEqual(model.global_kv_bufs.items[3].data.ptr, model.visit_v_cache[1].ptr);
    const calls = ctx.calls;
    try growth.grow(&model, 5, Shape);
    try std.testing.expectEqual(calls, ctx.calls);
    try std.testing.expectError(error.ContextLengthExceeded, growth.grow(&model, 101, Shape));
}

test "Inkling memory: budget, each allocation and submission failure retain the complete old KV" {
    for (0..6) |fault| {
        var ctx: Context = .{};
        var model = try Model.init(&ctx);
        defer model.deinit();
        const old = model.global_kv_bufs.items[0].data.ptr;
        if (fault == 0) ctx.budget = ctx.live + 5119;
        if (fault >= 1 and fault <= 4) ctx.fail_at = ctx.calls + fault;
        if (fault == 5) ctx.fail_commit = true;
        const result = growth.grow(&model, 5, Shape);
        if (fault == 5) try std.testing.expectError(error.SubmitFailed, result) else try std.testing.expectError(error.OutOfDeviceMemory, result);
        try std.testing.expectEqual(@as(u32, 4), model.global_ring);
        try std.testing.expectEqual(@as(usize, 4096), ctx.live);
        try std.testing.expectEqual(old, model.global_kv_bufs.items[0].data.ptr);
        for (model.global_kv_bufs.items, 0..) |buf, i| for (buf.data, 0..) |v, index| {
            try std.testing.expectEqual(@as(u8, @truncate(index * 37 + i * 53)), v);
        };
    }
}
