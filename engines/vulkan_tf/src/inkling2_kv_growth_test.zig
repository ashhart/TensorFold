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
    commit_err: ?anyerror = null,
    wait_err: ?anyerror = null,
    required: u64 = 0,
    uncertain_submission: bool = false,
    /// As gpu_dma_lifetime: a recorded operand's free waits for a confirmed wait.
    held: [32]struct { buf: Buffer, release: bool } = undefined,
    held_len: usize = 0,
    reserved: usize = 0,
    pub fn reserveTransfer(self: *Context, buffers: []const Buffer) !void {
        if (self.held_len + buffers.len > self.held.len) return error.AllocFailed;
        self.reserved = buffers.len;
    }
    pub fn transferSubmitted(self: *Context, buffers: []const Buffer) void {
        std.debug.assert(buffers.len <= self.reserved);
        for (buffers) |b| {
            self.held[self.held_len] = .{ .buf = b, .release = false };
            self.held_len += 1;
        }
    }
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
        for (self.held[0..self.held_len]) |*h| if (h.buf.data.ptr == buf.data.ptr) {
            h.release = true;
            return;
        };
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
            if (self.ctx.commit_err) |err| return err;
        }
    };
    pub fn beginCommandBuffer(self: *Context) Command {
        return .{ .ctx = self };
    }
    pub fn waitIdle(self: *Context) !void {
        if (self.wait_err) |err| return err;
        const held = self.held[0..self.held_len];
        self.held_len = 0;
        for (held) |h| if (h.release) self.freeBuffer(h.buf);
    }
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

test "Inkling memory: growth from 32 rows takes slack, keeps every head row, and the next tokens grow nothing" {
    var ctx: Context = .{};
    var model = try Model.init(&ctx);
    defer model.deinit();
    try growth.grow(&model, 40, Shape);
    try std.testing.expectEqual(@as(u32, 100), model.global_ring); // 1024-row step, capped at max_context
    for (model.global_kv_bufs.items, 0..) |buf, i| {
        for (0..2) |head| for (0..3 * 128) |index| {
            const want: u8 = @truncate((head * 4 * 128 + index) * 37 + i * 53);
            try std.testing.expectEqual(want, buf.data[head * 100 * 128 + index]);
        };
    }
    const calls = ctx.calls;
    for (41..101) |need| try growth.grow(&model, @intCast(need), Shape);
    try std.testing.expectEqual(calls, ctx.calls);
}

test "Inkling memory: slack that does not fit falls back to the exact rows" {
    var ctx: Context = .{};
    var model = try Model.init(&ctx);
    defer model.deinit();
    ctx.budget = ctx.live + 4 * 40 * 256; // room for 40 rows, not 100
    try growth.grow(&model, 40, Shape);
    try std.testing.expectEqual(@as(u32, 40), model.global_ring);
    try std.testing.expectEqual(@as(usize, 4 * 40 * 256), ctx.live);
}

test "Inkling memory: slack never moves the ring across the kernels' 16- and 32-row branches, and is amortized" {
    for ([_]u32{ 1, 15, 16, 31, 32, 33, 1000, 32768, 40000 }) |need| for ([_]u32{ 4, 16, 31, 32, 32768 }) |ring| {
        for ([_]u32{ need, need + 7, 65536, 1 << 20 }) |max| {
            if (need <= ring or need > max) continue;
            const r = growth.ringFor(need, ring, max);
            try std.testing.expect(r >= need and r <= max);
            try std.testing.expectEqual(need >= 16, r >= 16);
            try std.testing.expectEqual(need >= 32, r >= 32);
        }
    };
    var ring: u32 = 32768;
    var regrows: usize = 0;
    for (32769..262145) |pos| if (pos > ring) {
        ring = growth.ringFor(@intCast(pos), ring, 262144);
        regrows += 1;
    };
    try std.testing.expect(regrows <= 10); // was one regrow (and a whole-history copy) per token
}

test "Inkling memory: submit or wait failure during slack growth propagates without an exact-size retry" {
    const faults = [_]struct { commit: ?anyerror = null, wait: ?anyerror = null }{
        .{ .commit = error.SubmitFailed },      .{ .wait = error.GpuTimeout },
        .{ .commit = error.OutOfDeviceMemory }, .{ .wait = error.OutOfDeviceMemory },
    };
    for (faults) |fault| {
        var ctx: Context = .{ .commit_err = fault.commit, .wait_err = fault.wait };
        var model = try Model.init(&ctx);
        defer model.deinit();
        const calls = ctx.calls;
        try std.testing.expectError(fault.commit orelse fault.wait.?, growth.grow(&model, 40, Shape));
        try std.testing.expectEqual(calls + 4, ctx.calls); // the slack buffers only: no second allocation pass
        try std.testing.expectEqual(@as(u64, 4 * 100 * 256), ctx.required);
        try std.testing.expectEqual(@as(u32, 4), model.global_ring);
        // A copy a failed wait did not confirm may still write the new buffers: they wait for a confirmed wait.
        try std.testing.expectEqual(@as(usize, if (fault.wait != null) 4096 + 4 * 25600 else 4096), ctx.live);
        ctx.wait_err = null;
        try ctx.waitIdle();
        try std.testing.expectEqual(@as(usize, 4096), ctx.live);
        for (model.global_kv_bufs.items, 0..) |buf, i| for (buf.data, 0..) |v, index| {
            try std.testing.expectEqual(@as(u8, @truncate(index * 37 + i * 53)), v);
        };
    }
}

test "Inkling memory: a submit that may have run keeps the new KV buffers until a confirmed wait, then frees them" {
    var ctx: Context = .{ .commit_err = error.SubmitFailed, .uncertain_submission = true };
    var model = try Model.init(&ctx);
    defer model.deinit();
    try std.testing.expectError(error.SubmitFailed, growth.grow(&model, 5, Shape));
    try std.testing.expectEqual(@as(usize, 4096 + 4 * 1280), ctx.live);
    try std.testing.expectEqual(@as(usize, 8), ctx.held_len); // four new buffers and the four old ones they copy from
    ctx.uncertain_submission = false;
    try ctx.waitIdle();
    try std.testing.expectEqual(@as(usize, 4096), ctx.live);
    try std.testing.expectEqual(@as(u32, 4), model.global_ring);
    ctx.commit_err = null;
    try growth.grow(&model, 5, Shape);
    try std.testing.expectEqual(@as(usize, 5120), ctx.live);
    try std.testing.expectEqual(@as(usize, 0), ctx.held_len);
}

test "Inkling memory: a slack allocation failure still falls back to the exact rows" {
    var ctx: Context = .{};
    var model = try Model.init(&ctx);
    defer model.deinit();
    ctx.fail_at = ctx.calls + 2;
    const calls = ctx.calls;
    try growth.grow(&model, 40, Shape);
    try std.testing.expectEqual(calls + 2 + 4, ctx.calls);
    try std.testing.expectEqual(@as(u32, 40), model.global_ring);
    try std.testing.expectEqual(@as(usize, 4 * 40 * 256), ctx.live);
    for (model.global_kv_bufs.items, 0..) |buf, i| {
        for (0..2) |head| for (0..3 * 128) |index| {
            const want: u8 = @truncate((head * 4 * 128 + index) * 37 + i * 53);
            try std.testing.expectEqual(want, buf.data[head * 40 * 128 + index]);
        };
    }
}

test "Inkling memory: only host and device memory refusals are eligible for the exact-size retry" {
    for ([_]anyerror{ error.OutOfMemory, error.OutOfDeviceMemory }) |err| {
        try std.testing.expect(growth.memoryRefusal(err));
    }
    for ([_]anyerror{ error.SubmitFailed, error.GpuTimeout, error.AllocFailed, error.Unsupported }) |err| {
        try std.testing.expect(!growth.memoryRefusal(err));
    }
}
