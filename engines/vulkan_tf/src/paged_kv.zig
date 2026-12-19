//! Sparse virtual K/V buffers backed by ref-counted physical device pages.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");

pub const page_tokens: u32 = 256;
const pages_per_slab = 16;

fn pageCount(pos: u32) usize {
    return @as(usize, pos / page_tokens) + @intFromBool(pos % page_tokens != 0);
}

pub const Layout = struct { stripe_bytes: usize, virtual_pages: usize, virtual_bytes: usize };

fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.InvalidSparseGeometry;
}

pub fn layout(count: usize, stripes: usize, row_bytes: usize, max_context: u32) !Layout {
    if (count == 0 or count > std.math.maxInt(u32) or stripes == 0 or row_bytes == 0 or max_context == 0)
        return error.InvalidSparseGeometry;
    const pages = pageCount(max_context);
    if (pages > std.math.maxInt(u32) / page_tokens) return error.ContextLengthExceeded;
    const stripe_bytes = try mul(row_bytes, page_tokens);
    const binds = try mul(pages, stripes);
    if (binds > std.math.maxInt(u32)) return error.InvalidSparseGeometry;
    const bytes = try mul(binds, stripe_bytes);
    const total_binds = try mul(count, binds);
    _ = try mul(total_binds, @sizeOf(vk.VkSparseMemoryBind));
    const physical_page = try mul(count, try mul(stripes, stripe_bytes));
    _ = try mul(physical_page, pages_per_slab);
    return .{ .stripe_bytes = stripe_bytes, .virtual_pages = pages, .virtual_bytes = bytes };
}

pub const Snapshot = struct {
    owner: *Pool,
    pages: []u32,

    pub fn deinit(self: *Snapshot) void {
        if (self.pages.len == 0) return;
        for (self.pages) |id| self.owner.release(id);
        self.owner.a.free(self.pages);
        self.pages = &.{};
    }
};

pub const Pool = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    buffers: []gpu.Buffer,
    stripes: usize,
    stripe_bytes: usize,
    virtual_pages: usize,
    memory_types: u32,
    slabs: std.ArrayList(gpu.Buffer) = .empty,
    refs: std.ArrayList(u32) = .empty,
    free: std.ArrayList(u32) = .empty,
    active: []u32 = &.{},

    pub fn create(a: std.mem.Allocator, ctx: *gpu.Context, count: usize, stripes: usize, row_bytes: usize, max_context: u32) !*Pool {
        const shape = try layout(count, stripes, row_bytes, max_context);
        const self = try a.create(Pool);
        errdefer a.destroy(self);
        const buffers = try a.alloc(gpu.Buffer, count);
        errdefer a.free(buffers);
        @memset(buffers, .{});
        errdefer for (buffers) |buffer| ctx.freeBuffer(buffer);
        const stripes_bytes = shape.stripe_bytes;
        const virtual_pages = shape.virtual_pages;
        var types: u32 = std.math.maxInt(u32);
        for (buffers) |*buffer| {
            const sparse = try ctx.allocSparseBuffer(shape.virtual_bytes);
            buffer.* = sparse.buffer;
            if (sparse.alignment == 0 or stripes_bytes % sparse.alignment != 0) return error.UnsupportedSparsePageSize;
            types &= sparse.memory_types;
        }
        if (types == 0) return error.UnsupportedSparseMemory;
        self.* = .{
            .a = a,
            .ctx = ctx,
            .buffers = buffers,
            .stripes = stripes,
            .stripe_bytes = stripes_bytes,
            .virtual_pages = virtual_pages,
            .memory_types = types,
        };
        return self;
    }

    pub fn destroy(self: *Pool) void {
        self.ctx.waitIdle() catch {};
        for (self.buffers) |buffer| self.ctx.freeBuffer(buffer);
        for (self.slabs.items) |slab| self.ctx.freeBuffer(slab);
        self.slabs.deinit(self.a);
        self.refs.deinit(self.a);
        self.free.deinit(self.a);
        self.a.free(self.active);
        self.a.free(self.buffers);
        self.a.destroy(self);
    }

    pub fn ring(self: *const Pool) u32 {
        return @intCast(self.virtual_pages * page_tokens);
    }

    fn physicalPageBytes(self: *const Pool) usize {
        return self.buffers.len * self.stripes * self.stripe_bytes;
    }

    fn acquire(self: *Pool) !u32 {
        if (self.free.items.len == 0) {
            if (self.refs.items.len > std.math.maxInt(u32) - pages_per_slab) return error.PagePoolExhausted;
            try self.slabs.ensureUnusedCapacity(self.a, 1);
            try self.refs.ensureUnusedCapacity(self.a, pages_per_slab);
            try self.free.ensureTotalCapacity(self.a, self.refs.items.len + pages_per_slab);
            const slab = try self.ctx.allocSparseBacking(self.physicalPageBytes() * pages_per_slab, self.memory_types);
            self.slabs.appendAssumeCapacity(slab);
            for (0..pages_per_slab) |_| {
                self.free.appendAssumeCapacity(@intCast(self.refs.items.len));
                self.refs.appendAssumeCapacity(0);
            }
        }
        const id = self.free.pop().?;
        self.refs.items[id] = 1;
        return id;
    }

    fn release(self: *Pool, id: u32) void {
        if (id >= self.refs.items.len or self.refs.items[id] == 0) return;
        self.refs.items[id] -= 1;
        if (self.refs.items[id] == 0) self.free.appendAssumeCapacity(id);
    }

    fn slabOffset(self: *const Pool, id: u32, buffer: usize, stripe: usize) usize {
        return (id % pages_per_slab) * self.physicalPageBytes() + (buffer * self.stripes + stripe) * self.stripe_bytes;
    }

    fn virtualOffset(self: *const Pool, page: usize, stripe: usize) usize {
        return (stripe * self.virtual_pages + page) * self.stripe_bytes;
    }

    fn idAt(pages: []const u32, i: usize) ?u32 {
        return if (i < pages.len) pages[i] else null;
    }

    fn bindChanges(self: *Pool, next: []const u32) !void {
        const limit = @max(self.active.len, next.len);
        var changed: usize = 0;
        for (0..limit) |i| {
            if (idAt(next, i) != idAt(self.active, i)) changed += 1;
        }
        if (changed == 0) return;
        const binds_per_buffer = try mul(changed, self.stripes);
        const total_binds = try mul(self.buffers.len, binds_per_buffer);
        const binds = try self.a.alloc(vk.VkSparseMemoryBind, total_binds);
        defer self.a.free(binds);
        const info = try self.a.alloc(vk.VkSparseBufferMemoryBindInfo, self.buffers.len);
        defer self.a.free(info);
        for (self.buffers, info, 0..) |buffer, *entry, b| {
            const range = binds[b * binds_per_buffer ..][0..binds_per_buffer];
            entry.* = .{ .buffer = buffer.handle, .bindCount = @intCast(range.len), .pBinds = range.ptr };
            var j: usize = 0;
            for (0..limit) |i| {
                const id = idAt(next, i);
                if (id == idAt(self.active, i)) continue;
                for (0..self.stripes) |stripe| {
                    range[j] = .{
                        .resourceOffset = self.virtualOffset(i, stripe),
                        .size = self.stripe_bytes,
                        .memory = if (id) |p| self.slabs.items[p / pages_per_slab].memory else vk.VK_NULL_HANDLE,
                        .memoryOffset = if (id) |p| self.slabOffset(p, b, stripe) else 0,
                    };
                    j += 1;
                }
            }
        }
        try self.ctx.bindSparseBuffers(info);
    }

    fn updateActive(self: *Pool, next: []u32) !void {
        try self.bindChanges(next);
        for (self.active, 0..) |id, i| {
            if (idAt(next, i) != id) self.release(id);
        }
        self.a.free(self.active);
        self.active = next;
    }

    /// Makes writes private, copying only committed rows of a shared partial page.
    pub fn prepareWrite(self: *Pool, pos: u32, end: u32) !void {
        if (end <= pos) return;
        const first = pos / page_tokens;
        const count = pageCount(end);
        if (count > self.virtual_pages) return error.ContextLengthExceeded;
        if (first > self.active.len) return error.MissingPrefixPage;
        if (count <= self.active.len) {
            for (self.active[first..count]) |id| {
                if (self.refs.items[id] > 1) break;
            } else return;
        }

        const next = try self.a.alloc(u32, @max(count, self.active.len));
        errdefer self.a.free(next);
        @memcpy(next[0..self.active.len], self.active);
        var prepared = first;
        errdefer for (first..prepared) |i| {
            if (idAt(self.active, i) != next[i]) self.release(next[i]);
        };
        while (prepared < count) : (prepared += 1) {
            const previous = idAt(self.active, prepared);
            if (previous == null or self.refs.items[previous.?] > 1) {
                next[prepared] = try self.acquire();
            }
        }

        const partial_rows = pos % page_tokens;
        if (partial_rows != 0 and idAt(self.active, first) != next[first]) {
            if (first >= self.active.len) return error.MissingPrefixPage;
            const id = next[first];
            const slab = self.slabs.items[id / pages_per_slab];
            const bytes = partial_rows * (self.stripe_bytes / page_tokens);
            var stack_ops: [64]gpu.Buffer = undefined;
            const op_cnt = 1 + self.buffers.len;
            const heap_ops = if (op_cnt > stack_ops.len) try self.a.alloc(gpu.Buffer, op_cnt) else null;
            defer if (heap_ops) |h| self.a.free(h);
            const ops = if (heap_ops) |h| h else stack_ops[0..op_cnt];
            ops[0] = slab;
            @memcpy(ops[1..], self.buffers);
            try self.ctx.reserveTransfer(ops);
            const cb = self.ctx.beginCommandBuffer();
            cb.memoryBarrier();
            for (self.buffers, 0..) |buffer, b| {
                for (0..self.stripes) |stripe| {
                    cb.copyBuffer(slab, self.slabOffset(id, b, stripe), buffer, self.virtualOffset(first, stripe), bytes);
                }
            }
            cb.commit() catch |err| {
                if (self.ctx.uncertain_submission) self.ctx.transferSubmitted(ops);
                return err;
            };
            self.ctx.transferSubmitted(ops);
        }
        try self.updateActive(next);
    }

    pub fn snapshot(self: *Pool, pos: u32) !Snapshot {
        const count = pageCount(pos);
        if (count > self.active.len) return error.MissingPrefixPage;
        var retained: usize = 0;
        errdefer for (self.active[0..retained]) |id| self.release(id);
        for (self.active[0..count]) |id| {
            if (id >= self.refs.items.len or self.refs.items[id] == 0) return error.InvalidSnapshotPage;
            self.refs.items[id] = std.math.add(u32, self.refs.items[id], 1) catch return error.RefCountOverflow;
            retained += 1;
        }
        const pages = try self.a.dupe(u32, self.active[0..count]);
        return .{ .owner = self, .pages = pages };
    }

    pub fn restore(self: *Pool, saved: *const Snapshot) !void {
        if (self != saved.owner) return error.InvalidPrefixPool;
        if (saved.pages.len > self.virtual_pages) return error.ContextLengthExceeded;
        for (saved.pages) |id| {
            if (id >= self.refs.items.len or self.refs.items[id] == 0) return error.InvalidSnapshotPage;
        }
        const next = try self.a.dupe(u32, saved.pages);
        errdefer self.a.free(next);
        var retained: usize = 0;
        errdefer for (next[0..retained], 0..) |id, i| {
            if (idAt(self.active, i) != id) self.release(id);
        };
        for (next, 0..) |id, i| {
            if (idAt(self.active, i) != id) {
                self.refs.items[id] = std.math.add(u32, self.refs.items[id], 1) catch return error.RefCountOverflow;
            }
            retained += 1;
        }
        try self.updateActive(next);
    }
};

test "KV pages cover complete and partial token ranges" {
    try std.testing.expectEqual(@as(usize, 0), pageCount(0));
    try std.testing.expectEqual(@as(usize, 1), pageCount(256));
    try std.testing.expectEqual(@as(usize, 2), pageCount(257));
    try std.testing.expectEqual(@as(usize, 4096), pageCount(1048576));
}

test "paged_kv: layout refuses overflowing VkSparseMemoryBind total counts" {
    try std.testing.expectError(
        error.InvalidSparseGeometry,
        layout(std.math.maxInt(u32), 256, 1, std.math.maxInt(u32) - 255),
    );
    try std.testing.expectError(
        error.InvalidSparseGeometry,
        layout(std.math.maxInt(u32), 16, 1, std.math.maxInt(u32) - 255),
    );
}

test "paged_kv: snapshot double-deinit and release underflow/OOB do not panic or corrupt free list" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    var pool = Pool{
        .a = a,
        .ctx = &ctx,
        .buffers = &.{},
        .stripes = 1,
        .stripe_bytes = 256,
        .virtual_pages = 4,
        .memory_types = 1,
    };
    defer {
        pool.refs.deinit(a);
        pool.free.deinit(a);
        a.free(pool.active);
    }
    try pool.refs.appendSlice(a, &.{ 1, 1 });
    try pool.free.ensureTotalCapacity(a, 2);
    pool.active = try a.dupe(u32, &.{ 0, 1 });

    var snap = try pool.snapshot(512);
    try std.testing.expectEqual(@as(u32, 2), pool.refs.items[0]);
    try std.testing.expectEqual(@as(u32, 2), pool.refs.items[1]);
    snap.deinit();
    snap.deinit();
    try std.testing.expectEqual(@as(u32, 1), pool.refs.items[0]);
    try std.testing.expectEqual(@as(u32, 1), pool.refs.items[1]);
    try std.testing.expectEqual(@as(usize, 0), pool.free.items.len);

    pool.release(0);
    pool.release(0);
    pool.release(99);
    try std.testing.expectEqual(@as(u32, 0), pool.refs.items[0]);
    try std.testing.expectEqual(@as(usize, 1), pool.free.items.len);
}

test "paged_kv: snapshot and restore reject refcount overflow and invalid or oversized snapshots" {
    const a = std.testing.allocator;
    var ctx: gpu.Context = undefined;
    var pool = Pool{
        .a = a,
        .ctx = &ctx,
        .buffers = &.{},
        .stripes = 1,
        .stripe_bytes = 256,
        .virtual_pages = 2,
        .memory_types = 1,
    };
    defer {
        pool.refs.deinit(a);
        pool.free.deinit(a);
        a.free(pool.active);
    }
    try pool.refs.appendSlice(a, &.{ 1, std.math.maxInt(u32), 0 });
    try pool.free.ensureTotalCapacity(a, 3);
    pool.active = try a.dupe(u32, &.{ 0, 1 });

    try std.testing.expectError(error.RefCountOverflow, pool.snapshot(512));
    try std.testing.expectEqual(@as(u32, 1), pool.refs.items[0]);
    try std.testing.expectEqual(std.math.maxInt(u32), pool.refs.items[1]);

    var too_long_pages = [_]u32{ 0, 1, 0 };
    const too_long = Snapshot{ .owner = &pool, .pages = &too_long_pages };
    try std.testing.expectError(error.ContextLengthExceeded, pool.restore(&too_long));

    var dead_pages = [_]u32{ 2, 1 };
    const dead_snap = Snapshot{ .owner = &pool, .pages = &dead_pages };
    try std.testing.expectError(error.InvalidSnapshotPage, pool.restore(&dead_snap));

    var oob_pages = [_]u32{ 9, 1 };
    const oob_snap = Snapshot{ .owner = &pool, .pages = &oob_pages };
    try std.testing.expectError(error.InvalidSnapshotPage, pool.restore(&oob_snap));

    var overflow_pages = [_]u32{ 1, 0 };
    const overflow_snap = Snapshot{ .owner = &pool, .pages = &overflow_pages };
    try std.testing.expectError(error.RefCountOverflow, pool.restore(&overflow_snap));
    try std.testing.expectEqual(@as(u32, 1), pool.refs.items[0]);
    try std.testing.expectEqual(std.math.maxInt(u32), pool.refs.items[1]);
}

test "Vulkan sparse pages preserve a parent and its branches" {
    const os = @import("os.zig");
    if (os.getEnv("VULKAN_TF_TEST_PAGED_KV") == null) return error.SkipZigTest;
    const a = std.testing.allocator;
    var ctx = try gpu.Context.init(a, null);
    defer ctx.deinit();
    const pool = try Pool.create(a, &ctx, 2, 2, 256, 1024);
    defer pool.destroy();
    try pool.prepareWrite(0, 300);
    const first = pool.active[0];
    const tail = pool.active[1];
    const buffer = pool.buffers[1];
    const first_offset = pool.virtualOffset(0, 1);
    const tail_offset = pool.virtualOffset(1, 1);
    const value: [256]u8 = @splat(0x1a);
    const divergent: [256]u8 = @splat(0x2b);
    var read: [256]u8 = undefined;
    try ctx.upload(buffer, first_offset, &value);
    try ctx.upload(buffer, tail_offset, &value);
    var parent = try pool.snapshot(300);
    defer parent.deinit();

    try pool.prepareWrite(300, 340);
    try std.testing.expectEqual(first, pool.active[0]);
    try std.testing.expect(tail != pool.active[1]);
    try ctx.download(buffer, tail_offset, &read);
    try std.testing.expectEqualSlices(u8, &value, &read);
    const tail_append = tail_offset + (300 - page_tokens) * 256;
    try ctx.upload(buffer, tail_append, &divergent);
    var child = try pool.snapshot(340);
    defer child.deinit();

    try pool.restore(&parent);
    try std.testing.expectEqualSlices(u32, parent.pages, pool.active);
    try pool.prepareWrite(256, 300);
    try ctx.upload(buffer, tail_offset, &divergent);
    try pool.restore(&child);
    try std.testing.expectEqualSlices(u32, child.pages, pool.active);
    try ctx.download(buffer, tail_append, &read);
    try std.testing.expectEqualSlices(u8, &divergent, &read);
    try ctx.download(buffer, tail_offset, &read);
    try std.testing.expectEqualSlices(u8, &value, &read);
    try ctx.download(buffer, first_offset, &read);
    try std.testing.expectEqualSlices(u8, &value, &read);
}
