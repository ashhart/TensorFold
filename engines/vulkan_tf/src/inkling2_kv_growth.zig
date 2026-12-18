//! Atomic KV growth to at least the requested capacity, retaining every committed head row.
const std = @import("std");

/// Grows to hold `need_pos` rows with `ringFor` slack; only a memory refusal before queue work retries exact size.
pub fn grow(self: anytype, need_pos: u32, comptime C: type) !void {
    if (need_pos > self.max_context) return error.ContextLengthExceeded;
    if (need_pos <= self.global_ring) return;
    var new_ring = ringFor(need_pos, self.global_ring, self.max_context);
    var new_bufs = reserve(self, need_pos, new_ring, C) catch |err| exact: {
        if (new_ring == need_pos or !memoryRefusal(err)) return err;
        new_ring = need_pos;
        break :exact try reserve(self, need_pos, new_ring, C);
    };
    errdefer {
        for (new_bufs.items) |b| self.ctx.freeBuffer(b);
        new_bufs.deinit(self.a);
    }
    try move(self, new_bufs, new_ring, C);
}

/// Exact-size retry only for a budget refusal or a failed host or device allocation; submit and wait errors propagate.
pub fn memoryRefusal(err: anyerror) bool {
    return switch (err) {
        error.OutOfMemory, error.OutOfDeviceMemory => true,
        else => false,
    };
}

/// From 32 rows: a quarter over the old ring (at least `need_pos`) in 1024-row steps, capped at `max_context`.
pub fn ringFor(need_pos: u32, ring: u32, max_context: u32) u32 {
    if (need_pos < 32) return need_pos; // kernels branch on ring >= 16 and >= 32; keys below need_pos read the same
    const grown: u64 = @max(@as(u64, need_pos), @as(u64, ring) + ring / 4);
    const stepped = (grown + 1023) / 1024 * 1024;
    return @intCast(@max(@as(u64, need_pos), @min(stepped, @as(u64, max_context))));
}

const Visits = struct { idx: [8]usize = undefined, n: usize = 0 };

fn globalVisits(comptime C: type) Visits {
    var g: Visits = .{};
    for (0..C.NUM_VISITS) |vi| {
        if (C.visitSchedule(vi).is_global) {
            g.idx[g.n] = vi;
            g.n += 1;
        }
    }
    return g;
}

/// Checks the budget and allocates the new K/V buffers; no queue work, and a failure frees what it allocated.
fn reserve(self: anytype, need_pos: u32, new_ring: u32, comptime C: type) !@TypeOf(self.global_kv_bufs) {
    const n_g = globalVisits(C).n;
    const new_bytes: usize = align256(@as(usize, C.NUM_KV_HEADS) * @as(usize, new_ring) * @as(usize, C.HEAD_DIM) * 2);
    var new_bufs: @TypeOf(self.global_kv_bufs) = .empty;
    errdefer {
        for (new_bufs.items) |b| self.ctx.freeBuffer(b);
        new_bufs.deinit(self.a);
    }
    try self.ctx.requireDeviceMemory(.growth, need_pos, @as(u64, new_bytes) * n_g * 2);
    try new_bufs.ensureTotalCapacity(self.a, n_g * 2);
    for (0..n_g * 2) |_| new_bufs.appendAssumeCapacity(try self.ctx.allocDeviceBuffer(new_bytes));
    return new_bufs;
}

/// Copies committed rows into `new_bufs`, waits, then swaps them in; on error a copy that may run keeps its operands.
fn move(self: anytype, new_bufs: @TypeOf(self.global_kv_bufs), new_ring: u32, comptime C: type) !void {
    const g = globalVisits(C);
    const g_vis = g.idx;
    const n_g = g.n;
    if (self.pos > 0) {
        const old_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, C.HEAD_DIM) * 2;
        const new_head_stride: u64 = @as(u64, new_ring) * @as(u64, C.HEAD_DIM) * 2;
        const copy_len: u64 = @as(u64, self.pos) * @as(u64, C.HEAD_DIM) * 2;
        var operands: [32]@TypeOf(new_bufs.items[0]) = undefined;
        for (0..n_g) |gi| {
            operands[gi * 4 ..][0..4].* = .{ new_bufs.items[gi * 2], new_bufs.items[gi * 2 + 1], self.visit_k_buf[g_vis[gi]], self.visit_v_buf[g_vis[gi]] };
        }
        try self.ctx.reserveTransfer(operands[0 .. n_g * 4]);
        const cb = self.ctx.beginCommandBuffer();
        for (0..n_g) |gi| {
            const vi = g_vis[gi];
            const dst_k = new_bufs.items[gi * 2 + 0];
            const dst_v = new_bufs.items[gi * 2 + 1];
            const src_k = self.visit_k_buf[vi];
            const src_v = self.visit_v_buf[vi];
            for (0..C.NUM_KV_HEADS) |kvh| {
                const old_off = @as(u64, kvh) * old_head_stride;
                const new_off = @as(u64, kvh) * new_head_stride;
                cb.copyBuffer(dst_k, new_off, src_k, old_off, copy_len);
                cb.copyBuffer(dst_v, new_off, src_v, old_off, copy_len);
            }
        }
        cb.commit() catch |err| {
            if (self.ctx.uncertain_submission) self.ctx.transferSubmitted(operands[0 .. n_g * 4]);
            return err;
        };
        self.ctx.transferSubmitted(operands[0 .. n_g * 4]);
        try self.ctx.waitIdle();
    }

    for (self.global_kv_bufs.items) |b| self.ctx.freeBuffer(b);
    self.global_kv_bufs.deinit(self.a);
    self.global_kv_bufs = new_bufs;

    for (0..n_g) |gi| {
        const vi = g_vis[gi];
        const kb = self.global_kv_bufs.items[gi * 2 + 0];
        const vb = self.global_kv_bufs.items[gi * 2 + 1];
        self.visit_k_buf[vi] = kb;
        self.visit_k_off[vi] = 0;
        self.visit_v_buf[vi] = vb;
        self.visit_v_off[vi] = 0;
        self.visit_k_cache[vi] = kb.view(0);
        self.visit_v_cache[vi] = vb.view(0);
    }
    self.global_ring = new_ring;
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}
