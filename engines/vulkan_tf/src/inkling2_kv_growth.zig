//! Atomic KV growth to the requested capacity, retaining every committed head row.
const std = @import("std");

pub fn grow(self: anytype, need_pos: u32, comptime C: type) !void {
    if (need_pos > self.max_context) return error.ContextLengthExceeded;
    if (need_pos <= self.global_ring) return;
    const new_ring = need_pos;
    const new_bytes: usize = align256(@as(usize, C.NUM_KV_HEADS) * @as(usize, new_ring) * @as(usize, C.HEAD_DIM) * 2);
    var new_bufs: @TypeOf(self.global_kv_bufs) = .empty;
    errdefer {
        for (new_bufs.items) |b| self.ctx.freeBuffer(b);
        new_bufs.deinit(self.a);
    }

    var g_vis: [8]usize = undefined;
    var n_g: usize = 0;
    for (0..C.NUM_VISITS) |vi| {
        if (C.visitSchedule(vi).is_global) {
            g_vis[n_g] = vi;
            n_g += 1;
        }
    }
    try self.ctx.requireDeviceMemory(.growth, need_pos, @as(u64, new_bytes) * n_g * 2);
    try new_bufs.ensureTotalCapacity(self.a, n_g * 2);
    for (0..n_g * 2) |_| {
        const nb = try self.ctx.allocDeviceBuffer(new_bytes);
        new_bufs.appendAssumeCapacity(nb);
    }

    if (self.pos > 0) {
        const old_head_stride: u64 = @as(u64, self.global_ring) * @as(u64, C.HEAD_DIM) * 2;
        const new_head_stride: u64 = @as(u64, new_ring) * @as(u64, C.HEAD_DIM) * 2;
        const copy_len: u64 = @as(u64, self.pos) * @as(u64, C.HEAD_DIM) * 2;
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
        try cb.commit();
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
