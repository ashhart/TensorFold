//! Metal 4 NAX + Metal 3.2 fallback EXL3 dispatch, 1 GiB slab repack, and mmap page eviction for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const proj = cb.exl3_projection;
const nax_mod = cb.exl3_nax;
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const exl3_w = @import("exl3_weights.zig");
const gpu_plan = @import("gpu_plan.zig");

const Ref = store.Ref;
const Linear = exl3_w.Linear;
const Exl3Mat = exl3_w.Exl3Mat;

/// 96 MiB shared EXL3 scratch gives clean 128-row-aligned prefill chunks (GU=512, QKVG=1024, O=2048).
pub const scratch_bytes: usize = 96 << 20;
pub const slab_cap: usize = 1 << 30;

pub const StreamItem = struct {
    src_off: usize,
    dst_off: usize,
    k: usize,
    n: usize,
    halves: u16,
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

pub const GroupItem = struct {
    lin: Linear,
    y: Ref,
    n: u32,
    y_stride: u32,
};

pub const Gpu = struct {
    a: std.mem.Allocator,
    pipes: proj.Pipelines,
    nax: ?nax_mod.Pipelines,
    scratch: mtl.Buffer,
    slabs: std.ArrayList(mtl.Buffer) = .empty,
    repacked_bytes: usize = 0,
    all_repacked: bool = false,

    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Gpu {
        var pipes = try proj.Pipelines.load(device);
        errdefer pipes.deinit();
        pipes.gpu_cores = gpu_plan.exl3Cores(device.gpuCores(), device.tensorUnits());
        var nax: ?nax_mod.Pipelines = if (device.tensorUnits()) nax_mod.Pipelines.load(device) catch null else null;
        errdefer if (nax) |*p| p.deinit();
        const scratch = try device.buffer(scratch_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        return .{
            .a = a,
            .pipes = pipes,
            .nax = nax,
            .scratch = scratch,
        };
    }

    pub fn deinit(g: *Gpu) void {
        for (g.slabs.items) |b| b.deinit();
        g.slabs.deinit(g.a);
        g.scratch.deinit();
        if (g.nax) |*p| p.deinit();
        g.pipes.deinit();
    }

    pub fn appendBuffers(g: *const Gpu, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
        try out.appendSlice(a, &.{ g.pipes.lut, g.scratch });
        try out.appendSlice(a, g.slabs.items);
    }

    /// Initializes EXL3 GPU pipelines and repacks every NAX-eligible matrix in `model`.
    pub fn initForModel(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mats: []*Exl3Mat) !Gpu {
        var g = try init(a, device);
        errdefer g.deinit();
        try g.repackMatrices(device, queue, mats);
        return g;
    }

    /// Builds the EXL3 matrix descriptor for stream-repacking integer and half-bit (2.5/3.5 bpw) widths.
    pub fn streamRepackMatrix(src_buf: mtl.Buffer, it: StreamItem) proj.Matrix {
        const dummy = proj.View{ .buffer = src_buf, .offset = 0 };
        return .{
            .trellis = .{ .buffer = src_buf, .offset = it.src_off },
            .suh = dummy,
            .svh = dummy,
            .k = it.k,
            .n = it.n,
            .width = .{ .halves = it.halves },
            .codebook = .mul1,
            .suh_format = .f16,
            .svh_format = .f16,
        };
    }

    /// Stream-repacks one <=1 GiB batch of raw EXL3 trellis tensors directly into a new private NAX slab.
    pub fn repackStreamBatch(
        g: *Gpu,
        device: mtl.Device,
        queue: mtl.Queue,
        src_buf: mtl.Buffer,
        slab_bytes: usize,
        items: []const StreamItem,
    ) !mtl.Buffer {
        const np = if (g.nax) |*p| p else return error.MetalRepackFailed;
        const slab = try device.buffer(slab_bytes, mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
        errdefer slab.deinit();

        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cmd = queue.commandBufferUnretained();
        const enc = cmd.compute(.concurrent);
        for (items) |it| {
            try np.encodeRepack(enc, streamRepackMatrix(src_buf, it), slab, it.dst_off);
        }
        enc.end();
        cmd.commit();
        cmd.wait();
        if (cmd.failure() != null) return error.MetalRepackFailed;

        try g.slabs.append(g.a, slab);
        g.repacked_bytes += slab_bytes;
        return slab;
    }

    /// Repacks remaining NAX-eligible EXL3 matrices into 1 GiB private slabs and evicts raw mmap trellis pages.
    pub fn repackMatrices(g: *Gpu, device: mtl.Device, queue: mtl.Queue, mats: []*Exl3Mat) !void {
        const np = if (g.nax) |*p| p else return;
        const Item = struct { em: *Exl3Mat, kind: nax_mod.FastKind, bytes: usize };
        var items: std.ArrayList(Item) = .empty;
        defer items.deinit(g.a);

        var already: usize = 0;
        for (mats) |em| {
            if (em.nax != null) {
                already += 1;
                continue;
            }
            const m = em.mat;
            if (m.k % 128 != 0 or m.n % 32 != 0) continue;
            const kind = nax_mod.FastKind.from(m.codebook, m.width.halves) orelse continue;
            const bytes = (m.k / 16) * (m.n / 16) * @as(usize, m.width.halves) * 16;
            try items.append(g.a, .{ .em = em, .kind = kind, .bytes = bytes });
        }

        if (items.items.len > 0) {
            var idx: usize = 0;
            while (idx < items.items.len) {
                var end = idx;
                var total: usize = 0;
                while (end < items.items.len) : (end += 1) {
                    const off = std.mem.alignForward(usize, total, 256);
                    if (end > idx and off + items.items[end].bytes > slab_cap) break;
                    total = off + items.items[end].bytes;
                }
                const buf = try device.buffer(total, mtl.ResourceOptions.private | mtl.ResourceOptions.untracked);
                errdefer buf.deinit();
                try g.slabs.append(g.a, buf);
                g.repacked_bytes += total;
                var cursor: usize = 0;
                for (items.items[idx..end]) |it| {
                    const off = std.mem.alignForward(usize, cursor, 256);
                    it.em.nax = .{ .kind = it.kind, .buf = buf, .offset = off };
                    cursor = off + it.bytes;
                }
                idx = end;
            }

            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cmd = queue.commandBuffer();
            const enc = cmd.compute(.concurrent);
            for (items.items) |it| {
                const nr = it.em.nax.?;
                try np.encodeRepack(enc, it.em.mat, nr.buf, nr.offset);
            }
            enc.end();
            cmd.commit();
            cmd.wait();
            if (cmd.failure() != null) return error.MetalRepackFailed;

            // Drop clean mmap pages and rebind `mat.trellis` to the live NAX slab so released buffers never dangle.
            for (items.items) |it| {
                if (it.em.trellis_is_mmap) if (it.em.trellis_host) |host| store.evictMmapPages(host);
                const nr = it.em.nax.?;
                it.em.mat.trellis = .{ .buffer = nr.buf, .offset = nr.offset };
                it.em.trellis_host = null;
                it.em.trellis_is_mmap = false;
            }
        }

        const total_repacked = already + items.items.len;
        g.all_repacked = (total_repacked == mats.len);
        if (total_repacked > 0) {
            std.log.info("muse_glimmer: repacked {d}/{d} EXL3 matrices into {d} NAX slabs ({d:.2} GiB)", .{
                total_repacked,
                mats.len,
                g.slabs.items.len,
                @as(f64, @floatFromInt(g.repacked_bytes)) / (1 << 30),
            });
        }
    }

    /// Encodes one BF16 or EXL3 linear projection (Metal 4 NAX primary, Metal 3.2 `exl3_projection` fallback).
    pub fn encodeLinear(
        g: *const Gpu,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        lin: Linear,
        y: Ref,
        f32_out: bool,
        a: kernels.DenseArgs,
    ) void {
        g.encodeLinearRows(k, e, x, lin, y, f32_out, a, a.rows);
    }

    /// `encodeLinear` with EXL3 launches of at most `cap` rows (`exl3_rows.piece`).
    pub fn encodeLinearRows(g: *const Gpu, k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, lin: Linear, y: Ref, f32_out: bool, a: kernels.DenseArgs, cap: u32) void {
        switch (lin) {
            .bf16 => |w| k.dense(e, x, w, y, f32_out, a),
            .exl3 => |em| g.encodeExl3Rows(e, em, x, y, f32_out, a, cap),
        }
    }

    pub fn encodeExl3(
        g: *const Gpu,
        e: mtl.ComputeEncoder,
        em: Exl3Mat,
        x: Ref,
        y: Ref,
        f32_out: bool,
        a: kernels.DenseArgs,
    ) void {
        g.encodeExl3Rows(e, em, x, y, f32_out, a, a.rows);
    }

    /// `encodeExl3` launching at most `cap` rows at once; a 64-row cap keeps every NAX row in the SK=8 order.
    pub fn encodeExl3Rows(g: *const Gpu, e: mtl.ComputeEncoder, em: Exl3Mat, x: Ref, y: Ref, f32_out: bool, a: kernels.DenseArgs, cap: u32) void {
        const m = em.mat;
        const per_row: usize = m.k * 2 + m.n * 4 + 32;
        const raw_r: u32 = @intCast(@max(@as(usize, 1), g.scratch.length() / per_row));
        const base_r: u32 = if (raw_r >= 128) (raw_r & ~@as(u32, 127)) else raw_r;
        // Only NAX launches change K order with width; the non-NAX kernels give a row the same bits at any count.
        const max_r: u32 = if (g.nax != null and em.nax != null) @min(@max(cap, 1), base_r) else base_r;
        const y_elem: usize = if (f32_out) 4 else 2;
        var done: u32 = 0;
        while (done < a.rows) {
            const take = @min(a.rows - done, max_r);
            const xv = proj.View{ .buffer = x.buf, .offset = x.off + @as(usize, done) * a.x_stride * 2 };
            const yv = proj.View{ .buffer = y.buf, .offset = y.off + @as(usize, done) * a.y_stride * y_elem };
            const sv = proj.View{ .buffer = g.scratch, .offset = 0 };
            const r = proj.Rows{
                .count = take,
                .x_stride = a.x_stride,
                .y_stride = a.y_stride,
                .output = if (f32_out) .f32 else .bf16,
            };
            if (g.nax) |*np| if (em.nax) |nr| {
                const rot_bytes = proj.rotatedBytes(m.k, take) catch unreachable;
                const rv = proj.View{ .buffer = g.scratch, .offset = 0 };
                const sums_v = proj.View{ .buffer = g.scratch, .offset = rot_bytes };
                nax_mod.encodeRotateIn(&g.pipes, e, m, xv, rv, r) catch unreachable;
                sync(e);
                np.encodeMatmulPrefill(e, m, nr.kind, nr.buf, nr.offset, rv, sums_v, take, .seq_128x64) catch unreachable;
                sync(e);
                nax_mod.encodeRotateOut(&g.pipes, e, m, sums_v, yv, r) catch unreachable;
                if (done + take < a.rows) sync(e);
                done += take;
                continue;
            };
            proj.encode(&g.pipes, e, m, xv, yv, sv, r) catch unreachable;
            if (done + take < a.rows) sync(e);
            done += take;
        }
    }

    /// Dispatches a sibling group (Q/K/V/Gate or Gate+Up) sharing input `x`, batching stages to minimize barriers.
    pub fn encodeGroup(
        g: *const Gpu,
        k: *const kernels.Kernels,
        e: mtl.ComputeEncoder,
        x: Ref,
        items: []const GroupItem,
        rows: u32,
        k_dim: u32,
        x_stride: u32,
        shared_suh: bool,
    ) void {
        g.encodeGroupRows(k, e, x, items, rows, k_dim, x_stride, shared_suh, rows);
    }

    /// `encodeGroup` with EXL3 launches of at most `cap` rows (`exl3_rows.piece`).
    pub fn encodeGroupRows(g: *const Gpu, k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, items: []const GroupItem, rows: u32, k_dim: u32, x_stride: u32, shared_suh: bool, cap: u32) void {
        if (items.len == 0 or rows == 0) return;

        // Batch all NAX-repacked EXL3 sibling projections concurrently to cut barriers (QKVG: 12->3, GU: 6->3).
        if (g.nax) |*np| {
            var all_nax = (items.len <= 4);
            for (items) |it| switch (it.lin) {
                .exl3 => |em| if (em.nax == null) {
                    all_nax = false;
                    break;
                },
                .bf16 => {
                    all_nax = false;
                    break;
                },
            };
            if (all_nax) {
                g.encodeGroupNax(np, e, x, items, rows, k_dim, x_stride, shared_suh, cap);
                return;
            }
        }

        // Fallback: dispatch BF16 items concurrently and EXL3 items sequentially over shared scratch.
        var had_exl3 = false;
        for (items) |it| {
            switch (it.lin) {
                .bf16 => |w| k.dense(e, x, w, it.y, false, .{
                    .K = k_dim,
                    .N = it.n,
                    .rows = rows,
                    .x_stride = x_stride,
                    .y_stride = it.y_stride,
                }),
                .exl3 => |em| {
                    if (had_exl3) sync(e);
                    g.encodeExl3Rows(e, em, x, it.y, false, .{
                        .K = k_dim,
                        .N = it.n,
                        .rows = rows,
                        .x_stride = x_stride,
                        .y_stride = it.y_stride,
                    }, cap);
                    had_exl3 = true;
                },
            }
        }
    }

    fn encodeGroupNax(
        g: *const Gpu,
        np: *const nax_mod.Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        items: []const GroupItem,
        rows: u32,
        k_dim: u32,
        x_stride: u32,
        shared_suh: bool,
        cap: u32,
    ) void {
        const rot_count: usize = if (shared_suh) 1 else items.len;
        var sum_n: usize = 0;
        for (items) |it| sum_n += it.lin.exl3.mat.n;
        const per_row: usize = rot_count * (@as(usize, k_dim) * 2 + 16) + sum_n * 4 + items.len * 16;
        const raw_r: u32 = @intCast(@max(@as(usize, 1), g.scratch.length() / per_row));
        const max_r: u32 = @min(@max(cap, 1), if (raw_r >= 128) (raw_r & ~@as(u32, 127)) else raw_r);

        var done: u32 = 0;
        while (done < rows) {
            const take = @min(rows - done, max_r);
            const rot_bytes = std.mem.alignForward(usize, @as(usize, take) * k_dim * 2, 16);
            var cur: usize = 0;
            var rot_views: [4]proj.View = undefined;
            for (0..rot_count) |ri| {
                rot_views[ri] = .{ .buffer = g.scratch, .offset = cur };
                cur += rot_bytes;
            }
            var sum_views: [4]proj.View = undefined;
            for (items, 0..) |it, i| {
                const em = it.lin.exl3;
                const sb = std.mem.alignForward(usize, @as(usize, take) * em.mat.n * 4, 16);
                sum_views[i] = .{ .buffer = g.scratch, .offset = cur };
                cur += sb;
            }
            const xv = proj.View{ .buffer = x.buf, .offset = x.off + @as(usize, done) * x_stride * 2 };

            // Stage 1: 1 shared rotate_in or N concurrent independent rotate_ins.
            if (shared_suh) {
                const r0 = proj.Rows{ .count = take, .x_stride = x_stride, .y_stride = items[0].y_stride, .output = .bf16 };
                nax_mod.encodeRotateIn(&g.pipes, e, items[0].lin.exl3.mat, xv, rot_views[0], r0) catch unreachable;
            } else {
                for (items, 0..) |it, i| {
                    const r = proj.Rows{ .count = take, .x_stride = x_stride, .y_stride = it.y_stride, .output = .bf16 };
                    nax_mod.encodeRotateIn(&g.pipes, e, it.lin.exl3.mat, xv, rot_views[i], r) catch unreachable;
                }
            }
            sync(e);

            // Stage 2: N concurrent NAX matmuls.
            for (items, 0..) |it, i| {
                const em = it.lin.exl3;
                const nr = em.nax.?;
                const rv = rot_views[if (shared_suh) 0 else i];
                np.encodeMatmulPrefill(e, em.mat, nr.kind, nr.buf, nr.offset, rv, sum_views[i], take, .seq_128x64) catch unreachable;
            }
            sync(e);

            // Stage 3: N concurrent rotate_outs into final BF16 outputs.
            for (items, 0..) |it, i| {
                const yv = proj.View{ .buffer = it.y.buf, .offset = it.y.off + @as(usize, done) * it.y_stride * 2 };
                const r = proj.Rows{ .count = take, .x_stride = x_stride, .y_stride = it.y_stride, .output = .bf16 };
                nax_mod.encodeRotateOut(&g.pipes, e, it.lin.exl3.mat, sum_views[i], yv, r) catch unreachable;
            }
            if (done + take < rows) sync(e);
            done += take;
        }
    }
};
