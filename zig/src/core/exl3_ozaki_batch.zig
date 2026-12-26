//! Batched dense Ozaki-II prefill: up to 8 equal-shape groups (wo_a) in one dynamic S=6/7/8 + fixup chain.
const mtl = @import("metal");
const x3 = @import("exl3_projection.zig");
const x3_tensorops = @import("exl3_tensorops.zig");
const oz = @import("exl3_ozaki.zig");

const BatchArgs = extern struct {
    trellis: [8]u64,
    suh: [8]u64,
    svh: [8]u64,
    x_addr: [8]u64,
    y_addr: [8]u64,
    norm_slot: [8]u32,
    groups: u32,
    tn_stride: u32,
    a_stride: u64,
    b_stride: u64,
    c_stride: u64,
};

const GemmBatchArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    s: u32,
    groups: u32,
    tn_stride: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    a_stride: u64,
    b_stride: u64,
    c_stride: u64,
};

comptime {
    if (@sizeOf(BatchArgs) != 384 or @sizeOf(GemmBatchArgs) != 56)
        @compileError("ozaki batch host ABI");
}

/// Batched Ozaki-II dense projection across 2..8 equal-shape matrices (e.g. 8 wo_a slices) with zero-sync fixup.
pub fn encodeDenseBatch(
    p: *const oz.Pipelines,
    e: mtl.ComputeEncoder,
    mats: []const x3.Matrix,
    xs: []const x3.View,
    ys: []const x3.View,
    rows: usize,
    r: x3.Rows,
) !bool {
    const G = mats.len;
    if (G < 2 or G > 8 or xs.len != G or ys.len != G) return false;
    if (rows < 64 or rows > 4096) return false;
    const m0 = mats[0];
    const hi = oz.halvesIndex(m0.width.halves) orelse return false;
    const k = m0.k;
    const n = m0.n;
    const rows_padded = oz.align64(rows);
    const tk = try m0.kStride();
    const tn = m0.nStride();
    const aligned4_v = @intFromBool(oz.aligned4(m0));
    for (0..G) |g| {
        const m = mats[g];
        if (!oz.supports(m, rows, r)) return false;
        if (m.k != k or m.n != n or m.width.halves != m0.width.halves) return false;
        if (m.suh_format != m0.suh_format or m.svh_format != m0.svh_format or m.bias != null) return false;
        if (try m.kStride() != tk or m.nStride() != tn) return false;
        if (@intFromBool(oz.aligned4(m)) != aligned4_v) return false;
    }
    if (!try oz.ensureScratch(p)) return false;
    const ob: usize = if (r.output == .f32) 4 else 2;
    const xbytes = ((rows - 1) * r.x_stride + k) * 2;
    const ybytes = ((rows - 1) * r.y_stride + n) * ob;
    const storage = try m0.storageBytes();
    const su_b = k * 2 / (if (m0.suh_format == .packed_signs) @as(usize, 16) else 1);
    const sv_b = n * 2 / (if (m0.svh_format == .packed_signs) @as(usize, 16) else 1);
    for (0..G) |g| {
        try x3.check(xs[g], xbytes, 2);
        try x3.check(ys[g], ybytes, ob);
        try x3.check(mats[g].trellis, storage, 2);
        try x3.check(mats[g].suh, su_b, 2);
        try x3.check(mats[g].svh, sv_b, 2);
    }
    for (0..G) |g| {
        for (0..G) |h| try x3.disjoint(xs[g], xbytes, ys[h], ybytes);
        for (g + 1..G) |h| try x3.disjoint(ys[g], ybytes, ys[h], ybytes);
    }
    const a_stride = 8 * rows_padded * k;
    const b_stride = 8 * k * n;
    const c_stride = 8 * rows_padded * n;
    const tn_stride = rows_padded / 64;
    const alloc_rows: usize = 4096;
    const alloc_total = oz.align16(8 * alloc_rows * n * 8) + oz.align16(8 * k * n * 8) +
        oz.align16(8 * alloc_rows * k * 8) + 8 * alloc_rows * 4 + 8 * alloc_rows +
        8 * (alloc_rows / 64) + 8 * @sizeOf(oz.DenseDisp) + 4096;
    if (p.state.batch == null) {
        if (alloc_total > 1024 * 1024 * 1024) return false;
        if (!oz.takeScratchBudget()) return false;
        p.state.batch = p.device.buffer(alloc_total, mtl.ResourceOptions.shared) catch |err| switch (err) {
            error.NoBuffer => return false,
            else => return err,
        };
        p.state.batch_cap = alloc_total;
    }
    const b_off = oz.align16(G * a_stride);
    const c_off = oz.align16(b_off + G * b_stride);
    const exi_off = oz.align16(c_off + G * c_stride);
    const need_off = oz.align16(exi_off + G * rows_padded * 4);
    const tn_off = oz.align16(need_off + G * rows_padded);
    const disp_off = oz.align16(tn_off + G * tn_stride);
    const need_total = oz.align16(disp_off + G * @sizeOf(oz.DenseDisp));
    if (need_total > p.state.batch_cap) return false;
    const batch_buf = p.state.batch.?;
    const da = x3_tensorops.DenseArgs{
        .rows = @intCast(rows),
        .rows_padded = @intCast(rows_padded),
        .k = @intCast(k),
        .n = @intCast(n),
        .halves = m0.width.halves,
        .codebook = 2,
        .sv_signs = @intFromBool(m0.svh_format == .packed_signs),
        .has_bias = 0,
        .output_f32 = @intFromBool(r.output == .f32),
        .aligned4 = aligned4_v,
        .y_stride = @intCast(r.y_stride),
        .tile_k_stride = @intCast(tk),
        .tile_n_stride = @intCast(tn),
    };
    var slots: [8]u32 = @splat(0);
    for (0..G) |g| {
        const slot = oz.findOrComputeNorm(p, e, mats[g], hi, da);
        if (slot == 0xffffffff) return false;
        slots[g] = slot;
    }
    const yal: usize = if (ob == 4) 16 else 8;
    var yok = (r.y_stride * ob) % yal == 0;
    for (0..G) |g| if ((ys[g].buffer.gpuAddress() + ys[g].offset) % yal != 0) {
        yok = false;
    };
    var ba: BatchArgs = std.mem.zeroes(BatchArgs);
    ba.groups = @intCast(G);
    ba.tn_stride = @intCast(tn_stride);
    ba.a_stride = a_stride;
    ba.b_stride = b_stride;
    ba.c_stride = c_stride;
    for (0..G) |g| {
        const m = mats[g];
        ba.trellis[g] = m.trellis.buffer.gpuAddress() + m.trellis.offset;
        ba.suh[g] = m.suh.buffer.gpuAddress() + m.suh.offset;
        ba.svh[g] = m.svh.buffer.gpuAddress() + m.svh.offset;
        ba.x_addr[g] = xs[g].buffer.gpuAddress() + xs[g].offset;
        ba.y_addr[g] = ys[g].buffer.gpuAddress() + ys[g].offset;
        ba.norm_slot[g] = slots[g];
        e.useResource(m.trellis.buffer, mtl.ResourceUsage.read);
        e.useResource(m.suh.buffer, mtl.ResourceUsage.read);
        e.useResource(m.svh.buffer, mtl.ResourceUsage.read);
        e.useResource(xs[g].buffer, mtl.ResourceUsage.read);
        e.useResource(ys[g].buffer, mtl.ResourceUsage.write);
    }
    const lim = oz.certLimits(k);
    const ut = oz.unpackTiles(k, n);
    const ep = p.nextEpoch();
    const enc = oz.EncArgs{ .rows = @intCast(rows_padded), .k = @intCast(k), .n = @intCast(n), .tiles = ut, .bx = 30, .bw = 19, .limit6 = lim.l6, .limit7 = lim.l7, .epoch = ep };
    e.setPipeline(if (k <= 5120) p.fused_rot_v2_b else p.fused_rot_big_v2_b);
    e.setBuffer(xs[0].buffer, xs[0].offset, 0);
    e.setBuffer(mats[0].suh.buffer, mats[0].suh.offset, 1);
    e.setBuffer(batch_buf, 0, 2);
    e.setBuffer(batch_buf, exi_off, 3);
    e.setBuffer(batch_buf, need_off, 6);
    e.setBuffer(p.state.norm_buf.?, 0, 7);
    e.setValue(@as(u32, 0), 8);
    e.setBuffer(p.state.lossy.?, 0, 10);
    e.setValue(toRot(rows, rows_padded, k, @intFromBool(m0.suh_format == .packed_signs), r.x_stride), 4);
    e.setValue(enc, 5);
    e.setValue(ba, 9);
    e.dispatchGroups(mtl.Size.of(rows_padded, 1, G), mtl.Size.of(128, 1, 1));
    e.barrier();
    const bm: usize = if (rows_padded % 128 == 0) 128 else 64;
    const gx: u32 = @intCast(if (bm == 128) n / 64 else n / 128);
    const gy: u32 = @intCast(rows_padded / bm);
    e.setPipeline(p.tile_need_b);
    e.setBuffer(batch_buf, need_off, 0);
    e.setBuffer(batch_buf, tn_off, 1);
    e.setBuffer(batch_buf, disp_off, 2);
    e.setValue(oz.TileNeedArgs{ .rows = @intCast(rows_padded), .bm = @intCast(bm), .gx = gx, .gy = gy }, 3);
    e.setValue(ba, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(p.unpack_encode_b[hi]);
    e.setBuffer(mats[0].trellis.buffer, mats[0].trellis.offset, 0);
    e.setBuffer(p.mul1_lut_packed, 0, 1);
    e.setBuffer(batch_buf, b_off, 2);
    e.setValue(da, 3);
    e.setValue(enc, 4);
    e.setBuffer(batch_buf, disp_off, 5);
    e.setValue(@as(u32, 1), 6);
    e.setValue(ba, 7);
    e.dispatchGroups(mtl.Size.of(n / 128, (k / 16 + ut - 1) / ut, G), mtl.Size.of(128, 1, 1));
    e.barrier();
    var s: u32 = 0;
    while (s < 8) : (s += 1) {
        e.setPipeline(if (bm == 128) p.mm_b else p.mm_b64);
        e.setBuffer(batch_buf, 0, 0);
        e.setBuffer(batch_buf, b_off, 1);
        e.setBuffer(batch_buf, c_off, 2);
        e.setValue(GemmBatchArgs{ .m = @intCast(rows_padded), .n = @intCast(n), .k = @intCast(k), .s = s, .groups = @intCast(G), .tn_stride = @intCast(tn_stride), .a_stride = a_stride, .b_stride = b_stride, .c_stride = c_stride }, 3);
        e.setBuffer(batch_buf, tn_off, 4);
        if (s < 6) {
            e.dispatchGroups(mtl.Size.of(gx, gy, G), mtl.Size.of(128, 1, 1));
        } else {
            e.dispatchIndirect(batch_buf, disp_off + @offsetOf(oz.DenseDisp, "ind_mm") + s * 16, mtl.Size.of(128, 1, 1));
        }
    }
    e.barrier();
    e.setPipeline(if (yok) p.crt_vec_b else p.crt_b);
    e.setBuffer(batch_buf, c_off, 0);
    e.setBuffer(batch_buf, exi_off, 1);
    e.setBuffer(mats[0].svh.buffer, mats[0].svh.offset, 2);
    e.setBuffer(mats[0].svh.buffer, mats[0].svh.offset, 3);
    e.setBuffer(ys[0].buffer, ys[0].offset, 4);
    e.setValue(oz.CrtArgs{ .rows = @intCast(rows), .stride_rows = @intCast(rows_padded), .n = @intCast(n), .count = 8, .bx = 30, .bw = 19 }, 5);
    e.setValue(oz.OutArgs{ .n = @intCast(n), .sv_signs = da.sv_signs, .has_bias = 0, .output_f32 = da.output_f32, .y_stride = @intCast(r.y_stride) }, 6);
    e.setBuffer(batch_buf, need_off, 7);
    e.setBuffer(p.crt_lut, 0, 8);
    e.setValue(ba, 9);
    e.dispatchGroups(mtl.Size.of(n / 128, rows, G), mtl.Size.of(32, 1, 1));
    e.barrier();
    const fgy: usize = @min(rows, 64);
    e.setPipeline(if (k <= 5120) p.fixup_b else p.fixup_big_b);
    e.setBuffer(xs[0].buffer, xs[0].offset, 0);
    e.setBuffer(mats[0].suh.buffer, mats[0].suh.offset, 1);
    e.setBuffer(mats[0].trellis.buffer, mats[0].trellis.offset, 2);
    e.setBuffer(mats[0].svh.buffer, mats[0].svh.offset, 3);
    e.setBuffer(mats[0].svh.buffer, mats[0].svh.offset, 4);
    e.setBuffer(ys[0].buffer, ys[0].offset, 5);
    e.setBuffer(batch_buf, exi_off, 6);
    e.setBuffer(p.state.lossy.?, 0, 7);
    e.setBuffer(p.mul1_w_int, 0, 8);
    e.setValue(oz.FixupArgs{
        .rows = @intCast(rows),
        .k = @intCast(k),
        .n = @intCast(n),
        .halves = m0.width.halves,
        .su_signs = @intFromBool(m0.suh_format == .packed_signs),
        .sv_signs = da.sv_signs,
        .has_bias = 0,
        .output_f32 = da.output_f32,
        .row_stride = @intCast(fgy),
        .aligned4 = aligned4_v,
        .epoch = ep,
        .stride_rows = @intCast(rows_padded),
        .x_stride = @intCast(r.x_stride),
        .y_stride = @intCast(r.y_stride),
        .tile_k_stride = @intCast(tk),
        .tile_n_stride = @intCast(tn),
    }, 9);
    e.setValue(ba, 10);
    e.dispatchGroups(mtl.Size.of(n / 128, fgy, G), mtl.Size.of(128, 1, 1));
    e.barrier();
    oz.noteHits(G);
    return true;
}

const std = @import("std");

fn toRot(rows: usize, rows_padded: usize, k: usize, su_signs: u32, x_stride: usize) x3_tensorops.RotArgs {
    return .{ .k = @intCast(k), .rows = @intCast(rows), .rows_padded = @intCast(rows_padded), .su_signs = su_signs, .x_stride = @intCast(x_stride), .rot_stride = @intCast(k) };
}
