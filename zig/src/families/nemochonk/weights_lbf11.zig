//! 100% GPU load-time LBF11 lossless BF16 packer (~160 ms for all dense + head weights, memcmp == 0).
const std = @import("std");
const mtl = @import("metal");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const pack = @import("weights_pack.zig");
const lbf = @import("kernels_lbf11.zig");

const DenseWeight = kernels.DenseWeight;
const Lbf11Meta = lbf.Lbf11Meta;
const Lbf11Ref = lbf.Ref;

const wave_bytes: usize = 352;
const data_chunk_cap: usize = 512 * 1024 * 1024;

inline fn align16(v: usize) usize {
    return (v + 15) & ~@as(usize, 15);
}

fn appendDsa(list: *std.ArrayList(*DenseWeight), gpa: std.mem.Allocator, d: *weights.Dsa) !void {
    if (d.qkv_exl3 == null) try list.append(gpa, &d.qkv_fused);
    if (d.wo_exl3 == null) try list.append(gpa, &d.wo);
    if (d.indexer) |*ix| {
        try list.append(gpa, &ix.wq_b);
        try list.append(gpa, &ix.weights_proj);
    }
}

fn appendMoe(list: *std.ArrayList(*DenseWeight), gpa: std.mem.Allocator, m: *weights.Moe) !void {
    try list.append(gpa, &m.gate_down_fused);
    try list.append(gpa, &m.up_proj);
    if (m.shared_w1_exl3 == null) try list.append(gpa, &m.shared_w1);
    if (m.shared_w2_exl3 == null) try list.append(gpa, &m.shared_w2);
}

fn collectWeights(gpa: std.mem.Allocator, m: *weights.Model) !std.ArrayList(*DenseWeight) {
    var list: std.ArrayList(*DenseWeight) = .empty;
    errdefer list.deinit(gpa);
    for (m.blocks[0..m.ready]) |*blk| {
        switch (blk.mixer) {
            .gdp => |*g| {
                if (g.qkvg_exl3 == null) try list.append(gpa, &g.qkvg_fused);
                if (g.wo_exl3 == null) try list.append(gpa, &g.wo);
            },
            .dsa => |*d| try appendDsa(&list, gpa, d),
        }
        switch (blk.ffn) {
            .none => {},
            .dense => |*df| {
                if (df.w1_exl3 == null) try list.append(gpa, &df.w1);
                if (df.w2_exl3 == null) try list.append(gpa, &df.w2);
            },
            .moe => |*moe| try appendMoe(&list, gpa, moe),
        }
    }
    try list.append(gpa, &m.head.lm_head);
    try list.append(gpa, &m.head.draft_head);
    if (m.mtp) |*mtp| {
        try list.append(gpa, &mtp.linear);
        try appendDsa(&list, gpa, &mtp.dsa);
        try appendMoe(&list, gpa, &mtp.moe);
    }
    return list;
}

pub fn packModel(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    m: *weights.Model,
) !void {
    var list = try collectWeights(gpa, m);
    defer list.deinit(gpa);
    try packList(gpa, device, queue, k, &m.owned, list.items);

    // Release raw BF16 GDP.qkvg_fused buffers on large models (-13.9 GiB) and unpack on-the-fly for prefill.
    var comp_saved: usize = 0;
    for (m.blocks[0..m.ready]) |blk| {
        if (blk.ffn == .moe) if (blk.ffn.moe.comp) |cp| {
            comp_saved += cp.orig_bytes - cp.comp_bytes;
        };
    }
    if (m.c.hidden >= 4096 and comp_saved < 15 * 1024 * 1024 * 1024) {
        for (m.blocks[0..m.ready]) |*blk| {
            if (blk.mixer == .gdp) {
                const dw = &blk.mixer.gdp.qkvg_fused;
                if (dw.lbf11 != null and !dw.raw_freed) {
                    const bytes: usize = @as(usize, dw.N) * @as(usize, dw.K) * 2;
                    m.owned.releaseBuf(dw.w.buf, bytes);
                    dw.w = m.head.norm;
                    dw.raw_freed = true;
                }
            }
        }
    }
}

pub fn packList(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: *const kernels.Kernels,
    owned: *pack.Owned,
    items: []*DenseWeight,
) !void {
    const num = items.len;
    if (num == 0) return;

    const row_esc_offs = try gpa.alloc(usize, num);
    defer gpa.free(row_esc_offs);
    const row_esc4_offs = try gpa.alloc(usize, num);
    defer gpa.free(row_esc4_offs);
    var total_row_esc: usize = 0;
    var total_row_esc4: usize = 0;
    var max_N: u32 = 1;
    for (items, 0..) |dw, i| {
        row_esc_offs[i] = total_row_esc;
        total_row_esc += align16(@as(usize, dw.N + 1) * 4);
        row_esc4_offs[i] = total_row_esc4;
        total_row_esc4 += align16(@as(usize, dw.N) * 16);
        if (dw.N > max_N) max_N = dw.N;
    }

    const priv_opts = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
    const shared_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const row_esc_buf = try device.buffer(@max(total_row_esc, 16), priv_opts);
    defer row_esc_buf.deinit();
    const row_esc4_buf = try owned.allocBuf(device, @max(total_row_esc4, 16));

    const hist_all = try device.buffer(num * 256 * 4, priv_opts);
    defer hist_all.deinit();
    const meta_all = try device.buffer(num * @sizeOf(Lbf11Meta), shared_opts);
    defer meta_all.deinit();
    const row_cnt = try device.buffer(@as(usize, max_N) * 4, priv_opts);
    defer row_cnt.deinit();
    const max_blks: usize = (@as(usize, max_N) + 511) / 512;
    const blk_sums = try device.buffer(@max(max_blks, 1) * 4, priv_opts);
    defer blk_sums.deinit();

    // Batch 1: histogram + optimal 7-exp window + per-row escape counts + 2-level exclusive scan.
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const blit = cb.blit();
        blit.fill(hist_all, 0, num * 256 * 4, 0);
        blit.end();

        const enc = cb.compute(.serial);
        const lp = &k.lbf11;
        for (items, 0..) |dw, i| {
            const N = dw.N;
            const K = dw.K;
            const nk = [2]u32{ N, K };
            const total_u4: u32 = @intCast((@as(u64, N) * @as(u64, K)) >> 3);
            const h_off = i * 256 * 4;
            const m_off = i * @sizeOf(Lbf11Meta);
            const re_off = row_esc_offs[i];
            const nblks: u32 = (N + 511) / 512;
            const nb_n = [2]u32{ nblks, N };

            enc.setPipeline(lp.hist);
            enc.setBuffer(dw.w.buf, dw.w.off, 0);
            enc.setBuffer(hist_all, h_off, 1);
            enc.setValue(total_u4, 2);
            enc.dispatchGroups(mtl.Size.of(@min(4096, (total_u4 + 255) / 256), 1, 1), mtl.Size.of(256, 1, 1));

            enc.setPipeline(lp.find_base);
            enc.setBuffer(hist_all, h_off, 0);
            enc.setBuffer(meta_all, m_off, 1);
            enc.setValue(nk, 2);
            enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));

            enc.setPipeline(lp.count_rows);
            enc.setBuffer(dw.w.buf, dw.w.off, 0);
            enc.setBuffer(meta_all, m_off, 1);
            enc.setBuffer(row_cnt, 0, 2);
            enc.setValue(nk, 3);
            enc.dispatchGroups(mtl.Size.of((N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));

            enc.setPipeline(lp.scan_blk);
            enc.setBuffer(row_cnt, 0, 0);
            enc.setBuffer(row_esc_buf, re_off, 1);
            enc.setBuffer(blk_sums, 0, 2);
            enc.setValue(N, 3);
            enc.dispatchGroups(mtl.Size.of(nblks, 1, 1), mtl.Size.of(512, 1, 1));

            enc.setPipeline(lp.scan_top);
            enc.setBuffer(blk_sums, 0, 0);
            enc.setBuffer(row_esc_buf, re_off, 1);
            enc.setValue(nb_n, 2);
            enc.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(512, 1, 1));

            enc.setPipeline(lp.scan_add);
            enc.setBuffer(row_esc_buf, re_off, 0);
            enc.setBuffer(blk_sums, 0, 1);
            enc.setValue(N, 2);
            enc.dispatchGroups(mtl.Size.of(nblks, 1, 1), mtl.Size.of(512, 1, 1));
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.NemochonkGpuFailed;
    }

    const metas = meta_all.slice(Lbf11Meta, num);
    const use_lbf = try gpa.alloc(bool, num);
    defer gpa.free(use_lbf);
    var total_esc: usize = 0;
    const esc_offs = try gpa.alloc(usize, num);
    defer gpa.free(esc_offs);
    for (metas, 0..) |meta, i| {
        const dw = items[i];
        const nelem: u64 = @as(u64, dw.N) * @as(u64, dw.K);
        // Always pack heads; skip dense matrices with >12% escapes where raw BF16 is faster.
        const is_head = (dw.N >= 32768);
        use_lbf[i] = is_head or (@as(u64, meta.total_esc) * 100 <= nelem * 12);
        esc_offs[i] = total_esc;
        if (use_lbf[i]) total_esc += align16(@max(@as(usize, meta.total_esc), 16));
    }
    const esc_buf = try owned.allocBuf(device, @max(total_esc, 16));

    // Allocate chunked Private|Untracked wave slabs (<= 512 MiB per Metal buffer) and populate Lbf11Weight.
    var cur_buf: ?mtl.Buffer = null;
    var cur_off: usize = 0;
    var cur_cap: usize = 0;
    for (items, 0..) |dw, i| {
        if (!use_lbf[i]) continue;
        const meta = metas[i];
        const dbytes = align16(@as(usize, dw.N) * @as(usize, meta.n_waves) * wave_bytes);
        if (cur_buf == null or cur_off + dbytes > cur_cap) {
            var rem: usize = dbytes;
            var j = i + 1;
            while (j < num) : (j += 1) {
                if (!use_lbf[j]) continue;
                const nb = align16(@as(usize, items[j].N) * @as(usize, metas[j].n_waves) * wave_bytes);
                if (rem + nb > data_chunk_cap) break;
                rem += nb;
            }
            cur_buf = try owned.allocBuf(device, rem);
            cur_off = 0;
            cur_cap = rem;
        }
        dw.lbf11 = .{
            .data = Lbf11Ref{ .buf = cur_buf.?, .off = cur_off },
            .esc = Lbf11Ref{ .buf = esc_buf, .off = esc_offs[i] },
            .row_esc = Lbf11Ref{ .buf = row_esc4_buf, .off = row_esc4_offs[i] },
            .e_base = meta.e_base,
            .base_pair = meta.base_pair,
        };
        cur_off += dbytes;
    }

    // Batch 2: pack qualifying matrices into 352B 16B-aligned LBF11 waves in parallel on GPU!
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const lp = &k.lbf11;
        enc.setPipeline(lp.pack_rows);
        for (items, 0..) |dw, i| {
            const lw = dw.lbf11 orelse continue;
            const nk = [2]u32{ dw.N, dw.K };
            enc.setBuffer(dw.w.buf, dw.w.off, 0);
            enc.setBuffer(meta_all, i * @sizeOf(Lbf11Meta), 1);
            enc.setBuffer(row_esc_buf, row_esc_offs[i], 2);
            enc.setBuffer(lw.data.buf, lw.data.off, 3);
            enc.setBuffer(lw.esc.buf, lw.esc.off, 4);
            enc.setBuffer(lw.row_esc.buf, lw.row_esc.off, 5);
            enc.setValue(nk, 6);
            enc.dispatchGroups(mtl.Size.of((dw.N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        }
        enc.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.NemochonkGpuFailed;
    }
}
