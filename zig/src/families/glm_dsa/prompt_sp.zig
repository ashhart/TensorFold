//! Megatron Sequence Parallelism (SP) prompt backbone for TP>=3: shards prep, indexer, router, and RMSNorm 1/TP.
const std = @import("std");
const mtl = @import("metal");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const lp = @import("layer_prompt.zig");
const wt = @import("weights.zig");
const Model = @import("model.zig").Model;
const Ref = kn.Ref;

const RS_ONLY_BIT: u32 = 0x80000000;
const PACK_Y_BIT: u32 = 0x40000000;

pub const SpAttnArgs = extern struct {
    rows: u32,
    slice: u32,
    rank: u32,
    tp_size: u32,
    x: u32,
    send_stride_u32: u32,
    recv_slot_u32: u32,
    slot_keys: u32,
    slot: u32,
    pos0: u32,
    q_lora: u32,
    proj_stride: u32,
    wp_col: u32,
    has_idx: u32,
    need_idx: u32,
    pad0: u32 = 0,
};

pub const SpSliceArgs = extern struct {
    rows: u32,
    slice: u32,
    rank: u32,
    tp_size: u32,
    x: u32,
    send_stride_u32: u32,
    recv_slot_u32: u32,
    width_u32: u32,
    row0: u32 = 0,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const Pipelines = struct {
    pack_attn: mtl.Pipeline,
    unpack_attn: mtl.Pipeline,
    pack_route: mtl.Pipeline,
    unpack_route: mtl.Pipeline,
    pack_keys: mtl.Pipeline,
    unpack_keys: mtl.Pipeline,
    pack_h: mtl.Pipeline,
    unpack_h: mtl.Pipeline,
    attend_flash_16h_direct: mtl.Pipeline,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        return .{
            .pack_attn = try mtl.Pipeline.init(device, lib, "glm_sp_pack_attn", false),
            .unpack_attn = try mtl.Pipeline.init(device, lib, "glm_sp_unpack_attn", false),
            .pack_route = try mtl.Pipeline.init(device, lib, "glm_sp_pack_route", false),
            .unpack_route = try mtl.Pipeline.init(device, lib, "glm_sp_unpack_route", false),
            .pack_keys = try mtl.Pipeline.init(device, lib, "glm_sp_pack_keys", false),
            .unpack_keys = try mtl.Pipeline.init(device, lib, "glm_sp_unpack_keys", false),
            .pack_h = try mtl.Pipeline.init(device, lib, "glm_sp_pack_h_bf16", false),
            .unpack_h = try mtl.Pipeline.init(device, lib, "glm_sp_unpack_h_bf16", false),
            .attend_flash_16h_direct = try mtl.Pipeline.init(device, lib, "glm_mla_attend_flash_16h_direct", false),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        inline for (.{ self.pack_attn, self.unpack_attn, self.pack_route, self.unpack_route, self.pack_keys, self.unpack_keys, self.pack_h, self.unpack_h, self.attend_flash_16h_direct }) |q| q.deinit();
    }
};

/// 16-head Flash-MLA dispatch: splits contiguous `pos < 2048` rows onto direct BK=32 2-barrier kernel!
pub fn attendFlash16h(sp: *const Pipelines, fallback_16h: mtl.Pipeline, e: mtl.ComputeEncoder, qlat: Ref, qrope: Ref, rows: Ref, keys: Ref, cache: Ref, a: kn.MlaArgs, olat: Ref, pos0: u32) void {
    std.debug.assert(a.heads >= 16 and (a.heads % 16) == 0);
    const direct_n: u32 = if (pos0 < 2048) @min(a.rows, 2048 - pos0) else 0;
    if (direct_n > 0) {
        var ad = a;
        ad.rows = direct_n;
        e.setPipeline(sp.attend_flash_16h_direct);
        inline for (.{ qlat, qrope, rows, keys, cache }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
        e.setValue(ad, 5);
        e.setBuffer(olat.buf, olat.off, 6);
        e.dispatchGroups(.{ .width = a.heads / 16, .height = direct_n }, .{ .width = 256 });
    }
    if (direct_n < a.rows) {
        var as = a;
        as.rows = a.rows - direct_n;
        const d_lat: usize = @as(usize, direct_n) * a.heads * 512 * 4;
        const d_rop: usize = @as(usize, direct_n) * a.heads * 64 * 4;
        const d_row: usize = @as(usize, direct_n) * @sizeOf(kn.Row);
        e.setPipeline(fallback_16h);
        e.setBuffer(qlat.buf, qlat.off + d_lat, 0);
        e.setBuffer(qrope.buf, qrope.off + d_rop, 1);
        e.setBuffer(rows.buf, rows.off + d_row, 2);
        e.setBuffer(keys.buf, keys.off, 3);
        e.setBuffer(cache.buf, cache.off, 4);
        e.setValue(as, 5);
        e.setBuffer(olat.buf, olat.off + d_lat, 6);
        e.dispatchGroups(.{ .width = a.heads / 16, .height = as.rows }, .{ .width = 256 });
    }
}

pub fn ref(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}
pub fn atF32(b: mtl.Buffer, row: u32, width: usize) Ref {
    return .{ .buf = b, .off = @as(usize, row) * width * 4 };
}
pub fn atF16(b: mtl.Buffer, base_off: usize, row: u32, width: usize) Ref {
    return .{ .buf = b, .off = base_off + @as(usize, row) * width * 2 };
}

pub const AttnEx = struct { a: SpAttnArgs, recv: Ref };

pub fn spPackAttnAt(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, row0: u32, rows: u32, slice: u32, slot: u32, pos0: u32, need_idx: bool, post_now: bool) AttnEx {
    const p = m.pair;
    const sp = &m.K.k.sp;
    const has_idx = L.w.full and L.index_cache != null;
    const row_u: u32 = (m.c.q_lora / 2) + 288 + (if (has_idx) @as(u32, 64) else 0) + (if (need_idx) @as(u32, 32) else 0);
    const ex = p.reservePackedRaw(@as(usize, slice) * row_u * 4);
    const a: SpAttnArgs = .{
        .rows = rows,
        .slice = slice,
        .rank = p.tp_rank,
        .tp_size = p.tp,
        .x = ex.x,
        .send_stride_u32 = ex.send_stride_u32,
        .recv_slot_u32 = ex.recv_slot_u32,
        .slot_keys = s.context,
        .slot = slot,
        .pos0 = pos0 + row0,
        .q_lora = m.c.q_lora,
        .proj_stride = wt.proj_width,
        .wp_col = wt.wp_col,
        .has_idx = @intFromBool(has_idx),
        .need_idx = @intFromBool(need_idx),
        .pad0 = @intCast((2 * gpu.prompt_rows - row0) * (m.c.q_lora / 4)),
    };
    const idx_buf = L.index_cache orelse L.cache;
    const qr = atF32(q.q_resid, row0, m.c.q_lora);
    const pr = atF32(q.proj, row0, wt.proj_width);
    e.setPipeline(sp.pack_attn);
    e.setBuffer(qr.buf, qr.off, 0);
    e.setBuffer(L.cache, 0, 1);
    e.setBuffer(idx_buf, 0, 2);
    e.setBuffer(pr.buf, pr.off, 3);
    e.setBuffer(ex.send_base.buf, ex.send_base.off, 4);
    e.setValue(a, 5);
    e.dispatchGroups(.{ .width = slice }, .{ .width = 256 });
    e.barrier();
    if (post_now) p.pipes.encodePostOnly(e, p.wbuf, p.l, ex.x, p.tp_rank, p.tp);
    return .{ .a = a, .recv = ex.recv };
}

pub fn spUnpackAttnAt(m: *Model, L: *const ly.Layer, q: *const gpu.Prompt, e: mtl.ComputeEncoder, row0: u32, ex: AttnEx) void {
    const p = m.pair;
    const sp = &m.K.k.sp;
    const idx_buf = L.index_cache orelse L.cache;
    const qr = atF32(q.q_resid, row0, m.c.q_lora);
    const pr = atF32(q.proj, row0, wt.proj_width);
    e.setPipeline(sp.unpack_attn);
    e.setBuffer(p.wbuf, p.l.sync(), 0);
    e.setBuffer(p.wbuf, p.l.flags(), 1);
    e.setBuffer(ex.recv.buf, ex.recv.off, 2);
    e.setBuffer(qr.buf, qr.off, 3);
    e.setBuffer(L.cache, 0, 4);
    e.setBuffer(idx_buf, 0, 5);
    e.setBuffer(pr.buf, pr.off, 6);
    e.setValue(ex.a, 7);
    e.dispatchGroups(.{ .width = ex.a.slice, .height = p.tp - 1 }, .{ .width = 256 });
}

fn spAllGatherAttn(m: *Model, L: *const ly.Layer, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, rows: u32, slice: u32, slot: u32, pos0: u32, need_idx: bool) void {
    const ex = spPackAttnAt(m, L, s, q, e, 0, rows, slice, slot, pos0, need_idx, false);
    spUnpackAttnAt(m, L, q, e, 0, ex);
}

pub const RouteEx = struct { a: SpSliceArgs, recv: Ref, tgs: u32 };

pub fn spPackRouteAt(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, row0: u32, rows: u32, slice: u32) RouteEx {
    const p = m.pair;
    const sp = &m.K.k.sp;
    const w_u32: u32 = m.c.topk * 2;
    const ex = p.reservePackedRaw(@as(usize, slice) * w_u32 * 4);
    const a: SpSliceArgs = .{ .rows = rows, .slice = slice, .rank = p.tp_rank, .tp_size = p.tp, .x = ex.x, .send_stride_u32 = ex.send_stride_u32, .recv_slot_u32 = ex.recv_slot_u32, .width_u32 = w_u32 };
    const tgs = (slice * w_u32 + 255) / 256;
    const pk = atF32(q.pick, row0, m.c.topk);
    const wt_r = atF32(q.wts8, row0, m.c.topk);
    e.setPipeline(sp.pack_route);
    e.setBuffer(pk.buf, pk.off, 0);
    e.setBuffer(wt_r.buf, wt_r.off, 1);
    e.setBuffer(ex.send_base.buf, ex.send_base.off, 2);
    e.setValue(a, 3);
    e.dispatchGroups(.{ .width = tgs }, .{ .width = 256 });
    return .{ .a = a, .recv = ex.recv, .tgs = tgs };
}

pub fn spUnpackRouteAt(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, row0: u32, rex: RouteEx) void {
    const p = m.pair;
    const sp = &m.K.k.sp;
    const pk = atF32(q.pick, row0, m.c.topk);
    const wt_r = atF32(q.wts8, row0, m.c.topk);
    e.setPipeline(sp.unpack_route);
    e.setBuffer(p.wbuf, p.l.sync(), 0);
    e.setBuffer(p.wbuf, p.l.flags(), 1);
    e.setBuffer(rex.recv.buf, rex.recv.off, 2);
    e.setBuffer(pk.buf, pk.off, 3);
    e.setBuffer(wt_r.buf, wt_r.off, 4);
    e.setValue(rex.a, 5);
    e.dispatchGroups(.{ .width = rex.tgs, .height = p.tp - 1 }, .{ .width = 256 });
}

pub fn spAllGatherRouteAt(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, row0: u32, rows: u32, slice: u32) void {
    const rex = spPackRouteAt(m, q, e, row0, rows, slice);
    e.barrier();
    spUnpackRouteAt(m, q, e, row0, rex);
}

pub const KeysEx = struct { a: SpSliceArgs, recv: Ref };

pub fn spPackKeys(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, idx_start: u32, idx_rows: u32, islice: u32, pos0: u32, rows: u32, post_now: bool) KeysEx {
    const p = m.pair;
    const sp = &m.K.k.sp;
    const use_u16 = (pos0 + rows) <= 65536;
    const row_u: u32 = if (use_u16) m.c.i_topk / 2 else m.c.i_topk;
    const ex = p.reservePackedRaw(@as(usize, islice) * row_u * 4);
    const a: SpSliceArgs = .{ .rows = idx_rows, .slice = islice, .rank = p.tp_rank, .tp_size = p.tp, .x = ex.x, .send_stride_u32 = ex.send_stride_u32, .recv_slot_u32 = ex.recv_slot_u32, .width_u32 = m.c.i_topk, .row0 = idx_start, .pad0 = @intFromBool(use_u16) };
    e.setPipeline(sp.pack_keys);
    e.setBuffer(q.keys, 0, 0);
    e.setBuffer(ex.send_base.buf, ex.send_base.off, 1);
    e.setValue(a, 2);
    e.dispatchGroups(.{ .width = islice }, .{ .width = 256 });
    e.barrier();
    if (post_now) p.pipes.encodePostOnly(e, p.wbuf, p.l, ex.x, p.tp_rank, p.tp);
    return .{ .a = a, .recv = ex.recv };
}

pub fn spUnpackKeys(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, kex: KeysEx) void {
    const p = m.pair;
    const sp = &m.K.k.sp;
    e.setPipeline(sp.unpack_keys);
    e.setBuffer(p.wbuf, p.l.sync(), 0);
    e.setBuffer(p.wbuf, p.l.flags(), 1);
    e.setBuffer(kex.recv.buf, kex.recv.off, 2);
    e.setBuffer(q.keys, 0, 3);
    e.setBuffer(q.rows, 0, 4);
    e.setValue(kex.a, 5);
    e.dispatchGroups(.{ .width = kex.a.slice, .height = p.tp - 1 }, .{ .width = 256 });
}

pub fn spAllGatherKeys(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, idx_start: u32, idx_rows: u32, islice: u32, pos0: u32, rows: u32) void {
    const kex = spPackKeys(m, q, e, idx_start, idx_rows, islice, pos0, rows, false);
    spUnpackKeys(m, q, e, kex);
}

pub fn spAllGatherHAt(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, row0: u32, rows: u32, slice: u32) void {
    const p = m.pair;
    const sp = &m.K.k.sp;
    const w2: u32 = m.c.hidden / 2;
    const ex = p.reservePackedRaw(@as(usize, slice) * w2 * 4);
    const a: SpSliceArgs = .{ .rows = rows, .slice = slice, .rank = p.tp_rank, .tp_size = p.tp, .x = ex.x, .send_stride_u32 = ex.send_stride_u32, .recv_slot_u32 = ex.recv_slot_u32, .width_u32 = w2 };
    const hr = atF32(q.h, row0, m.c.hidden);
    e.setPipeline(sp.pack_h);
    e.setBuffer(hr.buf, hr.off, 0);
    e.setBuffer(ex.send_base.buf, ex.send_base.off, 1);
    e.setValue(a, 2);
    e.dispatchGroups(.{ .width = slice }, .{ .width = 256 });
    e.barrier();
    e.setPipeline(sp.unpack_h);
    e.setBuffer(p.wbuf, p.l.sync(), 0);
    e.setBuffer(p.wbuf, p.l.flags(), 1);
    e.setBuffer(ex.recv.buf, ex.recv.off, 2);
    e.setBuffer(hr.buf, hr.off, 3);
    e.setValue(a, 4);
    e.dispatchGroups(.{ .width = slice, .height = p.tp - 1 }, .{ .width = 256 });
}

fn spAllGatherH(m: *Model, q: *const gpu.Prompt, e: mtl.ComputeEncoder, rows: u32, slice: u32) void {
    spAllGatherHAt(m, q, e, 0, rows, slice);
}

/// Sequence-Parallel TP>=3 prompt backbone (100% 0-ULP): shards x_g/prep/wp/indexer/route/h/RMSNorm 1/TP!
pub fn backboneTapSp(m: *Model, s: *const gpu.Scratch, q: *const gpu.Prompt, queue: mtl.Queue, cb: *mtl.CommandBuffer, enc: *mtl.ComputeEncoder, dispatch: mtl.DispatchType, rows: u32, pos0: u32, atomic_down: bool, df2: anytype) !?u64 {
    const p = m.pair;
    const c = &m.c;
    const hid = c.hidden;
    const nh = c.localHeads();
    const v = &m.vocab;
    const P: usize = gpu.prompt_rows;
    const xh_off4: u32 = @intCast(P * (hid / 4));
    const xh_base: usize = P * hid * 4;
    const qh_base: usize = P * c.q_lora * 4;
    const slice: u32 = (rows + p.tp - 1) / p.tp;
    const r0: u32 = @min(p.tp_rank * slice, rows);
    const my_rows: u32 = @min(slice, rows - r0);
    const slot: u32 = q.rows.slice(kn.Row, 1)[0].slot;

    // Layer 0 input: embed + RMSNorm only our owned [r0 .. r0 + my_rows) slice!
    if (c.isFirstStage()) {
        if (my_rows > 0) m.embedTokens(enc.*, .{ .buf = q.ids, .off = @as(usize, r0) * 4 }, atF32(q.h, r0, hid), my_rows);
    } else {
        p.pipeRecv(enc.*, ref(q.h), rows, hid);
    }
    enc.barrier();
    const L0 = &m.layers[0];
    if (my_rows > 0) {
        var g0 = m.glue(hid, hid);
        g0.pad0 = @intCast((2 * P - r0) * (hid / 8));
        kn.addRms(&m.K.k, enc.*, atF32(q.h, r0, hid), atF32(q.h, r0, hid), L0.k.at(L0.w.in_norm), g0, atF32(q.x, r0, hid), my_rows);
    }
    enc.barrier();

    var ane_wait: ?u64 = null;
    for (m.layers, 0..) |*L, i| {
        const e = enc.*;
        const a = L.w.attn;
        const post_w = L.k.at(L.w.post_norm);
        const is_last = i + 1 == m.layers.len;
        const next_w = if (!is_last)
            m.layers[i + 1].k.at(m.layers[i + 1].w.in_norm)
        else if (c.isLastStage())
            v.k.at(v.norm)
        else
            L.k.at(L.w.in_norm);
        const need_idx = L.w.full and (pos0 + rows - 1 >= c.i_topk);

        // 1) SP Attention Input (1/TP rows): x_g -> prepFull + wp -> compact AllGather (overlap wq_b if pos0>=2048).
        if (my_rows > 0) {
            const xm = atF32(q.x, r0, hid);
            const xhm = atF16(q.x, xh_base, r0, hid);
            try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.x_g], xm, xhm, atF32(q.proj, r0, wt.proj_width), my_rows, hid, wt.proj_width);
            e.barrier();
            const mp: kn.MlaArgs = .{ .rows = my_rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = c.q_lora, .pad2 = @intCast((2 * P - r0) * (c.q_lora / 2)), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
            const tab_m: Ref = .{ .buf = q.rows, .off = @as(usize, r0) * @sizeOf(kn.Row) };
            if (L.w.full) {
                kn.prepFull(&m.K.k, e, atF32(q.proj, r0, wt.proj_width), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(m.K.inv), tab_m, mp, atF32(q.q_resid, r0, c.q_lora), ref(L.cache), L.k.at(a.k_norm), L.k.at(a.k_bias), ref(L.index_cache.?), null);
                if (need_idx and a.wp != null) try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.wp_g], xm, xhm, atF32(q.proj, r0, wt.proj_width), my_rows, hid, wt.proj_width);
            } else {
                kn.prep(&m.K.k, e, atF32(q.proj, r0, wt.proj_width), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(m.K.inv), tab_m, mp, atF32(q.q_resid, r0, c.q_lora), ref(L.cache));
            }
        }
        e.barrier();
        const overlap_wqb = need_idx and pos0 >= c.i_topk and rows >= 64;
        if (overlap_wqb) {
            const attn_ex = spPackAttnAt(m, L, s, q, e, 0, rows, slice, slot, pos0, need_idx, true);
            if (my_rows > 0) try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.wq_b_g], atF32(q.q_resid, r0, c.q_lora), atF16(q.q_resid, qh_base, r0, c.q_lora), atF32(q.qidx, r0, c.i_heads * c.i_dim), my_rows, c.q_lora, c.i_heads * c.i_dim);
            e.barrier();
            spUnpackAttnAt(m, L, q, e, 0, attn_ex);
        } else {
            spAllGatherAttn(m, L, s, q, e, rows, slice, slot, pos0, need_idx);
        }
        e.barrier();

        // 2) Kick AMX q_b_tail + SP Indexer (ONLY rows with pos >= 2048; keys AG flies behind runQb + absorbPrompt!)
        const qb_seq = lp.kickQbTail(&m.K, L, e, c, rows, ref(q.q_resid), m.amx);
        var keys_ex: ?KeysEx = null;
        if (need_idx) {
            const idx_start: u32 = if (pos0 < c.i_topk) c.i_topk - pos0 else 0;
            const idx_rows: u32 = rows - idx_start;
            const ia: kn.IndexArgs = .{ .rows = idx_rows, .slot_keys = s.context, .proj_stride = wt.proj_width, .k_col = wt.wk_col, .w_col = wt.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s.context, .pad0 = 1, .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
            if (idx_rows >= 64) {
                const islice: u32 = (idx_rows + p.tp - 1) / p.tp;
                const ir0: u32 = idx_start + @min(p.tp_rank * islice, idx_rows);
                const imy: u32 = @min(islice, rows - ir0);
                if (imy > 0) {
                    if (!overlap_wqb) {
                        try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.wq_b_g], atF32(q.q_resid, ir0, c.q_lora), atF16(q.q_resid, qh_base, ir0, c.q_lora), atF32(q.qidx, ir0, c.i_heads * c.i_dim), imy, c.q_lora, c.i_heads * c.i_dim);
                        e.barrier();
                    }
                    var k: u32 = 0;
                    while (k < imy) : (k += gpu.score_rows) {
                        const nr = @min(gpu.score_rows, imy - k);
                        var iak = ia;
                        iak.rows = nr;
                        const tk: Ref = .{ .buf = q.rows, .off = @as(usize, ir0 + k) * @sizeOf(kn.Row) };
                        kn.indexScoresBlock(&m.K.k, e, atF32(q.qidx, ir0 + k, c.i_heads * c.i_dim), atF32(q.proj, ir0 + k, wt.proj_width), ref(L.index_cache.?), tk, iak, ref(q.score), ref(m.K.inv), pos0 + ir0 + k + nr - 1, null);
                        e.barrier();
                        kn.indexTopkOnly(&m.K.k, e, tk, iak, ref(q.score), ref(q.keys), null);
                        if (k + nr < imy) e.barrier();
                    }
                }
                e.barrier();
                keys_ex = spPackKeys(m, q, e, idx_start, idx_rows, islice, pos0, rows, true);
            } else {
                try lp.runIndexRangeXh(&m.K, L, q, e, c, ref(q.rows), pos0, idx_start, idx_rows, ia, true);
            }
        }

        // 3) TP4-sharded Attention Core (q_b + AMX tail -> absorb [overlap keys AG] -> attend -> uv_g -> o_proj).
        const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = nh * c.qHead(), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
        try lp.runQbXh(&m.K, L, q, e, c, rows, ref(q.q_resid), q.qhRef(c.q_lora), ref(q.qq), m.amx, qb_seq);
        e.barrier();
        kn.absorbPrompt(&m.K.k, e, ref(q.qq), L.k.bytes, ref(q.rows), ma, ref(q.qlat), ref(q.qrope), ref(m.K.inv));
        e.barrier();
        if (keys_ex) |kex| {
            spUnpackKeys(m, q, e, kex);
            e.barrier();
        }
        if (nh >= 8 and (nh % 8 == 0)) {
            kn.attendFlash(&m.K.k, e, ref(q.qlat), ref(q.qrope), ref(q.rows), ref(q.keys), ref(L.cache), ma, ref(q.olat), pos0);
        } else {
            var k: u32 = 0;
            while (k < rows) : (k += 16) {
                const nr = @min(@as(u32, 16), rows - k);
                var mk = ma;
                mk.rows = nr;
                const tk: Ref = .{ .buf = q.rows, .off = @as(usize, k) * @sizeOf(kn.Row) };
                kn.attend(&m.K.k, e, atF32(q.qlat, k, nh * c.kv_lora), atF32(q.qrope, k, nh * c.rope), tk, ref(q.keys), ref(L.cache), mk, ref(q.partial), atF32(q.olat, k, nh * c.kv_lora));
            }
        }
        e.barrier();
        try lp.attentionPostO(&m.K, L, q, e, c, rows, ref(q.part), m.amx);
        e.barrier();

        // 4) SP addRms1 (RS + pack RMSNormed y directly -> overlap SP route with y AG -> pack/unpack route safely!)
        const xs1 = p.queueRsAg(rows, hid);
        const is_moe = L.w.mlp == .moe;
        p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs1[0], p.tp_rank, p.tp, ref(q.part), rows, hid, false);
        p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs1[0], xs1[1], p.tp_rank, p.tp, ref(q.part), ref(q.h), post_w, ref(q.x), rows, hid, c.eps, xh_off4 | PACK_Y_BIT, is_moe);
        if (is_moe and my_rows > 0) {
            try lp.routeAt(&m.K, L, q, e, c, my_rows, atF32(q.x, r0, hid), atF32(q.pick, r0, c.topk), atF32(q.wts8, r0, c.topk));
        }
        p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs1[1], p.tp_rank, p.tp, ref(q.h), post_w, ref(q.x), rows, hid, c.eps, xh_off4 | PACK_Y_BIT);
        e.barrier();

        // 5) MoE (kick AMX Shared Expert concurrently with route AG -> GPU MoE + atomic down!)
        if (is_moe) {
            const sh_seq = lp.kickSharedMoe(&m.K, L, e, c, rows, ref(q.x), m.amx);
            spAllGatherRouteAt(m, q, e, 0, rows, slice);
            e.barrier();
            try lp.experts(&m.K, L, q, e, c, rows, ref(q.x), q.xhRef(hid), ref(q.part), atomic_down, m.amx, sh_seq);
        } else {
            try lp.denseMlp(&m.K, L, q, e, c, rows, ref(q.x), q.xhRef(hid), ref(q.part));
        }
        e.barrier();

        // 6) SP addRms2: RS-ONLY on 71/78 layers (ZERO AG!), PACK_Y AG on final layer for pick/MTP!
        const lid = c.layer0 + @as(u32, @intCast(i));
        const is_tap = @TypeOf(df2) != @TypeOf(null) and if (df2) |d| d.tapIndex(lid) != null else false;
        if (is_last) {
            const xs2 = p.queueRsAg(rows, hid);
            p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, xs2[0], p.tp_rank, p.tp, ref(q.part), rows, hid, false);
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, xs2[0], xs2[1], p.tp_rank, p.tp, ref(q.part), ref(q.h), next_w, ref(q.x), rows, hid, c.eps, xh_off4 | PACK_Y_BIT, false);
            p.pipes.encodeAgApplyQ8(e, p.wbuf, p.l, xs2[1], p.tp_rank, p.tp, ref(q.h), next_w, ref(q.x), rows, hid, c.eps, xh_off4 | PACK_Y_BIT);
            e.barrier();
        } else {
            const x2_rs = p.queueRsOnly(rows, hid);
            p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, x2_rs, p.tp_rank, p.tp, ref(q.part), rows, hid, false);
            p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, x2_rs, x2_rs, p.tp_rank, p.tp, ref(q.part), ref(q.h), next_w, ref(q.x), rows, hid, c.eps, xh_off4 | RS_ONLY_BIT, false);
        }
        if (is_tap) {
            spAllGatherH(m, q, e, rows, slice);
            e.barrier();
            if (@TypeOf(df2) != @TypeOf(null)) if (df2) |d| {
                d.tap(enc.*, lid, ref(q.h), rows);
                if (lid == d.c.taps[d.c.taps.len - 1]) ane_wait = d.startAneFc(queue, cb, enc, dispatch, rows);
            };
        }
    }
    if (!c.isLastStage()) {
        spAllGatherH(m, q, enc.*, rows, slice);
        enc.barrier();
        p.pipeSend(enc.*, ref(q.h), rows, hid);
        enc.barrier();
    }
    return ane_wait;
}

/// KV-cache-only SP prefill for MTP layer 79 (exact bit-for-bit L.cache & L.index_cache without unused attn/MoE!).
pub fn draftKvSp(m: *Model, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, rows: u32, pos0: u32) !void {
    const L = &(m.mtp orelse return error.NoMtpHead);
    const t = L.w.mtp.?;
    const p = m.pair;
    const c = &m.c;
    const hid = c.hidden;
    const nh = c.localHeads();
    const a = L.w.attn;
    const P: usize = gpu.prompt_rows;
    const xh_off4: u32 = @intCast(P * (hid / 4));
    const xh_base: usize = P * hid * 4;
    const slice: u32 = (rows + p.tp - 1) / p.tp;
    const r0: u32 = @min(p.tp_rank * slice, rows);
    const my_rows: u32 = @min(slice, rows - r0);
    const slot: u32 = q.rows_mtp.slice(kn.Row, 1)[0].slot;

    m.embedTokens(e, ref(q.ids_mtp), ref(q.h), rows);
    e.barrier();
    kn.addRms(&m.K.k, e, ref(q.h), ref(q.h), L.k.at(t.enorm), m.glue(hid, 2 * hid), ref(m.head.cat), rows);
    kn.addRms(&m.K.k, e, ref(m.head.prev), ref(q.h), L.k.at(t.hnorm), m.glue(hid, 2 * hid), .{ .buf = m.head.cat, .off = hid * 4 }, rows);
    e.barrier();
    const count_u4: u32 = (rows * hid) / 4;
    e.setPipeline(m.K.k.zero_f32);
    e.setBuffer(q.h, 0, 0);
    e.setValue(count_u4, 1);
    e.dispatchGroups(.{ .width = (count_u4 + 255) / 256 }, .{ .width = 256 });
    if (L.k.fast_dense and t.eh_bf16_off != 0) {
        try ly.pp.encodeDenseBf16Fast(&m.K.pp, e, ref(m.head.cat), L.k.dense64(L.groups[ly.Layer.eh_g]), L.k.dense(L.groups[ly.Layer.eh_g]), ref(q.part), rows, 2 * hid, hid, true);
    } else {
        try lp.linear(&m.K, L, e, t.eh, L.groups[ly.Layer.eh_g], ref(m.head.cat), 2 * hid, ref(q.rot), ref(q.part), hid, rows);
    }
    e.barrier();
    const x_rs = p.queueRsOnly(rows, hid);
    p.pipes.encodeRsPackQ8(e, p.wbuf, p.l, x_rs, p.tp_rank, p.tp, ref(q.part), rows, hid, false);
    p.pipes.encodeRsReduceQ8(e, p.wbuf, p.l, x_rs, x_rs, p.tp_rank, p.tp, ref(q.part), ref(q.h), L.k.at(L.w.in_norm), ref(q.x), rows, hid, c.eps, xh_off4 | RS_ONLY_BIT, false);
    e.barrier();
    if (my_rows > 0) {
        const xm = atF32(q.x, r0, hid);
        const xhm = atF16(q.x, xh_base, r0, hid);
        try lp.encodeDenseXhPub(&m.K, L, e, L.groups[ly.Layer.x_g], xm, xhm, atF32(q.proj, r0, wt.proj_width), my_rows, hid, wt.proj_width);
        e.barrier();
        const mp: kn.MlaArgs = .{ .rows = my_rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = c.q_lora, .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
        const tab_m: Ref = .{ .buf = q.rows_mtp, .off = @as(usize, r0) * @sizeOf(kn.Row) };
        if (L.w.full) {
            kn.prepFull(&m.K.k, e, atF32(q.proj, r0, wt.proj_width), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(m.K.inv), tab_m, mp, atF32(q.q_resid, r0, c.q_lora), ref(L.cache), L.k.at(a.k_norm), L.k.at(a.k_bias), ref(L.index_cache.?), null);
        } else {
            kn.prep(&m.K.k, e, atF32(q.proj, r0, wt.proj_width), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(m.K.inv), tab_m, mp, atF32(q.q_resid, r0, c.q_lora), ref(L.cache));
        }
    }
    e.barrier();
    spAllGatherAttn(m, L, s, q, e, rows, slice, slot, pos0, false);
    e.barrier();
}
