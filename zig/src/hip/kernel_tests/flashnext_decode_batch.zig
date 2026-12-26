//! Live GPU bit-exact parity tests for Flash Next batched QSA (C=16), PLE (C=32), and MoE select+route.
const std = @import("std");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const hip = @import("../root.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;
const DeviceBuffer = @import("../memory.zig").DeviceBuffer;
const fnx_dec = @import("../launches/flashnext_decode.zig");

fn randF32(rng: *rig.Rng, n: usize, bias: f32, scale: f32) ![]f32 {
    const out = try gpa.alloc(f32, n);
    for (out) |*x| x.* = bias + rng.unit() * scale;
    return out;
}

fn randBf16(rng: *rig.Rng, n: usize, scale: f32) ![]u16 {
    const out = try gpa.alloc(u16, n);
    for (out) |*x| x.* = rig.bf16Bits(rng.unit() * scale);
    return out;
}

test "A7 QSA batched C=16 fused prep+indexer+vreg1_gate matches per-stream bit-for-bit" {
    if (!fnx_dec.gfx12_arch) return error.SkipZigTest;
    const t = try Rig.open(1 << 26);
    defer t.close();
    const C: usize = 16;
    const heads: usize = 16;
    const kvh: usize = 2;
    const iheads: usize = 4;
    const hd: usize = 256;
    const di: usize = 128;
    const ratio: usize = 4;
    const top: usize = 512;
    const cap: usize = 2400; // > top * ratio = 2048 so sparse top-512 select runs!
    const nb: usize = cap / ratio;
    const key_stride: usize = top * ratio + ratio;
    const idx_w = (iheads + 1) * di;
    const eps: f32 = 1e-6;
    const theta: f32 = 1e6;
    const st = t.stream.handle;
    var rng: rig.Rng = .{ .state = 0xA705A03 };

    const h_qg = try randBf16(&rng, C * heads * 2 * hd, 1.0);
    defer gpa.free(h_qg);
    const h_k = try randBf16(&rng, C * kvh * hd, 1.0);
    defer gpa.free(h_k);
    const h_v = try randBf16(&rng, C * kvh * hd, 1.0);
    defer gpa.free(h_v);
    const h_idx = try randBf16(&rng, C * idx_w, 1.0);
    defer gpa.free(h_idx);
    const h_qn = try randF32(&rng, hd, 1.0, 0.2);
    defer gpa.free(h_qn);
    const h_kn = try randF32(&rng, hd, 1.0, 0.2);
    defer gpa.free(h_kn);
    const h_iqn = try randF32(&rng, di, 1.0, 0.2);
    defer gpa.free(h_iqn);
    const h_ikn = try randF32(&rng, di, 1.0, 0.2);
    defer gpa.free(h_ikn);

    var h_pos: [C]i32 = undefined;
    var h_ends: [C]i32 = undefined;
    var h_comp: [C]i32 = undefined;
    for (0..C) |i| {
        const p: i32 = if (i % 2 == 0) @intCast(2100 + i * 7) else @intCast(120 + i * 9);
        h_pos[i] = p;
        h_ends[i] = p + 1;
        h_comp[i] = @divFloor(p + 1, @as(i32, ratio));
    }

    var d_qg = try t.upload(h_qg);
    defer d_qg.free();
    var d_k = try t.upload(h_k);
    defer d_k.free();
    var d_v = try t.upload(h_v);
    defer d_v.free();
    var d_idx = try t.upload(h_idx);
    defer d_idx.free();
    var d_qn = try t.upload(h_qn);
    defer d_qn.free();
    var d_kn = try t.upload(h_kn);
    defer d_kn.free();
    var d_iqn = try t.upload(h_iqn);
    defer d_iqn.free();
    var d_ikn = try t.upload(h_ikn);
    defer d_ikn.free();
    var d_pos = try t.upload(&h_pos);
    defer d_pos.free();
    var d_ends = try t.upload(&h_ends);
    defer d_ends.free();
    var d_comp = try t.upload(&h_comp);
    defer d_comp.free();

    // Shared initial cache contents copied to two sets of C independent caches (A = fused batch, B = per-stream)
    const kv_elems = kvh * cap * hd;
    const raw_elems = cap * di;
    const pool_elems = nb * di;
    const h_kv0 = try randBf16(&rng, kv_elems, 0.7);
    defer gpa.free(h_kv0);
    const h_raw0 = try randBf16(&rng, raw_elems, 0.7);
    defer gpa.free(h_raw0);
    const h_pool0 = try randBf16(&rng, pool_elems, 0.7);
    defer gpa.free(h_pool0);

    var ka_a: [C]DeviceBuffer = undefined;
    var va_a: [C]DeviceBuffer = undefined;
    var ra_a: [C]DeviceBuffer = undefined;
    var pa_a: [C]DeviceBuffer = undefined;
    var ka_b: [C]DeviceBuffer = undefined;
    var va_b: [C]DeviceBuffer = undefined;
    var ra_b: [C]DeviceBuffer = undefined;
    var pa_b: [C]DeviceBuffer = undefined;
    var slots_a: [C]fnx_dec.FnSparseSlot = undefined;
    for (0..C) |i| {
        ka_a[i] = try t.upload(h_kv0);
        va_a[i] = try t.upload(h_kv0);
        ra_a[i] = try t.upload(h_raw0);
        pa_a[i] = try t.upload(h_pool0);
        ka_b[i] = try t.upload(h_kv0);
        va_b[i] = try t.upload(h_kv0);
        ra_b[i] = try t.upload(h_raw0);
        pa_b[i] = try t.upload(h_pool0);
        slots_a[i] = .{ .kv_k = ka_a[i].base(), .kv_v = va_a[i].base(), .raw = ra_a[i].base(), .pooled = pa_a[i].base(), .cap = cap, .raw_cap = cap };
    }
    defer for (0..C) |i| {
        ka_a[i].free();
        va_a[i].free();
        ra_a[i].free();
        pa_a[i].free();
        ka_b[i].free();
        va_b[i].free();
        ra_b[i].free();
        pa_b[i].free();
    };
    var d_slots = try t.upload(&slots_a);
    defer d_slots.free();
    var d_work = try t.alloc(C * fnx_dec.sel_work_bytes);
    defer d_work.free();
    try d_work.fill8(0);

    const parts: usize = 2;
    var d_q32_a = try t.alloc(C * heads * hd * 4);
    defer d_q32_a.free();
    var d_sc_a = try t.alloc(C * nb * 4);
    defer d_sc_a.free();
    var d_keys_a = try t.alloc(C * key_stride * 4);
    defer d_keys_a.free();
    var d_cnt_a = try t.alloc(C * 4);
    defer d_cnt_a.free();
    var d_flg_a = try t.alloc(C * 4);
    defer d_flg_a.free();
    var d_po_a = try t.alloc(C * heads * parts * hd * 4);
    defer d_po_a.free();
    var d_pm_a = try t.alloc(C * heads * parts * 2 * 4);
    defer d_pm_a.free();
    var d_out_a = try t.alloc(C * heads * hd * 2);
    defer d_out_a.free();

    // Path A: 2-launch batched QSA (sparsePrepIdxSelBf16 + sparseAttentionGatedBatch)
    try fnx_dec.sparsePrepIdxSelBf16(&t.on, .{
        .qg = d_qg.base(),
        .keys = d_k.base(),
        .values = d_v.base(),
        .idx = d_idx.base(),
        .q_norm = d_qn.base(),
        .k_norm = d_kn.base(),
        .iq_norm = d_iqn.base(),
        .ik_norm = d_ikn.base(),
        .pos = d_pos.base(),
        .complete = d_comp.base(),
        .ends = d_ends.base(),
        .q32 = d_q32_a.base(),
        .scores = d_sc_a.base(),
        .work = d_work.base(),
        .keys_out = d_keys_a.base(),
        .count_out = d_cnt_a.base(),
        .sparse_out = d_flg_a.base(),
        .score_stride = nb,
        .key_stride = key_stride,
        .rows = C,
        .heads = heads,
        .kv_heads = kvh,
        .do_qkv = 1,
        .theta = theta,
        .eps = eps,
        .slots = d_slots.base(),
    }, nb, st);
    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    try fnx_dec.sparseAttentionGatedBatch(&t.on, ptr(?[*]const f32, d_q32_a), d_slots.base(), 2, ptr(?[*]const i32, d_keys_a), key_stride, ptr(?[*]const i32, d_cnt_a), ptr(?[*]const i32, d_flg_a), ptr(?[*]f32, d_po_a), ptr(?[*]f32, d_pm_a), ptr(?*const anyopaque, d_qg), ptr(?*anyopaque, d_out_a), C, heads, kvh, scale, parts, st);

    // Path B: per-stream sparsePrepAt + idxScoresFastBf16 + idxSelectWork + sparseAttentionGated
    var d_q32_b = try t.alloc(C * heads * hd * 4);
    defer d_q32_b.free();
    var d_iq_b = try t.alloc(C * iheads * di * 4);
    defer d_iq_b.free();
    var d_sc_b = try t.alloc(C * nb * 4);
    defer d_sc_b.free();
    var d_keys_b = try t.alloc(C * key_stride * 4);
    defer d_keys_b.free();
    var d_cnt_b = try t.alloc(C * 4);
    defer d_cnt_b.free();
    var d_flg_b = try t.alloc(C * 4);
    defer d_flg_b.free();
    var d_out_b = try t.alloc(C * heads * hd * 2);
    defer d_out_b.free();
    for (0..C) |i| {
        try fnx_dec.sparsePrepAt(&t.on, @ptrFromInt(d_qg.base() + i * heads * 2 * hd * 2), @ptrFromInt(d_k.base() + i * kvh * hd * 2), @ptrFromInt(d_v.base() + i * kvh * hd * 2), @ptrFromInt(d_idx.base() + i * idx_w * 2), ptr(?[*]const f32, d_qn), ptr(?[*]const f32, d_kn), ptr(?[*]const f32, d_iqn), ptr(?[*]const f32, d_ikn), @ptrFromInt(d_pos.base() + i * 4), @ptrFromInt(d_q32_b.base() + i * heads * hd * 4), @ptrFromInt(d_iq_b.base() + i * iheads * di * 4), @ptrFromInt(ka_b[i].base()), @ptrFromInt(va_b[i].base()), @ptrFromInt(ra_b[i].base()), @ptrFromInt(pa_b[i].base()), 2, 1, heads, kvh, iheads, cap, cap, ratio, theta, eps, st);
        try fnx_dec.idxScoresFastBf16(&t.on, @ptrFromInt(d_iq_b.base() + i * iheads * di * 4), @ptrFromInt(pa_b[i].base()), @ptrFromInt(d_comp.base() + i * 4), @ptrFromInt(d_sc_b.base() + i * nb * 4), 1, nb, nb, top, st);
        try fnx_dec.idxSelectWork(&t.on, @ptrFromInt(d_sc_b.base() + i * nb * 4), nb, @ptrFromInt(d_comp.base() + i * 4), @ptrFromInt(d_ends.base() + i * 4), @ptrFromInt(d_keys_b.base() + i * key_stride * 4), key_stride, @ptrFromInt(d_cnt_b.base() + i * 4), @ptrFromInt(d_flg_b.base() + i * 4), 1, top, ratio, null, nb, st);
        const ok = try fnx_dec.sparseAttentionGated(&t.on, @ptrFromInt(d_q32_b.base() + i * heads * hd * 4), @ptrFromInt(ka_b[i].base()), @ptrFromInt(va_b[i].base()), 2, @ptrFromInt(d_keys_b.base() + i * key_stride * 4), key_stride, @ptrFromInt(d_cnt_b.base() + i * 4), @ptrFromInt(d_flg_b.base() + i * 4), ptr(?[*]f32, d_po_a), ptr(?[*]f32, d_pm_a), @ptrFromInt(d_qg.base() + i * heads * 2 * hd * 2), @ptrFromInt(d_out_b.base() + i * heads * hd * 2), 1, heads, kvh, hd, cap, scale, parts, st);
        try std.testing.expect(ok);
    }
    try t.stream.synchronize();

    const out_a = try rig.download(u16, d_out_a);
    defer gpa.free(out_a);
    const out_b = try rig.download(u16, d_out_b);
    defer gpa.free(out_b);
    try std.testing.expectEqualSlices(u16, out_b, out_a);
}

test "A7 PLE batched C=32 conv+shift and deferred ple_shift match per-stream bit-for-bit" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const C: usize = 32;
    const width: usize = 1024;
    const taps: usize = 4;
    const dilation: usize = 4;
    const tail_rows: usize = dilation * (taps - 1);
    const st = t.stream.handle;
    var rng: rig.Rng = .{ .state = 0xA791E04 };

    const h_cur = try randBf16(&rng, C * width, 1.0);
    defer gpa.free(h_cur);
    const h_gated = try randBf16(&rng, C * width, 1.0);
    defer gpa.free(h_gated);
    const h_h = try randBf16(&rng, C * width, 1.0);
    defer gpa.free(h_h);
    const h_w = try randF32(&rng, width * taps, 0.0, 0.4);
    defer gpa.free(h_w);
    const h_t0 = try randBf16(&rng, C * tail_rows * width, 0.8);
    defer gpa.free(h_t0);

    var d_cur = try t.upload(h_cur);
    defer d_cur.free();
    var d_gated = try t.upload(h_gated);
    defer d_gated.free();
    var d_h = try t.upload(h_h);
    defer d_h.free();
    var d_w = try t.upload(h_w);
    defer d_w.free();
    var d_ta = try t.upload(h_t0);
    defer d_ta.free();
    var d_tb = try t.upload(h_t0);
    defer d_tb.free();
    var d_out_a = try t.alloc(C * width * 2);
    defer d_out_a.free();
    var d_out_b = try t.alloc(C * width * 2);
    defer d_out_b.free();
    var d_cin = try t.alloc((tail_rows + 1) * width * 2);
    defer d_cin.free();

    var tail_ptrs: [C]u64 = undefined;
    for (0..C) |i| tail_ptrs[i] = d_ta.base() + i * tail_rows * width * 2;
    var d_tptrs = try t.upload(&tail_ptrs);
    defer d_tptrs.free();

    try fnx_dec.pleConvBatchBf16(&t.on, d_tptrs.base(), ptr(?*const anyopaque, d_cur), ptr(?[*]const f32, d_w), ptr(?*const anyopaque, d_gated), ptr(?*const anyopaque, d_h), ptr(?*anyopaque, d_out_a), C, width, taps, dilation, st);

    const row_bytes = width * 2;
    const tail_bytes = tail_rows * row_bytes;
    for (0..C) |i| {
        const tb = d_tb.base() + i * tail_bytes;
        try hip.raw.copy(d_cin, 0, tb, tail_bytes, st);
        try hip.raw.copy(d_cin, tail_bytes, d_cur.base() + i * row_bytes, row_bytes, st);
        try t.on.fn_ple_conv(@ptrFromInt(d_cin.base()), ptr(?[*]const f32, d_w), @ptrFromInt(d_gated.base() + i * row_bytes), @ptrFromInt(d_h.base() + i * row_bytes), @ptrFromInt(d_out_b.base() + i * row_bytes), 2, 1, width, taps, dilation, st);
        try hip.raw.copy(.{ .r = &t.r, .ptr = @ptrFromInt(tb), .len = tail_bytes }, 0, d_cin.base() + row_bytes, tail_bytes, st);
    }
    try t.stream.synchronize();

    const oa = try rig.download(u16, d_out_a);
    defer gpa.free(oa);
    const ob = try rig.download(u16, d_out_b);
    defer gpa.free(ob);
    try std.testing.expectEqualSlices(u16, ob, oa);

    const ta = try rig.download(u16, d_ta);
    defer gpa.free(ta);
    const tb_h = try rig.download(u16, d_tb);
    defer gpa.free(tb_h);
    try std.testing.expectEqualSlices(u16, tb_h, ta);
}

test "A7 MoE fused tf_moe_select_route and routerBf16 C=64 match reference bit-for-bit" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const st = t.stream.handle;
    const E: usize = 256;
    const E_tot: usize = E + 1;
    const top_k: usize = 8;
    const slots: usize = top_k + 1;
    var rng: rig.Rng = .{ .state = 0xA700E05 };

    for ([_]usize{ 2, 8, 32, 64 }) |rows| {
        const pairs = rows * slots;
        const tile: usize = if (rows <= 16) 16 else 32;
        const sh_tile: usize = 32;
        const cap = hip.moe.capacity(pairs, E_tot);
        const h_logits = try randF32(&rng, rows * E_tot, 0.0, 4.0);
        defer gpa.free(h_logits);
        var d_logits = try t.upload(h_logits);
        defer d_logits.free();

        for ([_]c_int{ @intCast(E), -1 }) |shared| {
            var d_pick_a = try t.alloc(pairs * 4);
            defer d_pick_a.free();
            var d_wts_a = try t.alloc(pairs * 4);
            defer d_wts_a.free();
            var d_mem_a = try t.alloc(pairs * 4);
            defer d_mem_a.free();
            var d_itm_a = try t.alloc(cap * 3 * 4);
            defer d_itm_a.free();

            var d_pick_b = try t.alloc(pairs * 4);
            defer d_pick_b.free();
            var d_wts_b = try t.alloc(pairs * 4);
            defer d_wts_b.free();
            var d_mem_b = try t.alloc(pairs * 4);
            defer d_mem_b.free();
            var d_itm_b = try t.alloc(cap * 3 * 4);
            defer d_itm_b.free();

            try t.on.tf_moe_select_route(ptr(?[*]const f32, d_logits), ptr(?[*]i32, d_pick_a), ptr(?[*]f32, d_wts_a), ptr(?[*]i32, d_mem_a), ptr(?[*]i32, d_itm_a), @intCast(cap), @intCast(rows), E, top_k, @intCast(tile), shared, @intCast(sh_tile), st);
            try t.on.tf_moe_select(ptr(?[*]const f32, d_logits), ptr(?[*]i32, d_pick_b), ptr(?[*]f32, d_wts_b), null, null, 0, @intCast(rows), E, top_k, st);
            try t.on.tf_moe_route(ptr(?[*]const i32, d_pick_b), @intCast(pairs), E_tot, @intCast(tile), shared, @intCast(sh_tile), ptr(?[*]i32, d_mem_b), ptr(?[*]i32, d_itm_b), @intCast(cap), st);
            try t.stream.synchronize();

            const pa = try rig.download(i32, d_pick_a);
            defer gpa.free(pa);
            const pb = try rig.download(i32, d_pick_b);
            defer gpa.free(pb);
            try std.testing.expectEqualSlices(i32, pb, pa);

            const wa = try rig.download(u32, d_wts_a);
            defer gpa.free(wa);
            const wb = try rig.download(u32, d_wts_b);
            defer gpa.free(wb);
            try std.testing.expectEqualSlices(u32, wb, wa);

            const ma = try rig.download(i32, d_mem_a);
            defer gpa.free(ma);
            const mb = try rig.download(i32, d_mem_b);
            defer gpa.free(mb);
            try std.testing.expectEqualSlices(i32, mb, ma);

            const ia = try rig.download(i32, d_itm_a);
            defer gpa.free(ia);
            const ib = try rig.download(i32, d_itm_b);
            defer gpa.free(ib);
            try std.testing.expectEqualSlices(i32, ib, ia);
        }
    }

    // routerBf16 at C=64 matches C=1 row-by-row bit-for-bit
    const D: usize = 2048;
    const h_rx = try randBf16(&rng, 64 * D, 1.0);
    defer gpa.free(h_rx);
    const h_rw = try randBf16(&rng, E_tot * D, 0.5);
    defer gpa.free(h_rw);
    var d_rx = try t.upload(h_rx);
    defer d_rx.free();
    var d_rw = try t.upload(h_rw);
    defer d_rw.free();
    var d_l64 = try t.alloc(64 * E_tot * 4);
    defer d_l64.free();
    var d_l1 = try t.alloc(64 * E_tot * 4);
    defer d_l1.free();
    try std.testing.expect(try t.on.routerBf16(ptr(?*const anyopaque, d_rx), ptr(?*const anyopaque, d_rw), 2, ptr(?[*]f32, d_l64), 64, D, E_tot, st));
    for (0..64) |r| {
        try std.testing.expect(try t.on.routerBf16(@ptrFromInt(d_rx.base() + r * D * 2), ptr(?*const anyopaque, d_rw), 2, @ptrFromInt(d_l1.base() + r * E_tot * 4), 1, D, E_tot, st));
    }
    try t.stream.synchronize();
    const l64 = try rig.download(u32, d_l64);
    defer gpa.free(l64);
    const l1 = try rig.download(u32, d_l1);
    defer gpa.free(l1);
    try std.testing.expectEqualSlices(u32, l1, l64);
}

test "A11 PLE anchored batched conv with padded bucket slots matches per-stream shift+conv bit-for-bit" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    const st = t.stream.handle;
    const active: usize = 5;
    const bucket: usize = 8;
    const max_w: usize = 16;
    const width: usize = 1024;
    const taps: usize = 4;
    const dilation: usize = 4;
    const tail_rows: usize = dilation * (taps - 1);
    const counts = [_]i32{ 1, 3, 1, 5, 2, 0, 0, 0 };
    const prev_ns = [_]i32{ 0, 2, 4, 0, 3, 0, 0, 0 };
    var firsts: [bucket]i32 = @splat(0);
    var total_rows: usize = 0;
    for (0..active) |i| {
        firsts[i] = @intCast(total_rows);
        total_rows += @intCast(counts[i]);
    }
    var prev_idx: [bucket * max_w]i32 = @splat(0);
    for (0..active) |i| {
        for (0..max_w) |k| prev_idx[i * max_w + k] = @intCast((k * 2) % max_w);
    }
    var rng: rig.Rng = .{ .state = 0xA110B16 };

    const cin_rows = tail_rows + max_w;
    const h_cins = try randBf16(&rng, active * cin_rows * width, 1.0);
    defer gpa.free(h_cins);
    const h_tails = try randBf16(&rng, active * tail_rows * width, 1.0);
    defer gpa.free(h_tails);
    const h_cur = try randBf16(&rng, total_rows * width, 1.0);
    defer gpa.free(h_cur);
    const h_w = try randF32(&rng, width * taps, 0.0, 0.5);
    defer gpa.free(h_w);
    const h_gated = try randBf16(&rng, total_rows * width, 1.0);
    defer gpa.free(h_gated);
    const h_h = try randBf16(&rng, total_rows * width, 1.0);
    defer gpa.free(h_h);

    var d_ca = try t.upload(h_cins);
    defer d_ca.free();
    var d_cb = try t.upload(h_cins);
    defer d_cb.free();
    var d_ta = try t.upload(h_tails);
    defer d_ta.free();
    var d_tb = try t.upload(h_tails);
    defer d_tb.free();
    var d_cur = try t.upload(h_cur);
    defer d_cur.free();
    var d_w = try t.upload(h_w);
    defer d_w.free();
    var d_gated = try t.upload(h_gated);
    defer d_gated.free();
    var d_h = try t.upload(h_h);
    defer d_h.free();
    var d_first = try t.upload(&firsts);
    defer d_first.free();
    var d_count = try t.upload(&counts);
    defer d_count.free();
    var d_prev_n = try t.upload(&prev_ns);
    defer d_prev_n.free();
    var d_prev_idx = try t.upload(&prev_idx);
    defer d_prev_idx.free();

    var cin_ptrs: [bucket]u64 = @splat(0);
    var tail_ptrs: [bucket]u64 = @splat(0);
    const cin_bytes = cin_rows * width * 2;
    const tail_bytes = tail_rows * width * 2;
    for (0..active) |i| {
        cin_ptrs[i] = d_ca.base() + i * cin_bytes;
        tail_ptrs[i] = d_ta.base() + i * tail_bytes;
    }
    var d_cptrs = try t.upload(&cin_ptrs);
    defer d_cptrs.free();
    var d_tptrs = try t.upload(&tail_ptrs);
    defer d_tptrs.free();

    var d_out_a = try t.alloc(total_rows * width * 2);
    defer d_out_a.free();
    var d_out_b = try t.alloc(total_rows * width * 2);
    defer d_out_b.free();

    // Path A: single bucketed launch (with 3 zero-padded null-pointer slots)
    try fnx_dec.pleConvAnchorBatchBf16(
        &t.on,
        d_cptrs.base(),
        d_tptrs.base(),
        d_first.base(),
        d_count.base(),
        d_prev_n.base(),
        d_prev_idx.base(),
        ptr(?*const anyopaque, d_cur),
        ptr(?[*]const f32, d_w),
        ptr(?*const anyopaque, d_gated),
        ptr(?*const anyopaque, d_h),
        ptr(?*anyopaque, d_out_a),
        bucket,
        max_w,
        width,
        taps,
        dilation,
        st,
    );

    // Path B: per-stream fn_ple_shift + copy cur + fn_ple_conv + single-row tail commit
    const row_bytes = width * 2;
    for (0..active) |i| {
        const cin_b = d_cb.base() + i * cin_bytes;
        const tail_b = d_tb.base() + i * tail_bytes;
        const r0: usize = @intCast(firsts[i]);
        const cnt: usize = @intCast(counts[i]);
        try fnx_dec.pleShift(&t.on, cin_b, tail_b, d_prev_n.base(), d_prev_idx.base(), @intCast(i), max_w, tail_rows, (width * 2) / 4, 0, st);
        try hip.raw.copy(.{ .r = &t.r, .ptr = @ptrFromInt(cin_b + tail_bytes), .len = cnt * row_bytes }, 0, d_cur.base() + r0 * row_bytes, cnt * row_bytes, st);
        try t.on.fn_ple_conv(@ptrFromInt(cin_b), ptr(?[*]const f32, d_w), @ptrFromInt(d_gated.base() + r0 * row_bytes), @ptrFromInt(d_h.base() + r0 * row_bytes), @ptrFromInt(d_out_b.base() + r0 * row_bytes), 2, @intCast(cnt), width, taps, dilation, st);
        if (cnt == 1) try hip.raw.copy(.{ .r = &t.r, .ptr = @ptrFromInt(tail_b), .len = tail_bytes }, 0, cin_b + row_bytes, tail_bytes, st);
    }
    try t.stream.synchronize();

    const oa = try rig.download(u16, d_out_a);
    defer gpa.free(oa);
    const ob = try rig.download(u16, d_out_b);
    defer gpa.free(ob);
    try std.testing.expectEqualSlices(u16, ob, oa);

    const ta = try rig.download(u16, d_ta);
    defer gpa.free(ta);
    const tb = try rig.download(u16, d_tb);
    defer gpa.free(tb);
    try std.testing.expectEqualSlices(u16, tb, ta);
}

test "A11 sparse_lanes8_batch_bf16 matches per-stream fn_sparse_attention bit-for-bit" {
    const t = try Rig.open(1 << 25);
    defer t.close();
    const st = t.stream.handle;
    const C: usize = 8;
    const heads: usize = 16;
    const kvh: usize = 2;
    const hd: usize = 256;
    const cap: usize = 64;
    const parts: usize = 16;
    const key_stride: usize = 64;
    var rng: rig.Rng = .{ .state = 0xA115A8 };

    const h_q = try randF32(&rng, C * heads * hd, 0.0, 0.5);
    defer gpa.free(h_q);
    var d_q = try t.upload(h_q);
    defer d_q.free();

    var ka: [C]DeviceBuffer = undefined;
    var va: [C]DeviceBuffer = undefined;
    var slots: [C]fnx_dec.FnSparseSlot = undefined;
    var ends: [C]i32 = undefined;
    for (0..C) |i| {
        const hk = try randBf16(&rng, kvh * cap * hd, 0.5);
        defer gpa.free(hk);
        const hv = try randBf16(&rng, kvh * cap * hd, 0.5);
        defer gpa.free(hv);
        ka[i] = try t.upload(hk);
        va[i] = try t.upload(hv);
        slots[i] = .{ .kv_k = ka[i].base(), .kv_v = va[i].base(), .raw = 0, .pooled = 0, .cap = cap, .raw_cap = cap };
        ends[i] = @intCast(17 + i * 5);
    }
    defer for (0..C) |i| {
        ka[i].free();
        va[i].free();
    };
    var d_slots = try t.upload(&slots);
    defer d_slots.free();
    var d_ends = try t.upload(&ends);
    defer d_ends.free();
    var d_po = try t.alloc(C * heads * parts * hd * 4);
    defer d_po.free();
    var d_pm = try t.alloc(C * heads * parts * 2 * 4);
    defer d_pm.free();
    var d_out_a = try t.alloc(C * heads * hd * 4);
    defer d_out_a.free();
    var d_out_b = try t.alloc(C * heads * hd * 4);
    defer d_out_b.free();

    const scale: f32 = @floatCast(1.0 / std.math.sqrt(@as(f64, @floatFromInt(hd))));
    try fnx_dec.sparseAttentionLanesBatchBf16(&t.on, ptr(?[*]const f32, d_q), d_slots.base(), null, key_stride, ptr(?[*]const i32, d_ends), null, ptr(?[*]f32, d_po), ptr(?[*]f32, d_pm), ptr(?[*]f32, d_out_a), C, heads, kvh, hd, scale, parts, st);
    for (0..C) |i| {
        try t.on.fn_sparse_attention(@ptrFromInt(d_q.base() + i * heads * hd * 4), @ptrFromInt(ka[i].base()), @ptrFromInt(va[i].base()), 2, null, key_stride, @ptrFromInt(d_ends.base() + i * 4), null, ptr(?[*]f32, d_po), ptr(?[*]f32, d_pm), @ptrFromInt(d_out_b.base() + i * heads * hd * 4), 1, heads, kvh, hd, cap, scale, parts, st);
    }
    try t.stream.synchronize();

    const oa = try rig.download(u32, d_out_a);
    defer gpa.free(oa);
    const ob = try rig.download(u32, d_out_b);
    defer gpa.free(ob);
    try std.testing.expectEqualSlices(u32, ob, oa);
}
