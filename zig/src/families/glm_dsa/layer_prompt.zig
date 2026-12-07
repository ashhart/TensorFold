//! A layer for a prompt window's rows at once: projections and experts on the tensor units, MLA 16 rows at a time.
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const op = @import("../../core/exlr8_projection.zig");
const tf5m = @import("../../core/tfq5_metal.zig");
const cfg = @import("config.zig");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const wt = @import("weights.zig");
const pp = ly.pp;
const pack = ex.pack;
const Ref = kn.Ref;
const L_ = ly.Layer;
const R = gpu.max_rows;

fn ref(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

fn at(b: mtl.Buffer, row: u32, width: usize) Ref {
    return .{ .buf = b, .off = @as(usize, row) * width * 4 };
}

/// y = x times the linear over the window's rows: row-stored on the dense kernel, trellis rotated into `rot` first.
pub fn linear(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, l: pack.Linear, g: gpu.Groups, x: Ref, x_stride: usize, rot: Ref, y: Ref, y_stride: usize, rows: u32) !void {
    switch (l) {
        .rows => try pp.encodeDense(&K.pp, e, x, L.k.dense(g), y, rows, x_stride, y_stride, true),
        .trellis => |t| {
            try op.encodeRotate(&K.op, e, x, L.k.signs, L.k.halves, rot, .{ .rows = rows, .x_stride = @intCast(x_stride), .x_f32 = 1, .r_stride = t.in, .sign = t.sign, .scale = t.scale }, t.in / 128, 1, null);
            e.barrier();
            try pp.encode(&K.pp, e, rot, L.k.trellis(t), y, rows, t.in, y_stride, true, null);
        },
    }
}

/// 120-TFLOPS Metal 4 matmul2d linear for `.rows` when `q.w_bf16` is available (reuses `rot` for `x_bf16`).
pub fn linearM4(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, l: pack.Linear, g: gpu.Groups, x: Ref, x_stride: usize, y: Ref, y_stride: usize, rows: u32) !void {
    if (l == .rows) {
        if (q.w_bf16) |wb| {
            return pp.encodeDenseM4(&K.pp, e, x, L.k.dense(g), y, ref(q.rot), ref(wb), rows, x_stride, y_stride, true);
        }
    }
    return linear(K, L, e, l, g, x, x_stride, ref(q.rot), y, y_stride, rows);
}

/// Attention for the window's normed rows `x` (positions in `table`) into `out`; full layers list keys in q.keys.
pub fn attention(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, pos0: u32, table: mtl.Buffer, x: Ref, out: Ref) !void {
    const nh = c.localHeads();
    const a = L.w.attn;
    const hid = c.hidden;
    const t = ref(table);
    if (q.w_bf16) |wb| {
        try pp.encodeDenseM4(&K.pp, e, x, L.k.dense(L.groups[L_.x_g]), ref(q.proj), ref(q.rot), ref(wb), rows, hid, wt.proj_width, true);
    } else {
        try pp.encodeDense(&K.pp, e, x, L.k.dense(L.groups[L_.x_g]), ref(q.proj), rows, hid, wt.proj_width, true);
    }
    e.barrier();
    const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = nh * c.qHead(), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
    var mp = ma;
    mp.q_stride = c.q_lora;
    kn.prep(&K.k, e, ref(q.proj), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(K.inv), t, mp, ref(q.q_resid), ref(L.cache));
    const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s.context, .proj_stride = wt.proj_width, .k_col = wt.wk_col, .w_col = wt.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s.context, .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    if (L.w.full) kn.indexKey(&K.k, e, ref(q.proj), L.k.at(a.k_norm), L.k.at(a.k_bias), ref(K.inv), t, ia, ref(L.index_cache.?));
    e.barrier();
    const last_pos = pos0 + rows - 1;
    const tg_qb = L.k.dense(L.groups[L_.q_b_g]);
    const w_qb_bytes = @as(usize, tg_qb.m4_outs) * @as(usize, tg_qb.m4_ins) * 2;
    const w_uk_bytes = @as(usize, nh) * c.kv_lora * c.nope * 2;
    const use_abs_m4 = if (q.w_bf16) |wb|
        (c.fast_prefill and K.k.has_nax) and a.q_b == .rows and c.nope == 192 and c.kv_lora == 512 and
            pp.m4Ready(&K.pp, tg_qb, ref(q.rot), ref(wb), rows) and (w_qb_bytes + w_uk_bytes <= wb.length())
    else
        false;

    if (use_abs_m4) {
        const wb = q.w_bf16.?;
        const qb_i8 = pp.m4I8Ready(&K.pp, tg_qb, ref(q.rot), ref(wb), rows);
        // Overlap q_b prep + W_uk transpose-dequant (+ optional indexer wq_b).
        if (qb_i8) {
            pp.encodeDenseM4I8Prep(&K.pp, e, ref(q.q_resid), tg_qb, ref(q.rot), ref(wb), rows, c.q_lora, true);
        } else {
            pp.encodeDenseM4Prep(&K.pp, e, ref(q.q_resid), tg_qb, ref(q.rot), ref(wb), rows, c.q_lora, true);
        }
        kn.dequantUkBf16(&K.k, e, L.k.bytes, ma, .{ .buf = wb, .off = w_qb_bytes });
        if (L.w.full and last_pos >= 2048) {
            const sp0: u32 = if (pos0 < 2048) 2048 - pos0 else 0;
            try pp.encodeDense(&K.pp, e, at(q.q_resid, sp0, c.q_lora), L.k.dense(L.groups[L_.wq_b_g]), at(q.qidx, sp0, c.i_heads * c.i_dim), rows - sp0, c.q_lora, c.i_heads * c.i_dim, true);
        }
        e.barrier();
        // q_b writes bf16 directly into q.qq (half write traffic!) concurrently with optional indexer topk.
        if (qb_i8) {
            pp.encodeDenseM4I8Run(&K.pp, e, tg_qb, ref(q.rot), ref(wb), ref(q.qq), rows, nh * c.qHead(), false);
        } else {
            pp.encodeDenseM4Run(&K.pp, e, tg_qb, ref(q.rot), ref(wb), ref(q.qq), rows, nh * c.qHead(), false);
        }
        if (L.w.full and last_pos >= 2048) kn.indexTopk(&K.k, e, ref(q.qidx), ref(q.proj), ref(L.index_cache.?), t, ia, ref(q.score), ref(K.inv), ref(q.keys), last_pos);
        e.barrier();
        kn.absorbM4(&K.k, e, ref(q.qq), .{ .buf = wb, .off = w_qb_bytes }, t, ma, ref(q.z), ref(K.inv));
        e.barrier();
    } else {
        try linearM4(K, L, q, e, a.q_b, L.groups[L_.q_b_g], ref(q.q_resid), c.q_lora, ref(q.qq), nh * c.qHead(), rows);
        if (L.w.full and (!c.fast_prefill or last_pos >= 2048)) try pp.encodeDense(&K.pp, e, ref(q.q_resid), L.k.dense(L.groups[L_.wq_b_g]), ref(q.qidx), rows, c.q_lora, c.i_heads * c.i_dim, true);
        e.barrier();
        if (L.w.full and (!(c.fast_prefill and K.k.has_nax) or last_pos >= 2048)) {
            kn.indexTopk(&K.k, e, ref(q.qidx), ref(q.proj), ref(L.index_cache.?), t, ia, ref(q.score), ref(K.inv), ref(q.keys), last_pos);
            e.barrier();
        }
        if ((c.fast_prefill and K.k.has_nax)) {
            kn.absorbNax(&K.k, e, ref(q.qq), L.k.bytes, t, ma, ref(q.z), ref(q.arot), ref(K.inv));
            e.barrier();
        }
    }

    if ((c.fast_prefill and K.k.has_nax)) {
        if (last_pos >= 768 and last_pos < 2048 and (nh % 32 == 0)) {
            kn.attendM4(&K.k, e, ref(q.z), t, ref(L.cache), ma, ref(q.olat));
        } else if (pos0 < 2048 and last_pos >= 2048 and (2048 - pos0) >= 512 and (nh % 32 == 0)) {
            // Concurrent split: Metal 4 causal FlashMLA on pos < 2048 || bank-free sparse NAX on pos >= 2048!
            const n_dense: u32 = 2048 - pos0;
            kn.attendM4Range(&K.k, e, ref(q.z), t, ref(L.cache), ma, ref(q.olat), 0, n_dense);
            kn.attendNaxRange(&K.k, e, ref(q.z), ref(q.arot), t, ref(q.keys), ref(L.cache), ma, ref(q.olat), n_dense, rows - n_dense);
        } else {
            kn.attendNax(&K.k, e, ref(q.z), ref(q.arot), t, ref(q.keys), ref(L.cache), ma, ref(q.olat));
        }
        // Dequant W_uv (16 MiB) into q.w_bf16 + 0 concurrently with FlashMLA!
        const wb = q.w_bf16.?;
        kn.dequantUvBf16(&K.k, e, L.k.bytes, ma, ref(wb));
        e.barrier();
        const w_uv_bytes = @as(usize, nh) * c.v_dim * c.kv_lora * 2;
        const to_proj = L.k.dense(L.groups[L_.o_g]);
        const direct_o_i8 = a.o == .rows and pp.m4I8Ready(&K.pp, to_proj, ref(q.rot), .{ .buf = wb, .off = w_uv_bytes }, rows);
        const direct_o_m4 = a.o == .rows and pp.m4Ready(&K.pp, to_proj, ref(q.rot), .{ .buf = wb, .off = w_uv_bytes }, rows);
        if (direct_o_i8) {
            // Overlap uvM4 (writes bf16 into q.o) + W_o int8 dequant -> fast bf16->i8 cast -> 240-TOPS INT8 o_proj!
            kn.uvM4(&K.k, e, ref(q.olat), ref(wb), ma, ref(q.o), false);
            pp.encodeDenseM4I8Prep(&K.pp, e, ref(q.o), to_proj, ref(q.rot), .{ .buf = wb, .off = w_uv_bytes }, rows, nh * c.v_dim, false);
            e.barrier();
            pp.encodeDenseM4I8CastX(&K.pp, e, ref(q.o), to_proj, ref(q.rot), rows, nh * c.v_dim, true);
            e.barrier();
            pp.encodeDenseM4I8Run(&K.pp, e, to_proj, ref(q.rot), .{ .buf = wb, .off = w_uv_bytes }, out, rows, hid, true);
        } else if (direct_o_m4) {
            // Zero-TG uvM4 writes bf16 directly into q.rot while W_o dequants concurrently -> o_proj skips cast_bf16!
            kn.uvM4(&K.k, e, ref(q.olat), ref(wb), ma, ref(q.rot), false);
            pp.encodeDenseM4Prep(&K.pp, e, ref(q.o), to_proj, ref(q.rot), .{ .buf = wb, .off = w_uv_bytes }, rows, nh * c.v_dim, false);
            e.barrier();
            pp.encodeDenseM4Run(&K.pp, e, to_proj, ref(q.rot), .{ .buf = wb, .off = w_uv_bytes }, out, rows, hid, true);
        } else {
            kn.uvM4(&K.k, e, ref(q.olat), ref(wb), ma, ref(q.o), true);
            e.barrier();
            try linearM4(K, L, q, e, a.o, L.groups[L_.o_g], ref(q.o), nh * c.v_dim, out, hid, rows);
        }
    } else {
        var k: u32 = 0;
        while (k < rows) : (k += R) {
            var mk = ma;
            mk.rows = @min(R, rows - k);
            const tk: Ref = .{ .buf = table, .off = @as(usize, k) * @sizeOf(kn.Row) };
            kn.absorb(&K.k, e, at(q.qq, k, nh * c.qHead()), L.k.bytes, tk, mk, ref(s.qlat), ref(s.qrope), ref(K.inv));
            e.barrier();
            kn.attend(&K.k, e, ref(s.qlat), ref(s.qrope), tk, ref(q.keys), ref(L.cache), mk, ref(s.partial), at(q.olat, k, nh * c.kv_lora));
            e.barrier();
        }
        try pp.encodeDense(&K.pp, e, ref(q.olat), L.k.dense(L.groups[L_.uv_g]), ref(q.o), rows, nh * c.kv_lora, nh * c.v_dim, true);
        e.barrier();
        try linearM4(K, L, q, e, a.o, L.groups[L_.o_g], ref(q.o), nh * c.v_dim, out, hid, rows);
    }
}

/// The dense MLP of the window's normed rows `x` into `out` (this Mac's gate and up rows, its down inputs).
pub fn denseMlp(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const m = L.w.mlp.dense;
    const n = c.localDense();
    try linearM4(K, L, q, e, m.gate, L.groups[L_.gate_g], x, c.hidden, ref(q.gu), 2 * n, rows);
    if (m.gate == .trellis or m.up == .trellis or q.w_bf16 != null) e.barrier();
    try linearM4(K, L, q, e, m.up, L.groups[L_.up_g], x, c.hidden, .{ .buf = q.gu, .off = n * 4 }, 2 * n, rows);
    e.barrier();
    kn.siluMul(&K.k, e, ref(q.gu), .{ .width = n, .x_stride = 2 * n, .y_stride = n }, ref(q.act), rows);
    e.barrier();
    try linearM4(K, L, q, e, m.down, L.groups[L_.down_g], ref(q.act), n, out, c.hidden, rows);
}

/// The router's logits for the window's rows at once, then one-dispatch top-k and weights into q.pick and q.wts8.
pub fn route(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref) !void {
    if (!c.fast_prefill) {
        const m = L.w.mlp.moe;
        try pp.encodeDense(&K.pp, e, x, L.k.dense(L.groups[L_.router_g]), ref(q.logits), rows, c.hidden, c.experts, true);
        e.barrier();
        const r = s.route;
        var k: u32 = 0;
        while (k < rows) : (k += R) {
            kn.route_select(e, K.k.select, at(q.logits, k, c.experts), L.k.at(m.bias), c.routed_scale, @min(R, rows - k), .{ 0, c.experts }, kn.RouteOutputs(Ref){ .pick = at(q.pick, k, c.topk), .wts = at(q.wts8, k, c.topk), .ids = ref(r[2]), .members = ref(r[3]), .count = ref(r[4]), .mine = ref(r[5]), .theirs = ref(r[6]), .counts = ref(r[7]), .word = ref(r[8]) });
            e.barrier();
        }
        return;
    }
    const m = L.w.mlp.moe;
    try pp.encodeDense(&K.pp, e, x, L.k.dense(L.groups[L_.router_g]), ref(q.logits), rows, c.hidden, c.experts, true);
    e.barrier();
    kn.route_select_prompt(e, K.k.select_prompt, ref(q.logits), L.k.at(m.bias), c.routed_scale, rows, ref(q.pick), ref(q.wts8));
    e.barrier();
}

/// The window's experts of normed rows `x` into `out` from q's picks: tiles decoded once for 32 rows (bf16 rows).
pub fn experts(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const m = L.w.mlp.moe;
    const hid = c.hidden;
    const loc = c.localHalves() * 128;
    kn.moeJobsPrompt(&K.k, e, ref(q.pick), ref(q.wts8), .{ .buf = L.desc.? }, .{ .rows = rows, .halves = c.localHalves(), .topk = c.topk, .slots = gpu.slots, .gu_cap = q.gu_cap, .experts = c.experts }, ref(q.jobs), ref(q.members), ref(q.wts), ref(q.sv), ref(q.suh), ref(q.dispatch));
    try op.encodeRotate(&K.op, e, x, L.k.signs, L.k.halves, ref(q.rot), .{ .rows = rows, .x_stride = hid, .x_f32 = 1, .r_stride = hid, .sign = m.signs }, hid / 128, 1, null);
    e.barrier();
    const t: op.Tables = .{ .weights = L.k.bytes, .bases = L.k.bases, .halves = L.k.halves, .signs = L.k.signs, .jobs = q.jobs, .count = 0 };
    pp.encodeIndirect(&K.pp, e, ref(q.rot), t, ref(q.gu), hid, 2 * loc, true, ref(q.members), ref(q.dispatch));
    e.barrier();
    kn.siluMul(&K.k, e, ref(q.gu), .{ .width = loc, .x_stride = 2 * loc, .y_stride = loc }, ref(q.act), rows * gpu.slots);
    e.barrier();
    try op.encodeRotate(&K.op, e, ref(q.act), L.k.signs, L.k.halves, ref(q.arot), .{ .rows = rows, .x_stride = gpu.slots * loc, .x_f32 = 1, .r_stride = gpu.slots * loc, .slot_cols = loc, .scales = 1, .row_slots = gpu.slots }, loc / 128, gpu.slots, ref(q.suh));
    e.barrier();
    var td = t;
    td.jobs_off = @as(usize, q.gu_cap) * @sizeOf(ex.job.Job);
    pp.encodeIndirect(&K.pp, e, ref(q.arot), td, ref(q.z), loc, hid, true, ref(q.members), .{ .buf = q.dispatch, .off = 16 });
    e.barrier();
    try op.encodeCombine(&K.op, e, ref(q.z), ref(q.wts), ref(q.sv), L.k.halves, L.k.signs, out, .{ .rows = rows, .slots = gpu.slots, .z_stride = gpu.slots * hid, .y_stride = hid, .y_f32 = 1, .sign = m.signs + hid, .z_slot = hid, .per_row = 1 }, hid / 128);
}

/// Overlapped router + shared expert (120-TFLOPS Metal 4 matmul2d) + GPU-grouped BM=32/64 Metal 4 TFQ5 routed experts.
pub fn moeTfq5(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const om = &(L.tfq5 orelse return error.MissingGlmExperts);
    const m = L.w.mlp.moe;
    const hid = c.hidden;
    const sh_n = c.localHalves() * 128;
    const sc: ly.tf5f.PromptScratch = .{
        .meta = .{ .buf = q.members },
        .tiles = .{ .buf = q.jobs },
        .dispatch = .{ .buf = q.dispatch },
        .xrot_dn = .{ .buf = q.z },
        .gu = .{ .buf = q.gu },
        .act_rot = .{ .buf = q.act },
    };
    // Wave A: router + concurrent sh_gate & sh_up (single X cast, side-by-side W dequant -> concurrent matmul2d!).
    const tg_sh = L.k.dense(L.groups[L_.gate_g]);
    const tu_sh = L.k.dense(L.groups[L_.up_g]);
    const td_sh = L.k.dense(L.groups[L_.down_g]);
    const tr_sh = L.k.dense(L.groups[L_.router_g]);
    const w0_bytes = @as(usize, tg_sh.m4_outs) * @as(usize, tg_sh.m4_ins) * 2;
    const w1_bytes = @as(usize, tu_sh.m4_outs) * @as(usize, tu_sh.m4_ins) * 2;
    const m4_pair = if (q.w_bf16) |wb|
        m.sh_gate.? == .rows and m.sh_up.? == .rows and
            pp.m4Ready(&K.pp, tg_sh, ref(q.rot), ref(wb), rows) and
            pp.m4Ready(&K.pp, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, rows)
    else
        false;
    var sh_down_done = false;
    if (m4_pair) {
        const wb = q.w_bf16.?;
        const sh_i8 = pp.m4I8Ready(&K.pp, tg_sh, ref(q.rot), ref(wb), rows) and pp.m4I8Ready(&K.pp, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, rows);
        const router_m4 = pp.m4Ready(&K.pp, tr_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes + w1_bytes }, rows);
        const sh_down_i8 = m.sh_down.? == .rows and pp.m4I8Ready(&K.pp, td_sh, ref(q.rot), ref(wb), rows);
        const sh_down_m4 = m.sh_down.? == .rows and pp.m4Ready(&K.pp, td_sh, ref(q.rot), ref(wb), rows);
        if (sh_i8) {
            const router_i8 = pp.m4I8Ready(&K.pp, tr_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes + w1_bytes }, rows);
            if (router_i8) {
                pp.encodeDenseM4I8Prep(&K.pp, e, x, tg_sh, ref(q.rot), ref(wb), rows, hid, true);
                pp.encodeDenseM4I8Prep(&K.pp, e, x, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, rows, hid, false);
                pp.encodeDenseM4I8Prep(&K.pp, e, x, tr_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes + w1_bytes }, rows, hid, false);
                e.barrier();
                pp.encodeDenseM4I8Run(&K.pp, e, tr_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes + w1_bytes }, ref(q.logits), rows, c.experts, true);
                pp.encodeDenseM4I8Run(&K.pp, e, tg_sh, ref(q.rot), ref(wb), ref(q.gu), rows, 2 * sh_n, true);
                pp.encodeDenseM4I8Run(&K.pp, e, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, .{ .buf = q.gu, .off = sh_n * 4 }, rows, 2 * sh_n, true);
                e.barrier();
                kn.route_select_prompt(e, K.k.select_prompt, ref(q.logits), L.k.at(m.bias), c.routed_scale, rows, ref(q.pick), ref(q.wts8));
                kn.siluMul(&K.k, e, ref(q.gu), .{ .width = sh_n, .x_stride = 2 * sh_n, .y_stride = sh_n }, ref(q.arot), rows);
            } else {
                try pp.encodeDense(&K.pp, e, x, tr_sh, ref(q.logits), rows, hid, c.experts, true);
                pp.encodeDenseM4I8Prep(&K.pp, e, x, tg_sh, ref(q.rot), ref(wb), rows, hid, true);
                pp.encodeDenseM4I8Prep(&K.pp, e, x, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, rows, hid, false);
                e.barrier();
                kn.route_select_prompt(e, K.k.select_prompt, ref(q.logits), L.k.at(m.bias), c.routed_scale, rows, ref(q.pick), ref(q.wts8));
                pp.encodeDenseM4I8Run(&K.pp, e, tg_sh, ref(q.rot), ref(wb), ref(q.gu), rows, 2 * sh_n, true);
                pp.encodeDenseM4I8Run(&K.pp, e, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, .{ .buf = q.gu, .off = sh_n * 4 }, rows, 2 * sh_n, true);
                e.barrier();
                kn.siluMul(&K.k, e, ref(q.gu), .{ .width = sh_n, .x_stride = 2 * sh_n, .y_stride = sh_n }, ref(q.arot), rows);
            }
            if (sh_down_i8) pp.encodeDenseM4I8Prep(&K.pp, e, ref(q.arot), td_sh, ref(q.rot), ref(wb), rows, sh_n, false);
            e.barrier();
            const picks: ly.tf5f.Ref = if (c.ranks > 1) blk: {
                tf5m.encodeOwnPicks(&K.tfq5_moe, e, .{ .buf = q.pick }, .{ .buf = q.sv }, rows * c.topk, om.layer.expert_first, om.layer.num_experts);
                e.barrier();
                break :blk .{ .buf = q.sv };
            } else .{ .buf = q.pick };
            if (sh_down_i8) {
                try ly.tf5f.encodePromptNaxBin(&K.tfq5_fast, e, om.layer, picks, c.topk, sc, rows, c.topk);
                pp.encodeDenseM4I8CastX(&K.pp, e, ref(q.arot), td_sh, ref(q.rot), rows, sh_n, false);
                e.barrier();
                ly.tf5f.encodePromptNaxGather(&K.tfq5_fast, e, om.layer, .{ .buf = x.buf, .off = x.off }, hid, sc, rows, c.topk);
                pp.encodeDenseM4I8Run(&K.pp, e, td_sh, ref(q.rot), ref(wb), out, rows, hid, true);
                e.barrier();
                sh_down_done = true;
            } else {
                try ly.tf5f.encodePromptNaxPrep(&K.tfq5_fast, e, om.layer, .{ .buf = x.buf, .off = x.off }, hid, picks, c.topk, sc, rows, c.topk);
                e.barrier();
            }
            if (!sh_down_done) try linearM4(K, L, q, e, m.sh_down.?, L.groups[L_.down_g], ref(q.arot), sh_n, out, hid, rows);
            return ly.tf5f.encodePromptNaxBody(&K.tfq5_fast, e, om.layer, .{ .buf = q.wts8 }, .{ .buf = out.buf, .off = out.off }, sc, rows, c.topk, .swiglu_plain, 0.0, 0.0, true);
        } else if (router_m4) {
            pp.encodeDenseM4Prep(&K.pp, e, x, tg_sh, ref(q.rot), ref(wb), rows, hid, true);
            pp.encodeDenseM4Prep(&K.pp, e, x, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, rows, hid, false);
            pp.encodeDenseM4Prep(&K.pp, e, x, tr_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes + w1_bytes }, rows, hid, false);
            e.barrier();
            pp.encodeDenseM4Run(&K.pp, e, tr_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes + w1_bytes }, ref(q.logits), rows, c.experts, true);
            pp.encodeDenseM4Run(&K.pp, e, tg_sh, ref(q.rot), ref(wb), ref(q.gu), rows, 2 * sh_n, true);
            pp.encodeDenseM4Run(&K.pp, e, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, .{ .buf = q.gu, .off = sh_n * 4 }, rows, 2 * sh_n, true);
            e.barrier();
            kn.route_select_prompt(e, K.k.select_prompt, ref(q.logits), L.k.at(m.bias), c.routed_scale, rows, ref(q.pick), ref(q.wts8));
            kn.siluMul(&K.k, e, ref(q.gu), .{ .width = sh_n, .x_stride = 2 * sh_n, .y_stride = sh_n }, ref(q.arot), rows);
            // Overlap sh_down weight dequant with route_select + siluMul (q.w_bf16 is free after barrier!).
            if (sh_down_m4) pp.encodeDenseM4Prep(&K.pp, e, ref(q.arot), td_sh, ref(q.rot), ref(wb), rows, sh_n, false);
            e.barrier();
            // Wave B: overlap sh_down cast_x with bin_prompt, and sh_down matmul2d with gather_fwht_prompt!
            const picks: ly.tf5f.Ref = if (c.ranks > 1) blk: {
                tf5m.encodeOwnPicks(&K.tfq5_moe, e, .{ .buf = q.pick }, .{ .buf = q.sv }, rows * c.topk, om.layer.expert_first, om.layer.num_experts);
                e.barrier();
                break :blk .{ .buf = q.sv };
            } else .{ .buf = q.pick };
            if (sh_down_m4) {
                try ly.tf5f.encodePromptNaxBin(&K.tfq5_fast, e, om.layer, picks, c.topk, sc, rows, c.topk);
                pp.encodeDenseM4CastX(&K.pp, e, ref(q.arot), td_sh, ref(q.rot), rows, sh_n);
                e.barrier();
                ly.tf5f.encodePromptNaxGather(&K.tfq5_fast, e, om.layer, .{ .buf = x.buf, .off = x.off }, hid, sc, rows, c.topk);
                pp.encodeDenseM4Run(&K.pp, e, td_sh, ref(q.rot), ref(wb), out, rows, hid, true);
                e.barrier();
                sh_down_done = true;
            } else {
                try ly.tf5f.encodePromptNaxPrep(&K.tfq5_fast, e, om.layer, .{ .buf = x.buf, .off = x.off }, hid, picks, c.topk, sc, rows, c.topk);
                e.barrier();
            }
            if (!sh_down_done) try linearM4(K, L, q, e, m.sh_down.?, L.groups[L_.down_g], ref(q.arot), sh_n, out, hid, rows);
            return ly.tf5f.encodePromptNaxBody(&K.tfq5_fast, e, om.layer, .{ .buf = q.wts8 }, .{ .buf = out.buf, .off = out.off }, sc, rows, c.topk, .swiglu_plain, 0.0, 0.0, true);
        } else {
            try pp.encodeDense(&K.pp, e, x, tr_sh, ref(q.logits), rows, hid, c.experts, true);
            pp.encodeDenseM4Prep(&K.pp, e, x, tg_sh, ref(q.rot), ref(wb), rows, hid, true);
            pp.encodeDenseM4Prep(&K.pp, e, x, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, rows, hid, false);
            e.barrier();
            kn.route_select_prompt(e, K.k.select_prompt, ref(q.logits), L.k.at(m.bias), c.routed_scale, rows, ref(q.pick), ref(q.wts8));
            pp.encodeDenseM4Run(&K.pp, e, tg_sh, ref(q.rot), ref(wb), ref(q.gu), rows, 2 * sh_n, true);
            pp.encodeDenseM4Run(&K.pp, e, tu_sh, ref(q.rot), .{ .buf = wb, .off = w0_bytes }, .{ .buf = q.gu, .off = sh_n * 4 }, rows, 2 * sh_n, true);
            e.barrier();
            kn.siluMul(&K.k, e, ref(q.gu), .{ .width = sh_n, .x_stride = 2 * sh_n, .y_stride = sh_n }, ref(q.arot), rows);
        }
    } else {
        try pp.encodeDense(&K.pp, e, x, tr_sh, ref(q.logits), rows, hid, c.experts, true);
        try linearM4(K, L, q, e, m.sh_gate.?, L.groups[L_.gate_g], x, hid, ref(q.gu), 2 * sh_n, rows);
        e.barrier();
        kn.route_select_prompt(e, K.k.select_prompt, ref(q.logits), L.k.at(m.bias), c.routed_scale, rows, ref(q.pick), ref(q.wts8));
        try linearM4(K, L, q, e, m.sh_up.?, L.groups[L_.up_g], x, hid, .{ .buf = q.gu, .off = sh_n * 4 }, 2 * sh_n, rows);
        e.barrier();
        kn.siluMul(&K.k, e, ref(q.gu), .{ .width = sh_n, .x_stride = 2 * sh_n, .y_stride = sh_n }, ref(q.arot), rows);
    }
    // Wave B: own_picks (if EP) + bin_prompt + gather_fwht_prompt.
    const picks: ly.tf5f.Ref = if (c.ranks > 1) blk: {
        tf5m.encodeOwnPicks(&K.tfq5_moe, e, .{ .buf = q.pick }, .{ .buf = q.sv }, rows * c.topk, om.layer.expert_first, om.layer.num_experts);
        e.barrier();
        break :blk .{ .buf = q.sv };
    } else .{ .buf = q.pick };
    try ly.tf5f.encodePromptNaxPrep(&K.tfq5_fast, e, om.layer, .{ .buf = x.buf, .off = x.off }, hid, picks, c.topk, sc, rows, c.topk);
    e.barrier();
    // Wave C: sh_down (q.arot -> out via q.rot/q.w_bf16) runs concurrently with BM=32/64 Metal 4 nax_gu!
    try linearM4(K, L, q, e, m.sh_down.?, L.groups[L_.down_g], ref(q.arot), sh_n, out, hid, rows);
    try ly.tf5f.encodePromptNaxBody(&K.tfq5_fast, e, om.layer, .{ .buf = q.wts8 }, .{ .buf = out.buf, .off = out.off }, sc, rows, c.topk, .swiglu_plain, 0.0, 0.0, true);
}

/// GPU-grouped BM=64 NAX TFQ5 routed experts + native FP8/BF16 shared expert into `out` for a prompt window.
pub fn expertsTfq5(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const om = &(L.tfq5 orelse return error.MissingGlmExperts);
    const m = L.w.mlp.moe;
    const hid = c.hidden;
    const sh_n = c.localHalves() * 128;
    const sc: ly.tf5f.PromptScratch = .{
        .meta = .{ .buf = q.members },
        .tiles = .{ .buf = q.jobs },
        .dispatch = .{ .buf = q.dispatch },
        .xrot_dn = .{ .buf = q.z },
        .gu = .{ .buf = q.gu },
        .act_rot = .{ .buf = q.act },
    };
    const picks: ly.tf5f.Ref = if (c.ranks > 1) blk: {
        tf5m.encodeOwnPicks(&K.tfq5_moe, e, .{ .buf = q.pick }, .{ .buf = q.sv }, rows * c.topk, om.layer.expert_first, om.layer.num_experts);
        e.barrier();
        break :blk .{ .buf = q.sv };
    } else .{ .buf = q.pick };
    try linear(K, L, e, m.sh_gate.?, L.groups[L_.gate_g], x, hid, ref(q.rot), ref(q.rot), 2 * sh_n, rows);
    try linear(K, L, e, m.sh_up.?, L.groups[L_.up_g], x, hid, ref(q.rot), .{ .buf = q.rot, .off = sh_n * 4 }, 2 * sh_n, rows);
    e.barrier();
    kn.siluMul(&K.k, e, ref(q.rot), .{ .width = sh_n, .x_stride = 2 * sh_n, .y_stride = sh_n }, ref(q.arot), rows);
    try ly.tf5f.encodePromptNaxPrep(&K.tfq5_fast, e, om.layer, .{ .buf = x.buf, .off = x.off }, hid, picks, c.topk, sc, rows, c.topk);
    e.barrier();
    try linear(K, L, e, m.sh_down.?, L.groups[L_.down_g], ref(q.arot), sh_n, ref(q.rot), out, hid, rows);
    try ly.tf5f.encodePromptNaxBody(&K.tfq5_fast, e, om.layer, .{ .buf = q.wts8 }, .{ .buf = out.buf, .off = out.off }, sc, rows, c.topk, .swiglu_plain, 0.0, 0.0, true);
}
