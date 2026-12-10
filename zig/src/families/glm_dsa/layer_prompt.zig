//! A layer for a prompt window's rows at once: projections and experts on the tensor units, MLA 16 rows at a time.
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const op = @import("../../core/exlr8_projection.zig");
const exl3_proj = @import("../../core/exl3_projection.zig");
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

/// Dense projection for prompt windows: uses M5 split-K NAX for small chunks (<= 32 rows) and M5 64-row NAX for large chunks.
fn promptDense(K: *const ly.Kernels, e: mtl.ComputeEncoder, x: Ref, k: *const gpu.Packed, g: gpu.Groups, y: Ref, rows: u32, x_stride: usize, y_stride: usize, y_f32: bool) !void {
    if (K.k.dense_m5_prompt != null and @import("sys").c.getenv("GLM_DENSE_LEGACY") == null) {
        if (rows <= 32) {
            var r0: u32 = 0;
            while (r0 < rows) : (r0 += R) {
                const n = @min(@as(u32, R), rows - r0);
                const x_sub: Ref = .{ .buf = x.buf, .off = x.off + @as(usize, r0) * x_stride * 4 };
                const y_sub: Ref = .{ .buf = y.buf, .off = y.off + @as(usize, r0) * y_stride * (if (y_f32) @as(usize, 4) else @as(usize, 2)) };
                try ly.projectDense(K, e, x_sub, k, g, y_sub, n, x_stride, y_stride, y_f32);
            }
            return;
        }
        kn.denseM5Prompt(&K.k, e, x, k.dense(g), y, rows, x_stride, y_stride, y_f32);
        return;
    }
    try pp.encodeDense(&K.pp, e, x, k.dense(g), y, rows, x_stride, y_stride, y_f32);
}

/// y = x times the linear over the window's rows: row-stored on the dense kernel, trellis rotated into `rot` first.
pub fn linear(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, l: pack.Linear, g: gpu.Groups, x: Ref, x_stride: usize, rot: Ref, y: Ref, y_stride: usize, rows: u32) !void {
    switch (l) {
        .rows => try promptDense(K, e, x, &L.k, g, y, rows, x_stride, y_stride, true),
        .trellis => |t| {
            try op.encodeRotate(&K.op, e, x, L.k.signs, L.k.halves, rot, .{ .rows = rows, .x_stride = @intCast(x_stride), .x_f32 = 1, .r_stride = t.in, .sign = t.sign, .scale = t.scale }, t.in / 128, 1, null);
            e.barrier();
            try pp.encode(&K.pp, e, rot, L.k.trellis(t), y, rows, t.in, y_stride, true, null);
        },
    }
}

/// Attention for the window's normed rows `x` (positions in `table`) into `out`; full layers list keys in q.keys.
pub fn attention(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, pos0: u32, table: mtl.Buffer, x: Ref, out: Ref) !void {
    const nh = c.localHeads();
    const a = L.w.attn;
    const hid = c.hidden;
    const t = ref(table);
    try promptDense(K, e, x, &L.k, L.groups[L_.x_g], ref(q.proj), rows, hid, wt.proj_width, true);
    e.barrier();
    const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = nh * c.qHead(), .kvb_bf16 = @intFromBool(a.kvb_bf16), .kv_fp8 = @intFromBool(L.kv_fp8), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
    var mp = ma;
    mp.q_stride = c.q_lora;
    kn.prep(&K.k, e, ref(q.proj), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(K.inv), t, mp, ref(q.q_resid), ref(L.cache));
    const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s.context, .proj_stride = wt.proj_width, .k_col = wt.wk_col, .w_col = wt.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s.context, .kv_fp8 = @intFromBool(L.kv_fp8), .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    if (L.w.full) kn.indexKey(&K.k, e, ref(q.proj), L.k.at(a.k_norm), L.k.at(a.k_bias), ref(K.inv), t, ia, ref(L.index_cache.?));
    e.barrier();
    try linear(K, L, e, a.q_b, L.groups[L_.q_b_g], ref(q.q_resid), c.q_lora, ref(q.rot), ref(q.qq), nh * c.qHead(), rows);
    if (L.w.full) try promptDense(K, e, ref(q.q_resid), &L.k, L.groups[L_.wq_b_g], ref(q.qidx), rows, c.q_lora, c.i_heads * c.i_dim, true);
    e.barrier();
    if (L.w.full) {
        var ik: u32 = 0;
        while (ik < rows) : (ik += R) {
            var iak = ia;
            iak.rows = @min(R, rows - ik);
            const tk: Ref = .{ .buf = table, .off = @as(usize, ik) * @sizeOf(kn.Row) };
            kn.indexTopk(&K.k, e, at(q.qidx, ik, c.i_heads * c.i_dim), at(q.proj, ik, wt.proj_width), ref(L.index_cache.?), tk, iak, ref(s.score), ref(K.inv), ref(q.keys), pos0 + ik + iak.rows - 1);
            e.barrier();
        }
    }
    if (rows >= 32 and K.k.mla_absorb_m5_bf16 != null and K.k.mla_attend_m5_nosplit_bf16 != null and @import("sys").c.getenv("GLM_MLA_LEGACY") == null) {
        kn.absorbPromptBf16(&K.k, e, ref(q.qq), L.k.bytes, t, ma, ref(q.qlat), ref(q.qrope), ref(K.inv));
        e.barrier();
        kn.attendPromptBf16(&K.k, e, ref(q.qlat), ref(q.qrope), t, ref(q.keys), ref(L.cache), ma, ref(q.olat));
        e.barrier();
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
    }
    try promptDense(K, e, ref(q.olat), &L.k, L.groups[L_.uv_g], ref(q.o), rows, nh * c.kv_lora, nh * c.v_dim, true);
    e.barrier();
    try linear(K, L, e, a.o, L.groups[L_.o_g], ref(q.o), nh * c.v_dim, ref(q.rot), out, hid, rows);
}

/// The dense MLP of the window's normed rows `x` into `out` (this Mac's gate and up rows, its down inputs).
pub fn denseMlp(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const m = L.w.mlp.dense;
    const n = c.localDense();
    try linear(K, L, e, m.gate, L.groups[L_.mlp_gate_g], x, c.hidden, ref(q.rot), ref(q.gu), 2 * n, rows);
    e.barrier();
    try linear(K, L, e, m.up, L.groups[L_.mlp_up_g], x, c.hidden, ref(q.rot), .{ .buf = q.gu, .off = n * 4 }, 2 * n, rows);
    e.barrier();
    kn.siluMul(&K.k, e, ref(q.gu), .{ .width = n, .x_stride = 2 * n, .y_stride = n }, ref(q.act), rows);
    e.barrier();
    try linear(K, L, e, m.down, L.groups[L_.mlp_down_g], ref(q.act), n, ref(q.rot), out, c.hidden, rows);
}

/// The router's logits for the window's rows at once, then each 16 rows' top-k and weights into q.pick and q.wts8.
pub fn route(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref) !void {
    const bias = switch (L.w.mlp) {
        .moe => |m| m.bias,
        .exl3_moe => |m| m.bias,
        .dense => unreachable,
    };
    try promptDense(K, e, x, &L.k, L.groups[L_.router_g], ref(q.logits), rows, c.hidden, c.experts, true);
    e.barrier();
    const r = s.route;
    var k: u32 = 0;
    while (k < rows) : (k += R) {
        kn.route_select(e, K.k.select, at(q.logits, k, c.experts), L.k.at(bias), c.routed_scale, @min(R, rows - k), .{ 0, c.experts }, kn.RouteOutputs(Ref){ .pick = at(q.pick, k, c.topk), .wts = at(q.wts8, k, c.topk), .ids = ref(r[2]), .members = ref(r[3]), .count = ref(r[4]), .mine = ref(r[5]), .theirs = ref(r[6]), .counts = ref(r[7]), .word = ref(r[8]) });
        e.barrier();
    }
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

/// EXL3 routed experts + shared expert for a prompt window (1..prompt_rows), using M5 NAX EXL3 in 16-row sub-chunks.
pub fn expertsExl3(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, out: Ref) !void {
    const exm = &(L.exl3 orelse return error.MissingGlmExperts);
    const hid = c.hidden;
    const inter = c.moe_inter;
    exm.useResources(e);

    // 1. Shared expert over all prompt rows at once on tensor units -> q.exl3_shared
    try promptDense(K, e, x, &L.k, L.groups[L_.mlp_gate_g], ref(q.gu), rows, hid, 2 * inter, true);
    try promptDense(K, e, x, &L.k, L.groups[L_.mlp_up_g], .{ .buf = q.gu, .off = inter * 4 }, rows, hid, 2 * inter, true);
    e.barrier();
    kn.siluMul(&K.k, e, ref(q.gu), .{ .width = inter, .x_stride = 2 * inter, .y_stride = inter }, ref(q.act), rows);
    e.barrier();
    try promptDense(K, e, ref(q.act), &L.k, L.groups[L_.mlp_down_g], ref(q.exl3_shared), rows, inter, hid, true);
    e.barrier();

    // 2. Fast M5 NAX EXL3 path: for >16 rows, group all prompt rows once (one expert weight read per 512-row chunk!)
    const use_m5 = exm.fast_m5 and K.k.exl3_gu2_m5 != null and c.experts <= 256 and @import("sys").c.getenv("GLM_EXL3_LEGACY") == null;
    if (use_m5 and rows > gpu.max_rows and K.k.exl3_gu2_m5_prompt != null) {
        const pairs: u32 = rows * c.topk;
        const gate_ref: Ref = .{ .buf = q.gu, .off = 0 };
        const up_ref: Ref = .{ .buf = q.gu, .off = @as(usize, gpu.prompt_rows) * c.topk * inter * 4 };
        const down_ref: Ref = .{ .buf = q.z, .off = 0 };

        kn.exl3GroupPrompt(&K.k, e, ref(q.pick), ref(s.exl3_counts), ref(q.exl3_members), ref(q.exl3_meta), .{
            .pairs = pairs,
            .cap = gpu.prompt_rows,
            .experts = c.experts,
            .gu_tiles = inter / 32,
            .down_tiles = hid / 32,
        });
        kn.exl3RotateInGu(&K.k, e, x, ref(q.pick), ref(exm.descs[0]), ref(exm.descs[1]), ref(q.exl3_rot_g), ref(q.exl3_rot_u), .{
            .k = hid,
            .pairs = pairs,
            .topk = c.topk,
        });
        e.barrier();
        kn.exl3MatmulGu2M5Prompt(&K.k, e, ref(q.exl3_rot_g), ref(q.exl3_rot_u), ref(exm.descs[0]), ref(exm.descs[1]), ref(s.exl3_counts), ref(q.exl3_members), q.exl3_meta, gate_ref, up_ref, .{
            .k = hid,
            .n = inter,
            .cap = gpu.prompt_rows,
            .experts = c.experts,
        });
        e.barrier();
        kn.exl3SwigluRot(&K.k, e, gate_ref, up_ref, ref(exm.descs[0]), ref(exm.descs[1]), ref(exm.descs[2]), ref(q.pick), ref(q.exl3_rot_d), .{
            .inter = inter,
            .pairs = pairs,
        });
        e.barrier();
        kn.exl3MatmulDownM5Prompt(&K.k, e, ref(q.exl3_rot_d), ref(exm.descs[2]), ref(s.exl3_counts), ref(q.exl3_members), q.exl3_meta, down_ref, .{
            .k = inter,
            .n = hid,
            .cap = gpu.prompt_rows,
            .experts = c.experts,
        });
        e.barrier();
        kn.exl3DownCombine(&K.k, e, down_ref, ref(exm.descs[2]), ref(q.pick), ref(q.wts8), ref(q.exl3_shared), out, .{
            .hidden = hid,
            .rows = rows,
            .topk = c.topk,
        });
        return;
    }
    if (use_m5) {
        var r0: u32 = 0;
        while (r0 < rows) : (r0 += gpu.max_rows) {
            const n = @min(@as(u32, gpu.max_rows), rows - r0);
            const pairs: u32 = n * c.topk;
            const x_sub: Ref = .{ .buf = x.buf, .off = x.off + @as(usize, r0) * hid * 4 };
            const out_sub: Ref = .{ .buf = out.buf, .off = out.off + @as(usize, r0) * hid * 4 };
            const sh_sub: Ref = .{ .buf = q.exl3_shared, .off = @as(usize, r0) * hid * 4 };
            const pick_off = @as(usize, r0) * c.topk * 4;
            const pick_sub: Ref = .{ .buf = q.pick, .off = pick_off };
            const wts_sub: Ref = .{ .buf = q.wts8, .off = pick_off };

            kn.exl3Group256(&K.k, e, pick_sub, ref(s.exl3_counts), ref(s.exl3_members), ref(s.exl3_meta), .{
                .pairs = pairs,
                .cap = gpu.max_rows,
                .experts = c.experts,
                .gu_tiles = inter / 32,
                .down_tiles = hid / 32,
            });
            kn.exl3RotateInGu(&K.k, e, x_sub, pick_sub, ref(exm.descs[0]), ref(exm.descs[1]), ref(s.exl3_rot_g), ref(s.exl3_rot_u), .{
                .k = hid,
                .pairs = pairs,
                .topk = c.topk,
            });
            e.barrier();
            kn.exl3MatmulGu2M5(&K.k, e, ref(s.exl3_rot_g), ref(s.exl3_rot_u), ref(exm.descs[0]), ref(exm.descs[1]), ref(s.exl3_counts), ref(s.exl3_members), s.exl3_meta, ref(s.exl3_gate), ref(s.exl3_up), .{
                .k = hid,
                .n = inter,
                .cap = gpu.max_rows,
                .experts = c.experts,
            }, n);
            e.barrier();
            kn.exl3SwigluRot(&K.k, e, ref(s.exl3_gate), ref(s.exl3_up), ref(exm.descs[0]), ref(exm.descs[1]), ref(exm.descs[2]), pick_sub, ref(s.exl3_rot_d), .{
                .inter = inter,
                .pairs = pairs,
            });
            e.barrier();
            kn.exl3MatmulDownM5(&K.k, e, ref(s.exl3_rot_d), ref(exm.descs[2]), ref(s.exl3_counts), ref(s.exl3_members), s.exl3_meta, ref(s.exl3_down), .{
                .k = inter,
                .n = hid,
                .cap = gpu.max_rows,
                .experts = c.experts,
            }, n);
            e.barrier();
            kn.exl3DownCombine(&K.k, e, ref(s.exl3_down), ref(exm.descs[2]), pick_sub, wts_sub, sh_sub, out_sub, .{
                .hidden = hid,
                .rows = n,
                .topk = c.topk,
            });
            e.barrier();
        }
        return;
    }

    // Legacy fallback: routed EXL3 experts in sub-chunks of exl3_prompt_chunk rows
    const scratch_view: exl3_proj.View = .{ .buffer = q.exl3_scratch };
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += gpu.exl3_prompt_chunk) {
        const n = @min(@as(u32, gpu.exl3_prompt_chunk), rows - r0);
        const count: usize = @as(usize, n) * c.topk;
        const x_sub: Ref = .{ .buf = x.buf, .off = x.off + @as(usize, r0) * hid * 4 };
        const out_sub: Ref = .{ .buf = out.buf, .off = out.off + @as(usize, r0) * hid * 4 };
        const sh_sub: Ref = .{ .buf = q.exl3_shared, .off = @as(usize, r0) * hid * 4 };
        const pick_off = @as(usize, r0) * c.topk * 4;
        const pick_view: exl3_proj.View = .{ .buffer = q.pick, .offset = pick_off };
        const wts_sub: Ref = .{ .buf = q.wts8, .off = pick_off };

        kn.f32ToBf16(&K.k, e, x_sub, .{ .width = hid, .x_stride = hid, .y_stride = hid }, ref(q.exl3_x_bf16), n);
        e.barrier();
        try exl3_proj.encodeIndexedRoute32(&K.exl3, e, exm.gate(), .{ .buffer = q.exl3_x_bf16 }, .{ .buffer = q.exl3_gate }, scratch_view, .{
            .count = count,
            .x_stride = hid,
            .y_stride = inter,
            .output = .f32,
            .routes = .{ .ids = pick_view, .repeat = c.topk },
        });
        try exl3_proj.encodeIndexedRoute32(&K.exl3, e, exm.up(), .{ .buffer = q.exl3_x_bf16 }, .{ .buffer = q.exl3_up }, scratch_view, .{
            .count = count,
            .x_stride = hid,
            .y_stride = inter,
            .output = .f32,
            .routes = .{ .ids = pick_view, .repeat = c.topk },
        });
        kn.exl3SiluMulBf16(&K.k, e, ref(q.exl3_gate), ref(q.exl3_up), .{ .width = inter, .x_stride = inter, .y_stride = inter }, ref(q.exl3_act_bf16), @intCast(count));
        e.barrier();
        try exl3_proj.encodeIndexedRoute32(&K.exl3, e, exm.down(), .{ .buffer = q.exl3_act_bf16 }, .{ .buffer = q.exl3_down }, scratch_view, .{
            .count = count,
            .x_stride = inter,
            .y_stride = hid,
            .output = .f32,
            .routes = .{ .ids = pick_view, .repeat = 1 },
        });
        kn.exl3Combine(&K.k, e, ref(q.exl3_down), wts_sub, sh_sub, .{ .width = hid, .x_stride = hid, .y_stride = hid, .parts = c.topk }, out_sub, n);
        e.barrier();
    }
}
