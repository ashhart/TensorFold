//! A layer for a prompt window's rows at once: projections and experts on the tensor units, MLA 16 rows at a time.
const mtl = @import("metal");
const ex = @import("../../core/exlr8.zig");
const op = @import("../../core/exlr8_projection.zig");
const cfg = @import("config.zig");
const kn = @import("kernels.zig");
const gpu = @import("gpu.zig");
const ly = @import("layer.zig");
const wt = @import("weights.zig");
const amx_mod = @import("amx_prefill.zig");
const pp = ly.pp;
const pack = ex.pack;
const Ref = kn.Ref;
const L_ = ly.Layer;

fn bind(e: mtl.ComputeEncoder, index: usize, r: Ref) void {
    e.setBuffer(r.buf, r.off, index);
}

fn ref(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

fn at(b: mtl.Buffer, row: u32, width: usize) Ref {
    return .{ .buf = b, .off = @as(usize, row) * width * 4 };
}

fn f32Ptr(r: Ref) [*]const f32 {
    return @ptrCast(@alignCast(r.buf.contents() + r.off));
}

fn atF16(b: mtl.Buffer, base_off: usize, row: u32, width: usize) Ref {
    return .{ .buf = b, .off = base_off + @as(usize, row) * width * 2 };
}

fn encodeDense(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, g: gpu.Groups, x: Ref, y: Ref, rows: u32, x_stride: usize, y_stride: usize) !void {
    return encodeDenseXh(K, L, e, g, x, null, y, rows, x_stride, y_stride);
}

fn encodeDenseXh(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, g: gpu.Groups, x: Ref, xh: ?Ref, y: Ref, rows: u32, x_stride: usize, y_stride: usize) !void {
    if (L.k.fast_dense and g.fp8_only) {
        _ = try pp.encodeFp8Fast(&K.pp, e, x, xh, L.k.dense64(g), L.k.dense(g), y, rows, x_stride, y_stride, true, 0);
    } else if (L.k.fast_dense) {
        try pp.encodeDenseFastXh(&K.pp, e, x, xh, L.k.dense64(g), L.k.dense(g), y, rows, x_stride, y_stride, true);
    } else {
        try pp.encodeDense(&K.pp, e, x, L.k.dense(g), y, rows, x_stride, y_stride, true);
    }
}

fn encodeFp8Dual(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, g: gpu.Groups, x: Ref, xh: ?Ref, y: Ref, rows: u32, x_stride: usize, y_stride: usize, dual_half_rows: usize) !bool {
    if (L.k.fast_dense and g.fp8_only) {
        return pp.encodeFp8Fast(&K.pp, e, x, xh, L.k.dense64(g), L.k.dense(g), y, rows, x_stride, y_stride, true, dual_half_rows);
    }
    try encodeDenseXh(K, L, e, g, x, xh, y, rows, x_stride, y_stride);
    return false;
}

/// y = x times the linear over the window's rows: row-stored on the dense kernel, trellis rotated into `rot` first.
pub fn linear(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, l: pack.Linear, g: gpu.Groups, x: Ref, x_stride: usize, rot: Ref, y: Ref, y_stride: usize, rows: u32) !void {
    return linearXh(K, L, e, l, g, x, null, x_stride, rot, y, y_stride, rows);
}

pub fn linearXh(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, l: pack.Linear, g: gpu.Groups, x: Ref, xh: ?Ref, x_stride: usize, rot: Ref, y: Ref, y_stride: usize, rows: u32) !void {
    switch (l) {
        .rows => try encodeDenseXh(K, L, e, g, x, xh, y, rows, x_stride, y_stride),
        .trellis => |t| {
            try op.encodeRotate(&K.op, e, x, L.k.signs, L.k.halves, rot, .{ .rows = rows, .x_stride = @intCast(x_stride), .x_f32 = 1, .r_stride = t.in, .sign = t.sign, .scale = t.scale }, t.in / 128, 1, null);
            e.barrier();
            try pp.encode(&K.pp, e, rot, L.k.trellis(t), y, rows, t.in, y_stride, true, null);
        },
    }
}

pub fn encodeDenseXhPub(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, g: gpu.Groups, x: Ref, xh: ?Ref, y: Ref, rows: u32, x_stride: usize, y_stride: usize) !void {
    return encodeDenseXh(K, L, e, g, x, xh, y, rows, x_stride, y_stride);
}

pub fn runIndexRange(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, table: Ref, pos0: u32, idx_start: u32, idx_rows: u32, ia: kn.IndexArgs) !void {
    return runIndexRangeXh(K, L, q, e, c, table, pos0, idx_start, idx_rows, ia, false);
}

pub fn runIndexRangeXh(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, table: Ref, pos0: u32, idx_start: u32, idx_rows: u32, ia: kn.IndexArgs, use_qh: bool) !void {
    if (idx_rows == 0) return;
    const qh: ?Ref = if (use_qh) atF16(q.q_resid, gpu.prompt_rows * c.q_lora * 4, idx_start, c.q_lora) else null;
    try encodeDenseXh(K, L, e, L.groups[L_.wq_b_g], at(q.q_resid, idx_start, c.q_lora), qh, at(q.qidx, idx_start, c.i_heads * c.i_dim), idx_rows, c.q_lora, c.i_heads * c.i_dim);
    e.barrier();
    var ir: u32 = 0;
    while (ir < idx_rows) : (ir += gpu.score_rows) {
        const nr = @min(gpu.score_rows, idx_rows - ir);
        var iak = ia;
        iak.rows = nr;
        const gr = idx_start + ir;
        const tk: Ref = .{ .buf = table.buf, .off = table.off + @as(usize, gr) * @sizeOf(kn.Row) };
        kn.indexScoresBlock(&K.k, e, at(q.qidx, gr, c.i_heads * c.i_dim), at(q.proj, gr, wt.proj_width), ref(L.index_cache.?), tk, iak, ref(q.score), ref(K.inv), pos0 + gr + nr - 1, null);
        e.barrier();
        kn.indexTopkOnly(&K.k, e, tk, iak, ref(q.score), ref(q.keys), null);
        if (ir + nr < idx_rows) e.barrier();
    }
}

/// Kick concurrent CPU AMX `q_b` tail (`QB_TAIL=640`) right after `q_resid` is ready (overlaps indexer + `q_b_head`!).
pub fn kickQbTail(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, q_resid: Ref, amx: ?*amx_mod.Context) ?u32 {
    if (amx == null or rows < amx_mod.MIN_ROWS or !L.k.fast_dense or L.w.attn.q_b != .rows or L.amx_w.qb_tail == null or L.groups[L_.qb_head_g].count == 0) return null;
    const seq = amx.?.enqueue(.{ .kind = .qb_tail, .w = &L.amx_w, .rows = rows, .x_ptr = f32Ptr(q_resid), .x_stride = c.q_lora }) orelse return null;
    kn.amxSignal(&K.k, e, amx.?.sync, seq);
    e.barrier();
    return seq;
}

/// Run `q_b` on GPU (or `q_b_head` + wait/copy AMX `q_b_tail` when `qb_seq != null`), reading half `qh` when given.
pub fn runQb(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, q_resid: Ref, qq: Ref, amx: ?*amx_mod.Context, qb_seq: ?u32) !void {
    return runQbXh(K, L, q, e, c, rows, q_resid, null, qq, amx, qb_seq);
}

pub fn runQbXh(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, q_resid: Ref, qh: ?Ref, qq: Ref, amx: ?*amx_mod.Context, qb_seq: ?u32) !void {
    const nh = c.localHeads();
    const out_w = nh * c.qHead();
    if (qb_seq) |seq| {
        try encodeDenseXh(K, L, e, L.groups[L_.qb_head_g], q_resid, qh, qq, rows, c.q_lora, out_w);
        e.barrier();
        kn.amxWaitCopy(&K.k, e, amx.?.sync, amx.?.out, qq, .{ .seq = seq, .rows = rows, .width4 = amx_mod.QB_TAIL / 4, .dst_col4 = L.amx_w.qb_head_n / 4, .dst_stride4 = out_w / 4 });
        return;
    }
    try linearXh(K, L, e, L.w.attn.q_b, L.groups[L_.q_b_g], q_resid, qh, c.q_lora, ref(q.rot), qq, out_w, rows);
}

/// Attention phase 1 (x_g -> prep -> indexer [only pos>=2048!] -> q_b -> absorb -> attend).
pub fn attentionPreO(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, pos0: u32, table: Ref, x: Ref, xh: ?Ref, amx: ?*amx_mod.Context) !void {
    const nh = c.localHeads();
    const a = L.w.attn;
    const hid = c.hidden;
    try encodeDenseXh(K, L, e, L.groups[L_.x_g], x, xh, ref(q.proj), rows, hid, wt.proj_width);
    e.barrier();
    const ma: kn.MlaArgs = .{ .rows = rows, .heads = nh, .slot_keys = s.context, .proj_stride = wt.proj_width, .q_stride = nh * c.qHead(), .kvb = a.kvb_w, .kvb_scale = a.kvb_s };
    var mp = ma;
    mp.q_stride = c.q_lora;
    mp.pad2 = @intCast(gpu.prompt_rows * c.q_lora);
    const ia: kn.IndexArgs = .{ .rows = rows, .slot_keys = s.context, .proj_stride = wt.proj_width, .k_col = wt.wk_col, .w_col = wt.wp_col, .q_stride = c.i_heads * c.i_dim, .score_stride = s.context, .pad0 = 1, .key_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_dim))), .head_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.i_heads))) };
    const need_idx = L.w.full and (pos0 + rows - 1 >= c.i_topk);
    if (L.w.full) {
        kn.prepFull(&K.k, e, ref(q.proj), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(K.inv), table, mp, ref(q.q_resid), ref(L.cache), L.k.at(a.k_norm), L.k.at(a.k_bias), ref(L.index_cache.?), null);
        if (need_idx and a.wp != null) try encodeDenseXh(K, L, e, L.groups[L_.wp_g], x, xh, ref(q.proj), rows, hid, wt.proj_width);
    } else {
        kn.prep(&K.k, e, ref(q.proj), L.k.at(a.q_norm), L.k.at(a.kv_norm), ref(K.inv), table, mp, ref(q.q_resid), ref(L.cache));
    }
    e.barrier();
    const qb_seq = kickQbTail(K, L, e, c, rows, ref(q.q_resid), amx);
    if (need_idx) {
        const idx_start: u32 = if (pos0 < c.i_topk) c.i_topk - pos0 else 0;
        try runIndexRangeXh(K, L, q, e, c, table, pos0, idx_start, rows - idx_start, ia, true);
    }
    try runQbXh(K, L, q, e, c, rows, ref(q.q_resid), q.qhRef(c.q_lora), ref(q.qq), amx, qb_seq);
    e.barrier();
    kn.absorbPrompt(&K.k, e, ref(q.qq), L.k.bytes, table, ma, ref(q.qlat), ref(q.qrope), ref(K.inv));
    e.barrier();
    if (rows >= 32 and nh >= 8 and (nh % 8 == 0)) {
        kn.attendFlash(&K.k, e, ref(q.qlat), ref(q.qrope), table, ref(q.keys), ref(L.cache), ma, ref(q.olat), pos0);
    } else {
        const AR = gpu.prompt_attend_rows;
        var k: u32 = 0;
        while (k < rows) : (k += AR) {
            var mk = ma;
            mk.rows = @min(AR, rows - k);
            const tk: Ref = .{ .buf = table.buf, .off = table.off + @as(usize, k) * @sizeOf(kn.Row) };
            kn.attend(&K.k, e, at(q.qlat, k, nh * c.kv_lora), at(q.qrope, k, nh * c.rope), tk, ref(q.keys), ref(L.cache), mk, ref(q.partial), at(q.olat, k, nh * c.kv_lora));
            if (k + AR < rows) e.barrier();
        }
    }
}

/// Attention phase 2 (uv_g -> o_proj), with dual half shadow for GPU `o_proj` + concurrent CPU AMX `o_tail`.
pub fn attentionPostO(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, out: Ref, amx: ?*amx_mod.Context) !void {
    const nh = c.localHeads();
    const a = L.w.attn;
    const hid = c.hidden;
    const has_oh = try encodeFp8Dual(K, L, e, L.groups[L_.uv_g], ref(q.olat), null, ref(q.o), rows, nh * c.kv_lora, nh * c.v_dim, gpu.prompt_rows);
    const oh: ?Ref = if (has_oh) q.ohRef(nh, c.v_dim) else null;
    e.barrier();
    const use_amx = amx != null and rows >= amx_mod.MIN_ROWS and L.k.fast_dense and a.o == .rows and L.amx_w.o_tail != null and L.groups[L_.o_head_g].count > 0;
    if (use_amx) if (amx.?.enqueue(.{ .kind = .o_tail, .w = &L.amx_w, .rows = rows, .x_ptr = f32Ptr(ref(q.o)), .x_stride = nh * c.v_dim })) |seq| {
        kn.amxSignal(&K.k, e, amx.?.sync, seq);
        e.barrier();
        try encodeDenseXh(K, L, e, L.groups[L_.o_head_g], ref(q.o), oh, out, rows, nh * c.v_dim, hid);
        e.barrier();
        kn.amxWaitCopy(&K.k, e, amx.?.sync, amx.?.out, out, .{ .seq = seq, .rows = rows, .width4 = amx_mod.O_TAIL / 4, .dst_col4 = L.amx_w.o_head_n / 4, .dst_stride4 = hid / 4 });
        return;
    };
    try linearXh(K, L, e, a.o, L.groups[L_.o_g], ref(q.o), oh, nh * c.v_dim, ref(q.rot), out, hid, rows);
}

/// Full attention for the window's normed rows `x` (positions in `table`) into `out`.
pub fn attention(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, pos0: u32, table: Ref, x: Ref, xh: ?Ref, out: Ref, amx: ?*amx_mod.Context) !void {
    try attentionPreO(K, L, s, q, e, c, rows, pos0, table, x, xh, amx);
    e.barrier();
    try attentionPostO(K, L, q, e, c, rows, out, amx);
}

/// Dense MLP phase 1: gate + up + siluMul into `q.act`.
pub fn denseMlpGu(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, xh: ?Ref) !void {
    const m = L.w.mlp.dense;
    const n = c.localDense();
    try linearXh(K, L, e, m.gate, L.groups[L_.dense_gate_g], x, xh, c.hidden, ref(q.rot), ref(q.gu), 2 * n, rows);
    if (m.gate == .trellis or m.up == .trellis) e.barrier();
    try linearXh(K, L, e, m.up, L.groups[L_.dense_up_g], x, xh, c.hidden, ref(q.rot), .{ .buf = q.gu, .off = n * 4 }, 2 * n, rows);
    e.barrier();
    kn.siluMul(&K.k, e, ref(q.gu), .{ .width = n, .x_stride = 2 * n, .y_stride = n }, ref(q.act), rows);
}

/// Dense MLP phase 2: down projection from `q.act` into `out`.
pub fn denseMlpDown(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, out: Ref) !void {
    try linear(K, L, e, L.w.mlp.dense.down, L.groups[L_.dense_down_g], ref(q.act), c.localDense(), ref(q.rot), out, c.hidden, rows);
}

/// The dense MLP of the window's normed rows `x` into `out`.
pub fn denseMlp(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, xh: ?Ref, out: Ref) !void {
    try denseMlpGu(K, L, q, e, c, rows, x, xh);
    e.barrier();
    try denseMlpDown(K, L, q, e, c, rows, out);
}

/// Kick concurrent CPU AMX Shared Expert (`sh_gu` -> SiLU -> `sh_down`) right after `x` is ready.
pub fn kickSharedMoe(K: *const ly.Kernels, L: *const L_, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, amx: ?*amx_mod.Context) ?u32 {
    if (amx == null or rows < amx_mod.MIN_ROWS or L.fp8_moe == null or L.amx_w.sh_gu == null) return null;
    const seq = amx.?.enqueue(.{ .kind = .shared_moe, .w = &L.amx_w, .rows = rows, .x_ptr = f32Ptr(x), .x_stride = c.hidden }) orelse return null;
    kn.amxSignal(&K.k, e, amx.?.sync, seq);
    return seq;
}

/// Route an arbitrary `[rows, hidden]` slice into `pick_out` and `wts_out` (used by SP and normal prompt paths).
pub fn routeAt(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, pick_out: Ref, wts_out: Ref) !void {
    const m = L.w.mlp.moe;
    if (L.k.fast_dense and L.fp8_moe != null) {
        try pp.encodeDenseBf16Fast(&K.pp, e, x, L.k.dense64(L.groups[L_.router_g]), L.k.dense(L.groups[L_.router_g]), ref(q.logits), rows, c.hidden, c.experts, true);
    } else {
        try encodeDense(K, L, e, L.groups[L_.router_g], x, ref(q.logits), rows, c.hidden, c.experts);
    }
    e.barrier();
    kn.routePrompt(&K.k, e, ref(q.logits), L.k.at(m.bias), .{ .rows = rows, .experts = c.experts, .topk = c.topk, .scale = c.routed_scale }, pick_out, wts_out);
    e.barrier();
}

/// The router's logits for the window's rows at once, then single-launch top-k and weights into q.pick and q.wts8.
pub fn route(K: *const ly.Kernels, L: *const L_, s: *const gpu.Scratch, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref) !void {
    _ = s;
    return routeAt(K, L, q, e, c, rows, x, ref(q.pick), ref(q.wts8));
}

fn fp8Args(c: *const cfg.Config, rows: u32) kn.Fp8MoeArgs {
    return .{
        .rows = rows,
        .loc = c.localHalves() * 128,
        .hidden = c.hidden,
        .topk = c.topk,
        .slots = gpu.slots,
        .experts = c.experts,
        .loc_blocks = c.localHalves(),
        .hid_blocks = c.hidden / 128,
    };
}

/// FP8 MoE phase 1: jobs + gate_up_silu (skips shared expert on GPU when `sh_seq != null`).
pub fn fp8ExpertsGuAt(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, xh: ?Ref, pick: Ref, wts8: Ref, sh_seq: ?u32) void {
    const fm = L.fp8_moe.?;
    const a = fp8Args(c, rows);
    var aj = a;
    if (sh_seq != null) aj.slots |= 0x20000;
    const pk = &K.k;
    e.setPipeline(pk.fp8_moe_prompt_jobs);
    inline for (.{ pick, wts8 }, 0..) |r, i| bind(e, i, r);
    e.setValue(aj, 2);
    inline for (.{ ref(q.jobs), ref(q.members), ref(q.wts), ref(q.dispatch) }, 3..) |r, i| bind(e, i, r);
    e.dispatchGroups(.{ .width = 1 }, .{ .width = 1024 });
    e.barrier();
    var ah = a;
    const xh_eff = if (L.k.fast_dense) xh else null;
    if (xh_eff != null) ah.slots |= 0x10000;
    e.setPipeline(pk.fp8_moe_prompt_gu);
    bind(e, 0, xh_eff orelse x);
    inline for (.{ fm.gate_w, fm.gate_s, fm.up_w, fm.up_s }, 1..) |b, i| e.setBuffer(b, 0, i);
    inline for (.{ ref(q.jobs), ref(q.members) }, 5..) |r, i| bind(e, i, r);
    e.setValue(ah, 7);
    bind(e, 8, ref(q.act));
    e.dispatchIndirect(q.dispatch, 0, .{ .width = 128 });
}

pub fn fp8ExpertsGu(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, xh: ?Ref, sh_seq: ?u32) void {
    fp8ExpertsGuAt(K, L, q, e, c, rows, x, xh, ref(q.pick), ref(q.wts8), sh_seq);
}

/// FP8 MoE phase 2: down + combine (or atomic down, or fused wait+add AMX shared expert when `sh_seq != null`).
pub fn fp8ExpertsDown(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, use_xh: bool, out: Ref, atomic_down: bool, amx: ?*amx_mod.Context, sh_seq: ?u32) void {
    fp8ExpertsDownOpt(K, L, q, e, c, rows, use_xh, out, atomic_down, amx, sh_seq, false);
}

fn fp8ExpertsDownOpt(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, use_xh: bool, out: Ref, atomic_down: bool, amx: ?*amx_mod.Context, sh_seq: ?u32, pre_zeroed: bool) void {
    const fm = L.fp8_moe.?;
    const a = fp8Args(c, rows);
    var ah = a;
    if (use_xh and L.k.fast_dense) ah.slots |= 0x10000;
    const pk = &K.k;
    if (atomic_down) {
        const n4: u32 = (a.rows * a.hidden) / 4;
        if (!pre_zeroed) {
            e.setPipeline(pk.zero_f32);
            bind(e, 0, out);
            e.setValue(n4, 1);
            e.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
            e.barrier();
        }
        e.setPipeline(pk.fp8_moe_prompt_down_atomic);
        bind(e, 0, ref(q.act));
        inline for (.{ fm.down_w, fm.down_s }, 1..) |b, i| e.setBuffer(b, 0, i);
        inline for (.{ ref(q.jobs), ref(q.members) }, 3..) |r, i| bind(e, i, r);
        e.setValue(ah, 5);
        inline for (.{ ref(q.wts), out }, 6..) |r, i| bind(e, i, r);
        e.dispatchIndirect(q.dispatch, 16, .{ .width = 128 });
        if (sh_seq) |seq| {
            e.barrier();
            kn.amxWait(pk, e, amx.?.sync, seq);
        }
        e.barrier();
        e.setPipeline(pk.fp8_moe_add_amx);
        e.setBuffer(if (sh_seq != null) amx.?.sh_out else out.buf, if (sh_seq != null) 0 else out.off, 0);
        bind(e, 1, out);
        e.setValue([2]u32{ n4, @intFromBool(sh_seq != null) }, 2);
        e.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
        return;
    }
    e.setPipeline(pk.fp8_moe_prompt_down);
    bind(e, 0, ref(q.act));
    inline for (.{ fm.down_w, fm.down_s }, 1..) |b, i| e.setBuffer(b, 0, i);
    inline for (.{ ref(q.jobs), ref(q.members) }, 3..) |r, i| bind(e, i, r);
    e.setValue(ah, 5);
    bind(e, 6, ref(q.z));
    e.dispatchIndirect(q.dispatch, 16, .{ .width = 128 });
    e.barrier();
    if (sh_seq) |seq| {
        kn.amxWait(pk, e, amx.?.sync, seq);
        e.barrier();
        e.setPipeline(pk.fp8_moe_combine_amx);
        inline for (.{ ref(q.z), ref(q.wts) }, 0..) |r, i| bind(e, i, r);
        e.setValue(a, 2);
        bind(e, 3, out);
        e.setBuffer(amx.?.sh_out, 0, 4);
    } else {
        e.setPipeline(pk.fp8_moe_combine);
        inline for (.{ ref(q.z), ref(q.wts) }, 0..) |r, i| bind(e, i, r);
        e.setValue(a, 2);
        bind(e, 3, out);
    }
    e.dispatchGroups(.{ .width = (a.hidden / 4 + 63) / 64, .height = a.rows }, .{ .width = 64 });
}

/// The window's experts of normed rows `x` into `out` from q's picks (EXLR8 trellis or native FP8 MMA).
pub fn experts(K: *const ly.Kernels, L: *const L_, q: *const gpu.Prompt, e: mtl.ComputeEncoder, c: *const cfg.Config, rows: u32, x: Ref, xh: ?Ref, out: Ref, atomic_down: bool, amx: ?*amx_mod.Context, sh_seq: ?u32) !void {
    if (L.fp8_moe != null) {
        if (atomic_down) {
            const n4: u32 = (rows * c.hidden) / 4;
            e.setPipeline(K.k.zero_f32);
            bind(e, 0, out);
            e.setValue(n4, 1);
            e.dispatchGroups(.{ .width = (n4 + 255) / 256 }, .{ .width = 256 });
        }
        fp8ExpertsGuAt(K, L, q, e, c, rows, x, xh, ref(q.pick), ref(q.wts8), sh_seq);
        e.barrier();
        fp8ExpertsDownOpt(K, L, q, e, c, rows, xh != null, out, atomic_down, amx, sh_seq, atomic_down);
        return;
    }
    const hid = c.hidden;
    const loc = c.localHalves() * 128;
    const m = L.w.mlp.moe;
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
