//! 80-core-parallel fused Metal EXL3 forward pass for Muse Glimmer 1.5 (0-ULP bit-exact with unfused Layer 2).
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const proj = cb.exl3_projection;
const nax_mod = cb.exl3_nax;
const config = @import("config.zig");
const store = @import("store.zig");
const weights = @import("weights.zig");
const exl3_w = @import("exl3_weights.zig");
const exl3 = @import("exl3.zig");
const kernels = @import("kernels.zig");
const State = @import("state.zig").State;
const round = @import("round.zig");
const forward = @import("forward.zig");
pub const prefill_fuse = @import("exl3_prefill_fuse.zig");
const exl3_rows = @import("exl3_rows.zig");
const exl3_tail = @import("exl3_tail.zig");
const nax_attn_mod = @import("nax_attn.zig");

const Ref = store.Ref;
const Exl3Mat = exl3_w.Exl3Mat;

pub const Exl3SwigluArgs = extern struct { I: u32, rows: u32, gate_sv_signs: u32, up_sv_signs: u32, down_su_signs: u32 };
pub const Exl3QkvgRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, kv_stride_slot: u32, ring_mask: u32, sv_signs_mask: u32, rope_mode: u32 = 0, eps: f32, qk_scale: f32, theta: f32 };
pub const Exl3PostRstdArgs = extern struct { D: u32, rows: u32, has_post: u32, has_next: u32, post_eps: f32, next_eps: f32 };
pub const Exl3NormRotArgs = extern struct { D: u32, rows: u32, add_one: u32, n_out: u32, su_signs_mask: u32 };
pub const Exl3RotInArgs = extern struct { D: u32, rows: u32, su_signs: u32 };
pub const Exl3AttnReduceRotArgs = extern struct { rows: u32, n_heads: u32, splits: u32, su_signs: u32 };
pub const Exl3SeamArgs = extern struct { D: u32, rows: u32, has_post: u32, add_one: u32, n_out: u32, sv_signs: u32, su_signs_mask: u32, ntaps: u32, tap_idx: u32, post_eps: f32, next_eps: f32 };

pub const Pipelines = struct {
    rot_out_swiglu_rot_in: mtl.Pipeline,
    qkvg_rot_out_rope_kv: mtl.Pipeline,
    post_norm_rstd: mtl.Pipeline,
    norm_rot_in_blk: mtl.Pipeline,
    rot_in: mtl.Pipeline,
    rot_out_post_norm_rot_in: mtl.Pipeline,
    attn_reduce_rot_in: mtl.Pipeline,
    tree_attn_1pass_rot_in: mtl.Pipeline,
    tree_attn_1pass16_rot_in: mtl.Pipeline,
    tree_attn_split_gqa4: mtl.Pipeline,
    tree_attn_split_gqa16: mtl.Pipeline,
    attn_decode_split_gqa16: mtl.Pipeline,
    attn_decode_split_gqa16_r2: mtl.Pipeline,
    nax_attn: nax_attn_mod.Pipelines = .{},

    pub const Gqa16Kind = enum { tree, linear_r1, linear_r2 };
    pub const Gqa16Plan = struct {
        kind: Gqa16Kind,
        pipe: mtl.Pipeline,
        splits: u32,
        tg_y: u32,
        threads: u32,
    };

    /// Single-source-of-truth 0-ULP GQA=16 Split-K dispatch planner (M1-M5, exact splits match baseline).
    pub fn planGqa16Attn(p: *const Pipelines, is_tree: bool, single_slot: bool, n_heads: u32, n_kv: u32, head_dim: u32, ring_mask: u32, rows: u32, k_len: u32) ?Gqa16Plan {
        if (n_kv == 0 or n_heads != n_kv * 16 or head_dim != 128) return null;
        if (ring_mask != 0 and (ring_mask < 63 or ((ring_mask + 1) & ring_mask) != 0)) return null;
        if (rows == 0 or rows > round.logits_rows_max) return null;
        const splits: u32 = if (ring_mask == 0) round.max_splits else 4;
        if (is_tree) {
            // Sliding and max_pos < 4096 full trees keep 1-pass fused; max_pos >= 4096 replaces split_gqa4 bit-exactly.
            if (ring_mask != 0 or rows > 16 or k_len <= 4096) return null;
            return .{ .kind = .tree, .pipe = p.tree_attn_split_gqa16, .splits = splits, .tg_y = (rows + 1) / 2, .threads = 256 };
        }
        if (single_slot and rows >= 2) {
            return .{ .kind = .linear_r2, .pipe = p.attn_decode_split_gqa16_r2, .splits = splits, .tg_y = (rows + 1) / 2, .threads = 256 };
        }
        return .{ .kind = .linear_r1, .pipe = p.attn_decode_split_gqa16, .splits = splits, .tg_y = rows, .threads = 128 };
    }

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Pipelines {
        const sw = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_swiglu_rot_in", false);
        errdefer sw.deinit();
        const qk = try mtl.Pipeline.init(dev, lib, "mg_exl3_qkvg_rot_out_rope_kv", false);
        errdefer qk.deinit();
        const pr = try mtl.Pipeline.init(dev, lib, "mg_exl3_post_norm_rstd", false);
        errdefer pr.deinit();
        const nr = try mtl.Pipeline.init(dev, lib, "mg_exl3_norm_rot_in_blk", false);
        errdefer nr.deinit();
        const ri = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_in", false);
        errdefer ri.deinit();
        const sm = try mtl.Pipeline.init(dev, lib, "mg_exl3_rot_out_post_norm_rot_in", false);
        errdefer sm.deinit();
        const ar = try mtl.Pipeline.init(dev, lib, "mg_exl3_attn_reduce_rot_in", false);
        errdefer ar.deinit();
        const ta = try mtl.Pipeline.init(dev, lib, "mg_tree_attn_1pass_rot_in", false);
        errdefer ta.deinit();
        const ta16 = try mtl.Pipeline.init(dev, lib, "mg_tree_attn_1pass16_rot_in", false);
        errdefer ta16.deinit();
        const ts = try mtl.Pipeline.init(dev, lib, "mg_tree_attn_split_gqa4", false);
        errdefer ts.deinit();
        const tg16 = try mtl.Pipeline.init(dev, lib, "mg_tree_attn_split_gqa16", false);
        errdefer tg16.deinit();
        const ag16 = try mtl.Pipeline.init(dev, lib, "mg_attn_decode_split_gqa16", false);
        errdefer ag16.deinit();
        const ag16_r2 = try mtl.Pipeline.init(dev, lib, "mg_attn_decode_split_gqa16_r2", false);
        const na = nax_attn_mod.Pipelines.init(dev, lib);
        return .{ .rot_out_swiglu_rot_in = sw, .qkvg_rot_out_rope_kv = qk, .post_norm_rstd = pr, .norm_rot_in_blk = nr, .rot_in = ri, .rot_out_post_norm_rot_in = sm, .attn_reduce_rot_in = ar, .tree_attn_1pass_rot_in = ta, .tree_attn_1pass16_rot_in = ta16, .tree_attn_split_gqa4 = ts, .tree_attn_split_gqa16 = tg16, .attn_decode_split_gqa16 = ag16, .attn_decode_split_gqa16_r2 = ag16_r2, .nax_attn = na };
    }

    pub fn deinit(p: *const Pipelines) void {
        p.nax_attn.deinit();
        p.attn_decode_split_gqa16_r2.deinit();
        p.attn_decode_split_gqa16.deinit();
        p.tree_attn_split_gqa16.deinit();
        p.tree_attn_split_gqa4.deinit();
        p.tree_attn_1pass16_rot_in.deinit();
        p.tree_attn_1pass_rot_in.deinit();
        p.attn_reduce_rot_in.deinit();
        p.rot_out_post_norm_rot_in.deinit();
        p.rot_in.deinit();
        p.norm_rot_in_blk.deinit();
        p.post_norm_rstd.deinit();
        p.qkvg_rot_out_rope_kv.deinit();
        p.rot_out_swiglu_rot_in.deinit();
    }

    pub fn attnReduceRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, part_o: Ref, part_m: Ref, part_l: Ref, gate: Ref, o_m: proj.Matrix, rot_o: proj.View, rows: u32, n_heads: u32, splits: u32) void {
        e.setPipeline(p.attn_reduce_rot_in);
        e.setBuffer(part_o.buf, part_o.off, 0);
        e.setBuffer(part_m.buf, part_m.off, 1);
        e.setBuffer(part_l.buf, part_l.off, 2);
        e.setBuffer(gate.buf, gate.off, 3);
        e.setBuffer(o_m.suh.buffer, o_m.suh.offset, 4);
        e.setBuffer(rot_o.buffer, rot_o.offset, 5);
        e.setValue(Exl3AttnReduceRotArgs{ .rows = rows, .n_heads = n_heads, .splits = splits, .su_signs = @intFromBool(o_m.suh_format == .packed_signs) }, 6);
        e.dispatchGroups(mtl.Size.of((n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn treeAttn1PassRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, tm: Ref, gate: Ref, o_m: proj.Matrix, rot_o: proj.View, a: kernels.TreeAttnArgs, is_full: bool) void {
        var args = a;
        args.splits = @intFromBool(o_m.suh_format == .packed_signs);
        e.setPipeline(if (is_full) p.tree_attn_1pass16_rot_in else p.tree_attn_1pass_rot_in);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(tm.buf, tm.off, 3);
        e.setBuffer(gate.buf, gate.off, 4);
        e.setBuffer(o_m.suh.buffer, o_m.suh.offset, 5);
        e.setBuffer(rot_o.buffer, rot_o.offset, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(args.n_heads / 2, args.rows, 1), mtl.Size.of(if (is_full) 512 else 128, 1, 1));
    }

    pub fn treeAttnSplitGqa4(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, tm: Ref, part_o: Ref, part_m: Ref, part_l: Ref, a: kernels.TreeAttnArgs) void {
        e.setPipeline(p.tree_attn_split_gqa4);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(tm.buf, tm.off, 3);
        e.setBuffer(part_o.buf, part_o.off, 4);
        e.setBuffer(part_m.buf, part_m.off, 5);
        e.setBuffer(part_l.buf, part_l.off, 6);
        e.setValue(a, 7);
        e.dispatchGroups(mtl.Size.of(a.n_heads / 4, a.rows, (a.splits + 3) / 4), mtl.Size.of(128, 1, 1));
    }

    pub fn gqa16AttnSplit(plan: Gqa16Plan, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, meta: Ref, part_o: Ref, part_m: Ref, part_l: Ref, args: anytype, n_kv: u32) void {
        e.setPipeline(plan.pipe);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(meta.buf, meta.off, 3);
        e.setBuffer(part_o.buf, part_o.off, 4);
        e.setBuffer(part_m.buf, part_m.off, 5);
        e.setBuffer(part_l.buf, part_l.off, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(n_kv, plan.tg_y, plan.splits), mtl.Size.of(plan.threads, 1, 1));
    }

    pub fn rotIn(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, m: proj.Matrix, rot: proj.View, rows: u32, dim: u32) void {
        e.setPipeline(p.rot_in);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(m.suh.buffer, m.suh.offset, 1);
        e.setBuffer(rot.buffer, rot.offset, 2);
        e.setValue(Exl3RotInArgs{ .D = dim, .rows = rows, .su_signs = @intFromBool(m.suh_format == .packed_signs) }, 3);
        e.dispatchGroups(mtl.Size.of(dim / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn rotOutSwigluRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, gate_sums: proj.View, up_sums: proj.View, gate_m: proj.Matrix, up_m: proj.Matrix, down_m: proj.Matrix, down_rot: proj.View, rows: u32, inter: u32) void {
        e.setPipeline(p.rot_out_swiglu_rot_in);
        e.setBuffer(gate_sums.buffer, gate_sums.offset, 0);
        e.setBuffer(up_sums.buffer, up_sums.offset, 1);
        e.setBuffer(gate_m.svh.buffer, gate_m.svh.offset, 2);
        e.setBuffer(up_m.svh.buffer, up_m.svh.offset, 3);
        e.setBuffer(down_m.suh.buffer, down_m.suh.offset, 4);
        e.setBuffer(down_rot.buffer, down_rot.offset, 5);
        e.setValue(Exl3SwigluArgs{ .I = inter, .rows = rows, .gate_sv_signs = @intFromBool(gate_m.svh_format == .packed_signs), .up_sv_signs = @intFromBool(up_m.svh_format == .packed_signs), .down_su_signs = @intFromBool(down_m.suh_format == .packed_signs) }, 6);
        e.dispatchGroups(mtl.Size.of(inter / 128, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn qkvgRotOutRopeKvPipe(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, sums: [4]proj.View, mats: [4]proj.Matrix, q_out: Ref, g_out: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, a: Exl3QkvgRopeArgs) void {
        var args = a;
        var mask: u32 = 0;
        for (0..4) |i| if (mats[i].svh_format == .packed_signs) {
            mask |= (@as(u32, 1) << @intCast(i));
        };
        args.sv_signs_mask = mask;
        e.setPipeline(pipe);
        for (0..4) |i| {
            e.setBuffer(sums[i].buffer, sums[i].offset, i);
            e.setBuffer(mats[i].svh.buffer, mats[i].svh.offset, 4 + i);
        }
        e.setBuffer(q_out.buf, q_out.off, 8);
        e.setBuffer(g_out.buf, g_out.off, 9);
        e.setBuffer(k_cache.buf, k_cache.off, 10);
        e.setBuffer(v_cache.buf, v_cache.off, 11);
        e.setBuffer(mrows.buf, mrows.off, 12);
        e.setValue(args, 13);
        e.dispatchGroups(mtl.Size.of(2 * args.n_heads + args.n_kv, args.rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn qkvgRotOutRopeKv(p: *const Pipelines, e: mtl.ComputeEncoder, sums: [4]proj.View, mats: [4]proj.Matrix, q_out: Ref, g_out: Ref, k_cache: Ref, v_cache: Ref, mrows: Ref, a: Exl3QkvgRopeArgs) void {
        qkvgRotOutRopeKvPipe(p.qkvg_rot_out_rope_kv, e, sums, mats, q_out, g_out, k_cache, v_cache, mrows, a);
    }

    pub fn postNormRstd(p: *const Pipelines, e: mtl.ComputeEncoder, res: Ref, upd: Ref, post_w: Ref, rstd_out: Ref, rows: u32, hidden: u32, has_post: bool, has_next: bool, post_eps: f32, next_eps: f32) void {
        e.setPipeline(p.post_norm_rstd);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(upd.buf, upd.off, 1);
        e.setBuffer(post_w.buf, post_w.off, 2);
        e.setBuffer(rstd_out.buf, rstd_out.off, 3);
        e.setValue(Exl3PostRstdArgs{ .D = hidden, .rows = rows, .has_post = @intFromBool(has_post), .has_next = @intFromBool(has_next), .post_eps = post_eps, .next_eps = next_eps }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn normRotInBlk(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, rstd_in: Ref, mats: []const proj.Matrix, rots: []const proj.View, rows: u32, hidden: u32, add_one: bool) void {
        std.debug.assert(mats.len >= 1 and mats.len <= 4 and rots.len == mats.len);
        var mask: u32 = 0;
        e.setPipeline(p.norm_rot_in_blk);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buf, w.off, 1);
        e.setBuffer(rstd_in.buf, rstd_in.off, 2);
        for (0..4) |i| {
            const m = if (i < mats.len) mats[i] else mats[0];
            const rv = if (i < rots.len) rots[i] else rots[0];
            if (i < mats.len and m.suh_format == .packed_signs) mask |= (@as(u32, 1) << @intCast(i));
            e.setBuffer(m.suh.buffer, m.suh.offset, 3 + i);
            e.setBuffer(rv.buffer, rv.offset, 7 + i);
        }
        e.setValue(Exl3NormRotArgs{ .D = hidden, .rows = rows, .add_one = @intFromBool(add_one), .n_out = @intCast(mats.len), .su_signs_mask = mask }, 11);
        e.dispatchGroups(mtl.Size.of(hidden / 128, rows, @intCast(mats.len)), mtl.Size.of(32, 1, 1));
    }

    pub fn rotOutPostNormRotIn(p: *const Pipelines, e: mtl.ComputeEncoder, res: Ref, sums: proj.View, prev_m: ?proj.Matrix, post_w: Ref, next_w: Ref, taps: Ref, mats: []const proj.Matrix, rots: []const proj.View, rows: u32, hidden: u32, add_one: bool, ntaps: u32, tap_idx: u32, post_eps: f32, next_eps: f32) void {
        std.debug.assert(hidden <= 8192 and mats.len <= 4 and rots.len == mats.len);
        var mask: u32 = 0;
        const sv_buf = if (prev_m) |pm| pm.svh.buffer else res.buf;
        const sv_off = if (prev_m) |pm| pm.svh.offset else res.off;
        const sv_signs: u32 = if (prev_m) |pm| @intFromBool(pm.svh_format == .packed_signs) else 0;
        e.setPipeline(p.rot_out_post_norm_rot_in);
        e.setBuffer(res.buf, res.off, 0);
        e.setBuffer(sums.buffer, sums.offset, 1);
        e.setBuffer(sv_buf, sv_off, 2);
        e.setBuffer(post_w.buf, post_w.off, 3);
        e.setBuffer(next_w.buf, next_w.off, 4);
        e.setBuffer(taps.buf, taps.off, 5);
        for (0..4) |i| {
            const su = if (i < mats.len) mats[i].suh else if (mats.len > 0) mats[0].suh else proj.View{ .buffer = res.buf, .offset = res.off };
            const rv = if (i < rots.len) rots[i] else if (rots.len > 0) rots[0] else sums;
            if (i < mats.len and mats[i].suh_format == .packed_signs) mask |= (@as(u32, 1) << @intCast(i));
            e.setBuffer(su.buffer, su.offset, 6 + i);
            e.setBuffer(rv.buffer, rv.offset, 10 + i);
        }
        e.setValue(Exl3SeamArgs{ .D = hidden, .rows = rows, .has_post = @intFromBool(prev_m != null), .add_one = @intFromBool(add_one), .n_out = @intCast(mats.len), .sv_signs = sv_signs, .su_signs_mask = mask, .ntaps = ntaps, .tap_idx = tap_idx, .post_eps = post_eps, .next_eps = next_eps }, 14);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

inline fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

const Layout = struct {
    rot_h: usize,
    rot_q: usize,
    rot_i: usize,
    sums_h: usize,
    sums_q: usize,
    sums_kv: usize,
    sums_i: usize,
    sums_gu_base: usize,
    rstd_bytes: usize,
    peak_bytes: usize,

    fn init(c: config.Config, rows: u32) Layout {
        const r: usize = rows;
        const rot_h = align256(r * c.hidden * 2);
        const rot_q = align256(r * c.qDim() * 2);
        const rot_i = align256(r * c.intermediate * 2);
        const sums_h = align256(r * c.hidden * 4);
        const sums_q = align256(r * c.qDim() * 4);
        const sums_kv = align256(r * c.kvDim() * 4);
        const sums_i = align256(r * c.intermediate * 4);
        const sums_gu_base = @max(2 * rot_h, rot_i);
        const rstd_bytes = align256(r * 4);
        const p1 = 4 * rot_h + 2 * sums_q + 2 * sums_kv;
        const p2 = @max(rot_q, 2 * rot_h) + sums_h;
        const p3 = sums_gu_base + 2 * sums_i;
        const p4 = @max(rot_i, 4 * rot_h) + sums_h;
        return .{ .rot_h = rot_h, .rot_q = rot_q, .rot_i = rot_i, .sums_h = sums_h, .sums_q = sums_q, .sums_kv = sums_kv, .sums_i = sums_i, .sums_gu_base = sums_gu_base, .rstd_bytes = rstd_bytes, .peak_bytes = @max(@max(p1, p2), @max(p3, p4)) + rstd_bytes };
    }
};

pub fn unchunkedPeakBytes(c: config.Config, rows: u32) usize {
    return Layout.init(c, rows).peak_bytes;
}

pub fn isNaxNoBias(lin: exl3_w.Linear) bool {
    return switch (lin) {
        .exl3 => |em| em.nax != null and em.mat.bias == null,
        .bf16 => false,
    };
}

/// Returns true iff `m` and `rows` can execute on the fused 80-core-parallel Metal 4 NAX forward path.
pub fn canUseFused(m: *const weights.Model, ex: *const exl3.Gpu, rows: u32) bool {
    const c = m.c;
    if (!m.has_exl3 or ex.nax == null or rows == 0 or m.layers.len == 0) return false;
    if (c.head_dim != 128 or (c.hidden % 128) != 0 or (c.intermediate % 128) != 0) return false;
    if (prefill_fuse.needsChunk(m, ex.scratch.length(), rows, Layout.init(c, rows).peak_bytes) and !prefill_fuse.canChunk(m, ex.scratch.length(), rows)) return false;
    for (m.layers) |lay| {
        if (!isNaxNoBias(lay.q_proj) or !isNaxNoBias(lay.k_proj) or !isNaxNoBias(lay.v_proj) or !isNaxNoBias(lay.gate_proj)) return false;
        if (!isNaxNoBias(lay.o_proj) or !isNaxNoBias(lay.mlp_gate) or !isNaxNoBias(lay.mlp_up) or !isNaxNoBias(lay.mlp_down)) return false;
    }
    return true;
}

/// One NAX matmul over `rows` rows in launches of at most `cap`; each launch reads and writes its own rows.
fn matmulRows(np: *const nax_mod.Pipelines, e: mtl.ComputeEncoder, em: Exl3Mat, rot: proj.View, sums: proj.View, rows: u32, cap: u32) void {
    const nr = em.nax.?;
    var done: u32 = 0;
    while (done < rows) {
        const n = exl3_rows.take(rows, done, cap);
        const rv = proj.View{ .buffer = rot.buffer, .offset = rot.offset + @as(usize, done) * em.mat.k * 2 };
        const sv = proj.View{ .buffer = sums.buffer, .offset = sums.offset + @as(usize, done) * em.mat.n * 4 };
        np.encodeMatmulPrefill(e, em.mat, nr.kind, nr.buf, nr.offset, rv, sv, n, .seq_128x64) catch unreachable;
        done += n;
    }
}

fn encodeAttnSplitRaw(e: mtl.ComputeEncoder, pipe: mtl.Pipeline, sc: *const round.Scratch, k_cache: Ref, v_cache: Ref, meta: Ref, args: anytype, n_heads: u32, rows: u32, splits: u32) void {
    e.setPipeline(pipe);
    e.setBuffer(sc.ref("q").buf, sc.ref("q").off, 0);
    e.setBuffer(k_cache.buf, k_cache.off, 1);
    e.setBuffer(v_cache.buf, v_cache.off, 2);
    e.setBuffer(meta.buf, meta.off, 3);
    e.setBuffer(sc.ref("attn_out").buf, sc.ref("attn_out").off, 4);
    e.setBuffer(sc.ref("part_o").buf, sc.ref("part_o").off, 5);
    e.setBuffer(sc.ref("part_m").buf, sc.ref("part_m").off, 6);
    e.setBuffer(sc.ref("part_l").buf, sc.ref("part_l").off, 7);
    e.setBuffer(sc.ref("g").buf, sc.ref("g").off, 8);
    e.setValue(args, 9);
    e.dispatchGroups(mtl.Size.of((n_heads + 3) / 4, rows, splits), mtl.Size.of(128, 1, 1));
}

fn encodeSplitReduce(fp: *const Pipelines, e: mtl.ComputeEncoder, sc: *const round.Scratch, o_m: proj.Matrix, rot_o: proj.View, rows: u32, n_heads: u32, splits: u32) void {
    sync(e);
    fp.attnReduceRotIn(e, sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), sc.ref("g"), o_m, rot_o, rows, n_heads, splits);
    sync(e);
}

/// Encodes all layers + optional DFlash-2 taps + final norm/LM-head with 80-core-parallel EXL3 fusions.
pub fn encodeFused(
    m: *const weights.Model,
    k: *const kernels.Kernels,
    fp: *const Pipelines,
    ex: *const exl3.Gpu,
    st: *const State,
    sc: *const round.Scratch,
    e_in: mtl.ComputeEncoder,
    opt: forward.Options,
) void {
    var e = e_in;
    const c = m.c;
    const rows = sc.rows;
    const lay_mem = Layout.init(c, rows);
    if (prefill_fuse.needsChunk(m, ex.scratch.length(), rows, lay_mem.peak_bytes)) {
        prefill_fuse.encodeChunked(m, k, fp, ex, st, sc, e, opt);
        return;
    }
    const H = c.hidden;
    const I = c.intermediate;
    const Q = c.qDim();
    const sm_scale = c.smScale();
    const np = &ex.nax.?;
    const scratch = ex.scratch;
    const rstd_ref = Ref{ .buf = scratch, .off = scratch.length() - lay_mem.rstd_bytes };
    const use_super = (H <= 8192);
    const dummy_tap = sc.ref("h");
    // A verify pass of 65+ rows (5+ streams) launches 64 rows at a time, so no row leaves the SK=8 order.
    const cap = exl3_rows.piece(rows, exl3_rows.exact(sc.single_slot, opt.logits_rows));

    const rot_qkvg = [4]proj.View{
        .{ .buffer = scratch, .offset = 0 },
        .{ .buffer = scratch, .offset = lay_mem.rot_h },
        .{ .buffer = scratch, .offset = 2 * lay_mem.rot_h },
        .{ .buffer = scratch, .offset = 3 * lay_mem.rot_h },
    };
    const sums_qkvg = [4]proj.View{
        .{ .buffer = scratch, .offset = 4 * lay_mem.rot_h },
        .{ .buffer = scratch, .offset = 4 * lay_mem.rot_h + lay_mem.sums_q },
        .{ .buffer = scratch, .offset = 4 * lay_mem.rot_h + lay_mem.sums_q + lay_mem.sums_kv },
        .{ .buffer = scratch, .offset = 4 * lay_mem.rot_h + lay_mem.sums_q + 2 * lay_mem.sums_kv },
    };
    const rot_o = proj.View{ .buffer = scratch, .offset = 0 };
    const sums_o = proj.View{ .buffer = scratch, .offset = @max(lay_mem.rot_q, 2 * lay_mem.rot_h) };
    const rot_gu = [2]proj.View{
        .{ .buffer = scratch, .offset = 0 },
        .{ .buffer = scratch, .offset = lay_mem.rot_h },
    };
    const sums_gate = proj.View{ .buffer = scratch, .offset = lay_mem.sums_gu_base };
    const sums_up = proj.View{ .buffer = scratch, .offset = lay_mem.sums_gu_base + lay_mem.sums_i };
    const rot_down = proj.View{ .buffer = scratch, .offset = 0 };
    const sums_down = proj.View{ .buffer = scratch, .offset = @max(lay_mem.rot_i, 4 * lay_mem.rot_h) };

    // Layer 0 entry: fused Gemma RMSNorm + Q/K/V/Gate rotate_in(s).
    {
        const l0 = &m.layers[0];
        const qkvg_m = [4]proj.Matrix{ l0.q_proj.exl3.mat, l0.k_proj.exl3.mat, l0.v_proj.exl3.mat, l0.gate_proj.exl3.mat };
        const n_rot: usize = if (l0.shared_qkvg_suh) 1 else 4;
        if (use_super) {
            fp.rotOutPostNormRotIn(e, sc.ref("h"), sums_o, null, l0.input_norm, l0.input_norm, dummy_tap, qkvg_m[0..n_rot], rot_qkvg[0..n_rot], rows, H, true, 0, 0xffffffff, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
        } else {
            fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), l0.input_norm, rstd_ref, rows, H, false, true, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
            fp.normRotInBlk(e, sc.ref("h"), l0.input_norm, rstd_ref, qkvg_m[0..n_rot], rot_qkvg[0..n_rot], rows, H, true);
            sync(e);
        }
    }

    const lrows = opt.logits_rows;
    const lmh_exact = exl3_rows.exact(sc.single_slot, lrows);
    const fuse_last_to_lmh = exl3_tail.lmhPiece(m, scratch.length(), lrows, lmh_exact) != null and (lrows == rows);

    for (m.layers, 0..) |*lay, li| {
        const is_full = c.is_full[li];
        const kv_idx = c.layer_kv_idx[li];
        const k_cache: kernels.Ref = .{ .buf = if (is_full) st.full_k[kv_idx] else st.slide_k[kv_idx] };
        const v_cache: kernels.Ref = .{ .buf = if (is_full) st.full_v[kv_idx] else st.slide_v[kv_idx] };
        const kv_stride: u32 = if (is_full) st.limits.max_ctx else st.limits.ring_size;
        const ring_mask: u32 = if (is_full) 0 else (st.limits.ring_size - 1);
        const window: u32 = if (is_full) 0 else c.sliding_window;

        // 1. Concurrent Q/K/V/Gate NAX matmuls.
        const qkvg_em = [4]Exl3Mat{ lay.q_proj.exl3, lay.k_proj.exl3, lay.v_proj.exl3, lay.gate_proj.exl3 };
        const qkvg_m = [4]proj.Matrix{ qkvg_em[0].mat, qkvg_em[1].mat, qkvg_em[2].mat, qkvg_em[3].mat };
        for (0..4) |i| matmulRows(np, e, qkvg_em[i], rot_qkvg[if (lay.shared_qkvg_suh) 0 else i], sums_qkvg[i], rows, cap);
        sync(e);

        // 2. Fused Q/K/V/Gate rotate_out + QK-norm + RoPE + KV-cache store (0 B TG mem, 80-core parallel).
        Pipelines.qkvgRotOutRopeKvPipe(
            if (sc.is_tree) k.tree.exl3_qkvg_rot_out_rope_kv else fp.qkvg_rot_out_rope_kv,
            e,
            sums_qkvg,
            qkvg_m,
            sc.ref("q"),
            sc.ref("g"),
            k_cache,
            v_cache,
            if (sc.is_tree) sc.ref("tree_meta") else sc.ref("mrows"),
            .{ .rows = rows, .n_heads = c.n_heads, .n_kv = c.n_kv, .kv_stride_slot = kv_stride, .ring_mask = ring_mask, .sv_signs_mask = 0, .rope_mode = 0, .eps = c.rms_norm_eps, .qk_scale = c.qk_scale_factor, .theta = c.rope_theta[li] },
        );
        sync(e);

        // 3. Attention + fused OutGate + o_proj rot_in directly into rot_o (0-ULP bit-exact).
        const o_em = lay.o_proj.exl3;
        const gqa4_ok = ((c.n_heads / c.n_kv) % 4 == 0) and ((c.n_heads % 4) == 0);
        const gqa2_ok = ((c.n_heads / c.n_kv) % 2 == 0) and ((c.n_heads % 2) == 0);
        const k_len: u32 = if (is_full) (sc.max_pos + 1) else @min(sc.max_pos + 1, window);
        var attn_a = kernels.AttnArgs{ .rows = rows, .n_heads = c.n_heads, .n_kv = c.n_kv, .head_dim = c.head_dim, .kv_stride_slot = kv_stride, .ring_mask = ring_mask, .window = window, .splits = 1, .sm_scale = sm_scale };
        if (sc.is_tree) {
            if (fp.nax_attn.plan(true, c.n_heads, c.n_kv, c.head_dim, ring_mask, rows, k_len)) |plan| {
                const ta = kernels.TreeAttnArgs{ .rows = rows, .n_heads = c.n_heads, .n_kv = c.n_kv, .head_dim = c.head_dim, .kv_stride_slot = kv_stride, .ring_mask = ring_mask, .window = window, .splits = plan.splits, .sm_scale = sm_scale, .base_pos = sc.base_pos };
                nax_attn_mod.Pipelines.encodeSplit(plan, e, sc.ref("q"), k_cache, v_cache, sc.ref("tree_meta"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), ta, c.n_kv);
                encodeSplitReduce(fp, e, sc, o_em.mat, rot_o, rows, c.n_heads, plan.splits);
            } else if (fp.planGqa16Attn(true, sc.single_slot, c.n_heads, c.n_kv, c.head_dim, ring_mask, rows, k_len)) |plan| {
                const ta = kernels.TreeAttnArgs{ .rows = rows, .n_heads = c.n_heads, .n_kv = c.n_kv, .head_dim = c.head_dim, .kv_stride_slot = kv_stride, .ring_mask = ring_mask, .window = window, .splits = plan.splits, .sm_scale = sm_scale, .base_pos = sc.base_pos };
                Pipelines.gqa16AttnSplit(plan, e, sc.ref("q"), k_cache, v_cache, sc.ref("tree_meta"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), ta, c.n_kv);
                encodeSplitReduce(fp, e, sc, o_em.mat, rot_o, rows, c.n_heads, plan.splits);
            } else if (gqa2_ok and (!is_full or sc.max_pos < 4096)) {
                fp.treeAttn1PassRotIn(e, sc.ref("q"), k_cache, v_cache, sc.ref("tree_meta"), sc.ref("g"), o_em.mat, rot_o, .{ .rows = rows, .n_heads = c.n_heads, .n_kv = c.n_kv, .head_dim = c.head_dim, .kv_stride_slot = kv_stride, .ring_mask = ring_mask, .window = window, .splits = 0, .sm_scale = sm_scale, .base_pos = sc.base_pos }, is_full);
                sync(e);
            } else {
                std.debug.assert(rows <= round.logits_rows_max);
                const splits: u32 = if (is_full) round.max_splits else 4;
                const ta = kernels.TreeAttnArgs{ .rows = rows, .n_heads = c.n_heads, .n_kv = c.n_kv, .head_dim = c.head_dim, .kv_stride_slot = kv_stride, .ring_mask = ring_mask, .window = window, .splits = splits, .sm_scale = sm_scale, .base_pos = sc.base_pos };
                if (gqa4_ok) fp.treeAttnSplitGqa4(e, sc.ref("q"), k_cache, v_cache, sc.ref("tree_meta"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), ta) else encodeAttnSplitRaw(e, k.tree.attn_split, sc, k_cache, v_cache, sc.ref("tree_meta"), ta, c.n_heads, rows, splits);
                encodeSplitReduce(fp, e, sc, o_em.mat, rot_o, rows, c.n_heads, splits);
            }
        } else if (sc.single_slot and rows > 16) {
            k.attnPrefill(e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("g"), sc.ref("attn_out"), attn_a);
            sync(e);
            fp.rotIn(e, sc.ref("attn_out"), o_em.mat, rot_o, rows, Q);
            sync(e);
        } else if (fp.nax_attn.plan(false, c.n_heads, c.n_kv, c.head_dim, ring_mask, rows, k_len)) |plan| {
            attn_a.splits = plan.splits;
            nax_attn_mod.Pipelines.encodeSplit(plan, e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), attn_a, c.n_kv);
            encodeSplitReduce(fp, e, sc, o_em.mat, rot_o, rows, c.n_heads, plan.splits);
        } else if (fp.planGqa16Attn(false, sc.single_slot, c.n_heads, c.n_kv, c.head_dim, ring_mask, rows, k_len)) |plan| {
            attn_a.splits = plan.splits;
            Pipelines.gqa16AttnSplit(plan, e, sc.ref("q"), k_cache, v_cache, sc.ref("mrows"), sc.ref("part_o"), sc.ref("part_m"), sc.ref("part_l"), attn_a, c.n_kv);
            encodeSplitReduce(fp, e, sc, o_em.mat, rot_o, rows, c.n_heads, plan.splits);
        } else {
            std.debug.assert(rows <= round.logits_rows_max);
            attn_a.splits = if (is_full) round.max_splits else 4;
            encodeAttnSplitRaw(e, k.attn_decode_split, sc, k_cache, v_cache, sc.ref("mrows"), attn_a, c.n_heads, rows, attn_a.splits);
            encodeSplitReduce(fp, e, sc, o_em.mat, rot_o, rows, c.n_heads, attn_a.splits);
        }

        // 4. O projection -> super-fused rot_out + post_attn_norm + pre_ffn_norm + GU rotate_in(s).
        matmulRows(np, e, o_em, rot_o, sums_o, rows, cap);
        sync(e);
        const gu_m = [2]proj.Matrix{ lay.mlp_gate.exl3.mat, lay.mlp_up.exl3.mat };
        const n_gu: usize = if (lay.shared_gu_suh) 1 else 2;
        if (use_super) {
            fp.rotOutPostNormRotIn(e, sc.ref("h"), sums_o, o_em.mat, lay.post_attn_norm, lay.pre_ffn_norm, dummy_tap, gu_m[0..n_gu], rot_gu[0..n_gu], rows, H, true, 0, 0xffffffff, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
        } else {
            const o_v = proj.View{ .buffer = sc.ref("o").buf, .offset = sc.ref("o").off };
            nax_mod.encodeRotateOut(&ex.pipes, e, o_em.mat, sums_o, o_v, .{ .count = rows, .x_stride = Q, .y_stride = H, .output = .bf16 }) catch unreachable;
            sync(e);
            fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), lay.post_attn_norm, rstd_ref, rows, H, true, true, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
            fp.normRotInBlk(e, sc.ref("h"), lay.pre_ffn_norm, rstd_ref, gu_m[0..n_gu], rot_gu[0..n_gu], rows, H, true);
            sync(e);
        }

        // 5. Concurrent Gate + Up NAX matmuls -> fused SwiGLU seam -> mlp_down NAX matmul.
        const g_em = lay.mlp_gate.exl3;
        const u_em = lay.mlp_up.exl3;
        matmulRows(np, e, g_em, rot_gu[0], sums_gate, rows, cap);
        matmulRows(np, e, u_em, rot_gu[if (lay.shared_gu_suh) 0 else 1], sums_up, rows, cap);
        sync(e);

        const d_em = lay.mlp_down.exl3;
        fp.rotOutSwigluRotIn(e, sums_gate, sums_up, g_em.mat, u_em.mat, d_em.mat, rot_down, rows, I);
        sync(e);

        matmulRows(np, e, d_em, rot_down, sums_down, rows, cap);
        sync(e);

        // 6. Super-fused rot_out + post_ffn_norm + inline DFlash-2 tap + next pre-norm + rotate_in(s).
        const has_next = (li + 1 < m.layers.len) or fuse_last_to_lmh;
        const tap_idx: u32 = if (opt.drafter) |dr| (dr.c.tapIndexOf(li) orelse 0xffffffff) else 0xffffffff;
        const tap_ref: Ref = if (opt.drafter) |dr| .{ .buf = dr.sc.taps_buf } else dummy_tap;
        const ntaps: u32 = if (opt.drafter) |dr| dr.c.ntaps else 0;
        if (use_super) {
            if (li + 1 < m.layers.len) {
                const nxt = &m.layers[li + 1];
                const nxt_m = [4]proj.Matrix{ nxt.q_proj.exl3.mat, nxt.k_proj.exl3.mat, nxt.v_proj.exl3.mat, nxt.gate_proj.exl3.mat };
                const n_nxt: usize = if (nxt.shared_qkvg_suh) 1 else 4;
                fp.rotOutPostNormRotIn(e, sc.ref("h"), sums_down, d_em.mat, lay.post_ffn_norm, nxt.input_norm, tap_ref, nxt_m[0..n_nxt], rot_qkvg[0..n_nxt], rows, H, true, ntaps, tap_idx, c.post_norm_eps, c.rms_norm_eps);
            } else if (fuse_last_to_lmh) {
                const lmh_m = [1]proj.Matrix{m.lm_head.exl3.mat};
                fp.rotOutPostNormRotIn(e, sc.ref("h"), sums_down, d_em.mat, lay.post_ffn_norm, m.final_norm, tap_ref, &lmh_m, rot_qkvg[0..1], rows, H, false, ntaps, tap_idx, c.post_norm_eps, c.rms_norm_eps);
            } else {
                fp.rotOutPostNormRotIn(e, sc.ref("h"), sums_down, d_em.mat, lay.post_ffn_norm, lay.post_ffn_norm, tap_ref, &.{}, &.{}, rows, H, false, ntaps, tap_idx, c.post_norm_eps, c.rms_norm_eps);
            }
            sync(e);
        } else {
            const o_v = proj.View{ .buffer = sc.ref("o").buf, .offset = sc.ref("o").off };
            nax_mod.encodeRotateOut(&ex.pipes, e, d_em.mat, sums_down, o_v, .{ .count = rows, .x_stride = I, .y_stride = H, .output = .bf16 }) catch unreachable;
            sync(e);
            fp.postNormRstd(e, sc.ref("h"), sc.ref("o"), lay.post_ffn_norm, rstd_ref, rows, H, true, has_next, c.post_norm_eps, c.rms_norm_eps);
            sync(e);
            if (opt.drafter) |dr| if (dr.c.tapIndexOf(li)) |ti| {
                dr.encodeTap(e, sc.ref("h"), rows, ti);
                if (!has_next) sync(e);
            };
            if (li + 1 < m.layers.len) {
                const nxt = &m.layers[li + 1];
                const nxt_m = [4]proj.Matrix{ nxt.q_proj.exl3.mat, nxt.k_proj.exl3.mat, nxt.v_proj.exl3.mat, nxt.gate_proj.exl3.mat };
                const n_nxt: usize = if (nxt.shared_qkvg_suh) 1 else 4;
                fp.normRotInBlk(e, sc.ref("h"), nxt.input_norm, rstd_ref, nxt_m[0..n_nxt], rot_qkvg[0..n_nxt], rows, H, true);
                sync(e);
            } else if (fuse_last_to_lmh) {
                const lmh_m = [1]proj.Matrix{m.lm_head.exl3.mat};
                fp.normRotInBlk(e, sc.ref("h"), m.final_norm, rstd_ref, &lmh_m, rot_qkvg[0..1], rows, H, false);
                sync(e);
            }
        }
        if (opt.seam) |s| e = s.after(li, e);
    }

    // Final norm + LM head + softcap/argmax overlapped concurrently with DFlash-2 context KV update.
    exl3_tail.encodeTailLogitsWithDrafter(m, k, fp, ex, sc, e, lrows, opt.drafter, fuse_last_to_lmh);
}

pub const encodeTailLogits = exl3_tail.encodeTailLogits;
