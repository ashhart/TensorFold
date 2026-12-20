//! NemoChonk DFlash2 Metal 4 kernel pipelines and Warp-Specialized LBF11 NAX projectors.
const std = @import("std");
const mtl = @import("metal");
const kernels = @import("kernels.zig");
const lbf_k = @import("kernels_lbf11.zig");

const Ref = kernels.Ref;
const DenseWeight = kernels.DenseWeight;

pub const row_esc_stride: u32 = if (@hasField(lbf_k.Pipelines, "lmh_nax16_db32")) 4 else 1;

pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32, wv_out: u32 = 0, k_splits: u32 = 1 };
pub const ConvNormArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32, taps: u32, eps: f32, wv_out: u32 = 0, k_splits: u32 = 1, _pad: u32 = 0 };
pub const ActArgs = extern struct { rows: u32, width: u32, wv_out: u32 = 0, _pad: u32 = 0 };
pub const SkArgs = extern struct {
    K: u32,
    N: u32,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    k_splits: u32,
    e_base: u32,
    base_pair: u32,
    x_rows: u32 = 16,
    row_off: u32 = 0,
    row_esc_stride: u32 = row_esc_stride,
    _pad: u32 = 0,
};

pub const PrepArgs = extern struct {
    rows: u32,
    heads: u32,
    kv_heads: u32,
    pos0: u32,
    stride: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    ring: u32,
    rope: u32,
    eps: f32,
    theta: f32,
    k_splits: u32 = 1,
    _pad: u32 = 0,
};

pub const VecArgs = extern struct {
    rows: u32,
    pos0: u32,
    heads: u32,
    groups: u32,
    blocks: u32,
    chunk: u32,
    first: u32,
    scale: f32,
    hi: u32,
    window: u32,
    ring: u32,
    floor: u32,
    wv_out: u32 = 0,
    _pad: u32 = 0,
};

pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32, chunks: u32, has_lut: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32, inv_t: f32 = 1.0 };
pub const TreeWalkArgs = extern struct {
    slots: u32,
    rank: u32,
    top: u32,
    vocab: u32,
    max_nodes: u32,
    root_branch: u32,
    deep_branch: u32,
    softcap: f32,
    inv_t: f32 = 1.0,
    min_prob: f32 = 0.01,
};

pub const Pipelines = struct {
    embed_norm: mtl.Pipeline,
    norm16: mtl.Pipeline,
    conv: mtl.Pipeline,
    conv_add_norm: mtl.Pipeline,
    prep: mtl.Pipeline,
    attend: mtl.Pipeline,
    attend_merge: mtl.Pipeline,
    silu: mtl.Pipeline,
    topk32_part: mtl.Pipeline,
    topk32_join: mtl.Pipeline,
    walk: mtl.Pipeline,
    tree_walk: mtl.Pipeline,
    lbf11_wave_esc: mtl.Pipeline,
    sk_reduce: mtl.Pipeline,
    ws16_p4_c1_rm: ?mtl.Pipeline = null,
    ws16_p4_c1_xp: ?mtl.Pipeline = null,
    ws16_p4_c1_xp_sk: ?mtl.Pipeline = null,
    ws8_p2_c1_rm: ?mtl.Pipeline = null,
    n16_4sg_rm: ?mtl.Pipeline = null,
    n16_4sg_xp_sk: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        return .{
            .embed_norm = try mtl.Pipeline.init(device, lib, "nc_df2_embed_norm", false),
            .norm16 = try mtl.Pipeline.init(device, lib, "nc_df2_norm16", false),
            .conv = try mtl.Pipeline.init(device, lib, "nc_df2_conv", false),
            .conv_add_norm = try mtl.Pipeline.init(device, lib, "nc_df2_conv_add_norm", false),
            .prep = try mtl.Pipeline.init(device, lib, "nc_df2_prep", false),
            .attend = try mtl.Pipeline.init(device, lib, "nc_df2_attend", false),
            .attend_merge = try mtl.Pipeline.init(device, lib, "nc_df2_attend_merge", false),
            .silu = try mtl.Pipeline.init(device, lib, "nc_df2_silu", false),
            .topk32_part = try mtl.Pipeline.init(device, lib, "nc_df2_topk32_part", false),
            .topk32_join = try mtl.Pipeline.init(device, lib, "nc_df2_topk32_join", false),
            .walk = try mtl.Pipeline.init(device, lib, "nc_df2_walk", false),
            .tree_walk = try mtl.Pipeline.init(device, lib, "nc_df2_tree_walk", false),
            .lbf11_wave_esc = try mtl.Pipeline.init(device, lib, "nc_df2_lbf11_wave_esc", false),
            .sk_reduce = try mtl.Pipeline.init(device, lib, "nc_df2_sk_reduce", false),
            .ws16_p4_c1_rm = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_df2_ws16_p4_c1_rm"),
            .ws16_p4_c1_xp = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_df2_ws16_p4_c1_xp"),
            .ws16_p4_c1_xp_sk = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_df2_ws16_p4_c1_xp_sk"),
            .ws8_p2_c1_rm = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_df2_ws8_p2_c1_rm"),
            .n16_4sg_rm = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_df2_wvnax16_4sg_rm"),
            .n16_4sg_xp_sk = @import("kernels_load.zig").loadOptionalNax(mtl.Pipeline, device, lib, "nc_df2_wvnax16_4sg_xp_sk"),
        };
    }

    pub fn deinit(self: *Pipelines) void {
        self.embed_norm.deinit();
        self.norm16.deinit();
        self.conv.deinit();
        self.conv_add_norm.deinit();
        self.prep.deinit();
        self.attend.deinit();
        self.attend_merge.deinit();
        self.silu.deinit();
        self.topk32_part.deinit();
        self.topk32_join.deinit();
        self.walk.deinit();
        self.tree_walk.deinit();
        self.lbf11_wave_esc.deinit();
        self.sk_reduce.deinit();
        for ([_]?mtl.Pipeline{
            self.ws16_p4_c1_rm, self.ws16_p4_c1_xp, self.ws16_p4_c1_xp_sk,
            self.ws8_p2_c1_rm,  self.n16_4sg_rm,    self.n16_4sg_xp_sk,
        }) |op| if (op) |pl| pl.deinit();
    }
};

pub const Mode = enum { ws16_rm, ws16_xp, ws8_rm, n16_rm, n16_xp };

pub fn buildWaveEsc(p: *const Pipelines, e: mtl.ComputeEncoder, w: DenseWeight, wave_esc: mtl.Buffer) void {
    const lw = w.lbf11 orelse return;
    const a = SkArgs{ .K = w.K, .N = w.N, .rows = 0, .x_stride = 0, .y_stride = 0, .k_splits = 1, .e_base = lw.e_base, .base_pair = lw.base_pair };
    e.setPipeline(p.lbf11_wave_esc);
    e.setBuffer(lw.data.buf, lw.data.off, 0);
    e.setBuffer(lw.row_esc.buf, lw.row_esc.off, 1);
    e.setBuffer(wave_esc, 0, 2);
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of((w.N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn projectWvNax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    w: DenseWeight,
    wave_esc: ?mtl.Buffer,
    sk_part: ?Ref,
    y: Ref,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
    mode: Mode,
    k_splits: u32,
    defer_reduce: bool,
) u32 {
    const lw = w.lbf11 orelse return 0;
    const tn: u32 = if (mode == .ws8_rm) 8 else 16;
    const tg: u32 = switch (mode) {
        .ws8_rm => 96,
        .n16_rm, .n16_xp => 128,
        else => 160,
    };
    const n_waves = ((w.K >> 3) + 31) >> 5;
    const ks = @min(k_splits, n_waves);
    if (ks > 1) if (wave_esc) |we| if (sk_part) |sp| {
        const pipe = (switch (mode) {
            .ws16_xp => p.ws16_p4_c1_xp_sk,
            .n16_xp => p.n16_4sg_xp_sk,
            else => null,
        }) orelse return 0;
        const a = SkArgs{ .K = w.K, .N = w.N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride, .k_splits = ks, .e_base = lw.e_base, .base_pair = lw.base_pair };
        e.setPipeline(pipe);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(lw.data.buf, lw.data.off, 1);
        e.setBuffer(lw.esc.buf, lw.esc.off, 2);
        e.setBuffer(we, 0, 3);
        e.setBuffer(y.buf, y.off, 4);
        e.setBuffer(sp.buf, sp.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of((w.N + tn - 1) / tn, 1, ks), mtl.Size.of(tg, 1, 1));
        if (!defer_reduce) {
            if (e.dispatchType() == .concurrent) e.barrier();
            skReduce(p, e, sp, y, rows, w.N, y_stride, ks);
            return 1;
        }
        return ks;
    };
    const pipe = (switch (mode) {
        .ws16_rm => p.ws16_p4_c1_rm,
        .ws16_xp => p.ws16_p4_c1_xp,
        .ws8_rm => p.ws8_p2_c1_rm,
        .n16_rm => p.n16_4sg_rm,
        .n16_xp => p.ws16_p4_c1_xp,
    }) orelse return 0;
    const a = SkArgs{ .K = w.K, .N = w.N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride, .k_splits = 1, .e_base = lw.e_base, .base_pair = lw.base_pair };
    e.setPipeline(pipe);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(lw.data.buf, lw.data.off, 1);
    e.setBuffer(lw.esc.buf, lw.esc.off, 2);
    e.setBuffer(lw.row_esc.buf, lw.row_esc.off, 3);
    e.setBuffer(y.buf, y.off, 4);
    e.setBuffer(y.buf, y.off, 5);
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of((w.N + tn - 1) / tn, 1, 1), mtl.Size.of(tg, 1, 1));
    return 1;
}

pub fn skReduce(p: *const Pipelines, e: mtl.ComputeEncoder, sp: Ref, y: Ref, rows: u32, N: u32, y_stride: u32, ks: u32) void {
    const a = SkArgs{ .K = 0, .N = N, .rows = rows, .x_stride = 0, .y_stride = y_stride, .k_splits = ks, .e_base = 0, .base_pair = 0 };
    e.setPipeline(p.sk_reduce);
    e.setBuffer(sp.buf, sp.off, 0);
    e.setBuffer(y.buf, y.off, 1);
    e.setValue(a, 2);
    e.dispatchGroups(mtl.Size.of(((N + 3) / 4 + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn project(p: *const Pipelines, k: *const kernels.Kernels, e: mtl.ComputeEncoder, x: Ref, w: DenseWeight, y: Ref, rows: u32, x_stride: u32, y_stride: u32, prefer_lbf11: bool) void {
    _ = p;
    if (rows <= 5 and prefer_lbf11) if (w.lbf11) |lw| {
        k.lbf11.dense(e, x, lw, y, false, w.K, w.N, rows, x_stride, y_stride, 0.0, null);
        return;
    };
    if (rows >= 6 and rows <= 16 and w.K % 8 == 0) {
        const ti: usize = if (rows <= 8) 0 else if (rows <= 12) 1 else 2;
        const a = kernels.DenseArgs{ .K = w.K, .N = w.N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride };
        e.setPipeline(k.bf16_u4_tree_bf16[ti]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.w.buf, w.w.off, 1);
        e.setBuffer(y.buf, y.off, 2);
        e.setValue(a, 3);
        e.dispatchGroups(mtl.Size.of((w.N + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    k.dense(e, x, w, y, false, .{ .K = w.K, .N = w.N, .rows = rows, .x_stride = x_stride, .y_stride = y_stride });
}

pub fn embedNorm(p: *const Pipelines, e: mtl.ComputeEncoder, ids: Ref, table: Ref, nw: Ref, resid: Ref, out: Ref, out_wv: Ref, a: NormArgs) void {
    e.setPipeline(p.embed_norm);
    e.setBuffer(ids.buf, ids.off, 0);
    e.setBuffer(table.buf, table.off, 1);
    e.setBuffer(nw.buf, nw.off, 2);
    e.setValue(a, 3);
    e.setBuffer(resid.buf, resid.off, 4);
    e.setBuffer(out.buf, out.off, 5);
    e.setBuffer(out_wv.buf, out_wv.off, 6);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}
pub fn norm16(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: Ref, out: Ref, a: NormArgs) void {
    e.setPipeline(p.norm16);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setValue(a, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}
pub fn conv(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, dyn: Ref, base: Ref, out: Ref, sk_part: Ref, a: ConvArgs) void {
    e.setPipeline(p.conv);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(dyn.buf, dyn.off, 1);
    e.setBuffer(base.buf, base.off, 2);
    e.setValue(a, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setBuffer(sk_part.buf, sk_part.off, 5);
    const w4 = (a.width + 3) / 4;
    e.dispatchGroups(mtl.Size.of((w4 + 127) / 128, a.rows, 1), mtl.Size.of(128, 1, 1));
}
pub fn convAddNorm(p: *const Pipelines, e: mtl.ComputeEncoder, r: Ref, x: Ref, d: Ref, base: Ref, nw: Ref, out: Ref, out_wv: Ref, sk_part: Ref, a: ConvNormArgs) void {
    e.setPipeline(p.conv_add_norm);
    e.setBuffer(r.buf, r.off, 0);
    e.setBuffer(x.buf, x.off, 1);
    e.setBuffer(d.buf, d.off, 2);
    e.setBuffer(base.buf, base.off, 3);
    e.setBuffer(nw.buf, nw.off, 4);
    e.setValue(a, 5);
    e.setBuffer(out.buf, out.off, 6);
    e.setBuffer(out_wv.buf, out_wv.off, 7);
    e.setBuffer(sk_part.buf, sk_part.off, 8);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(768, 1, 1));
}
pub fn prep(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, qw: Ref, kw: Ref, q: Ref, k_ring: Ref, v_ring: Ref, sk_part: Ref, a: PrepArgs) void {
    e.setPipeline(p.prep);
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(qw.buf, qw.off, 1);
    e.setBuffer(kw.buf, kw.off, 2);
    e.setValue(a, 3);
    e.setBuffer(q.buf, q.off, 4);
    e.setBuffer(k_ring.buf, k_ring.off, 5);
    e.setBuffer(v_ring.buf, v_ring.off, 6);
    e.setBuffer(sk_part.buf, sk_part.off, 7);
    e.dispatchGroups(mtl.Size.of(a.heads + a.kv_heads, a.rows, 1), mtl.Size.of(32, 1, 1));
}
pub fn attend(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, k_ring: Ref, v_ring: Ref, pm: Ref, pl: Ref, po: Ref, direct_out: Ref, a: VecArgs) void {
    const g = a.heads / a.groups;
    const gt = (g + 3) / 4;
    e.setPipeline(p.attend);
    e.setBuffer(q.buf, q.off, 0);
    e.setBuffer(k_ring.buf, k_ring.off, 1);
    e.setBuffer(v_ring.buf, v_ring.off, 2);
    e.setValue(a, 3);
    e.setBuffer(pm.buf, pm.off, 4);
    e.setBuffer(pl.buf, pl.off, 5);
    e.setBuffer(po.buf, po.off, 6);
    e.setBuffer(direct_out.buf, direct_out.off, 7);
    e.dispatchGroups(mtl.Size.of(a.groups * gt, a.rows, a.blocks), mtl.Size.of(32, @min(g, 4), 1));
}
pub fn attendMerge(p: *const Pipelines, e: mtl.ComputeEncoder, pm: Ref, pl: Ref, po: Ref, out: Ref, a: VecArgs) void {
    e.setPipeline(p.attend_merge);
    e.setBuffer(pm.buf, pm.off, 0);
    e.setBuffer(pl.buf, pl.off, 1);
    e.setBuffer(po.buf, po.off, 2);
    e.setValue(a, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(32, 1, 1));
}
pub fn silu(p: *const Pipelines, e: mtl.ComputeEncoder, gu: Ref, out: Ref, a: ActArgs) void {
    e.setPipeline(p.silu);
    e.setBuffer(gu.buf, gu.off, 0);
    e.setValue(a, 1);
    e.setBuffer(out.buf, out.off, 2);
    const w4 = (a.width + 3) / 4;
    e.dispatchGroups(mtl.Size.of((w4 + 255) / 256, a.rows, 1), mtl.Size.of(256, 1, 1));
}
pub fn topk32Part(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, pvals: Ref, pids: Ref, lut: Ref, a: TopkArgs) void {
    e.setPipeline(p.topk32_part);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setValue(a, 1);
    e.setBuffer(pvals.buf, pvals.off, 2);
    e.setBuffer(pids.buf, pids.off, 3);
    e.setBuffer(lut.buf, lut.off, 4);
    e.dispatchGroups(mtl.Size.of(a.chunks, a.rows, 1), mtl.Size.of(256, 1, 1));
}
pub fn topk32Join(p: *const Pipelines, e: mtl.ComputeEncoder, pvals: Ref, pids: Ref, vals: Ref, ids: Ref, a: TopkArgs) void {
    e.setPipeline(p.topk32_join);
    e.setBuffer(pvals.buf, pvals.off, 0);
    e.setBuffer(pids.buf, pids.off, 1);
    e.setValue(a, 2);
    e.setBuffer(vals.buf, vals.off, 3);
    e.setBuffer(ids.buf, ids.off, 4);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}
pub fn walk(p: *const Pipelines, e: mtl.ComputeEncoder, uv: Ref, ui: Ref, hid: Ref, pred: Ref, succ: Ref, seq: Ref, probs_out: Ref, a: WalkArgs) void {
    e.setPipeline(p.walk);
    e.setBuffer(uv.buf, uv.off, 0);
    e.setBuffer(ui.buf, ui.off, 1);
    e.setBuffer(hid.buf, hid.off, 2);
    e.setBuffer(pred.buf, pred.off, 3);
    e.setBuffer(succ.buf, succ.off, 4);
    e.setValue(a, 5);
    e.setBuffer(seq.buf, seq.off, 6);
    e.setBuffer(probs_out.buf, probs_out.off, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}
pub fn treeWalk(p: *const Pipelines, e: mtl.ComputeEncoder, uv: Ref, ui: Ref, hid: Ref, pred: Ref, succ: Ref, seq: Ref, probs_out: Ref, parents_out: Ref, a: TreeWalkArgs) void {
    e.setPipeline(p.tree_walk);
    e.setBuffer(uv.buf, uv.off, 0);
    e.setBuffer(ui.buf, ui.off, 1);
    e.setBuffer(hid.buf, hid.off, 2);
    e.setBuffer(pred.buf, pred.off, 3);
    e.setBuffer(succ.buf, succ.off, 4);
    e.setValue(a, 5);
    e.setBuffer(seq.buf, seq.off, 6);
    e.setBuffer(probs_out.buf, probs_out.off, 7);
    e.setBuffer(parents_out.buf, parents_out.off, 8);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(1024, 1, 1));
}

test "NemoChonk DFlash2 kernel ABI sizes match Metal structs" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(NormArgs));
    try t.expectEqual(@as(usize, 32), @sizeOf(ConvArgs));
    try t.expectEqual(@as(usize, 56), @sizeOf(PrepArgs));
    try t.expectEqual(@as(usize, 56), @sizeOf(VecArgs));
    try t.expectEqual(@as(usize, 16), @sizeOf(ActArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(TopkArgs));
    try t.expectEqual(@as(usize, 40), @sizeOf(ConvNormArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(WalkArgs));
    try t.expectEqual(@as(usize, 40), @sizeOf(TreeWalkArgs));
    try t.expectEqual(@as(usize, 48), @sizeOf(SkArgs));
}
