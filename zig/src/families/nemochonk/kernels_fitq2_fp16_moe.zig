//! Zero-parity 1-pass FP16 NAX routed MoE orchestration for FITQ 2.0 prefill.
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");
const kf = @import("kernels_fitq2.zig");
const exm = @import("kernels_fitq2_exact.zig");
const kf16 = @import("kernels_fitq2_fp16_dense.zig");

const Ref = abi.Ref;
const MoeW = kf.MoeW;
const ExactScratch = exm.ExactScratch;
const ExactPipelines = exm.ExactPipelines;
const ExactArgs = exm.ExactArgs;

const hot_thr: u32 = 128;

pub const MoeFp16Pipelines = struct {
    gather: mtl.Pipeline,
    split: mtl.Pipeline,
    prep: mtl.Pipeline,
    gu_to_dn: mtl.Pipeline,
    nax: bool = false,
    hot_128x128: ?mtl.Pipeline = null,
    otf_128: ?mtl.Pipeline = null,
    otf_dn256: ?mtl.Pipeline = null,

    pub fn init(device: mtl.Device, lib: mtl.Library) !MoeFp16Pipelines {
        var p: MoeFp16Pipelines = .{
            .gather = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_gather_fp16", false),
            .split = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_split_fp16", false),
            .prep = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_prep_fp16", false),
            .gu_to_dn = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_gu_to_dn_fp16", false),
        };
        errdefer p.deinit();
        if (device.tensorUnits()) {
            p.hot_128x128 = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_hot_128x128", false);
            p.otf_128 = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_otf_128", false);
            p.otf_dn256 = try mtl.Pipeline.init(device, lib, "nc_fq2_moe_otf_dn256", false);
            p.nax = true;
        }
        return p;
    }

    pub fn deinit(p: *MoeFp16Pipelines) void {
        p.gather.deinit();
        p.split.deinit();
        p.prep.deinit();
        p.gu_to_dn.deinit();
        if (p.hot_128x128) |x| x.deinit();
        if (p.otf_128) |x| x.deinit();
        if (p.otf_dn256) |x| x.deinit();
    }
};

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn fits(buf: mtl.Buffer, off: usize, need: usize) bool {
    return kf.fitsSpan(off, need, buf.length());
}

pub const Layout = struct {
    x_uniq: Ref,
    x_gu: Ref,
    x_dn: Ref,
    invs_tok: Ref,
    invs_gu: Ref,
    invs_dn: Ref,
    y_raw: Ref,
    hot_w: Ref,
    ind: Ref,
    boff: Ref,
    bcnt: Ref,
    rids: Ref,
    hot_eids: Ref,
    hot_tiles: Ref,
    all_tiles: Ref,
    gu_cold: Ref,
    dn_small: Ref,
    pairs: u32,
    max_hot: u32,
};

pub fn layout(es: ExactScratch, rows: u32, topk: u32, inter: u32, latent: u32) Layout {
    const pairs: usize = @as(usize, rows) * topk;
    const xu = alignUp(@as(usize, rows) * latent * 2, 256);
    const xg = alignUp(pairs * latent * 2, 256);
    const it = alignUp(@as(usize, rows) * 4, 256);
    const ig = alignUp(pairs * 4, 256);
    const cap: usize = es.y_i64.buf.length() - es.y_i64.off;
    const max_hot: u32 = @intCast(@min(cap / (@as(usize, inter) * latent * 2), 512));
    return .{
        .x_uniq = es.xs,
        .x_gu = es.xs.at(xu),
        .x_dn = es.xs.at(xu + xg),
        .invs_tok = es.meta,
        .invs_gu = es.meta.at(it),
        .invs_dn = es.meta.at(it + ig),
        .y_raw = es.y_raw,
        .hot_w = es.y_i64,
        .ind = es.ind,
        .boff = es.boff,
        .bcnt = es.bcnt,
        .rids = es.rids,
        .hot_eids = es.xi,
        .hot_tiles = es.xi.at(4096),
        .all_tiles = es.xi.at(alignUp(131072 + pairs * 8, 256)),
        .gu_cold = es.xi.at(alignUp(alignUp(131072 + pairs * 8, 256) + pairs * 8, 256)),
        .dn_small = es.xi.at(65536),
        .pairs = @intCast(pairs),
        .max_hot = max_hot,
    };
}

pub fn moeShapeOk(mw: *const MoeW, rows: u32, topk: u32) bool {
    if (rows < 64 or mw.code != 9 or topk == 0 or mw.experts == 0 or mw.latent == 0) return false;
    return (mw.inter & 127) == 0 and (mw.latent & 127) == 0 and mw.inter <= 7168;
}

pub const Spans = struct { xs: usize, meta: usize, y_raw: usize, xi: usize, y_i64: usize };

pub fn moeSpans(rows: u32, topk: u32, inter: u32, latent: u32) Spans {
    const pairs: usize = @as(usize, rows) * topk;
    const xu = alignUp(@as(usize, rows) * latent * 2, 256);
    const xg = alignUp(pairs * latent * 2, 256);
    const xd = pairs * inter * 2;
    const it = alignUp(@as(usize, rows) * 4, 256);
    const ig = alignUp(pairs * 4, 256);
    const all_off = alignUp(131072 + pairs * 8, 256);
    const gc_off = alignUp(all_off + pairs * 8, 256);
    return .{
        .xs = alignUp(xu, 256) + xg + xd,
        .meta = it + ig + pairs * 4,
        .y_raw = pairs * inter * 4,
        .xi = gc_off + pairs * 8,
        .y_i64 = @as(usize, inter) * latent * 2,
    };
}

pub fn canMoe(p: *const MoeFp16Pipelines, mw: *const MoeW, rows: u32, topk: u32, es: ExactScratch) bool {
    if (!p.nax or p.otf_128 == null or !moeShapeOk(mw, rows, topk)) return false;
    const l = layout(es, rows, topk, mw.inter, mw.latent);
    const s = moeSpans(rows, topk, mw.inter, mw.latent);
    if (!fits(es.xs.buf, es.xs.off, s.xs)) return false;
    if (!fits(es.meta.buf, es.meta.off, s.meta)) return false;
    if (!fits(es.y_raw.buf, es.y_raw.off, s.y_raw)) return false;
    if (!fits(es.xi.buf, es.xi.off, s.xi)) return false;
    if (!fits(es.y_i64.buf, es.y_i64.off, s.y_i64)) return false;
    return l.max_hot >= 1;
}

pub fn bucketOnly(p: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout, tids: Ref, topk: u32, es: ExactScratch) void {
    const a = ExactArgs{ .m = l.pairs, .n = 0, .k = 0, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = topk, .num_experts = mw.experts };
    e.setPipeline(p.bucket_build);
    e.setBuffer(tids.buf, tids.off, 0);
    e.setBuffer(l.boff.buf, l.boff.off, 1);
    e.setBuffer(l.bcnt.buf, l.bcnt.off, 2);
    e.setBuffer(l.rids.buf, l.rids.off, 3);
    e.setBuffer(es.cur.buf, es.cur.off, 4);
    e.setValue(a, 5);
    e.setBuffer(l.ind.buf, l.ind.off, 6);
    e.setBuffer(es.xi.buf, es.xi.off, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn splitOnly(p: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout, topk: u32) void {
    const a = ExactArgs{ .m = l.pairs, .n = mw.inter, .k = mw.latent, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = topk, .num_experts = mw.experts, .grid_y = l.max_hot, .flags = 1, .pad0 = hot_thr, .pad1 = mw.latent, .pad2 = mw.inter };
    e.setPipeline(p.split);
    e.setBuffer(l.bcnt.buf, l.bcnt.off, 0);
    e.setBuffer(l.hot_eids.buf, l.hot_eids.off, 1);
    e.setBuffer(l.hot_tiles.buf, l.hot_tiles.off, 2);
    e.setBuffer(l.ind.buf, l.ind.off, 3);
    e.setValue(a, 4);
    e.setBuffer(l.all_tiles.buf, l.all_tiles.off, 5);
    e.setBuffer(l.gu_cold.buf, l.gu_cold.off, 6);
    e.setBuffer(l.dn_small.buf, l.dn_small.off, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn prepare(fp: *const kf16.Fp16Pipelines, pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, lat_in: Ref, rows: u32, topk: u32, l: Layout, es: ExactScratch) void {
    _ = kf16.prepX(fp, e, lat_in, rows, mw.latent, mw.latent, false, 0.0, es);
    sync(e);
    const a = ExactArgs{ .m = l.pairs, .n = 0, .k = mw.latent, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = topk, .num_experts = mw.experts };
    e.setPipeline(pm.gather);
    e.setBuffer(l.x_uniq.buf, l.x_uniq.off, 0);
    e.setBuffer(l.invs_tok.buf, l.invs_tok.off, 1);
    e.setBuffer(l.rids.buf, l.rids.off, 2);
    e.setBuffer(l.x_gu.buf, l.x_gu.off, 3);
    e.setBuffer(l.invs_gu.buf, l.invs_gu.off, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of((l.pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn prepHot(pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout, gu: bool) void {
    const N: u32 = if (gu) mw.inter else mw.latent;
    const K: u32 = if (gu) mw.latent else mw.inter;
    const a = ExactArgs{ .m = l.pairs, .n = N, .k = K, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = 10, .num_experts = mw.experts, .flags = if (gu) 0 else 2 };
    e.setPipeline(pm.prep);
    e.setBuffer(mw.w_slab0, 0, 0);
    e.setBuffer(mw.w_slab1, 0, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(if (gu) mw.gu_descs else mw.dn_descs, 0, 3);
    e.setBuffer(l.hot_eids.buf, l.hot_eids.off, 4);
    e.setBuffer(l.hot_w.buf, l.hot_w.off, 5);
    e.setBuffer(mw.shared_gu_sign_in.buf, mw.shared_gu_sign_in.off, 6);
    e.setValue(a, 7);
    const off: u32 = if (gu) 44 else 48;
    e.dispatchIndirect(l.ind.buf, l.ind.off + off * 4, mtl.Size.of(256, 1, 1));
    sync(e);
}

pub fn runHot(pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout) void {
    const N: u32 = mw.inter;
    const K: u32 = mw.latent;
    const a = ExactArgs{ .m = l.pairs, .n = N, .k = K, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = 10, .num_experts = mw.experts, .pad0 = N * K };
    e.setPipeline(pm.hot_128x128.?);
    e.setBuffer(l.x_gu.buf, l.x_gu.off, 0);
    e.setBuffer(l.hot_w.buf, l.hot_w.off, 1);
    e.setBuffer(mw.s_slab, 0, 2);
    e.setBuffer(mw.gu_descs, 0, 3);
    e.setBuffer(l.hot_eids.buf, l.hot_eids.off, 4);
    e.setBuffer(l.hot_tiles.buf, l.hot_tiles.off, 5);
    e.setBuffer(l.boff.buf, l.boff.off, 6);
    e.setBuffer(l.bcnt.buf, l.bcnt.off, 7);
    e.setBuffer(l.rids.buf, l.rids.off, 8);
    e.setBuffer(l.invs_gu.buf, l.invs_gu.off, 9);
    e.setBuffer(l.y_raw.buf, l.y_raw.off, 10);
    e.setValue(a, 11);
    e.dispatchIndirect(l.ind.buf, l.ind.off + 20 * 4, mtl.Size.of(256, 1, 1));
}

pub fn runOtfAll(pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout) void {
    const a = ExactArgs{ .m = l.pairs, .n = mw.latent, .k = mw.inter, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = 10, .num_experts = mw.experts, .flags = 2 };
    e.setPipeline(pm.otf_dn256.?);
    e.setBuffer(l.x_dn.buf, l.x_dn.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(mw.dn_descs, 0, 4);
    e.setBuffer(l.hot_eids.buf, l.hot_eids.off, 5);
    e.setBuffer(l.all_tiles.buf, l.all_tiles.off, 6);
    e.setBuffer(l.boff.buf, l.boff.off, 7);
    e.setBuffer(l.bcnt.buf, l.bcnt.off, 8);
    e.setBuffer(l.rids.buf, l.rids.off, 9);
    e.setBuffer(mw.shared_gu_sign_in.buf, mw.shared_gu_sign_in.off, 10);
    e.setBuffer(l.invs_dn.buf, l.invs_dn.off, 11);
    e.setBuffer(l.y_raw.buf, l.y_raw.off, 12);
    e.setValue(a, 13);
    e.dispatchIndirect(l.ind.buf, l.ind.off + 64 * 4, mtl.Size.of(256, 1, 1));
}

pub fn runOtfDnSmall(pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout) void {
    const a = ExactArgs{ .m = l.pairs, .n = mw.latent, .k = mw.inter, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = 10, .num_experts = mw.experts, .flags = 2 };
    e.setPipeline(pm.otf_128.?);
    e.setBuffer(l.x_dn.buf, l.x_dn.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(mw.dn_descs, 0, 4);
    e.setBuffer(l.hot_eids.buf, l.hot_eids.off, 5);
    e.setBuffer(l.dn_small.buf, l.dn_small.off, 6);
    e.setBuffer(l.boff.buf, l.boff.off, 7);
    e.setBuffer(l.bcnt.buf, l.bcnt.off, 8);
    e.setBuffer(l.rids.buf, l.rids.off, 9);
    e.setBuffer(mw.shared_gu_sign_in.buf, mw.shared_gu_sign_in.off, 10);
    e.setBuffer(l.invs_dn.buf, l.invs_dn.off, 11);
    e.setBuffer(l.y_raw.buf, l.y_raw.off, 12);
    e.setValue(a, 13);
    e.dispatchIndirect(l.ind.buf, l.ind.off + 36 * 4, mtl.Size.of(256, 1, 1));
}

pub fn runOtfGuCold(pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout) void {
    const a = ExactArgs{ .m = l.pairs, .n = mw.inter, .k = mw.latent, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = 10, .num_experts = mw.experts, .flags = 0 };
    e.setPipeline(pm.otf_128.?);
    e.setBuffer(l.x_gu.buf, l.x_gu.off, 0);
    e.setBuffer(mw.w_slab0, 0, 1);
    e.setBuffer(mw.w_slab1, 0, 2);
    e.setBuffer(mw.s_slab, 0, 3);
    e.setBuffer(mw.gu_descs, 0, 4);
    e.setBuffer(l.hot_eids.buf, l.hot_eids.off, 5);
    e.setBuffer(l.gu_cold.buf, l.gu_cold.off, 6);
    e.setBuffer(l.boff.buf, l.boff.off, 7);
    e.setBuffer(l.bcnt.buf, l.bcnt.off, 8);
    e.setBuffer(l.rids.buf, l.rids.off, 9);
    e.setBuffer(mw.shared_gu_sign_in.buf, mw.shared_gu_sign_in.off, 10);
    e.setBuffer(l.invs_gu.buf, l.invs_gu.off, 11);
    e.setBuffer(l.y_raw.buf, l.y_raw.off, 12);
    e.setValue(a, 13);
    e.dispatchIndirect(l.ind.buf, l.ind.off + 67 * 4, mtl.Size.of(256, 1, 1));
}

pub fn runGuToDn(pm: *const MoeFp16Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout, tids: Ref, topk: u32, clamp_scale: f32) void {
    sync(e);
    const a = ExactArgs{ .m = l.pairs, .n = mw.inter, .k = mw.inter, .code = 9, .slices = 0, .split_k = 1, .dst_stride = 0, .col_off = 0, .top_k = topk, .num_experts = mw.experts, .clamp_scale = clamp_scale };
    e.setPipeline(pm.gu_to_dn);
    e.setBuffer(l.y_raw.buf, l.y_raw.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(mw.gu_descs, 0, 2);
    e.setBuffer(tids.buf, tids.off, 3);
    e.setBuffer(l.rids.buf, l.rids.off, 4);
    e.setBuffer(l.x_dn.buf, l.x_dn.off, 5);
    e.setBuffer(l.invs_dn.buf, l.invs_dn.off, 6);
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(l.pairs, 1, 1), mtl.Size.of(128, 1, 1));
    sync(e);
}

pub fn runRot(ex: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, l: Layout, tids: Ref, xp_out: Ref, topk: u32) void {
    sync(e);
    const a = ExactArgs{ .m = l.pairs, .n = mw.latent, .k = mw.inter, .code = 9, .slices = 0, .split_k = 1, .dst_stride = mw.latent, .col_off = 0, .top_k = topk, .num_experts = mw.experts };
    e.setPipeline(ex.moe_rot128_out);
    e.setBuffer(l.y_raw.buf, l.y_raw.off, 0);
    e.setBuffer(mw.s_slab, 0, 1);
    e.setBuffer(mw.dn_descs, 0, 2);
    e.setBuffer(tids.buf, tids.off, 3);
    e.setBuffer(xp_out.buf, xp_out.off, 4);
    e.setValue(a, 5);
    e.dispatchGroups(mtl.Size.of(((mw.latent >> 7) + 3) / 4, l.pairs, 1), mtl.Size.of(128, 1, 1));
    sync(e);
}

pub fn moeChunkH(fp: *const kf16.Fp16Pipelines, pm: *const MoeFp16Pipelines, ex: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, lat_in: Ref, tids: Ref, xp_out: Ref, rows: u32, topk: u32, clamp_scale: f32, es: ExactScratch) void {
    const l = layout(es, rows, topk, mw.inter, mw.latent);
    prepare(fp, pm, e, mw, lat_in, rows, topk, l, es);
    prepHot(pm, e, mw, l, true);
    runHot(pm, e, mw, l);
    runOtfGuCold(pm, e, mw, l);
    runGuToDn(pm, e, mw, l, tids, topk, clamp_scale);
    runOtfAll(pm, e, mw, l);
    runOtfDnSmall(pm, e, mw, l);
    runRot(ex, e, mw, l, tids, xp_out, topk);
}

pub fn moeChunk(fp: *const kf16.Fp16Pipelines, pm: *const MoeFp16Pipelines, ex: *const ExactPipelines, e: mtl.ComputeEncoder, mw: *const MoeW, lat_in: Ref, tids: Ref, xp_out: Ref, rows: u32, topk: u32, clamp_scale: f32, es: ExactScratch) void {
    moeChunkH(fp, pm, ex, e, mw, lat_in, tids, xp_out, rows, topk, clamp_scale, es);
}

test "FITQ2 FP16 MoE host shapes and spans" {
    try std.testing.expectEqual(@as(usize, 256), alignUp(1, 256));
    var mw: MoeW = undefined;
    mw.inter = 512;
    mw.latent = 256;
    mw.experts = 4;
    mw.code = 9;
    try std.testing.expect(moeShapeOk(&mw, 64, 2));
    try std.testing.expect(!moeShapeOk(&mw, 63, 2));
    var bad = mw;
    bad.code = 12;
    try std.testing.expect(!moeShapeOk(&bad, 64, 2));
    bad = mw;
    bad.inter = 520;
    try std.testing.expect(!moeShapeOk(&bad, 64, 2));
    bad = mw;
    bad.latent = 120;
    try std.testing.expect(!moeShapeOk(&bad, 64, 2));
    bad = mw;
    bad.inter = 7296;
    try std.testing.expect(!moeShapeOk(&bad, 64, 2));
    bad = mw;
    bad.inter = 7168;
    try std.testing.expect(moeShapeOk(&bad, 64, 2));
    try std.testing.expect(!moeShapeOk(&mw, 64, 0));
    bad = mw;
    bad.experts = 0;
    try std.testing.expect(!moeShapeOk(&bad, 64, 2));
    bad = mw;
    bad.latent = 0;
    try std.testing.expect(!moeShapeOk(&bad, 64, 2));
    const s = moeSpans(64, 2, 512, 256);
    try std.testing.expectEqual(@as(usize, 32768 + 65536 + 131072), s.xs);
    try std.testing.expectEqual(@as(usize, 256 + 512 + 512), s.meta);
    try std.testing.expectEqual(@as(usize, 128 * 512 * 4), s.y_raw);
    try std.testing.expectEqual(@as(usize, 134144), s.xi);
    try std.testing.expectEqual(@as(usize, 512 * 256 * 2), s.y_i64);
    var p: MoeFp16Pipelines = undefined;
    p.nax = false;
    p.otf_128 = null;
    try std.testing.expect(!canMoe(&p, &mw, 64, 2, undefined));
    p.nax = true;
    try std.testing.expect(!canMoe(&p, &mw, 64, 2, undefined));
}
