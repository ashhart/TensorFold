//! Lossless FITQ 2.0 Metal 3.2 pipeline table and dispatch helpers for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const cb = @import("core_bridge");
const abi = @import("kernels_abi.zig");

const fq2 = cb.fitq2_metal;
const moe2 = cb.fitq2_moe_metal;
const Ref = abi.Ref;

pub const chunk_max: u32 = 4;

pub fn align256(v: usize) usize {
    return (v + 255) & ~@as(usize, 255);
}

pub fn fitsSpan(off: usize, need: usize, len: usize) bool {
    return off <= len and need <= len - off;
}

pub const BridgeArgs = extern struct {
    rows: u32,
    n: u32,
    src_stride: u32 = 0,
    dst_stride: u32 = 0,
    col_off: u32 = 0,
    top_k: u32 = 10,
    eps: f32 = 1e-5,
    clamp_scale: f32 = 16.0,
};

pub const DenseW = struct {
    streams: Ref,
    s_row: Ref,
    sign_in: ?Ref = null,
    out_signs: ?Ref = null,
    n: u32,
    k: u32,
    code: u32,
    rot_in: u32 = 128,
    rot_out: u32 = 128,
};

pub const MoeW = struct {
    w_slab0: mtl.Buffer,
    w_slab1: mtl.Buffer,
    s_slab: mtl.Buffer,
    gu_descs: mtl.Buffer,
    dn_descs: mtl.Buffer,
    shared_gu_sign_in: Ref,
    inter: u32,
    latent: u32,
    experts: u32,
    code: u32,
};

pub const ScratchRefs = struct {
    x_f32: Ref,
    x_rot: Ref,
    partial: Ref,
    tmp_y: Ref,
    moe_act_rot: Ref,
    dummy_y: Ref,
};

pub const DenseOp = struct {
    w: DenseW,
    dst: Ref,
    y_stride: u32,
    col_off: u32 = 0,
    out_f32: bool = false,
    clamp_scale: f32 = 0.0,
    x_rot: Ref,
    partial: Ref,
    tmp_y: Ref,
};

pub const Pipelines = struct {
    bf16_to_f32: mtl.Pipeline,
    bf16_rot128_in: mtl.Pipeline,
    clamped_relu2_bf16: mtl.Pipeline,
    scatter_rows_bf16: mtl.Pipeline,
    combine_norm: mtl.Pipeline,
    combine_norm_rot128: mtl.Pipeline,
    rot128_in: mtl.Pipeline,
    reduce_sk: mtl.Pipeline,
    reduce_sk_rot128: mtl.Pipeline,
    dense_pipes: [fq2.entries.len]?mtl.Pipeline = @splat(null),
    moe_pipes: [moe2.entries.len]?mtl.Pipeline = @splat(null),

    pub fn init(device: mtl.Device, lib: mtl.Library) !Pipelines {
        var p: Pipelines = .{
            .bf16_to_f32 = try mtl.Pipeline.init(device, lib, "nc_fq2_bf16_to_f32", false),
            .bf16_rot128_in = try mtl.Pipeline.init(device, lib, "nc_fq2_bf16_rot128_in", false),
            .clamped_relu2_bf16 = try mtl.Pipeline.init(device, lib, "nc_fq2_clamped_relu2_bf16", false),
            .scatter_rows_bf16 = try mtl.Pipeline.init(device, lib, "nc_fq2_scatter_rows_bf16", false),
            .combine_norm = try mtl.Pipeline.init(device, lib, "nc_fq2_combine_norm", false),
            .combine_norm_rot128 = try mtl.Pipeline.init(device, lib, "nc_fq2_combine_norm_rot128", false),
            .rot128_in = try mtl.Pipeline.init(device, lib, "tf_fitq2_rot128_in", false),
            .reduce_sk = try mtl.Pipeline.init(device, lib, "tf_fitq2_gemv_reduce_sk", false),
            .reduce_sk_rot128 = try mtl.Pipeline.init(device, lib, "tf_fitq2_gemv_reduce_sk_rot128", false),
        };
        errdefer p.deinit();
        inline for (fq2.entries, 0..) |ent, i| {
            if (std.mem.startsWith(u8, ent.symbol, "tf_fitq2_gemv_bw_") or std.mem.startsWith(u8, ent.symbol, "tf_fitq2_gemv_plain8_")) {
                p.dense_pipes[i] = try mtl.Pipeline.init(device, lib, ent.symbol, false);
            }
        }
        inline for (moe2.entries, 0..) |ent, i| {
            p.moe_pipes[i] = try mtl.Pipeline.init(device, lib, ent.symbol, false);
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.bf16_to_f32.deinit();
        p.bf16_rot128_in.deinit();
        p.clamped_relu2_bf16.deinit();
        p.scatter_rows_bf16.deinit();
        p.combine_norm.deinit();
        p.combine_norm_rot128.deinit();
        p.rot128_in.deinit();
        p.reduce_sk.deinit();
        p.reduce_sk_rot128.deinit();
        for (p.dense_pipes) |opt| if (opt) |pipe| pipe.deinit();
        for (p.moe_pipes) |opt| if (opt) |pipe| pipe.deinit();
    }

    fn densePipe(p: *const Pipelines, sym: []const u8) mtl.Pipeline {
        for (fq2.entries, 0..) |ent, i| {
            if (std.mem.eql(u8, ent.symbol, sym)) return p.dense_pipes[i].?;
        }
        unreachable;
    }

    fn moePipe(p: *const Pipelines, sym: []const u8) mtl.Pipeline {
        for (moe2.entries, 0..) |ent, i| {
            if (std.mem.eql(u8, ent.symbol, sym)) return p.moe_pipes[i].?;
        }
        unreachable;
    }

    pub fn sync(e: mtl.ComputeEncoder) void {
        if (e.dispatchType() == .concurrent) e.barrier();
    }

    pub fn partialBytes(rows: u32, w: DenseW) usize {
        const sk = fq2.chooseSplitKForRows(w.n, w.k, rows, w.code);
        return align256(@as(usize, rows) * sk * w.n * 4);
    }

    /// Encode fused BF16 -> [optional clamped_relu2] -> sign_in -> FWHT128 -> FP32 (no barrier).
    pub fn encodeRotIn(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x_bf16: Ref,
        sign_in: ?Ref,
        x_rot_dst: Ref,
        rows: u32,
        k: u32,
        x_stride: u32,
        clamp_scale: f32,
        dummy: Ref,
    ) void {
        const si = sign_in orelse dummy;
        const has_si: u32 = if (sign_in != null) 1 else 0;
        e.setPipeline(p.bf16_rot128_in);
        e.setBuffer(x_bf16.buf, x_bf16.off, 0);
        e.setBuffer(si.buf, si.off, 1);
        e.setBuffer(x_rot_dst.buf, x_rot_dst.off, 2);
        e.setValue(BridgeArgs{
            .rows = rows,
            .n = k,
            .src_stride = x_stride,
            .top_k = has_si,
            .clamp_scale = clamp_scale,
        }, 3);
        const kb = k >> 7;
        e.dispatchGroups(mtl.Size.of(kb, rows, 1), mtl.Size.of(32, 1, 1));
    }

    pub fn prepRotIn(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x_bf16: Ref,
        sign_in: ?Ref,
        rows: u32,
        k: u32,
        x_stride: u32,
        sr: ScratchRefs,
    ) void {
        p.encodeRotIn(e, x_bf16, sign_in, sr.x_rot, rows, k, x_stride, 0.0, sr.dummy_y);
        sync(e);
    }

    fn gemvArgsFor(w: DenseW, rows: u32, out_f32: bool) fq2.GemvArgs {
        return .{
            .n = w.n,
            .k = w.k,
            .rows = rows,
            .rot_out = w.rot_out,
            .has_out_signs = @intFromBool(w.out_signs != null),
            .out_f32 = @intFromBool(out_f32),
            .split_k = fq2.chooseSplitKForRows(w.n, w.k, rows, w.code),
            .code = w.code,
        };
    }

    pub fn encodeDenseGemv(p: *const Pipelines, e: mtl.ComputeEncoder, op: DenseOp, rows: u32) void {
        const args = gemvArgsFor(op.w, rows, op.out_f32);
        const sym = fq2.gemvKernel(args) catch @panic("fq2 gemvKernel failed");
        const direct_out = (rows == 1 or op.y_stride == op.w.n);
        const elem_b: usize = if (op.out_f32) 4 else 2;
        const y_ref = if (direct_out) op.dst.at(@as(usize, op.col_off) * elem_b) else op.tmp_y;
        fq2.encodeGemvG1(e, p.densePipe(sym), sym, op.w.streams, op.w.s_row, op.x_rot, y_ref, op.partial, args) catch @panic("fq2 encodeGemvG1 failed");
    }

    pub fn encodeDenseReduce(p: *const Pipelines, e: mtl.ComputeEncoder, op: DenseOp, rows: u32, dummy: Ref) void {
        const args = gemvArgsFor(op.w, rows, op.out_f32);
        if (args.split_k <= 1 and op.w.rot_out != 128) return;
        const direct_out = (rows == 1 or op.y_stride == op.w.n);
        const elem_b: usize = if (op.out_f32) 4 else 2;
        const y_ref = if (direct_out) op.dst.at(@as(usize, op.col_off) * elem_b) else op.tmp_y;
        const os = op.w.out_signs orelse dummy;
        fq2.encodeReduce(e, p.reduce_sk, p.reduce_sk_rot128, op.partial, os, y_ref, args) catch @panic("fq2 encodeReduce failed");
    }

    pub fn encodeDenseScatter(p: *const Pipelines, e: mtl.ComputeEncoder, op: DenseOp, rows: u32) void {
        const direct_out = (rows == 1 or op.y_stride == op.w.n);
        if (direct_out or op.out_f32) return;
        const total = rows * op.w.n;
        e.setPipeline(p.scatter_rows_bf16);
        e.setBuffer(op.tmp_y.buf, op.tmp_y.off, 0);
        e.setBuffer(op.dst.buf, op.dst.off, 1);
        e.setValue(BridgeArgs{ .rows = rows, .n = op.w.n, .dst_stride = op.y_stride, .col_off = op.col_off }, 2);
        e.dispatchGroups(mtl.Size.of((total + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
    }

    /// Launch a batch of independent dense projections with parallel GEMV, reduce, and scatter waves.
    pub fn runDenseBatch(p: *const Pipelines, e: mtl.ComputeEncoder, ops: []const DenseOp, rows: u32, dummy: Ref) void {
        for (ops) |op| p.encodeDenseGemv(e, op, rows);
        sync(e);
        var any_red = false;
        for (ops) |op| {
            const args = gemvArgsFor(op.w, rows, op.out_f32);
            if (args.split_k > 1 or op.w.rot_out == 128) any_red = true;
            p.encodeDenseReduce(e, op, rows, dummy);
        }
        if (any_red) sync(e);
        var any_sc = false;
        for (ops) |op| {
            if (!(rows == 1 or op.y_stride == op.w.n) and !op.out_f32) {
                any_sc = true;
                p.encodeDenseScatter(e, op, rows);
            }
        }
        if (any_sc) sync(e);
    }

    pub fn denseChunkPreRotated(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        w: DenseW,
        dst: Ref,
        rows: u32,
        y_stride: u32,
        col_off: u32,
        out_f32: bool,
        clamp_scale: f32,
        sr: ScratchRefs,
    ) void {
        const op = DenseOp{ .w = w, .dst = dst, .y_stride = y_stride, .col_off = col_off, .out_f32 = out_f32, .clamp_scale = clamp_scale, .x_rot = sr.x_rot, .partial = sr.partial, .tmp_y = sr.tmp_y };
        p.runDenseBatch(e, &.{op}, rows, sr.dummy_y);
        if (clamp_scale > 0.0 and !out_f32) {
            const direct_out = (rows == 1 or y_stride == w.n);
            const elem_b: usize = if (out_f32) 4 else 2;
            const y_ref = if (direct_out) dst.at(@as(usize, col_off) * elem_b) else sr.tmp_y;
            const total = rows * w.n;
            e.setPipeline(p.clamped_relu2_bf16);
            e.setBuffer(y_ref.buf, y_ref.off, 0);
            e.setValue(BridgeArgs{ .rows = rows, .n = w.n, .clamp_scale = clamp_scale }, 1);
            e.dispatchGroups(mtl.Size.of((total + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
            sync(e);
        }
    }

    pub fn dense(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x_bf16: Ref,
        w: DenseW,
        dst: Ref,
        rows: u32,
        x_stride: u32,
        y_stride: u32,
        col_off: u32,
        out_f32: bool,
        clamp_scale: f32,
        sr: ScratchRefs,
    ) void {
        var r0: u32 = 0;
        const elem_b: usize = if (out_f32) 4 else 2;
        while (r0 < rows) {
            const ch = @min(chunk_max, rows - r0);
            const x_ch = x_bf16.at(@as(usize, r0) * x_stride * 2);
            const d_ch = dst.at(@as(usize, r0) * y_stride * elem_b);
            p.prepRotIn(e, x_ch, w.sign_in, ch, w.k, x_stride, sr);
            p.denseChunkPreRotated(e, w, d_ch, ch, y_stride, col_off, out_f32, clamp_scale, sr);
            r0 += ch;
        }
    }

    pub fn moeGuArgs(mw: *const MoeW, rows: u32, topk: u32, clamp_scale: f32) moe2.GroupedMoeArgs {
        return .{
            .n = mw.inter,
            .k = mw.latent,
            .rows = rows,
            .top_k = topk,
            .split_k = moe2.chooseSplitK(mw.inter, mw.latent, topk, mw.code),
            .code = mw.code,
            .num_experts = mw.experts,
            .has_in_signs = 1,
            .has_out_signs = 1,
            .out_f32 = 1,
            .act_kind = @backingInt(moe2.ActKind.clamped_relu2),
            .per_slot_x = 0,
            .clamp_scale = clamp_scale,
            .routed_scale = 1.0,
        };
    }

    pub fn moeDnArgs(mw: *const MoeW, rows: u32, topk: u32, clamp_scale: f32) moe2.GroupedMoeArgs {
        return .{
            .n = mw.latent,
            .k = mw.inter,
            .rows = rows,
            .top_k = topk,
            .split_k = moe2.chooseSplitK(mw.latent, mw.inter, topk, mw.code),
            .code = mw.code,
            .num_experts = mw.experts,
            .has_in_signs = 0,
            .has_out_signs = 1,
            .out_f32 = 0,
            .act_kind = @backingInt(moe2.ActKind.clamped_relu2),
            .per_slot_x = 1,
            .clamp_scale = clamp_scale,
            .routed_scale = 1.0,
        };
    }

    pub fn encodeMoeGu(p: *const Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, x_rot: Ref, partial: Ref, tids: Ref, tmp_y: Ref, a_gu: moe2.GroupedMoeArgs) void {
        const e_gu = moe2.gemvKernel(a_gu) catch @panic("moe gemvKernel gu failed");
        moe2.encodeGemv(e, p.moePipe(e_gu.symbol), e_gu.symbol, Ref{ .buf = mw.w_slab0 }, Ref{ .buf = mw.w_slab1 }, Ref{ .buf = mw.s_slab }, Ref{ .buf = mw.gu_descs }, tids, x_rot, tmp_y, partial, a_gu) catch @panic("moe encodeGemv gu failed");
    }

    pub fn encodeMoeMid(p: *const Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, partial: Ref, tmp_y: Ref, tids: Ref, act_rot: Ref, a_gu: moe2.GroupedMoeArgs) void {
        moe2.encodeMidEpilogue(e, p.moePipe("tf_fitq2_moe_mid_clamped_relu2"), partial, tmp_y, Ref{ .buf = mw.s_slab }, Ref{ .buf = mw.gu_descs }, Ref{ .buf = mw.dn_descs }, tids, act_rot, a_gu) catch @panic("moe encodeMidEpilogue failed");
    }

    pub fn encodeMoeDn(p: *const Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, partial: Ref, tids: Ref, act_rot: Ref, xp_out: Ref, a_dn: moe2.GroupedMoeArgs) void {
        const e_dn = moe2.gemvKernel(a_dn) catch @panic("moe gemvKernel dn failed");
        moe2.encodeGemv(e, p.moePipe(e_dn.symbol), e_dn.symbol, Ref{ .buf = mw.w_slab0 }, Ref{ .buf = mw.w_slab1 }, Ref{ .buf = mw.s_slab }, Ref{ .buf = mw.dn_descs }, tids, act_rot, xp_out, partial, a_dn) catch @panic("moe encodeGemv dn failed");
    }

    pub fn encodeMoeReduce(p: *const Pipelines, e: mtl.ComputeEncoder, mw: *const MoeW, partial: Ref, tids: Ref, xp_out: Ref, dummy: Ref, a_dn: moe2.GroupedMoeArgs) void {
        const y_sk1 = if (a_dn.split_k == 1) xp_out else dummy;
        moe2.encodeReduceRot128(e, p.moePipe("tf_fitq2_moe_reduce_sk_rot128"), partial, y_sk1, Ref{ .buf = mw.s_slab }, Ref{ .buf = mw.dn_descs }, tids, xp_out, a_dn) catch @panic("moe encodeReduceRot128 failed");
    }

    pub fn encodeCombineNorm(p: *const Pipelines, e: mtl.ComputeEncoder, xp_out: Ref, tw: Ref, norm_w: Ref, lat_norm: Ref, rows: u32, latent: u32, topk: u32, eps: f32) void {
        e.setPipeline(p.combine_norm);
        e.setBuffer(xp_out.buf, xp_out.off, 0);
        e.setBuffer(tw.buf, tw.off, 1);
        e.setBuffer(norm_w.buf, norm_w.off, 2);
        e.setBuffer(lat_norm.buf, lat_norm.off, 3);
        e.setValue(BridgeArgs{ .rows = rows, .n = latent, .top_k = topk, .eps = eps }, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn encodeCombineNormRot128(p: *const Pipelines, e: mtl.ComputeEncoder, xp_out: Ref, tw: Ref, norm_w: Ref, sign_in: ?Ref, lat_norm: Ref, x_rot_dst: Ref, rows: u32, latent: u32, topk: u32, eps: f32, dummy: Ref) void {
        const si = sign_in orelse dummy;
        const has_si: u32 = if (sign_in != null) 1 else 0;
        e.setPipeline(p.combine_norm_rot128);
        e.setBuffer(xp_out.buf, xp_out.off, 0);
        e.setBuffer(tw.buf, tw.off, 1);
        e.setBuffer(norm_w.buf, norm_w.off, 2);
        e.setBuffer(si.buf, si.off, 3);
        e.setBuffer(lat_norm.buf, lat_norm.off, 4);
        e.setBuffer(x_rot_dst.buf, x_rot_dst.off, 5);
        e.setValue(BridgeArgs{ .rows = rows, .n = latent, .src_stride = has_si, .top_k = topk, .eps = eps }, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn routedMoeChunk(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        mw: *const MoeW,
        lat_in: Ref,
        tids: Ref,
        tw: Ref,
        norm_w: Ref,
        xp_out: Ref,
        lat_norm: Ref,
        rows: u32,
        topk: u32,
        clamp_scale: f32,
        norm_eps: f32,
        sr: ScratchRefs,
    ) void {
        p.prepRotIn(e, lat_in, mw.shared_gu_sign_in, rows, mw.latent, mw.latent, sr);
        const a_gu = moeGuArgs(mw, rows, topk, clamp_scale);
        p.encodeMoeGu(e, mw, sr.x_rot, sr.partial, tids, sr.tmp_y, a_gu);
        sync(e);
        p.encodeMoeMid(e, mw, sr.partial, sr.tmp_y, tids, sr.moe_act_rot, a_gu);
        sync(e);
        const a_dn = moeDnArgs(mw, rows, topk, clamp_scale);
        p.encodeMoeDn(e, mw, sr.partial, tids, sr.moe_act_rot, xp_out, a_dn);
        sync(e);
        p.encodeMoeReduce(e, mw, sr.partial, tids, xp_out, sr.dummy_y, a_dn);
        sync(e);
        p.encodeCombineNorm(e, xp_out, tw, norm_w, lat_norm, rows, mw.latent, topk, norm_eps);
        sync(e);
    }
};

test "FITQ2 host spans, alignment and grouped MoE args" {
    try std.testing.expectEqual(@as(usize, 0), align256(0));
    try std.testing.expectEqual(@as(usize, 256), align256(1));
    try std.testing.expectEqual(@as(usize, 256), align256(256));
    try std.testing.expectEqual(@as(usize, 512), align256(257));
    try std.testing.expect(fitsSpan(0, 1, 1));
    try std.testing.expect(fitsSpan(1, 0, 1));
    try std.testing.expect(!fitsSpan(1, 1, 1));
    try std.testing.expect(!fitsSpan(2, 0, 1));
    const w = DenseW{ .streams = .{ .buf = undefined, .off = 0 }, .s_row = .{ .buf = undefined, .off = 0 }, .n = 64, .k = 256, .code = 12 };
    const pb = Pipelines.partialBytes(64, w);
    try std.testing.expectEqual(@as(usize, 0), pb % 256);
    try std.testing.expect(pb >= 64 * 64 * 4);
    var mw: MoeW = undefined;
    mw.inter = 512;
    mw.latent = 256;
    mw.experts = 4;
    mw.code = 9;
    const gu = Pipelines.moeGuArgs(&mw, 64, 2, 16.0);
    try std.testing.expectEqual(@as(u32, 512), gu.n);
    try std.testing.expectEqual(@as(u32, 256), gu.k);
    try std.testing.expectEqual(@as(u32, 4), gu.num_experts);
    try std.testing.expectEqual(@as(u32, 2), gu.top_k);
    try std.testing.expect(gu.split_k > 0);
    const dn = Pipelines.moeDnArgs(&mw, 64, 2, 16.0);
    try std.testing.expectEqual(@as(u32, 256), dn.n);
    try std.testing.expectEqual(@as(u32, 512), dn.k);
    try std.testing.expectEqual(@as(u32, 1), dn.per_slot_x);
    try std.testing.expectEqual(@as(u32, 0), dn.out_f32);
}
