//! Native exact 128x128 OCP E4M3FN Block-FP8 dense, fused proj6, wo_conv & unembed pipelines for Inkling 2 Mini.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const fp8d = @import("../fp8_dense.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const fp8_prefill = @import("fp8_prefill.zig");
const fp8_nax41 = @import("fp8_nax41.zig");

pub const Ref = state.Ref;
pub const m3_threads: usize = 128;
pub const nax_cols: u32 = 32;
pub const nax_pf_cols: u32 = 64;
pub const nax_wo_cols: u32 = 16;
pub const m3_cols: u32 = 32;
pub const m3_r8_max_rows: u32 = 16;

pub const Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    kb: u32,
    row_block: u32,
    scale_dtype: u32,
    x_stride: u32,
    y_stride: u32,
};

pub const LogitsArgs = extern struct {
    rows: u32,
    vocab: u32,
    k: u32,
    kb: u32,
    row_block: u32,
    scale_dtype: u32,
    part_stride: u32,
    flags: u32,
    softcap: f32,
    pad: u32 = 0,
};

pub const Proj6Args = extern struct {
    rows: u32,
    k: u32,
    kb: u32,
    nq: u32,
    nk: u32,
    nv: u32,
    nr: u32,
    ng: u32,
    ns: u32,
    rb_q: u32,
    rb_k: u32,
    rb_v: u32,
    rb_r: u32,
    rb_g: u32,
    dt_q: u32,
    dt_k: u32,
    dt_v: u32,
    dt_r: u32,
    dt_g: u32,
    pad: u32 = 0,
};

pub const WoConvArgs = extern struct {
    raw_base: u64,
    rows: u32,
    n: u32,
    k: u32,
    kb: u32,
    row_block: u32,
    scale_dtype: u32,
    n_segs: u32,
    boundary: u32,
    is_tree: u32,
    pad: u32 = 0,
};

pub const Proj6Inputs = struct {
    xq: Ref,
    xk: Ref,
    xv: Ref,
    wq: ck.Tensor,
    wk: ck.Tensor,
    wv: ck.Tensor,
    wr: ck.Tensor,
    wg: ck.Tensor,
    ws: ck.Tensor,
    sq: ck.Tensor,
    sk: ck.Tensor,
    sv: ck.Tensor,
    sr: ck.Tensor,
    sg: ck.Tensor,
    yq: Ref,
    yk: Ref,
    yv: Ref,
    yr: Ref,
    yg: Ref,
    ys: Ref,
};

comptime {
    if (@sizeOf(Args) != 32 or @sizeOf(LogitsArgs) != 40 or @sizeOf(Proj6Args) != 80 or @sizeOf(WoConvArgs) != 48)
        @compileError("fp8_matmul ABI drift");
}

pub const ScaleDesc = struct {
    ref: Ref,
    row_block: u32,
    scale_dtype: u32,
    kb: u32,
};

pub fn scaleDtypeCode(dtype: @import("core").safetensors.DType) !u32 {
    return switch (dtype) {
        .f32 => 0,
        .bf16 => 1,
        .f16 => 2,
        else => error.UnexpectedInkling2Tensor,
    };
}

pub fn describeScale(w: ck.Tensor, sc: ck.Tensor) !ScaleDesc {
    if (w.dtype != .f8_e4m3 or w.rank != 2 or w.shape[1] == 0 or w.shape[1] % fp8d.block != 0)
        return error.UnexpectedInkling2Tensor;
    const meta = fp8d.validateScaleMeta(sc.dtype, sc.shape[0..sc.rank], sc.bytes, w.shape[0], w.shape[1]) catch
        return error.UnexpectedInkling2Tensor;
    return .{
        .ref = .{ .buf = sc.buffer, .off = sc.offset },
        .row_block = @intCast(meta.row_block),
        .scale_dtype = try scaleDtypeCode(sc.dtype),
        .kb = @intCast(meta.kb),
    };
}

pub const NaxGemmBand = enum(u3) { r8 = 0, r16 = 1, r32 = 2, r64 = 3, pf64 = 4 };
pub const NaxLogitsBand = enum(u2) { r8 = 0, r16 = 1, r32 = 2, r64 = 3 };

pub fn naxGemmBandFor(rows: u32) NaxGemmBand {
    return if (rows <= 8) .r8 else if (rows <= 16) .r16 else if (rows <= 32) .r32 else if (rows <= 64) .r64 else .pf64;
}

pub fn naxGemmRows(band: NaxGemmBand) u32 {
    return ([_]u32{ 8, 16, 16, 64, 64 })[@backingInt(band)];
}

pub fn naxGemmCols(band: NaxGemmBand) u32 {
    return if (band == .pf64) nax_pf_cols else nax_cols;
}

pub fn naxGemmThreads(band: NaxGemmBand) usize {
    return ([_]usize{ 96, 96, 96, 128, 128 })[@backingInt(band)];
}

pub fn naxWoConvThreads(band: NaxGemmBand) usize {
    return ([_]usize{ 256, 256, 192, 256 })[@backingInt(band)];
}

pub fn naxLogitsBandFor(rows: u32) NaxLogitsBand {
    return if (rows <= 8) .r8 else if (rows <= 16) .r16 else if (rows <= 32) .r32 else .r64;
}

pub fn naxLogitsRows(band: NaxLogitsBand) u32 {
    return ([_]u32{ 8, 16, 32, 64 })[@backingInt(band)];
}

pub fn naxLogitsCols(band: NaxLogitsBand) u32 {
    return if (band == .r64) nax_pf_cols else nax_cols;
}

pub fn naxLogitsThreads(band: NaxLogitsBand) usize {
    return ([_]usize{ 192, 128, 192, 128 })[@backingInt(band)];
}

fn tilesFor(n: u32, tile: u32) u32 {
    return (n + tile - 1) / tile;
}

pub const Pipelines = struct {
    use_nax: bool,
    lib: mtl.Library,
    /// NAX: [r8, r16, r32, r64, pf64]; Metal 3: [m3_r8, m3_r32, ...].
    gemm: [5]mtl.Pipeline,
    /// NAX only: fused 5x FP8 + BF16 sink attention projections [r8, r16, r32, r64, pf64].
    proj6: ?[5]mtl.Pipeline = null,
    /// NAX only: fused FP8 wo + static conv (linear/tree) + attention_partial [r8, r16, r32, r64].
    wo_conv: ?[4]mtl.Pipeline = null,
    /// NAX only: pre-dequantized tiled 128x128 8-SG prefill pipelines.
    prefill: ?fp8_prefill.Pipelines = null,
    /// NAX: [r8, r16, r32, r64]; Metal 3: [m3, m3, m3, m3].
    logits_pipes: [4]mtl.Pipeline,
    /// Optional Metal 4.1 native half x metal_fp8_e4m3_format NAX pipelines.
    nax41: ?fp8_nax41.Pipelines = null,
    pub fn load(device: mtl.Device) !Pipelines {
        return loadWith(device, true);
    }
    pub fn loadWith(device: mtl.Device, enable_prefill: bool) !Pipelines {
        const use_nax = device.tensorUnits();
        // TF_METAL_FP8_NAX41 is read before any library is built, so a malformed value is refused with nothing to free.
        const use_nax41 = (try @import("sys").metal_fp8_nax41.read()) and use_nax;
        const source = if (use_nax) src.fp8_matmul_nax else src.fp8_matmul;
        var lib = try mtl.Library.fromSource(device, source, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const g_names = if (use_nax)
            [_][:0]const u8{
                "tf_ink2_fp8_gemm_nax_r8",
                "tf_ink2_fp8_gemm_nax_r16",
                "tf_ink2_fp8_gemm_nax_r32",
                "tf_ink2_fp8_gemm_nax_r64",
                "tf_ink2_fp8_gemm_nax_pf64",
            }
        else
            [_][:0]const u8{
                "tf_ink2_fp8_gemm_m3_r8",
                "tf_ink2_fp8_gemm_m3_r32",
                "tf_ink2_fp8_gemm_m3_r32",
                "tf_ink2_fp8_gemm_m3_r32",
                "tf_ink2_fp8_gemm_m3_r32",
            };
        const g_thr = if (use_nax)
            [_]usize{ 96, 96, 96, 128, 128 }
        else
            [_]usize{ m3_threads, m3_threads, m3_threads, m3_threads, m3_threads };
        const l_names = if (use_nax)
            [_][:0]const u8{
                "tf_ink2_fp8_logits_nax_r8",
                "tf_ink2_fp8_logits_nax_r16",
                "tf_ink2_fp8_logits_nax_r32",
                "tf_ink2_fp8_logits_nax_r64",
            }
        else
            [_][:0]const u8{
                "tf_ink2_fp8_logits_m3",
                "tf_ink2_fp8_logits_m3",
                "tf_ink2_fp8_logits_m3",
                "tf_ink2_fp8_logits_m3",
            };
        const l_thr = if (use_nax)
            [_]usize{ 192, 128, 192, 128 }
        else
            [_]usize{ m3_threads, m3_threads, m3_threads, m3_threads };

        var gemm: [5]mtl.Pipeline = undefined;
        var g_made: usize = 0;
        errdefer for (gemm[0..g_made]) |pipe| pipe.deinit();
        for (g_names, g_thr, &gemm) |name, need, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            g_made += 1;
            if (pipe.maxThreads() < need) return error.Inkling2GlueThreads;
        }

        var proj6: ?[5]mtl.Pipeline = null;
        var p6_made: usize = 0;
        errdefer if (proj6) |arr| for (arr[0..p6_made]) |pipe| pipe.deinit();
        var wo_conv: ?[4]mtl.Pipeline = null;
        var wo_made: usize = 0;
        errdefer if (wo_conv) |arr| for (arr[0..wo_made]) |pipe| pipe.deinit();
        var prefill: ?fp8_prefill.Pipelines = null;
        errdefer if (prefill) |*pf| pf.deinit();
        if (use_nax) {
            const p6_names = [_][:0]const u8{
                "tf_ink2_fp8_proj6_nax_r8",
                "tf_ink2_fp8_proj6_nax_r16",
                "tf_ink2_fp8_proj6_nax_r32",
                "tf_ink2_fp8_proj6_nax_r64",
                "tf_ink2_fp8_proj6_nax_pf64",
            };
            var p6_arr: [5]mtl.Pipeline = undefined;
            errdefer if (proj6 == null) for (p6_arr[0..p6_made]) |pipe| pipe.deinit();
            for (p6_names, g_thr, &p6_arr) |name, need, *pipe| {
                pipe.* = try mtl.Pipeline.init(device, lib, name, false);
                p6_made += 1;
                if (pipe.maxThreads() < need) return error.Inkling2GlueThreads;
            }
            proj6 = p6_arr;

            const wo_names = [_][:0]const u8{
                "tf_ink2_fp8_wo_conv_partial_nax_r8",
                "tf_ink2_fp8_wo_conv_partial_nax_r16",
                "tf_ink2_fp8_wo_conv_partial_nax_r32",
                "tf_ink2_fp8_wo_conv_partial_nax_r64",
            };
            const wo_thr = [_]usize{ 256, 256, 192, 256 };
            var wo_arr: [4]mtl.Pipeline = undefined;
            errdefer if (wo_conv == null) for (wo_arr[0..wo_made]) |pipe| pipe.deinit();
            for (wo_names, wo_thr, &wo_arr) |name, need, *pipe| {
                pipe.* = try mtl.Pipeline.init(device, lib, name, false);
                wo_made += 1;
                if (pipe.maxThreads() < need) return error.Inkling2GlueThreads;
            }
            wo_conv = wo_arr;
            if (enable_prefill) prefill = try fp8_prefill.Pipelines.load(device, lib, use_nax41);
        }

        var logits_pipes: [4]mtl.Pipeline = undefined;
        var l_made: usize = 0;
        errdefer for (logits_pipes[0..l_made]) |pipe| pipe.deinit();
        for (l_names, l_thr, &logits_pipes) |name, need, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            l_made += 1;
            if (pipe.maxThreads() < need) return error.Inkling2GlueThreads;
        }

        const nax41 = if (use_nax41) fp8_nax41.Pipelines.loadOptional(device, lib) else null;
        return .{
            .use_nax = use_nax,
            .lib = lib,
            .gemm = gemm,
            .proj6 = proj6,
            .wo_conv = wo_conv,
            .prefill = prefill,
            .logits_pipes = logits_pipes,
            .nax41 = nax41,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.nax41) |*n41| n41.deinit();
        for (p.logits_pipes) |pipe| pipe.deinit();
        if (p.prefill) |*pf| pf.deinit();
        if (p.wo_conv) |arr| for (arr) |pipe| pipe.deinit();
        if (p.proj6) |arr| for (arr) |pipe| pipe.deinit();
        for (p.gemm) |pipe| pipe.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    pub fn ownedBytes(p: *const Pipelines) u64 {
        return if (p.prefill) |*pf| pf.ownedBytes() else 0;
    }

    pub fn project(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: ck.Tensor, sc: ck.Tensor, y: Ref, rows: usize) void {
        p.projectStrided(e, x, w, sc, y, rows, w.shape[0], w.shape[1], w.shape[0]);
    }

    pub fn projectStrided(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: ck.Tensor,
        sc: ck.Tensor,
        y: Ref,
        rows: usize,
        n_out: usize,
        x_stride: usize,
        y_stride: usize,
    ) void {
        const desc = describeScale(w, sc) catch unreachable;
        const n: u32 = @intCast(n_out);
        const k: u32 = @intCast(w.shape[1]);
        const r: u32 = @intCast(rows);
        std.debug.assert(r > 0 and n > 0 and n <= w.shape[0] and k % fp8d.block == 0);
        if (p.prefill) |*pf| if (fp8_prefill.Pipelines.canProject(r, n, k, desc.row_block)) {
            pf.projectStrided(e, x, w, desc, y, r, n, k, @intCast(x_stride), @intCast(y_stride));
            return;
        };
        const band = naxGemmBandFor(r);
        const use41 = p.use_nax and desc.row_block == 128 and p.nax41 != null;
        const eff_band: NaxGemmBand = if (!use41 and band == .r8) .r16 else band;
        const pipe_idx: usize = if (p.use_nax) @backingInt(eff_band) else if (r <= m3_r8_max_rows) 0 else 1;
        const cols: u32 = if (p.use_nax) naxGemmCols(eff_band) else m3_cols;
        const row_tile: u32 = if (p.use_nax) naxGemmRows(eff_band) else if (r <= m3_r8_max_rows) 8 else 32;
        const thr: usize = if (use41) fp8_nax41.gemm_threads[pipe_idx] else if (p.use_nax) naxGemmThreads(eff_band) else m3_threads;
        e.setPipeline(if (use41) p.nax41.?.gemm[pipe_idx] else p.gemm[pipe_idx]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buffer, w.offset, 1);
        e.setBuffer(desc.ref.buf, desc.ref.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(Args{
            .rows = r,
            .n = n,
            .k = k,
            .kb = desc.kb,
            .row_block = desc.row_block,
            .scale_dtype = desc.scale_dtype,
            .x_stride = @intCast(x_stride),
            .y_stride = @intCast(y_stride),
        }, 4);
        e.dispatchGroups(mtl.Size.of((n + cols - 1) / cols, (r + row_tile - 1) / row_tile, 1), mtl.Size.of(thr, 1, 1));
    }

    /// Fused 1-launch NAX attention input projections (5x Block-FP8 + BF16 sink), 0-ULP exact.
    pub fn project6(p: *const Pipelines, e: mtl.ComputeEncoder, in: Proj6Inputs, rows: usize) void {
        const pipes = p.proj6 orelse unreachable;
        const dq = describeScale(in.wq, in.sq) catch unreachable;
        const dk = describeScale(in.wk, in.sk) catch unreachable;
        const dv = describeScale(in.wv, in.sv) catch unreachable;
        const dr = describeScale(in.wr, in.sr) catch unreachable;
        const dg = describeScale(in.wg, in.sg) catch unreachable;
        const r: u32 = @intCast(rows);
        const k: u32 = @intCast(in.wq.shape[1]);
        const nq: u32 = @intCast(in.wq.shape[0]);
        const nk: u32 = @intCast(in.wk.shape[0]);
        const nv: u32 = @intCast(in.wv.shape[0]);
        const nr: u32 = @intCast(in.wr.shape[0]);
        const ng: u32 = @intCast(in.wg.shape[0]);
        const ns: u32 = @intCast(in.ws.shape[0]);
        std.debug.assert(r > 0 and k % fp8d.block == 0 and dq.kb == dk.kb and dq.kb == dv.kb and dq.kb == dr.kb and dq.kb == dg.kb);
        const args = Proj6Args{
            .rows = r,
            .k = k,
            .kb = dq.kb,
            .nq = nq,
            .nk = nk,
            .nv = nv,
            .nr = nr,
            .ng = ng,
            .ns = ns,
            .rb_q = dq.row_block,
            .rb_k = dk.row_block,
            .rb_v = dv.row_block,
            .rb_r = dr.row_block,
            .rb_g = dg.row_block,
            .dt_q = dq.scale_dtype,
            .dt_k = dk.scale_dtype,
            .dt_v = dv.scale_dtype,
            .dt_r = dr.scale_dtype,
            .dt_g = dg.scale_dtype,
        };
        if (p.prefill) |*pf| if (fp8_prefill.Pipelines.canProject6(r, k, nq, nk, nv, nr, ng, .{ dq.row_block, dk.row_block, dv.row_block, dr.row_block, dg.row_block })) {
            pf.project6(e, in, .{ dq, dk, dv, dr, dg }, args);
            return;
        };
        const band = naxGemmBandFor(r);
        const all_b128 = (dq.row_block == 128 and dk.row_block == 128 and dv.row_block == 128 and dr.row_block == 128 and dg.row_block == 128);
        const use41 = all_b128 and p.nax41 != null;
        const eff_band: NaxGemmBand = if (!use41 and band == .r8) .r16 else band;
        const row_tile = naxGemmRows(eff_band);
        const col_tile = naxGemmCols(eff_band);
        const thr = if (use41) fp8_nax41.proj6_threads[@backingInt(eff_band)] else naxGemmThreads(eff_band);
        const total_tiles = tilesFor(nq, col_tile) + tilesFor(nk, col_tile) + tilesFor(nv, col_tile) +
            tilesFor(nr, col_tile) + tilesFor(ng, col_tile) + tilesFor(ns, col_tile);
        e.setPipeline(if (use41) p.nax41.?.proj6[@backingInt(eff_band)] else pipes[@backingInt(eff_band)]);
        const bufs = [_]Ref{
            in.xq,
            in.xk,
            in.xv,
            .{ .buf = in.wq.buffer, .off = in.wq.offset },
            .{ .buf = in.wk.buffer, .off = in.wk.offset },
            .{ .buf = in.wv.buffer, .off = in.wv.offset },
            .{ .buf = in.wr.buffer, .off = in.wr.offset },
            .{ .buf = in.wg.buffer, .off = in.wg.offset },
            .{ .buf = in.ws.buffer, .off = in.ws.offset },
            dq.ref,
            dk.ref,
            dv.ref,
            dr.ref,
            dg.ref,
            in.yq,
            in.yk,
            in.yv,
            in.yr,
            in.yg,
            in.ys,
        };
        for (bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(args, 20);
        e.dispatchGroups(mtl.Size.of(total_tiles, (r + row_tile - 1) / row_tile, 1), mtl.Size.of(thr, 1, 1));
    }

    /// Fused 1-launch NAX FP8 wo + post-attention static conv (linear/tree) + attention_partial (rows <= 64, 0-ULP).
    pub fn woConvPartial(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        wo: ck.Tensor,
        sc: ck.Tensor,
        segs: Ref,
        tsegs: Ref,
        conv_w: Ref,
        p_in: Ref,
        blocks: Ref,
        partial: Ref,
        raw_base: u64,
        rows: usize,
        n_segs: usize,
        boundary: usize,
        is_tree: bool,
    ) void {
        const pipes = p.wo_conv orelse unreachable;
        const desc = describeScale(wo, sc) catch unreachable;
        const n: u32 = @intCast(wo.shape[0]);
        const k: u32 = @intCast(wo.shape[1]);
        const r: u32 = @intCast(rows);
        std.debug.assert(r > 0 and r <= state.batch_rows and n > 0 and k % fp8d.block == 0);
        const band = naxGemmBandFor(r);
        const thr = naxWoConvThreads(band);
        e.setPipeline(pipes[@backingInt(band)]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(wo.buffer, wo.offset, 1);
        e.setBuffer(desc.ref.buf, desc.ref.off, 2);
        e.setBuffer(segs.buf, segs.off, 3);
        e.setBuffer(tsegs.buf, tsegs.off, 4);
        e.setBuffer(conv_w.buf, conv_w.off, 5);
        e.setBuffer(p_in.buf, p_in.off, 6);
        e.setBuffer(blocks.buf, blocks.off, 7);
        e.setBuffer(partial.buf, partial.off, 8);
        e.setValue(WoConvArgs{
            .raw_base = raw_base,
            .rows = r,
            .n = n,
            .k = k,
            .kb = desc.kb,
            .row_block = desc.row_block,
            .scale_dtype = desc.scale_dtype,
            .n_segs = @intCast(n_segs),
            .boundary = @intCast(boundary),
            .is_tree = @intFromBool(is_tree),
        }, 9);
        e.dispatchGroups(mtl.Size.of(tilesFor(n, nax_wo_cols), 1, 1), mtl.Size.of(thr, 1, 1));
    }

    /// Exact A9(a) BF16-rounded softcap30 logits + optional argmax directly from Block-FP8 unembed.
    pub fn logits(
        p: *const Pipelines,
        g: *const glue.Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: ck.Tensor,
        sc: ck.Tensor,
        out: Ref,
        part_vals: Ref,
        part_ids: Ref,
        out_ids: Ref,
        rows: usize,
        vocab: usize,
        write_logits: bool,
        do_argmax: bool,
    ) void {
        const desc = describeScale(w, sc) catch unreachable;
        const v: u32 = @intCast(vocab);
        const r: u32 = @intCast(rows);
        const band = naxLogitsBandFor(r);
        const use41 = p.use_nax and desc.row_block == 128 and p.nax41 != null;
        const pipe_idx: usize = if (p.use_nax) @backingInt(band) else 0;
        const cols: u32 = if (p.use_nax) naxLogitsCols(band) else m3_cols;
        const row_tile: u32 = if (p.use_nax) naxLogitsRows(band) else 8;
        const thr: usize = if (use41) fp8_nax41.logits_threads[pipe_idx] else if (p.use_nax) naxLogitsThreads(band) else m3_threads;
        const groups: u32 = (v + cols - 1) / cols;
        std.debug.assert(groups <= state.argmax_parts);
        const flags: u32 = (@as(u32, @intFromBool(write_logits))) | (@as(u32, @intFromBool(do_argmax)) << 1);
        e.setPipeline(if (use41) p.nax41.?.logits[pipe_idx] else p.logits_pipes[pipe_idx]);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buffer, w.offset, 1);
        e.setBuffer(desc.ref.buf, desc.ref.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setBuffer(part_vals.buf, part_vals.off, 4);
        e.setBuffer(part_ids.buf, part_ids.off, 5);
        e.setBuffer(out.buf, out.off, 6);
        e.setValue(LogitsArgs{
            .rows = r,
            .vocab = v,
            .k = @intCast(w.shape[1]),
            .kb = desc.kb,
            .row_block = desc.row_block,
            .scale_dtype = desc.scale_dtype,
            .part_stride = groups,
            .flags = flags,
            .softcap = 30.0,
        }, 7);
        e.dispatchGroups(mtl.Size.of(groups, (r + row_tile - 1) / row_tile, 1), mtl.Size.of(thr, 1, 1));
        if (do_argmax) {
            e.barrier();
            glue.argmax(g, e, part_vals, part_ids, out_ids, r, groups);
        }
    }
};

test "fp8_matmul ABI sizes, band selection, and argmax group bounds hold for Inkling 2 Mini vocab" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Args));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(LogitsArgs));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(Proj6Args));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(WoConvArgs));
    try std.testing.expect((state.vocabulary + m3_cols - 1) / m3_cols <= state.argmax_parts);
    try std.testing.expect((state.vocabulary + nax_cols - 1) / nax_cols <= state.argmax_parts);
    try std.testing.expectEqual(NaxGemmBand.r8, naxGemmBandFor(1));
    try std.testing.expectEqual(NaxGemmBand.r8, naxGemmBandFor(8));
    try std.testing.expectEqual(NaxGemmBand.r16, naxGemmBandFor(9));
    try std.testing.expectEqual(NaxGemmBand.r16, naxGemmBandFor(16));
    try std.testing.expectEqual(NaxGemmBand.r32, naxGemmBandFor(17));
    try std.testing.expectEqual(NaxGemmBand.r32, naxGemmBandFor(32));
    try std.testing.expectEqual(NaxGemmBand.r64, naxGemmBandFor(33));
    try std.testing.expectEqual(NaxGemmBand.r64, naxGemmBandFor(64));
    try std.testing.expectEqual(NaxGemmBand.pf64, naxGemmBandFor(65));
    try std.testing.expectEqual(NaxLogitsBand.r8, naxLogitsBandFor(8));
    try std.testing.expectEqual(NaxLogitsBand.r16, naxLogitsBandFor(16));
    try std.testing.expectEqual(NaxLogitsBand.r32, naxLogitsBandFor(32));
    try std.testing.expectEqual(NaxLogitsBand.r64, naxLogitsBandFor(64));
    try std.testing.expectEqual(@as(u32, 0), try scaleDtypeCode(.f32));
    try std.testing.expectEqual(@as(u32, 1), try scaleDtypeCode(.bf16));
    try std.testing.expectEqual(@as(u32, 2), try scaleDtypeCode(.f16));
    try std.testing.expectError(error.UnexpectedInkling2Tensor, scaleDtypeCode(.f8_e4m3));
}
