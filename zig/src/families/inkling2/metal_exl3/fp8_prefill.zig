//! Pre-dequantized tiled 128x128 8-SG NAX prefill FP8 GEMM and proj6 pipelines (0-ULP FP32 exact).
const std = @import("std");
const mtl = @import("metal");
const fp8m = @import("fp8_matmul.zig");
const fp8_nax41 = @import("fp8_nax41.zig");
const ck = @import("../../../core/checkpoint_metal.zig");

pub const Ref = fp8m.Ref;
pub const min_rows: u32 = 256;
pub const tile_n: u32 = 128;
pub const threads: usize = 256;
/// Reusable BF16 scratch covering Inkling 2 Mini fused proj5 (8576 x 2304) and wo (2304 x 3072).
pub const scratch_bytes: usize = 8576 * 2304 * 2;

pub const DeqArgs = extern struct {
    n: u32,
    k: u32,
    kb: u32,
};

pub const DeqProj5Args = extern struct {
    k: u32,
    kb: u32,
    tq: u32,
    tk: u32,
    tv: u32,
    tr: u32,
    tg_n: u32,
};

comptime {
    if (@sizeOf(DeqArgs) != 12 or @sizeOf(DeqProj5Args) != 28)
        @compileError("fp8_prefill ABI drift");
}

pub const Pipelines = struct {
    deq: mtl.Pipeline,
    deq_proj5: mtl.Pipeline,
    gemm: mtl.Pipeline,
    proj6: mtl.Pipeline,
    /// Optional Metal 4.1 direct FP8 NAX 128x128 prefill pipelines (zero BF16 scratch, zero deq pass).
    gemm_nax41: ?mtl.Pipeline = null,
    proj6_nax41: ?mtl.Pipeline = null,
    /// Shared private BF16 scratch for Metal 4.0 fallback; omitted when both Metal 4.1 direct paths exist.
    w_bf16: ?mtl.Buffer = null,

    /// `nax41` is TF_METAL_FP8_NAX41 as the caller read it: off, the Metal 4.1 direct pipelines are never loaded.
    pub fn load(device: mtl.Device, lib: mtl.Library, nax41: bool) !Pipelines {
        const deq = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_deq_tl128_nax", false);
        errdefer deq.deinit();
        if (deq.maxThreads() < threads) return error.Inkling2GlueThreads;
        const deq_proj5 = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_deq_proj5_tl128_nax", false);
        errdefer deq_proj5.deinit();
        if (deq_proj5.maxThreads() < threads) return error.Inkling2GlueThreads;
        const gemm = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_gemm_tl128_nax", false);
        errdefer gemm.deinit();
        if (gemm.maxThreads() < threads) return error.Inkling2GlueThreads;
        const proj6 = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_proj6_tl128_nax", false);
        errdefer proj6.deinit();
        if (proj6.maxThreads() < threads) return error.Inkling2GlueThreads;
        const gemm_nax41 = if (nax41) fp8_nax41.loadOne(device, lib, "tf_ink2_fp8_gemm_nax41_tl128", threads) else null;
        errdefer if (gemm_nax41) |gp| gp.deinit();
        const proj6_nax41 = if (nax41) fp8_nax41.loadOne(device, lib, "tf_ink2_fp8_proj6_nax41_tl128", threads) else null;
        errdefer if (proj6_nax41) |pp| pp.deinit();
        const w_bf16: ?mtl.Buffer = if (gemm_nax41 != null and proj6_nax41 != null)
            null
        else
            try device.buffer(scratch_bytes, mtl.ResourceOptions.private);
        return .{
            .deq = deq,
            .deq_proj5 = deq_proj5,
            .gemm = gemm,
            .proj6 = proj6,
            .gemm_nax41 = gemm_nax41,
            .proj6_nax41 = proj6_nax41,
            .w_bf16 = w_bf16,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.w_bf16) |buf| buf.deinit();
        if (p.proj6_nax41) |pp| pp.deinit();
        if (p.gemm_nax41) |gp| gp.deinit();
        p.proj6.deinit();
        p.gemm.deinit();
        p.deq_proj5.deinit();
        p.deq.deinit();
        p.* = undefined;
    }

    pub fn ownedBytes(p: *const Pipelines) u64 {
        return if (p.w_bf16) |buf| buf.length() else 0;
    }

    pub fn canProject(rows: u32, n: u32, k: u32, row_block: u32) bool {
        return rows >= min_rows and row_block == 128 and n > 0 and k > 0 and n % tile_n == 0 and k % 128 == 0 and
            (@as(usize, n) * @as(usize, k) * 2) <= scratch_bytes;
    }

    pub fn encodeDeq(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        w: ck.Tensor,
        desc: fp8m.ScaleDesc,
        n: u32,
        k: u32,
    ) void {
        std.debug.assert(n > 0 and k > 0);
        const nt = n / tile_n;
        e.setPipeline(p.deq);
        e.setBuffer(w.buffer, w.offset, 0);
        e.setBuffer(p.w_bf16.?, 0, 1);
        e.setValue(DeqArgs{ .n = n, .k = k, .kb = desc.kb }, 2);
        e.dispatchGroups(mtl.Size.of(desc.kb, nt, 1), mtl.Size.of(threads, 1, 1));
    }

    pub fn encodeGemmStrided(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        desc: fp8m.ScaleDesc,
        y: Ref,
        rows: u32,
        n: u32,
        k: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        std.debug.assert(n > 0 and k > 0 and x_stride >= k and y_stride >= n);
        const nt = n / tile_n;
        e.setPipeline(p.gemm);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(p.w_bf16.?, 0, 1);
        e.setBuffer(desc.ref.buf, desc.ref.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(fp8m.Args{
            .rows = rows,
            .n = n,
            .k = k,
            .kb = desc.kb,
            .row_block = desc.row_block,
            .scale_dtype = desc.scale_dtype,
            .x_stride = x_stride,
            .y_stride = y_stride,
        }, 4);
        e.dispatchGroups(mtl.Size.of(nt, (rows + tile_n - 1) / tile_n, 1), mtl.Size.of(threads, 1, 1));
    }

    pub fn encodeGemmNax41Strided(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: ck.Tensor,
        desc: fp8m.ScaleDesc,
        y: Ref,
        rows: u32,
        n: u32,
        k: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        std.debug.assert(n > 0 and k > 0 and x_stride >= k and y_stride >= n);
        e.setPipeline(p.gemm_nax41.?);
        e.setBuffer(x.buf, x.off, 0);
        e.setBuffer(w.buffer, w.offset, 1);
        e.setBuffer(desc.ref.buf, desc.ref.off, 2);
        e.setBuffer(y.buf, y.off, 3);
        e.setValue(fp8m.Args{
            .rows = rows,
            .n = n,
            .k = k,
            .kb = desc.kb,
            .row_block = desc.row_block,
            .scale_dtype = desc.scale_dtype,
            .x_stride = x_stride,
            .y_stride = y_stride,
        }, 4);
        e.dispatchGroups(mtl.Size.of(n / tile_n, (rows + tile_n - 1) / tile_n, 1), mtl.Size.of(threads, 1, 1));
    }

    pub fn projectStrided(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        x: Ref,
        w: ck.Tensor,
        desc: fp8m.ScaleDesc,
        y: Ref,
        rows: u32,
        n: u32,
        k: u32,
        x_stride: u32,
        y_stride: u32,
    ) void {
        if (p.gemm_nax41 != null) {
            p.encodeGemmNax41Strided(e, x, w, desc, y, rows, n, k, x_stride, y_stride);
            return;
        }
        p.encodeDeq(e, w, desc, n, k);
        e.barrier();
        p.encodeGemmStrided(e, x, desc, y, rows, n, k, x_stride, y_stride);
    }

    pub fn encodeDeqChecked(p: *const Pipelines, e: mtl.ComputeEncoder, w: ck.Tensor, sc: ck.Tensor, rows: usize) bool {
        const desc = fp8m.describeScale(w, sc) catch unreachable;
        const r_u32: u32 = @intCast(rows);
        const n: u32 = @intCast(w.shape[0]);
        const k: u32 = @intCast(w.shape[1]);
        if (!canProject(r_u32, n, k, desc.row_block)) return false;
        if (p.gemm_nax41 != null) return true;
        p.encodeDeq(e, w, desc, n, k);
        return true;
    }

    pub fn encodeGemmChecked(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: ck.Tensor, sc: ck.Tensor, y: Ref, rows: usize) void {
        const desc = fp8m.describeScale(w, sc) catch unreachable;
        const n: u32 = @intCast(w.shape[0]);
        const k: u32 = @intCast(w.shape[1]);
        if (p.gemm_nax41 != null) {
            p.encodeGemmNax41Strided(e, x, w, desc, y, @intCast(rows), n, k, k, n);
            return;
        }
        p.encodeGemmStrided(e, x, desc, y, @intCast(rows), n, k, k, n);
    }

    pub fn canProject6(
        rows: u32,
        k: u32,
        nq: u32,
        nk: u32,
        nv: u32,
        nr: u32,
        ng: u32,
        rbs: [5]u32,
    ) bool {
        if (rows < min_rows or k % 128 != 0) return false;
        for (rbs) |rb| if (rb != 128) return false;
        if ((nq | nk | nv | nr | ng) % tile_n != 0) return false;
        const total_n = @as(usize, nq) + nk + nv + nr + ng;
        return (total_n * @as(usize, k) * 2) <= scratch_bytes;
    }

    pub fn encodeDeqProj5(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        wq: ck.Tensor,
        wk: ck.Tensor,
        wv: ck.Tensor,
        wr: ck.Tensor,
        wg: ck.Tensor,
        k: u32,
        kb: u32,
        nq: u32,
        nk: u32,
        nv: u32,
        nr: u32,
        ng: u32,
    ) void {
        const tq = nq / tile_n;
        const tk = nk / tile_n;
        const tv = nv / tile_n;
        const tr = nr / tile_n;
        const tg_n = ng / tile_n;
        const fp8_tiles = tq + tk + tv + tr + tg_n;
        e.setPipeline(p.deq_proj5);
        e.setBuffer(wq.buffer, wq.offset, 0);
        e.setBuffer(wk.buffer, wk.offset, 1);
        e.setBuffer(wv.buffer, wv.offset, 2);
        e.setBuffer(wr.buffer, wr.offset, 3);
        e.setBuffer(wg.buffer, wg.offset, 4);
        e.setBuffer(p.w_bf16.?, 0, 5);
        e.setValue(DeqProj5Args{
            .k = k,
            .kb = kb,
            .tq = tq,
            .tk = tk,
            .tv = tv,
            .tr = tr,
            .tg_n = tg_n,
        }, 6);
        e.dispatchGroups(mtl.Size.of(kb, fp8_tiles, 1), mtl.Size.of(threads, 1, 1));
    }

    pub fn encodeProj6Gemm(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        in: fp8m.Proj6Inputs,
        ds: [5]fp8m.ScaleDesc,
        args: fp8m.Proj6Args,
    ) void {
        const fp8_tiles = args.nq / tile_n + args.nk / tile_n + args.nv / tile_n + args.nr / tile_n + args.ng / tile_n;
        const sink_tiles = (args.ns + 31) / 32;
        e.setPipeline(p.proj6);
        const bufs = [_]Ref{
            in.xq,
            in.xk,
            in.xv,
            .{ .buf = p.w_bf16.?, .off = 0 },
            .{ .buf = in.ws.buffer, .off = in.ws.offset },
            ds[0].ref,
            ds[1].ref,
            ds[2].ref,
            ds[3].ref,
            ds[4].ref,
            in.yq,
            in.yk,
            in.yv,
            in.yr,
            in.yg,
            in.ys,
        };
        for (bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(args, 16);
        e.dispatchGroups(
            mtl.Size.of(fp8_tiles + sink_tiles, (args.rows + tile_n - 1) / tile_n, 1),
            mtl.Size.of(threads, 1, 1),
        );
    }

    pub fn encodeProj6Nax41(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        in: fp8m.Proj6Inputs,
        ds: [5]fp8m.ScaleDesc,
        args: fp8m.Proj6Args,
    ) void {
        const fp8_tiles = args.nq / tile_n + args.nk / tile_n + args.nv / tile_n + args.nr / tile_n + args.ng / tile_n;
        const sink_tiles = (args.ns + 31) / 32;
        e.setPipeline(p.proj6_nax41.?);
        const bufs = [_]Ref{
            in.xq,                                         in.xk,                                         in.xv,
            .{ .buf = in.wq.buffer, .off = in.wq.offset }, .{ .buf = in.wk.buffer, .off = in.wk.offset }, .{ .buf = in.wv.buffer, .off = in.wv.offset },
            .{ .buf = in.wr.buffer, .off = in.wr.offset }, .{ .buf = in.wg.buffer, .off = in.wg.offset }, .{ .buf = in.ws.buffer, .off = in.ws.offset },
            ds[0].ref,                                     ds[1].ref,                                     ds[2].ref,
            ds[3].ref,                                     ds[4].ref,                                     in.yq,
            in.yk,                                         in.yv,                                         in.yr,
            in.yg,                                         in.ys,
        };
        for (bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(args, 20);
        e.dispatchGroups(
            mtl.Size.of(fp8_tiles + sink_tiles, (args.rows + tile_n - 1) / tile_n, 1),
            mtl.Size.of(threads, 1, 1),
        );
    }

    pub fn project6(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        in: fp8m.Proj6Inputs,
        ds: [5]fp8m.ScaleDesc,
        args: fp8m.Proj6Args,
    ) void {
        if (p.proj6_nax41 != null) {
            p.encodeProj6Nax41(e, in, ds, args);
            return;
        }
        p.encodeDeqProj5(e, in.wq, in.wk, in.wv, in.wr, in.wg, args.k, args.kb, args.nq, args.nk, args.nv, args.nr, args.ng);
        e.barrier();
        p.encodeProj6Gemm(e, in, ds, args);
    }

    pub fn encodeDeqProj5Checked(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        wq: ck.Tensor,
        wk: ck.Tensor,
        wv: ck.Tensor,
        wr: ck.Tensor,
        wg: ck.Tensor,
        sc: [5]ck.Tensor,
        rows: usize,
    ) bool {
        const dq = fp8m.describeScale(wq, sc[0]) catch unreachable;
        const dk = fp8m.describeScale(wk, sc[1]) catch unreachable;
        const dv = fp8m.describeScale(wv, sc[2]) catch unreachable;
        const dr = fp8m.describeScale(wr, sc[3]) catch unreachable;
        const dg = fp8m.describeScale(wg, sc[4]) catch unreachable;
        const r_u32: u32 = @intCast(rows);
        const k: u32 = @intCast(wq.shape[1]);
        const nq: u32 = @intCast(wq.shape[0]);
        const nk: u32 = @intCast(wk.shape[0]);
        const nv: u32 = @intCast(wv.shape[0]);
        const nr: u32 = @intCast(wr.shape[0]);
        const ng: u32 = @intCast(wg.shape[0]);
        if (!canProject6(r_u32, k, nq, nk, nv, nr, ng, .{ dq.row_block, dk.row_block, dv.row_block, dr.row_block, dg.row_block }))
            return false;
        if (p.proj6_nax41 != null) return true;
        p.encodeDeqProj5(e, wq, wk, wv, wr, wg, k, dq.kb, nq, nk, nv, nr, ng);
        return true;
    }

    pub fn encodeProj6GemmChecked(p: *const Pipelines, e: mtl.ComputeEncoder, in: fp8m.Proj6Inputs, rows: usize) void {
        const dq = fp8m.describeScale(in.wq, in.sq) catch unreachable;
        const dk = fp8m.describeScale(in.wk, in.sk) catch unreachable;
        const dv = fp8m.describeScale(in.wv, in.sv) catch unreachable;
        const dr = fp8m.describeScale(in.wr, in.sr) catch unreachable;
        const dg = fp8m.describeScale(in.wg, in.sg) catch unreachable;
        const args = fp8m.Proj6Args{
            .rows = @intCast(rows),
            .k = @intCast(in.wq.shape[1]),
            .kb = dq.kb,
            .nq = @intCast(in.wq.shape[0]),
            .nk = @intCast(in.wk.shape[0]),
            .nv = @intCast(in.wv.shape[0]),
            .nr = @intCast(in.wr.shape[0]),
            .ng = @intCast(in.wg.shape[0]),
            .ns = @intCast(in.ws.shape[0]),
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
        if (p.proj6_nax41 != null) {
            p.encodeProj6Nax41(e, in, .{ dq, dk, dv, dr, dg }, args);
            return;
        }
        p.encodeProj6Gemm(e, in, .{ dq, dk, dv, dr, dg }, args);
    }
};

test "fp8_prefill ABI sizes and eligibility bounds" {
    try std.testing.expectEqual(@as(usize, 12), @sizeOf(DeqArgs));
    try std.testing.expectEqual(@as(usize, 28), @sizeOf(DeqProj5Args));
    try std.testing.expect(!Pipelines.canProject(64, 2304, 3072, 128));
    try std.testing.expect(Pipelines.canProject(256, 2304, 3072, 128));
    try std.testing.expect(Pipelines.canProject6(4096, 2304, 3072, 1024, 1024, 384, 3072, .{ 128, 128, 128, 128, 128 }));
}
