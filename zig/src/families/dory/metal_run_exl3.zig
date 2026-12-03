//! EXL3 NAX, pre-M5 EXL3, and dense BF16 projection encoders for Dory Metal forward.
const std = @import("std");
const mtl = @import("metal");
const exl3 = @import("../../core/exl3_projection.zig");
const model = @import("metal_model.zig");
const wts = @import("metal_weights.zig");
const st = @import("metal_state.zig");
const rt = @import("metal_run_types.zig");

const Model = rt.Model;
const Glue = rt.Glue;
const B = rt.B;
const b = rt.b;
const bo = rt.bo;
const eps = rt.eps;
const Enc = rt.Enc;
const InlineTap = rt.InlineTap;
const DoryArgs = rt.DoryArgs;
const MvArgs = rt.MvArgs;
const Exl3RotInArgs = rt.Exl3RotInArgs;
const Exl3NaxArgs = rt.Exl3NaxArgs;
const Fp16GemmArgs = rt.Fp16GemmArgs;
const Exl3RotOutArgs = rt.Exl3RotOutArgs;
const Exl3M3Args = rt.Exl3M3Args;
const chunkThreads = rt.chunkThreads;
const exl3NaxEligible = rt.exl3NaxEligible;
const exl3M3Eligible = rt.exl3M3Eligible;

pub fn exl3M3Meta(m: exl3.Matrix) u32 {
    return @as(u32, m.width.halves) | (@as(u32, @backingInt(m.codebook)) << 8);
}

pub fn exl3M3OutSk(em: *const model.Exl3M3Pipes, k: usize, n_rows: usize) u32 {
    if (!em.high_core) {
        if (n_rows <= 64 and k % 256 == 0) return 2;
        return 1;
    }
    if (n_rows <= 64 and k % 512 == 0) return 4;
    return 1;
}

pub fn exl3M3InSk(em: *const model.Exl3M3Pipes, k: usize, n_rows: usize) u32 {
    if (em.high_core and n_rows <= 64 and k % 512 == 0) return 2;
    return 1;
}

pub const Exl3M3Grid = struct {
    gx: usize,
    gy: usize,
    thr: usize,
};

pub fn exl3M3MvPipe(fam: *const model.Exl3M3Pipes.Family, n_rows: usize, k: usize, halves: u16, idx: usize) ?mtl.Pipeline {
    if (k % 128 != 0) return null;
    if (n_rows == 1) return if (fam.mv1) |mv| mv[idx] else null;
    const mv4_max: usize = if (halves >= 10) 4 else 2;
    if (n_rows <= mv4_max) return if (fam.mv4) |mv| mv[idx] else null;
    return null;
}

pub fn exl3M3Grid(em: *const model.Exl3M3Pipes, bnd: usize, use_mv: bool, n_cols: usize, rows: usize) Exl3M3Grid {
    if (use_mv) return .{ .gx = n_cols / 32, .gy = 1, .thr = 128 };
    return switch (bnd) {
        0 => .{ .gx = n_cols / 32, .gy = 1, .thr = 256 },
        1 => .{ .gx = n_cols / 32, .gy = (rows + 15) / 16, .thr = em.tile_threads },
        else => .{ .gx = n_cols / 16, .gy = (rows + 31) / 32, .thr = 128 },
    };
}

pub fn useWideSwiglu(high_core: bool, n_rows: usize) bool {
    return !high_core and n_rows <= 2;
}

pub fn encodeExl3RotGate(
    e: mtl.ComputeEncoder,
    m: *const Model,
    s: *const st.Scratch,
    buf: mtl.Buffer,
    off_g: usize,
    svg: exl3.View,
    sg_scale: mtl.Buffer,
    o_suh: exl3.View,
    n_rows: usize,
    qd: usize,
    sk_qkvg: u32,
) void {
    const args: DoryArgs = .{ .rows = @intCast(n_rows), .width = @intCast(qd), .extra = sk_qkvg, .eps = eps };
    e.setPipeline(m.pipe(.exl3_rot_gate_rot));
    e.setBuffer(s.att, 0, 0);
    e.setBuffer(buf, off_g, 1);
    e.setBuffer(svg.buffer, svg.offset, 2);
    e.setBuffer(sg_scale, 0, 3);
    e.setBuffer(o_suh.buffer, o_suh.offset, 4);
    e.setValue(args, 5);
    e.setBuffer(buf, 0, 6);
    e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(chunkThreads(qd, 4096), 1, 1));
}

pub fn encodeExl3RotSwiglu(
    e: mtl.ComputeEncoder,
    m: *const Model,
    part_buf: mtl.Buffer,
    buf: mtl.Buffer,
    off_g: usize,
    off_u: usize,
    svg: exl3.View,
    svu: exl3.View,
    su_g: mtl.Buffer,
    su_u: mtl.Buffer,
    down_suh: exl3.View,
    n_rows: usize,
    inter: usize,
    sk_gu: u32,
    wide: bool,
    concurrent: bool,
) void {
    const args: DoryArgs = .{ .rows = @intCast(n_rows), .width = @intCast(inter), .extra = sk_gu, .eps = eps };
    if (wide and inter >= 128 and inter % 128 == 0) {
        const chunks = inter / 128;
        e.setPipeline(m.pipe(.exl3_rot_swiglu_p1));
        e.setBuffer(buf, off_g, 0);
        e.setBuffer(buf, off_u, 1);
        e.setBuffer(svg.buffer, svg.offset, 2);
        e.setBuffer(svu.buffer, svu.offset, 3);
        e.setBuffer(su_g, 0, 4);
        e.setBuffer(su_u, 0, 5);
        e.setValue(args, 6);
        e.setBuffer(buf, 0, 7);
        e.setBuffer(part_buf, 0, 8);
        e.dispatchGroups(mtl.Size.of(chunks, n_rows, 1), mtl.Size.of(32, 1, 1));
        if (concurrent) e.barrier();
        e.setPipeline(m.pipe(.exl3_rot_swiglu_p2));
        e.setBuffer(buf, 0, 0);
        e.setBuffer(part_buf, 0, 1);
        e.setBuffer(down_suh.buffer, down_suh.offset, 2);
        e.setValue(args, 3);
        e.setBuffer(buf, 0, 4);
        e.dispatchGroups(mtl.Size.of(chunks, n_rows, 1), mtl.Size.of(32, 1, 1));
        return;
    }
    e.setPipeline(m.pipe(.exl3_rot_swiglu_rot));
    e.setBuffer(buf, off_g, 0);
    e.setBuffer(buf, off_u, 1);
    e.setBuffer(svg.buffer, svg.offset, 2);
    e.setBuffer(svu.buffer, svu.offset, 3);
    e.setBuffer(su_g, 0, 4);
    e.setBuffer(su_u, 0, 5);
    e.setBuffer(down_suh.buffer, down_suh.offset, 6);
    e.setValue(args, 7);
    e.setBuffer(buf, 0, 8);
    e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(chunkThreads(inter, 8192), 1, 1));
}

pub fn encodeExl3RotSlerp(
    e: mtl.ComputeEncoder,
    m: *const Model,
    buf: mtl.Buffer,
    sums_off: usize,
    res_h: B,
    sv_out: exl3.View,
    alpha: B,
    nsu: exl3.View,
    dst_h: B,
    n_rows: usize,
    width: usize,
    sk: u32,
    do_next_rot: bool,
    alpha_scale: f32,
    inline_tap: ?InlineTap,
) void {
    const tap_stride: u32 = if (inline_tap) |tp|
        @as(u32, @intFromBool(do_next_rot)) | (@as(u32, @intCast(tp.n_taps)) << 1) | (@as(u32, @intCast(tp.tap_idx)) << 8)
    else
        @intFromBool(do_next_rot);
    const args: DoryArgs = .{
        .rows = @intCast(n_rows),
        .width = @intCast(width),
        .extra = sk,
        .stride = tap_stride,
        .scale = alpha_scale,
        .eps = eps,
    };
    e.setPipeline(m.pipe(if (inline_tap != null) .exl3_rot_slerp_rot_tap else .exl3_rot_slerp_rot));
    e.setBuffer(res_h.buf, res_h.off, 0);
    e.setBuffer(buf, sums_off, 1);
    e.setBuffer(sv_out.buffer, sv_out.offset, 2);
    e.setBuffer(alpha.buf, alpha.off, 3);
    e.setBuffer(nsu.buffer, nsu.offset, 4);
    e.setValue(args, 5);
    e.setBuffer(dst_h.buf, dst_h.off, 6);
    e.setBuffer(buf, 0, 7);
    if (inline_tap) |tp| e.setBuffer(tp.dst.buf, tp.dst.off, 8);
    e.dispatchGroups(mtl.Size.of(n_rows, 1, 1), mtl.Size.of(chunkThreads(width, 4096), 1, 1));
}

/// True when `m` matches the fast Metal 4 NAX EXL3-K3/K4/K5 (mcg, f16 scales, 4B-aligned) kernel contract.
pub fn dense(x: Enc, d: wts.Dense, in: B, out: B, n_rows: usize, ldy: usize) void {
    const e = x.e;
    const matvec_max: usize = 32;
    if (n_rows <= matvec_max or x.m.gemm == null or d.k % 256 != 0) {
        var base: usize = 0;
        while (base < n_rows) : (base += matvec_max) {
            const nr = @min(matvec_max, n_rows - base);
            const variant: Glue = if (nr <= 1) .matvec_1 else if (nr <= 2) .matvec_2 else if (nr <= 4) .matvec_4 else if (nr <= 8) .matvec_8 else if (nr <= 16) .matvec_16 else .matvec_32;
            e.setPipeline(x.m.pipe(variant));
            e.setBuffer(in.buf, in.off + base * d.k * 2, 0);
            e.setBuffer(d.buf, d.off, 1);
            e.setValue(MvArgs{ .rows = @intCast(nr), .n = @intCast(d.n), .k = @intCast(d.k), .ldy = @intCast(ldy) }, 2);
            e.setBuffer(out.buf, out.off + base * ldy * 2, 3);
            e.dispatchGroups(mtl.Size.of((d.n + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
        }
        return;
    }
    const g = x.m.gemm.?;
    const tn = (d.n + 127) / 128;
    const tm = (n_rows + 63) / 64;
    e.setPipeline(g[@intFromBool(n_rows % 64 == 0)][@intFromBool(d.n % 128 == 0)]);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(d.buf, d.off, 1);
    var p: [16]i32 = @splat(0);
    const vals = [_]usize{ n_rows, d.n, d.k, d.k, d.k, ldy, tn, tm, 2, d.k / 256, 0, 0, 0, 0, 0 };
    for (vals, 0..) |v, i| p[i] = @intCast(v);
    e.setBytes(std.mem.asBytes(&p), 2);
    e.setBuffer(out.buf, out.off, 3);
    e.dispatchThreads(mtl.Size.of(@as(usize, tn << 2) * 32, (tm + 3) / 4 * 4, 2), mtl.Size.of(32, 4, 2));
}

pub fn exl3NaxRotIn(x: Enc, en: *const model.Exl3NaxPipes, suh: exl3.View, in: B, rot: mtl.Buffer, k: usize, n_rows: usize) void {
    const e = x.e;
    e.setPipeline(en.rot_in);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(suh.buffer, suh.offset, 1);
    e.setBuffer(rot, 0, 2);
    e.setValue(Exl3RotInArgs{ .rows = @intCast(n_rows), .k = @intCast(k) }, 3);
    e.dispatchGroups(mtl.Size.of(k / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
    x.barrier();
}

pub fn exl3NaxSingleSums(x: Enc, en: *const model.Exl3NaxPipes, m: exl3.Matrix, rot: B, sums: B, n_rows: usize) !void {
    const e = x.e;
    const ki = model.Exl3NaxPipes.bitsIndex(m.width.halves) orelse return error.UnsupportedDoryMetalQuantization;
    const bnd = model.Exl3NaxPipes.band(n_rows);
    const gy: usize = if (bnd == 6) (n_rows + 31) / 32 else 1;
    e.setPipeline(en.single[ki][bnd]);
    e.setBuffer(rot.buf, rot.off, 0);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
    e.setBuffer(sums.buf, sums.off, 2);
    e.setValue(Exl3NaxArgs{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .ks = @intCast(try m.kStride()),
        .ns = @intCast(m.nStride()),
    }, 3);
    e.dispatchGroups(mtl.Size.of(m.n / 32, gy, 1), mtl.Size.of(256, 1, 1));
}

pub fn exl3NaxSingleWithBuf(x: Enc, en: *const model.Exl3NaxPipes, buf: mtl.Buffer, m: exl3.Matrix, in: B, out: B, n_rows: usize, pre_rotated: bool) !void {
    const sums_off = try exl3.rotatedBytes(m.k, n_rows);
    if (!pre_rotated) exl3NaxRotIn(x, en, m.suh, in, buf, m.k, n_rows);

    const e = x.e;
    const ki = model.Exl3NaxPipes.bitsIndex(m.width.halves) orelse return error.UnsupportedDoryMetalQuantization;
    const bnd = model.Exl3NaxPipes.band(n_rows);
    const gy: usize = if (bnd == 6) (n_rows + 31) / 32 else 1;
    e.setPipeline(en.single[ki][bnd]);
    e.setBuffer(buf, 0, 0);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
    e.setBuffer(buf, sums_off, 2);
    e.setValue(Exl3NaxArgs{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .ks = @intCast(try m.kStride()),
        .ns = @intCast(m.nStride()),
    }, 3);
    e.dispatchGroups(mtl.Size.of(m.n / 32, gy, 1), mtl.Size.of(256, 1, 1));
    x.barrier();

    e.setPipeline(en.rot_out);
    e.setBuffer(buf, sums_off, 0);
    e.setBuffer(m.svh.buffer, m.svh.offset, 1);
    e.setBuffer(out.buf, out.off, 2);
    e.setValue(Exl3RotOutArgs{ .rows = @intCast(n_rows), .n0 = @intCast(m.n) }, 3);
    e.dispatchGroups(mtl.Size.of(m.n / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
    x.barrier();
}

pub fn deqGemmEligible(m: exl3.Matrix, s_rows: usize, n_rows: usize) bool {
    return s_rows > 256 and n_rows >= 256 and m.k % 256 == 0 and m.n % 128 == 0;
}

pub fn exl3NaxDeqGemm(
    x: Enc,
    en: *const model.Exl3NaxPipes,
    m: exl3.Matrix,
    rot: B,
    sums: B,
    deq_w: B,
    n_rows: usize,
) !void {
    const e = x.e;
    const ki = model.Exl3NaxPipes.bitsIndex(m.width.halves) orelse return error.UnsupportedDoryMetalQuantization;
    e.setPipeline(en.deq_f16[ki]);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 0);
    e.setBuffer(deq_w.buf, deq_w.off, 1);
    e.setValue(Exl3NaxArgs{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .ks = @intCast(try m.kStride()),
        .ns = @intCast(m.nStride()),
    }, 2);
    e.dispatchGroups(mtl.Size.of(m.n / 32, m.k / 64, 1), mtl.Size.of(128, 1, 1));
    x.barrier();

    const tn: usize = m.n / 128;
    const tm: usize = (n_rows + 63) / 64;
    const swz: u5 = if (tm >= 4) 2 else if (tm >= 2) 1 else 0;
    const gx: usize = tn << swz;
    const gy: usize = (tm + (@as(usize, 1) << swz) - 1) >> swz;
    e.setPipeline(en.fp16_gemm_f32);
    e.setBuffer(rot.buf, rot.off, 0);
    e.setBuffer(deq_w.buf, deq_w.off, 1);
    e.setBuffer(sums.buf, sums.off, 2);
    e.setValue(Fp16GemmArgs{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .swz = @intCast(swz),
        .tn = @intCast(tn),
        .tm = @intCast(tm),
    }, 3);
    e.dispatchGroups(mtl.Size.of(gx, gy, 1), mtl.Size.of(256, 1, 1));
    x.barrier();
}

pub fn exl3M3RotIn(x: Enc, em: *const model.Exl3M3Pipes, suh: exl3.View, in: B, rot: mtl.Buffer, k: usize, n_rows: usize) void {
    const e = x.e;
    e.setPipeline(em.rot_in);
    e.setBuffer(in.buf, in.off, 0);
    e.setBuffer(suh.buffer, suh.offset, 1);
    e.setBuffer(rot, 0, 2);
    e.setValue(Exl3RotInArgs{ .rows = @intCast(n_rows), .k = @intCast(k) }, 3);
    e.dispatchGroups(mtl.Size.of(k / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
    x.barrier();
}

pub fn exl3M3SingleWithBuf(x: Enc, em: *const model.Exl3M3Pipes, buf: mtl.Buffer, m: exl3.Matrix, in: B, out: B, n_rows: usize, pre_rotated: bool) !void {
    const sums_off = try exl3.rotatedBytes(m.k, n_rows);
    if (!pre_rotated) exl3M3RotIn(x, em, m.suh, in, buf, m.k, n_rows);

    const e = x.e;
    const fam = em.familyFor(m.width.halves, m.codebook);
    const bnd = em.band(n_rows);
    const mv_pipe = exl3M3MvPipe(fam, n_rows, m.k, m.width.halves, 0);
    const grid = exl3M3Grid(em, bnd, mv_pipe != null, m.n, n_rows);
    e.setPipeline(mv_pipe orelse fam.single[bnd]);
    e.setBuffer(buf, 0, 0);
    e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
    e.setBuffer(buf, sums_off, 2);
    e.setValue(Exl3M3Args{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .meta = exl3M3Meta(m),
        .ks = @intCast(try m.kStride()),
        .ns = @intCast(m.nStride()),
    }, 3);
    e.setBuffer(em.lut, 0, 4);
    e.dispatchGroups(mtl.Size.of(grid.gx, grid.gy, 1), mtl.Size.of(grid.thr, 1, 1));
    x.barrier();

    e.setPipeline(em.rot_out);
    e.setBuffer(buf, sums_off, 0);
    e.setBuffer(m.svh.buffer, m.svh.offset, 1);
    e.setBuffer(out.buf, out.off, 2);
    e.setValue(Exl3RotOutArgs{ .rows = @intCast(n_rows), .n0 = @intCast(m.n) }, 3);
    e.dispatchGroups(mtl.Size.of(m.n / 128, n_rows, 1), mtl.Size.of(32, 1, 1));
    x.barrier();
}

// Run output EXL3 Metal 3 projection + fused rot_out + slerp + optional next rot_in.
pub fn exl3M3OutAndSlerp(
    x: Enc,
    em: *const model.Exl3M3Pipes,
    m: exl3.Matrix,
    res_h: B,
    alpha: B,
    dst_h: B,
    next_suh: ?exl3.View,
    n_rows: usize,
    alpha_scale: f32,
    inline_tap: ?InlineTap,
    tap_done: *bool,
) !bool {
    const buf = x.s.exl3 orelse return error.MissingExl3Scratch;
    const sums_off = try exl3.rotatedBytes(@max(m.k, m.n), n_rows);
    const e = x.e;
    const fam = em.familyFor(m.width.halves, m.codebook);
    const bnd = em.band(n_rows);
    const sk: u32 = exl3M3OutSk(em, m.k, n_rows);
    const mv_pipe = exl3M3MvPipe(fam, n_rows, m.k, m.width.halves, if (sk > 1) 1 else 0);
    const args: Exl3M3Args = .{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .meta = exl3M3Meta(m) | (sk << 16),
        .ks = @intCast(try m.kStride()),
        .ns = @intCast(m.nStride()),
    };
    const grid = exl3M3Grid(em, bnd, mv_pipe != null, m.n, n_rows);
    if (sk > 1) {
        e.setPipeline(mv_pipe orelse fam.sk4[bnd]);
        e.setBuffer(buf, 0, 0);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
        e.setBuffer(buf, sums_off, 2);
        e.setValue(args, 3);
        e.setBuffer(em.lut, 0, 4);
        e.dispatchGroups(mtl.Size.of(grid.gx, grid.gy, sk), mtl.Size.of(grid.thr, 1, 1));
    } else {
        e.setPipeline(mv_pipe orelse fam.single[bnd]);
        e.setBuffer(buf, 0, 0);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
        e.setBuffer(buf, sums_off, 2);
        e.setValue(args, 3);
        e.setBuffer(em.lut, 0, 4);
        e.dispatchGroups(mtl.Size.of(grid.gx, grid.gy, 1), mtl.Size.of(grid.thr, 1, 1));
    }
    x.barrier();

    const nsu = next_suh orelse m.svh;
    encodeExl3RotSlerp(e, x.m, buf, sums_off, res_h, m.svh, alpha, nsu, dst_h, n_rows, m.n, sk, next_suh != null, alpha_scale, inline_tap);
    x.barrier();
    if (inline_tap != null) tap_done.* = true;
    return next_suh != null;
}

// Run output EXL3 projection (deq+GEMM or Split-K4) + fused rot_out + slerp + optional next rot_in and inline tap.
pub fn exl3NaxOutAndSlerp(
    x: Enc,
    en: *const model.Exl3NaxPipes,
    m: exl3.Matrix,
    res_h: B,
    alpha: B,
    dst_h: B,
    next_suh: ?exl3.View,
    n_rows: usize,
    alpha_scale: f32,
    inline_tap: ?InlineTap,
    tap_done: *bool,
) !bool {
    const buf = x.s.exl3 orelse return error.MissingExl3Scratch;
    const sums_off = try exl3.rotatedBytes(@max(m.k, m.n), n_rows);
    const e = x.e;
    const ki = model.Exl3NaxPipes.bitsIndex(m.width.halves) orelse return error.UnsupportedDoryMetalQuantization;
    const bnd = model.Exl3NaxPipes.band(n_rows);
    const gy: usize = if (bnd == 6) (n_rows + 31) / 32 else 1;
    const use_deq = deqGemmEligible(m, x.s.rows, n_rows);
    const use_sk4 = !use_deq and (m.k % 512 == 0) and n_rows <= st.max_batch_rows;
    const args: Exl3NaxArgs = .{
        .rows = @intCast(n_rows),
        .n = @intCast(m.n),
        .k = @intCast(m.k),
        .ks = @intCast(try m.kStride()),
        .ns = @intCast(m.nStride()),
    };
    if (use_deq) {
        const deq_off = sums_off + n_rows * m.n * 4;
        try exl3NaxDeqGemm(x, en, m, b(buf), bo(buf, sums_off), bo(buf, deq_off), n_rows);
    } else if (use_sk4) {
        e.setPipeline(en.sk4[ki][bnd]);
        e.setBuffer(buf, 0, 0);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
        e.setBuffer(buf, sums_off, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(m.n / 32, gy, 4), mtl.Size.of(256, 1, 1));
        x.barrier();
    } else {
        e.setPipeline(en.single[ki][bnd]);
        e.setBuffer(buf, 0, 0);
        e.setBuffer(m.trellis.buffer, m.trellis.offset, 1);
        e.setBuffer(buf, sums_off, 2);
        e.setValue(args, 3);
        e.dispatchGroups(mtl.Size.of(m.n / 32, gy, 1), mtl.Size.of(256, 1, 1));
        x.barrier();
    }

    const nsu = next_suh orelse m.svh;
    encodeExl3RotSlerp(e, x.m, buf, sums_off, res_h, m.svh, alpha, nsu, dst_h, n_rows, m.n, if (use_sk4) 4 else 1, next_suh != null, alpha_scale, inline_tap);
    x.barrier();
    if (inline_tap != null) tap_done.* = true;
    return next_suh != null;
}

pub fn exl3LinearWithBuf(x: Enc, buf: mtl.Buffer, m: exl3.Matrix, in: B, out: B, n_rows: usize, pre_rotated: bool) !void {
    if (x.m.exl3_nax) |*en| {
        if (exl3NaxEligible(m)) {
            return exl3NaxSingleWithBuf(x, en, buf, m, in, out, n_rows, pre_rotated);
        }
    }
    if (x.m.exl3_m3) |*em| {
        if (exl3M3Eligible(m)) {
            return exl3M3SingleWithBuf(x, em, buf, m, in, out, n_rows, pre_rotated);
        }
    }
    const ep = &(x.m.exl3_pipes orelse return error.UnsupportedDoryMetalQuantization);
    const scratch: exl3.View = .{ .buffer = buf, .offset = 0 };
    const xv: exl3.View = .{ .buffer = in.buf, .offset = in.off };
    const yv: exl3.View = .{ .buffer = out.buf, .offset = out.off };
    const rows_cfg: exl3.Rows = .{ .count = n_rows, .x_stride = m.k, .y_stride = m.n, .output = .bf16 };
    if (pre_rotated) {
        try exl3.encodePreRotated(ep, x.e, m, xv, yv, scratch, rows_cfg);
    } else {
        try exl3.encode(ep, x.e, m, xv, yv, scratch, rows_cfg);
    }
}

pub fn exl3Linear(x: Enc, m: exl3.Matrix, in: B, out: B, n_rows: usize, pre_rotated: bool) !void {
    const buf = x.s.exl3 orelse return error.MissingExl3Scratch;
    return exl3LinearWithBuf(x, buf, m, in, out, n_rows, pre_rotated);
}

pub fn exl3RotateGroup(x: Enc, first: exl3.Matrix, in: B, n_rows: usize) !void {
    const ep = &(x.m.exl3_pipes orelse return error.UnsupportedDoryMetalQuantization);
    const scratch = try x.exl3Scratch();
    const xv: exl3.View = .{ .buffer = in.buf, .offset = in.off };
    try exl3.encodeRotateShared(ep, x.e, first.suh, first.suh_format == .packed_signs, xv, scratch, first.k, n_rows, 1, first.k);
    x.barrier();
}

pub fn linear(x: Enc, l: wts.Linear, in: B, out: B, n_rows: usize) !void {
    switch (l) {
        .bf16 => |d| {
            dense(x, d, in, out, n_rows, d.n);
            x.barrier();
        },
        .exl3 => |m| try exl3Linear(x, m, in, out, n_rows, false),
    }
}
