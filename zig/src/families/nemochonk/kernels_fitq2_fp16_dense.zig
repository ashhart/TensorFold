//! Zero-parity 1-pass FP16 NAX dense + BF16 gate orchestration for FITQ 2.0 prefill.
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");
const kf = @import("kernels_fitq2.zig");
const ex = @import("kernels_fitq2_exact.zig");

const Ref = abi.Ref;
const DenseW = kf.DenseW;

pub const XArgs = extern struct { m: u32, k: u32, src_stride: u32, src_f32: u32, clamp_scale: f32, pad: u32 };
pub const WArgs = extern struct { n: u32, k: u32, has_si: u32, pad: u32 };
pub const NaxArgs = extern struct { m: u32, n: u32, k: u32, code: u32, mode: u32, y_stride: u32, col_off: u32, has_so: u32, out_f32: u32, pad: u32 };
pub const GateWArgs = extern struct { n: u32, k: u32 };

pub const Fp16Pipelines = struct {
    prep_x: mtl.Pipeline,
    prep_w12_rot: mtl.Pipeline,
    prep_w14_rot: mtl.Pipeline,
    prep_w12_raw: mtl.Pipeline,
    prep_w14_raw: mtl.Pipeline,
    prep_gate: mtl.Pipeline,
    rot_out: mtl.Pipeline,
    nax: ?mtl.Pipeline = null,

    pub fn init(device: mtl.Device, lib: mtl.Library) !Fp16Pipelines {
        var p: Fp16Pipelines = .{
            .prep_x = try mtl.Pipeline.init(device, lib, "nc_fq2_bf16_to_fp16_scaled", false),
            .prep_w12_rot = try mtl.Pipeline.init(device, lib, "nc_fq2_fp16_unpack_w12_rot", false),
            .prep_w14_rot = try mtl.Pipeline.init(device, lib, "nc_fq2_fp16_unpack_w14_rot", false),
            .prep_w12_raw = try mtl.Pipeline.init(device, lib, "nc_fq2_fp16_unpack_w12_raw", false),
            .prep_w14_raw = try mtl.Pipeline.init(device, lib, "nc_fq2_fp16_unpack_w14_raw", false),
            .prep_gate = try mtl.Pipeline.init(device, lib, "nc_fq2_bf16_gate_to_fp16_scaled", false),
            .rot_out = try mtl.Pipeline.init(device, lib, "nc_fq2_fp16_rot128_out", false),
        };
        errdefer p.deinit();
        if (device.tensorUnits()) p.nax = try mtl.Pipeline.init(device, lib, "nc_fq2_dense_fp16_nax_128x128", false);
        return p;
    }

    pub fn deinit(p: *Fp16Pipelines) void {
        p.prep_x.deinit();
        p.prep_w12_rot.deinit();
        p.prep_w14_rot.deinit();
        p.prep_w12_raw.deinit();
        p.prep_w14_raw.deinit();
        p.prep_gate.deinit();
        p.rot_out.deinit();
        if (p.nax) |x| x.deinit();
    }
};

pub const XPrep = struct { x: Ref, invs: Ref };
pub const WaveOp = struct { w: DenseW, dst: Ref, y_stride: u32, col_off: u32, out_f32: bool };

fn fits(buf: mtl.Buffer, off: usize, need: usize) bool {
    return kf.fitsSpan(off, need, buf.length());
}

inline fn sync(e: mtl.ComputeEncoder) void {
    if (e.dispatchType() == .concurrent) e.barrier();
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

pub const Sizes = struct { w: usize, x: usize, meta: usize };

pub fn denseShapeOk(w: DenseW, rows: u32) bool {
    if (rows < 64 or w.k % 128 != 0 or w.n % 64 != 0) return false;
    if (w.code != 12 and w.code != 14) return false;
    return (w.rot_in == 128 and w.rot_out == 128) or (w.rot_in == 0 and w.rot_out == 0);
}

pub fn denseSizes(rows: u32, w: DenseW) Sizes {
    return .{ .w = @as(usize, w.n) * @as(usize, w.k) * 2, .x = @as(usize, rows) * @as(usize, w.k) * 2, .meta = @as(usize, rows) * 4 };
}

pub fn gateShapeOk(rows: u32, k: u32, n: u32) bool {
    return rows >= 64 and k % 128 == 0 and n % 64 == 0;
}

pub fn gateSizes(rows: u32, k: u32, n: u32) Sizes {
    return .{ .w = @as(usize, n) * @as(usize, k) * 2, .x = @as(usize, rows) * @as(usize, k) * 2, .meta = @as(usize, rows) * 4 + @as(usize, n) * 4 + 256 };
}

pub fn canDense(p: *const Fp16Pipelines, w: DenseW, rows: u32, es: ex.ExactScratch) bool {
    if (p.nax == null or !denseShapeOk(w, rows)) return false;
    const s = denseSizes(rows, w);
    return fits(es.y_i64.buf, es.y_i64.off, s.w) and fits(es.xs.buf, es.xs.off, s.x) and fits(es.meta.buf, es.meta.off, s.meta);
}

pub fn canGate(p: *const Fp16Pipelines, rows: u32, k: u32, n: u32, es: ex.ExactScratch) bool {
    if (p.nax == null or !gateShapeOk(rows, k, n)) return false;
    const s = gateSizes(rows, k, n);
    return fits(es.y_i64.buf, es.y_i64.off, s.w) and fits(es.xs.buf, es.xs.off, s.x) and fits(es.meta.buf, es.meta.off, s.meta);
}

pub fn prepX(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, src: Ref, rows: u32, src_stride: u32, k: u32, src_f32: bool, clamp_scale: f32, es: ex.ExactScratch) XPrep {
    const a = XArgs{ .m = rows, .k = k, .src_stride = src_stride, .src_f32 = @intFromBool(src_f32), .clamp_scale = clamp_scale, .pad = 0 };
    e.setPipeline(p.prep_x);
    e.setBuffer(src.buf, src.off, 0);
    e.setBuffer(es.xs.buf, es.xs.off, 1);
    e.setBuffer(es.meta.buf, es.meta.off, 2);
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
    return .{ .x = es.xs, .invs = es.meta };
}

fn prepWAt(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, w: DenseW, rot: bool, es: ex.ExactScratch, y64: Ref) void {
    const pipe = if (rot) (if (w.code == 14) p.prep_w14_rot else p.prep_w12_rot) else (if (w.code == 14) p.prep_w14_raw else p.prep_w12_raw);
    const si = w.sign_in orelse es.dummy;
    const a = WArgs{ .n = w.n, .k = w.k, .has_si = @intFromBool(w.sign_in != null), .pad = 0 };
    e.setPipeline(pipe);
    e.setBuffer(w.streams.buf, w.streams.off, 0);
    e.setBuffer(si.buf, si.off, 1);
    e.setBuffer(y64.buf, y64.off, 2);
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(w.k / 128, w.n / 16, 1), mtl.Size.of(512, 1, 1));
}

fn prepW(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, w: DenseW, rot: bool, es: ex.ExactScratch) void {
    prepWAt(p, e, w, rot, es, es.y_i64);
}

fn naxDenseAt(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, px: XPrep, w: DenseW, s: Ref, dst: Ref, rows: u32, y_stride: u32, col_off: u32, out_f32: bool, es: ex.ExactScratch, y64: Ref, yraw: Ref) void {
    const rot = (w.rot_in == 128);
    const a = NaxArgs{
        .m = rows,
        .n = w.n,
        .k = w.k,
        .code = w.code,
        .mode = if (rot) 0 else 1,
        .y_stride = y_stride,
        .col_off = col_off,
        .has_so = if (rot) 0 else @intFromBool(w.out_signs != null),
        .out_f32 = if (rot) 0 else @intFromBool(out_f32),
        .pad = 0,
    };
    const so = w.out_signs orelse es.dummy;
    e.setPipeline(p.nax.?);
    e.setBuffer(px.x.buf, px.x.off, 0);
    e.setBuffer(y64.buf, y64.off, 1);
    e.setBuffer(s.buf, s.off, 2);
    e.setBuffer(px.invs.buf, px.invs.off, 3);
    e.setBuffer(so.buf, so.off, 4);
    e.setBuffer(if (rot) yraw.buf else dst.buf, if (rot) yraw.off else dst.off, 5);
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of((w.n + 127) / 128, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
}

fn naxDense(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, px: XPrep, w: DenseW, s: Ref, dst: Ref, rows: u32, y_stride: u32, col_off: u32, out_f32: bool, es: ex.ExactScratch) void {
    naxDenseAt(p, e, px, w, s, dst, rows, y_stride, col_off, out_f32, es, es.y_i64, es.y_raw);
}

fn rotOutAt(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, dst: Ref, w: DenseW, rows: u32, y_stride: u32, col_off: u32, out_f32: bool, es: ex.ExactScratch, yraw: Ref) void {
    const so = w.out_signs orelse es.dummy;
    const a = NaxArgs{
        .m = rows,
        .n = w.n,
        .k = w.k,
        .code = w.code,
        .mode = 0,
        .y_stride = y_stride,
        .col_off = col_off,
        .has_so = @intFromBool(w.out_signs != null),
        .out_f32 = @intFromBool(out_f32),
        .pad = 0,
    };
    e.setPipeline(p.rot_out);
    e.setBuffer(yraw.buf, yraw.off, 0);
    e.setBuffer(so.buf, so.off, 1);
    e.setBuffer(dst.buf, dst.off, 2);
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(((w.n >> 7) + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
}

fn rotOut(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, dst: Ref, w: DenseW, rows: u32, y_stride: u32, col_off: u32, out_f32: bool, es: ex.ExactScratch) void {
    rotOutAt(p, e, dst, w, rows, y_stride, col_off, out_f32, es, es.y_raw);
}

pub fn denseWave(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, px: XPrep, ops: []const WaveOp, rows: u32, es: ex.ExactScratch) bool {
    var need64: usize = 0;
    var need_raw: usize = 0;
    for (ops) |op| {
        if (!canDense(p, op.w, rows, es)) return false;
        need64 = alignUp(need64, 256) + @as(usize, op.w.n) * op.w.k * 2;
        if (op.w.rot_in == 128) need_raw = alignUp(need_raw, 256) + @as(usize, rows) * op.w.n * 4;
    }
    if (!fits(es.y_i64.buf, es.y_i64.off, need64)) return false;
    if (!fits(es.y_raw.buf, es.y_raw.off, need_raw)) return false;
    var off64: usize = 0;
    var off_raw: usize = 0;
    for (ops) |op| {
        const rot = op.w.rot_in == 128;
        prepWAt(p, e, op.w, rot, es, es.y_i64.at(off64));
        off64 = alignUp(off64 + @as(usize, op.w.n) * op.w.k * 2, 256);
        if (rot) off_raw = alignUp(off_raw + @as(usize, rows) * op.w.n * 4, 256);
    }
    sync(e);
    off64 = 0;
    off_raw = 0;
    for (ops) |op| {
        const rot = op.w.rot_in == 128;
        const y64 = es.y_i64.at(off64);
        const yraw = if (rot) es.y_raw.at(off_raw) else es.y_raw;
        naxDenseAt(p, e, px, op.w, op.w.s_row, op.dst, rows, op.y_stride, op.col_off, op.out_f32, es, y64, yraw);
        off64 = alignUp(off64 + @as(usize, op.w.n) * op.w.k * 2, 256);
        if (rot) off_raw = alignUp(off_raw + @as(usize, rows) * op.w.n * 4, 256);
    }
    sync(e);
    off_raw = 0;
    for (ops) |op| {
        const rot = op.w.rot_in == 128;
        if (rot) {
            rotOutAt(p, e, op.dst, op.w, rows, op.y_stride, op.col_off, op.out_f32, es, es.y_raw.at(off_raw));
            off_raw = alignUp(off_raw + @as(usize, rows) * op.w.n * 4, 256);
        }
    }
    sync(e);
    return true;
}

pub fn densePrepared(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, px: XPrep, w: DenseW, dst: Ref, rows: u32, y_stride: u32, col_off: u32, out_f32: bool, es: ex.ExactScratch) bool {
    if (!canDense(p, w, rows, es)) return false;
    const rot = (w.rot_in == 128);
    prepW(p, e, w, rot, es);
    sync(e);
    naxDense(p, e, px, w, w.s_row, dst, rows, y_stride, col_off, out_f32, es);
    if (rot) {
        sync(e);
        rotOut(p, e, dst, w, rows, y_stride, col_off, out_f32, es);
    }
    sync(e);
    return true;
}

pub fn denseOrFallback(pe: *const ex.ExactPipelines, p: *const Fp16Pipelines, e: mtl.ComputeEncoder, src: Ref, w: DenseW, dst: Ref, rows: u32, src_stride: u32, y_stride: u32, col_off: u32, out_f32: bool, clamp_scale: f32, slices: u32, es: ex.ExactScratch) void {
    if (canDense(p, w, rows, es)) {
        const px = prepX(p, e, src, rows, src_stride, w.k, false, clamp_scale, es);
        if (densePrepared(p, e, px, w, dst, rows, y_stride, col_off, out_f32, es)) return;
    }
    pe.dense(e, src, w, dst, rows, src_stride, y_stride, col_off, out_f32, clamp_scale, slices, es);
}

pub fn gatePrepared(p: *const Fp16Pipelines, e: mtl.ComputeEncoder, px: XPrep, w_bf16: Ref, dst: Ref, rows: u32, n: u32, k: u32, y_stride: u32, es: ex.ExactScratch) bool {
    if (!canGate(p, rows, k, n, es)) return false;
    const col_byte = (@as(usize, rows) * 4 + 255) & ~@as(usize, 255);
    const col_scale = es.meta.at(col_byte);
    const wa = GateWArgs{ .n = n, .k = k };
    e.setPipeline(p.prep_gate);
    e.setBuffer(w_bf16.buf, w_bf16.off, 0);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 1);
    e.setBuffer(col_scale.buf, col_scale.off, 2);
    e.setValue(wa, 3);
    e.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(256, 1, 1));
    sync(e);
    const a = NaxArgs{ .m = rows, .n = n, .k = k, .code = 0, .mode = 2, .y_stride = y_stride, .col_off = 0, .has_so = 0, .out_f32 = 1, .pad = 0 };
    e.setPipeline(p.nax.?);
    e.setBuffer(px.x.buf, px.x.off, 0);
    e.setBuffer(es.y_i64.buf, es.y_i64.off, 1);
    e.setBuffer(col_scale.buf, col_scale.off, 2);
    e.setBuffer(px.invs.buf, px.invs.off, 3);
    e.setBuffer(es.dummy.buf, es.dummy.off, 4);
    e.setBuffer(dst.buf, dst.off, 5);
    e.setValue(a, 6);
    e.dispatchGroups(mtl.Size.of((n + 127) / 128, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
    sync(e);
    return true;
}

pub fn gateOrFallback(pe: *const ex.ExactPipelines, p: *const Fp16Pipelines, e: mtl.ComputeEncoder, src: Ref, w_bf16: Ref, dst: Ref, rows: u32, src_stride: u32, k: u32, n: u32, y_stride: u32, es: ex.ExactScratch) void {
    if (canGate(p, rows, k, n, es)) {
        const px = prepX(p, e, src, rows, src_stride, k, false, 0.0, es);
        if (gatePrepared(p, e, px, w_bf16, dst, rows, n, k, y_stride, es)) return;
    }
    pe.bf16DenseExact(e, src, w_bf16, dst, 0, true, rows, k, n, src_stride, y_stride);
}

test "FITQ2 FP16 dense and gate host shapes and spans" {
    try std.testing.expectEqual(@as(usize, 0), alignUp(0, 256));
    try std.testing.expectEqual(@as(usize, 256), alignUp(1, 256));
    try std.testing.expectEqual(@as(usize, 512), alignUp(257, 256));
    const w = DenseW{ .streams = .{ .buf = undefined, .off = 0 }, .s_row = .{ .buf = undefined, .off = 0 }, .n = 128, .k = 256, .code = 12 };
    try std.testing.expect(denseShapeOk(w, 64));
    try std.testing.expect(!denseShapeOk(w, 63));
    var bad = w;
    bad.code = 9;
    try std.testing.expect(!denseShapeOk(bad, 64));
    bad = w;
    bad.rot_out = 0;
    try std.testing.expect(!denseShapeOk(bad, 64));
    const s = denseSizes(64, w);
    try std.testing.expectEqual(@as(usize, 128 * 256 * 2), s.w);
    try std.testing.expectEqual(@as(usize, 64 * 256 * 2), s.x);
    try std.testing.expectEqual(@as(usize, 64 * 4), s.meta);
    try std.testing.expect(gateShapeOk(64, 256, 128));
    try std.testing.expect(!gateShapeOk(63, 256, 128));
    try std.testing.expect(!gateShapeOk(64, 250, 128));
    try std.testing.expect(!gateShapeOk(64, 256, 120));
    const g = gateSizes(64, 256, 128);
    try std.testing.expectEqual(@as(usize, 128 * 256 * 2), g.w);
    try std.testing.expectEqual(@as(usize, 64 * 256 * 2), g.x);
    try std.testing.expectEqual(@as(usize, 64 * 4 + 128 * 4 + 256), g.meta);
    var p: Fp16Pipelines = undefined;
    p.nax = null;
    try std.testing.expect(!canDense(&p, w, 64, undefined));
    try std.testing.expect(!canGate(&p, 64, 256, 128, undefined));
}
