//! What a layer's encoders share in one launch: the config, kernels, buffers, the slot's state and the rows' geometry.
const std = @import("std");
const mtl = @import("metal");
const Config = @import("dsv41").config.Config;
const pipelines = @import("pipelines.zig");
const scratch = @import("scratch.zig");
const kv = @import("kv.zig");
const rope = @import("rope.zig");
const weights = @import("weights.zig");

pub const Ref = pipelines.glue.Ref;
const fp8 = pipelines.fp8;

/// One slot's rows of a launch: its state, first position and row count; rows follow in order from row `r0`.
pub const Seg = struct { slot: *const kv.Slot, p0: u32, r0: u32, n: u32 };

pub const Ctx = struct {
    c: *const Config,
    p: *const pipelines.Pipelines,
    s: *const scratch.Scratch,
    slot: *const kv.Slot,
    tables: *const rope.Tables,
    /// the launch's first position and its row count (consecutive positions of one stream)
    p0: u32,
    rows: u32,
    /// rows of several slots, one segment each in row order (empty: the launch is one stream's `p0`, `rows`)
    segs: []const Seg = &.{},
    /// first row of this context inside the launch's buffers (nonzero only in a segment's context of `parts`)
    r0: u32 = 0,
    /// true for DSpark drafter passes (uses Metal 4 NAX FP8 kernels when available; target keeps exact FP8)
    dspark: bool = false,

    /// Total rows of the launch.
    pub fn total(x: *const Ctx) u32 {
        return if (x.segs.len == 0) x.rows else x.segs[x.segs.len - 1].r0 + x.segs[x.segs.len - 1].n;
    }

    /// The contexts of the slot-bound stages: one a segment, each over its rows only (just this one without segments).
    pub fn parts(x: *const Ctx, out: *[pipelines.max_rows]Ctx) []const Ctx {
        if (x.segs.len == 0) {
            out[0] = x.*;
            return out[0..1];
        }
        for (x.segs, 0..) |sg, i| {
            out[i] = x.*;
            out[i].slot = sg.slot;
            out[i].p0 = sg.p0;
            out[i].rows = sg.n;
            out[i].r0 = sg.r0;
            out[i].segs = &.{};
        }
        return out[0..x.segs.len];
    }

    /// A row-indexed buffer at this context's first row, `bytes` a row.
    pub fn row(x: *const Ctx, r: Ref, bytes: usize) Ref {
        return plus(r, @as(usize, x.r0) * bytes);
    }

    /// The row records at Meta index `at`, `stride` entries a row, from this context's first row.
    pub fn metaRow(x: *const Ctx, at: usize, stride: usize) Ref {
        return x.s.metaAt(at + stride * x.r0);
    }

    /// A dense FP8 projection of the launch's rows: x [rows][k] bf16 to y [rows][n].
    pub fn proj(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, f32_out: bool) !void {
        try x.projBatch(e, in, w, out, f32_out, .{});
    }

    /// A layer's dense linear `f` of the launch's rows: its EXL3 group on an EXL3 pack, else its FP8 projection.
    pub fn lin(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: Lin, out: Ref) !void {
        if (w.x3) |*m| return x.x3Proj(e, exl3Of(m, f) orelse return error.MissingProjection, in, out, false);
        return x.proj(e, in, fp8Of(w, f) orelse return error.MissingProjection, out, false);
    }

    /// An EXL3 pack's linear `m` of the launch's rows: x [rows][k] bf16 to y [rows][n] (bf16 or fp32).
    pub fn x3Proj(x: *const Ctx, e: mtl.ComputeEncoder, m: weights.X3Matrix, in: Ref, out: Ref, f32_out: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.proj(p, e, m, in, out, x.rows, f32_out, x.s.x3);
    }

    /// Runs independent EXL3 dense projections concurrently in 3 waves on NAX when eligible.
    pub fn x3Wave(x: *const Ctx, e: mtl.ComputeEncoder, items: []const pipelines.exl3.WaveItem) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.projWave(p, e, items, x.rows, x.s.x3);
    }

    /// `x3Proj` inside a wave the caller closes with a barrier: EXL3 launches overlap, FP8 projections keep their path.
    pub fn x3ProjWave(x: *const Ctx, e: mtl.ComputeEncoder, m: weights.X3Matrix, in: Ref, out: Ref, f32_out: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.projWaveSingle(p, e, m, in, out, x.rows, f32_out, x.s.x3);
    }

    /// `lin` for a wave the caller closes with a barrier.
    pub fn linWave(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: *const weights.Layer, comptime f: Lin, out: Ref) !void {
        if (w.x3) |*m| return x.x3ProjWave(e, exl3Of(m, f) orelse return error.MissingProjection, in, out, false);
        return x.proj(e, in, fp8Of(w, f) orelse return error.MissingProjection, out, false);
    }

    /// One projection of a wave the caller closes: its matrix, its input and the output it lands in.
    pub const Wave = pipelines.exl3.Wave;

    /// A wave of one to eight EXL3 projections: every sums launch back to back, one barrier, every rotate_out.
    pub fn x3ProjWaveBatch(x: *const Ctx, e: mtl.ComputeEncoder, items: []const Wave, trail_barrier: bool) !void {
        const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
        try pipelines.exl3.projWaveBatch(p, e, items, x.rows, x.s.x3, trail_barrier);
    }

    /// `proj` over a batch of same-shape launches in one dispatch; the kernel by row count, a row's bits the same.
    pub fn projBatch(x: *const Ctx, e: mtl.ComputeEncoder, in: Ref, w: weights.Fp8, out: Ref, f32_out: bool, b: fp8.Batch) !void {
        // an EXL3 layer's FP8 fields are empty: a launch that reaches one is refused, never run on them
        if (w.n == 0 or w.k == 0) return error.UnwiredExl3Projection;
        if (x.dspark) if (x.p.fp8_nax) |*nax| {
            const nc: pipelines.fp8_nax.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .out = if (f32_out) .f32 else .bf16 };
            if (pipelines.fp8_nax.takes(nc)) return pipelines.fp8_nax.encode(nax, e, cv(pipelines.fp8_nax.Ref, in), cv(pipelines.fp8_nax.Ref, w.w), cv(pipelines.fp8_nax.Ref, w.s), cv(pipelines.fp8_nax.Ref, out), nc, b);
        };
        if (x.rows > fp8.max_rows) {
            const m = pipelines.fp8_mma;
            const call: m.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .out = if (f32_out) .f32 else .bf16 };
            for (0..b.n) |bi| {
                const i: i64 = @intCast(bi);
                const ir = Ref{ .buf = in.buf, .off = @intCast(@as(i64, @intCast(in.off)) + i * b.xs) };
                const wr = Ref{ .buf = w.w.buf, .off = @intCast(@as(i64, @intCast(w.w.off)) + i * b.ws) };
                const sr = Ref{ .buf = w.s.buf, .off = @intCast(@as(i64, @intCast(w.s.off)) + i * b.ss) };
                const yr = Ref{ .buf = out.buf, .off = @intCast(@as(i64, @intCast(out.off)) + i * b.ys) };
                try m.encode(&x.p.mma, e, cv(m.Ref, ir), cv(m.Ref, wr), cv(m.Ref, sr), cv(m.Ref, yr), call);
            }
            return;
        }
        const t = pipelines.fp8_tile;
        const tc: t.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .out = if (f32_out) .f32 else .bf16 };
        if (t.takes(tc, b.n)) return t.encode(&x.p.tile, e, cv(t.Ref, in), cv(t.Ref, w.w), cv(t.Ref, w.s), cv(t.Ref, out), tc, .{ .n = b.n, .xs = b.xs, .ws = b.ws, .ss = b.ss, .ys = b.ys });
        const call: fp8.Call = .{ .k = w.k, .n = w.n, .rows = x.rows, .split = fp8.splitOf(w.k), .out = if (f32_out) .f32 else .bf16 };
        try fp8.encodeWhole(&x.p.fp8, e, cv(fp8.Ref, in), cv(fp8.Ref, w.w), cv(fp8.Ref, w.s), cv(fp8.Ref, out), call, b);
    }

    /// The row records of a compress ratio (1 or 2) at Meta index `base`.
    pub fn byRatio(x: *const Ctx, base: usize, ratio: u32) Ref {
        return x.s.metaAt(base + (ratio - 1) * pipelines.max_rows + x.r0);
    }

    pub fn meta(x: *const Ctx, at: usize) Ref {
        return x.s.metaAt(at + x.r0);
    }

    pub fn table(x: *const Ctx, layer: u32) Ref {
        return .{ .buf = x.tables.of(if (x.c.compressRatio(layer) > 0) .compressed else .window) };
    }

    /// Keys the launch's last row reaches at a compress ratio.
    pub fn keys(x: *const Ctx, ratio: u32) u32 {
        return (x.p0 + x.rows) / ratio;
    }
};

/// The layer's dense linears `Ctx.lin` takes, by the forward's names.
pub const Lin = enum { wq_a, wkv, wq_b, wo_b, ix_wq_b };

pub fn fp8Of(w: *const weights.Layer, comptime f: Lin) ?weights.Fp8 {
    return @field(w, @tagName(f));
}

pub fn exl3Of(m: *const weights.X3, comptime f: Lin) ?weights.X3Matrix {
    return @field(m.m, @tagName(f));
}

/// A buffer place as another helper's Ref type.
pub fn cv(comptime T: type, r: Ref) T {
    return .{ .buf = r.buf, .off = r.off };
}

/// A buffer at an offset from a place.
pub fn plus(r: Ref, bytes: usize) Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

pub fn whole(b: mtl.Buffer) Ref {
    return .{ .buf = b };
}

test "a launch's keys follow its last row" {
    const c: Config = .{};
    var x: Ctx = undefined;
    x.c = &c;
    x.p0 = 9;
    x.rows = 4;
    try std.testing.expectEqual(@as(u32, 13), x.keys(1));
    try std.testing.expectEqual(@as(u32, 6), x.keys(2));
}
