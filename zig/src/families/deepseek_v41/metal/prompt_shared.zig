//! Shared expert w1/w3 and batched wo_a: Ozaki V2 dynamic S=6/7/8 CRT + exact small-row/OOM fallback.
const mtl = @import("metal");
const x3 = @import("exl3_proj").exl3_projection;
const x3_oz = @import("exl3_proj").exl3_ozaki;
const ctx_ = @import("ctx.zig");
const pipelines = @import("pipelines.zig");
const calls = @import("calls.zig");
const weights = @import("weights.zig");
const Ref = ctx_.Ref;

pub fn gateUp(p: *const pipelines.Pipelines, e: mtl.ComputeEncoder, sh: [3]weights.X3Matrix, in: Ref, y: Ref, yq: Ref, rows: u32, limit: f32, scratch: Ref) !void {
    const q = if (p.x3) |*v| v else return error.Exl3PipelinesMissing;
    if (q.ozaki != null and rows >= 64) {
        const r0: x3.Rows = .{ .count = rows, .x_stride = sh[0].k, .y_stride = sh[0].n };
        const r2: x3.Rows = .{ .count = rows, .x_stride = sh[2].k, .y_stride = sh[2].n };
        if (x3_oz.supportsSmall(sh[0], rows, r0) and x3_oz.supportsSmall(sh[2], rows, r2)) {
            try pipelines.exl3.proj(q, e, sh[0], in, y, rows, false, scratch);
            try pipelines.exl3.proj(q, e, sh[2], in, yq, rows, false, scratch);
            e.barrier();
            calls.swiglu(p, e, y, yq, y, yq, @intCast(rows * sh[0].n), limit);
            e.barrier();
            return;
        }
    }
    try pipelines.exl3.gateUp(q, e, sh[0], sh[2], in, y, yq, rows, limit, scratch);
}

/// Batched wo_a projections of an EXL3 layer: Ozaki V2 batch chain when loaded, else per-group exact launches.
pub fn outputX3(x: anytype, e: mtl.ComputeEncoder, m: *const weights.X3, oq: Ref, oa: Ref, G: u32, R: u32, kg: u32, ol: u32) !void {
    const p = if (x.p.x3) |*q| q else return error.Exl3PipelinesMissing;
    var ms: [8]weights.X3Matrix = undefined;
    var ins: [8]Ref = undefined;
    var outs: [8]Ref = undefined;
    for (0..G) |gi| {
        ms[gi] = m.m.wo_a[gi] orelse return error.MissingProjection;
        ins[gi] = ctx_.plus(oq, gi * R * kg * 2);
        outs[gi] = ctx_.plus(oa, gi * R * ol * 2);
    }
    if (!try pipelines.exl3.projBatch(p, e, ms[0..G], ins[0..G], outs[0..G], R, false)) {
        for (0..G) |gi| {
            try x.x3Proj(e, ms[gi], ins[gi], outs[gi], R, false);
            e.barrier();
        }
    }
}
