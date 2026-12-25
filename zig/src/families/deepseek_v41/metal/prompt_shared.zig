//! Shared expert w1/w3: Ozaki S=8 CRT (rows >= 64) + exact small-row/OOM fallback, else legacy gate/up.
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
