//! Float32 linear, embedding, norm, add, SwiGLU and MoE Metal encoders (reads real MLX affine and bf16 layouts).
const mtl = @import("metal");
const wts = @import("weights.zig");
const pipes32 = @import("pipes32.zig");
const Ref = wts.Ref;
const Pipes = pipes32.Pipes;

pub const EmbedArgs = extern struct { rows: u32, hidden: u32, bits: u32, group: u32 };
pub const RowsArgs = extern struct { rows: u32, width: u32, x_stride: u32, y_stride: u32, eps: f32 };
pub const AffineArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldo: u32, out_col0: u32, bits: u32, group: u32 };
pub const Bf16Args = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldo: u32 };
pub const RouterArgs = extern struct { rows: u32, e_out: u32, k: u32 };
pub const RouteSelArgs = extern struct { rows: u32, experts: u32, topk: u32, norm_topk: u32, routed_scale: f32 };
pub const MoeArgs = extern struct { rows: u32, topk: u32, n: u32, k: u32, experts: u32, bits: u32, group: u32, up_bits: u32, up_group: u32, limit: f32 };
pub const CombArgs = extern struct { rows: u32, hidden: u32, topk: u32 };

fn bind(e: mtl.ComputeEncoder, first: usize, refs: anytype) void {
    inline for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, first + i);
}

fn groups(n: u32, per: u32) usize {
    return (n + per - 1) / per;
}

pub fn embed(p: *const Pipes, e: mtl.ComputeEncoder, q: wts.Affine, ids: Ref, out: Ref, rows: u32, hidden: u32) void {
    e.setPipeline(p.embed);
    bind(e, 0, .{ ids, q.w, q.s, q.b, out });
    e.setValue(EmbedArgs{ .rows = rows, .hidden = hidden, .bits = q.bits, .group = q.group }, 5);
    e.dispatchGroups(mtl.Size.of(groups(hidden, 128), rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn rms(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, w: Ref, out: Ref, rows: u32, width: u32, x_stride: u32, y_stride: u32, eps: f32) void {
    e.setPipeline(p.rms);
    bind(e, 0, .{ in, w, out });
    e.setValue(RowsArgs{ .rows = rows, .width = width, .x_stride = x_stride, .y_stride = y_stride, .eps = eps }, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn add(p: *const Pipes, e: mtl.ComputeEncoder, a: Ref, b: Ref, out: Ref, n: u32) void {
    e.setPipeline(p.add);
    bind(e, 0, .{ a, b, out });
    e.setValue(n, 3);
    e.dispatchGroups(mtl.Size.of(groups(n, 256), 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn swiglu(p: *const Pipes, e: mtl.ComputeEncoder, gu: Ref, act: Ref, rows: u32, width: u32, x_stride: u32, y_stride: u32, limit: f32) void {
    e.setPipeline(p.swiglu);
    bind(e, 0, .{ gu, act });
    e.setValue(RowsArgs{ .rows = rows, .width = width, .x_stride = x_stride, .y_stride = y_stride, .eps = limit }, 2);
    e.dispatchGroups(mtl.Size.of(groups(width, 256), rows, 1), mtl.Size.of(256, 1, 1));
}

/// Affine projection across all runs of `q` (handles mixed-width split stacks), writing at `out_col0` within `ldo`.
pub fn affine(p: *const Pipes, e: mtl.ComputeEncoder, q: wts.Affine, in: Ref, ldx: u32, out: Ref, ldo: u32, rows: u32) void {
    affineSlice(p, e, q, in, ldx, out, ldo, rows, q.n);
}

/// Affine projection capped to the first `limit_n` output rows (e.g., truncated `draft_vocab` on LM head).
pub fn affineSlice(p: *const Pipes, e: mtl.ComputeEncoder, q: wts.Affine, in: Ref, ldx: u32, out: Ref, ldo: u32, rows: u32, limit_n: u32) void {
    e.setPipeline(p.affine_dense);
    for (0..@as(usize, q.more) + 1) |ri| {
        const r = q.run(ri);
        if (r.row >= limit_n or r.n == 0) continue;
        const take = @min(r.n, limit_n - r.row);
        bind(e, 0, .{ in, r.w, r.s, r.b, out });
        e.setValue(AffineArgs{
            .rows = rows,
            .n = take,
            .k = q.k,
            .ldx = ldx,
            .ldo = ldo,
            .out_col0 = r.row,
            .bits = r.bits,
            .group = r.group,
        }, 5);
        e.dispatchGroups(mtl.Size.of(groups(take, 4), rows, 1), mtl.Size.of(128, 1, 1));
    }
}

pub fn bf16Dense(p: *const Pipes, e: mtl.ComputeEncoder, w: Ref, in: Ref, ldx: u32, out: Ref, ldo: u32, n: u32, k: u32, rows: u32) void {
    e.setPipeline(p.bf16_dense);
    bind(e, 0, .{ in, w, out });
    e.setValue(Bf16Args{ .rows = rows, .n = n, .k = k, .ldx = ldx, .ldo = ldo }, 3);
    e.dispatchGroups(mtl.Size.of(groups(n, 4), rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn routerLogits(p: *const Pipes, e: mtl.ComputeEncoder, in: Ref, rp: Ref, out: Ref, rows: u32, e_out: u32, k: u32) void {
    e.setPipeline(p.router_logits);
    bind(e, 0, .{ in, rp, out });
    e.setValue(RouterArgs{ .rows = rows, .e_out = e_out, .k = k }, 3);
    e.dispatchGroups(mtl.Size.of(groups(e_out, 4), rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn routeSelect(p: *const Pipes, e: mtl.ComputeEncoder, logits: Ref, bias: Ref, pick: Ref, wts_out: Ref, rows: u32, experts: u32, topk: u32, norm_topk: bool, scale: f32) void {
    e.setPipeline(p.route_select);
    bind(e, 0, .{ logits, bias, pick, wts_out });
    e.setValue(RouteSelArgs{
        .rows = rows,
        .experts = experts,
        .topk = topk,
        .norm_topk = @intFromBool(norm_topk),
        .routed_scale = scale,
    }, 4);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn moeGateUp(p: *const Pipes, e: mtl.ComputeEncoder, x_in: Ref, pick: Ref, gate: wts.Affine, up: wts.Affine, act: Ref, rows: u32, topk: u32, experts: u32, limit: f32) void {
    e.setPipeline(p.moe_gateup);
    bind(e, 0, .{ x_in, pick, gate.w, gate.s, gate.b, up.w, up.s, up.b, act });
    e.setValue(MoeArgs{
        .rows = rows,
        .topk = topk,
        .n = gate.n,
        .k = gate.k,
        .experts = experts,
        .bits = gate.bits,
        .group = gate.group,
        .up_bits = up.bits,
        .up_group = up.group,
        .limit = limit,
    }, 9);
    e.dispatchGroups(mtl.Size.of(groups(gate.n, 4), @as(usize, rows) * topk, 1), mtl.Size.of(128, 1, 1));
}

pub fn moeDown(p: *const Pipes, e: mtl.ComputeEncoder, act: Ref, pick: Ref, down: wts.Affine, ye: Ref, rows: u32, topk: u32, experts: u32) void {
    e.setPipeline(p.moe_down);
    bind(e, 0, .{ act, pick, down.w, down.s, down.b, ye });
    e.setValue(MoeArgs{
        .rows = rows,
        .topk = topk,
        .n = down.n,
        .k = down.k,
        .experts = experts,
        .bits = down.bits,
        .group = down.group,
        .up_bits = down.bits,
        .up_group = down.group,
        .limit = 0,
    }, 6);
    e.dispatchGroups(mtl.Size.of(groups(down.n, 4), @as(usize, rows) * topk, 1), mtl.Size.of(128, 1, 1));
}

pub fn moeCombine(p: *const Pipes, e: mtl.ComputeEncoder, ys: Ref, ye: Ref, wts_in: Ref, branch: Ref, rows: u32, hidden: u32, topk: u32) void {
    e.setPipeline(p.moe_combine);
    bind(e, 0, .{ ys, ye, wts_in, branch });
    e.setValue(CombArgs{ .rows = rows, .hidden = hidden, .topk = topk }, 4);
    e.dispatchGroups(mtl.Size.of(groups(hidden, 256), rows, 1), mtl.Size.of(256, 1, 1));
}
