//! Fused single-token GDN decode (exact FP32 state): conv + a/b dot + Q/K norm + GDN (+ gnorm_out at slots >= 4).
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");
const gdn = @import("gdn_replay.zig");
const anchor = @import("anchor.zig");

const pops = hip.plan_ops;
const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const take = forward.take;

/// Plain fp16 weight address of a dense projection, or null if ineligible for fused gdn.a+b.
fn plainF16Weight(p: model.Projection, k: usize, n: usize) ?u64 {
    if (p.partial or p.k != k or p.n != n) return null;
    return switch (p.handle orelse return null) {
        .dense => |d| if (d.dtype == .f16 and d.weight % 16 == 0) d.weight else null,
        else => null,
    };
}

/// Whether this single-token window linear layer can fuse gdn.a+b + conv + Q/K norm + exact FP32 GDN (+ gnorm_out).
pub fn canConvPlan1(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    x: Tensor,
    rows: usize,
) bool {
    const st = m.anchor orelse return false;
    const d = m.dims;
    if (st.active or !gdn.allSingle(segs) or st.round.ready != segs.len) return false;
    if (!o.fused() or d.key_dim != 128 or d.value_dim != 128 or d.conv < 1 or d.conv > 8) return false;
    if (m.act == .f32 or x.kind != m.act or x.ptr % 16 != 0 or d.hidden % 8 != 0) return false;
    if (o.l.fnx_dec.flags == 0 or rows * d.key_heads > hip.launches.flashnext_decode.Fns.flags_cap) return false;
    if (plainF16Weight(l.a, d.hidden, d.value_heads) == null) return false;
    if (plainF16Weight(l.b, d.hidden, d.value_heads) == null) return false;
    return true;
}

/// Fused single-token GDN across 1..64 streams: `qkv+z` -> 1-launch conv+a/b+plan1(+gnorm_out) -> `out_proj`.
pub fn linearConvPlan1(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
) !Tensor {
    const d = m.dims;
    const ch = d.convWidth();
    const vw = d.value_heads * d.value_dim;
    const wa = plainF16Weight(l.a, d.hidden, d.value_heads).?;
    const wb = plainF16Weight(l.b, d.hidden, d.value_heads).?;
    const rp = m.anchor.?.round.ref(segs.len);
    var qz: [2]Tensor = undefined;
    if (!try o.projectGroup(x, &.{ l.qkv, l.z }, rows, &qz)) {
        qz[0] = try o.project(x, l.qkv, rows, false);
        qz[1] = try o.project(x, l.z, rows, false);
    }
    const out = try take(o, m.act, rows * vw);
    if (rows == segs.len and d.value_dim == 128 and segs.len >= 4) {
        try pops.gdnConvSingle(o, .{
            .x = qz[0].ptr,
            .kind = @backingInt(m.act),
            .weight = l.conv,
            .qw = m.qk.q,
            .kw_w = m.qk.k,
            .eps = m.qk.eps,
            .x_in = x.ptr,
            .ga = wa,
            .gb = wb,
            .a_log = l.a_log,
            .dt_bias = l.dt_bias,
            .y = 0,
            .flags = o.l.fnx_dec.flags,
            .plan = rp.args,
            .layer = @intCast(index),
            .channels = @intCast(ch),
            .kernel = @intCast(d.conv),
            .key_heads = @intCast(d.key_heads),
            .value_heads = @intCast(d.value_heads),
            .dv = @intCast(d.value_dim),
            .x_k = @intCast(d.hidden),
            .norm_w = l.norm,
            .z_gate = qz[1].ptr,
            .out = out.ptr,
            .norm_eps = d.eps,
            .sigmoid_gate = @intFromBool(d.gate == .sigmoid),
        }, segs.len);
        return o.project(out, l.out, rows, l.out.partial);
    }
    const y = try o.arena.of(f32, rows * vw);
    try pops.gdnConvSingle(o, .{
        .x = qz[0].ptr,
        .kind = @backingInt(m.act),
        .weight = l.conv,
        .qw = m.qk.q,
        .kw_w = m.qk.k,
        .eps = m.qk.eps,
        .x_in = x.ptr,
        .ga = wa,
        .gb = wb,
        .a_log = l.a_log,
        .dt_bias = l.dt_bias,
        .y = y,
        .flags = o.l.fnx_dec.flags,
        .plan = rp.args,
        .layer = @intCast(index),
        .channels = @intCast(ch),
        .kernel = @intCast(d.conv),
        .key_heads = @intCast(d.key_heads),
        .value_heads = @intCast(d.value_heads),
        .dv = @intCast(d.value_dim),
        .x_k = @intCast(d.hidden),
    }, segs.len);
    try o.gnormOut(y, l.norm, qz[1], out, rows * d.value_heads, d.value_dim, d.eps, d.gate);
    return o.project(out, l.out, rows, l.out.partial);
}

/// Dispatches fused single-token GDN or deferred anchor verify with fused a/b; returns null for legacy paths.
pub fn tryLinear(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    x: Tensor,
    rows: usize,
    window: bool,
) !?Tensor {
    if (!window) return null;
    if (canConvPlan1(o, m, l, segs, x, rows)) return try linearConvPlan1(o, m, l, segs, index, x, rows);
    if (m.anchor) |st| if (anchor.canFuseAb(o, m, l, segs, index, x, rows, st)) {
        var qz: [2]Tensor = undefined;
        if (!try o.projectGroup(x, &.{ l.qkv, l.z }, rows, &qz)) {
            qz[0] = try o.project(x, l.qkv, rows, false);
            qz[1] = try o.project(x, l.z, rows, false);
        }
        return try anchor.linear(o, m, l, segs, index, qz[0], qz[1], x, x, rows, st, true);
    };
    return null;
}
