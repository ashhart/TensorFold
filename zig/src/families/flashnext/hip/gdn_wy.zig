//! gfx12 WMMA chunked WY prompt path for Flash Next's Gated DeltaNet mixer (opt-in via TF_HIP_PREFILL_WMMA=1).
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const forward = @import("forward.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const wy = hip.launches.gdn_wy;

pub fn eligible(o: Ops, m: *const model.Model, rows: usize, window: bool) bool {
    const d = m.dims;
    return !window and o.l.prefill_wmma and o.l.gdn_wy.wmma12 and
        wy.fits(rows, d.key_heads, d.value_heads, d.key_dim, d.value_dim, d.conv, @backingInt(m.act));
}

/// Fused conv4, QK-norm, gates, WY chunk scan and gated RMSNorm over every segment (handling prompt-cache marks).
pub fn linear(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    segs: []const forward.Seg,
    index: usize,
    qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    rows: usize,
) !Tensor {
    const d = m.dims;
    const ch = d.convWidth();
    const vw = d.value_heads * d.value_dim;
    const out = try forward.take(o, m.act, rows * vw);
    const mark = o.arena.mark();
    var max_seg: usize = 0;
    for (segs) |g| max_seg = @max(max_seg, g.tokens.len);
    const sub = @min(wy.sub_tokens, @max(@as(usize, 1), max_seg));
    const scratch = try o.arena.take(wy.Workspace.bytesFor(max_seg, sub, d.key_heads, d.value_heads));
    const conv_bytes = (d.conv - 1) * ch * 4;
    const next = try o.arena.take(conv_bytes);
    var at_row: usize = 0;
    for (segs) |g| {
        const n = g.tokens.len;
        const st = g.c.linearAt(index);
        var from: usize = 0;
        var conv_st = st.conv;
        for (g.marks) |mk| {
            const side = g.c.sideLinear(mk.side, index);
            try span(o, m, l, qkv, z, a, b, out, scratch, at_row + from, mk.row - from, conv_st, side.conv, st.state, sub);
            if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
                @ptrFromInt(side.state),
                @ptrFromInt(st.state),
                g.c.layout.state_bytes,
                o.stream,
            ));
            from = mk.row;
            conv_st = side.conv;
        }
        try span(o, m, l, qkv, z, a, b, out, scratch, at_row + from, n - from, conv_st, next, st.state, sub);
        if (o.stream != hip.counting) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
            @ptrFromInt(st.conv),
            @ptrFromInt(next),
            conv_bytes,
            o.stream,
        ));
        at_row += n;
    }
    o.arena.release(mark);
    return o.project(out, l.out, rows, l.out.partial);
}

fn span(
    o: Ops,
    m: *const model.Model,
    l: model.Linear,
    qkv: Tensor,
    z: Tensor,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    scratch: u64,
    row: usize,
    len: usize,
    conv_st: u64,
    nst: u64,
    state: u64,
    sub: usize,
) !void {
    const d = m.dims;
    const ch = d.convWidth();
    const vw = d.value_heads * d.value_dim;
    if (len == 0) {
        if (o.stream != hip.counting and conv_st != nst) try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
            @ptrFromInt(nst),
            @ptrFromInt(conv_st),
            (d.conv - 1) * ch * 4,
            o.stream,
        ));
        return;
    }
    try wy.prefill(o.l, .{
        .qkv = forward.at(qkv, row * ch).ptr,
        .cw = l.conv,
        .cst = conv_st,
        .nst = nst,
        .qw = m.qk.q,
        .kw_w = m.qk.k,
        .qk_eps = m.qk.eps,
        .a_in = forward.at(a, row * d.value_heads).ptr,
        .b_in = forward.at(b, row * d.value_heads).ptr,
        .a_log = l.a_log,
        .dt_bias = l.dt_bias,
        .z = forward.at(z, row * vw).ptr,
        .norm_w = l.norm,
        .norm_eps = d.eps,
        .state = state,
        .out = forward.at(out, row * vw).ptr,
        .suh = 0,
        .length = len,
        .key_heads = d.key_heads,
        .value_heads = d.value_heads,
        .kind = @backingInt(m.act),
        .sigmoid_gate = d.gate == .sigmoid,
        .scratch = scratch,
        .sub_len = sub,
    }, o.stream);
}
