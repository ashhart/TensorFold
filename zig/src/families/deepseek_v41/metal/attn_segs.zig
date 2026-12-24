//! attn.zig's slot-bound stages for rows of several slots, one dispatch a stage over the layer's slot table.
const std = @import("std");
const mtl = @import("metal");
const ctx_ = @import("ctx.zig");
const weights = @import("weights.zig");
const scratch = @import("scratch.zig");
const pipelines = @import("pipelines.zig");
const segs = @import("segs.zig");
const kv_ = @import("kv.zig");

const Ctx = ctx_.Ctx;
const Ref = ctx_.Ref;
const Meta = scratch.Meta;
const cp = pipelines.compress;
const f = pipelines.fused;
const attn = pipelines.attn;
const cv = ctx_.cv;

/// Fused q_norm+actq and window key (kv_norm, RoPE, act_quant, mirror scatter) over the slot table at once.
pub fn normqKv(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, tab: Ref) void {
    const s = x.s;
    const df = pipelines.decode_fused;
    const nk: df.NormKv = .{
        .qa = s.qa,
        .qw = w.q_norm,
        .qr = s.qr,
        .qrq = s.qrq,
        .kv = s.kv,
        .kvw = w.kv_norm,
        .kvn = s.kvn,
        .kvr = s.kvr,
        .kvq = s.kvq,
        .win = s.kv,
        .pos = x.meta(Meta.pos),
        .table = x.table(w.layer),
        .dest = x.metaRow(Meta.wdest, 2),
        .reps = 2,
    };
    df.normqKvSegs(&x.p.decode_fused.?, e, nk, tab, segs.rowSlots(x), x.rows, x.c.q_lora, x.c.head_dim, x.c.eps);
}

pub fn kv(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, tab: Ref) !void {
    const s = x.s;
    const k: f.Kv = .{
        .kv = cv(f.Ref, s.kv),
        .w = cv(f.Ref, w.kv_norm),
        .kvn = cv(f.Ref, s.kvn),
        .kvr = cv(f.Ref, s.kvr),
        .kvq = cv(f.Ref, s.kvq),
        .ring = cv(f.Ref, s.kv),
        .pos = cv(f.Ref, x.meta(Meta.pos)),
        .table = cv(f.Ref, x.table(w.layer)),
        .dest = cv(f.Ref, x.metaRow(Meta.wdest, 2)),
        .reps = 2,
    };
    try f.kvSegs(&x.p.fused, e, k, cv(f.Ref, tab), cv(f.Ref, segs.rowSlots(x)), x.rows, x.c.head_dim, x.c.eps);
}

/// The ratio-2 pool of each slot's rows over its carry into the latent, and the inputs kept to undo a draft row.
pub fn pool(x: *const Ctx, e: mtl.ComputeEncoder, tab: Ref) void {
    const s = x.s;
    cp.pool2Segs(&x.p.compress, e, s.cf, s.cg, x.meta(Meta.pos), s.lat, tab, @intCast(x.segs.len), pipelines.max_rows, x.c.head_dim);
}

/// The compressed latent's FP4 round trip into each slot's compressed rows at the ratio's publish rows.
pub fn roundTrip(x: *const Ctx, e: mtl.ComputeEncoder, ratio: u32, tab: Ref) void {
    cp.fp4rtSegs(&x.p.compress, e, x.s.latr, x.byRatio(Meta.dest, ratio), tab, segs.rowSlots(x), x.rows, x.c.head_dim);
}

/// The roped index keys stored into each slot's index keys at the ratio's publish rows; false if slots mix key formats.
pub fn pack(x: *const Ctx, e: mtl.ComputeEncoder, l: u32, ratio: u32, tab: Ref) bool {
    var kb: ?u32 = null;
    for (x.segs) |sg| {
        const rk = sg.slot.regions[l].key_bytes;
        if (kb == null) kb = rk else if (kb.? != rk) return false;
    }
    const d = x.c.index_dim;
    const dest = x.byRatio(Meta.dest, ratio);
    if ((kb orelse kv_.index_key_bytes) == kv_.index_key_bf16_bytes) {
        cp.copyBf16Segs(x.segs[0].slot.exactKeys() orelse return false, e, x.s.ikr, dest, tab, segs.rowSlots(x), x.rows, d);
    } else {
        const p: cp.Pack = .{ .blocks = d / 32, .in_stride = d, .code_row = 68, .scale_row = 68, .scale_off = d / 2, .dest = dest };
        cp.fp4packSegs(&x.p.compress, e, x.s.ikr, tab, segs.rowSlots(x), x.rows, p);
    }
    return true;
}

/// Sparse attention of every row over its slot's window and selected compressed rows.
pub fn attend(x: *const Ctx, e: mtl.ComputeEncoder, w: *const weights.Layer, ratio: u32, tab: Ref) !void {
    const c = x.c;
    const s = x.s;
    const b: attn.Bind = .{
        .q = cv(attn.Ref, s.qrope),
        .w = cv(attn.Ref, s.qrope),
        .c = cv(attn.Ref, s.qrope),
        .i = cv(attn.Ref, s.sel),
        .m = cv(attn.Ref, x.metaRow(if (ratio > 0) Meta.attn_comp else Meta.attn_swa, 8)),
        .sk = cv(attn.Ref, w.sink),
        .cs = cv(attn.Ref, x.table(w.layer)),
        .o = cv(attn.Ref, s.o),
    };
    var most: u32 = 0;
    var max_keys: u32 = 0;
    for (x.segs) |sg| {
        most = @max(most, sg.n);
        if (ratio > 0) {
            // The indexer sees only completed groups: scratch.writeRow's last visible count is floor(end / ratio).
            const keys = segs.keyCount(sg.p0, sg.n, ratio);
            const vis_ref = ctx_.plus(x.byRatio(Meta.vis, ratio), @as(usize, sg.r0 + sg.n - 1) * 4);
            std.debug.assert(s.i32s(vis_ref, 1)[0] == @as(i32, @intCast(keys)));
            max_keys = @max(max_keys, keys);
        }
    }
    const call: attn.Call = .{ .rows = x.rows, .heads = c.heads, .out = .bf16 };
    if (x.p.attn.decodeNax()) |np| {
        if (attn.nax.eligible(call.heads)) {
            try attn.nax.encodeDecodeSegs(np, e, attn.naxBind(b), cv(attn.nax.Ref, tab), cv(attn.nax.Ref, segs.rowSlots(x)), attn.naxCall(call), if (ratio == 0) 0 else max_keys);
            return;
        }
    }
    if (x.p.attn.sgmm_pipes) |*sp| {
        try attn.sgmm.encodeDecodeSegs(sp, e, attn.sgmmBind(b), cv(attn.sgmm.Ref, s.sgmm_parts), cv(attn.sgmm.Ref, tab), cv(attn.sgmm.Ref, segs.rowSlots(x)), attn.sgmmCall(call), if (ratio == 0) 0 else max_keys);
    } else if (ratio == 0) {
        try attn.encodeDecodeSegsSwa(&x.p.attn, e, b, cv(attn.Ref, tab), cv(attn.Ref, segs.rowSlots(x)), call, most <= attn.prefetch_rows);
    } else {
        try attn.encodeDecodeSegsComp(&x.p.attn, e, b, cv(attn.Ref, tab), cv(attn.Ref, segs.rowSlots(x)), call, most <= attn.prefetch_rows, max_keys);
    }
}
