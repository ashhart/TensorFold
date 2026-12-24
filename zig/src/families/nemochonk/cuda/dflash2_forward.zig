//! CUDA SM12.1 encoders for NemoChonk DFlash2 `absorbRows` and `encodeBlock` (100% bit-exact LBF11).
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("weights.zig");
const kernels = @import("kernels.zig");
const cfg = @import("dflash2_config.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");
const st = @import("dflash2_state.zig");

const Stream = cuda.Stream;
const Ref = kernels.Ref;

pub const RunCtx = struct {
    k: *const kernels.Kernels,
    target: *const weights.Model,
    config: *const cfg.Config,
    weights: *const dw.Weights,
    funcs: *const dk.Funcs,
    scratch: *const st.Scratch,
    use_shortlist: bool,
    shortlist_vocab: u32 = 65536,
    tree_mode: bool = true,
    max_tree_nodes: u32 = 15,
    root_branch: u32 = 8,
    deep_branch: u32 = 4,
    min_prob: f32 = 0.01,
};

pub fn absorbRows(ctx: RunCtx, s: Stream, l: *const st.Lane, taps: Ref, start: u64, rows: u32) !void {
    const c = ctx.config;
    const w = ctx.weights;
    const sc = ctx.scratch;
    const f = ctx.funcs;
    const kvw = c.kvWidth();
    try ctx.k.denseMat(s, taps, w.fc, sc.ref("fcx"), sc.ref("lbf11_tmp"), false, .{
        .K = c.tapWidth(),
        .N = c.hidden,
        .rows = rows,
        .x_stride = c.tapWidth(),
        .y_stride = c.hidden,
    });
    try dk.norm16(f, s, sc.ref("fcx"), w.hidden_norm, sc.ref("hctx"), .{
        .rows = rows,
        .width = c.hidden,
        .eps = c.eps,
        .add = 0,
    });
    const kv_layer_bytes = st.absorb_rows * 2 * @as(usize, kvw) * 2;
    for (0..c.layers) |i| {
        const L = &w.layers[i];
        const kv_dst = sc.ref("kv").at(i * kv_layer_bytes);
        try ctx.k.denseMat(s, sc.ref("hctx"), L.kv_fused, kv_dst, sc.ref("lbf11_tmp"), false, .{
            .K = c.hidden,
            .N = 2 * kvw,
            .rows = rows,
            .x_stride = c.hidden,
            .y_stride = 2 * kvw,
        });
        try dk.prep(f, s, kv_dst, L.q_norm, L.k_norm, sc.ref("q"), l.k[i], l.v[i], .{
            .rows = rows,
            .heads = 0,
            .kv_heads = c.kv_heads,
            .pos0 = @intCast(start),
            .stride = 2 * kvw,
            .q_off = 0,
            .k_off = 0,
            .v_off = kvw,
            .ring = c.ring(i),
            .rope = @intFromBool(c.rope[i]),
            .eps = c.eps,
            .theta = c.theta,
        });
    }
}

pub fn encodeBlock(ctx: RunCtx, s: Stream, l: *const st.Lane, pending: u32, anchor: u64, inv_t: f32) !void {
    const c = ctx.config;
    const w = ctx.weights;
    const sc = ctx.scratch;
    const f = ctx.funcs;
    const n = c.block;
    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const stride = qw + 2 * kvw;

    const h_ids = sc.h_ids.slice(u32)[0..n];
    h_ids[0] = pending;
    @memset(h_ids[1..n], c.mask);
    const h_seq = sc.h_seq.slice(u32)[0..1];
    h_seq[0] = pending;
    try sc.d.check(sc.d.api.cuMemcpyHtoDAsync_v2(sc.ids.ptr, h_ids.ptr, n * 4, s.handle), "cuMemcpyHtoDAsync");
    try sc.d.check(sc.d.api.cuMemcpyHtoDAsync_v2(sc.seq.ptr, h_seq.ptr, 4, s.handle), "cuMemcpyHtoDAsync");

    try dk.embed(f, s, sc.ref("ids"), ctx.target.head.tok_emb_lo, ctx.target.head.tok_emb_hi, ctx.target.head.vocab_half, sc.ref("resid"), n, h);

    const hi = anchor + n;
    try dk.norm(f, s, sc.ref("resid"), sc.ref("y"), w.layers[0].in_norm, sc.ref("x"), .{
        .rows = n,
        .width = h,
        .eps = c.eps,
        .add = 0,
    });

    for (0..c.layers) |i| {
        const L = &w.layers[i];
        try ctx.k.denseMat(s, sc.ref("x"), L.attn_conv.proj, sc.ref("dyn"), null, false, .{
            .K = h,
            .N = c.dyn(),
            .rows = n,
            .x_stride = h,
            .y_stride = c.dyn(),
        });
        try dk.conv(f, s, sc.ref("x"), sc.ref("dyn"), L.attn_conv.base, sc.ref("xc"), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 0,
            .taps = c.conv,
        });
        try ctx.k.denseMat(s, sc.ref("xc"), L.qkv_fused, sc.ref("qkv"), null, false, .{
            .K = h,
            .N = stride,
            .rows = n,
            .x_stride = h,
            .y_stride = stride,
        });
        try dk.prep(f, s, sc.ref("qkv"), L.q_norm, L.k_norm, sc.ref("q"), l.k[i], l.v[i], .{
            .rows = n,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .pos0 = @intCast(anchor),
            .stride = stride,
            .q_off = 0,
            .k_off = qw,
            .v_off = qw + kvw,
            .ring = c.ring(i),
            .rope = @intFromBool(c.rope[i]),
            .eps = c.eps,
            .theta = c.theta,
        });

        const span = c.span(i);
        const lo = @max((anchor + 1) -| span, l.from);
        const first = lo / st.key_block;
        const blocks = (hi - 1) / st.key_block - first + 1;
        const va = dk.VecArgs{
            .rows = n,
            .pos0 = @intCast(anchor),
            .heads = c.heads,
            .groups = c.kv_heads,
            .blocks = @intCast(blocks),
            .chunk = st.key_block,
            .first = @intCast(first),
            .scale = 1.0 / @sqrt(@as(f32, cfg.head_dim)),
            .hi = @intCast(hi),
            .window = span,
            .ring = c.ring(i),
            .floor = @intCast(l.from),
        };
        try dk.attend(f, s, sc.ref("q"), l.k[i], l.v[i], sc.ref("pm"), sc.ref("pl"), sc.ref("po"), va);
        try dk.attendMerge(f, s, sc.ref("pm"), sc.ref("pl"), sc.ref("po"), sc.ref("attn"), va);
        try ctx.k.denseMat(s, sc.ref("attn"), L.o_proj, sc.ref("y"), null, false, .{
            .K = qw,
            .N = h,
            .rows = n,
            .x_stride = qw,
            .y_stride = h,
        });
        try dk.convAddNorm(f, s, sc.ref("resid"), sc.ref("y"), sc.ref("dyn"), L.attn_conv.base, L.post_norm, sc.ref("x"), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 1,
            .taps = c.conv,
            .eps = c.eps,
        });
        try ctx.k.denseMat(s, sc.ref("x"), L.mlp_conv.proj, sc.ref("dyn"), null, false, .{
            .K = h,
            .N = c.dyn(),
            .rows = n,
            .x_stride = h,
            .y_stride = c.dyn(),
        });
        try dk.conv(f, s, sc.ref("x"), sc.ref("dyn"), L.mlp_conv.base, sc.ref("xc"), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 0,
            .taps = c.conv,
        });
        try ctx.k.denseMat(s, sc.ref("xc"), L.gate_up_fused, sc.ref("gu"), null, false, .{
            .K = h,
            .N = 2 * c.ffn,
            .rows = n,
            .x_stride = h,
            .y_stride = 2 * c.ffn,
        });
        try dk.silu(f, s, sc.ref("gu"), sc.ref("act"), n, c.ffn);
        try ctx.k.denseMat(s, sc.ref("act"), L.down_proj, sc.ref("y"), null, false, .{
            .K = c.ffn,
            .N = h,
            .rows = n,
            .x_stride = c.ffn,
            .y_stride = h,
        });
        const next_nw = if (i + 1 < c.layers) w.layers[i + 1].in_norm else w.norm;
        try dk.convAddNorm(f, s, sc.ref("resid"), sc.ref("y"), sc.ref("dyn"), L.mlp_conv.base, next_nw, sc.ref("x"), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 1,
            .taps = c.conv,
            .eps = c.eps,
        });
    }

    const slots = n - 1;
    const x_draft = sc.ref("x").at(@as(usize, h) * 2);
    const use_short = ctx.use_shortlist and ctx.target.head.draft_lm_head != null;
    const head_v: u32 = if (use_short) @min(ctx.shortlist_vocab, ctx.target.head.draft_lm_head.?.rows()) else c.vocab;
    const has_lut = use_short and ctx.target.head.draft_lut != null;
    const lut_ref: Ref = if (has_lut) ctx.target.head.draft_lut.? else sc.ref("ids");

    if (use_short) {
        const dh = ctx.target.head.draft_lm_head.?.sliceRows(0, head_v);
        try ctx.k.denseMat(s, x_draft, dh, sc.ref("logits"), null, false, .{
            .K = h,
            .N = head_v,
            .rows = slots,
            .x_stride = h,
            .y_stride = head_v,
        });
    } else {
        const lo_n = ctx.target.head.lm_head_lo.rows();
        const hi_n = ctx.target.head.lm_head_hi.rows();
        try ctx.k.denseMat(s, x_draft, ctx.target.head.lm_head_lo, sc.ref("logits"), null, false, .{
            .K = h,
            .N = lo_n,
            .rows = slots,
            .x_stride = h,
            .y_stride = head_v,
        });
        if (hi_n > 0) {
            try ctx.k.denseMat(s, x_draft, ctx.target.head.lm_head_hi, sc.ref("logits").at(@as(usize, lo_n) * 2), null, false, .{
                .K = h,
                .N = hi_n,
                .rows = slots,
                .x_stride = h,
                .y_stride = head_v,
            });
        }
    }
    try ctx.k.denseMat(s, x_draft, w.hproj, sc.ref("hid"), null, false, .{
        .K = h,
        .N = c.rank,
        .rows = slots,
        .x_stride = h,
        .y_stride = c.rank,
    });

    const ta = dk.TopkArgs{
        .rows = slots,
        .vocab = head_v,
        .k = c.top,
        .stride = head_v,
        .chunks = (head_v + 2047) / 2048,
        .has_lut = @intFromBool(has_lut),
    };
    try dk.topk32Part(f, s, sc.ref("logits"), sc.ref("pval"), sc.ref("pid"), lut_ref, ta);
    try dk.topk32Join(f, s, sc.ref("pval"), sc.ref("pid"), sc.ref("tval"), sc.ref("tid"), ta);
    if (ctx.tree_mode) {
        try dk.treeWalk(f, s, sc.ref("tval"), sc.ref("tid"), sc.ref("hid"), w.pred_cb, w.succ_cb, sc.ref("seq"), sc.ref("probs"), sc.ref("tree_parents"), .{
            .slots = slots,
            .rank = c.rank,
            .top = c.top,
            .vocab = c.vocab,
            .max_nodes = @min(ctx.max_tree_nodes, slots),
            .root_branch = ctx.root_branch,
            .deep_branch = ctx.deep_branch,
            .softcap = c.softcap,
            .inv_t = inv_t,
            .min_prob = ctx.min_prob,
        });
    } else {
        try dk.walk(f, s, sc.ref("tval"), sc.ref("tid"), sc.ref("hid"), w.pred_cb, w.succ_cb, sc.ref("seq"), sc.ref("probs"), .{
            .slots = slots,
            .rank = c.rank,
            .top = c.top,
            .vocab = c.vocab,
            .softcap = c.softcap,
            .inv_t = inv_t,
        });
    }
}
