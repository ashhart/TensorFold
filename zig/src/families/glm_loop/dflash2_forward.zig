//! GLM-5.4 DFlash2 GPU scratch, per-stream KV rings, forward/absorb passes, and coupled sampling walk.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const wt = @import("weights.zig");
const kn = @import("kernels.zig");
const cfg = @import("dflash2_config.zig");
const dw = @import("dflash2_weights.zig");
const dk = @import("dflash2_kernels.zig");

const Ref = wt.Ref;

pub const absorb_rows: usize = 512;

pub const AbsorbOp = struct {
    taps: Ref,
    start: u64,
    rows: u32,
};

pub const Scratch = struct {
    ids: mtl.Buffer, // [block] u32
    x: mtl.Buffer, // [block, H] bf16
    xn: mtl.Buffer, // [block, H] bf16
    xc: mtl.Buffer, // [block, H] bf16
    dyn: mtl.Buffer, // [block, dyn] bf16
    q: mtl.Buffer, // [block, q_w] bf16
    k_tmp: mtl.Buffer, // [block, kv_w] bf16
    v_tmp: mtl.Buffer, // [block, kv_w] bf16
    pm: mtl.Buffer, // [heads, block, max_key_blocks] f32
    pl: mtl.Buffer, // [heads, block, max_key_blocks] f32
    po: mtl.Buffer, // [heads, block, max_key_blocks, head_dim] f32
    attn_out: mtl.Buffer, // [block, q_w] bf16
    o_out: mtl.Buffer, // [block, H] bf16
    mlp_g: mtl.Buffer, // [block, inter] bf16
    mlp_u: mtl.Buffer, // [block, inter] bf16
    mlp_act: mtl.Buffer, // [block, inter] bf16
    logits: mtl.Buffer, // [block - 1, vocab] f32
    pval: mtl.Buffer, // [block - 1, chunks, topk] f32
    pid: mtl.Buffer, // [block - 1, chunks, topk] u32
    hid: mtl.Buffer, // [block - 1, rank] bf16
    tval: mtl.Buffer, // [block - 1, topk] f32
    tid: mtl.Buffer, // [block - 1, topk] u32
    seq: mtl.Buffer, // [block] u32
    probs: mtl.Buffer, // [block - 1] f32
    fcx: mtl.Buffer, // [absorb_rows, H] bf16
    hctx: mtl.Buffer, // [absorb_rows, H] bf16
    abs_k: mtl.Buffer, // [absorb_rows, kv_w] bf16
    abs_v: mtl.Buffer, // [absorb_rows, kv_w] bf16
    tap_gather: mtl.Buffer, // [block, tapWidth] bf16

    pub fn sizes(c: *const cfg.Config, max_ctx: u32) [29]usize {
        const n: usize = c.block;
        const d: usize = n - 1;
        const h: usize = c.hidden;
        const qw: usize = c.qWidth();
        const kvw: usize = c.kvWidth();
        const parts: usize = @as(usize, c.heads) * n * c.maxKeyBlocks(max_ctx);
        const chunks: usize = (@as(usize, c.vocab) + 2047) / 2048;
        const a: usize = absorb_rows;
        return .{
            n * 4,
            n * h * 2,
            n * h * 2,
            n * h * 2,
            n * c.dynWidth() * 2,
            n * qw * 2,
            n * kvw * 2,
            n * kvw * 2,
            parts * 4,
            parts * 4,
            parts * c.head_dim * 4,
            n * qw * 2,
            n * h * 2,
            n * c.intermediate * 2,
            n * c.intermediate * 2,
            n * c.intermediate * 2,
            d * @as(usize, c.vocab) * 4,
            d * chunks * c.topk * 4,
            d * chunks * c.topk * 4,
            d * c.rank * 2,
            d * c.topk * 4,
            d * c.topk * 4,
            n * 4,
            d * 4,
            a * h * 2,
            a * h * 2,
            a * kvw * 2,
            a * kvw * 2,
            n * @as(usize, c.tapWidth()) * 2,
        };
    }

    pub fn totalBytes(c: *const cfg.Config, max_ctx: u32) u64 {
        var tot: u64 = 0;
        for (sizes(c, max_ctx)) |sz| tot += sz;
        return tot;
    }

    pub fn init(device: mtl.Device, c: *const cfg.Config, max_ctx: u32) !Scratch {
        @setEvalBranchQuota(4000);
        const szs = sizes(c, max_ctx);
        const opts = mtl.ResourceOptions.shared;
        var out: Scratch = undefined;
        var made: usize = 0;
        errdefer inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            if (made > i) @field(out, name).deinit();
        };
        inline for (@typeInfo(Scratch).@"struct".field_names, 0..) |name, i| {
            @field(out, name) = try device.buffer(@max(szs[i], 256), opts);
            made += 1;
        }
        return out;
    }

    pub fn buffers(s: *const Scratch, out: *std.ArrayList(mtl.Buffer), a: std.mem.Allocator) !void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| {
            try out.append(a, @field(s, name));
        }
    }

    pub fn deinit(s: *Scratch) void {
        inline for (@typeInfo(Scratch).@"struct".field_names) |name| {
            @field(s, name).deinit();
        }
    }
};

pub const Lane = struct {
    k: [cfg.max_layers]mtl.Buffer = undefined,
    v: [cfg.max_layers]mtl.Buffer = undefined,
    layers: u32 = 0,
    made: bool = false,
    from: u64 = 0,
    end: u64 = 0,
    held: [cfg.max_block]u32 = @splat(0),
    held_len: u32 = 0,
    probs: [cfg.max_block]f32 = @splat(0),
    probs_valid: bool = false,

    pub fn streamBytes(c: *const cfg.Config, max_ctx: u32) u64 {
        var total: u64 = 0;
        const row_bytes: u64 = @as(u64, c.kvWidth()) * 2;
        for (0..c.layers) |i| total += @as(u64, c.ring(i, max_ctx)) * row_bytes * 2;
        return total;
    }

    pub fn makeRings(l: *Lane, device: mtl.Device, c: *const cfg.Config, max_ctx: u32) !void {
        if (l.made) return;
        const opts = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
        const row_bytes: usize = @as(usize, c.kvWidth()) * 2;
        var made: usize = 0;
        errdefer for (0..made) |i| {
            l.k[i].deinit();
            l.v[i].deinit();
        };
        for (0..c.layers) |i| {
            const bytes = @max(@as(usize, c.ring(i, max_ctx)) * row_bytes, 256);
            l.k[i] = try device.buffer(bytes, opts);
            l.v[i] = device.buffer(bytes, opts) catch |err| {
                l.k[i].deinit();
                return err;
            };
            made += 1;
        }
        l.layers = c.layers;
        l.made = true;
    }

    pub fn clear(l: *Lane) void {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
        l.probs_valid = false;
    }

    pub fn deinit(l: *Lane) void {
        if (l.made) {
            for (0..l.layers) |i| {
                l.k[i].deinit();
                l.v[i].deinit();
            }
            l.made = false;
        }
    }
};

pub const RunCtx = struct {
    k: *const kn.Kernels,
    embed: Ref,
    lm_head: Ref,
    config: *const cfg.Config,
    weights: *const dw.Weights,
    inv_freq: mtl.Buffer,
    pipes: *const dk.Pipelines,
    scratch: *const Scratch,
    max_ctx: u32,
    allow_nax: bool = true,
};

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

/// Absorb target boundary taps (<= absorb_rows) into all draft layer KV rings.
pub fn absorbRows(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const Lane, taps: Ref, start: u64, rows: u32) !void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    if (rows == 0 or rows > absorb_rows) return error.InvalidDispatchDims;

    try ctx.pipes.encodeLinear(ctx.k, e, taps, w.fc, at(s.fcx, 0), rows, c.tapWidth(), c.hidden, ctx.allow_nax);
    e.barrier();
    try ctx.pipes.encodeRms(e, at(s.fcx, 0), w.hidden_norm, at(s.hctx, 0), rows, c.hidden, c.eps);
    e.barrier();

    const kvw = c.kvWidth();
    for (0..c.layers) |i| {
        const L = &w.layers[i];
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.hctx, 0), L.k_proj, at(s.abs_k, 0), rows, c.hidden, kvw, ctx.allow_nax);
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.hctx, 0), L.v_proj, at(s.abs_v, 0), rows, c.hidden, kvw, ctx.allow_nax);
        e.barrier();
        try ctx.pipes.encodeQkRopeKv(e, at(s.q, 0), at(s.abs_k, 0), at(s.abs_v, 0), L.q_norm, L.k_norm, ctx.inv_freq, l.k[i], l.v[i], .{
            .rows = rows,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .pos0 = @intCast(start),
            .ring = c.ring(i, ctx.max_ctx),
            .mode = 0,
            .eps = c.eps,
        });
        e.barrier();
    }
}

/// Encode one parallel DFlash2 block pass (anchor at anchor_pos, block-1 mask slots) -> seq & probs.
pub fn encodeBlock(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const Lane, anchor_tok: u32, anchor_pos: u64, inv_t: f32) !void {
    const c = ctx.config;
    const w = ctx.weights;
    const s = ctx.scratch;
    const n = c.block;
    const h = c.hidden;
    const qw = c.qWidth();
    const kvw = c.kvWidth();
    const inter = c.intermediate;
    const dyn = c.dynWidth();

    const ids = s.ids.slice(u32, n);
    ids[0] = anchor_tok;
    @memset(ids[1..n], c.mask);

    try ctx.k.encodeEmbed(e, s.ids, ctx.embed, s.x, n, h, c.vocab);
    e.barrier();

    const hi = anchor_pos + n;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

    for (0..c.layers) |i| {
        const L = &w.layers[i];
        const ring_sz = c.ring(i, ctx.max_ctx);

        // Attention sub-block wrapped by local dynamic conv.
        try ctx.pipes.encodeRms(e, at(s.x, 0), L.in_norm, at(s.xn, 0), n, h, c.eps);
        e.barrier();
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xn, 0), L.attn_conv.proj, at(s.dyn, 0), n, h, dyn, ctx.allow_nax);
        e.barrier();
        try ctx.pipes.encodeConv(e, at(s.xn, 0), at(s.dyn, 0), L.attn_conv.base, at(s.xc, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 0,
            .taps = c.conv,
            .add_res = 0,
        });
        e.barrier();

        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xc, 0), L.q_proj, at(s.q, 0), n, h, qw, ctx.allow_nax);
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xc, 0), L.k_proj, at(s.k_tmp, 0), n, h, kvw, ctx.allow_nax);
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xc, 0), L.v_proj, at(s.v_tmp, 0), n, h, kvw, ctx.allow_nax);
        e.barrier();

        try ctx.pipes.encodeQkRopeKv(e, at(s.q, 0), at(s.k_tmp, 0), at(s.v_tmp, 0), L.q_norm, L.k_norm, ctx.inv_freq, l.k[i], l.v[i], .{
            .rows = n,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .pos0 = @intCast(anchor_pos),
            .ring = ring_sz,
            .mode = 1,
            .eps = c.eps,
        });
        e.barrier();

        const span = c.span(i, ctx.max_ctx);
        const ring_floor = hi -| ring_sz;
        const floor = @max(l.from, ring_floor);
        const lo = @max((anchor_pos + 1) -| span, floor);
        const first = lo / cfg.key_block;
        const blocks = (hi - 1) / cfg.key_block - first + 1;
        try ctx.pipes.encodeAttn(e, at(s.q, 0), l.k[i], l.v[i], s.pm, s.pl, s.po, at(s.attn_out, 0), .{
            .rows = n,
            .heads = c.heads,
            .kv_heads = c.kv_heads,
            .head_dim = c.head_dim,
            .pos0 = @intCast(anchor_pos),
            .hi = @intCast(hi),
            .window = span,
            .ring = ring_sz,
            .floor = @intCast(floor),
            .blocks = @intCast(blocks),
            .chunk = cfg.key_block,
            .first = @intCast(first),
            .scale = attn_scale,
        });
        e.barrier();

        try ctx.pipes.encodeLinear(ctx.k, e, at(s.attn_out, 0), L.o_proj, at(s.o_out, 0), n, qw, h, ctx.allow_nax);
        e.barrier();
        try ctx.pipes.encodeConv(e, at(s.o_out, 0), at(s.dyn, 0), L.attn_conv.base, at(s.x, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 1,
            .taps = c.conv,
            .add_res = 1,
        });
        e.barrier();

        // MLP sub-block wrapped by local dynamic conv.
        try ctx.pipes.encodeRms(e, at(s.x, 0), L.post_norm, at(s.xn, 0), n, h, c.eps);
        e.barrier();
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xn, 0), L.mlp_conv.proj, at(s.dyn, 0), n, h, dyn, ctx.allow_nax);
        e.barrier();
        try ctx.pipes.encodeConv(e, at(s.xn, 0), at(s.dyn, 0), L.mlp_conv.base, at(s.xc, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 0,
            .taps = c.conv,
            .add_res = 0,
        });
        e.barrier();

        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xc, 0), L.gate_proj, at(s.mlp_g, 0), n, h, inter, ctx.allow_nax);
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.xc, 0), L.up_proj, at(s.mlp_u, 0), n, h, inter, ctx.allow_nax);
        e.barrier();
        try ctx.k.encodeSiluMul(e, s.mlp_g, s.mlp_u, s.mlp_act, n, inter);
        e.barrier();
        try ctx.pipes.encodeLinear(ctx.k, e, at(s.mlp_act, 0), L.down_proj, at(s.o_out, 0), n, inter, h, ctx.allow_nax);
        e.barrier();
        try ctx.pipes.encodeConv(e, at(s.o_out, 0), at(s.dyn, 0), L.mlp_conv.base, at(s.x, 0), .{
            .rows = n,
            .width = h,
            .block = n,
            .groups = c.convGroups(),
            .side = 1,
            .taps = c.conv,
            .add_res = 1,
        });
        e.barrier();
    }

    // Final norm on mask rows 1..block-1 -> s.xn[0..slots].
    const slots = n - 1;
    try ctx.pipes.encodeRms(e, at(s.x, @as(usize, h) * 2), w.norm, at(s.xn, 0), slots, h, c.eps);
    e.barrier();

    // Target lm_head + selector hidden_projection.
    try ctx.pipes.encodeLinearF32(e, at(s.xn, 0), ctx.lm_head, at(s.logits, 0), slots, h, c.vocab, ctx.allow_nax);
    try ctx.pipes.encodeLinear(ctx.k, e, at(s.xn, 0), w.hproj, at(s.hid, 0), slots, h, c.rank, ctx.allow_nax);
    e.barrier();

    const chunks: u32 = (c.vocab + 2047) / 2048;
    try ctx.pipes.encodeTopk(e, s.logits, s.pval, s.pid, s.tval, s.tid, .{
        .rows = slots,
        .vocab = c.vocab,
        .k = c.topk,
        .stride = c.vocab,
        .chunks = chunks,
    });
    e.barrier();

    try ctx.pipes.encodeWalk(e, s.tval, s.tid, s.hid, w.pred_cb, w.succ_cb, s.seq, s.probs, .{
        .slots = slots,
        .rank = c.rank,
        .top = c.topk,
        .vocab = c.vocab,
        .anchor_tok = anchor_tok,
        .inv_t = inv_t,
    });
}

/// Fused single-command-buffer absorb + draft block.
pub fn encodeRound(ctx: RunCtx, e: mtl.ComputeEncoder, l: *const Lane, op: AbsorbOp, anchor_tok: u32, anchor_pos: u64, inv_t: f32) !void {
    try absorbRows(ctx, e, l, op.taps, op.start, op.rows);
    try encodeBlock(ctx, e, l, anchor_tok, anchor_pos, inv_t);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7f800000) == 0x7f800000) return x;
    return @bitCast((u +% (0x7fff + ((u >> 16) & 1))) & 0xffff0000);
}

/// Coupled Gumbel-max CandidateSelector walk for temperature > 0 (matches lanes.gpu_full.raceUniform).
pub fn sampleCoupledWalk(
    c: *const cfg.Config,
    w: *const dw.Weights,
    s: *const Scratch,
    anchor_tok: u32,
    first_pos: u64,
    depth: usize,
    sampling: lanes.Sampling,
    out_toks: []u32,
    out_probs: []f32,
) !void {
    const slots = c.block - 1;
    const rank: usize = c.rank;
    const top: usize = c.topk;
    const tval = s.tval.slice(f32, @as(usize, slots) * top);
    const tid = s.tid.slice(u32, @as(usize, slots) * top);
    const hid = s.hid.slice(u16, @as(usize, slots) * rank);
    const pred_base = w.pred_cb.buf.contents() + w.pred_cb.off;
    const succ_base = w.succ_cb.buf.contents() + w.succ_cb.off;
    const inv_t: f64 = 1.0 / @max(@as(f64, sampling.temperature), 1e-6);

    var ah: [cfg.max_rank]f32 = undefined;
    var raw_scores: [cfg.max_top_k]f64 = undefined;
    var prev: u32 = anchor_tok;
    for (0..depth) |e| {
        if (prev >= c.vocab) return error.DraftNonfinite;
        const a_row: [*]align(1) const u16 = @ptrCast(pred_base + @as(usize, prev) * rank * 2);
        for (0..rank) |r| ah[r] = bf16Round(bf16ToF32(a_row[r]) * bf16ToF32(hid[e * rank + r]));
        var best_g: f64 = -std.math.inf(f64);
        var best_c: usize = top;
        var max_raw: f64 = -std.math.inf(f64);
        for (0..top) |ci| {
            const cand = tid[e * top + ci];
            if (cand >= c.vocab) {
                raw_scores[ci] = -std.math.inf(f64);
                continue;
            }
            const b_row: [*]align(1) const u16 = @ptrCast(succ_base + @as(usize, cand) * rank * 2);
            var pair: f32 = 0;
            for (0..rank) |r| pair += ah[r] * bf16ToF32(b_row[r]);
            const sc: f64 = @as(f64, tval[e * top + ci]) + @as(f64, pair);
            if (!std.math.isFinite(sc)) {
                raw_scores[ci] = -std.math.inf(f64);
                continue;
            }
            raw_scores[ci] = sc * inv_t;
            if (raw_scores[ci] > max_raw) max_raw = raw_scores[ci];
            const u: f64 = @as(f64, lanes.gpu_full.raceUniform(sampling.seed, @intCast(first_pos + e), cand));
            const gumbel = raw_scores[ci] - @log(-@log(u));
            if (gumbel > best_g) {
                best_g = gumbel;
                best_c = ci;
            }
        }
        if (best_c >= top or !std.math.isFinite(max_raw)) return error.DraftNonfinite;
        var denom: f64 = 0;
        for (raw_scores[0..top]) |rs| if (std.math.isFinite(rs)) {
            denom += @exp(rs - max_raw);
        };
        const chosen = tid[e * top + best_c];
        out_toks[e] = chosen;
        out_probs[e] = if (denom > 0) @floatCast(@min(1.0, @max(0.0, @exp(raw_scores[best_c] - max_raw) / denom))) else 0;
        prev = chosen;
    }
}
