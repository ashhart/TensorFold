//! Metal pipeline loader and bounds-checked dispatch helpers for GLM-5.4 (glm_loop).
const std = @import("std");
const mtl = @import("metal");
const wt = @import("weights.zig");
const ec = @import("expert_cache.zig");

pub const EmbedArgs = extern struct { rows: u32, hidden: u32, vocab: u32, pad0: u32 = 0 };
pub const NormArgs = extern struct { rows: u32, D: u32, x_stride: u32, y_stride: u32, eps: f32, has_residual: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const RegionArgs = extern struct { rows: u32, D: u32, has_residual: u32, has_prev: u32, has_gate: u32, eps: f32, pad0: u32 = 0, pad1: u32 = 0 };
pub const SiluArgs = extern struct { rows: u32, inter: u32, gate_stride: u32, up_stride: u32, out_stride: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const RouteArgs = extern struct { rows: u32, experts: u32, topk: u32, pad0: u32 = 0, routed_scale: f32, pad1: u32 = 0, pad2: u32 = 0, pad3: u32 = 0 };
pub const CombineArgs = extern struct { rows: u32, hidden: u32, topk: u32, has_shared: u32 };
pub const ArgmaxArgs = extern struct { vocab: u32, rows: u32, stride: u32, chunks: u32 = 1 };
pub const LinearArgs = extern struct { rows: u32, K: u32, N: u32, x_stride: u32, y_stride: u32, scale_cols: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const MoeArgs = extern struct {
    num_jobs: u32,
    hidden: u32,
    inter: u32,
    topk: u32,
};
pub const RowMeta = extern struct { slot: u32, seq_pos: u32, pos_t: u32, pos_h: u32, pos_w: u32, pad0: u32 = 0, pad1: u32 = 0, pad2: u32 = 0 };
pub const IndexArgs = extern struct {
    rows: u32,
    ih: u32,
    id: u32,
    rope: u32,
    topk: u32,
    max_ctx: u32,
    score_stride: u32,
    pad0: u32 = 0,
    eps: f32,
    key_scale: f32,
    head_scale: f32,
    pad1: u32 = 0,
};
pub const MlaArgs = extern struct {
    rows: u32,
    heads: u32,
    nope: u32,
    rope: u32,
    v_dim: u32,
    kv_lora: u32,
    kv_width: u32,
    kvb_scale_cols: u32,
    max_ctx: u32,
    swa_window: u32,
    topk: u32,
    is_dual: u32,
    is_swa_store: u32,
    eps: f32,
    scale: f32,
    swa_cap: u32,
};
pub const VisLinearArgs = extern struct { rows: u32, K: u32, N: u32, has_bias: u32 };
pub const VisNormArgs = extern struct { rows: u32, D: u32, eps: f32, apply_gelu: u32 };
pub const VisAttnArgs = extern struct { patches: u32, heads: u32, head_dim: u32, scale: f32 };
pub const VisQkvArgs = extern struct { patches: u32, heads: u32, head_dim: u32, eps: f32 };

fn ceilDiv(a: u32, b: u32) usize {
    return @intCast((@as(u64, a) + b - 1) / b);
}

fn checkBuf(buf: mtl.Buffer, off: usize, need: usize) !void {
    const end = std.math.add(usize, off, need) catch return error.BufferBoundsOverflow;
    if (end > buf.length()) return error.BufferOutOfBounds;
}

pub const Kernels = struct {
    embed: mtl.Pipeline,
    add_rms: mtl.Pipeline,
    rms: mtl.Pipeline,
    enter_region: mtl.Pipeline,
    silu_mul: mtl.Pipeline,
    add_inplace: mtl.Pipeline,
    moe_route: mtl.Pipeline,
    moe_pack_pinned: mtl.Pipeline,
    moe_combine: mtl.Pipeline,
    grammar_mask: mtl.Pipeline,
    argmax: mtl.Pipeline,
    lin_mxfp8: mtl.Pipeline,
    lin_bf16: mtl.Pipeline,
    lin_bf16_f32: mtl.Pipeline,
    moe_mxfp8_gu: mtl.Pipeline,
    moe_mxfp8_dn: mtl.Pipeline,
    moe_bf16_gu: mtl.Pipeline,
    moe_bf16_dn: mtl.Pipeline,
    index_key: mtl.Pipeline,
    index_q_prep: mtl.Pipeline,
    index_scores: mtl.Pipeline,
    index_topk: mtl.Pipeline,
    mla_kv_store: mtl.Pipeline,
    mla_q_abs_mx: mtl.Pipeline,
    mla_q_abs_bf: mtl.Pipeline,
    mla_attend: mtl.Pipeline,
    mla_merge: mtl.Pipeline,
    mla_v_up_mx: mtl.Pipeline,
    mla_v_up_bf: mtl.Pipeline,
    vis_linear: mtl.Pipeline,
    vis_ln: mtl.Pipeline,
    vis_qkv: mtl.Pipeline,
    vis_attn: mtl.Pipeline,
    vis_reorder: mtl.Pipeline,
    df2_tap: mtl.Pipeline,
    use_nax: bool = false,
    nax_lin_mx: ?mtl.Pipeline = null,
    nax_lin_bf: ?mtl.Pipeline = null,
    nax_lin_bf_f32: ?mtl.Pipeline = null,
    nax_moe_mx_gu: ?mtl.Pipeline = null,
    nax_moe_mx_dn: ?mtl.Pipeline = null,
    nax_mla_q_abs_mx: ?mtl.Pipeline = null,
    nax_mla_v_up_mx: ?mtl.Pipeline = null,

    const table = .{
        .{ "embed", "gl_embed_bf16" },
        .{ "add_rms", "gl_add_rms_norm_bf16" },
        .{ "rms", "gl_rms_norm_bf16" },
        .{ "enter_region", "gl_enter_region_bf16" },
        .{ "silu_mul", "gl_silu_mul_bf16" },
        .{ "add_inplace", "gl_add_inplace_bf16" },
        .{ "moe_route", "gl_moe_route_f32" },
        .{ "moe_pack_pinned", "gl_moe_pack_pinned" },
        .{ "moe_combine", "gl_moe_combine_bf16" },
        .{ "grammar_mask", "gl_grammar_mask_f32" },
        .{ "argmax", "gl_argmax_f32" },
        .{ "lin_mxfp8", "gl_linear_mxfp8_bf16" },
        .{ "lin_bf16", "gl_linear_bf16_bf16" },
        .{ "lin_bf16_f32", "gl_linear_bf16_f32" },
        .{ "moe_mxfp8_gu", "gl_moe_mxfp8_gu_silu" },
        .{ "moe_mxfp8_dn", "gl_moe_mxfp8_down" },
        .{ "moe_bf16_gu", "gl_moe_bf16_gu_silu" },
        .{ "moe_bf16_dn", "gl_moe_bf16_down" },
        .{ "index_key", "gl_index_key" },
        .{ "index_q_prep", "gl_index_q_prep" },
        .{ "index_scores", "gl_index_scores" },
        .{ "index_topk", "gl_index_topk" },
        .{ "mla_kv_store", "gl_mla_kv_store" },
        .{ "mla_q_abs_mx", "gl_mla_q_absorb_mxfp8" },
        .{ "mla_q_abs_bf", "gl_mla_q_absorb_bf16" },
        .{ "mla_attend", "gl_mla_attend" },
        .{ "mla_merge", "gl_mla_merge" },
        .{ "mla_v_up_mx", "gl_mla_v_up_mxfp8" },
        .{ "mla_v_up_bf", "gl_mla_v_up_bf16" },
        .{ "vis_linear", "glv_linear_bf16" },
        .{ "vis_ln", "glv_layer_norm_bf16" },
        .{ "vis_qkv", "glv_qkv_norm_rope" },
        .{ "vis_attn", "glv_attn_bf16" },
        .{ "vis_reorder", "glv_merge_reorder_bf16" },
        .{ "df2_tap", "gl_df2_tap" },
    };

    pub fn init(device: mtl.Device, lib: mtl.Library) !Kernels {
        @setEvalBranchQuota(10000);
        var k: Kernels = undefined;
        var loaded: usize = 0;
        errdefer inline for (table, 0..) |item, i| {
            if (i < loaded) @field(k, item[0]).deinit();
        };
        inline for (table, 0..) |item, i| {
            @field(k, item[0]) = try mtl.Pipeline.init(device, lib, item[1], false);
            loaded = i + 1;
        }
        k.use_nax = device.tensorUnits();
        k.nax_lin_mx = null;
        k.nax_lin_bf = null;
        k.nax_lin_bf_f32 = null;
        k.nax_moe_mx_gu = null;
        k.nax_moe_mx_dn = null;
        k.nax_mla_q_abs_mx = null;
        k.nax_mla_v_up_mx = null;
        if (k.use_nax) {
            k.nax_lin_mx = mtl.Pipeline.init(device, lib, "gl_nax_linear_mxfp8_bf16", false) catch null;
            k.nax_lin_bf = mtl.Pipeline.init(device, lib, "gl_nax_linear_bf16_bf16", false) catch null;
            k.nax_lin_bf_f32 = mtl.Pipeline.init(device, lib, "gl_nax_linear_bf16_f32", false) catch null;
            k.nax_moe_mx_gu = mtl.Pipeline.init(device, lib, "gl_nax_moe_mxfp8_gu_silu", false) catch null;
            k.nax_moe_mx_dn = mtl.Pipeline.init(device, lib, "gl_nax_moe_mxfp8_down", false) catch null;
            k.nax_mla_q_abs_mx = mtl.Pipeline.init(device, lib, "gl_nax_mla_q_absorb_mxfp8", false) catch null;
            k.nax_mla_v_up_mx = mtl.Pipeline.init(device, lib, "gl_nax_mla_v_up_mxfp8", false) catch null;
        }
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        if (k.nax_lin_mx) |p| p.deinit();
        if (k.nax_lin_bf) |p| p.deinit();
        if (k.nax_lin_bf_f32) |p| p.deinit();
        if (k.nax_moe_mx_gu) |p| p.deinit();
        if (k.nax_moe_mx_dn) |p| p.deinit();
        if (k.nax_mla_q_abs_mx) |p| p.deinit();
        if (k.nax_mla_v_up_mx) |p| p.deinit();
        inline for (table) |item| @field(k.*, item[0]).deinit();
    }

    pub fn encodeEmbed(k: *const Kernels, enc: mtl.ComputeEncoder, ids: mtl.Buffer, tbl: wt.Ref, out: mtl.Buffer, rows: u32, hidden: u32, vocab: u32) !void {
        if (rows == 0 or hidden == 0 or vocab == 0) return error.InvalidDispatchDims;
        try checkBuf(ids, 0, @as(usize, rows) * 4);
        try checkBuf(tbl.buf, tbl.off, @as(usize, vocab) * hidden * 2);
        try checkBuf(out, 0, @as(usize, rows) * hidden * 2);
        enc.setPipeline(k.embed);
        enc.setBuffer(ids, 0, 0);
        enc.setBuffer(tbl.buf, tbl.off, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(EmbedArgs{ .rows = rows, .hidden = hidden, .vocab = vocab }, 3);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeAddRms(k: *const Kernels, enc: mtl.ComputeEncoder, h: mtl.Buffer, res: mtl.Buffer, w: wt.Ref, y: mtl.Buffer, rows: u32, d: u32, eps: f32, has_res: bool) !void {
        if (rows == 0 or d == 0) return error.InvalidDispatchDims;
        const nbytes = @as(usize, rows) * d * 2;
        try checkBuf(h, 0, nbytes);
        try checkBuf(res, 0, nbytes);
        try checkBuf(w.buf, w.off, @as(usize, d) * 2);
        try checkBuf(y, 0, nbytes);
        enc.setPipeline(k.add_rms);
        enc.setBuffer(h, 0, 0);
        enc.setBuffer(res, 0, 1);
        enc.setBuffer(w.buf, w.off, 2);
        enc.setBuffer(y, 0, 3);
        enc.setValue(NormArgs{ .rows = rows, .D = d, .x_stride = d, .y_stride = d, .eps = eps, .has_residual = @intFromBool(has_res) }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeRms(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, w: wt.Ref, y: mtl.Buffer, rows: u32, d: u32, eps: f32) !void {
        return k.encodeRmsStrided(enc, x, 0, w, y, 0, rows, d, d, d, eps);
    }

    pub fn encodeRmsStrided(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        x: mtl.Buffer,
        x_off: usize,
        w: wt.Ref,
        y: mtl.Buffer,
        y_off: usize,
        rows: u32,
        d: u32,
        x_stride: u32,
        y_stride: u32,
        eps: f32,
    ) !void {
        if (rows == 0 or d == 0 or x_stride < d or y_stride < d) return error.InvalidDispatchDims;
        const x_need = (@as(usize, rows - 1) * x_stride + d) * 2;
        const y_need = (@as(usize, rows - 1) * y_stride + d) * 2;
        try checkBuf(x, x_off, x_need);
        try checkBuf(w.buf, w.off, @as(usize, d) * 2);
        try checkBuf(y, y_off, y_need);
        enc.setPipeline(k.rms);
        enc.setBuffer(x, x_off, 0);
        enc.setBuffer(w.buf, w.off, 1);
        enc.setBuffer(y, y_off, 2);
        enc.setValue(NormArgs{ .rows = rows, .D = d, .x_stride = x_stride, .y_stride = y_stride, .eps = eps, .has_residual = 0 }, 3);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeEnterRegion(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        h: mtl.Buffer,
        res: mtl.Buffer,
        cyc: mtl.Buffer,
        beta: mtl.Buffer,
        gate: ?wt.LoopGateW,
        rows: u32,
        d: u32,
        has_res: bool,
        has_prev: bool,
    ) !void {
        if (rows == 0 or d == 0) return error.InvalidDispatchDims;
        const nb = @as(usize, rows) * d * 2;
        try checkBuf(h, 0, nb);
        try checkBuf(res, 0, nb);
        try checkBuf(cyc, 0, nb);
        try checkBuf(beta, 0, @as(usize, rows) * 4);
        enc.setPipeline(k.enter_region);
        enc.setBuffer(h, 0, 0);
        enc.setBuffer(res, 0, 1);
        enc.setBuffer(cyc, 0, 2);
        enc.setBuffer(beta, 0, 3);
        if (gate) |g| {
            try checkBuf(g.weight.buf, g.weight.off, @as(usize, d) * 2);
            try checkBuf(g.bias.buf, g.bias.off, 2);
            enc.setBuffer(g.weight.buf, g.weight.off, 4);
            enc.setBuffer(g.bias.buf, g.bias.off, 5);
        } else {
            enc.setBuffer(h, 0, 4);
            enc.setBuffer(h, 0, 5);
        }
        enc.setValue(RegionArgs{
            .rows = rows,
            .D = d,
            .has_residual = @intFromBool(has_res),
            .has_prev = @intFromBool(has_prev),
            .has_gate = @intFromBool(gate != null),
            .eps = 1e-6,
        }, 6);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeLinear(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, w: wt.LinearW, y: mtl.Buffer, rows: u32, allow_nax: bool) !void {
        if (rows == 0 or w.in_dim == 0 or w.out_dim == 0) return error.InvalidDispatchDims;
        try checkBuf(x, 0, @as(usize, rows) * w.in_dim * 2);
        try checkBuf(y, 0, @as(usize, rows) * w.out_dim * 2);
        if (w.s) |sref| {
            if ((w.in_dim % 32) != 0) return error.InvalidDispatchDims;
            const sc = w.in_dim / 32;
            try checkBuf(w.w.buf, w.w.off, @as(usize, w.out_dim) * w.in_dim);
            try checkBuf(sref.buf, sref.off, @as(usize, w.out_dim) * sc);
            const use_nax = k.use_nax and allow_nax and k.nax_lin_mx != null;
            enc.setPipeline(if (use_nax) k.nax_lin_mx.? else k.lin_mxfp8);
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(w.w.buf, w.w.off, 1);
            enc.setBuffer(sref.buf, sref.off, 2);
            enc.setBuffer(y, 0, 3);
            enc.setValue(LinearArgs{ .rows = rows, .K = w.in_dim, .N = w.out_dim, .x_stride = w.in_dim, .y_stride = w.out_dim, .scale_cols = sc }, 4);
            if (use_nax) {
                enc.dispatchGroups(.{ .width = ceilDiv(w.out_dim, 64), .height = ceilDiv(rows, 64), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.dispatchGroups(.{ .width = ceilDiv(w.out_dim, 4), .height = ceilDiv(rows, 4), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        } else {
            try checkBuf(w.w.buf, w.w.off, @as(usize, w.out_dim) * w.in_dim * 2);
            const use_nax = k.use_nax and allow_nax and (w.in_dim % 32) == 0 and k.nax_lin_bf != null;
            enc.setPipeline(if (use_nax) k.nax_lin_bf.? else k.lin_bf16);
            enc.setBuffer(x, 0, 0);
            enc.setBuffer(w.w.buf, w.w.off, 1);
            enc.setBuffer(y, 0, 2);
            enc.setValue(LinearArgs{ .rows = rows, .K = w.in_dim, .N = w.out_dim, .x_stride = w.in_dim, .y_stride = w.out_dim, .scale_cols = 0 }, 3);
            if (use_nax) {
                enc.dispatchGroups(.{ .width = ceilDiv(w.out_dim, 64), .height = ceilDiv(rows, 64), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            } else {
                enc.dispatchGroups(.{ .width = ceilDiv(w.out_dim, 4), .height = ceilDiv(rows, 4), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            }
        }
    }

    pub fn encodeLinearBf16F32(k: *const Kernels, enc: mtl.ComputeEncoder, x: mtl.Buffer, x_off: usize, w: wt.Ref, y: mtl.Buffer, rows: u32, in_dim: u32, out_dim: u32, allow_nax: bool) !void {
        if (rows == 0 or in_dim == 0 or out_dim == 0) return error.InvalidDispatchDims;
        try checkBuf(x, x_off, @as(usize, rows) * in_dim * 2);
        try checkBuf(w.buf, w.off, @as(usize, out_dim) * in_dim * 2);
        try checkBuf(y, 0, @as(usize, rows) * out_dim * 4);
        const use_nax = k.use_nax and allow_nax and (in_dim % 32) == 0 and k.nax_lin_bf_f32 != null;
        enc.setPipeline(if (use_nax) k.nax_lin_bf_f32.? else k.lin_bf16_f32);
        enc.setBuffer(x, x_off, 0);
        enc.setBuffer(w.buf, w.off, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(LinearArgs{ .rows = rows, .K = in_dim, .N = out_dim, .x_stride = in_dim, .y_stride = out_dim, .scale_cols = 0 }, 3);
        if (use_nax) {
            enc.dispatchGroups(.{ .width = ceilDiv(out_dim, 64), .height = ceilDiv(rows, 64), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            enc.dispatchGroups(.{ .width = ceilDiv(out_dim, 4), .height = ceilDiv(rows, 4), .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }
    }

    pub fn encodeSiluMul(k: *const Kernels, enc: mtl.ComputeEncoder, g: mtl.Buffer, u: mtl.Buffer, out: mtl.Buffer, rows: u32, inter: u32) !void {
        if (rows == 0 or inter == 0) return error.InvalidDispatchDims;
        const nb = @as(usize, rows) * inter * 2;
        try checkBuf(g, 0, nb);
        try checkBuf(u, 0, nb);
        try checkBuf(out, 0, nb);
        enc.setPipeline(k.silu_mul);
        enc.setBuffer(g, 0, 0);
        enc.setBuffer(u, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(SiluArgs{ .rows = rows, .inter = inter, .gate_stride = inter, .up_stride = inter, .out_stride = inter }, 3);
        enc.dispatchGroups(.{ .width = ceilDiv(inter, 256), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeMoeRoute(k: *const Kernels, enc: mtl.ComputeEncoder, logits: mtl.Buffer, bias: wt.Ref, pick: mtl.Buffer, wts: mtl.Buffer, rows: u32, experts: u32, topk: u32, scale: f32) !void {
        if (rows == 0 or experts == 0 or experts > 512 or topk == 0 or topk > experts) return error.InvalidDispatchDims;
        try checkBuf(logits, 0, @as(usize, rows) * experts * 4);
        try checkBuf(bias.buf, bias.off, @as(usize, experts) * 4);
        try checkBuf(pick, 0, @as(usize, rows) * topk * 4);
        try checkBuf(wts, 0, @as(usize, rows) * topk * 4);
        enc.setPipeline(k.moe_route);
        enc.setBuffer(logits, 0, 0);
        enc.setBuffer(bias.buf, bias.off, 1);
        enc.setBuffer(pick, 0, 2);
        enc.setBuffer(wts, 0, 3);
        enc.setValue(RouteArgs{ .rows = rows, .experts = experts, .topk = topk, .routed_scale = scale }, 4);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeMoePackPinned(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        pick: mtl.Buffer,
        pinned_jobs: mtl.Buffer,
        out_jobs: mtl.Buffer,
        out_pairs: mtl.Buffer,
        rows: u32,
        topk: u32,
        experts: u32,
        max_active: u32,
    ) !void {
        if (rows == 0 or experts == 0 or experts > 256 or max_active == 0 or @as(u64, rows) * topk > 65535) {
            return error.InvalidDispatchDims;
        }
        enc.setPipeline(k.moe_pack_pinned);
        enc.setBuffer(pick, 0, 0);
        enc.setBuffer(pinned_jobs, 0, 1);
        enc.setBuffer(out_jobs, 0, 2);
        enc.setBuffer(out_pairs, 0, 3);
        enc.setValue([4]u32{ rows, topk, experts, max_active }, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeMoeExperts(
        k: *const Kernels,
        enc: mtl.ComputeEncoder,
        experts: *const ec.ExpertCache,
        layer: u32,
        x: mtl.Buffer,
        jobs: mtl.Buffer,
        pairs: mtl.Buffer,
        act: mtl.Buffer,
        routed: mtl.Buffer,
        num_jobs: u32,
        allow_nax: bool,
    ) !void {
        if (num_jobs == 0) return error.InvalidDispatchDims;
        const lay = experts.layout;
        const args: MoeArgs = .{
            .num_jobs = num_jobs,
            .hidden = lay.hidden,
            .inter = lay.inter,
            .topk = experts.c.topk,
        };
        const use_nax = k.use_nax and allow_nax and lay.quant == .mxfp8 and (lay.hidden % 32) == 0 and (lay.inter % 32) == 0 and k.nax_moe_mx_gu != null and k.nax_moe_mx_dn != null;
        enc.setPipeline(if (use_nax) k.nax_moe_mx_gu.? else if (lay.quant == .mxfp8) k.moe_mxfp8_gu else k.moe_bf16_gu);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(jobs, 0, 1);
        enc.setBuffer(pairs, 0, 2);
        enc.setBuffer(act, 0, 3);
        enc.setValue(args, 4);
        experts.bindSlabs(enc, layer);
        enc.dispatchGroups(.{ .width = ceilDiv(lay.inter, if (use_nax) 64 else 4), .height = num_jobs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        enc.barrier();

        enc.setPipeline(if (use_nax) k.nax_moe_mx_dn.? else if (lay.quant == .mxfp8) k.moe_mxfp8_dn else k.moe_bf16_dn);
        enc.setBuffer(act, 0, 0);
        enc.setBuffer(jobs, 0, 1);
        enc.setBuffer(pairs, 0, 2);
        enc.setBuffer(routed, 0, 3);
        enc.setValue(args, 4);
        experts.bindSlabs(enc, layer);
        enc.dispatchGroups(.{ .width = ceilDiv(lay.hidden, if (use_nax) 64 else 4), .height = num_jobs, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    pub fn encodeMoeCombine(k: *const Kernels, enc: mtl.ComputeEncoder, routed: mtl.Buffer, wts: mtl.Buffer, shared: ?mtl.Buffer, out: mtl.Buffer, rows: u32, hidden: u32, topk: u32) !void {
        if (rows == 0 or hidden == 0 or topk == 0) return error.InvalidDispatchDims;
        try checkBuf(routed, 0, @as(usize, rows) * topk * hidden * 2);
        try checkBuf(wts, 0, @as(usize, rows) * topk * 4);
        try checkBuf(out, 0, @as(usize, rows) * hidden * 2);
        enc.setPipeline(k.moe_combine);
        enc.setBuffer(routed, 0, 0);
        enc.setBuffer(wts, 0, 1);
        enc.setBuffer(shared orelse out, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(CombineArgs{ .rows = rows, .hidden = hidden, .topk = topk, .has_shared = @intFromBool(shared != null) }, 4);
        enc.dispatchGroups(.{ .width = ceilDiv(hidden, 256), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeGrammarMask(k: *const Kernels, enc: mtl.ComputeEncoder, logits: mtl.Buffer, bits: mtl.Buffer, vocab: u32, rows: u32) !void {
        const words = (vocab + 31) / 32;
        if (rows == 0 or words == 0) return error.InvalidDispatchDims;
        try checkBuf(logits, 0, @as(usize, rows) * vocab * 4);
        try checkBuf(bits, 0, @as(usize, rows) * words * 4);
        enc.setPipeline(k.grammar_mask);
        enc.setBuffer(logits, 0, 0);
        enc.setBuffer(bits, 0, 1);
        enc.setValue([4]u32{ vocab, words, rows, 0 }, 2);
        enc.dispatchGroups(.{ .width = ceilDiv(words, 256), .height = rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }

    pub fn encodeArgmax(k: *const Kernels, enc: mtl.ComputeEncoder, logits: mtl.Buffer, out_toks: mtl.Buffer, vocab: u32, rows: u32) !void {
        if (rows == 0 or vocab == 0) return error.InvalidDispatchDims;
        try checkBuf(logits, 0, @as(usize, rows) * vocab * 4);
        try checkBuf(out_toks, 0, @as(usize, rows) * 4);
        enc.setPipeline(k.argmax);
        enc.setBuffer(logits, 0, 0);
        enc.setBuffer(out_toks, 0, 1);
        enc.setValue(ArgmaxArgs{ .vocab = vocab, .rows = rows, .stride = vocab }, 2);
        enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    }
};
