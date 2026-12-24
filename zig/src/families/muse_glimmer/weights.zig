//! Zero-copy BF16 and EXL3 weight resolution for Muse Glimmer 1.5 text decoder.
const std = @import("std");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const exl3_w = @import("exl3_weights.zig");
const sioq_w = @import("sioq_weights.zig");

const Ref = store.Ref;
pub const Linear = exl3_w.Linear;
pub const Exl3Mat = exl3_w.Exl3Mat;
pub const SioqMat = sioq_w.SioqMat;

pub const Layer = struct {
    input_norm: Ref,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    gate_proj: Linear,
    o_proj: Linear,
    post_attn_norm: Ref,
    pre_ffn_norm: Ref,
    mlp_gate: Linear,
    mlp_up: Linear,
    mlp_down: Linear,
    post_ffn_norm: Ref,
    shared_qkvg_suh: bool = false,
    shared_gu_suh: bool = false,
};

pub const Model = struct {
    a: std.mem.Allocator,
    c: config.Config,
    embed: Ref,
    final_norm: Ref,
    lm_head: Linear,
    layers: []Layer,
    has_exl3: bool = false,
    has_sioq: bool = false,
    owned: std.ArrayList(mtl.Buffer) = .empty,

    pub fn lmHeadStride(m: *const Model) u32 {
        return m.lm_head.outDim(m.c.vocab);
    }

    fn loadLin(src: store.Source, sioq_opt: ?*sioq_w.SioqStore, prefix: []const u8, n: u32, k: u32, allow_exl3: bool, allow_padded_n: bool, load_bias: bool) !Linear {
        if (sioq_opt) |sq| {
            var nb: [256]u8 = undefined;
            const w_name = try std.fmt.bufPrint(&nb, "{s}.weight", .{prefix});
            if (try sq.getQuantLinear(w_name, n, k)) |sm| return .{ .sioq = sm };
        }
        return exl3_w.loadLinear(src, prefix, n, k, allow_exl3, allow_padded_n, load_bias);
    }

    pub fn load(a: std.mem.Allocator, c: config.Config, src: store.Source) !Model {
        return loadWithSioq(a, c, src, null);
    }

    pub fn loadWithSioq(a: std.mem.Allocator, c: config.Config, src: store.Source, sioq_opt: ?*sioq_w.SioqStore) !Model {
        const H = c.hidden;
        const I = c.intermediate;
        const Q = c.qDim();
        const KV = c.kvDim();
        const V = c.vocab;
        const allow_exl3 = (c.quant == .exl3);
        const allow_sioq = (c.quant == .sioq and sioq_opt != null);

        // Detect canonical `model.language_model.` prefix vs text-only `model.` prefix.
        const has_lm_prefix = (try src.getOptional("model.language_model.embed_tokens.weight", .bf16, &.{ V, H })) != null;
        const pfx = if (has_lm_prefix) "model.language_model." else "model.";

        var name_buf: [256]u8 = undefined;
        const embed = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{pfx}), .bf16, &.{ V, H })).ref;
        const final_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{pfx}), .bf16, &.{H})).ref;
        const sq_arg = if (allow_sioq) sioq_opt else null;
        const lm_head = try loadLin(src, sq_arg, "lm_head", V, H, allow_exl3, true, false);
        var has_exl3 = lm_head.isExl3();
        var has_sioq = lm_head.isSioq();

        const layers = try a.alloc(Layer, c.layers);
        errdefer a.free(layers);

        for (0..c.layers) |li| {
            const q_proj = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj", .{ pfx, li }), Q, H, allow_exl3, false, false);
            const k_proj = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj", .{ pfx, li }), KV, H, allow_exl3, false, false);
            const v_proj = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj", .{ pfx, li }), KV, H, allow_exl3, false, false);
            const gate_proj = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.gate_proj", .{ pfx, li }), Q, H, allow_exl3, false, false);
            const o_proj = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj", .{ pfx, li }), H, Q, allow_exl3, false, false);
            const mlp_gate = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj", .{ pfx, li }), I, H, allow_exl3, false, false);
            const mlp_up = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj", .{ pfx, li }), I, H, allow_exl3, false, false);
            const mlp_down = try loadLin(src, sq_arg, try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj", .{ pfx, li }), H, I, allow_exl3, false, false);

            if (q_proj.isExl3() or k_proj.isExl3() or v_proj.isExl3() or gate_proj.isExl3() or
                o_proj.isExl3() or mlp_gate.isExl3() or mlp_up.isExl3() or mlp_down.isExl3())
            {
                has_exl3 = true;
            }
            if (q_proj.isSioq() or k_proj.isSioq() or v_proj.isSioq() or gate_proj.isSioq() or
                o_proj.isSioq() or mlp_gate.isSioq() or mlp_up.isSioq() or mlp_down.isSioq())
            {
                has_sioq = true;
            }

            layers[li] = .{
                .input_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .gate_proj = gate_proj,
                .o_proj = o_proj,
                .post_attn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .pre_ffn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.pre_feedforward_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .mlp_gate = mlp_gate,
                .mlp_up = mlp_up,
                .mlp_down = mlp_down,
                .post_ffn_norm = (try src.get(try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_feedforward_layernorm.weight", .{ pfx, li }), .bf16, &.{H})).ref,
                .shared_qkvg_suh = exl3_w.sameSuh(q_proj, k_proj) and exl3_w.sameSuh(q_proj, v_proj) and exl3_w.sameSuh(q_proj, gate_proj),
                .shared_gu_suh = exl3_w.sameSuh(mlp_gate, mlp_up),
            };
        }

        if (allow_exl3 and !has_exl3) return error.MissingExl3Weights;
        if (c.quant == .sioq and !has_sioq) return error.MissingSioqWeights;

        return .{
            .a = a,
            .c = c,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .has_exl3 = has_exl3,
            .has_sioq = has_sioq,
        };
    }

    pub fn collectExl3(m: *Model, a: std.mem.Allocator) ![]*Exl3Mat {
        var list: std.ArrayList(*Exl3Mat) = .empty;
        errdefer list.deinit(a);
        for (m.layers) |*lay| {
            const ptrs = [_]*Linear{
                &lay.q_proj, &lay.k_proj,   &lay.v_proj, &lay.gate_proj,
                &lay.o_proj, &lay.mlp_gate, &lay.mlp_up, &lay.mlp_down,
            };
            for (ptrs) |lp| if (lp.* == .exl3) try list.append(a, &lp.exl3);
        }
        if (m.lm_head == .exl3) try list.append(a, &m.lm_head.exl3);
        return list.toOwnedSlice(a);
    }

    pub fn deinit(m: *Model) void {
        for (m.owned.items) |b| b.deinit();
        m.owned.deinit(m.a);
        m.a.free(m.layers);
    }
};
