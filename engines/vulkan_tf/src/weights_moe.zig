//! MoE layer loaders: stacked and per-expert tensors, SwiGLU MoE, and Nemotron-H.
const weights = @import("weights.zig");
const kpack = @import("kernels_pack.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const EmbedWeight = weights.EmbedWeight;
const LayerWeights = weights.LayerWeights;
const LinearWeight = weights.LinearWeight;
const MambaLayerWeights = weights.MambaLayerWeights;
const ModelConfig = weights.ModelConfig;
const MoeWeights = weights.MoeWeights;
const NormWeight = weights.NormWeight;
const PackContext = weights.PackContext;
const StackedExpertWeight = weights.StackedExpertWeight;
const WeightArena = weights.WeightArena;
const dequantAffineElem = weights.dequantAffineElem;
const dequantAffineToU16 = weights.dequantAffineToU16;
const f32ToBf16 = weights.f32ToBf16;
const validateAffineQuantGeometry = weights.validateAffineQuantGeometry;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const loadAsBf16Bytes = weights.loadAsBf16Bytes;
const loadAsF32 = weights.loadAsF32;
const loadEmbed = weights.loadEmbed;
const loadLinearFromTensors = weights.loadLinearFromTensors;
const loadLinearLayer = weights.loadLinearLayer;
const loadNorm = weights.loadNorm;
const loadScaleOrBiasU16 = weights.loadScaleOrBiasU16;
const tensorAsScaleU16Bytes = weights.tensorAsScaleU16Bytes;
const tiedLmHeadFromEmbed = weights.tiedLmHeadFromEmbed;

pub fn loadStacked3DExpert(
    arena: *WeightArena,
    pctx: *PackContext,
    canon_key: []const u8,
    w_t: st.Tensor,
    s_opt: ?st.Tensor,
    b_opt: ?st.Tensor,
    n_experts: usize,
    n: usize,
    k: usize,
) !StackedExpertWeight {
    const total_n = std.math.mul(usize, n_experts, n) catch return error.ShapeMismatch;
    if (total_n == 0 or k == 0) return error.ShapeMismatch;
    if (pctx.allow_pack and canon_key.len > 0) {
        if (pctx.findCachedQk4(canon_key, total_n, k)) |ref| {
            return .{
                .storage = .qk4,
                .w = ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }
    }

    if (s_opt != null and b_opt != null) {
        const s = s_opt.?;
        const b = b_opt.?;
        const geom = try validateAffineQuantGeometry(total_n, k, w_t.bytes.len, s, b);

        if (pctx.allow_pack and geom.bits == 4 and (geom.gs == 64 or geom.gs == 128) and (k % kpack.QK4_TILE_ELEMS) == 0) {
            const sc = try tensorAsScaleU16Bytes(arena.a, s);
            defer if (sc.owned) |ow| arena.a.free(ow);
            const bi = try tensorAsScaleU16Bytes(arena.a, b);
            defer if (bi.owned) |ow| arena.a.free(ow);
            if (sc.is_bf16 == bi.is_bf16) {
                const ref = try pctx.packQ4BytesToQk4(arena, canon_key, w_t.bytes, sc.bytes, bi.bytes, total_n, k, geom.gs, sc.is_bf16);
                return .{
                    .storage = .qk4,
                    .w = ref,
                    .n_experts = @intCast(n_experts),
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }
        }

        const sb_same_fmt = (s.dtype != .f16) == (b.dtype != .f16);
        if (geom.bits == 4 and (geom.gs == 32 or geom.gs == 64 or geom.gs == 128) and sb_same_fmt) {
            const s_up = try loadScaleOrBiasU16(arena, s);
            const b_up = try loadScaleOrBiasU16(arena, b);
            return .{
                .storage = .q4,
                .w = try arena.uploadRaw(w_t.bytes),
                .scales = s_up.ref,
                .biases = b_up.ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = geom.gs,
                .scale_is_bf16 = s_up.is_bf16,
            };
        }

        // Dequantize unusual bit widths into stacked BF16 for kernels_moe.buildMoeGemvBf16.
        const out_bf = try dequantAffineToU16(arena.a, w_t, s, b, total_n, k, geom, false);
        defer arena.a.free(out_bf);
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(out_bf)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(n),
            .k = @intCast(k),
        };
    }

    const total_elems = std.math.mul(usize, total_n, k) catch return error.ShapeMismatch;
    const want_bytes = std.math.mul(usize, total_elems, 2) catch return error.ShapeMismatch;
    const bf = try loadAsBf16Bytes(arena.a, w_t);
    defer if (bf.owned) |ow| arena.a.free(ow);
    if (bf.bytes.len != want_bytes) return error.ShapeMismatch;
    const ref = if (bf.owned != null) try arena.uploadBytes(bf.bytes) else try arena.uploadRaw(bf.bytes);
    return .{
        .storage = .bf16,
        .w = ref,
        .n_experts = @intCast(n_experts),
        .n = @intCast(n),
        .k = @intCast(k),
    };
}

pub fn loadPerExpertStacked(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    moe_pfx: []const u8,
    proj_name: []const u8,
    n_experts: usize,
    n: usize,
    k: usize,
) !StackedExpertWeight {
    var kb: [160]u8 = undefined;
    const canon = std.fmt.bufPrint(&kb, "layers.{d}.{s}experts.{s}", .{ li, moe_pfx, proj_name }) catch return error.NameTooLong;
    const total_n = std.math.mul(usize, n_experts, n) catch return error.ShapeMismatch;
    if (total_n == 0 or k == 0) return error.ShapeMismatch;
    if (pctx.allow_pack) {
        if (pctx.findCachedQk4(canon, total_n, k)) |ref| {
            return .{
                .storage = .qk4,
                .w = ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }
    }

    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    const e0_w = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.weight", .{ moe_pfx, proj_name }) catch return error.NameTooLong);
    const e0_s = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.scales", .{ moe_pfx, proj_name }) catch return error.NameTooLong);
    const e0_b = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.biases", .{ moe_pfx, proj_name }) catch return error.NameTooLong);

    if (e0_s != null and e0_b != null) {
        const s0 = e0_s.?;
        const b0 = e0_b.?;
        const geom = try validateAffineQuantGeometry(n, k, e0_w.bytes.len, s0, b0);
        const s_ecount = geom.need_sb;

        // Validate every expert layout before any allocation or fast-path upload.
        for (0..n_experts) |e| {
            if (e == 0) continue;
            const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            if (ew.bytes.len != e0_w.bytes.len) return error.ShapeMismatch;
            const es = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const eb = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const es_elems = es.checkedElemCount() catch return error.ShapeMismatch;
            const eb_elems = eb.checkedElemCount() catch return error.ShapeMismatch;
            if (es_elems < s_ecount or eb_elems < s_ecount) return error.ShapeMismatch;
        }

        const is_bf16 = (s0.dtype != .f16);
        const sb0_same_fmt = (s0.dtype != .f16) == (b0.dtype != .f16);
        if (geom.bits == 4 and (geom.gs == 32 or geom.gs == 64 or geom.gs == 128) and sb0_same_fmt) {
            const w_esize = e0_w.bytes.len;
            const all_w = try arena.a.alloc(u8, std.math.mul(usize, n_experts, w_esize) catch return error.ShapeMismatch);
            defer arena.a.free(all_w);
            const all_sb = std.math.mul(usize, n_experts, s_ecount) catch return error.ShapeMismatch;
            const all_s = try arena.a.alloc(u16, all_sb);
            defer arena.a.free(all_s);
            const all_b = try arena.a.alloc(u16, all_sb);
            defer arena.a.free(all_b);

            for (0..n_experts) |e| {
                const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
                const es = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
                const eb = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
                if (ew.bytes.len != w_esize) return error.ShapeMismatch;
                @memcpy(all_w[e * w_esize ..][0..w_esize], ew.bytes);
                const sc = try tensorAsScaleU16Bytes(arena.a, es);
                defer if (sc.owned) |ow| arena.a.free(ow);
                const bi = try tensorAsScaleU16Bytes(arena.a, eb);
                defer if (bi.owned) |ow| arena.a.free(ow);
                if (sc.is_bf16 != is_bf16 or bi.is_bf16 != is_bf16) return error.UnsupportedDType;
                if (sc.bytes.len != s_ecount * 2 or bi.bytes.len != s_ecount * 2) return error.ShapeMismatch;
                @memcpy(std.mem.sliceAsBytes(all_s[e * s_ecount ..][0..s_ecount]), sc.bytes);
                @memcpy(std.mem.sliceAsBytes(all_b[e * s_ecount ..][0..s_ecount]), bi.bytes);
            }

            if (pctx.allow_pack and (geom.gs == 64 or geom.gs == 128) and (k % kpack.QK4_TILE_ELEMS) == 0) {
                const ref = try pctx.packQ4BytesToQk4(arena, canon, all_w, std.mem.sliceAsBytes(all_s), std.mem.sliceAsBytes(all_b), total_n, k, geom.gs, is_bf16);
                return .{
                    .storage = .qk4,
                    .w = ref,
                    .n_experts = @intCast(n_experts),
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }

            return .{
                .storage = .q4,
                .w = try arena.uploadBytes(all_w),
                .scales = try arena.uploadBytes(std.mem.sliceAsBytes(all_s)),
                .biases = try arena.uploadBytes(std.mem.sliceAsBytes(all_b)),
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = geom.gs,
                .scale_is_bf16 = is_bf16,
            };
        }

        const total_elems = std.math.mul(usize, total_n, k) catch return error.ShapeMismatch;
        const out_bf = try arena.a.alloc(u16, total_elems);
        defer arena.a.free(out_bf);
        for (0..n_experts) |e| {
            const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const es = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const eb = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            if (ew.bytes.len != e0_w.bytes.len) return error.ShapeMismatch;
            const es_elems = es.checkedElemCount() catch return error.ShapeMismatch;
            const eb_elems = eb.checkedElemCount() catch return error.ShapeMismatch;
            if (es_elems < s_ecount or eb_elems < s_ecount) return error.ShapeMismatch;
            const w_u32 = ew.asSlice(u32);
            for (0..n) |r| {
                for (0..k) |col| {
                    out_bf[(e * n + r) * k + col] = f32ToBf16(dequantAffineElem(w_u32, es, eb, r, col, k, geom.bits, geom.gs));
                }
            }
        }
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(out_bf)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(n),
            .k = @intCast(k),
        };
    }

    const total_elems = std.math.mul(usize, total_n, k) catch return error.ShapeMismatch;
    const expert_elems = std.math.mul(usize, n, k) catch return error.ShapeMismatch;
    const expert_bytes = std.math.mul(usize, expert_elems, 2) catch return error.ShapeMismatch;
    const out_bf = try arena.a.alloc(u16, total_elems);
    defer arena.a.free(out_bf);
    for (0..n_experts) |e| {
        const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
        const bf = try loadAsBf16Bytes(arena.a, ew);
        defer if (bf.owned) |ow| arena.a.free(ow);
        if (bf.bytes.len != expert_bytes) return error.ShapeMismatch;
        @memcpy(std.mem.sliceAsBytes(out_bf[e * expert_elems ..][0..expert_elems]), bf.bytes);
    }
    return .{
        .storage = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(out_bf)),
        .n_experts = @intCast(n_experts),
        .n = @intCast(n),
        .k = @intCast(k),
    };
}

pub fn loadSwigluMoeLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !MoeWeights {
    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    const n_exp = c.n_routed_experts;
    const h = c.hidden_size;
    const inter = c.moe_intermediate_size;

    const moe_pfx: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.gate.weight") != null)
        "block_sparse_moe."
    else if (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.gate.weight") != null)
        "feed_forward."
    else
        "mlp.";

    const gate_mod = if (getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}router.weight", .{moe_pfx}) catch return error.NameTooLong) != null)
        std.fmt.bufPrint(&kb, "{s}router", .{moe_pfx}) catch return error.NameTooLong
    else
        std.fmt.bufPrint(&kb, "{s}gate", .{moe_pfx}) catch return error.NameTooLong;

    var out = MoeWeights{
        .gate_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, gate_mod, n_exp, h),
        .is_relu2 = false,
    };

    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.gate.e_score_correction_bias") orelse
        getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.expert_bias")) |bt|
    {
        try requireLen(bt, n_exp);
        out.gate_bias = .{ .ref = try loadAsF32(arena, bt), .dtype = .f32 };
    }

    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_expert_gate.weight") != null) {
        out.shared_gate_vec = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mlp.shared_expert_gate", 1, h);
    }

    const sh_mod: ?[]const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_expert.gate_proj.weight") != null)
        "mlp.shared_expert"
    else if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_experts.gate_proj.weight") != null)
        "mlp.shared_experts"
    else
        null;

    if (sh_mod) |sm| {
        var sh_inter = c.moe_shared_intermediate_size;
        if (sh_inter == 0) {
            const g_peek = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}.gate_proj.weight", .{sm}) catch return error.NameTooLong);
            sh_inter = g_peek.shape[0];
        }
        out.has_shared = true;
        out.shared_gate = try loadLinearLayer(arena, pctx, ckpt, prefix, li, std.fmt.bufPrint(&b1, "{s}.gate_proj", .{sm}) catch return error.NameTooLong, sh_inter, h);
        out.shared_up = try loadLinearLayer(arena, pctx, ckpt, prefix, li, std.fmt.bufPrint(&b1, "{s}.up_proj", .{sm}) catch return error.NameTooLong, sh_inter, h);
        out.shared_down = try loadLinearLayer(arena, pctx, ckpt, prefix, li, std.fmt.bufPrint(&b1, "{s}.down_proj", .{sm}) catch return error.NameTooLong, h, sh_inter);
    }

    // Layout A: stacked 3D switch_mlp.{gate_proj,up_proj,down_proj}.
    const sw_g_key = std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.weight", .{moe_pfx}) catch return error.NameTooLong;
    if (getLayerOpt(ckpt, &nb, prefix, li, sw_g_key)) |sw_gw| {
        const sw_gs = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_gb = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_us = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ub = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ds = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_db = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.biases", .{moe_pfx}) catch return error.NameTooLong);

        out.fc1_or_gate = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.{s}switch_mlp.gate_proj", .{ li, moe_pfx }) catch "", sw_gw, sw_gs, sw_gb, n_exp, inter, h);
        out.up = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.{s}switch_mlp.up_proj", .{ li, moe_pfx }) catch "", sw_uw, sw_us, sw_ub, n_exp, inter, h);
        out.down = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.{s}switch_mlp.down_proj", .{ li, moe_pfx }) catch "", sw_dw, sw_ds, sw_db, n_exp, h, inter);
        return out;
    }

    // Layout B: HuggingFace fused 3D mlp.experts.gate_up_proj [E, 2*I, H] + mlp.experts.down_proj [E, H, I].
    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.experts.gate_up_proj")) |gu_3d| {
        const dn_3d = try getLayer(ckpt, &nb, prefix, li, "mlp.experts.down_proj");
        const elem_b: usize = switch (gu_3d.dtype) {
            .f32 => 4,
            .bf16, .f16 => 2,
            else => return error.UnsupportedDType,
        };
        const inter_h = std.math.mul(usize, inter, h) catch return error.ShapeMismatch;
        const single_src = std.math.mul(usize, inter_h, elem_b) catch return error.ShapeMismatch;
        const pair_src = std.math.mul(usize, 2, single_src) catch return error.ShapeMismatch;
        const need_gu = std.math.mul(usize, n_exp, pair_src) catch return error.ShapeMismatch;
        if (n_exp == 0 or inter_h == 0 or gu_3d.bytes.len < need_gu) return error.ShapeMismatch;
        const total_elems = std.math.mul(usize, n_exp, inter_h) catch return error.ShapeMismatch;
        const g_bf = try arena.a.alloc(u16, total_elems);
        defer arena.a.free(g_bf);
        const u_bf = try arena.a.alloc(u16, total_elems);
        defer arena.a.free(u_bf);
        for (0..n_exp) |e| {
            var gt = gu_3d;
            gt.bytes = gu_3d.bytes[e * pair_src ..][0..single_src];
            gt.shape = .{ inter, h, 0, 0, 0, 0 };
            gt.rank = 2;
            const g_conv = try loadAsBf16Bytes(arena.a, gt);
            defer if (g_conv.owned) |ow| arena.a.free(ow);
            @memcpy(std.mem.sliceAsBytes(g_bf[e * inter_h ..][0..inter_h]), g_conv.bytes);

            var ut = gu_3d;
            ut.bytes = gu_3d.bytes[e * pair_src + single_src ..][0..single_src];
            ut.shape = .{ inter, h, 0, 0, 0, 0 };
            ut.rank = 2;
            const u_conv = try loadAsBf16Bytes(arena.a, ut);
            defer if (u_conv.owned) |ow| arena.a.free(ow);
            @memcpy(std.mem.sliceAsBytes(u_bf[e * inter_h ..][0..inter_h]), u_conv.bytes);
        }
        out.fc1_or_gate = .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(g_bf)),
            .n_experts = @intCast(n_exp),
            .n = @intCast(inter),
            .k = @intCast(h),
        };
        out.up = .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(u_bf)),
            .n_experts = @intCast(n_exp),
            .n = @intCast(inter),
            .k = @intCast(h),
        };
        out.down = try loadStacked3DExpert(arena, pctx, "", dn_3d, null, null, n_exp, h, inter);
        return out;
    }

    // Layout C: per-expert tensors (experts.{e}.{gate_proj|w1, up_proj|w3, down_proj|w2}).
    const is_mixtral = (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.experts.0.w1.weight") != null) or
        (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.experts.0.w1.weight") != null);
    const g_name: []const u8 = if (is_mixtral) "w1" else "gate_proj";
    const u_name: []const u8 = if (is_mixtral) "w3" else "up_proj";
    const d_name: []const u8 = if (is_mixtral) "w2" else "down_proj";

    out.fc1_or_gate = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, moe_pfx, g_name, n_exp, inter, h);
    out.up = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, moe_pfx, u_name, n_exp, inter, h);
    out.down = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, moe_pfx, d_name, n_exp, h, inter);
    return out;
}

pub fn loadNemotronH(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    c: ModelConfig,
    layers: []LayerWeights,
) !struct { embed: EmbedWeight, final_norm: NormWeight, lm_head: LinearWeight } {
    const prefix = "backbone.";
    try checkNemotronSmallSources(ckpt, c);
    const ew = try ckpt.get("backbone.embeddings.weight");
    const es_opt = ckpt.getOptional("backbone.embeddings.scales");
    const eb_opt = ckpt.getOptional("backbone.embeddings.biases");
    const embed = try loadEmbed(arena, ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);

    const lm_head = if (pctx.findTfq5("lm_head", c.vocab_size, c.hidden_size)) |th|
        th
    else if (pctx.findTfq3("lm_head", c.vocab_size, c.hidden_size)) |th|
        th
    else blk: {
        const tied = c.tie_word_embeddings or (ckpt.getOptional("lm_head.weight") == null);
        if (tied) {
            if (pctx.allow_pack and es_opt != null and eb_opt != null and (c.hidden_size % kpack.QK4_TILE_ELEMS) == 0) {
                break :blk try loadLinearFromTensors(arena, pctx, "lm_head", ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);
            }
            break :blk try tiedLmHeadFromEmbed(embed, c.vocab_size, c.hidden_size);
        }
        const hw = try ckpt.get("lm_head.weight");
        const hs = ckpt.getOptional("lm_head.scales");
        const hb = ckpt.getOptional("lm_head.biases");
        break :blk try loadLinearFromTensors(arena, pctx, "lm_head", hw, hs, hb, c.vocab_size, c.hidden_size);
    };

    const final_norm = try loadNorm(arena, try ckpt.get("backbone.norm_f.weight"));
    const mamba_in_n = c.mambaInProjOut();
    const mamba_inter = c.mambaInterDim();
    const attn_o_k = c.num_heads * c.head_dim;

    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        const kind = c.layer_kinds[li];
        layers[li].kind = kind;
        layers[li].is_moe = (kind == .moe);
        const nw = try getLayer(ckpt, &nb, prefix, li, "norm.weight");
        layers[li].input_norm = try loadNorm(arena, nw);
        layers[li].post_attn_norm = layers[li].input_norm;

        switch (kind) {
            .mamba => {
                var m = MambaLayerWeights{};
                m.in_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.in_proj", mamba_in_n, c.hidden_size);
                m.out_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.out_proj", c.hidden_size, mamba_inter);
                m.conv_weight = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "mixer.conv1d.weight"));
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.conv1d.bias")) |cb| m.conv_bias = try loadNorm(arena, cb);
                m.a_log = try loadAsF32(arena, try getLayer(ckpt, &nb, prefix, li, "mixer.A_log"));
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.dt_bias")) |dtb| m.dt_bias = try loadNorm(arena, dtb);
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.D")) |dsk| m.d_skip = try loadNorm(arena, dsk);
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.norm.weight")) |mn| m.mamba_norm = try loadNorm(arena, mn);
                layers[li].mamba = m;
            },
            .moe => {
                var mw = MoeWeights{
                    .gate_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.gate", c.n_routed_experts, c.hidden_size),
                    .is_relu2 = true,
                };
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.gate.e_score_correction_bias")) |gb| {
                    mw.gate_bias = .{ .ref = try loadAsF32(arena, gb), .dtype = .f32 };
                }
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.shared_experts.up_proj.weight") != null or
                    pctx.hasTfq3Layer(li, "mixer.shared_experts.up_proj", c.moe_shared_intermediate_size, c.hidden_size))
                {
                    mw.has_shared = true;
                    mw.shared_up = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.shared_experts.up_proj", c.moe_shared_intermediate_size, c.hidden_size);
                    mw.shared_down = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.shared_experts.down_proj", c.hidden_size, c.moe_shared_intermediate_size);
                }
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc1.weight")) |fc1_w| {
                    const fc1_s = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc1.scales");
                    const fc1_b = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc1.biases");
                    const fc2_w = try getLayer(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc2.weight");
                    const fc2_s = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc2.scales");
                    const fc2_b = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc2.biases");
                    mw.fc1_or_gate = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.mixer.switch_mlp.fc1", .{li}) catch "", fc1_w, fc1_s, fc1_b, c.n_routed_experts, c.moe_intermediate_size, c.hidden_size);
                    mw.down = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.mixer.switch_mlp.fc2", .{li}) catch "", fc2_w, fc2_s, fc2_b, c.n_routed_experts, c.hidden_size, c.moe_intermediate_size);
                } else {
                    mw.fc1_or_gate = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, "mixer.", "up_proj", c.n_routed_experts, c.moe_intermediate_size, c.hidden_size);
                    mw.down = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, "mixer.", "down_proj", c.n_routed_experts, c.hidden_size, c.moe_intermediate_size);
                }
                layers[li].moe = mw;
            },
            .full => {
                layers[li].full = .{
                    .q_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.q_proj", c.qProjOut(), c.hidden_size),
                    .k_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.k_proj", c.kvProjOut(), c.hidden_size),
                    .v_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.v_proj", c.kvProjOut(), c.hidden_size),
                    .o_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.o_proj", c.hidden_size, attn_o_k),
                };
            },
            else => return error.UnsupportedLayerKind,
        }
    }

    return .{ .embed = embed, .final_norm = final_norm, .lm_head = lm_head };
}

/// Taps per channel the Mamba conv1d shader reads; it takes no tap-count parameter.
const mamba_conv_taps = 4;

/// Refuses norms, Mamba vectors and router biases at a length the kernels do not read, before any upload.
fn checkNemotronSmallSources(ckpt: *const st.Checkpoint, c: ModelConfig) !void {
    const conv_w = std.math.mul(usize, c.mambaConvDim(), mamba_conv_taps) catch return error.ShapeMismatch;
    try requireLen(try ckpt.get("backbone.norm_f.weight"), c.hidden_size);
    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        try requireLen(try getLayer(ckpt, &nb, "backbone.", li, "norm.weight"), c.hidden_size);
        if (c.layer_kinds[li] == .mamba and c.conv_kernel != mamba_conv_taps) return error.UnsupportedConvKernel;
        const want: []const struct { []const u8, usize } = switch (c.layer_kinds[li]) {
            .mamba => &.{
                .{ "mixer.conv1d.weight", conv_w },    .{ "mixer.conv1d.bias", c.mambaConvDim() },
                .{ "mixer.A_log", c.mamba_num_heads }, .{ "mixer.dt_bias", c.mamba_num_heads },
                .{ "mixer.D", c.mamba_num_heads },     .{ "mixer.norm.weight", c.mambaInterDim() },
            },
            .moe => &.{.{ "mixer.gate.e_score_correction_bias", c.n_routed_experts }},
            else => &.{},
        };
        for (want) |w| if (getLayerOpt(ckpt, &nb, "backbone.", li, w[0])) |t| try requireLen(t, w[1]);
    }
}

fn requireLen(t: st.Tensor, n: usize) !void {
    if ((t.checkedElemCount() catch return error.ShapeMismatch) != n) return error.ShapeMismatch;
}

test "loadNemotronH refuses wrong-length norm, Mamba and router vectors and non-four-tap convs before uploading" {
    const a = std.testing.allocator;
    var c: ModelConfig = .{ .arch = .nemotron_h, .hidden_size = 8, .intermediate_size = 8, .num_layers = 2, .vocab_size = 4, .num_heads = 1, .num_kv_heads = 1, .head_dim = 8, .rms_eps = 1e-5, .rope_dims = 8, .rope_theta = 1e4, .mamba_num_heads = 2, .mamba_head_dim = 2, .ssm_state_size = 2, .mamba_n_groups = 1, .n_routed_experts = 2 };
    c.layer_kinds[0] = .mamba;
    c.layer_kinds[1] = .moe;
    const raw: [512]u8 = @splat(0);
    const Spec = struct { []const u8, usize };
    const good = [_]Spec{
        .{ "backbone.norm_f.weight", 8 },                               .{ "backbone.layers.0.norm.weight", 8 },       .{ "backbone.layers.1.norm.weight", 8 },
        .{ "backbone.layers.0.mixer.conv1d.weight", 32 },               .{ "backbone.layers.0.mixer.conv1d.bias", 8 }, .{ "backbone.layers.0.mixer.A_log", 2 },
        .{ "backbone.layers.0.mixer.dt_bias", 2 },                      .{ "backbone.layers.0.mixer.D", 2 },           .{ "backbone.layers.0.mixer.norm.weight", 4 },
        .{ "backbone.layers.1.mixer.gate.e_score_correction_bias", 2 },
    };
    for (0..good.len + 1) |bad| {
        var ck = st.Checkpoint{ .a = a };
        defer ck.tensors.deinit(a);
        for (good, 0..) |g, i| {
            const n = if (i == bad) g[1] * 2 else g[1];
            var t = st.Tensor{ .bytes = raw[0 .. n * 2], .dtype = .bf16, .rank = 1 };
            t.shape[0] = n;
            try ck.tensors.put(a, g[0], t);
        }
        var ew = st.Tensor{ .bytes = raw[0..64], .dtype = .bf16, .rank = 2 };
        ew.shape[0] = 4;
        ew.shape[1] = 8;
        try ck.tensors.put(a, "backbone.embeddings.weight", ew);
        if (bad == good.len) try checkNemotronSmallSources(&ck, c) else try std.testing.expectError(error.ShapeMismatch, loadNemotronH(undefined, undefined, &ck, c, &.{}));
        if (bad != good.len) continue;
        for ([_]usize{ 2, 3, 5, 8 }) |taps| {
            var ct = c;
            ct.conv_kernel = taps;
            const conv = ck.tensors.getPtr("backbone.layers.0.mixer.conv1d.weight").?;
            conv.shape[0] = 8 * taps;
            conv.bytes = raw[0 .. 16 * taps];
            try std.testing.expectError(error.UnsupportedConvKernel, checkNemotronSmallSources(&ck, ct));
        }
        const short = ck.tensors.getPtr("backbone.layers.0.mixer.conv1d.weight").?;
        short.shape[0] = 0;
        short.bytes = raw[0..0];
        try std.testing.expectError(error.ShapeMismatch, loadNemotronH(undefined, undefined, &ck, c, &.{}));
    }
}
