//! Day-0 admission parsers and tensor shape verifiers for MLA/DSA and Mamba-2/SSM layers.
const std = @import("std");
const cfg = @import("day0_admit_config.zig");
const Allocator = std.mem.Allocator;

/// Parses optional MLA + DSA latent attention config fields, failing closed on out-of-spec dims.
pub fn parseMla(a: Allocator, tc: std.json.ObjectMap, why: *[]const u8) !?cfg.MlaConfig {
    why.* = "";
    const has_mla = hasVal(tc, "kv_lora_rank") or hasVal(tc, "q_lora_rank") or
        hasVal(tc, "qk_nope_head_dim") or hasVal(tc, "qk_rope_head_dim");
    if (!has_mla) return null;

    const kv_rank = try cfg.need(a, tc, "kv_lora_rank", why) orelse return null;
    const q_rank: u32 = if (hasVal(tc, "q_lora_rank"))
        try cfg.need(a, tc, "q_lora_rank", why) orelse return null
    else
        0;
    const qk_nope = try cfg.need(a, tc, "qk_nope_head_dim", why) orelse return null;
    const qk_rope = try cfg.need(a, tc, "qk_rope_head_dim", why) orelse return null;
    const v_dim: u32 = if (hasVal(tc, "v_head_dim"))
        try cfg.need(a, tc, "v_head_dim", why) orelse return null
    else
        qk_nope;

    var dsa: ?cfg.DsaConfig = null;
    const ih_key: ?[]const u8 = if (hasVal(tc, "index_n_heads"))
        "index_n_heads"
    else if (hasVal(tc, "indexer_heads"))
        "indexer_heads"
    else
        null;
    if (ih_key) |ik| {
        const inh = try cfg.need(a, tc, ik, why) orelse return null;
        const ihd = try cfg.need(a, tc, "index_head_dim", why) orelse return null;
        const itk = try cfg.need(a, tc, "index_topk", why) orelse return null;
        dsa = .{ .index_n_heads = inh, .index_head_dim = ihd, .index_topk = itk };
    }
    const out: cfg.MlaConfig = .{
        .kv_lora_rank = kv_rank,
        .q_lora_rank = q_rank,
        .qk_nope_head_dim = qk_nope,
        .qk_rope_head_dim = qk_rope,
        .v_head_dim = v_dim,
        .dsa = dsa,
    };
    out.validate() catch {
        why.* = try std.fmt.allocPrint(a, "Day-0 MLA/DSA dims out of bounds (kv_lora_rank {d}, qk_nope {d}, qk_rope {d}, v_head_dim {d})", .{ kv_rank, qk_nope, qk_rope, v_dim });
        return null;
    };
    return out;
}

/// Parses optional Mamba-2 / SSM config fields, failing closed on out-of-spec state or group sizes.
pub fn parseSsm(a: Allocator, tc: std.json.ObjectMap, hidden: u32, why: *[]const u8) !?cfg.SsmConfig {
    why.* = "";
    const ss_key: ?[]const u8 = if (hasVal(tc, "ssm_state_size"))
        "ssm_state_size"
    else if (hasVal(tc, "mamba_d_state"))
        "mamba_d_state"
    else if (hasVal(tc, "state_size"))
        "state_size"
    else
        null;
    const has_ssm = ss_key != null or hasVal(tc, "mamba_num_heads");
    if (!has_ssm) return null;

    const sk = ss_key orelse return cfg.missing(cfg.SsmConfig, a, "ssm_state_size", why);
    const state_sz = try cfg.need(a, tc, sk, why) orelse return null;
    const nh = try cfg.need(a, tc, "mamba_num_heads", why) orelse return null;
    const expand: u32 = if (hasVal(tc, "mamba_expand"))
        try cfg.need(a, tc, "mamba_expand", why) orelse return null
    else
        2;
    const inner = @as(u64, hidden) * expand;
    const hdim: u32 = if (hasVal(tc, "mamba_head_dim"))
        try cfg.need(a, tc, "mamba_head_dim", why) orelse return null
    else if (nh > 0 and inner % nh == 0 and inner / nh <= std.math.maxInt(u32))
        @intCast(inner / nh)
    else
        return cfg.missing(cfg.SsmConfig, a, "mamba_head_dim", why);
    const conv_k: u32 = if (hasVal(tc, "mamba_d_conv"))
        try cfg.need(a, tc, "mamba_d_conv", why) orelse return null
    else if (hasVal(tc, "conv_kernel"))
        try cfg.need(a, tc, "conv_kernel", why) orelse return null
    else
        4;
    const n_grp: u32 = if (hasVal(tc, "mamba_n_groups"))
        try cfg.need(a, tc, "mamba_n_groups", why) orelse return null
    else if (hasVal(tc, "n_groups"))
        try cfg.need(a, tc, "n_groups", why) orelse return null
    else
        1;

    const out: cfg.SsmConfig = .{
        .state_size = state_sz,
        .num_heads = nh,
        .head_dim = hdim,
        .conv_kernel = conv_k,
        .n_groups = n_grp,
        .expand = expand,
    };
    out.validate() catch {
        why.* = try std.fmt.allocPrint(a, "Day-0 Mamba-2/SSM dims out of bounds (ssm_state_size {d}, heads {d}, head_dim {d}, groups {d})", .{ state_sz, nh, hdim, n_grp });
        return null;
    };
    return out;
}

/// Validates MLA and optional DSA indexer tensors for a `.mla_attention` layer.
pub fn matchesMla(
    c: cfg.Config,
    rest: []const u8,
    base: []const u8,
    part: []const u8,
    d: cfg.Dtype,
    shape: []const usize,
    matchLinearFn: *const fn (cfg.Config, usize, usize, usize, []const u8, cfg.Dtype, []const usize) bool,
    matchVecFn: *const fn (cfg.Dtype, []const usize, usize) bool,
) bool {
    const mla = c.mla orelse return false;
    const h: usize = c.hidden;
    const nh: usize = c.heads;
    const q_tot: usize = nh * mla.qkHeadDim();
    const kv_a_out: usize = mla.kvLatentDim();
    const kv_b_out: usize = nh * (@as(usize, mla.qk_nope_head_dim) + mla.v_head_dim);
    const o_in: usize = nh * mla.v_head_dim;

    if (mla.q_lora_rank > 0) {
        const qr: usize = mla.q_lora_rank;
        if (std.mem.eql(u8, rest, "self_attn.q_a_layernorm.weight")) return matchVecFn(d, shape, qr);
        if (std.mem.eql(u8, base, "self_attn.q_a_proj")) return matchLinearFn(c, qr, h, 0, part, d, shape);
        if (std.mem.eql(u8, base, "self_attn.q_b_proj")) return matchLinearFn(c, q_tot, qr, 0, part, d, shape);
    } else {
        if (std.mem.eql(u8, base, "self_attn.q_proj")) return matchLinearFn(c, q_tot, h, 0, part, d, shape);
    }
    if (std.mem.eql(u8, rest, "self_attn.kv_a_layernorm.weight")) return matchVecFn(d, shape, mla.kv_lora_rank);
    if (std.mem.eql(u8, rest, "self_attn.o_proj.bias")) return matchVecFn(d, shape, h);
    if (std.mem.eql(u8, base, "self_attn.kv_a_proj_with_mqa")) return matchLinearFn(c, kv_a_out, h, 0, part, d, shape);
    if (std.mem.eql(u8, base, "self_attn.kv_b_proj")) return matchLinearFn(c, kv_b_out, mla.kv_lora_rank, 0, part, d, shape);
    if (std.mem.eql(u8, base, "self_attn.o_proj")) return matchLinearFn(c, h, o_in, 0, part, d, shape);

    if (mla.dsa) |dsa| {
        const idx_in: usize = if (mla.q_lora_rank > 0) mla.q_lora_rank else h;
        const idx_q: usize = @as(usize, dsa.index_n_heads) * dsa.index_head_dim;
        if (std.mem.eql(u8, rest, "self_attn.indexer.k_norm.weight") or std.mem.eql(u8, rest, "self_attn.indexer.k_norm.bias")) {
            return matchVecFn(d, shape, dsa.index_head_dim);
        }
        if (std.mem.eql(u8, base, "self_attn.indexer.wq_b")) return matchLinearFn(c, idx_q, idx_in, 0, part, d, shape);
        if (std.mem.eql(u8, base, "self_attn.indexer.wk")) return matchLinearFn(c, dsa.index_head_dim, h, 0, part, d, shape);
        if (std.mem.eql(u8, base, "self_attn.indexer.weights_proj")) return matchLinearFn(c, dsa.index_n_heads, h, 0, part, d, shape);
    }
    return false;
}

/// Validates Mamba-2 / SSM tensors (`mixer.*` or `mamba.*`) for a `.mamba_ssm` layer.
pub fn matchesSsm(
    c: cfg.Config,
    rest: []const u8,
    base: []const u8,
    part: []const u8,
    d: cfg.Dtype,
    shape: []const usize,
    matchLinearFn: *const fn (cfg.Config, usize, usize, usize, []const u8, cfg.Dtype, []const usize) bool,
    matchVecFn: *const fn (cfg.Dtype, []const usize, usize) bool,
) bool {
    const ssm = c.ssm orelse return false;
    const h: usize = c.hidden;
    const sub_rest = stripPrefix(rest, "mixer.") orelse stripPrefix(rest, "mamba.") orelse return false;

    const d_inner = ssm.innerDim();
    const conv_dim = ssm.convDim();
    const in_out = ssm.inProjDim();
    if (std.mem.eql(u8, sub_rest, "A_log") or std.mem.eql(u8, sub_rest, "dt_bias") or std.mem.eql(u8, sub_rest, "D")) {
        return matchVecFn(d, shape, ssm.num_heads);
    }
    if (std.mem.eql(u8, sub_rest, "norm.weight")) return matchVecFn(d, shape, d_inner);
    if (std.mem.eql(u8, sub_rest, "conv1d.bias")) return matchVecFn(d, shape, conv_dim);
    if (std.mem.eql(u8, sub_rest, "conv1d.weight")) {
        if (!cfg.isFloat(d)) return false;
        if (shape.len == 3 and shape[0] == conv_dim and ((shape[1] == 1 and shape[2] == ssm.conv_kernel) or (shape[1] == ssm.conv_kernel and shape[2] == 1))) return true;
        return shape.len == 2 and shape[0] == conv_dim and shape[1] == ssm.conv_kernel;
    }
    const sub_base = stripPrefix(base, "mixer.") orelse stripPrefix(base, "mamba.") orelse return false;
    if (std.mem.eql(u8, sub_base, "in_proj")) return matchLinearFn(c, in_out, h, 0, part, d, shape);
    if (std.mem.eql(u8, sub_base, "out_proj")) return matchLinearFn(c, h, d_inner, 0, part, d, shape);
    return false;
}

fn hasVal(o: std.json.ObjectMap, key: []const u8) bool {
    const v = o.get(key) orelse return false;
    return v != .null;
}

fn stripPrefix(s: []const u8, p: []const u8) ?[]const u8 {
    return if (std.mem.startsWith(u8, s, p)) s[p.len..] else null;
}
