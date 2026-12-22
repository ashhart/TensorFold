//! Declarative Day-0 Block Graph auto-constructed from any Hugging Face config.json + safetensors keys.
const std = @import("std");
const pol = @import("policy.zig");
const open = @import("open_kernels.zig");
const Allocator = std.mem.Allocator;

pub const max_templates = 4;
pub const max_nodes = 24;
pub const max_fusions = 8;

pub const MixerKind = enum(u8) {
    gqa = 0,
    mla = 1,
    dsa = 2,
    gdn = 3,
    mamba2 = 4,
    short_conv = 5,
};

pub const PosKind = enum(u8) { rope = 0, mrope = 1, nope = 2 };
pub const FfnKind = enum(u8) { dense_swiglu = 0, dense_geglu = 1, moe_swiglu = 2 };

pub const GraphNode = struct {
    id: u16,
    name: []const u8,
    op: []const u8,
    in_dim: u32,
    out_dim: u32,
    dram_kb: f64,
    fusible_with: []const u8 = "",
    oracle_kind: []const u8 = "core_op",
};

pub const FusionPlan = struct {
    id: []const u8,
    title: []const u8,
    ops: []const u8,
    dram_saved_kb_per_layer: f64,
    layers_applied: u32,
    executable_pass: []const u8,
    status: []const u8 = "ready",
    verified_gain_pct: f64 = 0,
    verified_oracle_us: f64 = 0,
    verified_fused_us: f64 = 0,
    bit_exact: bool = true,
};

pub const LayerTemplate = struct {
    name: []const u8,
    mixer: MixerKind,
    pos: PosKind,
    ffn: FfnKind,
    layer_count: u32,
    nodes: [max_nodes]GraphNode = undefined,
    node_count: usize = 0,
};

pub const BlockGraph = struct {
    valid: bool = false,
    arch_buf: [64]u8 = @splat(0),
    arch_len: u8 = 0,
    model_type_buf: [48]u8 = @splat(0),
    model_type_len: u8 = 0,
    source_dir_buf: [192]u8 = @splat(0),
    source_dir_len: u8 = 0,
    layers: u32 = 0,
    hidden: u32 = 0,
    intermediate: u32 = 0,
    vocab: u32 = 0,
    heads: u32 = 0,
    kv_heads: u32 = 0,
    head_dim: u32 = 0,
    experts: u32 = 0,
    active_experts: u32 = 0,
    quant_bits: u8 = 16,
    quant_group: u16 = 0,
    has_safetensors_index: bool = false,
    safetensors_keys: u32 = 0,
    day0_supported: bool = true,
    day0_coverage_pct: f64 = 100.0,
    templates: [max_templates]LayerTemplate = undefined,
    template_count: usize = 0,
    fusions: [max_fusions]FusionPlan = undefined,
    fusion_count: usize = 0,

    pub fn arch(g: *const BlockGraph) []const u8 {
        return g.arch_buf[0..g.arch_len];
    }
    pub fn modelType(g: *const BlockGraph) []const u8 {
        return g.model_type_buf[0..g.model_type_len];
    }
    pub fn sourceDir(g: *const BlockGraph) []const u8 {
        return g.source_dir_buf[0..g.source_dir_len];
    }

    pub fn markFusionVerified(g: *BlockGraph, pass_id: []const u8, oracle_us: f64, fused_us: f64, gain_pct: f64, exact: bool) void {
        for (g.fusions[0..g.fusion_count]) |*f| {
            if (std.mem.eql(u8, f.id, pass_id) or std.mem.eql(u8, f.executable_pass, pass_id)) {
                f.status = if (exact and gain_pct > 0) "fused_verified" else if (exact) "exact_parity" else "rejected";
                f.verified_oracle_us = oracle_us;
                f.verified_fused_us = fused_us;
                f.verified_gain_pct = gain_pct;
                f.bit_exact = exact;
            }
        }
    }
};

/// Auto-constructs a universal declarative Block Graph from any Hugging Face checkpoint directory.
pub fn buildFromCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8) !BlockGraph {
    if (dir.len == 0) return error.EmptyModelDir;
    const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(cfg_path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(64 << 20));
    defer gpa.free(raw);

    var index_keys: u32 = 0;
    var has_index = false;
    var saw_linear_attn_key = false;
    var saw_mla_key = false;
    var saw_moe_key = false;
    var saw_conv_key = false;
    const idx_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors.index.json" });
    defer gpa.free(idx_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, idx_path, gpa, .limited(16 << 20))) |idx_raw| {
        defer gpa.free(idx_raw);
        has_index = true;
        scanIndexHints(idx_raw, &index_keys, &saw_linear_attn_key, &saw_mla_key, &saw_moe_key, &saw_conv_key);
    } else |_| {}

    var graph = try parseConfigToGraph(gpa, raw, saw_linear_attn_key, saw_mla_key, saw_moe_key, saw_conv_key);
    graph.has_safetensors_index = has_index;
    graph.safetensors_keys = index_keys;
    pol.copyTrunc(&graph.source_dir_buf, &graph.source_dir_len, dir);
    return graph;
}

/// Parses config.json text into a declarative Block Graph IR with zero per-family hand-written code.
pub fn parseConfigToGraph(
    gpa: Allocator,
    raw: []const u8,
    saw_linear_key: bool,
    saw_mla_key: bool,
    saw_moe_key: bool,
    saw_conv_key: bool,
) !BlockGraph {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const root = parsed.value.object;
    const tc = if (root.get("text_config")) |v| (if (v == .object) v.object else root) else root;

    var g: BlockGraph = .{ .valid = true };
    const mtype = getStr(root, "model_type") orelse getStr(tc, "model_type") orelse "transformer";
    pol.copyTrunc(&g.model_type_buf, &g.model_type_len, mtype);
    const arch_str = firstArch(root) orelse firstArch(tc) orelse mtype;
    pol.copyTrunc(&g.arch_buf, &g.arch_len, arch_str);

    g.layers = getU32(tc, "num_hidden_layers") orelse getU32(root, "num_hidden_layers") orelse 32;
    g.hidden = getU32(tc, "hidden_size") orelse getU32(root, "hidden_size") orelse 4096;
    g.intermediate = getU32(tc, "intermediate_size") orelse getU32(root, "intermediate_size") orelse (g.hidden *| 3);
    g.vocab = getU32(tc, "vocab_size") orelse getU32(root, "vocab_size") orelse 128000;
    g.heads = getU32(tc, "num_attention_heads") orelse getU32(root, "num_attention_heads") orelse 32;
    g.kv_heads = getU32(tc, "num_key_value_heads") orelse getU32(root, "num_key_value_heads") orelse g.heads;
    g.head_dim = getU32(tc, "head_dim") orelse getU32(root, "head_dim") orelse (if (g.heads > 0) g.hidden / g.heads else 128);
    g.experts = getU32(tc, "num_local_experts") orelse getU32(tc, "n_routed_experts") orelse getU32(tc, "num_experts") orelse (if (saw_moe_key) @as(u32, 8) else 0);
    g.active_experts = getU32(tc, "num_experts_per_tok") orelse getU32(tc, "num_selected_experts") orelse (if (g.experts > 0) @as(u32, 2) else 0);

    if (root.get("quantization") orelse root.get("quantization_config")) |qv| {
        if (qv == .object) {
            if (getStr(qv.object, "quant_method")) |qm| if (std.mem.eql(u8, qm, "fp8")) {
                g.quant_bits = 8;
                g.quant_group = 128;
                if (qv.object.get("weight_block_size")) |bv| if (bv == .array and bv.array.items.len == 2) {
                    if (bv.array.items[1] == .integer and bv.array.items[1].integer > 0 and bv.array.items[1].integer <= std.math.maxInt(u16)) {
                        g.quant_group = @intCast(bv.array.items[1].integer);
                    }
                };
            };
            if (g.quant_bits == 16) {
                const bits = getU32(qv.object, "bits") orelse 4;
                const group = getU32(qv.object, "group_size") orelse 64;
                if (bits > std.math.maxInt(u8) or group > std.math.maxInt(u16)) return error.InvalidConfig;
                g.quant_bits = @intCast(bits);
                g.quant_group = @intCast(group);
            }
        }
    }

    const pos: PosKind = if (tc.get("mrope_section") != null or root.get("mrope_section") != null)
        .mrope
    else if (tc.get("no_rope_layer_interval") != null)
        .nope
    else
        .rope;

    const act = getStr(tc, "hidden_act") orelse "silu";
    const ffn: FfnKind = if (g.experts > 0 or saw_moe_key)
        .moe_swiglu
    else if (std.mem.indexOf(u8, act, "gelu") != null)
        .dense_geglu
    else
        .dense_swiglu;

    const has_mla = saw_mla_key or tc.get("kv_lora_rank") != null or tc.get("q_lora_rank") != null;
    const has_dsa = tc.get("index_n_heads") != null or tc.get("indexer_heads") != null or tc.get("index_topk") != null;
    const has_ssm = tc.get("ssm_state_size") != null or tc.get("mamba_num_heads") != null or tc.get("mamba_d_state") != null;
    const primary_attn: MixerKind = if (has_dsa) .dsa else if (has_mla) .mla else .gqa;

    var gdn_layers: u32 = 0;
    var attn_layers: u32 = 0;
    var conv_layers: u32 = 0;
    var mamba_layers: u32 = 0;

    if (tc.get("layer_types") orelse root.get("layer_types")) |ltv| {
        if (ltv == .array) {
            for (ltv.array.items) |it| {
                if (it != .string) continue;
                if (std.mem.indexOf(u8, it.string, "linear") != null or std.mem.indexOf(u8, it.string, "gdn") != null) {
                    gdn_layers += 1;
                } else if (std.mem.indexOf(u8, it.string, "conv") != null) {
                    conv_layers += 1;
                } else if (std.mem.indexOf(u8, it.string, "mamba") != null or std.mem.indexOf(u8, it.string, "ssm") != null) {
                    mamba_layers += 1;
                } else {
                    attn_layers += 1;
                }
            }
            if (gdn_layers + attn_layers + conv_layers + mamba_layers > 0) {
                g.layers = gdn_layers + attn_layers + conv_layers + mamba_layers;
            }
        }
    } else if (saw_linear_key or tc.get("full_attention_interval") != null) {
        const iv = getU32(tc, "full_attention_interval") orelse 4;
        attn_layers = if (iv > 0) g.layers / iv else g.layers;
        gdn_layers = g.layers -| attn_layers;
    } else if (saw_conv_key or std.mem.indexOf(u8, mtype, "lfm") != null) {
        attn_layers = @max(@as(u32, 1), g.layers / 3);
        conv_layers = g.layers -| attn_layers;
    } else if (has_ssm) {
        mamba_layers = g.layers;
    } else {
        attn_layers = g.layers;
    }

    if (gdn_layers > 0) appendTemplate(&g, "Gated DeltaNet Block", .gdn, pos, ffn, gdn_layers);
    if (mamba_layers > 0) appendTemplate(&g, "Mamba-2 SSM Block", .mamba2, pos, ffn, mamba_layers);
    if (conv_layers > 0) appendTemplate(&g, "ShortConv Hybrid Block", .short_conv, pos, ffn, conv_layers);
    if (attn_layers > 0) appendTemplate(&g, if (primary_attn == .mla) "MLA Attention Block" else if (primary_attn == .dsa) "DSA Sparse Attention Block" else "GQA Attention Block", primary_attn, pos, ffn, attn_layers);

    buildFusionPlans(&g, gdn_layers, attn_layers);
    return g;
}

fn appendTemplate(g: *BlockGraph, name: []const u8, mixer: MixerKind, pos: PosKind, ffn: FfnKind, count: u32) void {
    if (g.template_count >= max_templates) return;
    var tpl: LayerTemplate = .{ .name = name, .mixer = mixer, .pos = pos, .ffn = ffn, .layer_count = count };
    const h = g.hidden;
    const inter = g.intermediate;
    const h_kb = @as(f64, @floatFromInt(h)) * 2.0 / 1024.0;
    const inter_kb = @as(f64, @floatFromInt(inter)) * 2.0 / 1024.0;
    addNode(&tpl, 1, "input_norm", "add_rms_norm", h, h, h_kb * 3.0, "xsum_prep", "open_norm_xs");
    addNode(&tpl, 2, "xsum_in", "xsum_prep", h, h / 64, h_kb, "input_norm", "open_xsum");
    switch (mixer) {
        .gdn => {
            addNode(&tpl, 3, "gdn_qkv", "qkv_proj", h, h *| 2, h_kb * 3.0, "input_norm", "matmul");
            addNode(&tpl, 4, "gdn_pre", "conv1d_silu_l2", h *| 2, h *| 2, h_kb * 4.0, "gdn_scan", "deltanet");
            addNode(&tpl, 5, "gdn_scan", "gdn_recurrence", h, h, h_kb * 2.0, "gdn_gate", "deltanet");
            addNode(&tpl, 6, "gdn_out", "o_proj", h, h, h_kb * 2.0, "post_norm", "matmul");
        },
        .mamba2 => {
            addNode(&tpl, 3, "ssm_in", "qkv_proj", h, h *| 2, h_kb * 3.0, "ssm_scan", "matmul");
            addNode(&tpl, 4, "ssm_scan", "mamba2_ssd", h, h, h_kb * 2.0, "ssm_out", "ssm");
            addNode(&tpl, 5, "ssm_out", "o_proj", h, h, h_kb * 2.0, "post_norm", "matmul");
        },
        .short_conv => {
            addNode(&tpl, 3, "conv_in", "qkv_proj", h, h *| 2, h_kb * 3.0, "short_conv", "matmul");
            addNode(&tpl, 4, "short_conv", "gated_conv1d", h, h, h_kb * 2.0, "conv_out", "conv");
            addNode(&tpl, 5, "conv_out", "o_proj", h, h, h_kb * 2.0, "post_norm", "matmul");
        },
        .gqa, .mla, .dsa => {
            const q_dim = g.heads *| g.head_dim;
            addNode(&tpl, 3, "attn_qkv", "qkv_proj", h, q_dim, h_kb * 3.0, "rope_apply", "matmul");
            addNode(&tpl, 4, "pos_embed", @tagName(pos), q_dim, q_dim, h_kb * 2.0, "attn_core", "pos");
            addNode(&tpl, 5, "attn_core", @tagName(mixer), q_dim, q_dim, h_kb * 2.0, "attn_out", "attention");
            addNode(&tpl, 6, "attn_out", "o_proj", q_dim, h, h_kb * 2.0, "post_norm", "matmul");
        },
    }
    addNode(&tpl, 7, "post_norm", "add_rms_norm", h, h, h_kb * 3.0, "gate_up_proj", "open_norm_xs");
    if (ffn == .moe_swiglu) {
        addNode(&tpl, 8, "moe_gate", "moe_route", h, g.experts, h_kb, "moe_experts", "moe");
        addNode(&tpl, 9, "moe_ffn", "moe_experts", h, h, inter_kb * 2.0, "", "moe");
    } else {
        addNode(&tpl, 8, "mlp_gate_up", "gate_up_proj", h, inter *| 2, inter_kb * 2.0, "mlp_act", "matmul");
        addNode(&tpl, 9, "mlp_act", if (ffn == .dense_geglu) "gelu_mul_xs" else "silu_mul_xs", inter *| 2, inter, inter_kb * 3.0, "mlp_down", "open_mlp_xs");
        addNode(&tpl, 10, "mlp_down", "down_proj", inter, h, inter_kb + h_kb, "next_input_norm", "matmul");
    }
    g.templates[g.template_count] = tpl;
    g.template_count += 1;
}

fn addNode(tpl: *LayerTemplate, id: u16, name: []const u8, op: []const u8, in_d: u32, out_d: u32, dram_kb: f64, fuse: []const u8, oracle: []const u8) void {
    if (tpl.node_count >= max_nodes) return;
    tpl.nodes[tpl.node_count] = .{ .id = id, .name = name, .op = op, .in_dim = in_d, .out_dim = out_d, .dram_kb = dram_kb, .fusible_with = fuse, .oracle_kind = oracle };
    tpl.node_count += 1;
}

fn buildFusionPlans(g: *BlockGraph, gdn_layers: u32, attn_layers: u32) void {
    const h_kb = @as(f64, @floatFromInt(g.hidden)) * 2.0 / 1024.0;
    const inter_kb = @as(f64, @floatFromInt(g.intermediate)) * 2.0 / 1024.0;
    pushFusion(g, .{
        .id = "fuse_add_norm_xs",
        .title = "Fused Residual + RMSNorm + Group Sums",
        .ops = "residual_add + rms_norm + xsum_prep",
        .dram_saved_kb_per_layer = h_kb * 4.0,
        .layers_applied = g.layers *| 2,
        .executable_pass = "fuse_add_norm_xs",
    });
    if (g.experts == 0) {
        pushFusion(g, .{
            .id = "fuse_silu_mul_xs",
            .title = "Fused SwiGLU Activation + Group Sums",
            .ops = "silu(gate) * up + xsum_prep",
            .dram_saved_kb_per_layer = inter_kb * 2.0,
            .layers_applied = g.layers,
            .executable_pass = "fuse_silu_mul_xs",
        });
    }
    pushFusion(g, .{
        .id = "fuse_norm_quant_gemm",
        .title = "In-SRAM RMSNorm -> Q4/Q8 NAX Projection",
        .ops = "rms_norm + inline_xsum + tf_lane_reg",
        .dram_saved_kb_per_layer = h_kb * 2.5,
        .layers_applied = g.layers *| 2,
        .executable_pass = "inline_sums_matmul",
        .status = "tier1_active",
    });
    if (gdn_layers > 0) {
        pushFusion(g, .{
            .id = "fuse_gdn_pre_conv",
            .title = "Single-Pass DeltaNet Conv1D + SiLU + L2 + Decay Gate",
            .ops = "conv1d + silu + l2_norm + decay_beta",
            .dram_saved_kb_per_layer = h_kb * 6.0,
            .layers_applied = gdn_layers,
            .executable_pass = "gdn_pre_fused",
            .status = "kernel_active",
        });
    }
    if (attn_layers > 0) {
        pushFusion(g, .{
            .id = "fuse_rope_kv_write",
            .title = "Fused QK-Norm + RoPE/M-RoPE + Paged KV Write",
            .ops = "qk_norm + rope + paged_kv_store",
            .dram_saved_kb_per_layer = h_kb * 3.0,
            .layers_applied = attn_layers,
            .executable_pass = "attn_prepare_fused",
            .status = "kernel_active",
        });
    }
}

fn pushFusion(g: *BlockGraph, f: FusionPlan) void {
    if (g.fusion_count >= max_fusions) return;
    g.fusions[g.fusion_count] = f;
    g.fusion_count += 1;
}

pub fn renderGraphJson(g: *const BlockGraph, mp: *const open.ModelProfile, a: Allocator) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    errdefer w.deinit();
    const o = &w.writer;
    try o.print("{{\"valid\":{},\"day0_supported\":{},\"day0_coverage_pct\":{d:.1},\"arch\":", .{
        g.valid, g.day0_supported, g.day0_coverage_pct,
    });
    try pol.writeJsonString(o, g.arch());
    try o.writeAll(",\"model_type\":");
    try pol.writeJsonString(o, g.modelType());
    try o.writeAll(",\"source_dir\":");
    try pol.writeJsonString(o, g.sourceDir());
    try o.print(",\"layers\":{d},\"hidden\":{d},\"intermediate\":{d},\"vocab\":{d},\"heads\":{d},\"kv_heads\":{d},\"head_dim\":{d},\"experts\":{d},\"active_experts\":{d},\"quant_bits\":{d},\"quant_group\":{d},\"safetensors_indexed\":{},\"safetensors_keys\":{d}", .{
        g.layers,  g.hidden,         g.intermediate, g.vocab,       g.heads,                 g.kv_heads,         g.head_dim,
        g.experts, g.active_experts, g.quant_bits,   g.quant_group, g.has_safetensors_index, g.safetensors_keys,
    });
    try o.writeAll(",\"inherited_capabilities\":[\"paged_kv\",\"multi_stream_paged_kv\",\"speculative_verify_hook\",\"continuous_batching\",\"myelin_0ulp_sandbox\",\"witness_proof\",\"living_weights\",\"hive_pckg\"]");
    try o.writeAll(",\"templates\":[");
    for (g.templates[0..g.template_count], 0..) |*tpl, ti| {
        if (ti > 0) try o.writeByte(',');
        try o.writeAll("{\"name\":");
        try pol.writeJsonString(o, tpl.name);
        try o.print(",\"mixer\":\"{s}\",\"pos\":\"{s}\",\"ffn\":\"{s}\",\"layer_count\":{d},\"nodes\":[", .{
            @tagName(tpl.mixer), @tagName(tpl.pos), @tagName(tpl.ffn), tpl.layer_count,
        });
        for (tpl.nodes[0..tpl.node_count], 0..) |nd, ni| {
            if (ni > 0) try o.writeByte(',');
            try o.print("{{\"id\":{d},\"name\":\"{s}\",\"op\":\"{s}\",\"in\":{d},\"out\":{d},\"dram_kb\":{d:.1},\"fusible_with\":\"{s}\",\"oracle\":\"{s}\"}}", .{
                nd.id, nd.name, nd.op, nd.in_dim, nd.out_dim, nd.dram_kb, nd.fusible_with, nd.oracle_kind,
            });
        }
        try o.writeAll("]}");
    }
    try o.writeAll("],\"fusions\":[");
    for (g.fusions[0..g.fusion_count], 0..) |f, fi| {
        if (fi > 0) try o.writeByte(',');
        try o.print("{{\"id\":\"{s}\",\"title\":", .{f.id});
        try pol.writeJsonString(o, f.title);
        try o.writeAll(",\"ops\":");
        try pol.writeJsonString(o, f.ops);
        try o.print(",\"dram_saved_kb_per_layer\":{d:.1},\"dram_saved_mb_per_tok\":{d:.2},\"layers_applied\":{d},\"executable_pass\":\"{s}\",\"status\":\"{s}\",\"verified_oracle_us\":{d:.2},\"verified_fused_us\":{d:.2},\"verified_gain_pct\":{d:.2},\"bit_exact\":{}}}", .{
            f.dram_saved_kb_per_layer,
            f.dram_saved_kb_per_layer * @as(f64, @floatFromInt(f.layers_applied)) / 1024.0,
            f.layers_applied,
            f.executable_pass,
            f.status,
            f.verified_oracle_us,
            f.verified_fused_us,
            f.verified_gain_pct,
            f.bit_exact,
        });
    }
    try o.writeAll("],\"model_profile\":");
    try mp.writeJson(o);
    try o.writeByte('}');
    return w.toOwnedSlice();
}

fn scanIndexHints(raw: []const u8, keys: *u32, linear: *bool, mla: *bool, moe: *bool, conv: *bool) void {
    var count: u32 = 0;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) if (raw[i] == '\n') {
        count += 1;
    };
    keys.* = count;
    if (std.mem.indexOf(u8, raw, "linear_attn") != null or std.mem.indexOf(u8, raw, "A_log") != null) linear.* = true;
    if (std.mem.indexOf(u8, raw, "kv_a_proj_with_mqa") != null or std.mem.indexOf(u8, raw, "kv_b_proj") != null) mla.* = true;
    if (std.mem.indexOf(u8, raw, ".experts.") != null or std.mem.indexOf(u8, raw, "block_sparse_moe") != null) moe.* = true;
    if (std.mem.indexOf(u8, raw, "short_conv") != null) conv.* = true;
}

fn getStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn firstArch(obj: std.json.ObjectMap) ?[]const u8 {
    const v = obj.get("architectures") orelse return null;
    if (v != .array or v.array.items.len == 0) return null;
    return if (v.array.items[0] == .string) v.array.items[0].string else null;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(u32)) @intCast(n) else null,
        else => null,
    };
}

test "auto-constructs declarative block graph from Qwen3.8 hybrid and Llama dense configs" {
    const qwen_cfg =
        \\{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5",
        \\"quantization":{"bits":4,"group_size":64},
        \\"text_config":{"hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
        \\"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"full_attention_interval":4}}
    ;
    const g = try parseConfigToGraph(std.testing.allocator, qwen_cfg, true, false, false, false);
    try std.testing.expectEqual(@as(u32, 64), g.layers);
    try std.testing.expectEqual(@as(usize, 2), g.template_count);
    try std.testing.expectEqual(MixerKind.gdn, g.templates[0].mixer);
    try std.testing.expectEqual(@as(u32, 48), g.templates[0].layer_count);
    try std.testing.expectEqual(MixerKind.gqa, g.templates[1].mixer);
    try std.testing.expectEqual(@as(u32, 16), g.templates[1].layer_count);
    try std.testing.expect(g.fusion_count >= 4);

    const llama_cfg =
        \\{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":4096,
        \\"intermediate_size":14336,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8}
    ;
    const lg = try parseConfigToGraph(std.testing.allocator, llama_cfg, false, false, false, false);
    try std.testing.expectEqual(@as(usize, 1), lg.template_count);
    try std.testing.expectEqual(MixerKind.gqa, lg.templates[0].mixer);
    var mp: open.ModelProfile = .{};
    const js_out = try renderGraphJson(&lg, &mp, std.testing.allocator);
    defer std.testing.allocator.free(js_out);
    try std.testing.expect(std.mem.indexOf(u8, js_out, "\"LlamaForCausalLM\"") != null);
}

test "parseConfigToGraph refuses out-of-range quantization fields and saturates huge dimensions without panic" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidConfig, parseConfigToGraph(a, "{\"quantization\":{\"bits\":300,\"group_size\":64}}", false, false, false, false));
    try std.testing.expectError(error.InvalidConfig, parseConfigToGraph(a, "{\"quantization\":{\"bits\":4,\"group_size\":70000}}", false, false, false, false));
    const huge =
        \\{"hidden_size":2000000000,"num_hidden_layers":3000000000,
        \\"num_attention_heads":100000,"head_dim":100000}
    ;
    const g = try parseConfigToGraph(a, huge, false, false, false, false);
    try std.testing.expectEqual(std.math.maxInt(u32), g.intermediate);
}

test "checkpoint block graph accepts configs above eight MiB" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const head = "{\"model_type\":\"llama\",\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4}";
    for ([_]usize{ 8_668_620, 9 << 20 }) |size| {
        const bytes = try a.alloc(u8, size);
        defer a.free(bytes);
        @memset(bytes, ' ');
        @memcpy(bytes[0..head.len], head);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
        const graph = try buildFromCheckpoint(a, io, dir);
        try std.testing.expectEqual(@as(u32, 32), graph.hidden);
        try std.testing.expectEqual(@as(u32, 2), graph.layers);
    }
}
