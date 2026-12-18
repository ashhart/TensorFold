//! A model's load: weights, buffers, caches and pipelines for its config and options.
const model = @import("model.zig");
const gguf = @import("gguf.zig");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const owner = @import("pipeline_owner.zig");
const std = @import("std");
const LayerWeights = @import("weights.zig").LayerWeights;
const Model = model.Model;
const ModelConfig = model.ModelConfig;
const ModelWeights = model.ModelWeights;
const Options = model.Options;
const Pipelines = model.Pipelines;
const useDense128V4 = model.useDense128V4;
const useM16V4 = model.useM16V4;

pub const ScratchLayout = struct {
    tokens_bytes: usize,
    out_tok_bytes: usize,
    hidden_bytes: usize,
    act_bytes: usize,
    q_bytes: usize,
    kv_tmp_bytes: usize,
    kv_layer_stride: usize,
    kv_cache_bytes: usize,
    ergo_qkv_bytes: usize,
    mla_q_lora_bytes: usize,
    mla_kv_a_bytes: usize,
    mla_kv_lat_bytes: usize,
    mla_kpe_bytes: usize,
    mla_kv_b_bytes: usize,
    gdn_qkv_bytes: usize,
    gdn_val_bytes: usize,
    gdn_ab_bytes: usize,
    gdn_conv_stride: usize,
    gdn_state_stride: usize,
    gdn_conv_bytes: usize,
    gdn_state_bytes: usize,
    mamba_in_bytes: usize,
    mamba_conv_out_bytes: usize,
    mamba_conv_stride: usize,
    mamba_ssm_stride: usize,
    mamba_conv_state_bytes: usize,
    mamba_ssm_state_bytes: usize,
    short_conv_in_bytes: usize,
    short_conv_stride: usize,
    short_conv_state_bytes: usize,
    mlp_gate_bytes: usize,
    mlp_up_bytes: usize,
    has_moe_any: bool,
    has_swiglu_moe: bool,
    has_shared_moe: bool,
    moe_logits_bytes: usize,
    moe_ids_bytes: usize,
    moe_gate_bytes: usize,
    moe_out_bytes: usize,
    moe_shared_gate_bytes: usize,
    x_f16_bytes: usize,
    tfq3_xrot_bytes: usize,
    logits_bytes: usize,
};

fn mulChecked(a: usize, b: usize) error{ScratchOverflow}!usize {
    return std.math.mul(usize, a, b) catch error.ScratchOverflow;
}

fn mul3Checked(a: usize, b: usize, c: usize) error{ScratchOverflow}!usize {
    return mulChecked(try mulChecked(a, b), c);
}

fn align256Checked(n: usize) error{ScratchOverflow}!usize {
    const sum = std.math.add(usize, n, 255) catch return error.ScratchOverflow;
    return sum & ~@as(usize, 255);
}

pub fn computeScratchLayout(c: ModelConfig, layers: []const LayerWeights, max_rows: u32, max_context: u32) error{ScratchOverflow}!ScratchLayout {
    const mr: usize = max_rows;
    const h: usize = c.hidden_size;

    var has_fused_gu = false;
    var has_moe_any = false;
    var has_swiglu_moe = false;
    var has_shared_moe = false;
    var max_shared_inter: usize = c.moe_shared_intermediate_size;
    var max_moe_inter: usize = c.moe_intermediate_size;
    for (layers) |lw| {
        if (lw.gate_up_proj != null) has_fused_gu = true;
        if (lw.is_moe or lw.kind == .moe) {
            has_moe_any = true;
            if (lw.moe.up != null) has_swiglu_moe = true;
            if (lw.moe.has_shared) has_shared_moe = true;
            if (lw.moe.shared_gate) |sg| max_shared_inter = @max(max_shared_inter, sg.n);
            if (lw.moe.shared_up) |su| max_shared_inter = @max(max_shared_inter, su.n);
            if (lw.moe.shared_down) |sd| max_shared_inter = @max(max_shared_inter, sd.k);
            if (lw.moe.fc1_or_gate.n > 0) max_moe_inter = @max(max_moe_inter, lw.moe.fc1_or_gate.n);
            if (lw.moe.down.k > 0) max_moe_inter = @max(max_moe_inter, lw.moe.down.k);
        }
    }

    const inter: usize = @max(c.intermediate_size, @max(max_shared_inter, 1));
    const max_q_out: usize = blk: {
        var mx = if (c.use_mla) c.num_heads * c.mlaQHeadDim() else c.qProjOut();
        for (0..c.num_layers) |li| {
            if (!c.use_mla and c.layer_kinds[li] == .full) mx = @max(mx, c.layerQProjOut(li));
        }
        break :blk @max(mx, 1);
    };
    const max_kv_out: usize = @max(c.maxKvWidth(), 1);
    const max_attn_out: usize = @max(c.maxAttnOutDim(), 1);
    const gdn_qkv: usize = c.gdnQkvDim();
    const gdn_val: usize = c.gdnValDim();
    const mamba_inter: usize = c.mambaInterDim();
    const max_act_dim: usize = @max(@max(inter, @max(gdn_val, mamba_inter)), max_attn_out);

    const n_full = c.numFullLayers();
    const kv_layer_stride = if (n_full > 0) try align256Checked(try mul3Checked(@as(usize, max_context), max_kv_out, 2)) else 0;
    const ergo_qkv_w = if (n_full > 0 and c.arch == .ergo) (c.num_heads + 2 * c.num_kv_heads) * c.head_dim else 0;

    const n_lin = c.numLinearLayers();
    const gdn_conv_stride = if (n_lin > 0) try align256Checked(try mul3Checked(3, gdn_qkv, 4)) else 0;
    const gdn_state_stride = if (n_lin > 0)
        try align256Checked(try mulChecked(try mul3Checked(c.gdn_v_heads, c.gdn_v_dim, c.gdn_k_dim), 4))
    else
        0;

    const n_mamba = c.numMambaLayers();
    const conv_dim = c.mambaConvDim();
    const mamba_conv_stride = if (n_mamba > 0) try align256Checked(try mul3Checked(3, conv_dim, 4)) else 0;
    const mamba_ssm_stride = if (n_mamba > 0)
        try align256Checked(try mulChecked(try mul3Checked(c.mamba_num_heads, c.mamba_head_dim, c.ssm_state_size), 4))
    else
        0;

    const n_sc = c.numShortConvLayers();
    const short_conv_stride = if (n_sc > 0)
        try align256Checked(try mul3Checked(@max(@as(usize, 1), c.conv_l_cache -| 1), h, 4))
    else
        0;

    const mlp_up_dim = @max(inter, max_shared_inter);
    const mlp_gate_mult: usize = if (has_fused_gu) 2 else 1;

    const n_exp = @max(c.n_routed_experts, 1);
    const top_k = @max(c.num_experts_per_tok, 1);
    const moe_i = @max(max_moe_inter, 1);
    const moe_slots = if (has_moe_any) try mulChecked(mr, top_k) else 0;

    const max_k_dim = @max(@max(h, @max(max_act_dim, max_moe_inter)), @max(c.q_lora_rank, c.kv_lora_rank));
    const tokens_bytes = try mulChecked(mr, 4);

    return .{
        .tokens_bytes = tokens_bytes,
        .out_tok_bytes = @max(tokens_bytes, 64),
        .hidden_bytes = try mul3Checked(mr, h, 4),
        .act_bytes = try mul3Checked(mr, max_act_dim, 4),
        .q_bytes = if (n_full > 0) try mul3Checked(mr, max_q_out, 4) else 0,
        .kv_tmp_bytes = if (n_full > 0) try mul3Checked(mr, max_kv_out, 4) else 0,
        .kv_layer_stride = kv_layer_stride,
        .kv_cache_bytes = if (n_full > 0) try mulChecked(n_full, kv_layer_stride) else 0,
        .ergo_qkv_bytes = if (ergo_qkv_w > 0) try mul3Checked(mr, ergo_qkv_w, 4) else 0,
        .mla_q_lora_bytes = if (c.use_mla and n_full > 0 and c.q_lora_rank > 0) try mul3Checked(mr, c.q_lora_rank, 4) else 0,
        .mla_kv_a_bytes = if (c.use_mla and n_full > 0) try mul3Checked(mr, c.mlaKvAOut(), 4) else 0,
        .mla_kv_lat_bytes = if (c.use_mla and n_full > 0) try mul3Checked(mr, c.kv_lora_rank, 4) else 0,
        .mla_kpe_bytes = if (c.use_mla and n_full > 0) try mul3Checked(mr, c.qk_rope_head_dim, 4) else 0,
        .mla_kv_b_bytes = if (c.use_mla and n_full > 0) try mul3Checked(mr, c.mlaKvBOut(), 4) else 0,
        .gdn_qkv_bytes = if (n_lin > 0) try mul3Checked(mr, gdn_qkv, 4) else 0,
        .gdn_val_bytes = if (n_lin > 0) try mul3Checked(mr, gdn_val, 4) else 0,
        .gdn_ab_bytes = if (n_lin > 0) try mul3Checked(mr, c.gdn_v_heads, 4) else 0,
        .gdn_conv_stride = gdn_conv_stride,
        .gdn_state_stride = gdn_state_stride,
        .gdn_conv_bytes = if (n_lin > 0) try mulChecked(n_lin, gdn_conv_stride) else 0,
        .gdn_state_bytes = if (n_lin > 0) try mulChecked(n_lin, gdn_state_stride) else 0,
        .mamba_in_bytes = if (n_mamba > 0) try mul3Checked(mr, c.mambaInProjOut(), 4) else 0,
        .mamba_conv_out_bytes = if (n_mamba > 0) try mul3Checked(mr, conv_dim, 4) else 0,
        .mamba_conv_stride = mamba_conv_stride,
        .mamba_ssm_stride = mamba_ssm_stride,
        .mamba_conv_state_bytes = if (n_mamba > 0) try mulChecked(n_mamba, mamba_conv_stride) else 0,
        .mamba_ssm_state_bytes = if (n_mamba > 0) try mulChecked(n_mamba, mamba_ssm_stride) else 0,
        .short_conv_in_bytes = if (n_sc > 0) try mulChecked(try mul3Checked(mr, 3, h), 4) else 0,
        .short_conv_stride = short_conv_stride,
        .short_conv_state_bytes = if (n_sc > 0) try mulChecked(n_sc, short_conv_stride) else 0,
        .mlp_gate_bytes = try mulChecked(try mul3Checked(mr, inter, mlp_gate_mult), 4),
        .mlp_up_bytes = try mul3Checked(mr, mlp_up_dim, 4),
        .has_moe_any = has_moe_any,
        .has_swiglu_moe = has_swiglu_moe,
        .has_shared_moe = has_shared_moe,
        .moe_logits_bytes = if (has_moe_any) try mul3Checked(mr, n_exp, 4) else 0,
        .moe_ids_bytes = if (has_moe_any) try mulChecked(moe_slots, 4) else 0,
        .moe_gate_bytes = if (has_moe_any) try mul3Checked(moe_slots, moe_i, 4) else 0,
        .moe_out_bytes = if (has_moe_any) try mul3Checked(moe_slots, h, 4) else 0,
        .moe_shared_gate_bytes = if (has_moe_any and has_shared_moe) tokens_bytes else 0,
        .x_f16_bytes = try mul3Checked(mr, max_k_dim, 2),
        .tfq3_xrot_bytes = try mul3Checked(mr, max_k_dim, 4),
        .logits_bytes = try mulChecked(c.vocab_size, 4),
    };
}

/// The GDN recurrence holds a key head in four slots of 32 lanes; a wider head would scan only its first 128 dims.
pub const max_gdn_key_dim: usize = 128;
/// The GDN and Mamba-2 conv kernels read four taps per channel and keep three rows of conv state.
pub const scan_conv_kernel: usize = 4;

pub fn checkScanGeometry(c: ModelConfig) error{UnsupportedScanGeometry}!void {
    const has_gdn = c.numLinearLayers() > 0;
    if (has_gdn and c.gdn_k_dim > max_gdn_key_dim) return error.UnsupportedScanGeometry;
    if ((has_gdn or c.numMambaLayers() > 0) and c.conv_kernel != scan_conv_kernel) return error.UnsupportedScanGeometry;
}

pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8, opts: Options) !Model {
    const loaded: struct { c: ModelConfig, w: ModelWeights } = if (gguf.isGgufPath(model_dir)) blk: {
        var gf = try gguf.GgufFile.open(a, model_dir);
        defer gf.close();
        const gc = try ModelConfig.loadFromGguf(a, &gf);
        try checkScanGeometry(gc);
        const gw = try ModelWeights.loadFromGguf(a, ctx, gc, &gf, model_dir, .{
            .force_zero_copy = opts.force_zero_copy,
            .no_pack = opts.no_pack,
        });
        break :blk .{ .c = gc, .w = gw };
    } else blk: {
        const sc = try ModelConfig.load(a, model_dir);
        try checkScanGeometry(sc);
        const sw = try ModelWeights.loadEx(a, ctx, sc, model_dir, .{
            .force_zero_copy = opts.force_zero_copy,
            .no_pack = opts.no_pack,
        });
        break :blk .{ .c = sc, .w = sw };
    };
    const c = loaded.c;
    var w = loaded.w;
    errdefer w.deinit();

    var cache_path_opt: ?[]u8 = null;
    defer if (cache_path_opt) |cp| a.free(cp);
    if (os.getCacheDir(a)) |cdir| {
        defer a.free(cdir);
        var fname_buf: [96]u8 = undefined;
        if (std.fmt.bufPrint(&fname_buf, "pipelines_{x:0>4}_{x:0>4}_{x}.vkcache", .{
            ctx.caps.vendor_id,
            ctx.caps.device_id,
            ctx.caps.driver_version,
        })) |fname| {
            if (std.fs.path.join(a, &.{ cdir, fname })) |cp| {
                cache_path_opt = cp;
                ctx.loadPipelineCacheFile(cp);
            } else |_| {}
        } else |_| {}
    } else |_| {}

    var p_owner = owner.Transfer(Pipelines).init(try Pipelines.compile(a, ctx, c, &w, opts.force_simd, opts.tap_layers.len > 0));
    errdefer p_owner.deinitIfOwned();
    const p = p_owner.ptr();
    if (cache_path_opt) |cp| ctx.savePipelineCacheFile(cp);

    const max_context: u32 = if (opts.max_context == 0) 8192 else opts.max_context;
    const max_rows: u32 = @max(@as(u32, 1), if (opts.max_prefill_chunk == 0) 256 else opts.max_prefill_chunk);

    var has_any_wmma = (p.gemm_wmma_f16_nt != null or p.gemm_wmma_bf16 != null or p.gemm_wmma_qk4 != null or p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null or p.gemm_wmma_128x64_qk4_256_k64_v4 != null);
    for (0..3) |gi| {
        for (0..2) |bi| {
            if (p.gemm_wmma_q4[gi][bi] != null or p.gemm_wmma_q8[gi][bi] != null) has_any_wmma = true;
        }
    }

    const use_m16_v4 = useM16V4(os.getEnv("VULKAN_TF_M16_V4"), p.gemm_wmma_qk4_m16_v4 != null);
    const use_dense128_v4 = useDense128V4(os.getEnv("VULKAN_TF_DENSE128_V4"), p.gemm_wmma_128x64_qk4_256_k64_v4 != null);

    var m = Model{
        .a = a,
        .ctx = ctx,
        .c = c,
        .w = w,
        .p = p_owner.move(),
        .max_context = max_context,
        .max_rows = max_rows,
        .use_wmma = has_any_wmma,
        .use_m16_v4 = use_m16_v4,
        .use_dense128_v4 = use_dense128_v4,
    };
    errdefer {
        m.freeScratch();
        m.p.deinit();
    }

    const layout = try computeScratchLayout(c, m.w.layers, max_rows, max_context);

    m.tokens_buf = try m.allocHostScratch(layout.tokens_bytes);
    m.out_tok_buf = try m.allocHostScratch(layout.out_tok_bytes);
    m.h_buf = try m.allocDevScratch(layout.hidden_bytes);
    m.normed_buf = try m.allocDevScratch(layout.hidden_bytes);
    m.delta_buf = try m.allocDevScratch(layout.hidden_bytes);
    m.act_buf = try m.allocDevScratch(layout.act_bytes);

    const n_full = c.numFullLayers();
    if (n_full > 0) {
        m.q_buf = try m.allocDevScratch(layout.q_bytes);
        m.k_buf = try m.allocDevScratch(layout.kv_tmp_bytes);
        m.v_buf = try m.allocDevScratch(layout.kv_tmp_bytes);
        m.kv_layer_stride = layout.kv_layer_stride;
        m.k_cache_buf = try m.allocDevScratch(layout.kv_cache_bytes);
        m.v_cache_buf = try m.allocDevScratch(layout.kv_cache_bytes);
        if (c.arch == .ergo) {
            m.ergo_qkv_buf = try m.allocDevScratch(layout.ergo_qkv_bytes);
        }
    }

    if (c.use_mla and n_full > 0) {
        if (c.q_lora_rank > 0) {
            m.mla_q_raw_buf = try m.allocDevScratch(layout.mla_q_lora_bytes);
            m.mla_q_norm_buf = try m.allocDevScratch(layout.mla_q_lora_bytes);
        }
        m.mla_kv_a_buf = try m.allocDevScratch(layout.mla_kv_a_bytes);
        m.mla_kv_lat_buf = try m.allocDevScratch(layout.mla_kv_lat_bytes);
        m.mla_kpe_buf = try m.allocDevScratch(layout.mla_kpe_bytes);
        m.mla_kv_b_buf = try m.allocDevScratch(layout.mla_kv_b_bytes);
    }

    const n_lin = c.numLinearLayers();
    if (n_lin > 0) {
        m.gdn_qkv_buf = try m.allocDevScratch(layout.gdn_qkv_bytes);
        m.gdn_qkv_conv_buf = try m.allocDevScratch(layout.gdn_qkv_bytes);
        m.gdn_z_buf = try m.allocDevScratch(layout.gdn_val_bytes);
        m.gdn_a_buf = try m.allocDevScratch(layout.gdn_ab_bytes);
        m.gdn_b_buf = try m.allocDevScratch(layout.gdn_ab_bytes);
        m.gdn_scan_out_buf = try m.allocDevScratch(layout.gdn_val_bytes);
        m.gdn_conv_stride = layout.gdn_conv_stride;
        m.gdn_state_stride = layout.gdn_state_stride;
        m.gdn_conv_buf = try m.allocDevScratch(layout.gdn_conv_bytes);
        m.gdn_state_buf = try m.allocDevScratch(layout.gdn_state_bytes);
    }

    const n_mamba = c.numMambaLayers();
    if (n_mamba > 0) {
        m.mamba_in_buf = try m.allocDevScratch(layout.mamba_in_bytes);
        m.mamba_conv_out_buf = try m.allocDevScratch(layout.mamba_conv_out_bytes);
        m.mamba_conv_stride = layout.mamba_conv_stride;
        m.mamba_ssm_stride = layout.mamba_ssm_stride;
        m.mamba_conv_state_buf = try m.allocDevScratch(layout.mamba_conv_state_bytes);
        m.mamba_ssm_state_buf = try m.allocDevScratch(layout.mamba_ssm_state_bytes);
    }

    const n_sc = c.numShortConvLayers();
    if (n_sc > 0) {
        m.short_conv_in_buf = try m.allocDevScratch(layout.short_conv_in_bytes);
        m.short_conv_stride = layout.short_conv_stride;
        m.short_conv_state_buf = try m.allocDevScratch(layout.short_conv_state_bytes);
    }

    m.mlp_gate_buf = try m.allocDevScratch(layout.mlp_gate_bytes);
    m.mlp_up_buf = try m.allocDevScratch(layout.mlp_up_bytes);

    if (layout.has_moe_any) {
        m.moe_logits_buf = try m.allocDevScratch(layout.moe_logits_bytes);
        m.moe_ids_buf = try m.allocDevScratch(layout.moe_ids_bytes);
        m.moe_weights_buf = try m.allocDevScratch(layout.moe_ids_bytes);
        m.moe_gate_buf = try m.allocDevScratch(layout.moe_gate_bytes);
        if (layout.has_swiglu_moe) m.moe_up_buf = try m.allocDevScratch(layout.moe_gate_bytes);
        m.moe_act_buf = try m.allocDevScratch(layout.moe_gate_bytes);
        m.moe_out_buf = try m.allocDevScratch(layout.moe_out_bytes);
        if (layout.has_shared_moe) {
            m.moe_shared_out_buf = try m.allocDevScratch(layout.hidden_bytes);
            m.moe_shared_gate_buf = try m.allocDevScratch(layout.moe_shared_gate_bytes);
        }
    }

    if (m.p.f32_to_f16 != null or m.p.f32_to_bf16 != null) {
        m.x_f16_buf = try m.allocDevScratch(layout.x_f16_bytes);
    }
    if (m.p.splitk_reduce != null) {
        m.splitk_buf = try m.allocDevScratch(16 * 1024 * 1024);
    }
    if (m.p.fwht128 != null) {
        m.tfq3_xrot_buf = try m.allocDevScratch(layout.tfq3_xrot_bytes);
    }

    m.logits_buf = try m.allocScratch(layout.logits_bytes);
    m.host_logits = try a.alloc(f32, c.vocab_size);

    if (opts.tap_layers.len > 0) {
        try m.enableTaps(opts.tap_layers);
    }

    try m.reset();
    return m;
}

test "GDN key heads past 128 lanes and scan conv widths other than 4 refuse before any weight loads" {
    var c = std.mem.zeroInit(ModelConfig, .{
        .hidden_size = 2048,
        .intermediate_size = 6144,
        .num_layers = 4,
        .vocab_size = 1000,
        .num_heads = 16,
        .num_kv_heads = 2,
        .head_dim = 256,
        .gdn_k_heads = 16,
        .gdn_v_heads = 32,
        .rms_eps = 1e-6,
        .rope_dims = 64,
        .rope_theta = 1e7,
    });
    c.layer_kinds[3] = .full;
    try checkScanGeometry(c);
    c.gdn_k_dim = 64;
    try checkScanGeometry(c);
    c.gdn_k_dim = 192;
    try std.testing.expectError(error.UnsupportedScanGeometry, checkScanGeometry(c));
    c.gdn_k_dim = 256;
    try std.testing.expectError(error.UnsupportedScanGeometry, checkScanGeometry(c));
    c.gdn_k_dim = 128;
    for ([_]usize{ 2, 3, 5 }) |width| {
        c.conv_kernel = width;
        try std.testing.expectError(error.UnsupportedScanGeometry, checkScanGeometry(c));
    }
    for (c.layer_kinds[0..c.num_layers]) |*kind| kind.* = .full;
    try checkScanGeometry(c);
    c.layer_kinds[1] = .mamba;
    try std.testing.expectError(error.UnsupportedScanGeometry, checkScanGeometry(c));
    c.conv_kernel = 4;
    try checkScanGeometry(c);
}
