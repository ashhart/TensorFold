//! A model's load: weights, buffers, caches and pipelines for its config and options.
const model = @import("model.zig");
const gguf = @import("gguf.zig");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const owner = @import("pipeline_owner.zig");
const std = @import("std");
const Model = model.Model;
const ModelConfig = model.ModelConfig;
const ModelWeights = model.ModelWeights;
const Options = model.Options;
const Pipelines = model.Pipelines;
const align256 = model.align256;
const useDense128V4 = model.useDense128V4;
const useM16V4 = model.useM16V4;

pub fn init(a: std.mem.Allocator, ctx: *gpu.Context, model_dir: []const u8, opts: Options) !Model {
    const loaded: struct { c: ModelConfig, w: ModelWeights } = if (gguf.isGgufPath(model_dir)) blk: {
        var gf = try gguf.GgufFile.open(a, model_dir);
        defer gf.close();
        const gc = try ModelConfig.loadFromGguf(a, &gf);
        const gw = try ModelWeights.loadFromGguf(a, ctx, gc, &gf, model_dir, .{
            .force_zero_copy = opts.force_zero_copy,
            .no_pack = opts.no_pack,
        });
        break :blk .{ .c = gc, .w = gw };
    } else blk: {
        const sc = try ModelConfig.load(a, model_dir);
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

    const mr: usize = max_rows;
    const h: usize = c.hidden_size;
    const inter: usize = @max(c.intermediate_size, @max(c.moe_shared_intermediate_size, 1));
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

    m.tokens_buf = try m.allocHostScratch(mr * 4);
    m.out_tok_buf = try m.allocHostScratch(@max(mr * 4, 64));
    m.h_buf = try m.allocDevScratch(mr * h * 4);
    m.normed_buf = try m.allocDevScratch(mr * h * 4);
    m.delta_buf = try m.allocDevScratch(mr * h * 4);
    m.act_buf = try m.allocDevScratch(mr * max_act_dim * 4);

    const n_full = c.numFullLayers();
    if (n_full > 0) {
        m.q_buf = try m.allocDevScratch(mr * max_q_out * 4);
        m.k_buf = try m.allocDevScratch(mr * max_kv_out * 4);
        m.v_buf = try m.allocDevScratch(mr * max_kv_out * 4);
        m.kv_layer_stride = align256(@as(usize, max_context) * max_kv_out * 2);
        m.k_cache_buf = try m.allocDevScratch(n_full * m.kv_layer_stride);
        m.v_cache_buf = try m.allocDevScratch(n_full * m.kv_layer_stride);
        if (c.arch == .ergo) {
            const qkv_w = (c.num_heads + 2 * c.num_kv_heads) * c.head_dim;
            m.ergo_qkv_buf = try m.allocDevScratch(mr * qkv_w * 4);
        }
    }

    if (c.use_mla and n_full > 0) {
        if (c.q_lora_rank > 0) {
            m.mla_q_raw_buf = try m.allocDevScratch(mr * c.q_lora_rank * 4);
            m.mla_q_norm_buf = try m.allocDevScratch(mr * c.q_lora_rank * 4);
        }
        m.mla_kv_a_buf = try m.allocDevScratch(mr * c.mlaKvAOut() * 4);
        m.mla_kv_lat_buf = try m.allocDevScratch(mr * c.kv_lora_rank * 4);
        m.mla_kpe_buf = try m.allocDevScratch(mr * c.qk_rope_head_dim * 4);
        m.mla_kv_b_buf = try m.allocDevScratch(mr * c.mlaKvBOut() * 4);
    }

    const n_lin = c.numLinearLayers();
    if (n_lin > 0) {
        m.gdn_qkv_buf = try m.allocDevScratch(mr * gdn_qkv * 4);
        m.gdn_qkv_conv_buf = try m.allocDevScratch(mr * gdn_qkv * 4);
        m.gdn_z_buf = try m.allocDevScratch(mr * gdn_val * 4);
        m.gdn_a_buf = try m.allocDevScratch(mr * c.gdn_v_heads * 4);
        m.gdn_b_buf = try m.allocDevScratch(mr * c.gdn_v_heads * 4);
        m.gdn_scan_out_buf = try m.allocDevScratch(mr * gdn_val * 4);
        m.gdn_conv_stride = align256(3 * gdn_qkv * 4);
        m.gdn_state_stride = align256(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim * 4);
        m.gdn_conv_buf = try m.allocDevScratch(n_lin * m.gdn_conv_stride);
        m.gdn_state_buf = try m.allocDevScratch(n_lin * m.gdn_state_stride);
    }

    const n_mamba = c.numMambaLayers();
    if (n_mamba > 0) {
        const conv_dim = c.mambaConvDim();
        m.mamba_in_buf = try m.allocDevScratch(mr * c.mambaInProjOut() * 4);
        m.mamba_conv_out_buf = try m.allocDevScratch(mr * conv_dim * 4);
        m.mamba_conv_stride = align256(3 * conv_dim * 4);
        m.mamba_ssm_stride = align256(c.mamba_num_heads * c.mamba_head_dim * c.ssm_state_size * 4);
        m.mamba_conv_state_buf = try m.allocDevScratch(n_mamba * m.mamba_conv_stride);
        m.mamba_ssm_state_buf = try m.allocDevScratch(n_mamba * m.mamba_ssm_stride);
    }

    const n_sc = c.numShortConvLayers();
    if (n_sc > 0) {
        m.short_conv_in_buf = try m.allocDevScratch(mr * 3 * h * 4);
        m.short_conv_stride = align256(@max(@as(usize, 1), c.conv_l_cache -| 1) * h * 4);
        m.short_conv_state_buf = try m.allocDevScratch(n_sc * m.short_conv_stride);
    }

    var has_fused_gu = false;
    var has_moe_any = false;
    var has_swiglu_moe = false;
    var has_shared_moe = false;
    for (m.w.layers) |lw| {
        if (lw.gate_up_proj != null) has_fused_gu = true;
        if (lw.is_moe or lw.kind == .moe) {
            has_moe_any = true;
            if (lw.moe.up != null) has_swiglu_moe = true;
            if (lw.moe.has_shared) has_shared_moe = true;
        }
    }
    const mlp_up_dim = @max(inter, c.moe_shared_intermediate_size);
    m.mlp_gate_buf = try m.allocDevScratch(mr * inter * (if (has_fused_gu) @as(usize, 2) else 1) * 4);
    m.mlp_up_buf = try m.allocDevScratch(mr * mlp_up_dim * 4);

    if (has_moe_any) {
        const n_exp = @max(c.n_routed_experts, 1);
        const top_k = @max(c.num_experts_per_tok, 1);
        const moe_i = @max(c.moe_intermediate_size, 1);
        m.moe_logits_buf = try m.allocDevScratch(mr * n_exp * 4);
        m.moe_ids_buf = try m.allocDevScratch(mr * top_k * 4);
        m.moe_weights_buf = try m.allocDevScratch(mr * top_k * 4);
        m.moe_gate_buf = try m.allocDevScratch(mr * top_k * moe_i * 4);
        if (has_swiglu_moe) m.moe_up_buf = try m.allocDevScratch(mr * top_k * moe_i * 4);
        m.moe_act_buf = try m.allocDevScratch(mr * top_k * moe_i * 4);
        m.moe_out_buf = try m.allocDevScratch(mr * top_k * h * 4);
        if (has_shared_moe) {
            m.moe_shared_out_buf = try m.allocDevScratch(mr * h * 4);
            m.moe_shared_gate_buf = try m.allocDevScratch(mr * 4);
        }
    }

    const max_k_dim = @max(@max(h, max_act_dim), @max(c.q_lora_rank, c.kv_lora_rank));
    if (m.p.f32_to_f16 != null or m.p.f32_to_bf16 != null) {
        m.x_f16_buf = try m.allocDevScratch(mr * max_k_dim * 2);
    }
    if (m.p.splitk_reduce != null) {
        m.splitk_buf = try m.allocDevScratch(16 * 1024 * 1024);
    }
    if (m.p.fwht128 != null) {
        m.tfq3_xrot_buf = try m.allocDevScratch(mr * max_k_dim * 4);
    }

    m.logits_buf = try m.allocScratch(c.vocab_size * 4);
    m.host_logits = try a.alloc(f32, c.vocab_size);

    if (opts.tap_layers.len > 0) {
        try m.enableTaps(opts.tap_layers);
    }

    try m.reset();
    return m;
}
