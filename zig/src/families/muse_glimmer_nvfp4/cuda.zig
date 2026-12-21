//! Muse Glimmer 1.5 (30B NVFP4) on TensorFold's CUDA dense engine:
//! - 52 dense layers, 3:1 SWA (window=2048, NEOX RoPE) / Global (NoPE), 16:1 GQA (32Q/2KV, d=128)
//! - Scaleless RMSNorm on W4A16_NVFP4 embed_tokens (raw for DFlash-2)
//! - 4 Centered RMSNorms/layer (pre eps=1e-5, post eps=1e-8), weightless FP32 QK-norm (q * 3.87), sigmoid attn gate
//! - NVFP4 prefill via prompt16 (incl. fused lean SwiGLU) + qmmf.Lane decode/verify
//! - Output multiplier + tanh softcap=20.0 on untied W4A16_NVFP4 lm_head
//! - W4A16_NVFP4 DFlash-2 drafter over post-layer taps [1, 13, 25, 37, 49]
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const cfg = @import("config.zig");
const weights = @import("weights.zig");
const df2 = @import("dflash2.zig");
const vision = @import("vision.zig");

const R = @This();
const P = *const dense.Pass(R);
const N = dense.Native(R);

pub const native = struct {
    pub const model_type = N.model_type;
    pub const cuda_also_model_types: []const []const u8 = &.{"muse_glimmer_text"};
    pub const formats = N.formats;
    pub const default_context = N.default_context;
    pub const max_segments = N.max_segments;
    pub const prompt_rows = N.prompt_rows;
    pub const window_rows = N.window_rows;
    pub const explains_open = N.explains_open;
    pub const takes_drafter = N.takes_drafter;
    pub const OpenedDrafter = N.OpenedDrafter;
    pub const openDrafter = N.openDrafter;
    pub const reasoning = N.reasoning;
    pub const Options = N.Options;
    pub const Loaded = N.Loaded;
    pub const Room = N.Room;
    pub const open = N.open;
    pub const default_image_tokens = N.default_image_tokens;
    pub const visionBytes = N.visionBytes;
    pub const textWeightBytes = N.textWeightBytes;
    pub const attach = N.attach;
    pub const fits = N.fits;
    pub const ledgerPool = N.ledgerPool;
    pub const explain = N.explain;
    pub const trained_context: i64 = 1048576;

    const States = dense.backend.Dense(R).Snapshots;
    pub const snap_bytes = States.bytes;
    pub const snap_save = States.saveOpaque;
    pub const snap_restore = States.restoreOpaque;
    pub const snap_drop = States.dropOpaque;
    pub const kept_view = States.View;
};

pub const keeps_copied_prefixes = true;
pub const prompt_tap_reach: usize = 2048;
pub const name = "Muse-Glimmer-1.5-30B";
pub const model_type = "muse_glimmer";
pub const formats: []const []const u8 = &.{ "modelopt-mixed", "modelopt-nvfp4" };
pub const default_context: i64 = 131072;
pub const reasoning = true;
pub const Weights = weights.Weights;
pub const Tower = vision.Tower;
pub const Drafter = df2.Drafter(R);
pub const load = weights.load;
pub const weightBytes = weights.weightBytes;

fn kvFp8Enabled() bool {
    if (std.c.getenv("TF_MG_KV_FP8")) |v| {
        const s = std.mem.span(v);
        return !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false"));
    }
    return true;
}

pub const Kernels = struct {
    mod: cuda.Module,
    prompt: cuda.nvfp4.Prompt,
    prefill_v2: ?cuda.nvfp4_prefill.Set,
    sm12x_fp4: bool,
    sms: usize,
    embed_fn: cuda.Function,
    embed_bf16_fn: cuda.Function,
    rmsnorm_fn: cuda.Function,
    rmsnorm_quant4_dyn_fn: cuda.Function,
    postnorm_add_fn: cuda.Function,
    postnorm_add_rmsnorm_fn: cuda.Function,
    postnorm_add_rmsnorm_quant4_fn: cuda.Function,
    postnorm_add_rmsnorm_quant4_dyn_fn: cuda.Function,
    quant4_dyn_bf16_fn: cuda.Function,
    qk_norm_rope_fn: cuda.Function,
    qk_norm_rope_paged_prefill_fn: cuda.Function,
    qk_norm_rope_paged_decode_fn: cuda.Function,
    attn_gate_fn: cuda.Function,
    silu_fn: cuda.Function,
    softcap_f32_fn: cuda.Function,
    swa_chunk_fn: cuda.Function,
    swa_merge_fn: cuda.Function,
    swa_prefill_fn: cuda.Function,
    swa_prefill_fp8kv_fn: cuda.Function,
    unpack_kv_bf16_fn: cuda.Function,
    pack_kv_bf16_sw_fn: cuda.Function,
    attn_bf16_tma_w8_global_fn: cuda.Function,
    attn_bf16_tma_w8_swa_fn: cuda.Function,
    attn_bf16_tma_w4_global_fn: cuda.Function,
    attn_bf16_tma_w4_swa_fn: cuda.Function,
    kv_fp8: bool,
    tree_attn_chunk_fn: cuda.Function,
    tree_attn_tc_fn: cuda.Function,
    compact_kv_fn: cuda.Function,
    nvfp4_swiglu_quant4_fn: cuda.Function,
    nvfp4_swiglu_quant4_tma_fn: cuda.Function,
    nvfp4_gemm_bf16_fn: cuda.Function,
    nvfp4_gemm_bf16_tma_fn: cuda.Function,
    nvfp4_gemm_bf16_tma_256_fn: cuda.Function,
    nvfp4_gemm_many_bf16_dyn_fn: cuda.Function,
    nvfp4_gemm_many_bf16_dyn_tma_fn: cuda.Function,
    qmmf_to_mma4_fn: cuda.Function,
    prefill_tma: bool,
    w4a16_qkvg_prefill_fn: cuda.Function,
    w4a16_qkvg_prefill_f16_fn: cuda.Function,
    w4a16_decode_many: [3]cuda.Function,
    w4a16_decode_many_mma4: [3]cuda.Function,
    w4a16_decode_many_bn64: [2]cuda.Function,
    w4a16_decode_many_bn64_mma4: [2]cuda.Function,
    w4a16_decode_many_f16: [3]cuda.Function,
    w4a16_decode_many_f16_mma4: [3]cuda.Function,
    w4a16_decode_many64_bn32_f16: cuda.Function,
    w4a16_decode_many64_s4_f16_mma4: cuda.Function,
    w4a16_decode_many32_bn128_w8_f16_mma4: cuda.Function,
    w4a16_decode_f32: [3]cuda.Function,
    w4a16_head_softcap: [3]cuda.Function,
    w4a16_head_softcap_f16: [3]cuda.Function,
    w4a16_head_softcap32_bn128_w8_f16: cuda.Function,
    bf16_to_nvfp4_raw_fn: cuda.Function,
    bf16_to_fp8_raw_fn: cuda.Function,
    bf16_to_f16_fn: cuda.Function,
    fast_decode: bool,
    decode_f16: bool,
    df2_conv_fn: cuda.Function,
    df2_rope_fn: cuda.Function,
    df2_ring_attn_fn: cuda.Function,
    df2_softcap_topk16_fn: cuda.Function,
    df2_topk_split_fn: cuda.Function,
    df2_topk_merge_fn: cuda.Function,
    df2_gather_succ_fn: cuda.Function,
    df2_select_tree_fn: cuda.Function,
    df2_build_head1bit_mean_fn: cuda.Function,
    df2_build_head1bit_pack_fn: cuda.Function,
    df2_quant_h_nvfp4_fn: cuda.Function,
    df2_head_screen_fn: [3]cuda.Function,
    df2_shortlist_hist_fn: cuda.Function,
    df2_shortlist_mark_fn: cuda.Function,
    df2_shortlist_compact_fn: cuda.Function,
    df2_head_exact_shortlist_fn: [3]cuda.Function,
    df2_topk_shortlist_fn: cuda.Function,
    logits_f32: cuda.DeviceBuffer, // [round_rows, 202048] f32 for exact pre-softcap logits
    head_nonfinite: cuda.DeviceBuffer, // [64] u32 fused nonfinite flags written by w4a16_head_softcap

    pub fn load(ctx: *const cuda.Context) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(ctx.d, cuda.kernels.muse_glimmer);
        errdefer mod.unload();
        var prompt = try cuda.nvfp4.Prompt.load(ctx.d);
        errdefer prompt.unload();
        const prefill_v2 = cuda.nvfp4_prefill.loadOn(&prompt, true, false) catch null;
        var logits_f32 = try cuda.DeviceBuffer.alloc(ctx.d, dense.model.round_rows * 202048 * 4);
        errdefer logits_f32.free();
        var head_nonfinite = try cuda.DeviceBuffer.alloc(ctx.d, 256);
        errdefer head_nonfinite.free();
        const df2_ring_attn_fn = try mod.function("tf_mg_df2_ring_attn");
        try df2_ring_attn_fn.allowDynamicShared(2 * 32 * 16 * 16);
        const tree_attn_tc_fn = try mod.function("tf_mg_tree_attn_tc");
        try tree_attn_tc_fn.allowDynamicShared(2 * 32 * 16 * 16);
        const w4a16_qkvg_prefill_fn = try mod.function("tf_mg_w4a16_qkvg_prefill");
        try w4a16_qkvg_prefill_fn.allowDynamicShared(2 * (128 * 64 * 2 + 64 * 32 + 64 * 4) + 32);
        const w4a16_qkvg_prefill_f16_fn = try mod.function("tf_mg_w4a16_qkvg_prefill_f16");
        try w4a16_qkvg_prefill_f16_fn.allowDynamicShared(2 * 20992 + 32);
        const swa_prefill_fn = try mod.function("tf_mg_swa_prefill_tc");
        try swa_prefill_fn.allowDynamicShared(32768);
        const swa_prefill_fp8kv_fn = try mod.function("tf_mg_swa_prefill_tc_fp8kv");
        try swa_prefill_fp8kv_fn.allowDynamicShared(32768);
        const unpack_kv_bf16_fn = try mod.function("tf_mg_unpack_kv_bf16");
        const pack_kv_bf16_sw_fn = try mod.function("tf_mg_pack_kv_bf16_sw");
        const attn_bf16_tma_w8_global_fn = try mod.function("tf_mg_attn_bf16_tma_w8_global");
        try attn_bf16_tma_w8_global_fn.allowDynamicShared(65664);
        const attn_bf16_tma_w8_swa_fn = try mod.function("tf_mg_attn_bf16_tma_w8_swa");
        try attn_bf16_tma_w8_swa_fn.allowDynamicShared(65664);
        const attn_bf16_tma_w4_global_fn = try mod.function("tf_mg_attn_bf16_tma_w4_global");
        try attn_bf16_tma_w4_global_fn.allowDynamicShared(32896);
        const attn_bf16_tma_w4_swa_fn = try mod.function("tf_mg_attn_bf16_tma_w4_swa");
        try attn_bf16_tma_w4_swa_fn.allowDynamicShared(32896);
        const nvfp4_gemm_bf16_fn = try mod.function("tf_mg_nvfp4_gemm_bf16");
        const decode_smem = [3]u32{ 17408, 34816, 38400 };
        const decode_bn64_smem = [2]u32{ 25600, 31488 };
        const many_names = [3][:0]const u8{ "tf_mg_w4a16_decode_many16", "tf_mg_w4a16_decode_many32", "tf_mg_w4a16_decode_many64" };
        const many_mma4_names = [3][:0]const u8{ "tf_mg_w4a16_decode_many16_mma4", "tf_mg_w4a16_decode_many32_mma4", "tf_mg_w4a16_decode_many64_mma4" };
        const many_bn64_names = [2][:0]const u8{ "tf_mg_w4a16_decode_many32_bn64", "tf_mg_w4a16_decode_many64_bn64" };
        const many_bn64_mma4_names = [2][:0]const u8{ "tf_mg_w4a16_decode_many32_bn64_mma4", "tf_mg_w4a16_decode_many64_bn64_mma4" };
        const many_f16_names = [3][:0]const u8{ "tf_mg_w4a16_decode_many16_f16", "tf_mg_w4a16_decode_many32_f16", "tf_mg_w4a16_decode_many64_f16" };
        const many_f16_mma4_names = [3][:0]const u8{ "tf_mg_w4a16_decode_many16_f16_mma4", "tf_mg_w4a16_decode_many32_f16_mma4", "tf_mg_w4a16_decode_many64_f16_mma4" };
        const f32_names = [3][:0]const u8{ "tf_mg_w4a16_decode_f32_16", "tf_mg_w4a16_decode_f32_32", "tf_mg_w4a16_decode_f32_64" };
        const head_names = [3][:0]const u8{ "tf_mg_w4a16_head_softcap16", "tf_mg_w4a16_head_softcap32", "tf_mg_w4a16_head_softcap64" };
        const head_f16_names = [3][:0]const u8{ "tf_mg_w4a16_head_softcap16_f16", "tf_mg_w4a16_head_softcap32_f16", "tf_mg_w4a16_head_softcap64_f16" };
        const head_f16_smem = [3]u32{ 17408, 25600, 31488 };
        var w4a16_decode_many: [3]cuda.Function = undefined;
        var w4a16_decode_many_mma4: [3]cuda.Function = undefined;
        var w4a16_decode_many_bn64: [2]cuda.Function = undefined;
        var w4a16_decode_many_bn64_mma4: [2]cuda.Function = undefined;
        var w4a16_decode_many_f16: [3]cuda.Function = undefined;
        var w4a16_decode_many_f16_mma4: [3]cuda.Function = undefined;
        var w4a16_decode_f32: [3]cuda.Function = undefined;
        var w4a16_head_softcap: [3]cuda.Function = undefined;
        var w4a16_head_softcap_f16: [3]cuda.Function = undefined;
        for (0..3) |bi| {
            w4a16_decode_many[bi] = try mod.function(many_names[bi]);
            try w4a16_decode_many[bi].allowDynamicShared(decode_smem[bi]);
            w4a16_decode_many_mma4[bi] = try mod.function(many_mma4_names[bi]);
            try w4a16_decode_many_mma4[bi].allowDynamicShared(decode_smem[bi]);
            w4a16_decode_many_f16[bi] = try mod.function(many_f16_names[bi]);
            try w4a16_decode_many_f16[bi].allowDynamicShared(head_f16_smem[bi]);
            w4a16_decode_many_f16_mma4[bi] = try mod.function(many_f16_mma4_names[bi]);
            try w4a16_decode_many_f16_mma4[bi].allowDynamicShared(head_f16_smem[bi]);
            w4a16_decode_f32[bi] = try mod.function(f32_names[bi]);
            try w4a16_decode_f32[bi].allowDynamicShared(decode_smem[bi]);
            w4a16_head_softcap[bi] = try mod.function(head_names[bi]);
            try w4a16_head_softcap[bi].allowDynamicShared(decode_smem[bi]);
            w4a16_head_softcap_f16[bi] = try mod.function(head_f16_names[bi]);
            try w4a16_head_softcap_f16[bi].allowDynamicShared(head_f16_smem[bi]);
        }
        for (0..2) |bi| {
            w4a16_decode_many_bn64[bi] = try mod.function(many_bn64_names[bi]);
            try w4a16_decode_many_bn64[bi].allowDynamicShared(decode_bn64_smem[bi]);
            w4a16_decode_many_bn64_mma4[bi] = try mod.function(many_bn64_mma4_names[bi]);
            try w4a16_decode_many_bn64_mma4[bi].allowDynamicShared(decode_bn64_smem[bi]);
        }
        const w4a16_decode_many64_bn32_f16 = try mod.function("tf_mg_w4a16_decode_many64_bn32_f16");
        try w4a16_decode_many64_bn32_f16.allowDynamicShared(28416);
        const w4a16_decode_many64_s4_f16_mma4 = try mod.function("tf_mg_w4a16_decode_many64_s4_f16_mma4");
        try w4a16_decode_many64_s4_f16_mma4.allowDynamicShared(41984);
        const w4a16_decode_many32_bn128_w8_f16_mma4 = try mod.function("tf_mg_w4a16_decode_many32_bn128_w8_f16_mma4");
        try w4a16_decode_many32_bn128_w8_f16_mma4.allowDynamicShared(34816);
        const w4a16_head_softcap32_bn128_w8_f16 = try mod.function("tf_mg_w4a16_head_softcap32_bn128_w8_f16");
        try w4a16_head_softcap32_bn128_w8_f16.allowDynamicShared(34816);
        const nvfp4_swiglu_quant4_tma_fn = try mod.function("tf_mg_nvfp4_swiglu_quant4_tma");
        const nvfp4_gemm_bf16_tma_fn = try mod.function("tf_mg_nvfp4_gemm_bf16_tma");
        const nvfp4_gemm_bf16_tma_256_fn = try mod.function("tf_mg_nvfp4_gemm_bf16_tma_256");
        try nvfp4_gemm_bf16_tma_256_fn.allowDynamicShared(89152);
        const nvfp4_gemm_many_bf16_dyn_tma_fn = try mod.function("tf_mg_nvfp4_gemm_many_bf16_dyn_tma");
        var fast_decode = true;
        if (std.c.getenv("TF_MG_FAST_DECODE")) |v| {
            const s = std.mem.span(v);
            fast_decode = !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false"));
        }
        var decode_f16 = true;
        if (std.c.getenv("TF_MG_DECODE_F16")) |v| {
            const s = std.mem.span(v);
            decode_f16 = !(std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false"));
        }
        var prefill_tma = (prompt.capability == 120 or prompt.capability == 121) and ctx.d.tensor_map_encode_tiled != null;
        if (std.c.getenv("TF_MG_PREFILL_TMA")) |v| {
            const s = std.mem.span(v);
            if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) prefill_tma = false;
        }
        const kv_fp8 = kvFp8Enabled();
        std.log.info("muse_glimmer_nvfp4: paged KV cache = {s} ({d} B/plane)", .{
            if (kv_fp8) "fp8-e4m3 (per-32)" else "bf16",
            if (kv_fp8) @as(usize, 272) else @as(usize, 512),
        });
        return .{
            .mod = mod,
            .prompt = prompt,
            .prefill_v2 = prefill_v2,
            .sm12x_fp4 = prompt.capability == 120 or prompt.capability == 121,
            .sms = prompt.sms,
            .embed_fn = try mod.function("tf_mg_embed_nvfp4"),
            .embed_bf16_fn = try mod.function("tf_mg_embed_bf16"),
            .rmsnorm_fn = try mod.function("tf_mg_rmsnorm"),
            .rmsnorm_quant4_dyn_fn = try mod.function("tf_mg_rmsnorm_quant4_dyn"),
            .postnorm_add_fn = try mod.function("tf_mg_postnorm_add"),
            .postnorm_add_rmsnorm_fn = try mod.function("tf_mg_postnorm_add_rmsnorm"),
            .postnorm_add_rmsnorm_quant4_fn = try mod.function("tf_mg_postnorm_add_rmsnorm_quant4"),
            .postnorm_add_rmsnorm_quant4_dyn_fn = try mod.function("tf_mg_postnorm_add_rmsnorm_quant4_dyn"),
            .quant4_dyn_bf16_fn = try mod.function("tf_mg_quant4_dyn_bf16"),
            .qk_norm_rope_fn = try mod.function("tf_mg_qk_norm_rope_pack"),
            .qk_norm_rope_paged_prefill_fn = try mod.function("tf_mg_qk_norm_rope_paged_prefill"),
            .qk_norm_rope_paged_decode_fn = try mod.function("tf_mg_qk_norm_rope_paged_decode"),
            .attn_gate_fn = try mod.function("tf_mg_attn_gate"),
            .silu_fn = try mod.function("tf_mg_silu_mul2"),
            .softcap_f32_fn = try mod.function("tf_mg_softcap_f32_to_bf16"),
            .swa_chunk_fn = try mod.function("tf_mg_swa_chunk"),
            .swa_merge_fn = try mod.function("tf_mg_swa_merge"),
            .swa_prefill_fn = swa_prefill_fn,
            .swa_prefill_fp8kv_fn = swa_prefill_fp8kv_fn,
            .unpack_kv_bf16_fn = unpack_kv_bf16_fn,
            .pack_kv_bf16_sw_fn = pack_kv_bf16_sw_fn,
            .attn_bf16_tma_w8_global_fn = attn_bf16_tma_w8_global_fn,
            .attn_bf16_tma_w8_swa_fn = attn_bf16_tma_w8_swa_fn,
            .attn_bf16_tma_w4_global_fn = attn_bf16_tma_w4_global_fn,
            .attn_bf16_tma_w4_swa_fn = attn_bf16_tma_w4_swa_fn,
            .kv_fp8 = kv_fp8,
            .tree_attn_chunk_fn = try mod.function("tf_mg_tree_attn_chunk"),
            .tree_attn_tc_fn = tree_attn_tc_fn,
            .compact_kv_fn = try mod.function("tf_mg_compact_kv"),
            .nvfp4_swiglu_quant4_fn = try mod.function("tf_mg_nvfp4_swiglu_quant4"),
            .nvfp4_swiglu_quant4_tma_fn = nvfp4_swiglu_quant4_tma_fn,
            .nvfp4_gemm_bf16_fn = nvfp4_gemm_bf16_fn,
            .nvfp4_gemm_bf16_tma_fn = nvfp4_gemm_bf16_tma_fn,
            .nvfp4_gemm_bf16_tma_256_fn = nvfp4_gemm_bf16_tma_256_fn,
            .nvfp4_gemm_many_bf16_dyn_fn = try mod.function("tf_mg_nvfp4_gemm_many_bf16_dyn"),
            .nvfp4_gemm_many_bf16_dyn_tma_fn = nvfp4_gemm_many_bf16_dyn_tma_fn,
            .qmmf_to_mma4_fn = try mod.function("tf_mg_qmmf_to_mma4_inplace"),
            .prefill_tma = prefill_tma,
            .w4a16_qkvg_prefill_fn = w4a16_qkvg_prefill_fn,
            .w4a16_qkvg_prefill_f16_fn = w4a16_qkvg_prefill_f16_fn,
            .w4a16_decode_many = w4a16_decode_many,
            .w4a16_decode_many_mma4 = w4a16_decode_many_mma4,
            .w4a16_decode_many_bn64 = w4a16_decode_many_bn64,
            .w4a16_decode_many_bn64_mma4 = w4a16_decode_many_bn64_mma4,
            .w4a16_decode_many_f16 = w4a16_decode_many_f16,
            .w4a16_decode_many_f16_mma4 = w4a16_decode_many_f16_mma4,
            .w4a16_decode_many64_bn32_f16 = w4a16_decode_many64_bn32_f16,
            .w4a16_decode_many64_s4_f16_mma4 = w4a16_decode_many64_s4_f16_mma4,
            .w4a16_decode_many32_bn128_w8_f16_mma4 = w4a16_decode_many32_bn128_w8_f16_mma4,
            .w4a16_decode_f32 = w4a16_decode_f32,
            .w4a16_head_softcap = w4a16_head_softcap,
            .w4a16_head_softcap_f16 = w4a16_head_softcap_f16,
            .w4a16_head_softcap32_bn128_w8_f16 = w4a16_head_softcap32_bn128_w8_f16,
            .bf16_to_nvfp4_raw_fn = try mod.function("tf_mg_bf16_to_nvfp4_raw"),
            .bf16_to_fp8_raw_fn = try mod.function("tf_mg_bf16_to_fp8_raw"),
            .bf16_to_f16_fn = try mod.function("tf_mg_bf16_to_f16"),
            .fast_decode = fast_decode,
            .decode_f16 = decode_f16,
            .df2_conv_fn = try mod.function("tf_mg_df2_conv"),
            .df2_rope_fn = try mod.function("tf_mg_df2_rope"),
            .df2_ring_attn_fn = df2_ring_attn_fn,
            .df2_softcap_topk16_fn = try mod.function("tf_mg_df2_softcap_topk16"),
            .df2_topk_split_fn = try mod.function("tf_mg_df2_topk_split"),
            .df2_topk_merge_fn = try mod.function("tf_mg_df2_topk_merge"),
            .df2_gather_succ_fn = try mod.function("tf_mg_df2_gather_succ"),
            .df2_select_tree_fn = try mod.function("tf_mg_df2_select_tree"),
            .df2_build_head1bit_mean_fn = try mod.function("tf_mg_df2_build_head1bit_mean"),
            .df2_build_head1bit_pack_fn = try mod.function("tf_mg_df2_build_head1bit_pack"),
            .df2_quant_h_nvfp4_fn = try mod.function("tf_mg_df2_quant_h_nvfp4"),
            .df2_head_screen_fn = .{ try mod.function("tf_mg_df2_head_screen16"), try mod.function("tf_mg_df2_head_screen32"), try mod.function("tf_mg_df2_head_screen64") },
            .df2_shortlist_hist_fn = try mod.function("tf_mg_df2_shortlist_hist"),
            .df2_shortlist_mark_fn = try mod.function("tf_mg_df2_shortlist_mark"),
            .df2_shortlist_compact_fn = try mod.function("tf_mg_df2_shortlist_compact"),
            .df2_head_exact_shortlist_fn = .{ try mod.function("tf_mg_df2_head_exact_shortlist16"), try mod.function("tf_mg_df2_head_exact_shortlist32"), try mod.function("tf_mg_df2_head_exact_shortlist64") },
            .df2_topk_shortlist_fn = try mod.function("tf_mg_df2_topk_shortlist"),
            .logits_f32 = logits_f32,
            .head_nonfinite = head_nonfinite,
        };
    }

    pub fn deinit(k: *Kernels) void {
        k.head_nonfinite.free();
        k.logits_f32.free();
        k.prompt.unload();
        k.mod.unload();
    }
};

fn go(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: usize, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{
        .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) },
        .block = .{ .x = @intCast(block) },
    }, s, a);
}

pub fn geometry(a: std.mem.Allocator, io: std.Io, dir: []const u8) !dense.Geometry {
    const c = try cfg.read(a, io, dir);
    const split_swa = c.swa_layers > 0 and c.swa_layers < c.layers and c.sliding_window > 0;
    return .{
        .hidden = c.hidden,
        .layers = c.layers,
        .heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .vocab = c.vocab,
        .eps = c.rms_norm_eps,
        .context = c.max_context,
        .acc = c.qWidth() + 2 * c.kvWidth(),
        .wide = 2 * c.intermediate,
        .mid = c.intermediate,
        .theta = c.rope_theta,
        .kv_row_elems = if (kvFp8Enabled()) c.kv_heads * 68 else 0,
        .swa_layers = if (split_swa) c.swa_layers else 0,
        .swa_window = if (split_swa) c.sliding_window else 0,
    };
}

const KvBinding = struct {
    kc: u64,
    vc: u64,
    ps: usize,
    is_swa: bool,
};

fn kvBinding(m: *const dense.model.Model, c: cfg.Config, layer_idx: usize) KvBinding {
    if (m.g.swa_layers > 0 and c.is_sliding[layer_idx]) {
        const idx = c.kv_layer_idx[layer_idx];
        return .{ .kc = m.swaCache(idx, false), .vc = m.swaCache(idx, true), .ps = m.swaPageElems(), .is_swa = true };
    }
    const idx = if (m.g.swa_layers > 0) c.kv_layer_idx[layer_idx] else layer_idx;
    return .{ .kc = m.cache(idx, false), .vc = m.cache(idx, true), .ps = m.pageElems(), .is_swa = false };
}

fn kvTable(m: *const dense.model.Model, slot: usize, is_swa: bool) u64 {
    return if (is_swa) m.swaTableOf(slot) else m.tableOf(slot);
}

/// Target embedding lookup: W4A16_NVFP4 or BF16 + scaleless RMSNorm (eps=1e-5) + zero head_nonfinite flags.
pub fn embed(p: P) !void {
    const c = p.w.cfg;
    var a: cuda.Args = .{};
    a.add(p.m.s.ids);
    if (p.w.embed.bf16 != 0) {
        a.add(p.w.embed.bf16);
        a.add(p.m.s.h);
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, 1)); // apply_norm = 1
        a.add(c.rms_norm_eps);
        a.add(if (!p.prompt) p.own.head_nonfinite.ptr else @as(u64, 0));
        try go(p.own.embed_bf16_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
    } else {
        a.add(p.w.embed.codes);
        a.add(p.w.embed.scales);
        a.add(p.w.embed.global);
        a.add(p.m.s.h);
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, 1)); // apply_norm = 1
        a.add(c.rms_norm_eps);
        a.add(if (!p.prompt) p.own.head_nonfinite.ptr else @as(u64, 0));
        try go(p.own.embed_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
    }
}

/// Fused nonfinite flag buffer written by `w4a16_head_softcap` (lets backend skip redundant argmax on sampled rounds!).
pub fn headNonfinite(e: dense.pass.Engine(R)) ?u64 {
    return if (e.own.fast_decode and e.w.head.mode == .fp4 and e.w.head.npad % 128 == 0) e.own.head_nonfinite.ptr else null;
}

/// Fast W4A16 BF16xFP4 or hardware FP16xFP4 decode dispatch (sk=1, wave-balanced BN=64/128, PDL WFIRST).
fn w4a16DecodeMany(p: P, x: u64, k: usize, list: []const cuda.qmmf.Many, mma4_b: bool, in_f16: bool) !bool {
    if (!p.own.fast_decode or p.rows == 0 or p.rows > 64 or list.len == 0 or list.len > 4) return false;
    var total_n: usize = 0;
    for (list) |it| {
        if (it.w.mode != .fp4 or it.w.k != k or it.w.npad % 128 != 0) return false;
        total_n += it.w.n;
    }
    const bi: usize = if (p.rows <= 16) 0 else if (p.rows <= 32) 1 else 2;
    const use_f16 = in_f16 and p.own.sm12x_fp4;
    // BM=32 BN=128 W=8 S=4 mma4: 231 GB/s on M=32 mlp_gate|up & mlp_down!
    const use_w8_bn128 = use_f16 and mma4_b and bi == 1 and (total_n >= 32768 or k >= 16384);
    const bm: usize = if (use_w8_bn128) 32 else if (bi == 0) 16 else if (bi == 1) 32 else 64;
    const use_s4_64 = !use_w8_bn128 and use_f16 and bi == 2 and mma4_b and total_n >= 32768;
    // Use BN=64 (2+ CTAs/SM) on GB10 where it eliminates 52-tile wave tails (o_proj, mlp_down) or lifts occupancy (F16 hw unpack).
    const use_bn64: bool = !use_w8_bn128 and (use_f16 or switch (bi) {
        0 => true,
        1 => (!mma4_b and total_n <= 6656) or (mma4_b and total_n >= 32768),
        else => total_n <= 6656,
    });
    const bn: usize = if (use_bn64) 64 else 128;
    const smem: u32 = if (use_w8_bn128) 34816 else if (use_s4_64) 41984 else if (bi == 0) 17408 else if (bi == 1) (if (use_bn64) 25600 else 34816) else (if (use_bn64) 31488 else 38400);
    var parts: W4A16PrefillParts = std.mem.zeroes(W4A16PrefillParts);
    var total_ct: i32 = 0;
    for (list, 0..) |it, idx| {
        const ct: i32 = @intCast((it.w.n + bn - 1) / bn);
        parts.p[idx] = .{
            .w = it.w.codes,
            .bs = it.w.scales,
            .out = it.out,
            .scale = it.w.scale,
            .n = @intCast(it.w.n),
            .npad = @intCast(it.w.npad),
            .first_ct = total_ct,
            .col_tiles = ct,
        };
        total_ct += ct;
    }
    parts.count = @intCast(list.len);
    parts.total_ct = total_ct;
    const rows_t = (p.rows + bm - 1) / bm;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(parts);
    a.add(@as(c_int, @intCast(p.rows)));
    a.add(@as(c_int, @intCast(k)));
    a.add(@as(c_int, @intCast(k)));
    a.add(@as(c_int, 1));
    const f = if (use_w8_bn128)
        p.own.w4a16_decode_many32_bn128_w8_f16_mma4
    else if (use_s4_64)
        p.own.w4a16_decode_many64_s4_f16_mma4
    else if (use_f16)
        (if (mma4_b) p.own.w4a16_decode_many_f16_mma4[bi] else p.own.w4a16_decode_many_f16[bi])
    else if (bi > 0 and use_bn64)
        (if (mma4_b) p.own.w4a16_decode_many_bn64_mma4[bi - 1] else p.own.w4a16_decode_many_bn64[bi - 1])
    else
        (if (mma4_b) p.own.w4a16_decode_many_mma4[bi] else p.own.w4a16_decode_many[bi]);
    try cuda.launch.launch(f, .{
        .grid = .{ .x = @intCast(rows_t * @as(usize, @intCast(total_ct))), .y = 1, .z = 1 },
        .block = .{ .x = if (use_w8_bn128) 256 else 128 },
        .shared = smem,
        .pdl = p.k.lane.pdl,
    }, p.s, &a);
    return true;
}

/// Fast linear dispatch: sm_121 NVFP4 prefill/decode when .fp4, else qmmf.Lane (.fp8 / .bf16).
fn linear(p: P, w: cuda.qmmf.Weight, x: u64, out: u64) !void {
    if (w.mode == .fp4 and p.prompt and p.rows >= 64) {
        if (try cuda.nvfp4_prefill.matmul(p.own.prefill_v2, p.s, x, w.k, p.rows, w, out, .bf16)) return;
        try p.own.prompt.matmul(p.s, x, w.k, p.rows, w, out);
    } else {
        if (try w4a16DecodeMany(p, x, w.k, &.{.{ .w = w, .out = out }}, false, false)) return;
        try p.project(w, x, out);
    }
}

fn rmsnorm(p: P, src: u64, w: u64, dst: u64, eps: f32, out_f16: bool) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(w);
    a.add(dst);
    a.add(@as(c_int, @intCast(p.g.hidden)));
    a.add(eps);
    a.add(@as(c_int, @intFromBool(out_f16)));
    try go(p.own.rmsnorm_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
}

fn postnormAddRmsnorm(p: P, h: u64, sub: u64, w_post: u64, w_next: u64, out: u64, eps_post: f32, eps_next: f32, out_f16: bool) !void {
    var a: cuda.Args = .{};
    a.add(h);
    a.add(sub);
    a.add(w_post);
    a.add(w_next);
    a.add(out);
    a.add(@as(c_int, @intCast(p.g.hidden)));
    a.add(eps_post);
    a.add(eps_next);
    a.add(@as(c_int, @intFromBool(out_f16)));
    try go(p.own.postnorm_add_rmsnorm_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
}

fn postnormAddRmsnormQuant4(p: P, h: u64, sub: u64, w_post: u64, w_next: u64, a_codes: u64, a_scales: u64, eps_post: f32, eps_next: f32, inv_act: f32) !void {
    var a: cuda.Args = .{};
    a.add(h);
    a.add(sub);
    a.add(w_post);
    a.add(w_next);
    a.add(a_codes);
    a.add(a_scales);
    a.add(@as(c_int, @intCast(p.g.hidden)));
    a.add(eps_post);
    a.add(eps_next);
    a.add(inv_act);
    try go(p.own.postnorm_add_rmsnorm_quant4_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
}

/// BF16 FlashAttention-2 prefill (Global window=0 & SWA window>0) with fused sigmoid attention output gate.
fn attendPrefillTc(p: P, layer_idx: usize, q: u64, kv: u64, out: u64, gate: u64, window: usize, out_f16: bool) !void {
    const m = p.m;
    const x = m.s;
    const kb = kvBinding(m, p.w.cfg, layer_idx);
    const kc = kb.kc;
    const vc = kb.vc;
    const pt = kvTable(m, p.chains[0].slot, kb.is_swa);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(p.g.head_dim)));

    if (kv != 0) {
        var sg = std.mem.zeroes(dense.kernels.AttnSegs);
        sg.kc[0] = kc;
        sg.vc[0] = vc;
        sg.meta[0] = x.meta;
        sg.pt[0] = pt;
        sg.row0[0] = 0;
        sg.ps = @intCast(kb.ps);
        sg.n = 1;
        try p.k.kvWrite(p.s, sg, kv, p.rows);
    }

    const limit = p.chains[0].p0 + p.rows;
    const can_fast = p.own.sm12x_fp4 and p.own.prefill_tma and
        p.g.head_dim == 128 and p.g.heads % (p.g.kv_heads * 4) == 0 and p.rows >= 1;
    const acc_bytes: usize = dense.model.prompt_rows * m.acc_width * 4;
    const q_end: usize = std.mem.alignForward(usize, p.rows * p.g.qWidth() * 2, 128);

    // BF16 FlashAttention-2 via pre-swizzled 16 KiB blocks + single bulk TMA + 0-barrier W8/W4 pipeline!
    if (can_fast) {
        const k_min_global: usize = if (window > 0 and p.chains[0].p0 + 1 > window) (p.chains[0].p0 + 1 - window) else 0;
        const blk_start: usize = k_min_global / 32;
        const blk_end: usize = (limit + 31) / 32;
        const nblocks: usize = blk_end - blk_start;
        const need_bytes: usize = p.g.kv_heads * nblocks * 16384;
        if (nblocks > 0 and q_end + need_bytes <= acc_bytes) {
            const kv_bf16_buf = x.acc + q_end;
            var pa: cuda.Args = .{};
            pa.add(kc);
            pa.add(vc);
            pa.add(pt);
            pa.add(@as(i64, @intCast(kb.ps)));
            pa.add(kv_bf16_buf);
            pa.add(@as(c_int, @intCast(blk_start)));
            pa.add(@as(c_int, @intCast(nblocks)));
            pa.add(@as(c_int, @intCast(limit)));
            pa.add(@as(c_int, @intCast(p.g.kv_heads)));
            pa.add(@as(c_int, @intFromBool(p.own.kv_fp8)));
            try go(p.own.pack_kv_bf16_sw_fn, p.s, .{ p.g.kv_heads, nblocks, 1 }, 256, &pa);

            const groups = p.g.heads / p.g.kv_heads / 4;
            const q_blocks = (p.rows + 15) / 16;
            const q_pairs = q_blocks / 2;
            const rem_blocks = q_blocks % 2;
            if (q_pairs > 0) {
                var fa: cuda.Args = .{};
                fa.add(q);
                fa.add(kv_bf16_buf);
                fa.add(out);
                fa.add(gate);
                fa.add(@as(c_int, @intCast(p.chains[0].p0)));
                fa.add(@as(c_int, @intCast(p.rows)));
                fa.add(@as(c_int, @intCast(p.g.heads)));
                fa.add(@as(c_int, @intCast(p.g.kv_heads)));
                if (window > 0) fa.add(@as(c_int, @intCast(window)));
                fa.add(@as(c_int, @intCast(blk_start)));
                fa.add(@as(c_int, @intCast(nblocks)));
                fa.add(scale);
                fa.add(@as(c_int, @intFromBool(out_f16)));
                fa.add(@as(c_int, 0));
                fa.add(@as(c_int, @intCast(q_pairs)));
                try cuda.launch.launch(if (window > 0) p.own.attn_bf16_tma_w8_swa_fn else p.own.attn_bf16_tma_w8_global_fn, .{
                    .grid = .{ .x = @intCast(p.g.kv_heads * q_pairs * groups), .y = 1, .z = 1 },
                    .block = .{ .x = 256 },
                    .shared = 65664,
                }, p.s, &fa);
            }
            if (rem_blocks > 0) {
                var fa: cuda.Args = .{};
                fa.add(q);
                fa.add(kv_bf16_buf);
                fa.add(out);
                fa.add(gate);
                fa.add(@as(c_int, @intCast(p.chains[0].p0)));
                fa.add(@as(c_int, @intCast(p.rows)));
                fa.add(@as(c_int, @intCast(p.g.heads)));
                fa.add(@as(c_int, @intCast(p.g.kv_heads)));
                if (window > 0) fa.add(@as(c_int, @intCast(window)));
                fa.add(@as(c_int, @intCast(blk_start)));
                fa.add(@as(c_int, @intCast(nblocks)));
                fa.add(scale);
                fa.add(@as(c_int, @intFromBool(out_f16)));
                fa.add(@as(c_int, @intCast(q_pairs * 2)));
                fa.add(@as(c_int, @intCast(rem_blocks)));
                try cuda.launch.launch(if (window > 0) p.own.attn_bf16_tma_w4_swa_fn else p.own.attn_bf16_tma_w4_global_fn, .{
                    .grid = .{ .x = @intCast(p.g.kv_heads * rem_blocks * groups), .y = 1, .z = 1 },
                    .block = .{ .x = 128 },
                    .shared = 32896,
                }, p.s, &fa);
            }
            return;
        }
    }

    const grid_y = p.g.kv_heads * (p.g.heads / p.g.kv_heads / 4);
    if (p.own.kv_fp8) {
        const k_min_global: usize = if (window > 0 and p.chains[0].p0 + 1 > window) (p.chains[0].p0 + 1 - window) else 0;
        const k_base: usize = (k_min_global / 32) * 32;
        const n_keys: usize = if (limit > k_base) (limit - k_base) else 0;
        const plane_bytes: usize = std.mem.alignForward(usize, n_keys * p.g.kvWidth() * 2, 128);
        if (n_keys > 0 and q_end + 2 * plane_bytes <= acc_bytes) {
            const k_tmp = x.acc + q_end;
            const v_tmp = k_tmp + plane_bytes;
            var ua: cuda.Args = .{};
            ua.add(kc);
            ua.add(vc);
            ua.add(pt);
            ua.add(@as(i64, @intCast(kb.ps)));
            ua.add(k_tmp);
            ua.add(v_tmp);
            ua.add(@as(c_int, @intCast(k_base)));
            ua.add(@as(c_int, @intCast(n_keys)));
            ua.add(@as(c_int, @intCast(p.g.kv_heads)));
            try go(p.own.unpack_kv_bf16_fn, p.s, .{ (n_keys + 7) / 8, 1, 1 }, 256, &ua);

            var a: cuda.Args = .{};
            a.add(q);
            a.add(k_tmp);
            a.add(v_tmp);
            a.add(@as(u64, 0));
            a.add(@as(i64, 0));
            a.add(out);
            a.add(gate);
            a.add(@as(c_int, @intCast(p.chains[0].p0)));
            a.add(@as(c_int, @intCast(p.rows)));
            a.add(@as(c_int, @intCast(p.g.heads)));
            a.add(@as(c_int, @intCast(p.g.kv_heads)));
            a.add(@as(c_int, @intCast(window)));
            a.add(scale);
            a.add(@as(c_int, @intFromBool(out_f16)));
            a.add(@as(c_int, @intCast(k_base)));
            try cuda.launch.launch(p.own.swa_prefill_fn, .{
                .grid = .{ .x = @intCast((p.rows + 15) / 16), .y = @intCast(grid_y), .z = 1 },
                .block = .{ .x = 128 },
                .shared = 32768,
            }, p.s, &a);
            return;
        }
        var a: cuda.Args = .{};
        a.add(q);
        a.add(kc);
        a.add(vc);
        a.add(pt);
        a.add(@as(i64, @intCast(kb.ps)));
        a.add(out);
        a.add(gate);
        a.add(@as(c_int, @intCast(p.chains[0].p0)));
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(p.g.heads)));
        a.add(@as(c_int, @intCast(p.g.kv_heads)));
        a.add(@as(c_int, @intCast(window)));
        a.add(scale);
        a.add(@as(c_int, @intFromBool(out_f16)));
        try cuda.launch.launch(p.own.swa_prefill_fp8kv_fn, .{
            .grid = .{ .x = @intCast((p.rows + 15) / 16), .y = @intCast(grid_y), .z = 1 },
            .block = .{ .x = 128 },
            .shared = 32768,
        }, p.s, &a);
        return;
    }

    var a: cuda.Args = .{};
    a.add(q);
    a.add(kc);
    a.add(vc);
    a.add(pt);
    a.add(@as(i64, @intCast(kb.ps)));
    a.add(out);
    a.add(gate);
    a.add(@as(c_int, @intCast(p.chains[0].p0)));
    a.add(@as(c_int, @intCast(p.rows)));
    a.add(@as(c_int, @intCast(p.g.heads)));
    a.add(@as(c_int, @intCast(p.g.kv_heads)));
    a.add(@as(c_int, @intCast(window)));
    a.add(scale);
    a.add(@as(c_int, @intFromBool(out_f16)));
    a.add(@as(c_int, 0));
    try cuda.launch.launch(p.own.swa_prefill_fn, .{
        .grid = .{ .x = @intCast((p.rows + 15) / 16), .y = @intCast(grid_y), .z = 1 },
        .block = .{ .x = 128 },
        .shared = 32768,
    }, p.s, &a);
    return;
}

fn attendSingleDecode(p: P, layer_idx: usize, q: u64, out: u64, is_sliding: bool) !void {
    const c = p.w.cfg;
    const m = p.m;
    const x = m.s;
    const kb = kvBinding(m, c, layer_idx);
    const kc = kb.kc;
    const vc = kb.vc;
    const qw = p.g.qWidth();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(p.g.head_dim)));
    const window: c_int = if (is_sliding) @intCast(c.sliding_window) else 0;

    var max_pos: usize = 0;
    for (p.chains) |ch| max_pos = @max(max_pos, ch.p0 + ch.tokens.len);
    const z_want: usize = if (is_sliding)
        @as(usize, if (p.rows >= 12) 2 else 4)
    else
        @max(@as(usize, 4), (max_pos + 1023) / 1024);
    const z_chunks: usize = @min(z_want, m.chunks());

    var row0: usize = 0;
    var at: usize = 0;
    while (at < p.chains.len) : (at += dense.kernels.max_segs) {
        const grp = p.chains[at..@min(p.chains.len, at + dense.kernels.max_segs)];
        var sg = std.mem.zeroes(dense.kernels.AttnSegs);
        var rows: usize = 0;
        for (grp, 0..) |ch, j| {
            sg.kc[j] = kc;
            sg.vc[j] = vc;
            sg.meta[j] = x.meta + (at + j) * 4;
            sg.pt[j] = kvTable(m, ch.slot, kb.is_swa);
            sg.row0[j] = @intCast(rows);
            rows += ch.tokens.len;
        }
        sg.ps = @intCast(kb.ps);
        sg.n = @intCast(grp.len);

        const qa = q + row0 * qw * 2;
        const oa = out + row0 * qw * 2;

        var a: cuda.Args = .{};
        a.add(sg);
        a.add(qa);
        a.add(oa);
        a.add(x.po);
        a.add(x.pm);
        a.add(x.pl);
        a.add(@as(c_int, @intCast(p.g.heads)));
        a.add(@as(c_int, @intCast(p.g.kv_heads)));
        a.add(window);
        a.add(@as(c_int, @intCast(z_chunks)));
        a.add(scale);
        a.add(@as(c_int, @intFromBool(p.own.kv_fp8)));
        try go(p.own.swa_chunk_fn, p.s, .{ rows, p.g.kv_heads, z_chunks }, 512, &a);

        if (z_chunks > 1) {
            var b: cuda.Args = .{};
            b.add(x.po);
            b.add(x.pm);
            b.add(x.pl);
            b.add(oa);
            b.add(@as(u64, 0));
            b.add(@as(c_int, @intCast(p.g.heads)));
            b.add(@as(c_int, @intCast(z_chunks)));
            b.add(@as(c_int, 0));
            try go(p.own.swa_merge_fn, p.s, .{ rows, p.g.heads, 1 }, 32, &b);
        }
        row0 += rows;
    }
}

const TreeTileMap = extern struct {
    seg: [32]u8,
    q0: [32]u8,
    len: [32]u8,
    seg_len: [32]u8,
};

const W4A16PrefillPart = extern struct {
    w: u64,
    bs: u64,
    out: u64,
    scale: f32,
    n: i32,
    npad: i32,
    first_ct: i32,
    col_tiles: i32,
};

const W4A16PrefillParts = extern struct {
    p: [4]W4A16PrefillPart,
    count: i32,
    total_ct: i32,
};

/// Tensor Core Shared-KV Multi-Query Paged Attention (handles BOTH Tree Verify and Multi-Row SWA/Global Decode!)
/// with fused sigmoid output gate + FP16 conversion (eliminates 52 tf_mg_attn_gate launches/round!).
fn attendMultiQueryTc(p: P, layer_idx: usize, q: u64, kv: u64, out: u64, gate: u64, is_sliding: bool, is_tree: bool, kv_written: bool, out_f16: bool) !void {
    const c = p.w.cfg;
    const m = p.m;
    const x = m.s;
    const kb = kvBinding(m, c, layer_idx);
    const kc = kb.kc;
    const vc = kb.vc;
    const qw = p.g.qWidth();
    const kvw = p.g.kvWidth();
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(p.g.head_dim)));
    const window: c_int = if (is_sliding) @intCast(c.sliding_window) else 0;
    const smem: u32 = 2 * 32 * 16 * 16;

    var row0: usize = 0;
    var at: usize = 0;
    while (at < p.chains.len) : (at += dense.kernels.max_segs) {
        const grp = p.chains[at..@min(p.chains.len, at + dense.kernels.max_segs)];
        var sg = std.mem.zeroes(dense.kernels.AttnSegs);
        var tm = std.mem.zeroes(TreeTileMap);
        var rows: usize = 0;
        var n_tiles: usize = 0;
        for (grp, 0..) |ch, j| {
            sg.kc[j] = kc;
            sg.vc[j] = vc;
            sg.meta[j] = x.meta + (at + j) * 4;
            sg.pt[j] = kvTable(m, ch.slot, kb.is_swa);
            sg.row0[j] = @intCast(rows);
            var off: usize = 0;
            while (off < ch.tokens.len) {
                const take = @min(@as(usize, 16), ch.tokens.len - off);
                tm.seg[n_tiles] = @intCast(j);
                tm.q0[n_tiles] = @intCast(rows + off);
                tm.len[n_tiles] = @intCast(take);
                tm.seg_len[n_tiles] = @intCast(ch.tokens.len);
                n_tiles += 1;
                off += take;
            }
            rows += ch.tokens.len;
        }
        sg.ps = @intCast(kb.ps);
        sg.n = @intCast(grp.len);
        const z_want: usize = if (is_sliding) (if (n_tiles >= 3) 3 else 6) else (if (n_tiles >= 3) 6 else 12);
        const z_chunks: usize = @min(z_want, m.chunks());

        const kva = kv + row0 * 2 * kvw * 2;
        if (!kv_written) try p.k.kvWrite(p.s, sg, kva, rows);
        const qa = q + row0 * qw * 2;
        const oa = out + row0 * qw * 2;
        const ga = if (gate != 0) (gate + row0 * qw * 2) else 0;
        const anc_ptr: u64 = if (is_tree) (x.anc_mask + row0 * 8) else 0;

        var a: cuda.Args = .{};
        a.add(sg);
        a.add(tm);
        a.add(qa);
        a.add(kva);
        a.add(x.pos + row0 * 4);
        a.add(anc_ptr);
        a.add(oa);
        a.add(ga);
        a.add(x.po);
        a.add(x.pm);
        a.add(x.pl);
        a.add(@as(c_int, @intCast(p.g.heads)));
        a.add(@as(c_int, @intCast(p.g.kv_heads)));
        a.add(window);
        a.add(@as(c_int, @intCast(z_chunks)));
        a.add(scale);
        a.add(@as(c_int, @intFromBool(out_f16)));
        a.add(@as(c_int, @intFromBool(p.own.kv_fp8)));
        try cuda.launch.launch(p.own.tree_attn_tc_fn, .{
            .grid = .{ .x = @intCast(n_tiles), .y = @intCast(p.g.kv_heads * 2), .z = @intCast(z_chunks) },
            .block = .{ .x = 256 },
            .shared = smem,
        }, p.s, &a);

        if (z_chunks > 1) {
            var b: cuda.Args = .{};
            b.add(x.po);
            b.add(x.pm);
            b.add(x.pl);
            b.add(oa);
            b.add(ga);
            b.add(@as(c_int, @intCast(p.g.heads)));
            b.add(@as(c_int, @intCast(z_chunks)));
            b.add(@as(c_int, @intFromBool(out_f16)));
            try go(p.own.swa_merge_fn, p.s, .{ rows, p.g.heads, 1 }, 32, &b);
        }
        row0 += rows;
    }
}

/// Tree-verification attention (handles BOTH SWA and Global layers with per-row ancestor masks).
fn attendTree(p: P, layer_idx: usize, q: u64, kv: u64, out: u64, gate: u64, is_sliding: bool, kv_written: bool, out_f16: bool) !void {
    return attendMultiQueryTc(p, layer_idx, q, kv, out, gate, is_sliding, true, kv_written, out_f16);
}

const CompactPath = extern struct { rows: [16]i32 };

/// Compact accepted non-prefix tree path KV rows into [base_pos, base_pos + path.len) across all layers.
pub fn compactKv(e: dense.pass.Engine(R), slot: usize, base_pos: u64, path: []const u32) !void {
    if (path.len <= 1 or path.len > 16) return;
    var cp: CompactPath = .{ .rows = @splat(0) };
    for (path, 0..) |r, j| cp.rows[j] = @intCast(r);
    {
        var a: cuda.Args = .{};
        a.add(e.m.arena);
        a.add(e.m.tableOf(slot));
        a.add(@as(i64, @intCast(e.m.pageElems())));
        a.add(@as(c_int, @intCast(e.m.g.kvRowElems())));
        a.add(@as(c_int, @intCast(base_pos)));
        a.add(@as(c_int, @intCast(path.len)));
        a.add(cp);
        try go(e.own.compact_kv_fn, e.s, .{ e.m.g.fullLayers(), 1, 1 }, 64, &a);
    }
    if (e.m.g.swa_layers > 0) {
        var a: cuda.Args = .{};
        a.add(e.m.swa_arena);
        a.add(e.m.swaTableOf(slot));
        a.add(@as(i64, @intCast(e.m.swaPageElems())));
        a.add(@as(c_int, @intCast(e.m.g.kvRowElems())));
        a.add(@as(c_int, @intCast(base_pos)));
        a.add(@as(c_int, @intCast(path.len)));
        a.add(cp);
        try go(e.own.compact_kv_fn, e.s, .{ e.m.g.swa_layers, 1, 1 }, 64, &a);
    }
}

pub fn layer(p: P, i: usize) !void {
    const c = p.w.cfg;
    const L = p.w.layers[i];
    const x = p.m.s;
    const qw = p.g.qWidth();
    const kvw = p.g.kvWidth();

    const use_attn_fp4_prefill = p.prompt and p.rows >= 64 and p.own.sm12x_fp4 and p.w.attn_mma4 and
        c.hidden % 128 == 0 and qw % 128 == 0;
    const use_f16_prefill = !use_attn_fp4_prefill and p.prompt and p.rows >= 128 and p.own.sm12x_fp4 and
        L.q.mode == .fp4 and L.k.mode == .fp4 and L.v.mode == .fp4 and L.gate.mode == .fp4 and L.o.mode == .fp4 and
        L.q.npad % 128 == 0 and L.k.npad % 128 == 0 and L.v.npad % 128 == 0 and L.gate.npad % 128 == 0 and L.o.npad % 128 == 0;
    const use_mlp_f16_decode = !p.prompt and p.rows >= 1 and p.rows <= 64 and p.own.decode_f16 and p.own.sm12x_fp4 and p.own.fast_decode and
        L.mlp_gate.mode == .fp4 and L.mlp_up.mode == .fp4 and L.mlp_down.mode == .fp4 and
        L.mlp_gate.npad % 128 == 0 and L.mlp_up.npad % 128 == 0 and L.mlp_down.npad % 128 == 0;
    const use_f16_decode = use_mlp_f16_decode and !use_attn_fp4_prefill and !use_f16_prefill and
        L.q.mode == .fp4 and L.k.mode == .fp4 and L.v.mode == .fp4 and L.gate.mode == .fp4 and L.o.mode == .fp4 and
        L.q.npad % 128 == 0 and L.k.npad % 128 == 0 and L.v.npad % 128 == 0 and L.gate.npad % 128 == 0 and L.o.npad % 128 == 0;

    // 1. Pre-attention CenteredRMSNorm (eps=1e-5): x.h -> x.x (FP16 on sm_121a prefill/M>16 decode, or dynamic NVFP4!)
    // For layers i > 0, x.x was already computed by layer i-1's fused postnorm_add_rmsnorm!
    const attn_ac_bytes = std.mem.alignForward(usize, p.rows * (c.hidden / 2), 256);
    const attn_as_bytes = std.mem.alignForward(usize, p.rows * (c.hidden / 16), 256);
    if (i == 0) {
        if (use_attn_fp4_prefill) {
            var a: cuda.Args = .{};
            a.add(x.h);
            a.add(L.input_norm);
            a.add(x.x);
            a.add(x.x + attn_ac_bytes);
            a.add(x.x + attn_ac_bytes + attn_as_bytes);
            a.add(@as(c_int, @intCast(c.hidden)));
            a.add(c.rms_norm_eps);
            try go(p.own.rmsnorm_quant4_dyn_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
        } else {
            try rmsnorm(p, x.h, L.input_norm, x.x, c.rms_norm_eps, use_f16_prefill or use_f16_decode);
        }
    }

    // 2. Q, K, V, Gate projections from x.x (grouped into one matmulMany on decode/verify, or fused W4A16/W4A4 on prefill!)
    const q_raw = x.acc;
    const k_raw = q_raw + p.rows * qw * 2;
    const v_raw = k_raw + p.rows * kvw * 2;
    const gate_raw = x.wide;
    if (!p.prompt or p.rows < 64) {
        const parts = [_]cuda.qmmf.Many{
            .{ .w = L.q, .out = q_raw },
            .{ .w = L.k, .out = k_raw },
            .{ .w = L.v, .out = v_raw },
            .{ .w = L.gate, .out = gate_raw },
        };
        if (!try w4a16DecodeMany(p, x.x, c.hidden, &parts, p.w.attn_mma4, use_f16_decode)) {
            try p.k.lane.matmulMany(p.s, x.x, c.hidden, p.rows, &parts, x.part);
        }
    } else if (use_attn_fp4_prefill) {
        const ct_q: i32 = @intCast((L.q.n + 127) / 128);
        const ct_k: i32 = @intCast((L.k.n + 127) / 128);
        const ct_v: i32 = @intCast((L.v.n + 127) / 128);
        const ct_g: i32 = @intCast((L.gate.n + 127) / 128);
        const total_ct: i32 = ct_q + ct_k + ct_v + ct_g;
        const parts: W4A16PrefillParts = .{
            .p = .{
                .{ .w = L.q.codes, .bs = L.q.scales, .out = q_raw, .scale = L.q.scale, .n = @intCast(L.q.n), .npad = @intCast(L.q.npad), .first_ct = 0, .col_tiles = ct_q },
                .{ .w = L.k.codes, .bs = L.k.scales, .out = k_raw, .scale = L.k.scale, .n = @intCast(L.k.n), .npad = @intCast(L.k.npad), .first_ct = ct_q, .col_tiles = ct_k },
                .{ .w = L.v.codes, .bs = L.v.scales, .out = v_raw, .scale = L.v.scale, .n = @intCast(L.v.n), .npad = @intCast(L.v.npad), .first_ct = ct_q + ct_k, .col_tiles = ct_v },
                .{ .w = L.gate.codes, .bs = L.gate.scales, .out = gate_raw, .scale = L.gate.scale, .n = @intCast(L.gate.n), .npad = @intCast(L.gate.npad), .first_ct = ct_q + ct_k + ct_v, .col_tiles = ct_g },
            },
            .count = 4,
            .total_ct = total_ct,
        };
        const tiles_m = (p.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(total_ct));
        const band: usize = @max(1, @min(tiles_m, 16));
        if (p.own.prefill_tma and c.hidden % 256 == 0) {
            const tmap_a = try p.m.d.encodeTensorMap2D(x.x, c.hidden / 2, p.rows, 64, 128, 2);
            const tmap_sa = try p.m.d.encodeTensorMap2D(x.x + attn_ac_bytes, c.hidden / 16, p.rows, 16, 128, 0);
            var a: cuda.Args = .{};
            a.add(tmap_a);
            a.add(tmap_sa);
            a.add(x.x + attn_ac_bytes + attn_as_bytes);
            a.add(parts);
            a.add(@as(c_int, @intCast(p.rows)));
            a.add(@as(c_int, @intCast(c.hidden)));
            a.add(@as(c_int, @intCast(band)));
            try go(p.own.nvfp4_gemm_many_bf16_dyn_tma_fn, p.s, .{ total_tiles, 1, 1 }, 256, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(x.x);
            a.add(x.x + attn_ac_bytes);
            a.add(x.x + attn_ac_bytes + attn_as_bytes);
            a.add(parts);
            a.add(@as(c_int, @intCast(p.rows)));
            a.add(@as(c_int, @intCast(c.hidden)));
            a.add(@as(c_int, @intCast(band)));
            try go(p.own.nvfp4_gemm_many_bf16_dyn_fn, p.s, .{ total_tiles, 1, 1 }, 256, &a);
        }
    } else if (use_f16_prefill) {
        const ct_q: i32 = @intCast((L.q.n + 127) / 128);
        const ct_k: i32 = @intCast((L.k.n + 127) / 128);
        const ct_v: i32 = @intCast((L.v.n + 127) / 128);
        const ct_g: i32 = @intCast((L.gate.n + 127) / 128);
        const total_ct: i32 = ct_q + ct_k + ct_v + ct_g;
        const parts: W4A16PrefillParts = .{
            .p = .{
                .{ .w = L.q.codes, .bs = L.q.scales, .out = q_raw, .scale = L.q.scale, .n = @intCast(L.q.n), .npad = @intCast(L.q.npad), .first_ct = 0, .col_tiles = ct_q },
                .{ .w = L.k.codes, .bs = L.k.scales, .out = k_raw, .scale = L.k.scale, .n = @intCast(L.k.n), .npad = @intCast(L.k.npad), .first_ct = ct_q, .col_tiles = ct_k },
                .{ .w = L.v.codes, .bs = L.v.scales, .out = v_raw, .scale = L.v.scale, .n = @intCast(L.v.n), .npad = @intCast(L.v.npad), .first_ct = ct_q + ct_k, .col_tiles = ct_v },
                .{ .w = L.gate.codes, .bs = L.gate.scales, .out = gate_raw, .scale = L.gate.scale, .n = @intCast(L.gate.n), .npad = @intCast(L.gate.npad), .first_ct = ct_q + ct_k + ct_v, .col_tiles = ct_g },
            },
            .count = 4,
            .total_ct = total_ct,
        };
        const tiles_m = (p.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(total_ct));
        const grid_x = @min(@max(p.own.sms, 1) * 2, total_tiles);
        const band: usize = @max(1, @min(tiles_m, 4));
        var a: cuda.Args = .{};
        a.add(x.x);
        a.add(parts);
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, @intCast(band)));
        try cuda.launch.launch(p.own.w4a16_qkvg_prefill_f16_fn, .{
            .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
            .block = .{ .x = 128 },
            .shared = 2 * 20992 + 32,
        }, p.s, &a);
    } else if (p.rows >= 128 and L.q.mode == .fp4 and L.k.mode == .fp4 and L.v.mode == .fp4 and L.gate.mode == .fp4 and
        L.q.npad % 64 == 0 and L.k.npad % 64 == 0 and L.v.npad % 64 == 0 and L.gate.npad % 64 == 0)
    {
        const ct_q: i32 = @intCast((L.q.n + 63) / 64);
        const ct_k: i32 = @intCast((L.k.n + 63) / 64);
        const ct_v: i32 = @intCast((L.v.n + 63) / 64);
        const ct_g: i32 = @intCast((L.gate.n + 63) / 64);
        const total_ct: i32 = ct_q + ct_k + ct_v + ct_g;
        const parts: W4A16PrefillParts = .{
            .p = .{
                .{ .w = L.q.codes, .bs = L.q.scales, .out = q_raw, .scale = L.q.scale, .n = @intCast(L.q.n), .npad = @intCast(L.q.npad), .first_ct = 0, .col_tiles = ct_q },
                .{ .w = L.k.codes, .bs = L.k.scales, .out = k_raw, .scale = L.k.scale, .n = @intCast(L.k.n), .npad = @intCast(L.k.npad), .first_ct = ct_q, .col_tiles = ct_k },
                .{ .w = L.v.codes, .bs = L.v.scales, .out = v_raw, .scale = L.v.scale, .n = @intCast(L.v.n), .npad = @intCast(L.v.npad), .first_ct = ct_q + ct_k, .col_tiles = ct_v },
                .{ .w = L.gate.codes, .bs = L.gate.scales, .out = gate_raw, .scale = L.gate.scale, .n = @intCast(L.gate.n), .npad = @intCast(L.gate.npad), .first_ct = ct_q + ct_k + ct_v, .col_tiles = ct_g },
            },
            .count = 4,
            .total_ct = total_ct,
        };
        const tiles_m = (p.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(total_ct));
        const grid_x = @min(@max(p.own.sms, 1) * 2, total_tiles);
        const band: usize = @max(1, @min(tiles_m, 4));
        var a: cuda.Args = .{};
        a.add(x.x);
        a.add(parts);
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, @intCast(band)));
        try cuda.launch.launch(p.own.w4a16_qkvg_prefill_fn, .{
            .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
            .block = .{ .x = 128 },
            .shared = 2 * (128 * 64 * 2 + 64 * 32 + 64 * 4) + 32,
        }, p.s, &a);
    } else {
        try linear(p, L.q, x.x, q_raw);
        try linear(p, L.k, x.x, k_raw);
        try linear(p, L.v, x.x, v_raw);
        try linear(p, L.gate, x.x, gate_raw);
    }

    // 3. Weightless QK-RMSNorm (Q *= 3.87) + NEOX RoPE (sliding layers only) + fused direct paged KV write!
    const fused_prefill_gate = p.prompt and p.chains.len == 1;
    const is_multi_decode = !p.prompt and (dense.pass.hasTree(p.chains) or p.rows >= 2);
    const window_i: usize = if (c.is_sliding[i]) c.sliding_window else 0;
    const kb_i = kvBinding(p.m, c, i);
    if (fused_prefill_gate) {
        var a: cuda.Args = .{};
        a.add(q_raw);
        a.add(k_raw);
        a.add(v_raw);
        a.add(p.m.inv);
        a.add(kb_i.kc);
        a.add(kb_i.vc);
        a.add(kvTable(p.m, p.chains[0].slot, kb_i.is_swa));
        a.add(@as(i64, @intCast(kb_i.ps)));
        a.add(@as(c_int, @intCast(p.chains[0].p0)));
        a.add(@as(c_int, @intCast(c.heads)));
        a.add(@as(c_int, @intCast(c.kv_heads)));
        a.add(@as(c_int, @intFromBool(c.use_rope[i])));
        a.add(c.qk_scale_factor);
        a.add(c.rms_norm_eps);
        a.add(@as(c_int, @intFromBool(p.own.kv_fp8)));
        try go(p.own.qk_norm_rope_paged_prefill_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
    } else {
        const kc = kb_i.kc;
        const vc = kb_i.vc;
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += dense.kernels.max_segs) {
            const grp = p.chains[at..@min(p.chains.len, at + dense.kernels.max_segs)];
            var sg = std.mem.zeroes(dense.kernels.AttnSegs);
            var r_acc: usize = 0;
            for (grp, 0..) |ch, j| {
                sg.kc[j] = kc;
                sg.vc[j] = vc;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = kvTable(p.m, ch.slot, kb_i.is_swa);
                sg.row0[j] = @intCast(r_acc);
                r_acc += ch.tokens.len;
            }
            sg.ps = @intCast(kb_i.ps);
            sg.n = @intCast(grp.len);
            var a: cuda.Args = .{};
            a.add(sg);
            a.add(q_raw + row0 * qw * 2);
            a.add(k_raw + row0 * kvw * 2);
            a.add(v_raw + row0 * kvw * 2);
            a.add(x.pos + row0 * 4);
            a.add(p.m.inv);
            a.add(x.q + row0 * qw * 2);
            a.add(x.kv + row0 * 2 * kvw * 2);
            a.add(@as(c_int, @intCast(c.heads)));
            a.add(@as(c_int, @intCast(c.kv_heads)));
            a.add(@as(c_int, @intFromBool(c.use_rope[i])));
            a.add(c.qk_scale_factor);
            a.add(c.rms_norm_eps);
            a.add(@as(c_int, @intFromBool(p.own.kv_fp8)));
            try go(p.own.qk_norm_rope_paged_decode_fn, p.s, .{ r_acc, 1, 1 }, 256, &a);
            row0 += r_acc;
        }
    }

    // 4. Attention (BF16 FlashAttention-2 W8 TMA prefill, Tree verify, or multi-row TC decode — ALL with FUSED sigmoid gate!) -> x.y
    const fused_gate = fused_prefill_gate or is_multi_decode;
    const oc_bytes = std.mem.alignForward(usize, p.rows * (qw / 2), 256);
    const os_bytes = std.mem.alignForward(usize, p.rows * (qw / 16), 256);
    if (fused_prefill_gate) {
        try attendPrefillTc(p, i, q_raw, 0, x.y, gate_raw, window_i, use_f16_prefill or use_f16_decode);
    } else if (!p.prompt and dense.pass.hasTree(p.chains)) {
        try attendTree(p, i, x.q, x.kv, x.y, gate_raw, c.is_sliding[i], true, use_f16_decode);
    } else if (!p.prompt and p.rows >= 2) {
        // Multi-row non-tree decode (chains, greedy verify, batched): Tensor Core shared-KV paged attention!
        try attendMultiQueryTc(p, i, x.q, x.kv, x.y, gate_raw, c.is_sliding[i], false, true, use_f16_decode);
    } else {
        try attendSingleDecode(p, i, x.q, x.y, c.is_sliding[i]);
    }

    // 5. Vectorized uint4 sigmoid attention output gate (skipped when fused into attendPrefillTc or attendMultiQueryTc!), then o_proj -> x.r
    if (!fused_gate) {
        const total = p.rows * qw;
        var a: cuda.Args = .{};
        a.add(x.y);
        a.add(gate_raw);
        a.add(@as(i64, @intCast(total)));
        a.add(@as(c_int, @intFromBool(use_f16_prefill or use_f16_decode)));
        try go(p.own.attn_gate_fn, p.s, .{ @min(@as(usize, 65535), ((total >> 3) + 255) / 256), 1, 1 }, 256, &a);
    }
    if (use_attn_fp4_prefill) {
        const o_codes = x.wide;
        const o_scales = o_codes + oc_bytes;
        const o_act: u64 = o_scales + os_bytes;
        var qa: cuda.Args = .{};
        qa.add(x.y);
        qa.add(o_codes);
        qa.add(o_scales);
        qa.add(o_act);
        qa.add(@as(c_int, @intCast(qw)));
        try go(p.own.quant4_dyn_bf16_fn, p.s, .{ p.rows, 1, 1 }, 256, &qa);
        const ct_o: i32 = @intCast((L.o.n + 127) / 128);
        const parts_o: W4A16PrefillParts = .{
            .p = .{
                .{ .w = L.o.codes, .bs = L.o.scales, .out = x.r, .scale = L.o.scale, .n = @intCast(L.o.n), .npad = @intCast(L.o.npad), .first_ct = 0, .col_tiles = ct_o },
                std.mem.zeroes(W4A16PrefillPart),
                std.mem.zeroes(W4A16PrefillPart),
                std.mem.zeroes(W4A16PrefillPart),
            },
            .count = 1,
            .total_ct = ct_o,
        };
        const tiles_m = (p.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(ct_o));
        const band: usize = @max(1, @min(tiles_m, 16));
        if (p.own.prefill_tma and qw % 256 == 0) {
            const tmap_a = try p.m.d.encodeTensorMap2D(o_codes, qw / 2, p.rows, 64, 128, 2);
            const tmap_sa = try p.m.d.encodeTensorMap2D(o_scales, qw / 16, p.rows, 16, 128, 0);
            var a: cuda.Args = .{};
            a.add(tmap_a);
            a.add(tmap_sa);
            a.add(o_act);
            a.add(parts_o);
            a.add(@as(c_int, @intCast(p.rows)));
            a.add(@as(c_int, @intCast(qw)));
            a.add(@as(c_int, @intCast(band)));
            try go(p.own.nvfp4_gemm_many_bf16_dyn_tma_fn, p.s, .{ total_tiles, 1, 1 }, 256, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(o_codes);
            a.add(o_scales);
            a.add(o_act);
            a.add(parts_o);
            a.add(@as(c_int, @intCast(p.rows)));
            a.add(@as(c_int, @intCast(qw)));
            a.add(@as(c_int, @intCast(band)));
            try go(p.own.nvfp4_gemm_many_bf16_dyn_fn, p.s, .{ total_tiles, 1, 1 }, 256, &a);
        }
    } else if (use_f16_prefill) {
        const ct_o: i32 = @intCast((L.o.n + 127) / 128);
        const parts_o: W4A16PrefillParts = .{
            .p = .{
                .{ .w = L.o.codes, .bs = L.o.scales, .out = x.r, .scale = L.o.scale, .n = @intCast(L.o.n), .npad = @intCast(L.o.npad), .first_ct = 0, .col_tiles = ct_o },
                std.mem.zeroes(W4A16PrefillPart),
                std.mem.zeroes(W4A16PrefillPart),
                std.mem.zeroes(W4A16PrefillPart),
            },
            .count = 1,
            .total_ct = ct_o,
        };
        const tiles_m = (p.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(ct_o));
        const grid_x = @min(@max(p.own.sms, 1) * 2, total_tiles);
        const band: usize = @max(1, @min(tiles_m, 4));
        var a: cuda.Args = .{};
        a.add(x.y);
        a.add(parts_o);
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(L.o.k)));
        a.add(@as(c_int, @intCast(L.o.k)));
        a.add(@as(c_int, @intCast(band)));
        try cuda.launch.launch(p.own.w4a16_qkvg_prefill_f16_fn, .{
            .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
            .block = .{ .x = 128 },
            .shared = 2 * 20992 + 32,
        }, p.s, &a);
    } else if (p.prompt and p.rows >= 128 and L.o.mode == .fp4 and L.o.npad % 64 == 0) {
        const ct_o: i32 = @intCast((L.o.n + 63) / 64);
        const parts_o: W4A16PrefillParts = .{
            .p = .{
                .{ .w = L.o.codes, .bs = L.o.scales, .out = x.r, .scale = L.o.scale, .n = @intCast(L.o.n), .npad = @intCast(L.o.npad), .first_ct = 0, .col_tiles = ct_o },
                std.mem.zeroes(W4A16PrefillPart),
                std.mem.zeroes(W4A16PrefillPart),
                std.mem.zeroes(W4A16PrefillPart),
            },
            .count = 1,
            .total_ct = ct_o,
        };
        const tiles_m = (p.rows + 127) / 128;
        const total_tiles = tiles_m * @as(usize, @intCast(ct_o));
        const grid_x = @min(@max(p.own.sms, 1) * 2, total_tiles);
        const band: usize = @max(1, @min(tiles_m, 4));
        var a: cuda.Args = .{};
        a.add(x.y);
        a.add(parts_o);
        a.add(@as(c_int, @intCast(p.rows)));
        a.add(@as(c_int, @intCast(L.o.k)));
        a.add(@as(c_int, @intCast(L.o.k)));
        a.add(@as(c_int, @intCast(band)));
        try cuda.launch.launch(p.own.w4a16_qkvg_prefill_fn, .{
            .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
            .block = .{ .x = 128 },
            .shared = 2 * (128 * 64 * 2 + 64 * 32 + 64 * 4) + 32,
        }, p.s, &a);
    } else {
        if (!try w4a16DecodeMany(p, x.y, L.o.k, &.{.{ .w = L.o, .out = x.r }}, p.w.attn_mma4, use_f16_decode)) {
            try linear(p, L.o, x.y, x.r);
        }
    }

    // 6-8. Post-attn norm + residual add + Pre-FFN norm + SwiGLU MLP + Down projection -> x.r
    const use_fp4_ffn = p.prompt and p.rows >= 64 and p.own.sm12x_fp4 and p.w.mlp_mma4 and
        c.hidden % 128 == 0 and c.intermediate % 128 == 0 and
        L.mlp_gate_act > 0.0 and L.mlp_up_act > 0.0 and L.mlp_down_act > 0.0 and
        L.mlp_gate_act == L.mlp_up_act;
    if (use_fp4_ffn) {
        // Native sm_121a NVFP4xNVFP4 Tensor Core FFN (native mma4 B-layout: zero runtime swizzle!): scratch inside x.wide.
        const ac_bytes = std.mem.alignForward(usize, p.rows * (c.hidden / 2), 256);
        const as_bytes = std.mem.alignForward(usize, p.rows * (c.hidden / 16), 256);
        const yc_bytes = std.mem.alignForward(usize, p.rows * (c.intermediate / 2), 256);
        const a_codes = x.wide;
        const a_scales = a_codes + ac_bytes;
        const y_codes = a_scales + as_bytes;
        const y_scales = y_codes + yc_bytes;

        try postnormAddRmsnormQuant4(p, x.h, x.r, L.post_attn_norm, L.pre_ffn_norm, a_codes, a_scales, c.post_norm_eps, c.rms_norm_eps, 1.0 / L.mlp_gate_act);

        // Fused NVFP4xNVFP4 SwiGLU + quant4 epilogue (Pure-TMA 323 TFLOPS on sm_121a, fallback cp.async!)
        {
            const tiles_m = (p.rows + 127) / 128;
            const tiles_n = (c.intermediate + 63) / 64;
            const grid_x = tiles_m * tiles_n;
            const band: usize = @max(1, @min(tiles_m, 16));
            if (p.own.prefill_tma and c.hidden % 256 == 0) {
                const tmap_a = try p.m.d.encodeTensorMap2D(a_codes, c.hidden / 2, p.rows, 64, 128, 2);
                const tmap_sa = try p.m.d.encodeTensorMap2D(a_scales, c.hidden / 16, p.rows, 16, 128, 0);
                var a: cuda.Args = .{};
                a.add(tmap_a);
                a.add(tmap_sa);
                a.add(L.mlp_gate.codes);
                a.add(L.mlp_gate.scales);
                a.add(L.mlp_gate_act * L.mlp_gate.scale);
                a.add(L.mlp_up.codes);
                a.add(L.mlp_up.scales);
                a.add(L.mlp_up_act * L.mlp_up.scale);
                a.add(1.0 / L.mlp_down_act);
                a.add(y_codes);
                a.add(y_scales);
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(c_int, @intCast(c.intermediate)));
                a.add(@as(c_int, @intCast(c.hidden)));
                a.add(@as(c_int, @intCast(band)));
                try go(p.own.nvfp4_swiglu_quant4_tma_fn, p.s, .{ grid_x, 1, 1 }, 256, &a);
            } else {
                var a: cuda.Args = .{};
                a.add(a_codes);
                a.add(a_scales);
                a.add(L.mlp_gate.codes);
                a.add(L.mlp_gate.scales);
                a.add(L.mlp_gate_act * L.mlp_gate.scale);
                a.add(L.mlp_up.codes);
                a.add(L.mlp_up.scales);
                a.add(L.mlp_up_act * L.mlp_up.scale);
                a.add(1.0 / L.mlp_down_act);
                a.add(y_codes);
                a.add(y_scales);
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(c_int, @intCast(c.intermediate)));
                a.add(@as(c_int, @intCast(c.hidden)));
                a.add(@as(c_int, @intCast(band)));
                try go(p.own.nvfp4_swiglu_quant4_fn, p.s, .{ grid_x, 1, 1 }, 256, &a);
            }
        }

        // Native NVFP4xNVFP4 Down projection -> x.r (BM=256 BN=128 S3 EVICT_B 314 TFLOPS for M>=256, else 128x128 S2!)
        {
            const tiles_n = (c.hidden + 127) / 128;
            if (p.own.prefill_tma and c.intermediate % 256 == 0 and p.rows >= 256) {
                const tiles_m256 = (p.rows + 255) / 256;
                const grid_x = tiles_m256 * tiles_n;
                const band: usize = @max(1, @min(tiles_m256, 8));
                const tmap_a = try p.m.d.encodeTensorMap2D(y_codes, c.intermediate / 2, p.rows, 64, 128, 2);
                const tmap_sa = try p.m.d.encodeTensorMap2D(y_scales, c.intermediate / 16, p.rows, 16, 128, 0);
                var a: cuda.Args = .{};
                a.add(tmap_a);
                a.add(tmap_sa);
                a.add(L.mlp_down.codes);
                a.add(L.mlp_down.scales);
                a.add(L.mlp_down_act * L.mlp_down.scale);
                a.add(x.r);
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(c_int, @intCast(c.hidden)));
                a.add(@as(c_int, @intCast(c.intermediate)));
                a.add(@as(c_int, @intCast(band)));
                try cuda.launch.launch(p.own.nvfp4_gemm_bf16_tma_256_fn, .{
                    .grid = .{ .x = @intCast(grid_x), .y = 1, .z = 1 },
                    .block = .{ .x = 256 },
                    .shared = 89152,
                }, p.s, &a);
            } else if (p.own.prefill_tma and c.intermediate % 256 == 0) {
                const tiles_m = (p.rows + 127) / 128;
                const grid_x = tiles_m * tiles_n;
                const band: usize = @max(1, @min(tiles_m, 8));
                const tmap_a = try p.m.d.encodeTensorMap2D(y_codes, c.intermediate / 2, p.rows, 64, 128, 2);
                const tmap_sa = try p.m.d.encodeTensorMap2D(y_scales, c.intermediate / 16, p.rows, 16, 128, 0);
                var a: cuda.Args = .{};
                a.add(tmap_a);
                a.add(tmap_sa);
                a.add(L.mlp_down.codes);
                a.add(L.mlp_down.scales);
                a.add(L.mlp_down_act * L.mlp_down.scale);
                a.add(x.r);
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(c_int, @intCast(c.hidden)));
                a.add(@as(c_int, @intCast(c.intermediate)));
                a.add(@as(c_int, @intCast(band)));
                try go(p.own.nvfp4_gemm_bf16_tma_fn, p.s, .{ grid_x, 1, 1 }, 256, &a);
            } else {
                const tiles_m = (p.rows + 127) / 128;
                const grid_x = tiles_m * tiles_n;
                const band: usize = @max(1, @min(tiles_m, 8));
                var a: cuda.Args = .{};
                a.add(y_codes);
                a.add(y_scales);
                a.add(L.mlp_down.codes);
                a.add(L.mlp_down.scales);
                a.add(L.mlp_down_act * L.mlp_down.scale);
                a.add(x.r);
                a.add(@as(c_int, @intCast(p.rows)));
                a.add(@as(c_int, @intCast(c.hidden)));
                a.add(@as(c_int, @intCast(c.intermediate)));
                a.add(@as(c_int, @intCast(band)));
                try go(p.own.nvfp4_gemm_bf16_fn, p.s, .{ grid_x, 1, 1 }, 256, &a);
            }
        }
    } else {
        // Fused post-attn norm + residual add + pre-FFN norm -> x.x (FP16 directly on M>16 decode!)
        try postnormAddRmsnorm(p, x.h, x.r, L.post_attn_norm, L.pre_ffn_norm, x.x, c.post_norm_eps, c.rms_norm_eps, use_mlp_f16_decode);

        if (!p.w.mlp_mma4 and p.prompt and p.rows >= 64 and cuda.nvfp4.Prompt.pairs(L.mlp_gate, L.mlp_up)) {
            if (!try cuda.nvfp4_prefill.swiglu(p.own.prefill_v2, p.s, x.x, c.hidden, p.rows, L.mlp_gate, L.mlp_up, x.y, 0)) {
                try p.own.prompt.swiglu(p.s, x.x, c.hidden, p.rows, L.mlp_gate, L.mlp_up, x.y, 0);
            }
        } else {
            const g_buf = x.wide;
            const u_buf = x.wide + p.rows * c.intermediate * 2;
            const parts = [_]cuda.qmmf.Many{
                .{ .w = L.mlp_gate, .out = g_buf },
                .{ .w = L.mlp_up, .out = u_buf },
            };
            if (!try w4a16DecodeMany(p, x.x, c.hidden, &parts, p.w.mlp_mma4, use_mlp_f16_decode)) {
                try p.k.lane.matmulMany(p.s, x.x, c.hidden, p.rows, &parts, x.part);
            }
            const total = p.rows * c.intermediate;
            var a: cuda.Args = .{};
            a.add(g_buf);
            a.add(u_buf);
            a.add(x.y);
            a.add(@as(i64, @intCast(total)));
            a.add(@as(c_int, @intFromBool(use_mlp_f16_decode)));
            try go(p.own.silu_fn, p.s, .{ @min(@as(usize, 65535), ((total >> 3) + 255) / 256), 1, 1 }, 256, &a);
        }
        if (!try w4a16DecodeMany(p, x.y, L.mlp_down.k, &.{.{ .w = L.mlp_down, .out = x.r }}, p.w.mlp_mma4, use_mlp_f16_decode)) {
            try linear(p, L.mlp_down, x.y, x.r);
        }
    }

    // 9. Fused Post-FFN CenteredRMSNorm + residual add into x.h AND next layer input_norm (or final norm) into x.x!
    const next_w = if (i + 1 < c.layers) p.w.layers[i + 1].input_norm else p.w.norm;
    if (i + 1 < c.layers and use_attn_fp4_prefill) {
        var a: cuda.Args = .{};
        a.add(x.h);
        a.add(x.r);
        a.add(L.post_ffn_norm);
        a.add(next_w);
        a.add(x.x);
        a.add(x.x + attn_ac_bytes);
        a.add(x.x + attn_ac_bytes + attn_as_bytes);
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(c.post_norm_eps);
        a.add(c.rms_norm_eps);
        try go(p.own.postnorm_add_rmsnorm_quant4_dyn_fn, p.s, .{ p.rows, 1, 1 }, 256, &a);
    } else {
        const next_f16 = if (i + 1 < c.layers)
            (use_f16_prefill or use_f16_decode)
        else
            (!p.prompt and use_f16_decode and p.own.fast_decode and p.w.head.mode == .fp4 and p.w.head.npad % 128 == 0);
        try postnormAddRmsnorm(p, x.h, x.r, L.post_ffn_norm, next_w, x.x, c.post_norm_eps, c.rms_norm_eps, next_f16);
    }

    // 10. Capture post-layer residual for DFlash-2 drafter (target_layer_ids = [1, 13, 25, 37, 49])
    try p.tapLayer(i, x.h);
}

/// Final standard RMSNorm already computed by layer (layers - 1)'s fused postnorm_add_rmsnorm into x.x!
pub fn final(_: P) !void {}

pub fn head(w: *const Weights) cuda.qmmf.Weight {
    return w.head;
}

/// Untied W4A16_NVFP4 lm_head + fused output_multiplier + tanh softcap=20.0 -> m.s.logits (BF16).
pub fn projectHead(p: P, head0: usize, heads: usize) !void {
    const c = p.w.cfg;
    const x = p.m.s.x + head0 * c.hidden * 2;
    if (p.own.fast_decode and heads > 0 and heads <= 64 and p.w.head.mode == .fp4 and p.w.head.npad % 128 == 0) {
        const bi: usize = if (heads <= 16) 0 else if (heads <= 32) 1 else 2;
        const use_f16_head = !p.prompt and p.own.decode_f16 and p.own.sm12x_fp4 and p.rows >= 1 and p.rows <= 64;
        const use_w8_head = use_f16_head and bi == 1;
        const bm: usize = if (use_w8_head) 32 else if (bi == 0) 16 else if (bi == 1) 32 else 64;
        const bn: usize = if (use_w8_head) 128 else if (use_f16_head or bi == 0) 64 else 128;
        const smem: u32 = if (use_w8_head)
            34816
        else if (use_f16_head)
            (if (bi == 0) 17408 else if (bi == 1) 25600 else 31488)
        else
            (if (bi == 0) 17408 else if (bi == 1) 34816 else 38400);
        const rows_t = (heads + bm - 1) / bm;
        const cols_t = (p.w.head.n + bn - 1) / bn;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(p.w.head.codes);
        a.add(p.w.head.scales);
        a.add(p.w.head.scale);
        a.add(c.output_multiplier);
        a.add(c.final_logit_softcapping);
        a.add(p.m.s.logits);
        a.add(if (!p.prompt) p.own.head_nonfinite.ptr else @as(u64, 0));
        a.add(@as(c_int, @intCast(heads)));
        a.add(@as(c_int, @intCast(p.w.head.n)));
        a.add(@as(c_int, @intCast(p.w.head.npad)));
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, @intCast(c.hidden)));
        a.add(@as(c_int, 1));
        const fn_head = if (use_w8_head)
            p.own.w4a16_head_softcap32_bn128_w8_f16
        else if (use_f16_head)
            p.own.w4a16_head_softcap_f16[bi]
        else
            p.own.w4a16_head_softcap[bi];
        try cuda.launch.launch(fn_head, .{
            .grid = .{ .x = @intCast(rows_t * cols_t), .y = 1, .z = 1 },
            .block = .{ .x = if (use_w8_head) 256 else 128 },
            .shared = smem,
            .pdl = p.k.lane.pdl,
        }, p.s, &a);
        return;
    }
    if (p.k.lane.partBytes(heads, p.w.head) > p.m.part_bytes) return error.LanePartTooSmall;
    try p.k.lane.matmulF32(p.s, x, c.hidden, heads, p.w.head, p.own.logits_f32.ptr, p.m.s.part);

    const total = heads * c.vocab;
    var a: cuda.Args = .{};
    a.add(p.own.logits_f32.ptr);
    a.add(p.m.s.logits);
    a.add(@as(i64, @intCast(total)));
    a.add(c.output_multiplier);
    a.add(c.final_logit_softcapping);
    try go(p.own.softcap_f32_fn, p.s, .{ @min(@as(usize, 65535), ((total >> 2) + 255) / 256), 1, 1 }, 256, &a);
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.BadMuseGlimmerConfig, error.UnsupportedMuseGlimmerConfig => "Muse Glimmer 1.5 requires a valid muse_glimmer config.json (head_dim=128)",
        error.UnsupportedMuseGlimmerQuant => "Muse Glimmer 1.5 on CUDA requires the official ModelOpt NVFP4 / MIXED_PRECISION checkpoint",
        error.BadNvfp4, error.UnexpectedTensor => "Muse Glimmer 1.5 checkpoint tensors did not match expected ModelOpt NVFP4 layout",
        else => null,
    };
}
