//! Model parameter and pipeline declarations moved without arithmetic changes.
const owner_mod = @import("model.zig");
const ErgoPipes = owner_mod.ErgoPipes;
const Pipeline = owner_mod.Pipeline;
const Tfq3Pipes = owner_mod.Tfq3Pipes;
const Tfq5Pipes = owner_mod.Tfq5Pipes;
const cfg_mod = owner_mod.cfg_mod;
const mtl = owner_mod.mtl;
const shaders = owner_mod.shaders;
const Ledger = @import("model_pipelines_ledger.zig").Ledger;

pub const Pipelines = struct {
    libs: [7]mtl.Library, // qk_universal, norm_ops, attention, mlp_ops, sample, affine_any
    gdn_lib: ?mtl.Library = null,
    gdn_chunk_nax_lib: ?mtl.Library = null,
    mamba_lib: ?mtl.Library = null,
    moe_lib: ?mtl.Library = null,
    qk_m5_lib: ?mtl.Library = null,
    qk_prefill_lib: ?mtl.Library = null,
    nax_affine_lib: ?mtl.Library = null,
    attn_nax_lib: ?mtl.Library = null,
    tfq3: ?Tfq3Pipes = null,
    tfq5: ?Tfq5Pipes = null,
    ergo: ?ErgoPipes = null,
    has_tensor_ops: bool = false,
    qk_16: ?Pipeline = null,
    qk_32: ?Pipeline = null,
    qk_48: ?Pipeline = null,
    qk_64: ?Pipeline = null,
    qk_64_nosplit: ?Pipeline = null,
    moe_expert_qk16_batched: ?Pipeline = null,
    moe_expert_qk64_batched: ?Pipeline = null,
    moe_swiglu_qk64_batched: ?Pipeline = null,
    moe_swiglu_gu_qk16_batched: ?Pipeline = null,
    qmm_nax_u8_16: ?Pipeline = null,
    qmm_nax_u8_32: ?Pipeline = null,
    qmm_nax_u6_16: ?Pipeline = null,
    bf16_linear_nax_16: ?Pipeline = null,
    bf16_linear_nax_32: ?Pipeline = null,
    attn_nax_hd256_prefill: ?Pipeline = null,
    attn_nax_hd128_prefill: ?Pipeline = null,
    qmm_simd_8: Pipeline,
    qmm_simd_16: Pipeline,
    qmv_1: Pipeline,
    qmv_1_8col: Pipeline,
    qmv_1_sk2: Pipeline,
    qmv_1_narrow: Pipeline,
    qmv_1_silu_mul: Pipeline,
    qmv_1_silu_mul_sk4: Pipeline,
    qmv_1_argmax: Pipeline,
    qmv_affine_any: Pipeline,
    qmm_affine_any: Pipeline,
    qmv_1_u6: Pipeline,
    qmv_1_u6_argmax: Pipeline,
    qmv_turbo_u4_g64_r1: Pipeline,
    qmv_turbo_u4_g64_r2: Pipeline,
    qmv_turbo_u4_g64_r4: Pipeline,
    qmv_turbo_u6_g64_r1: Pipeline,
    qmv_turbo_u6_g64_r2: Pipeline,
    qmv_turbo_u6_g64_r4: Pipeline,
    qmv_1_u8: Pipeline,
    qmv_1_u8_argmax: Pipeline,
    bf16_linear_mv1: Pipeline,
    bf16_linear_mm: Pipeline,
    bf16_linear_mm_fma: Pipeline, // Ergo: rows summed in bf16_linear_mv1's order
    embed_lookup_any: Pipeline,
    embed_lookup: Pipeline,
    rms_norm_sums: Pipeline,
    add_rms_norm_sums: Pipeline,
    rms_norm_1_sg: Pipeline,
    rms_norm_1_wide: Pipeline,
    scale_bf16: Pipeline,
    norm_res_norm_sums: Pipeline,
    lfm2_short_conv_sums: Pipeline,
    add_bias_bf16: Pipeline,
    splice_vision_embs: Pipeline,
    gdn_norm_gate_sums: Pipeline,
    gdn_conv: ?Pipeline = null,
    gdn_commit_history: ?Pipeline = null,
    gdn_scan_1: ?Pipeline = null,
    gdn_scan_2: ?Pipeline = null,
    gdn_scan_4: ?Pipeline = null,
    gdn_scan_8: ?Pipeline = null,
    gdn_conv_batched: ?Pipeline = null,
    gdn_scan_batched: ?Pipeline = null,
    gdn_fused_step_1: ?Pipeline = null,
    gdn_conv_scan_split_1: ?Pipeline = null,
    gdn_scan_record_corr: ?Pipeline = null,
    gdn_rewind_dual: ?Pipeline = null,
    gdn_chunk_wy_nax: ?Pipeline = null,
    gdn_chunk_recur_nax: ?Pipeline = null,
    attn_qk_rope_store: Pipeline,
    attn_qk_rope_store_forked: Pipeline,
    attn_flash_fused: Pipeline,
    attn_flash_forked: Pipeline,
    attn_flash_split: Pipeline,
    attn_merge_gate_sums: Pipeline,
    attn_std128_rope_store: Pipeline,
    attn_std128_flash: Pipeline,
    attn_std128_decode_1: Pipeline,
    attn_qwen35_decode_1: Pipeline,
    attn_std128_prefill: Pipeline,
    attn_gen_rope_store: Pipeline,
    attn_gen_flash: Pipeline,
    mla_rms_norm_sums: Pipeline,
    mla_q_rope: Pipeline,
    mla_kv_a_norm_rope: Pipeline,
    mla_kv_b_scatter: Pipeline,
    mla_flash_attn: Pipeline,
    kv_compact_gather: Pipeline,
    kv_compact_scatter: Pipeline,
    gu_activate_sums: Pipeline,
    geglu_activate_sums: Pipeline,
    logit_softcap: Pipeline,
    argmax_stage1: Pipeline,
    argmax_stage2: Pipeline,
    copy_u4: Pipeline,
    // Nemotron-H Mamba-2 + Sparse MoE + General SwiGLU MoE kernels (compiled on demand)
    mamba2_conv_silu: ?Pipeline = null,
    mamba2_ssm_scan: ?Pipeline = null,
    mamba2_norm_gate_sums: ?Pipeline = null,
    mamba2_dec1_fused: ?Pipeline = null,
    moe_gate_logits: ?Pipeline = null,
    moe_topk_select: ?Pipeline = null,
    relu2_sums: ?Pipeline = null,
    qmv_1_relu2: ?Pipeline = null,
    moe_expert_qmv: ?Pipeline = null,
    moe_combine_shared: ?Pipeline = null,
    moe_bucket_tokens: ?Pipeline = null,
    moe_expert_qmm_batched: ?Pipeline = null,
    moe_gather_x_sums: ?Pipeline = null,
    moe_swiglu_gu_qk4: ?Pipeline = null,
    moe_swiglu_gu_affine: ?Pipeline = null,
    moe_swiglu_dn_affine: ?Pipeline = null,
    moe_swiglu_gu_bf16: ?Pipeline = null,
    moe_swiglu_dn_bf16: ?Pipeline = null,
    moe_shared_gate_scalar: ?Pipeline = null,
    moe_combine_swiglu: ?Pipeline = null,
    moe_swiglu_gu_qk4_dual: ?Pipeline = null,
    moe_down_combine_qk4: ?Pipeline = null,
    moe_topk_select_sg: ?Pipeline = null,
    lbf11: ?@import("lbf11.zig").GemvPipelines = null,

    pub fn compile(ctx: *mtl.Context, arch: cfg_mod.Arch, has_tfq3: bool, has_tfq5: bool, has_swiglu_moe: bool) !Pipelines {
        var p = try compileOn(ctx, arch, has_tfq3, has_tfq5, has_swiglu_moe);
        p.lbf11 = @import("lbf11.zig").GemvPipelines.load(ctx) catch null;
        return p;
    }

    /// `compile` over any context with mtl's calls: a failure releases every library and pipeline taken before it.
    pub fn compileOn(ctx: anytype, arch: cfg_mod.Arch, has_tfq3: bool, has_tfq5: bool, has_swiglu_moe: bool) !Pipelines {
        var own: Ledger(@TypeOf(ctx), mtl.Library, Pipeline) = .{ .ctx = ctx };
        errdefer own.release();
        const l_qku = try own.compile(shaders.qk_universal, .fast);
        const l_norm = try own.compile(shaders.norm_ops, .fast);
        const l_attn = try own.compile(shaders.attention, .fast);
        const l_mlp = try own.compile(shaders.mlp_ops, .fast);
        const l_sample = try own.compile(shaders.sample, .fast);
        const l_aff = try own.compile(shaders.affine_any, .fast);

        var qk_m5_lib: ?mtl.Library = null;
        var qk_prefill_lib: ?mtl.Library = null;
        var qk_16: ?Pipeline = null;
        var qk_32: ?Pipeline = null;
        var qk_48: ?Pipeline = null;
        var qk_64: ?Pipeline = null;
        var qk_64_nosplit: ?Pipeline = null;
        var moe_qk16: ?Pipeline = null;
        var moe_qk64: ?Pipeline = null;
        var moe_swiglu_qk64: ?Pipeline = null;
        var moe_swiglu_qk16: ?Pipeline = null;
        var nax_affine_lib: ?mtl.Library = null;
        var qmm_nax_u8_16: ?Pipeline = null;
        var qmm_nax_u8_32: ?Pipeline = null;
        var qmm_nax_u6_16: ?Pipeline = null;
        var bf16_nax_16: ?Pipeline = null;
        var bf16_nax_32: ?Pipeline = null;
        var attn_nax_lib: ?mtl.Library = null;
        var attn_nax_hd256: ?Pipeline = null;
        var attn_nax_hd128: ?Pipeline = null;
        var has_tensor_ops = false;

        if (!ctx.force_simd and own.hasRoom(5)) {
            if (ctx.compileSourceM4(shaders.qk, .fast)) |l_qk| {
                const p16 = ctx.makePipeline(l_qk, "qk_16") catch null;
                const p32 = if (p16 != null) ctx.makePipeline(l_qk, "qk_32") catch null else null;
                const p48 = if (p32 != null) ctx.makePipeline(l_qk, "qk_48") catch null else null;
                const p64 = if (p48 != null) ctx.makePipeline(l_qk, "qk_64") catch null else null;
                if (p16 != null and p32 != null and p48 != null and p64 != null and own.hasRoom(5)) {
                    qk_m5_lib = try own.library(l_qk);
                    qk_16 = try own.pipeline(p16.?);
                    qk_32 = try own.pipeline(p32.?);
                    qk_48 = try own.pipeline(p48.?);
                    qk_64 = try own.pipeline(p64.?);
                    if (arch == .nemotron_h or has_swiglu_moe) {
                        moe_qk16 = own.maybe(l_qk, "moe_expert_qk16_batched");
                    }
                    if (has_swiglu_moe) {
                        moe_swiglu_qk16 = own.maybe(l_qk, "moe_swiglu_gu_qk16_batched");
                    }
                    has_tensor_ops = true;
                } else {
                    if (p64) |p| own.drop(p);
                    if (p48) |p| own.drop(p);
                    if (p32) |p| own.drop(p);
                    if (p16) |p| own.drop(p);
                    own.drop(l_qk);
                }
            } else |_| {}
        }
        if (has_tensor_ops and (owner_mod.Model.use_nosplit or owner_mod.Model.use_batched_moe) and own.hasRoom(1)) {
            if (ctx.compileSourceM4(shaders.qk_prefill, .fast)) |lib| {
                if (own.library(lib)) |kept| {
                    qk_prefill_lib = kept;
                    qk_64_nosplit = own.maybe(kept, "qk_64_nosplit");
                    if (arch == .nemotron_h or has_swiglu_moe) {
                        moe_qk64 = own.maybe(kept, "moe_expert_qk64_batched");
                    }
                    if (has_swiglu_moe) moe_swiglu_qk64 = own.maybe(kept, "moe_swiglu_qk64_batched");
                } else |_| {}
            } else |_| {}
        }
        if (has_tensor_ops and own.hasRoom(1)) {
            if (ctx.compileSourceM4(shaders.nax_affine, .fast)) |l_nax_aff| {
                if (own.library(l_nax_aff)) |kept| {
                    nax_affine_lib = kept;
                    qmm_nax_u8_16 = own.maybe(kept, "qmm_nax_u8_16");
                    qmm_nax_u8_32 = own.maybe(kept, "qmm_nax_u8_32");
                    qmm_nax_u6_16 = own.maybe(kept, "qmm_nax_u6_16");
                    bf16_nax_16 = own.maybe(kept, "bf16_linear_nax_16");
                    bf16_nax_32 = own.maybe(kept, "bf16_linear_nax_32");
                } else |_| {}
            } else |_| {}
        }
        if (has_tensor_ops and own.hasRoom(1)) {
            if (ctx.compileSourceM4(shaders.attn_nax_prefill, .fast)) |l_anax| {
                if (own.library(l_anax)) |kept| {
                    attn_nax_lib = kept;
                    attn_nax_hd256 = own.maybe(kept, "attn_nax_hd256_prefill");
                    attn_nax_hd128 = own.maybe(kept, "attn_nax_hd128_prefill");
                } else |_| {}
            } else |_| {}
        }
        ctx.has_tensor_ops = has_tensor_ops;
        const l_turbo = try own.compile(shaders.turbo_gemv, .fast);

        var p = Pipelines{
            .libs = .{ l_qku, l_norm, l_attn, l_mlp, l_sample, l_aff, l_turbo },
            .qk_m5_lib = qk_m5_lib,
            .qk_prefill_lib = qk_prefill_lib,
            .nax_affine_lib = nax_affine_lib,
            .attn_nax_lib = attn_nax_lib,
            .has_tensor_ops = has_tensor_ops,
            .qk_16 = qk_16,
            .qk_32 = qk_32,
            .qk_48 = qk_48,
            .qk_64 = qk_64,
            .qk_64_nosplit = qk_64_nosplit,
            .moe_expert_qk16_batched = moe_qk16,
            .moe_expert_qk64_batched = moe_qk64,
            .moe_swiglu_qk64_batched = moe_swiglu_qk64,
            .moe_swiglu_gu_qk16_batched = moe_swiglu_qk16,
            .qmm_nax_u8_16 = qmm_nax_u8_16,
            .qmm_nax_u8_32 = qmm_nax_u8_32,
            .qmm_nax_u6_16 = qmm_nax_u6_16,
            .bf16_linear_nax_16 = bf16_nax_16,
            .bf16_linear_nax_32 = bf16_nax_32,
            .attn_nax_hd256_prefill = attn_nax_hd256,
            .attn_nax_hd128_prefill = attn_nax_hd128,
            .qmm_simd_8 = try own.make(l_qku, "qmm_simd_8"),
            .qmm_simd_16 = try own.make(l_qku, "qmm_simd_16"),
            .qmv_1 = try own.make(l_qku, "qmv_1"),
            .qmv_1_8col = try own.make(l_qku, "qmv_1_8col"),
            .qmv_1_sk2 = try own.make(l_qku, "qmv_1_sk2"),
            .qmv_1_narrow = try own.make(l_qku, "qmv_1_narrow"),
            .qmv_1_silu_mul = try own.make(l_qku, "qmv_1_silu_mul"),
            .qmv_1_silu_mul_sk4 = try own.make(l_qku, "qmv_1_silu_mul_sk4"),
            .qmv_1_argmax = try own.make(l_qku, "qmv_1_argmax"),
            .qmv_affine_any = try own.make(l_aff, "qmv_affine_any"),
            .qmm_affine_any = try own.make(l_aff, "qmm_affine_any"),
            .qmv_1_u6 = try own.make(l_aff, "qmv_1_u6"),
            .qmv_1_u6_argmax = try own.make(l_aff, "qmv_1_u6_argmax"),
            .qmv_turbo_u4_g64_r1 = try own.make(l_turbo, "qmv_turbo_u4_g64_r1"),
            .qmv_turbo_u4_g64_r2 = try own.make(l_turbo, "qmv_turbo_u4_g64_r2"),
            .qmv_turbo_u4_g64_r4 = try own.make(l_turbo, "qmv_turbo_u4_g64_r4"),
            .qmv_turbo_u6_g64_r1 = try own.make(l_turbo, "qmv_turbo_u6_g64_r1"),
            .qmv_turbo_u6_g64_r2 = try own.make(l_turbo, "qmv_turbo_u6_g64_r2"),
            .qmv_turbo_u6_g64_r4 = try own.make(l_turbo, "qmv_turbo_u6_g64_r4"),
            .qmv_1_u8 = try own.make(l_aff, "qmv_1_u8"),
            .qmv_1_u8_argmax = try own.make(l_aff, "qmv_1_u8_argmax"),
            .bf16_linear_mv1 = try own.make(l_aff, "bf16_linear_mv1"),
            .bf16_linear_mm = try own.make(l_aff, "bf16_linear_mm"),
            .bf16_linear_mm_fma = try own.make(l_aff, "bf16_linear_mm_fma"),
            .embed_lookup_any = try own.make(l_aff, "embed_lookup_any"),
            .embed_lookup = try own.make(l_norm, "embed_lookup"),
            .rms_norm_sums = try own.make(l_norm, "rms_norm_sums"),
            .add_rms_norm_sums = try own.make(l_norm, "add_rms_norm_sums"),
            .rms_norm_1_sg = try own.make(l_norm, "rms_norm_1_sg"),
            .rms_norm_1_wide = try own.make(l_norm, "rms_norm_1_wide"),
            .scale_bf16 = try own.make(l_norm, "scale_bf16"),
            .norm_res_norm_sums = try own.make(l_norm, "norm_res_norm_sums"),
            .lfm2_short_conv_sums = try own.make(l_norm, "lfm2_short_conv_sums"),
            .add_bias_bf16 = try own.make(l_norm, "add_bias_bf16"),
            .splice_vision_embs = try own.make(l_norm, "splice_vision_embs"),
            .gdn_norm_gate_sums = try own.make(l_norm, "gdn_norm_gate_sums"),
            .attn_qk_rope_store = try own.make(l_attn, "attn_qk_rope_store"),
            .attn_qk_rope_store_forked = try own.make(l_attn, "attn_qk_rope_store_forked"),
            .attn_flash_fused = try own.make(l_attn, "attn_flash_fused"),
            .attn_flash_forked = try own.make(l_attn, "attn_flash_forked"),
            .attn_flash_split = try own.make(l_attn, "attn_flash_split"),
            .attn_merge_gate_sums = try own.make(l_attn, "attn_merge_gate_sums"),
            .attn_std128_rope_store = try own.make(l_attn, "attn_std128_rope_store"),
            .attn_std128_flash = try own.make(l_attn, "attn_std128_flash"),
            .attn_std128_decode_1 = try own.make(l_attn, "attn_std128_decode_1"),
            .attn_qwen35_decode_1 = try own.make(l_attn, "attn_qwen35_decode_1"),
            .attn_std128_prefill = try own.make(l_attn, "attn_std128_prefill"),
            .attn_gen_rope_store = try own.make(l_attn, "attn_gen_rope_store"),
            .attn_gen_flash = try own.make(l_attn, "attn_gen_flash"),
            .mla_rms_norm_sums = try own.make(l_attn, "mla_rms_norm_sums"),
            .mla_q_rope = try own.make(l_attn, "mla_q_rope"),
            .mla_kv_a_norm_rope = try own.make(l_attn, "mla_kv_a_norm_rope"),
            .mla_kv_b_scatter = try own.make(l_attn, "mla_kv_b_scatter"),
            .mla_flash_attn = try own.make(l_attn, "mla_flash_attn"),
            .kv_compact_gather = try own.make(l_attn, "kv_compact_gather"),
            .kv_compact_scatter = try own.make(l_attn, "kv_compact_scatter"),
            .gu_activate_sums = try own.make(l_mlp, "gu_activate_sums"),
            .geglu_activate_sums = try own.make(l_mlp, "geglu_activate_sums"),
            .logit_softcap = try own.make(l_mlp, "logit_softcap"),
            .argmax_stage1 = try own.make(l_sample, "argmax_stage1"),
            .argmax_stage2 = try own.make(l_sample, "argmax_stage2"),
            .copy_u4 = try own.make(l_sample, "copy_u4"),
        };

        if (arch == .qwen35_hybrid) {
            const l_gdn = try own.compile(shaders.gdn_ops, .fast);
            p.gdn_lib = l_gdn;
            p.gdn_conv = try own.make(l_gdn, "gdn_conv");
            p.gdn_commit_history = try own.make(l_gdn, "gdn_commit_history");
            p.gdn_scan_1 = try own.make(l_gdn, "gdn_scan_1");
            p.gdn_scan_2 = try own.make(l_gdn, "gdn_scan_2");
            p.gdn_scan_4 = try own.make(l_gdn, "gdn_scan_4");
            p.gdn_scan_8 = try own.make(l_gdn, "gdn_scan_8");
            p.gdn_conv_batched = try own.make(l_gdn, "gdn_conv_batched");
            p.gdn_scan_batched = try own.make(l_gdn, "gdn_scan_batched");
            p.gdn_fused_step_1 = try own.make(l_gdn, "gdn_fused_step_1");
            p.gdn_conv_scan_split_1 = try own.make(l_gdn, "gdn_conv_scan_split_1");
            p.gdn_scan_record_corr = try own.make(l_gdn, "gdn_scan_record_corr");
            p.gdn_rewind_dual = try own.make(l_gdn, "gdn_rewind_dual");
            if (has_tensor_ops and own.hasRoom(1)) {
                if (ctx.compileSourceM4(shaders.gdn_chunk_nax, .fast)) |l_gcn| {
                    if (own.library(l_gcn)) |kept| {
                        p.gdn_chunk_nax_lib = kept;
                        p.gdn_chunk_wy_nax = own.maybe(kept, "gdn_chunk_wy_nax");
                        p.gdn_chunk_recur_nax = own.maybe(kept, "gdn_chunk_recur_nax");
                    } else |_| {}
                } else |_| {}
            }
        }
        if (arch == .nemotron_h or has_swiglu_moe) {
            const l_moe = try own.compile(shaders.moe, .fast);
            p.moe_lib = l_moe;
            p.moe_gate_logits = try own.make(l_moe, "moe_gate_logits");
            p.moe_topk_select = try own.make(l_moe, "moe_topk_select");
            p.moe_topk_select_sg = try own.make(l_moe, "moe_topk_select_sg");
            p.moe_expert_qmv = try own.make(l_moe, "moe_expert_qmv");
            p.moe_bucket_tokens = try own.make(l_moe, "moe_bucket_tokens");
            p.moe_expert_qmm_batched = try own.make(l_moe, "moe_expert_qmm_batched");
            p.moe_gather_x_sums = try own.make(l_moe, "moe_gather_x_sums");
            if (arch == .nemotron_h) {
                const l_mamba = try own.compile(shaders.mamba2, .fast);
                p.mamba_lib = l_mamba;
                p.mamba2_conv_silu = try own.make(l_mamba, "mamba2_conv_silu");
                p.mamba2_ssm_scan = try own.make(l_mamba, "mamba2_ssm_scan");
                p.mamba2_norm_gate_sums = try own.make(l_mamba, "mamba2_norm_gate_sums");
                p.mamba2_dec1_fused = try own.make(l_mamba, "mamba2_dec1_fused");
                p.relu2_sums = try own.make(l_moe, "relu2_sums");
                p.qmv_1_relu2 = try own.make(l_moe, "qmv_1_relu2");
                p.moe_combine_shared = try own.make(l_moe, "moe_combine_shared");
            }
            if (has_swiglu_moe) {
                p.moe_swiglu_gu_qk4_dual = try own.make(l_moe, "moe_swiglu_gu_qk4_dual");
                p.moe_down_combine_qk4 = try own.make(l_moe, "moe_down_combine_qk4");
                p.moe_swiglu_gu_qk4 = try own.make(l_moe, "moe_swiglu_gu_qk4");
                p.moe_swiglu_gu_affine = try own.make(l_moe, "moe_swiglu_gu_affine");
                p.moe_swiglu_dn_affine = try own.make(l_moe, "moe_swiglu_dn_affine");
                p.moe_swiglu_gu_bf16 = try own.make(l_moe, "moe_swiglu_gu_bf16");
                p.moe_swiglu_dn_bf16 = try own.make(l_moe, "moe_swiglu_dn_bf16");
                p.moe_shared_gate_scalar = try own.make(l_moe, "moe_shared_gate_scalar");
                p.moe_combine_swiglu = try own.make(l_moe, "moe_combine_swiglu");
            }
        }

        if (has_tfq3) {
            p.tfq3 = try Tfq3Pipes.compileInto(&own);
        }
        if (has_tfq5) {
            p.tfq5 = try Tfq5Pipes.compileInto(&own);
        }
        if (arch == .ergo) {
            p.ergo = try ErgoPipes.compileInto(&own);
        }

        return p;
    }

    pub fn deinit(self: *Pipelines) void {
        if (self.ergo) |*ep| ep.deinit();
        if (self.tfq5) |*t5| t5.deinit();
        if (self.tfq3) |*tp| tp.deinit();
        if (self.qk_16) |p| p.deinit();
        if (self.qk_32) |p| p.deinit();
        if (self.qk_48) |p| p.deinit();
        if (self.qk_64) |p| p.deinit();
        if (self.qk_64_nosplit) |p| p.deinit();
        if (self.moe_expert_qk16_batched) |p| p.deinit();
        if (self.moe_expert_qk64_batched) |p| p.deinit();
        if (self.moe_swiglu_qk64_batched) |p| p.deinit();
        if (self.moe_swiglu_gu_qk16_batched) |p| p.deinit();
        if (self.qmm_nax_u8_16) |p| p.deinit();
        if (self.qmm_nax_u8_32) |p| p.deinit();
        if (self.qmm_nax_u6_16) |p| p.deinit();
        if (self.bf16_linear_nax_16) |p| p.deinit();
        if (self.bf16_linear_nax_32) |p| p.deinit();
        if (self.attn_nax_hd256_prefill) |p| p.deinit();
        if (self.attn_nax_hd128_prefill) |p| p.deinit();
        self.qmm_simd_8.deinit();
        self.qmm_simd_16.deinit();
        self.qmv_1.deinit();
        self.qmv_1_8col.deinit();
        self.qmv_1_sk2.deinit();
        self.qmv_1_narrow.deinit();
        self.qmv_1_silu_mul.deinit();
        self.qmv_1_silu_mul_sk4.deinit();
        self.qmv_1_argmax.deinit();
        self.qmv_affine_any.deinit();
        self.qmm_affine_any.deinit();
        self.qmv_1_u6.deinit();
        self.qmv_1_u6_argmax.deinit();
        self.qmv_turbo_u4_g64_r1.deinit();
        self.qmv_turbo_u4_g64_r2.deinit();
        self.qmv_turbo_u4_g64_r4.deinit();
        self.qmv_turbo_u6_g64_r1.deinit();
        self.qmv_turbo_u6_g64_r2.deinit();
        self.qmv_turbo_u6_g64_r4.deinit();
        self.qmv_1_u8.deinit();
        self.qmv_1_u8_argmax.deinit();
        self.bf16_linear_mv1.deinit();
        self.bf16_linear_mm.deinit();
        self.bf16_linear_mm_fma.deinit();
        self.embed_lookup_any.deinit();
        self.embed_lookup.deinit();
        self.rms_norm_sums.deinit();
        self.add_rms_norm_sums.deinit();
        self.rms_norm_1_sg.deinit();
        self.rms_norm_1_wide.deinit();
        self.scale_bf16.deinit();
        self.norm_res_norm_sums.deinit();
        self.lfm2_short_conv_sums.deinit();
        self.add_bias_bf16.deinit();
        self.splice_vision_embs.deinit();
        self.gdn_norm_gate_sums.deinit();
        if (self.gdn_conv) |p| p.deinit();
        if (self.gdn_commit_history) |p| p.deinit();
        if (self.gdn_scan_1) |p| p.deinit();
        if (self.gdn_scan_2) |p| p.deinit();
        if (self.gdn_scan_4) |p| p.deinit();
        if (self.gdn_scan_8) |p| p.deinit();
        if (self.gdn_conv_batched) |p| p.deinit();
        if (self.gdn_scan_batched) |p| p.deinit();
        if (self.gdn_fused_step_1) |p| p.deinit();
        if (self.gdn_conv_scan_split_1) |p| p.deinit();
        if (self.gdn_scan_record_corr) |p| p.deinit();
        if (self.gdn_rewind_dual) |p| p.deinit();
        if (self.gdn_chunk_wy_nax) |p| p.deinit();
        if (self.gdn_chunk_recur_nax) |p| p.deinit();
        self.attn_qk_rope_store.deinit();
        self.attn_qk_rope_store_forked.deinit();
        self.attn_flash_fused.deinit();
        self.attn_flash_forked.deinit();
        self.attn_flash_split.deinit();
        self.attn_merge_gate_sums.deinit();
        self.attn_std128_rope_store.deinit();
        self.attn_std128_flash.deinit();
        self.attn_std128_decode_1.deinit();
        self.attn_qwen35_decode_1.deinit();
        self.attn_std128_prefill.deinit();
        self.attn_gen_rope_store.deinit();
        self.attn_gen_flash.deinit();
        self.mla_rms_norm_sums.deinit();
        self.mla_q_rope.deinit();
        self.mla_kv_a_norm_rope.deinit();
        self.mla_kv_b_scatter.deinit();
        self.mla_flash_attn.deinit();
        self.kv_compact_gather.deinit();
        self.kv_compact_scatter.deinit();
        self.gu_activate_sums.deinit();
        self.geglu_activate_sums.deinit();
        self.logit_softcap.deinit();
        self.argmax_stage1.deinit();
        self.argmax_stage2.deinit();
        self.copy_u4.deinit();
        if (self.mamba2_conv_silu) |p| p.deinit();
        if (self.mamba2_ssm_scan) |p| p.deinit();
        if (self.mamba2_norm_gate_sums) |p| p.deinit();
        if (self.mamba2_dec1_fused) |p| p.deinit();
        if (self.moe_gate_logits) |p| p.deinit();
        if (self.moe_topk_select) |p| p.deinit();
        if (self.relu2_sums) |p| p.deinit();
        if (self.qmv_1_relu2) |p| p.deinit();
        if (self.moe_expert_qmv) |p| p.deinit();
        if (self.moe_combine_shared) |p| p.deinit();
        if (self.moe_bucket_tokens) |p| p.deinit();
        if (self.moe_expert_qmm_batched) |p| p.deinit();
        if (self.moe_gather_x_sums) |p| p.deinit();
        if (self.moe_swiglu_gu_qk4) |p| p.deinit();
        if (self.moe_swiglu_gu_affine) |p| p.deinit();
        if (self.moe_swiglu_dn_affine) |p| p.deinit();
        if (self.moe_swiglu_gu_bf16) |p| p.deinit();
        if (self.moe_swiglu_dn_bf16) |p| p.deinit();
        if (self.moe_shared_gate_scalar) |p| p.deinit();
        if (self.moe_combine_swiglu) |p| p.deinit();
        if (self.moe_swiglu_gu_qk4_dual) |p| p.deinit();
        if (self.moe_down_combine_qk4) |p| p.deinit();
        if (self.moe_topk_select_sg) |p| p.deinit();
        if (self.lbf11) |*lb| lb.deinit();
        if (self.qk_m5_lib) |l| l.deinit();
        if (self.qk_prefill_lib) |l| l.deinit();
        if (self.nax_affine_lib) |l| l.deinit();
        if (self.attn_nax_lib) |l| l.deinit();
        if (self.gdn_lib) |l| l.deinit();
        if (self.gdn_chunk_nax_lib) |l| l.deinit();
        if (self.mamba_lib) |l| l.deinit();
        if (self.moe_lib) |l| l.deinit();
        for (self.libs) |l| l.deinit();
    }
};
