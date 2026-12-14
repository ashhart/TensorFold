//! Model parameter and pipeline declarations moved without arithmetic changes.
const owner_mod = @import("model.zig");
const ErgoPipes = owner_mod.ErgoPipes;
const Pipeline = owner_mod.Pipeline;
const Tfq3Pipes = owner_mod.Tfq3Pipes;
const Tfq5Pipes = owner_mod.Tfq5Pipes;
const cfg_mod = owner_mod.cfg_mod;
const mtl = owner_mod.mtl;
const shaders = owner_mod.shaders;

pub const Pipelines = struct {
    libs: [6]mtl.Library, // qk_universal, norm_ops, attention, mlp_ops, sample, affine_any
    gdn_lib: ?mtl.Library = null,
    mamba_lib: ?mtl.Library = null,
    moe_lib: ?mtl.Library = null,
    qk_m5_lib: ?mtl.Library = null,
    qk_prefill_lib: ?mtl.Library = null,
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

    pub fn compile(ctx: *mtl.Context, arch: cfg_mod.Arch, has_tfq3: bool, has_tfq5: bool, has_swiglu_moe: bool) !Pipelines {
        const l_qku = try ctx.compileSource(shaders.qk_universal, .fast);
        const l_norm = try ctx.compileSource(shaders.norm_ops, .fast);
        const l_attn = try ctx.compileSource(shaders.attention, .fast);
        const l_mlp = try ctx.compileSource(shaders.mlp_ops, .fast);
        const l_sample = try ctx.compileSource(shaders.sample, .fast);
        const l_aff = try ctx.compileSource(shaders.affine_any, .fast);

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
        var has_tensor_ops = false;

        if (!ctx.force_simd) {
            if (ctx.compileSourceM4(shaders.qk, .fast)) |l_qk| {
                const p16 = ctx.makePipeline(l_qk, "qk_16") catch null;
                const p32 = if (p16 != null) ctx.makePipeline(l_qk, "qk_32") catch null else null;
                const p48 = if (p32 != null) ctx.makePipeline(l_qk, "qk_48") catch null else null;
                const p64 = if (p48 != null) ctx.makePipeline(l_qk, "qk_64") catch null else null;
                if (p16 != null and p32 != null and p48 != null and p64 != null) {
                    qk_m5_lib = l_qk;
                    qk_16 = p16;
                    qk_32 = p32;
                    qk_48 = p48;
                    qk_64 = p64;
                    if (arch == .nemotron_h or has_swiglu_moe) {
                        moe_qk16 = ctx.makePipeline(l_qk, "moe_expert_qk16_batched") catch null;
                    }
                    has_tensor_ops = true;
                } else {
                    if (p64) |p| p.deinit();
                    if (p48) |p| p.deinit();
                    if (p32) |p| p.deinit();
                    if (p16) |p| p.deinit();
                    l_qk.deinit();
                }
            } else |_| {}
        }
        if (has_tensor_ops and (owner_mod.Model.use_nosplit or owner_mod.Model.use_batched_moe)) {
            if (ctx.compileSourceM4(shaders.qk_prefill, .fast)) |lib| {
                qk_prefill_lib = lib;
                qk_64_nosplit = ctx.makePipeline(lib, "qk_64_nosplit") catch null;
                if (arch == .nemotron_h or has_swiglu_moe) {
                    moe_qk64 = ctx.makePipeline(lib, "moe_expert_qk64_batched") catch null;
                }
                if (has_swiglu_moe) moe_swiglu_qk64 = ctx.makePipeline(lib, "moe_swiglu_qk64_batched") catch null;
            } else |_| {}
        }
        ctx.has_tensor_ops = has_tensor_ops;

        var p = Pipelines{
            .libs = .{ l_qku, l_norm, l_attn, l_mlp, l_sample, l_aff },
            .qk_m5_lib = qk_m5_lib,
            .qk_prefill_lib = qk_prefill_lib,
            .has_tensor_ops = has_tensor_ops,
            .qk_16 = qk_16,
            .qk_32 = qk_32,
            .qk_48 = qk_48,
            .qk_64 = qk_64,
            .qk_64_nosplit = qk_64_nosplit,
            .moe_expert_qk16_batched = moe_qk16,
            .moe_expert_qk64_batched = moe_qk64,
            .moe_swiglu_qk64_batched = moe_swiglu_qk64,
            .qmm_simd_8 = try ctx.makePipeline(l_qku, "qmm_simd_8"),
            .qmm_simd_16 = try ctx.makePipeline(l_qku, "qmm_simd_16"),
            .qmv_1 = try ctx.makePipeline(l_qku, "qmv_1"),
            .qmv_1_8col = try ctx.makePipeline(l_qku, "qmv_1_8col"),
            .qmv_1_sk2 = try ctx.makePipeline(l_qku, "qmv_1_sk2"),
            .qmv_1_narrow = try ctx.makePipeline(l_qku, "qmv_1_narrow"),
            .qmv_1_silu_mul = try ctx.makePipeline(l_qku, "qmv_1_silu_mul"),
            .qmv_1_silu_mul_sk4 = try ctx.makePipeline(l_qku, "qmv_1_silu_mul_sk4"),
            .qmv_1_argmax = try ctx.makePipeline(l_qku, "qmv_1_argmax"),
            .qmv_affine_any = try ctx.makePipeline(l_aff, "qmv_affine_any"),
            .qmm_affine_any = try ctx.makePipeline(l_aff, "qmm_affine_any"),
            .bf16_linear_mv1 = try ctx.makePipeline(l_aff, "bf16_linear_mv1"),
            .bf16_linear_mm = try ctx.makePipeline(l_aff, "bf16_linear_mm"),
            .bf16_linear_mm_fma = try ctx.makePipeline(l_aff, "bf16_linear_mm_fma"),
            .embed_lookup_any = try ctx.makePipeline(l_aff, "embed_lookup_any"),
            .embed_lookup = try ctx.makePipeline(l_norm, "embed_lookup"),
            .rms_norm_sums = try ctx.makePipeline(l_norm, "rms_norm_sums"),
            .add_rms_norm_sums = try ctx.makePipeline(l_norm, "add_rms_norm_sums"),
            .rms_norm_1_sg = try ctx.makePipeline(l_norm, "rms_norm_1_sg"),
            .rms_norm_1_wide = try ctx.makePipeline(l_norm, "rms_norm_1_wide"),
            .scale_bf16 = try ctx.makePipeline(l_norm, "scale_bf16"),
            .norm_res_norm_sums = try ctx.makePipeline(l_norm, "norm_res_norm_sums"),
            .lfm2_short_conv_sums = try ctx.makePipeline(l_norm, "lfm2_short_conv_sums"),
            .add_bias_bf16 = try ctx.makePipeline(l_norm, "add_bias_bf16"),
            .splice_vision_embs = try ctx.makePipeline(l_norm, "splice_vision_embs"),
            .gdn_norm_gate_sums = try ctx.makePipeline(l_norm, "gdn_norm_gate_sums"),
            .attn_qk_rope_store = try ctx.makePipeline(l_attn, "attn_qk_rope_store"),
            .attn_qk_rope_store_forked = try ctx.makePipeline(l_attn, "attn_qk_rope_store_forked"),
            .attn_flash_fused = try ctx.makePipeline(l_attn, "attn_flash_fused"),
            .attn_flash_forked = try ctx.makePipeline(l_attn, "attn_flash_forked"),
            .attn_flash_split = try ctx.makePipeline(l_attn, "attn_flash_split"),
            .attn_merge_gate_sums = try ctx.makePipeline(l_attn, "attn_merge_gate_sums"),
            .attn_std128_rope_store = try ctx.makePipeline(l_attn, "attn_std128_rope_store"),
            .attn_std128_flash = try ctx.makePipeline(l_attn, "attn_std128_flash"),
            .attn_std128_decode_1 = try ctx.makePipeline(l_attn, "attn_std128_decode_1"),
            .attn_qwen35_decode_1 = try ctx.makePipeline(l_attn, "attn_qwen35_decode_1"),
            .attn_std128_prefill = try ctx.makePipeline(l_attn, "attn_std128_prefill"),
            .attn_gen_rope_store = try ctx.makePipeline(l_attn, "attn_gen_rope_store"),
            .attn_gen_flash = try ctx.makePipeline(l_attn, "attn_gen_flash"),
            .mla_rms_norm_sums = try ctx.makePipeline(l_attn, "mla_rms_norm_sums"),
            .mla_q_rope = try ctx.makePipeline(l_attn, "mla_q_rope"),
            .mla_kv_a_norm_rope = try ctx.makePipeline(l_attn, "mla_kv_a_norm_rope"),
            .mla_kv_b_scatter = try ctx.makePipeline(l_attn, "mla_kv_b_scatter"),
            .mla_flash_attn = try ctx.makePipeline(l_attn, "mla_flash_attn"),
            .kv_compact_gather = try ctx.makePipeline(l_attn, "kv_compact_gather"),
            .kv_compact_scatter = try ctx.makePipeline(l_attn, "kv_compact_scatter"),
            .gu_activate_sums = try ctx.makePipeline(l_mlp, "gu_activate_sums"),
            .geglu_activate_sums = try ctx.makePipeline(l_mlp, "geglu_activate_sums"),
            .logit_softcap = try ctx.makePipeline(l_mlp, "logit_softcap"),
            .argmax_stage1 = try ctx.makePipeline(l_sample, "argmax_stage1"),
            .argmax_stage2 = try ctx.makePipeline(l_sample, "argmax_stage2"),
            .copy_u4 = try ctx.makePipeline(l_sample, "copy_u4"),
        };

        if (arch == .qwen35_hybrid) {
            const l_gdn = try ctx.compileSource(shaders.gdn_ops, .fast);
            p.gdn_lib = l_gdn;
            p.gdn_conv = try ctx.makePipeline(l_gdn, "gdn_conv");
            p.gdn_commit_history = try ctx.makePipeline(l_gdn, "gdn_commit_history");
            p.gdn_scan_1 = try ctx.makePipeline(l_gdn, "gdn_scan_1");
            p.gdn_scan_2 = try ctx.makePipeline(l_gdn, "gdn_scan_2");
            p.gdn_scan_4 = try ctx.makePipeline(l_gdn, "gdn_scan_4");
            p.gdn_scan_8 = try ctx.makePipeline(l_gdn, "gdn_scan_8");
            p.gdn_conv_batched = try ctx.makePipeline(l_gdn, "gdn_conv_batched");
            p.gdn_scan_batched = try ctx.makePipeline(l_gdn, "gdn_scan_batched");
            p.gdn_fused_step_1 = try ctx.makePipeline(l_gdn, "gdn_fused_step_1");
            p.gdn_conv_scan_split_1 = try ctx.makePipeline(l_gdn, "gdn_conv_scan_split_1");
            p.gdn_scan_record_corr = try ctx.makePipeline(l_gdn, "gdn_scan_record_corr");
            p.gdn_rewind_dual = try ctx.makePipeline(l_gdn, "gdn_rewind_dual");
        }
        if (arch == .nemotron_h or has_swiglu_moe) {
            const l_moe = try ctx.compileSource(shaders.moe, .fast);
            p.moe_lib = l_moe;
            p.moe_gate_logits = try ctx.makePipeline(l_moe, "moe_gate_logits");
            p.moe_topk_select = try ctx.makePipeline(l_moe, "moe_topk_select");
            p.moe_expert_qmv = try ctx.makePipeline(l_moe, "moe_expert_qmv");
            p.moe_bucket_tokens = try ctx.makePipeline(l_moe, "moe_bucket_tokens");
            p.moe_expert_qmm_batched = try ctx.makePipeline(l_moe, "moe_expert_qmm_batched");
            p.moe_gather_x_sums = try ctx.makePipeline(l_moe, "moe_gather_x_sums");
            if (arch == .nemotron_h) {
                const l_mamba = try ctx.compileSource(shaders.mamba2, .fast);
                p.mamba_lib = l_mamba;
                p.mamba2_conv_silu = try ctx.makePipeline(l_mamba, "mamba2_conv_silu");
                p.mamba2_ssm_scan = try ctx.makePipeline(l_mamba, "mamba2_ssm_scan");
                p.mamba2_norm_gate_sums = try ctx.makePipeline(l_mamba, "mamba2_norm_gate_sums");
                p.relu2_sums = try ctx.makePipeline(l_moe, "relu2_sums");
                p.qmv_1_relu2 = try ctx.makePipeline(l_moe, "qmv_1_relu2");
                p.moe_combine_shared = try ctx.makePipeline(l_moe, "moe_combine_shared");
            }
            if (has_swiglu_moe) {
                p.moe_swiglu_gu_qk4 = try ctx.makePipeline(l_moe, "moe_swiglu_gu_qk4");
                p.moe_swiglu_gu_affine = try ctx.makePipeline(l_moe, "moe_swiglu_gu_affine");
                p.moe_swiglu_dn_affine = try ctx.makePipeline(l_moe, "moe_swiglu_dn_affine");
                p.moe_swiglu_gu_bf16 = try ctx.makePipeline(l_moe, "moe_swiglu_gu_bf16");
                p.moe_swiglu_dn_bf16 = try ctx.makePipeline(l_moe, "moe_swiglu_dn_bf16");
                p.moe_shared_gate_scalar = try ctx.makePipeline(l_moe, "moe_shared_gate_scalar");
                p.moe_combine_swiglu = try ctx.makePipeline(l_moe, "moe_combine_swiglu");
            }
        }

        if (has_tfq3) {
            p.tfq3 = try Tfq3Pipes.compile(ctx);
        }
        if (has_tfq5) {
            p.tfq5 = try Tfq5Pipes.compile(ctx);
        }
        if (arch == .ergo) {
            p.ergo = try ErgoPipes.compile(ctx);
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
        if (self.qk_m5_lib) |l| l.deinit();
        if (self.qk_prefill_lib) |l| l.deinit();
        if (self.gdn_lib) |l| l.deinit();
        if (self.mamba_lib) |l| l.deinit();
        if (self.moe_lib) |l| l.deinit();
        for (self.libs) |l| l.deinit();
    }
};
