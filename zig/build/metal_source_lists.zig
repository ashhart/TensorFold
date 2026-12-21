/// Our Metal sources, compiled into one metallib that executables embed.
pub const kernels = [_][]const u8{
    "zig/kernels/metal/core/runtime_tests.metal",
    "zig/kernels/metal/nemotron/expert_rows_aot.metal",
    "zig/kernels/metal/nemotron/add_norm_moe_xs.metal", // for the hand-authored <4096,512,1> (add_norm_moe_xs_bolt) instantiation
};

/// Generated Nemotron kernels, also compiled under fast math as a control.
pub const kernel_deps = [_][]const u8{
    "zig/kernels/metal/nemotron/rowdot.h",
    "zig/kernels/metal/nemotron/expert_rows.metal",
};

pub const generated = kernels[1..];

/// Kimi K3's kernels: one metallib, sharing kimi_common.h.
pub const kimi_dir = "zig/kernels/metal/kimi";
pub const kimi_kernels = [_][]const u8{ "dense.metal", "dense_mma.metal", "norms.metal", "experts.metal", "kda.metal", "mla.metal", "synth.metal" };
pub const kimi_deps = [_][]const u8{
    "zig/kernels/metal/kimi/kimi_common.h",
    "zig/kernels/metal/core/fp4_e8m0.h",
    "zig/kernels/metal/core/mxfp4_experts.h",
};

/// NemoChonk (Mistral 5 Nano) kernels: one metallib, sharing nc_common.h.
pub const nemochonk_dir = "zig/kernels/metal/nemochonk";
pub const nemochonk_headers = [_][]const u8{ "nc_common.h", "dense_common.h", "experts_common.h", "gdp_common.h", "lbf11_common.h", "exl3_common.h" };
pub const nemochonk_kernels = [_][]const u8{
    "wide_res.metal",
    "wide_res_fast.metal",
    "norms_argmax.metal",
    "grammar_mask.metal",
    "dense_bf16.metal",
    "dense_bf16_nax.metal",
    "lbf11_pack.metal",
    "lbf11_dense.metal",
    "lbf11_sk.metal",
    "lbf11_nax.metal",
    "exl3_dense.metal",
    "exl3_dense_prefill.metal",
    "exl3_moe_plan.metal",
    "exl3_moe_dec.metal",
    "exl3_moe_prefill.metal",
    "experts.metal",
    "experts_nax.metal",
    "experts_nax_dec.metal",
    "experts_comp.metal",
    "experts_comp_nax.metal",
    "gdp_dec.metal",
    "gdp_dec8.metal",
    "gdp_round.metal",
    "gdp_chunk_wy.metal",
    "gdp_chunk_nax.metal",
    "gdp_tree.metal",
    "dsa.metal",
    "dsa_nax.metal",
    "dsa_long.metal",
    "dsa_tree.metal",
    "dflash2.metal",
    "dflash2_lbf11.metal",
    "vision.metal",
};

/// GLM-5.4 (glm_loop) kernels: one metallib, sharing gl_common.h.
pub const glm_loop_dir = "zig/kernels/metal/glm_loop";
pub const glm_loop_headers = [_][]const u8{"gl_common.h"};
pub const glm_loop_kernels = [_][]const u8{
    "gl_ops.metal",
    "gl_dense.metal",
    "gl_mla.metal",
    "gl_vision.metal",
    "gl_nax.metal",
};

/// Muse Glimmer 1.5 kernels: one metallib, sharing mg_common.h and mg_sioq_common.h.
pub const muse_glimmer_dir = "zig/kernels/metal/muse_glimmer";
pub const muse_glimmer_headers = [_][]const u8{ "mg_common.h", "mg_sioq_common.h" };
pub const muse_glimmer_deps = [_][]const u8{
    "zig/kernels/metal/core/sioq_hi6_lut64.metal",
};
pub const muse_glimmer_kernels = [_][]const u8{
    "mg_dense.metal",
    "mg_dense_fused.metal",
    "mg_q4k.metal",
    "mg_ops.metal",
    "mg_attn.metal",
    "mg_attn_nax.metal",
    "mg_dflash2.metal",
    "mg_dflash2_attn_nax.metal",
    "mg_dflash2_q8.metal",
    "mg_vision.metal",
    "mg_exl3_fuse.metal",
    "mg_sioq_quant.metal",
    "mg_sioq_hsq4.metal",
    "mg_sioq_simd.metal",
    "mg_sioq_qkvg_dec.metal",
    "mg_sioq_fused_nax.metal",
    "mg_sioq_fused_simd.metal",
};

/// Packed Nemotron kernels for compilers refusing uint4b_format (one AOT unit and its templates).
pub const nemotron_packed = [_][]const u8{
    "zig/kernels/metal/nemotron/coop_packed.metal",
};
pub const nemotron_packed_deps = [_][]const u8{
    "zig/kernels/metal/nemotron/coop.metal",
    "zig/kernels/metal/nemotron/coop_sk.metal",
    "zig/kernels/metal/nemotron/up_relu2.metal",
};
