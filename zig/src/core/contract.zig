//! The kernel contract every GPU kernel's test registers with: its spec, the gates and the input families.
pub const delta_slots_ref = @import("contract/delta_slots_ref.zig");
pub const inkling2_attn_ref = @import("contract/inkling2_attn_ref.zig");
pub const nemochonk_dsa_ref = @import("contract/nemochonk_dsa_ref.zig");
pub const inkling2_attn_xpu = @import("contract/inkling2_attn_xpu.zig");
pub const delta_slots_records = @import("contract/delta_slots_records.zig");
pub const gemma_moe = @import("contract/gemma_moe.zig");
pub const spec = @import("contract/contract.zig");
pub const gates = @import("contract/gates.zig");
/// A probe and its kernel published together: see contract/register.zig.
pub const register = @import("contract/register.zig").register;
/// Two allocated launch texts, both or neither: see contract/text_pair.zig.
pub const textPair = @import("contract/text_pair.zig").textPair;
pub const attention_pv = @import("contract/attention_pv.zig");
pub const rows = @import("contract/rows.zig");
/// A cell whose fp32 sum depends on its order, and a planted reversal: see contract/order_witness.zig.
pub const order_witness = @import("contract/order_witness.zig");
pub const reference_threads = @import("contract/reference_threads.zig");
pub const affine = @import("contract/affine.zig");
pub const steer = @import("contract/steer.zig");
pub const dense = @import("contract/dense.zig");
pub const norms_ref = @import("norms_ref.zig");
/// Exact FP8, MXFP4, NVFP4, EXL3 and TFQ3 weights: the one arithmetic every backend's suite compares with.
pub const quant = @import("quant_contract/root.zig");
/// NVFP4 round trip (Kolibri 1.1's K and V): the host rule the Metal round must equal bit for bit.
pub const nvfp4_round = @import("nvfp4_round.zig");
/// Index scores, top-k and lists (Kolibri 1.1's selection): the host rule the Metal kernels must equal bit for bit.
pub const index_rows = @import("index_rows.zig");
pub const bf16_round = @import("bf16_round");
pub const attention_range = @import("attention_range.zig");
pub const limits = @import("contract/limits.zig");
pub const inkling2_glue_metal_records = @import("contract/inkling2_glue_metal_records.zig");
pub const inkling2_dspark_metal_records = @import("contract/inkling2_dspark_metal_records.zig");
pub const inkling2_dflash2_metal_records = @import("contract/inkling2_dflash2_metal_records.zig");
pub const inkling2_semiar_metal_records = @import("contract/inkling2_semiar_metal_records.zig");
pub const inkling2_small_dspark_metal_records = @import("contract/inkling2_small_dspark_metal_records.zig");
pub const inkling2_loop_metal_records = @import("contract/inkling2_loop_metal_records.zig");
pub const inkling2_runtime_metal_records = @import("contract/inkling2_runtime_metal_records.zig");
pub const inkling2_tree_metal_records = @import("contract/inkling2_tree_metal_records.zig");
pub const lane_q8 = @import("contract/lane_q8_records.zig");
pub const q27_prompt = @import("contract/qwen27_prompt_records.zig");
pub const sensenova_linear_records = @import("contract/sensenova_linear_records.zig");
pub const registry = @import("contract/registry.zig");
pub const volta_cuda_records = @import("contract/volta_cuda_records.zig");
pub const h3_image_records = @import("contract/h3_image_records.zig");
pub const cubin = @import("contract/cubin.zig");
pub const hsaco = @import("contract/hsaco.zig");
pub const hip_records = @import("contract/hip_records.zig");
pub const vulkan_records = @import("contract/vulkan_records.zig");
pub const xpu_limits = @import("contract/xpu_limits.zig");
pub const xpu_records = @import("contract/xpu_records.zig");
pub const qwen3_asr_xpu_records = @import("contract/qwen3_asr_xpu_records.zig");
pub const nanbeige43_xpu_records = @import("contract/nanbeige43_xpu_records.zig");
pub const xpu_ref = @import("contract/xpu_ref.zig");
pub const xe2_dpas = @import("contract/xe2_dpas.zig");
pub const xe2_dpas_cases = @import("contract/xe2_dpas_cases.zig");
pub const zebin = @import("contract/zebin.zig");
pub const zeinfo = @import("contract/zeinfo.zig");
test {
    _ = vulkan_records;
    _ = h3_image_records;
}
test {
    _ = xpu_records;
    _ = qwen3_asr_xpu_records;
    _ = nanbeige43_xpu_records;
}
test {
    _ = xpu_ref;
}
test {
    _ = xe2_dpas;
    _ = xe2_dpas_cases;
    _ = @import("contract/xe2_dpas_test.zig");
}
test {
    _ = zebin;
    _ = zeinfo;
}
test {
    _ = @import("contract/qwen_served_records.zig");
    _ = @import("contract/delta_slots_records.zig");
    _ = @import("contract/q27_stack_records.zig");
    _ = @import("contract/vit_records.zig");
    _ = @import("contract/simd_pairs_records.zig");
    _ = @import("contract/simd_half_records.zig");
    _ = @import("contract/glm_rows_records.zig");
    _ = @import("contract/glm_tap_records.zig");
    _ = @import("contract/core_blocks_records.zig");
    _ = @import("contract/glm_dflash_records.zig");
    _ = @import("contract/row_wide_records.zig");
    _ = @import("contract/nemotron_experts_records.zig");
    _ = @import("contract/moss_image_records.zig");
    _ = @import("contract/idol_records.zig");
    _ = @import("contract/idol_dino_records.zig");
    _ = @import("contract/metal_pair_records.zig");
    _ = @import("contract/affine_gather_records.zig");
    _ = @import("contract/flint_records.zig");
    _ = @import("contract/ling_mla_records.zig");
    _ = @import("contract/ling_tfq6_records.zig");
    _ = @import("contract/ling_window_records.zig");
    _ = spec;
    _ = gates;
    _ = rows;
    _ = order_witness;
    _ = attention_pv;
    _ = affine;
    _ = reference_threads;
    _ = dense;
    _ = limits;
    _ = registry;
    _ = cubin;
    _ = hsaco;
    _ = hip_records;
    _ = inkling2_attn_ref;
    _ = nemochonk_dsa_ref;
    _ = inkling2_attn_xpu;
    _ = @import("contract/hip_records_qwen3.zig");
    _ = @import("contract/hip_records_families.zig");
    _ = @import("contract/fakes.zig");
    _ = sensenova_linear_records;
    _ = @import("contract/sensenova_mhc_records.zig");
    _ = volta_cuda_records;
}

test {
    _ = @import("contract/seed_test.zig");
}

pub const q27_stack_sums = @import("contract/q27_stack_sums.zig");
/// TFQ sym-int8 QSA block selection: certified dropped-mass bound or exact fallback (see contract/sym_int8_qsa.zig).
pub const sym_int8_qsa = @import("contract/sym_int8_qsa.zig");
test {
    _ = @import("contract/register.zig");
    _ = @import("contract/text_pair.zig");
    _ = q27_stack_sums;
    _ = sym_int8_qsa;
    _ = quant;
}

test {
    _ = gemma_moe;
}
