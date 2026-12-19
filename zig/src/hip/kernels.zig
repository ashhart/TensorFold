//! The model-free kernels' code objects, built by hipcc for -Dhip-arch and embedded, one a source group.
const objects = @import("hip_kernels");

/// The source groups of zig/kernels/hip, in the order the build embeds them.
pub const Group = enum {
    ops,
    act,
    attention,
    gated_delta,
    prefill,
    decode,
    plan,
    affine_tiles,
    affine_dot2,
    flashnext,
    mamba,
    glm_ocr,
    joint_schema,
    lighton_ocr,
    qwen_vision,
    draft,
    exl3,
    plan_rows,
    inkling2,
    dsv41,
    inkling2_loop,
    inkling2_experts,
    inkling2_dense,
    inkling2_logits,
    inkling2_conv,
    tfq6,
    inkling2_norms,
    dsv41_route,
    affine_pair,
    gdn_wy,
    exl3_moe,
    exl3_dense,
    exl3_dense_fused,
    exl3_w4a8,
    exl3_w4a8_ptw1,
    exl3_dense_fp8,
};
pub const group_count = @typeInfo(Group).@"enum".field_names.len;

/// The architecture the objects were built for; the loader takes them only on that device.
pub const arch: []const u8 = objects.arch;

/// The objects in `Group` order; empty in a build without hipcc.
pub const images: [group_count][]align(8) const u8 = objects.images;
