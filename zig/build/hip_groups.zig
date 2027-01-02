//! The model-free HIP kernels' source groups, in zig/src/hip/kernels.zig's Group order.

/// A group's source and whether it compiles with IEEE arithmetic (`strict`: -O2 -fno-fast-math, IEEE denormals).
pub const Source = struct { path: []const u8, strict: bool = false };

/// Family suffix after mg_attention. Keep the shared source ordinals unchanged.
pub const nemochonk = @import("nemochonk_hip.zig").groups(Source);

pub const groups = [_]Source{
    .{ .path = "ops/ops.hip" },
    .{ .path = "ops/act.hip" },
    .{ .path = "attention/attention.hip" },
    .{ .path = "recurrence/gated_delta.hip" },
    .{ .path = "attention/prefill.hip" },
    .{ .path = "decode/decode.hip" },
    .{ .path = "decode/plan.hip" },
    .{ .path = "tiles/dot2_tiles.hip" },
    .{ .path = "tiles/dot2.hip" },
    .{ .path = "flashnext/flashnext.hip" },
    .{ .path = "recurrence/mamba.hip" },
    .{ .path = "glm_ocr/pointwise.hip" },
    .{ .path = "joint_schema/joint_schema.hip" },
    .{ .path = "lighton_ocr.hip", .strict = true },
    .{ .path = "qwen_vision.hip", .strict = true },
    .{ .path = "draft/draft.hip" },
    .{ .path = "exl3/exl3.hip" },
    .{ .path = "decode/plan_rows.hip" },
    .{ .path = "inkling2/attention.hip", .strict = true },
    .{ .path = "deepseek_v41/topk512.hip" },
    .{ .path = "inkling2/loop.hip", .strict = true },
    .{ .path = "inkling2/experts.hip", .strict = true },
    .{ .path = "inkling2/dense.hip", .strict = true },
    .{ .path = "inkling2/logits.hip", .strict = true },
    .{ .path = "inkling2/conv.hip", .strict = true },
    .{ .path = "quant/tfq6_moe.hip", .strict = true },
    .{ .path = "inkling2/norms.hip", .strict = true },
    .{ .path = "deepseek_v41/route.hip", .strict = true },
    .{ .path = "tiles/affine_pair.hip" },
    .{ .path = "tiles/affine_slim.hip" },
    .{ .path = "exl3/exl3_hc_fused.hip" },
    .{ .path = "exl3/exl3_mul24.hip" },
    .{ .path = "draft/attn_wmma.hip" },
};
