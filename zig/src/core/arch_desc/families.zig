//! The five released families as data: their sizes, the steps their decode runs, and whose bits each step keeps.
const desc = @import("desc.zig");

const ArchDesc = desc.ArchDesc;

pub const all = [_]ArchDesc{ deepseek_v41, glm_loop, qwen4_moe, muse_glimmer, nemochonk };

/// Every step with the family's own bits.
fn own(comptime family: desc.Family, comptime ops: []const desc.Op) []const desc.Need {
    const needs = comptime blk: {
        var out: [ops.len]desc.Need = undefined;
        for (ops, &out) |op, *need| need.* = .{ .op = op, .like = family };
        break :blk out;
    };
    return &needs;
}

pub const deepseek_v41: ArchDesc = .{
    .title = "DeepSeek-V4.1",
    .model_types = &.{ "deepseek_v41", "deepseek_v41_text" },
    .backends = &.{ .metal, .cuda },
    .shape = .{
        .vocab = 129280,
        .hidden = 5120,
        .layers = 40,
        .heads = 64,
        .kv_heads = 1,
        .head_dim = 512,
        .eps = 1e-20,
        .window = 128,
        .streams = 4,
        .index = .{ .heads = 32, .dim = 128, .top = 512, .pool = 2, .block = 8, .block_top = 2048 },
        .experts = .{ .count = 384, .picks = 6, .width = 2304, .scale = 1.5, .score = .sqrt_softplus },
    },
    .needs = own(.deepseek_v41, &.{
        .embed,        .norm,          .stream_read, .stream_mix,  .stream_write, .dense,
        .packed_dense, .rotate_in,     .rotate_out,  .positions,   .index_key,    .index_scores,
        .index_select, .index_blocks,  .attend,      .act,         .route,        .expert_plan,
        .expert_in,    .expert_out,    .expert_mix,  .memory_gate, .memory_add,   .greedy,
        .draft_top,    .vision_attend,
    }),
    .gaps = &.{
        .{ .on = .cuda, .op = .index_key, .why = "a captured Triton kernel, whose text is not in the tree" },
        .{ .on = .cuda, .op = .index_scores, .why = "a captured Triton kernel, whose text is not in the tree" },
        .{ .on = .cuda, .op = .vision_attend, .why = "the CUDA engine has no vision tower" },
    },
};

pub const glm_loop: ArchDesc = .{
    .title = "GLM-5.4",
    .model_types = &.{ "glm_loop", "glm_loop_text" },
    .backends = &.{.metal},
    .shape = .{
        .vocab = 154880,
        .hidden = 6144,
        .layers = 78,
        .heads = 64,
        .kv_heads = 64,
        .head_dim = 256,
        .eps = 1e-5,
        .window = 128,
        .index = .{ .heads = 32, .dim = 128, .top = 2048 },
        .experts = .{ .count = 256, .picks = 8, .width = 2048, .scale = 2.5, .score = .sigmoid },
    },
    .needs = own(.glm_loop, &.{
        .embed,        .norm,       .add_norm,     .add,          .region_gate,  .dense,
        .packed_dense, .positions,  .index_key,    .index_scores, .index_select, .latent_query,
        .latent_value, .attend,     .attend_merge, .act,          .route,        .expert_plan,
        .expert_in,    .expert_out, .expert_mix,   .grammar_mask, .greedy,       .vision_attend,
    }),
};

pub const qwen4_moe: ArchDesc = .{
    .title = "Qwen4-MoE",
    .model_types = &.{ "qwen4_moe", "qwen4_moe_text" },
    .backends = &.{ .metal, .cuda },
    .shape = .{
        .vocab = 248320,
        .hidden = 2048,
        .layers = 40,
        .heads = 16,
        .kv_heads = 2,
        .head_dim = 256,
        .eps = 1e-6,
        .streams = 4,
        .index = .{ .heads = 4, .dim = 128, .top = 512, .pool = 4 },
        .experts = .{ .count = 256, .picks = 8, .width = 512, .score = .softmax },
        .delta = .{ .key_heads = 16, .value_heads = 32, .key_dim = 128, .value_dim = 128 },
    },
    .needs = own(.qwen4_moe, &.{
        .embed,        .norm,       .stream_read,  .stream_mix, .stream_write, .dense,
        .packed_dense, .rotate_in,  .rotate_out,   .positions,  .index_key,    .index_scores,
        .index_select, .attend,     .attend_merge, .delta_step, .delta_norm,   .act,
        .route,        .expert_in,  .expert_out,   .expert_mix, .memory_gate,  .memory_add,
        .grammar_mask, .greedy,     .draft_norm,   .draft_conv, .draft_act,    .draft_attend,
        .draft_top,    .draft_walk,
    }),
    .gaps = &.{
        .{ .on = .metal, .op = .draft_walk, .why = "the host walks the candidates it reads back" },
    },
};

pub const muse_glimmer: ArchDesc = .{
    .title = "Muse Glimmer 1.5 (30B)",
    .model_types = &.{ "muse_glimmer", "muse_glimmer_text" },
    .backends = &.{ .metal, .cuda },
    .shape = .{
        .vocab = 202048,
        .hidden = 6656,
        .layers = 52,
        .heads = 32,
        .kv_heads = 2,
        .head_dim = 128,
        .eps = 1e-5,
        .window = 2048,
    },
    .needs = own(.muse_glimmer, &.{
        .embed,      .norm,       .add_norm,     .dense,        .packed_dense, .rotate_in,
        .rotate_out, .positions,  .attend,       .attend_merge, .act,          .greedy,
        .draft_norm, .draft_conv, .draft_attend, .draft_top,    .draft_walk,   .vision_attend,
    }),
    .gaps = &.{
        .{ .on = .cuda, .op = .dense, .why = "cuBLASLt runs the BF16 and FP16 products" },
    },
};

pub const nemochonk: ArchDesc = .{
    .title = "Mistral 5 Nano (NemoChonk-95B)",
    .model_types = &.{ "mistral_large5", "nemochonk" },
    .backends = &.{ .metal, .cuda },
    .shape = .{
        .vocab = 262144,
        .hidden = 3072,
        // Mixers and feed-forwards counted one by one, as the configuration does: 40 blocks.
        .layers = 72,
        .heads = 16,
        .kv_heads = 1,
        .head_dim = 256,
        .eps = 1e-5,
        .streams = 3,
        .index = .{ .heads = 4, .dim = 128, .top = 2048 },
        .experts = .{ .count = 512, .picks = 10, .width = 4096, .latent = 768, .scale = 3.16, .score = .sigmoid },
        .delta = .{ .key_heads = 24, .value_heads = 24, .key_dim = 128, .value_dim = 64, .updates = 3 },
    },
    .needs = own(.nemochonk, &.{
        .embed,        .norm,         .add_norm,      .add,          .stream_read, .stream_write,
        .dense,        .packed_dense, .rotate_in,     .rotate_out,   .positions,   .index_key,
        .index_scores, .index_select, .attend,        .attend_merge, .delta_step,  .delta_norm,
        .act,          .route,        .expert_plan,   .expert_in,    .expert_out,  .expert_mix,
        .grammar_mask, .greedy,       .draft_norm,    .draft_conv,   .draft_act,   .draft_attend,
        .draft_top,    .draft_walk,   .vision_attend,
    }),
    .gaps = &.{
        .{ .on = .metal, .op = .act, .why = "the dense and expert kernels apply it to their own output" },
        .{ .on = .cuda, .op = .grammar_mask, .why = "the host masks the logits it reads back" },
    },
};
