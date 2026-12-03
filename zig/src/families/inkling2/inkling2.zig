//! Inkling 2 Small (model_type inkling2) on CUDA: config, chat, reply split, admission, kernels, EXL3 weights, forward.

pub const image = @import("image.zig");
pub const vision = @import("vision.zig");
pub const shape = @import("shape.zig");
pub const kernels = @import("kernels.zig");
pub const ops = @import("ops.zig");
pub const proj_group = @import("proj_group.zig");
pub const shard = @import("shard.zig");
pub const exl3 = @import("exl3.zig");
pub const pack_weights = @import("pack_weights.zig");
pub const bf16_prompt = @import("bf16_prompt.zig");
pub const experts = @import("experts.zig");
pub const modelopt = @import("modelopt.zig");
pub const loop = @import("loop.zig");
pub const kept_state = @import("kept_state.zig");
pub const loop_model = @import("loop_model.zig");
pub const loop_math_cuda = @import("loop_math_cuda.zig");
pub const native = @import("cuda_native.zig");
pub const dspark_ops = @import("dspark_ops.zig");
pub const cuda_dflash2_config = @import("cuda_dflash2_config.zig");
pub const cuda_dflash2_weights = @import("cuda_dflash2_weights.zig");
pub const cuda_dflash2_ops = @import("cuda_dflash2_ops.zig");
pub const cuda_dflash2 = @import("cuda_dflash2.zig");
pub const pictures = @import("pictures.zig");
pub const chat = @import("chat.zig");
pub const admit = @import("admit.zig");
pub const forward = @import("forward.zig");
pub const prompt_dense = @import("prompt_dense.zig");
pub const sampler = @import("sampler.zig");
pub const kept = @import("kept.zig");
pub const engine = @import("engine.zig");
pub const follow = @import("follow.zig");
pub const lanes = @import("lanes.zig");
pub const native_exl3 = @import("native.zig");

/// config.json's name in the release.
pub const model_type = "inkling2";

test {
    _ = image;
    _ = vision;
    _ = shape;
    _ = kernels;
    _ = ops;
    _ = proj_group;
    _ = shard;
    _ = exl3;
    _ = pack_weights;
    _ = bf16_prompt;
    _ = experts;
    _ = modelopt;
    _ = native;
    _ = loop;
    _ = kept_state;
    _ = loop_model;
    _ = loop_math_cuda;
    _ = dspark_ops;
    _ = cuda_dflash2_config;
    _ = cuda_dflash2_weights;
    _ = cuda_dflash2_ops;
    _ = cuda_dflash2;
    _ = @import("cuda_disk.zig");
    _ = @import("shared_kernels_test.zig");
    _ = @import("loop_round.zig");
    _ = @import("loop_graph_test.zig");
    _ = pictures;
    _ = chat;
    _ = admit;
    _ = forward;
    _ = prompt_dense;
    _ = sampler;
    _ = kept;
    _ = engine;
    _ = follow;
    _ = lanes;
    _ = native_exl3;
}
