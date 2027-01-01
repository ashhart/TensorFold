//! Inkling 2 Small (model_type inkling2) on CUDA: config, chat, reply split, admission, kernels, EXL3 weights, forward.

pub const image = @import("image.zig");
pub const vision = @import("vision.zig");
pub const cuda_vision = @import("cuda_vision.zig");
pub const kernels = @import("kernels.zig");
pub const ops = @import("ops.zig");
pub const proj_group = @import("cuda").exl3.proj_group;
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
pub const cuda_pack = @import("cuda_pack.zig");

/// config.json's name in the release.
pub const model_type = "inkling2";

test {
    _ = image;
    _ = vision;
    _ = kernels;
    _ = ops;
    _ = proj_group;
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
    _ = @import("loop_masks_test.zig");
    _ = @import("loop_prompt_rows.zig");
    _ = @import("cuda_round_costs.zig");
    _ = cuda_pack;
    _ = @import("cuda_vision_test.zig");
    _ = @import("loop_scratch.zig");
    _ = @import("loop_scratch_test.zig");
    _ = @import("loop_l2_test.zig");
}
