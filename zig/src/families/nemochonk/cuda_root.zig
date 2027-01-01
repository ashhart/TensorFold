// Native CUDA SM12.1 root module for Mistral 5 Nano (NemoChonk).
pub const config = @import("config.zig");
pub const kernel_types = @import("cuda/kernel_types.zig");
pub const head_screen = @import("cuda/head_screen.zig");
pub const kernels = @import("cuda/kernels.zig");
pub const kernels_exl3 = @import("cuda/kernels_exl3.zig");
pub const shards = @import("cuda/shards.zig");
pub const vision_geometry = @import("cuda/vision_geometry.zig");
pub const vision_kernels = @import("cuda/vision_kernels.zig");
pub const vision = @import("cuda/vision.zig");
pub const weight_types = @import("cuda/weight_types.zig");
pub const weights_lbf11 = @import("cuda/weights_lbf11.zig");
pub const weights_exl3 = @import("cuda/weights_exl3.zig");
pub const weights = @import("cuda/weights.zig");
pub const l2_persist = @import("cuda/l2_persist.zig");
pub const state = @import("cuda/state.zig");
pub const round = @import("cuda/round.zig");
pub const layer = @import("cuda/layer.zig");
pub const taps = @import("cuda/taps.zig");
pub const backend_taps = @import("cuda/backend_taps.zig");
pub const forward = @import("cuda/forward.zig");
pub const tree_draft = @import("cuda/tree_draft.zig");
pub const dflash2_config = @import("cuda/dflash2_config.zig");
pub const dflash2_kernels = @import("cuda/dflash2_kernels.zig");
pub const dflash2_graphs = @import("cuda/dflash2_graphs.zig");
pub const dflash2_weights = @import("cuda/dflash2_weights.zig");
pub const dflash2_state = @import("cuda/dflash2_state.zig");
pub const dflash2_forward = @import("cuda/dflash2_forward.zig");
pub const dflash2 = @import("cuda/dflash2.zig");
pub const snapshot = @import("cuda/snapshot.zig");
pub const backend = @import("cuda/backend.zig");

const std = @import("std");

test {
    _ = config;
    _ = head_screen;
    _ = kernels_exl3;
    _ = weights_exl3;
    _ = @import("cuda/weights_exl3_test.zig");
    _ = @import("cuda/tfsnap_lane_test.zig");
    _ = taps;
    _ = dflash2_config;
    _ = dflash2_graphs;
    _ = dflash2;
    _ = @import("cuda/dflash2_graph_test.zig");
    _ = l2_persist;
    _ = state;
    _ = @import("cuda/target_round.zig");
    _ = @import("cuda/tp.zig");
    _ = @import("cuda/tp_identity.zig");
    _ = @import("cuda/tp_startup.zig");
    _ = @import("cuda/backend_tp.zig");
    _ = shards;
    _ = vision_geometry;
    _ = vision_kernels;
    _ = vision;
    _ = @import("cuda/vision_refusal_test.zig");
    _ = @import("cuda/backend_helpers.zig");
    _ = @import("cuda/kernels_dense.zig");
    _ = @import("cuda/dsa_war_test.zig");
    std.testing.refAllDecls(layer);
    std.testing.refAllDecls(forward);
    std.testing.refAllDecls(backend);
}

test "nemochonk cuda backend facts analyze cleanly" {
    _ = &backend.CudaBackend.facts;
}
