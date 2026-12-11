//! Flash Next's glue launches: our own kernels (cuda_glue.zig), or the captured Triton cubins where a set is loaded.

const flashnext_geom = @import("cuda_shape.zig");
const std = @import("std");
const cuda = @import("cuda");
const aot = cuda.aot;
/// The shape set the lane backend serves: Flash Next's, or qwen4_moe's in a -Dflashnext-qwen4-moe build.
const served = if (cuda.kernels.flashnext_qwen4_moe) flashnext_geom.qwen4_moe else flashnext_geom.flashnext;

/// All launch arguments and owned kernels share the requested Shape.
pub fn NS(comptime S: flashnext_geom.Shape) type {
    return @import("cuda_launch_shape.zig").NS(S);
}
const selected = NS(served);
pub const shape = selected.shape;
pub const env_validate = selected.env_validate;
pub const embed = selected.embed;
pub const projection = selected.projection;
pub const exl3 = selected.exl3;
pub const exl3_ple = selected.exl3_ple;
pub const exl3_mtp = selected.exl3_mtp;
pub const exl3_canon = selected.exl3_canon;
pub const exl3_pool = selected.exl3_pool;
pub const snapshot = selected.snapshot;
pub const projection_load = selected.projection_load;
pub const rank_engine = selected.rank_engine;
pub const collective = selected.collective;
pub const rank_wire = selected.rank_wire;
pub const modelopt_experts = selected.modelopt_experts;
pub const moe_native = selected.moe_native;
pub const moe_exchange = selected.moe_exchange;
pub const hc = selected.hc;
pub const draft_affine = selected.draft_affine;
pub const qmm = selected.qmm;
pub const batch_state = selected.batch_state;
pub const batch_gdn_lanes = selected.batch_gdn_lanes;
pub const tile_kernels = selected.tile_kernels;
pub const cuda_scale_index = selected.cuda_scale_index;
pub const tiles = selected.tiles;
pub const readout_fused = selected.readout_fused;
pub const gdn = selected.gdn;
pub const mlp = selected.mlp;
pub const moe = selected.moe;
pub const attn = selected.attn;
pub const ple = selected.ple;
pub const ple_check = selected.ple_check;
pub const mix = selected.mix;
pub const prompt = selected.prompt;
pub const row_path = selected.row_path;
pub const mtp = selected.mtp;
pub const pocket = selected.pocket;
pub const train = selected.train;
pub const score = selected.score;
pub const native = selected.native;
pub const qwen4_moe_native = selected.qwen4_moe_native;
pub const cuda_dflash2_config = selected.cuda_dflash2_config;
pub const cuda_dflash2_ops = selected.cuda_dflash2_ops;
pub const Glue = selected.Glue;
pub const batch_lanes = selected.batch_lanes;
pub const Pg = selected.Pg;
pub const Heads = selected.Heads;
pub const heads_cut = selected.heads_cut;
pub const embedGrid = selected.embedGrid;
pub const rmsBlock = selected.rmsBlock;
pub const Tri = selected.Tri;

test {
    _ = @import("cuda_split_lane_test.zig").NS(served);
    _ = @import("cuda_cap_test.zig").NS(served);
    _ = @import("cuda_mtp_graphs_test.zig").NS(served);
    _ = @import("cuda_graph_tail.zig").NS(served);
    _ = embed;
    _ = hc;
    _ = tiles;
    _ = readout_fused;
    _ = qmm;
    _ = gdn;
    _ = mlp;
    _ = moe;
    _ = attn;
    _ = ple;
    _ = mix;
    _ = prompt;
    _ = prompt.batch;
    _ = @import("cuda_paging_batch_test.zig").NS(served);
    _ = @import("cuda_single_slice_test.zig").NS(served);
    _ = @import("cuda_batch_state_test.zig").NS(served);
    _ = @import("cuda_nvfp4_tile.zig");
    _ = @import("cuda_qsa_select.zig").NS(served);
    _ = @import("cuda_sequence_completion_test.zig").NS(served);
    _ = @import("cuda_chunk.zig").NS(served);
    _ = @import("cuda_seq_bytes.zig").NS(served);
    _ = mtp;
    _ = native;
    _ = @import("cuda_snap.zig").NS(served);
    _ = @import("cuda_disk.zig").NS(served);
    _ = @import("cuda_pages.zig").NS(served);
    _ = @import("cuda_kv_lanes.zig").NS(served);
    _ = @import("cuda_carve.zig").NS(served);
    _ = @import("cuda_seq_parts_test.zig").NS(served);
    _ = @import("cuda_config.zig").NS(served);
    _ = @import("cuda_tfq3.zig").NS(served);
    _ = @import("cuda_exl3.zig").NS(served);
    _ = @import("cuda_lanes_explain.zig").NS(served);
    _ = @import("cuda_projection_load.zig").NS(served);
    _ = @import("cuda_rank_engine.zig").NS(served);
    _ = @import("cuda_rank_verify.zig").NS(served);
    _ = @import("cuda_round_graph.zig").NS(served);
    _ = @import("cuda_rank_memory.zig").NS(served);
    _ = @import("cuda_rank_wire.zig");
    _ = @import("cuda_moe_exchange.zig").NS(served);
    _ = @import("cuda_modelopt_experts.zig").NS(served);
    _ = @import("cuda_modelopt_threads.zig").NS(served);
    _ = row_path;
    _ = @import("cuda_mtp_check.zig").NS(served);
    _ = @import("cuda_draft_affine.zig");
    _ = @import("exl3/tp/cuda_exl3_mtp.zig").NS(served);
    _ = @import("cuda_head.zig");
    _ = @import("cuda_heads.zig").NS(served);
    _ = @import("cuda_batch_kernels.zig").NS(served);
    _ = @import("cuda_mtp_draft.zig").NS(served);
    _ = fn_back;
    _ = pocket;
    _ = train;
    _ = @import("living.zig");
}

test "exl3: greedy verification host contracts" {
    _ = @import("cuda_exl3_shape_test.zig");
    _ = @import("cuda_mtp_ops.zig").NS(served);
    _ = @import("cuda_mtp_draft.zig").NS(served);
    _ = @import("exl3/model/cuda_exl3_dispatch_test.zig").NS(served);
    _ = @import("exl3/pack/cuda_exl3_leaf.zig");
}

test "embed grid is one program per row and per group of 32" {
    try std.testing.expectEqual([3]u32{ 4, 80, 1 }, embedGrid(4, 2560));
}

test "rmsnorm block is the next power of two at or above the group" {
    try std.testing.expectEqual(@as(usize, 4096), rmsBlock(2560));
    try std.testing.expectEqual(@as(usize, 16384), rmsBlock(10240));
}

pub const fn_back = @import("cuda_fn_back.zig");

pub const gradient_gate = @import("cuda_gradient_gate.zig");
test {
    _ = gradient_gate;
    _ = @import("rope_yarn_core_test.zig");
}

test {
    _ = @import("cuda_launch_ownership_test.zig").Cases(@This());
}

test {
    _ = @import("cuda_score.zig").NS(served).CapabilityCases(native.Cuda);
    _ = @import("cuda_routed_plan_test.zig");
}
