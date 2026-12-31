//! Flash Next's glue launches: our own kernels (cuda_glue.zig), or the captured Triton cubins where a set is loaded.

const flashnext_geom = @import("cuda_shape.zig");
const std = @import("std");
const cuda = @import("cuda");
const aot = cuda.aot;
/// The shape set the lane backend serves: Flash Next's, or qwen4_moe's in a -Dflashnext-qwen4-moe build.
const served = if (cuda.kernels.flashnext_qwen4_moe) flashnext_geom.qwen4_moe else flashnext_geom.flashnext;

/// The served shape set, which the device tests size their rows by.
pub const shape = served;
pub const shapes = flashnext_geom;
pub const head_screen = @import("cuda_head_screen.zig");
/// The TF_FLASHNEXT_* startup check; the tool mains take it here, as a file belongs to one module
pub const env_validate = @import("env_validate.zig");
pub const embed = @import("cuda_embed.zig");
pub const projection = @import("cuda_projection.zig");
pub const projection_load = @import("cuda_projection_load.zig").NS(served);
pub const rank_engine = @import("cuda_rank_engine.zig").NS(served);
pub const collective = @import("cuda_collective.zig").NS(served);
pub const rank_wire = @import("cuda_rank_wire.zig");
pub const modelopt_experts = @import("cuda_modelopt_experts.zig").NS(served);
/// The MoE pass's native routed experts (NVFP4, block FP8), whose FP8 call a device test takes.
pub const moe_native = @import("cuda_moe_native.zig").NS(served);
/// A prompt pass's expert exchange at --tp 2, which the two-rank device test runs against the all-reduce.
pub const moe_exchange = @import("cuda_moe_exchange.zig").NS(served);
pub const tp_plan = @import("cuda_tp_plan.zig").NS(served);
pub const hc = @import("cuda_hc.zig");
pub const draft_affine = @import("cuda_draft_affine.zig");
pub const qmm = @import("cuda_qmm.zig");
/// The batched pass's and its prompt tiles' symbols and launch sizes, which the contract's tests launch.
pub const batch_state = @import("cuda_batch_state.zig").NS(served);
pub const batch_gdn_lanes = @import("cuda_batch_gdn_lanes.zig").NS(served);
pub const tile_kernels = @import("cuda_tile_kernels.zig");
pub const pdl = @import("cuda_pdl.zig"); // TF_FLASHNEXT_PDL and the sm_90 rule its launches take
pub const cuda_scale_index = @import("cuda_scale_index.zig");
/// The prompt tiles' launches, the fused BF16 read-out's among them, which flashnext-readout-fused compares.
pub const tiles = @import("cuda_tiles.zig").NS(served);
pub const readout_fused = @import("readout_fused.zig");
pub const gdn = @import("cuda_gdn.zig").NS(served);
pub const gdn_vsplit_contract = @import("cuda_gdn_vsplit_contract.zig");
pub const mlp = @import("cuda_mlp.zig");
pub const moe = @import("cuda_moe.zig");
pub const attn = @import("cuda_attn.zig");
pub const ple = @import("cuda_ple.zig").NS(served);
pub const ple_check = @import("cuda_ple_check.zig").NS(served);
pub const mix = @import("cuda_mix.zig");
pub const prompt = @import("cuda_prompt.zig").NS(served);
/// The row-by-row reference path, for flashnext-prompt
pub const row_path = @import("cuda_rows.zig").NS(served);
/// The MTP head's drafts: its forward, the chain, the verify window's rows and their rollback
pub const mtp = @import("cuda_mtp.zig").NS(served);
/// Each layer's Living Weights pocket in the forward
pub const pocket = @import("cuda_pocket.zig").NS(served);
/// Living Weights' trainer over the batched pass
pub const train = @import("cuda_train.zig").NS(served);
/// Decisions' label scores (the lanes backend's `score`)
pub const score = @import("cuda_score.zig").NS(served);
pub const native = @import("cuda_lanes.zig").Namespace(served, Tri);
/// Qwen4-35B-A3B (`qwen4_moe`): the same lane backend over the smaller shape set.
pub const qwen4_moe_native = @import("cuda_lanes.zig").Namespace(flashnext_geom.qwen4_moe, TriFor(flashnext_geom.qwen4_moe));
pub const cuda_dflash2_config = @import("cuda_dflash2_config.zig");
pub const cuda_dflash2_ops = @import("cuda_dflash2_ops.zig");
/// Our own glue kernels, which every launch takes when no captured set is loaded
pub const Glue = glue_.Glue;
pub const batch_lanes = @import("cuda_batch_lanes.zig").NS(served);
/// A stream's caches through a page table, as the cache launches take them (TF_FLASHNEXT_KV_PAGES)
pub const Pg = glue_.Pg;
/// A layer's head geometry, which the attention launches take (the whole layer: Heads.full)
pub const Heads = @import("cuda_heads.zig").NS(served).Heads;
/// What one rank keeps of a layer under the head split, which the head split's device test cuts by
pub const heads_cut = @import("heads_cut.zig").NS(served);
const glue_ = @import("cuda_glue.zig").NS(served);

/// Each launch's grid and constexprs match the Python wrapper's when a captured set is loaded; without one, ours run.
pub const Tri = TriFor(served);
pub const TriFor = @import("cuda_tri.zig").TriFor;
pub const embedGrid = @import("cuda_tri.zig").embedGrid;
pub const rmsBlock = @import("cuda_tri.zig").rmsBlock;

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
    _ = @import("cuda_qsa_select.zig");
    _ = @import("cuda_qsa_int8.zig").NS(served);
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
    _ = @import("cuda_tp4_test.zig").NS(served);
    _ = @import("cuda_modelopt_experts.zig").NS(served);
    _ = @import("cuda_modelopt_threads.zig").NS(served);
    _ = row_path;
    _ = @import("cuda_mtp_check.zig").NS(served);
    _ = @import("cuda_draft_affine.zig");
    _ = @import("cuda_head.zig");
    _ = @import("cuda_heads.zig").NS(served);
    _ = @import("cuda_batch_kernels.zig").NS(served);
    _ = @import("cuda_mtp_draft.zig").NS(served);
    _ = fn_back;
    _ = pocket;
    _ = train;
    _ = @import("living.zig");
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
    _ = @import("cuda_score.zig").NS(served).CapabilityCases(native.Cuda);
    _ = @import("cuda_routed_plan_test.zig");
}

test "prompt tiles retain per-operation ownership" {
    var set: aot.Set = undefined;
    var own: Glue = undefined;
    var t: Tri = .{ .own = &own, .s = undefined };
    try std.testing.expect(t.readoutTilesOwned());
    try std.testing.expect(t.fusedAttentionOwned());
    try std.testing.expect(t.pagesOwned());
    t.set = &set;
    t.own = null;
    try std.testing.expect(!t.readoutTilesOwned());
    try std.testing.expect(!t.fusedAttentionOwned());
    try std.testing.expect(!t.pagesOwned());
    t.own = &own;
    const entries_ = .{ "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_chunks", "_merge" };
    for (0..32) |mask| {
        own.mixed = 0;
        inline for (entries_, 0..) |name, i| {
            if (mask & (@as(usize, 1) << i) != 0) own.mixed |= glue_.entryBit(name);
        }
        try std.testing.expectEqual(mask & 7 == 7, t.readoutTilesOwned());
        try std.testing.expectEqual(mask & 24 == 24, t.fusedAttentionOwned());
    }
    // pages need every cache launch ours: prep, pooling, scores and chunks (the merge reads no cache)
    const cache = .{ "_attn_prep", "_pool", "_scores", "_chunks" };
    for (0..16) |mask| {
        own.mixed = 0;
        inline for (cache, 0..) |name, i| {
            if (mask & (@as(usize, 1) << i) != 0) own.mixed |= glue_.entryBit(name);
        }
        try std.testing.expectEqual(mask == 15, t.pagesOwned());
    }
}

test "a paged launch never reaches a captured entry" {
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    const pg: Pg = .{ .pt = 64, .ps = 1, .ptok = 32 };
    try std.testing.expectError(error.PagedCapturedGlue, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .full, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.qsaPool(0, 0, 0, 0, 0, 1e-6, 1, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.qsaScores(0, 0, 0, 0, 16, 1, 1, pg));
    try std.testing.expectError(error.PagedCapturedGlue, t.attnChunks(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, .full, 1, true, pg));
    try std.testing.expectError(error.NoGlue, t.attnFused(0, 0, 0, 0, 0, 0, 0, 0, 1, .full, pg));
}

test "a captured entry takes the whole layer's heads only" {
    var set: aot.Set = undefined;
    const t: Tri = .{ .set = &set, .s = undefined };
    try std.testing.expectError(error.RowShape, t.attnPrep(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1e-6, 1, 0, .half, .{}));
    try std.testing.expectError(error.RowShape, t.attnChunks(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, .half, 1, true, .{}));
    try std.testing.expectError(error.RowShape, t.attnMerge(0, 0, 0, 0, 0, 0, 0, 1, .half, true));
}
