//! Host-only Inkling 2 Mini Metal launch plans and scalar arithmetic references.
const builtin = @import("builtin");

test {
    _ = @import("attention_test.zig");
    _ = @import("relbias_test.zig");
    _ = @import("explain_test.zig");
    _ = @import("commit_test.zig");
    _ = @import("dense_tail_test.zig");
    _ = @import("glue_test.zig");
    _ = @import("experts_test.zig");
    _ = @import("loop_test.zig");
    _ = @import("runtime_test.zig");
    _ = @import("runtime_kernels_test.zig");
    _ = @import("small_ops_test.zig");
    _ = @import("dspark_kernels_test.zig");
    _ = @import("draft_head_q4.zig");
    _ = @import("../dspark_fold.zig");
    _ = @import("dspark_weights.zig");
    _ = @import("dspark_state.zig");
    _ = @import("dspark_units.zig");
    _ = @import("dspark.zig");
    _ = @import("draw.zig");
    _ = @import("flight.zig");
    _ = @import("sample.zig");
    _ = @import("gpu_tokens_test.zig");
    _ = @import("dense_test.zig");
    _ = @import("dflash2_prepared.zig");
    _ = @import("dflash2_weights.zig");
    _ = @import("dflash2_kernels.zig");
    _ = @import("semiar_kernels.zig");
    _ = @import("semiar_kernels_test.zig");
    _ = @import("semiar.zig");
    _ = @import("semiar_batch.zig");
    _ = @import("semiar_ingest.zig");
    _ = @import("semiar_round.zig");
    _ = @import("dflash2_state.zig");
    _ = @import("dflash2_state_splice.zig");
    _ = @import("dflash2_bf16.zig");
    _ = @import("dflash2_probs.zig");
    _ = @import("drafter_snap.zig");
    _ = @import("snapshot.zig");
    _ = @import("dflash2.zig");
    _ = @import("dflash2_batch.zig");
    _ = @import("dflash2_batch_test.zig");
    _ = @import("dflash2_fast_test.zig");
    _ = @import("dflash2_state_test.zig");
    _ = @import("dflash2_snap_test.zig");
    _ = @import("dflash2_fill_tap_test.zig");
    _ = @import("dflash2_step_snap_test.zig");
    _ = @import("prefill_feed.zig");
    _ = @import("affine4_ref.zig");
    _ = @import("affine4_pack_test.zig");
    _ = @import("affine4_test.zig");
    _ = @import("backend.zig");
    _ = @import("images.zig");
    _ = @import("vision.zig");
    _ = @import("vision_image_test.zig");
    _ = @import("tree_test.zig");
    _ = @import("tfq3.zig");
    _ = @import("tfq3_test.zig");
    _ = @import("visit_dense_test.zig");
    _ = @import("gate_roles_test.zig");
}

test {
    if (builtin.os.tag.isDarwin()) _ = @import("relbias_gpu_test.zig");
    if (builtin.os.tag.isDarwin()) _ = @import("argmax_gpu_test.zig");
}
