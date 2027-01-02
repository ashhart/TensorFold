//! ERNIE 5.5 on CUDA: config, weight map, folder, fixture, host pack, weights, state, forward, model, backend, kernels.
pub const config = @import("config.zig");
pub const names = @import("names.zig");
pub const synth = @import("synth.zig");
pub const load = @import("load.zig");
pub const pack = @import("pack.zig");
pub const state = @import("state.zig");
pub const hca_rows = @import("hca_rows.zig");
pub const hca_local = @import("hca_local.zig");
pub const moe_local = @import("moe_local.zig");
pub const dsa_local = @import("dsa_local.zig");
pub const weights = @import("weights.zig");
pub const qmmf_bulk = @import("qmmf_bulk.zig");
pub const qmmf_bf16 = @import("qmmf_bf16.zig");
pub const forward = @import("forward.zig");
pub const l2pf = @import("l2pf.zig");
pub const model = @import("model.zig");
pub const batch = @import("batch.zig");
pub const backend = @import("backend.zig");
pub const snap = @import("snap.zig");
pub const dspark = @import("dspark.zig");
pub const drafter = @import("drafter.zig");
pub const tp = @import("tp.zig");
pub const follower = @import("follower.zig");
pub const draft_halves = @import("draft_halves.zig");
pub const halves = @import("halves.zig");
pub const head_cuda = @import("cuda_head.zig");
pub const hca_cuda = @import("cuda_hca.zig");
pub const index_cuda = @import("cuda_index.zig");
pub const mhc_cuda = @import("cuda_mhc.zig");
pub const moe_cuda = @import("cuda_moe.zig");
pub const dspark_cuda = @import("cuda_dspark.zig");

test {
    _ = @import("backend.zig");
    _ = @import("batch.zig");
    _ = @import("batch_test.zig");
    _ = @import("round_test.zig");
    _ = @import("batch_serve.zig");
    _ = @import("load_test.zig");
    _ = @import("pack_test.zig");
    _ = @import("work_rows_test.zig");
    _ = hca_local;
    _ = moe_local;
    _ = dsa_local;
    _ = @import("draw_test.zig");
    _ = @import("state.zig");
    _ = @import("hca_rows_test.zig");
    _ = @import("pages.zig");
    _ = @import("taps.zig");
    _ = @import("dspark.zig");
    _ = @import("dspark_init_test.zig");
    _ = @import("tp.zig");
    _ = @import("follower.zig");
    _ = @import("halves.zig");
    _ = qmmf_bulk;
    _ = qmmf_bf16;
    _ = @import("forward.zig");
    _ = @import("l2pf.zig");
    _ = @import("l2pf_plan_test.zig");
    _ = @import("draft_halves.zig");
}

test "HCA rows: single-chunk launch rejects multi-chunk and zero-chunk requests" {
    const expectError = @import("std").testing.expectError;
    const hca = @import("hca.zig");
    // Zero rows keep even a missing chunk guard from reaching the driver.
    var shape: hca.Attn = .{ .rows = 0, .heads = 1, .w = 513, .nch = 2 };
    try hca.attnCheck(shape);
    try expectError(error.HcaShape, hca_cuda.rowsWith(undefined, undefined, 0, 0, 0, 0, 0, 0, shape, 1));
    shape.nch = 0;
    try expectError(error.HcaShape, hca_cuda.rowsWith(undefined, undefined, 0, 0, 0, 0, 0, 0, shape, 1));
}
