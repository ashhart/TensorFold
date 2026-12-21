//! TensorFold Myelin: live self-evolving Metal 4 kernel synthesis, verification, hot-swap, and roofline radar.
pub const genome = @import("genome.zig");
pub const codegen = @import("codegen.zig");
pub const bench = @import("bench.zig");
pub const exact = @import("exact.zig");
pub const state = @import("state.zig");
pub const policy = @import("policy.zig");
pub const explore = @import("explore.zig");
pub const receipts = @import("receipts.zig");
pub const sandbox = @import("sandbox.zig");
pub const open_kernels = @import("open_kernels.zig");
pub const open_verify = @import("open_verify.zig");
pub const block_graph = @import("block_graph.zig");
pub const fusion = @import("fusion.zig");
pub const hive = @import("hive.zig");
pub const hive_settings = @import("hive_settings.zig");
pub const hive_schema = @import("hive_schema.zig");
pub const hive_verify = @import("hive_verify.zig");
pub const hive_sync = @import("hive_sync.zig");
pub const day0_admit = @import("day0_admit.zig");
pub const day0_kernels = @import("day0_kernels.zig");
pub const day0_prefill_kernels = @import("day0_prefill_kernels.zig");
pub const day0_quant_kernels = @import("day0_quant_kernels.zig");
pub const day0_deltanet_kernels = @import("day0_deltanet_kernels.zig");
pub const day0_codegen = @import("day0_codegen.zig");
pub const day0_tuner = @import("day0_tuner.zig");
pub const day0_ops = @import("day0_ops.zig");
pub const day0_prefill = @import("day0_prefill.zig");
pub const day0_model = @import("day0_model.zig");
pub const day0_backend = @import("day0_backend.zig");
pub const tx = @import("tx.zig");
pub const json = @import("json.zig");
pub const scheduler = @import("scheduler.zig");
pub const runtime = @import("runtime.zig");

pub const Phase = genome.Phase;
pub const ShapeKey = genome.ShapeKey;
pub const Genome = genome.Genome;
pub const Myelin = runtime.Myelin;

test {
    _ = genome;
    _ = codegen;
    _ = day0_codegen;
    _ = day0_tuner;
    _ = policy;
    _ = explore;
    _ = receipts;
    _ = sandbox;
    _ = open_kernels;
    _ = block_graph;
    _ = hive;
    _ = hive_settings;
    _ = hive_schema;
    _ = hive_verify;
    _ = hive_sync;
    _ = @import("hive_test.zig");
}
