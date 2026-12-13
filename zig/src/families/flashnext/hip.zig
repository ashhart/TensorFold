//! Qwen3.8 Flash Next for the native HIP engine: the family's config and index checks, the plan of a rank's bytes.
pub const config = @import("config.zig");
pub const Config = config.Config;
pub const index = @import("index.zig");
pub const Spec = @import("spec.zig").Spec;
pub const plan = @import("hip/plan.zig");
pub const ngram = @import("hip/ngram.zig");
pub const host_pages = @import("host_pages.zig");
pub const model = @import("hip/model.zig");
pub const load = @import("hip/load.zig");
pub const cache = @import("hip/cache.zig");
pub const kv_pages = @import("hip/kv_pages.zig");
pub const tables = @import("hip/tables.zig");
pub const forward = @import("hip/forward.zig");
pub const mixers = @import("hip/mixers.zig");
pub const engine = @import("hip/engine.zig");
pub const head = @import("hip/head.zig");
pub const lanes = @import("hip/lanes.zig");
pub const worker = @import("hip/worker.zig");
pub const snapshot = @import("hip/snapshot.zig");
/// The registry entry of the native server.
pub const native = @import("hip/native.zig");

test {
    _ = config;
    _ = index;
    _ = plan;
    _ = ngram;
    _ = host_pages;
    _ = model;
    _ = cache;
    _ = kv_pages;
    @import("std").testing.refAllDecls(engine.Engine);
    @import("std").testing.refAllDecls(load);
    @import("std").testing.refAllDecls(forward);
    @import("std").testing.refAllDecls(mixers);
    @import("std").testing.refAllDecls(tables.Tables);
    _ = tables;
    _ = @import("hip/tables_fp8.zig");
    _ = @import("hip/tfq6_pack.zig");
    _ = @import("hip/load_nvfp4.zig");
    _ = @import("hip/tensors.zig");
    @import("std").testing.refAllDecls(lanes.Fx);
    @import("std").testing.refAllDecls(head);
    @import("std").testing.refAllDecls(worker);
    @import("std").testing.refAllDecls(snapshot);
    _ = native;
    _ = @import("hip/native_test.zig");
    _ = @import("hip/state_test.zig");
    _ = @import("hip/tail_test.zig");
    _ = @import("hip/fused_prep_test.zig");
    _ = @import("hip/mtp_drafts_test.zig");
    _ = @import("hip/staging_test.zig");
    _ = @import("hip/lanes_taps.zig");
    _ = @import("hip/tree.zig");
    _ = @import("hip/facts.zig");
    _ = @import("hip/costs.zig");
}
