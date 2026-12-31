//! The family's backend-neutral host files as one module, for a backend package built beside them (metal/).
pub const non_bos_guard = @import("non_bos_guard.zig");
pub const config = @import("config.zig");
pub const vision_config = @import("vision_config.zig");
pub const vision_prep = @import("vision_prep.zig");
pub const pack = @import("pack.zig");
pub const plan = @import("plan.zig");
pub const ssd_expert_manifest = @import("ssd_expert_manifest.zig");
pub const ssd_expert_pack = @import("ssd_expert_pack.zig");
pub const ssd_expert_reader = @import("ssd_expert_reader.zig");
pub const projection = @import("projection.zig");
pub const names = @import("names.zig");
pub const engram_hash = @import("engram_hash.zig");
pub const engram_host = @import("engram_host.zig");
pub const engram_rows = @import("engram_rows.zig");
pub const engram_pack = @import("engram_pack.zig");
pub const engram_manifest = @import("engram_manifest.zig");
pub const engram_tables = @import("engram_tables.zig");
pub const ced = @import("ced.zig");
pub const stage_range = @import("stage_range.zig");
pub const stage_wire = @import("stage_wire.zig");
pub const front_rpc = @import("front_rpc.zig");
pub const front_sync = @import("front_sync.zig");
pub const handoff_geometry = @import("handoff/geometry.zig");
pub const handoff_codec = @import("handoff/codec.zig");
pub const handoff_fp4 = @import("handoff/fp4.zig");
/// The drafter's host half: Params, the Markov heads, the candidate lists and the chain.
pub const dspark = @import("draft/dspark.zig");
/// The lanes' contract with a backend (Target, Pass) and the served engine over one (serve_lanes.Model).
pub const iface = @import("draft/iface.zig");
/// The draft trees' settings (TF_DSV41_TREE / _DUP_MS / _ROWS), as serve_lanes reads them at open.
pub const tree = @import("draft/tree.zig");
pub const serve_lanes = @import("serve_lanes.zig");
pub const calib_env = @import("draft/calib_env.zig");
pub const calib_lanes = @import("calib_lanes.zig");
pub const calib_measure = @import("draft/calib_measure.zig");
pub const costs = @import("draft/costs.zig");
pub const lanes = @import("lanes");
pub const api = @import("engine_api");
