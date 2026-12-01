//! Inkling 2 Mini glue under FP64 references, guarded buffers and real Metal dispatch.
const std = @import("std");
const mtl = @import("metal");
const controls = @import("metal_inkling2_glue_controls.zig");
const kv_conv = @import("metal_inkling2_glue_kv_conv.zig");
const split_controls = @import("metal_inkling2_split_controls.zig");
const fused = @import("metal_inkling2_glue_fused.zig");
const norm_fused = @import("metal_inkling2_glue_norm.zig");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const host = @import("tensorfold").inkling2_metal_host.glue;
const p = host.plan;
const sources = @import("inkling2_metal");

pub const segments_label = "metal inkling2 glue conv_dynamic_segs tf_inkling2_conv_dynamic_segs";
pub const split_label = "metal inkling2 glue router split tf_inkling2_route_scores and tf_inkling2_route_select";

pub const Probe = @import("metal_inkling2_glue_probe.zig").Probe;

pub const Suite = @import("metal_inkling2_glue_suite.zig").Suite;
