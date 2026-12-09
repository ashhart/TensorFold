//! Re-export of core's bf16 (scale, bias) pair indexer for Flash Next's Metal and host fixtures.
const core_pairs = @import("../../core/scale_pairs.zig");

pub const most = core_pairs.most;
pub const slots = core_pairs.slots;
pub const index = core_pairs.index;
pub const indexInto = core_pairs.indexInto;
