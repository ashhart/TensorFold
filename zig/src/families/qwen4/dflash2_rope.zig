//! tf_q4d2_rope's words live with the shared DFlash2 graph, whose dense CUDA ops send them too; Qwen4 binds them here.
const shared = @import("qwen27_dflash").rope;
pub const max_bytes = shared.max_bytes;
pub const inverse = shared.inverse;
pub const build = shared.build;
pub const DeviceTable = shared.DeviceTable;
