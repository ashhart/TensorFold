//! The DFlash2 drafter on the lanes seam lives with the shared DFlash2 graph; Qwen4 binds it here.
const shared = @import("qwen27_dflash").drafter;
pub const Source = shared.Source;
pub const max_streams: usize = 64;
pub fn Drafter(comptime L: type) type {
    return shared.BoundedDrafter(L, max_streams);
}
pub const chunk = shared.chunk;
pub const max_batch = shared.max_batch;
pub const pair_rows = shared.pair_rows;
