//! The Qwen lanes' stage ring: cuda_ring_on.zig where its sockets build, else (Windows) TF_STAGE_* refused by name.
const builtin = @import("builtin");

pub const on = builtin.os.tag != .windows;
const Impl = if (on) @import("cuda_ring_on.zig") else @import("cuda_ring_none.zig");

pub const Ask = Impl.Ask;
pub const Fit = Impl.Fit;
pub const Ring = Impl.Ring;
pub const Start = Impl.Start;
pub const explain = Impl.explain;
pub const wanted = Impl.wanted;
pub const kvPages = Impl.kvPages;
pub const forward = Impl.forward;
pub const verify = Impl.verify;
pub const kept = Impl.kept;
pub const reserve = Impl.reserve;
pub const healthy = Impl.healthy;
pub const open = Impl.open;
pub const close = Impl.close;
pub const keptRows = Impl.keptRows;
pub const slots = Impl.slots;

/// TF_KV_SHARE as the prompt store reads it: unset, blank or 0 keep copies; a count or bad text counts as asked.
pub fn kvShare() bool {
    return (@import("core").kv_prompts.sharing() catch return true) > 0;
}

/// TF_STAGE_* on a family the ring does not serve: refused by name on every rank; null: no ring, or the family serves.
pub fn other(comptime Family: type, asked: bool) ?[]const u8 {
    if (!asked or comptime @hasField(Family.Options, "stage")) return null;
    return "a stage ring (TF_STAGE_*) serves " ++ @import("cuda_native.zig").model_type ++ " checkpoints on CUDA so far: unset TF_STAGE_RANK";
}
