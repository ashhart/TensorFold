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
