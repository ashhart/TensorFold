//! TF_FLASHNEXT_PREFILL_MTP_LEAN's reader: whether a prompt-only MTP round keeps only the head's caches.
const flashnext_geom = @import("cuda_shape.zig");
const environment = @import("sys").environment;

pub const name = "TF_FLASHNEXT_PREFILL_MTP_LEAN";

/// Unset or blank text takes the shape's default: on for the Qwen4-35B-A3B shape (qwen4_moe), off for Flash Next.
pub fn defaultFor(s: flashnext_geom.Shape) bool {
    return flashnext_geom.isQwen4Moe(s);
}

/// The setting in `env` (the process in serving, a fixture in tests); `0` and `1` hold on every shape.
pub fn from(s: flashnext_geom.Shape, env: anytype) bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return environment.value(bool, name, env.get(name), defaultFor(s)) catch defaultFor(s);
}
