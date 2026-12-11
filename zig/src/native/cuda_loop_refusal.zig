//! Loop adapter flag requirements shared by every CUDA entry.
const std = @import("std");
const api = @import("engine_api");

pub fn check(o: api.Open) ?[]const u8 {
    if (o.loop_passes != null and o.loop_adapter == null) return "--loop-passes sets --loop-adapter's passes: name the adapter too, or serve without it";
    if (o.loop_cd_omega != null and o.loop_adapter == null) return "--loop-cd-omega sets --loop-adapter's LoopCD weight: name the adapter too, or serve without it";
    if (o.loop_cd_ref_first != null and o.loop_adapter == null) return "--loop-cd-ref sets --loop-adapter's LoopCD reference: name the adapter too, or serve without it";
    if (o.loop_cd_omega) |w| if (!std.math.isFinite(w)) return "--loop-cd-omega requires a finite weight (0: off)";
    return null;
}
