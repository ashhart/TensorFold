//! Per-step adapter ops for a looped schedule; the forward loop consults this instead of re-deriving ranges.
const std = @import("std");
const config = @import("looped_config.zig");
const math = @import("looped_math.zig");
const schedule = @import("loop_schedule.zig");

/// The adapter ops one schedule step carries. Mixers and pass LoRA apply only on extra passes.
pub const Ops = struct {
    /// Run workspaceEntry(anchor, m_prev) before this step's layer body (first core step of an extra pass).
    entry: bool = false,
    /// Run crossPassMixer(h, m_prev) for this layer before its plain body (every extra-pass core step).
    mixer: bool = false,
    /// Folded pass+rem LoRA factor applies to this step's linears; null means identity or scale-only.
    p_idx: ?usize = null,
    rem_idx: ?usize = null,
    /// Coda LoRA (scale-only) applies to this tail step's linears.
    coda: bool = false,
};

/// Map a schedule step to its adapter ops for `loops` total passes. Steps built with loop=null get zero ops.
pub fn stepOps(a: config.Adapter, loops: usize, st: schedule.Step) Ops {
    if (loops < 2) return .{};
    const n_extra = loops - 1;
    const in_core = st.layer >= a.core_start and st.layer < a.core_end;
    if (st.pass == 0) {
        return .{ .coda = !in_core and st.layer >= a.core_end and st.layer < a.core_end + a.coda_lora_layers };
    }
    if (!in_core) return .{};
    const p = st.pass - 1;
    return .{
        .entry = st.layer == a.core_start,
        .mixer = true,
        .p_idx = p,
        .rem_idx = math.remIndex(n_extra, p),
    };
}
