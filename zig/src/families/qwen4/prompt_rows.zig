//! A prompt pass's rows: wider than the state window only where the pass keeps just its last state (975-M1).
const admission = @import("native_admission.zig");

/// Whether a one-item pass may keep only its last state: Metal or CUDA, untraced, no loop or ungated cascade
pub fn lastOnly(e: anytype, is_prefill: bool) bool {
    const G = @TypeOf(e.gpu);
    const can = if (comptime @hasDecl(G, "supportsLastStateOnly")) e.gpu.supportsLastStateOnly() else false;
    return e.trace == null and (G.kind == .metal or G.kind == .cuda) and e.loop4hc == null and
        (e.hc_cascade == null or (is_prefill and e.hc_cascade.?.phase_gated)) and can;
}

/// Whether a one-item pass of `count` rows keeps only its last state; CUDA keeps every row up to the state window.
pub fn lastOnlyRows(e: anytype, is_prefill: bool, count: usize) bool {
    if (!lastOnly(e, is_prefill)) return false;
    return @TypeOf(e.gpu).kind != .cuda or (count > e.o.window and e.hc_cascade == null);
}

/// Rows a prompt pass takes: the prefill window where it keeps only its last state, else the state window.
pub fn rows(e: anytype) usize {
    const wide = admission.prefillWindow(e.o);
    if (wide <= e.o.window or lastOnlyRows(e, true, wide)) return wide;
    return e.o.window;
}
