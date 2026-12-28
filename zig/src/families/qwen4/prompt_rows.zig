//! A prompt pass's rows: wider than the state window only where the pass keeps just its last state (975-M1).
const admission = @import("native_admission.zig");

/// Widest-first CUDA wide-prefill candidates before falling back to the 16-row serving window.
pub const cuda_wide_windows = [_]usize{ 2048, 1024, 512, 256, 128, 64, 32, 0 };
/// Widest-first CUDA UTQ wide-prefill candidates (starts at 4096 when VRAM admits it).
pub const utq_cuda_wide_windows = [_]usize{ 4096, 2048, 1024, 512, 256, 128, 64, 32, 0 };

/// Whether a CUDA open selects wide prefill candidates: ModelOpt NVFP4, UTQ or FITQ 2.0 MoE, never TFP6 or dense.
pub fn cudaWidePrefill(experts: usize, mode: anytype, uses_tfp6: bool) bool {
    return experts > 0 and (mode == .modelopt or mode == .utq or mode == .fitq2) and !uses_tfp6;
}

/// Whether a one-item pass keeps only its last state: untraced Metal/CUDA, no loop or ungated cascade.
pub fn lastOnly(e: anytype, is_prefill: bool) bool {
    const G = @TypeOf(e.gpu);
    const can = if (comptime @hasDecl(G, "supportsLastStateOnly")) e.gpu.supportsLastStateOnly() else false;
    return e.trace == null and (G.kind == .metal or G.kind == .cuda) and e.loop4hc == null and
        (e.hc_cascade == null or (is_prefill and e.hc_cascade.?.phase_gated)) and can;
}

/// Rows a prompt pass takes: the prefill window where it keeps only its last state, else the state window.
pub fn rows(e: anytype) usize {
    const wide = admission.prefillWindow(e.o);
    if (wide <= e.o.window or lastOnly(e, true)) return wide;
    return e.o.window;
}
