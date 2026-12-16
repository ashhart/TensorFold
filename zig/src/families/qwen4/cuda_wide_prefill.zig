//! TF_QWEN4_CUDA_WIDE_PREFILL (opt-in): one CUDA stream's prompt chunk past the 16 kept frames keeps its last row.
const admission = @import("native_admission.zig");

/// Off by default: CUDA prompts keep the serving window's 16-row chunks and their bytes.
pub const name = "TF_QWEN4_CUDA_WIDE_PREFILL";

/// Heights tried widest first (0: the serving window); 128 is PLE's row bound and the projections' slice.
pub const windows = [_]usize{ 128, 64, 32, 0 };

/// Read once when a CUDA checkpoint opens; anything but 0 or 1 is refused by name.
pub fn read() !bool {
    return @import("sys").environment.read(bool, name, false);
}

/// The prefill windows a CUDA open tries: the wide ladder only when opted in and the engine runs no loops.
pub fn candidates(on: bool, loops: bool) []const usize {
    return if (on and !loops) &windows else &.{0};
}

/// A candidate's prompt rows at `capacity`, which sizes the draft tap rings (0: the serving window).
pub fn rows(window: usize, capacity: usize) usize {
    return admission.prefillWindow(.{ .capacity = capacity, .prefill_window = window, .budget = 0 });
}
