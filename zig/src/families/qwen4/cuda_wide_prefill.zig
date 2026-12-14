//! Opt-in wider Qwen4 CUDA prompt chunks: one stream's chunk keeps only its last row's state, past the 16 kept frames.

/// Off by default: CUDA prompts keep the serving window's 16-row chunks and their bytes.
pub const env_name = "TF_QWEN4_CUDA_WIDE_PREFILL";

/// Heights tried widest first (0: the serving window); 128 is PLE's row bound and the projections' slice.
pub const windows = [_]usize{ 128, 64, 32, 0 };

/// The prefill windows a CUDA open tries: the wide ladder only when opted in and nothing needs every row's state.
pub fn candidates(on: bool, loops: bool, cascade: bool) []const usize {
    return if (on and !loops and !cascade) &windows else &.{0};
}

/// Whether a forward on CUDA keeps only its last row's state: one stream's chunk wider than the kept frames.
pub fn lastOnly(segments: usize, count: usize, window: usize) bool {
    return segments == 1 and count > window;
}

/// A prompt step's rows: the serving window where the engine keeps every row's state (loops, cascades, traces).
pub fn rows(prefill: usize, window: usize, every_row: bool) usize {
    return if (every_row) @min(prefill, window) else prefill;
}
