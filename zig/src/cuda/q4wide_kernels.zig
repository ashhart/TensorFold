//! Routed Qwen4 FP8 prompt kernels.
const bytes align(16) = @embedFile("fatbin_q4wide_fp8").*;
pub const q4wide_fp8: []const u8 = &bytes;
