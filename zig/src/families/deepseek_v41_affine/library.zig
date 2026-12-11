//! The family's main Metal library text: the loader and the runtime source inventory compile the same bytes.
pub const source = @import("kernel_sources").deepseek_v41 ++ "\n" ++ @embedFile("projection_audit.metal");
