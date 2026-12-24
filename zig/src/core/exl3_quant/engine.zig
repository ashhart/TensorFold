//! Compile-time backend selector choosing Metal on macOS and CUDA on Linux/Windows.
const builtin = @import("builtin");

pub const backend = if (builtin.os.tag == .macos) @import("metal_engine.zig") else @import("cuda_engine.zig");
pub const Quantizer = backend.Quantizer;
pub const prepared = backend.prepared;
pub const batch_ops = backend.batch_ops;
pub const PreparedHessian = backend.PreparedHessian;
