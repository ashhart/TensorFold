//! Shared module root for build-myelin so day0_metal and qwen27_myelin share native/ imports cleanly.
pub const day0_metal = @import("day0_metal.zig");
pub const qwen27_myelin = @import("qwen27_myelin.zig");
