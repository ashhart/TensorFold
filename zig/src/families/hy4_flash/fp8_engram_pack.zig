//! Host-only entry for `tf-hy4-engram-pack` (no CUDA or TP dependencies).
pub const config = @import("fp8/config.zig");
pub const Config = config.Config;
pub const ep = @import("engram_fp8.zig");
pub const pack = @import("fp8/engram_pack.zig");
pub const reader = @import("fp8/engram_reader.zig");
