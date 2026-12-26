//! Standalone EXL3 projection module for DeepSeek-V4.1 Metal packages (keeps exl3_projection.zig out of core/root.zig).
pub const exl3_projection = @import("exl3_projection.zig");
pub const exl3_projection_row_ref = exl3_projection.row_ref;
pub const exl3_projection_decode = exl3_projection.decoder;
pub const exl3_fast = @import("exl3_fast.zig");
pub const exl3_ozaki = @import("exl3_ozaki.zig");
pub const exl3_ozaki_small = @import("exl3_ozaki_small.zig");
pub const exl3_ozaki_moe = @import("exl3_ozaki_moe.zig");
pub const exl3_ozaki_moe_small = @import("exl3_ozaki_moe_small.zig");
pub const exl3_tensorops = @import("exl3_tensorops.zig");
pub const exl3_tensorops_moe = @import("exl3_tensorops_moe.zig");
pub const exl3_fast_decode = @import("exl3_fast_decode.zig");
pub const exl3_projection_wave = @import("exl3_projection_wave.zig");
pub const exl3_nax = @import("exl3_nax.zig");
pub const metal_mv = @import("metal_mv.zig");
pub const metal_mv_mma = @import("metal_mv_mma.zig");
