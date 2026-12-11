//! Magenta RealTime 3 Metal kernel sources compiled at run time via MTLDevice.newLibraryWithSource.
pub const common = @embedFile("mrt3_common.h");
pub const dense = @embedFile("dense.metal");
pub const attn = @embedFile("attn.metal");
pub const codec = @embedFile("codec.metal");
