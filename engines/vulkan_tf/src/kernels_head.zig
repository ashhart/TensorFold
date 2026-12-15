//! kernels head public interface.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
pub const Builder = @import("kernels_head_builder.zig").Builder;
pub const buildArgmaxF32 = @import("kernels_head_builder.zig").buildArgmaxF32;
pub const buildArgmaxF32Tree = @import("kernels_head_builder.zig").buildArgmaxF32Tree;
pub const buildArgmaxF32With = @import("kernels_head_builder.zig").buildArgmaxF32With;
pub const buildArgmaxF32ForCaps = @import("kernels_head_builder.zig").buildArgmaxF32ForCaps;
pub const buildF32ToF16 = @import("kernels_head_builder.zig").buildF32ToF16;
pub const buildF32ToBf16 = @import("kernels_head_builder.zig").buildF32ToBf16;
pub const buildF16ToF32 = @import("kernels_head_builder.zig").buildF16ToF32;
pub const buildLogitSoftcap = @import("kernels_head_builder.zig").buildLogitSoftcap;
