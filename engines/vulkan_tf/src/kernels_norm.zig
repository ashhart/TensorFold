//! kernels norm public interface.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
pub const Builder = @import("kernels_norm_builder.zig").Builder;
pub const RMS_FLAG_OUT_F16 = @import("kernels_norm_builder.zig").RMS_FLAG_OUT_F16;
pub const RMS_FLAG_PLUS_ONE = @import("kernels_norm_builder.zig").RMS_FLAG_PLUS_ONE;
pub const WeightDType = @import("kernels_norm_builder.zig").WeightDType;
pub const emitLoadWeight = @import("kernels_norm_builder.zig").emitLoadWeight;
pub const emitLoadWeightV4 = @import("kernels_norm_builder.zig").emitLoadWeightV4;
pub const emitWgSum = @import("kernels_norm_builder.zig").emitWgSum;
pub const emitWgSum64 = @import("kernels_norm_builder.zig").emitWgSum64;
pub const buildRmsNorm = @import("kernels_norm_builder.zig").buildRmsNorm;
pub const buildRmsNormWave = @import("kernels_norm_builder.zig").buildRmsNormWave;
pub const buildAddRmsNorm = @import("kernels_norm_builder.zig").buildAddRmsNorm;
