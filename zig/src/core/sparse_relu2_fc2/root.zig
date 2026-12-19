//! Bit-exact zero-skipping sparse Clamped-ReLU2 MoE FC2 and in-place transposed `w2_col` core module.
pub const active_mask = @import("active_mask.zig");
pub const w2_col = @import("w2_col.zig");
pub const fc2_ref = @import("fc2_ref.zig");

pub const ActiveMaskSummary = active_mask.ActiveMaskSummary;
pub const clampedRelu2 = active_mask.clampedRelu2;
pub const applyClampedRelu2 = active_mask.applyClampedRelu2;
pub const scanActiveStats = active_mask.scanActiveStats;
pub const extractActiveIndices = active_mask.extractActiveIndices;
pub const extractClampedRelu2Active = active_mask.extractClampedRelu2Active;

pub const Mxfp4Block = w2_col.Mxfp4Block;
pub const mxfp4_group_size = w2_col.mxfp4_group_size;
pub const mxfp4_packed_bytes = w2_col.mxfp4_packed_bytes;
pub const bf16ToF32 = w2_col.bf16ToF32;
pub const f32ToBf16Rne = w2_col.f32ToBf16Rne;
pub const decodeE2M1 = w2_col.decodeE2M1;
pub const decodeUe8m0Scale = w2_col.decodeUe8m0Scale;
pub const decodeMxfp4Block = w2_col.decodeMxfp4Block;
pub const transposeBf16InPlace = w2_col.transposeBf16InPlace;
pub const transposeBf16Tiled = w2_col.transposeBf16Tiled;
pub const transposeMxfp4BlocksInPlace = w2_col.transposeMxfp4BlocksInPlace;
pub const transposeMxfp4BlocksTiled = w2_col.transposeMxfp4BlocksTiled;
pub const transposeMxfp4SplitInPlace = w2_col.transposeMxfp4SplitInPlace;

pub const default_lane_radix = fc2_ref.default_lane_radix;
pub const denseOrderedAccumBf16 = fc2_ref.denseOrderedAccumBf16;
pub const sparseOrderedAccumBf16 = fc2_ref.sparseOrderedAccumBf16;
pub const sparseOrderedBatchBf16 = fc2_ref.sparseOrderedBatchBf16;
pub const sparseTreeAccumBf16 = fc2_ref.sparseTreeAccumBf16;
pub const denseOrderedAccumMxfp4 = fc2_ref.denseOrderedAccumMxfp4;
pub const sparseOrderedAccumMxfp4 = fc2_ref.sparseOrderedAccumMxfp4;
pub const ExpertJob = fc2_ref.ExpertJob;
pub const LjfDispatchPlan = fc2_ref.LjfDispatchPlan;
pub const planLjfGroups = fc2_ref.planLjfGroups;

test {
    _ = @import("sparse_relu2_fc2_test.zig");
}
