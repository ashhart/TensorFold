//! The Metal weight-only projection's opt-in kernels (weight_only_gemv/sg/split.metal): 0 or 1, blank refused.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_WO_BF16_FAST", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 runs BF16 projections on the multi-column GEMV/GEMM kernels, the same bits; default 0)" },
    .{ .name = "TF_WO_BF16_TILED", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (acts only with TF_WO_BF16_FAST=1; 0 keeps one row a threadgroup for rows > 1; default 1)" },
    .{ .name = "TF_WO_BF16_SG", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (acts only with TF_WO_BF16_FAST=1; 1 runs 16+ row BF16 projections on half-precision simdgroup_matrix tiles: can change tokens; default 0)" },
    .{ .name = "TF_WO_MLX8_FAST", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 runs 8- and 4-bit affine projections on the multi-column GEMV/GEMM kernels, the same bits; default 0)" },
    .{ .name = "TF_WO_MLX8_TILED", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (acts only with TF_WO_MLX8_FAST=1, for 8- and 4-bit affine; 0 keeps one row a threadgroup for rows > 1; default 1)" },
    .{ .name = "TF_WO_MLX8_SG", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (acts only with TF_WO_MLX8_FAST=1, for 8- and 4-bit affine; 1 runs 16+ row projections on half-precision simdgroup_matrix tiles: can change tokens; default 0)" },
    .{ .name = "TF_WO_MLX8_SG64", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (acts only with TF_WO_MLX8_FAST=1 and TF_WO_MLX8_SG=1; 1 uses 64-row tiles from 64 rows: can change tokens; default 0)" },
    .{ .name = "TF_WO_MLX8_DEEPK_4R", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (acts only with TF_WO_MLX8_FAST=1 and TF_WO_MLX8_TILED=1; 1 runs 4-row deep-K kernels for 8- and 4-bit affine narrow-N shapes, the same bits; default 0)" },
    .{ .name = "TF_WO_SPLIT", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (1 runs 1-128 row group-64 BF16, 8- and 4-bit affine projections on the split, tile and parts kernels, the same bits; default 0)" },
};
