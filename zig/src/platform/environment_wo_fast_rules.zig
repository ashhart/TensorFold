//! The Metal weight-only projection's opt-in kernels (weight_only_gemv/sg.metal); every switch is off by default.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_WO_BF16_FAST", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs BF16 projections on the multi-column GEMV/GEMM kernels, the same bits; default 0)" },
    .{ .name = "TF_WO_BF16_TILED", .scope = .metal, .kind = .flag, .forms = "0 or 1 (with TF_WO_BF16_FAST, 0 keeps one row a threadgroup for rows > 1; default 1)" },
    .{ .name = "TF_WO_BF16_SG", .scope = .metal, .kind = .flag, .forms = "0 or 1 (with TF_WO_BF16_FAST, 1 runs 16+ row BF16 projections on simdgroup_matrix tiles: not bit-exact; default 0)" },
    .{ .name = "TF_WO_MLX8_FAST", .scope = .metal, .kind = .flag, .forms = "0 or 1 (1 runs 8- and 4-bit affine projections on the multi-column GEMV/GEMM kernels, the same bits; default 0)" },
    .{ .name = "TF_WO_MLX8_TILED", .scope = .metal, .kind = .flag, .forms = "0 or 1 (with TF_WO_MLX8_FAST, 0 keeps one row a threadgroup for rows > 1; default 1)" },
    .{ .name = "TF_WO_MLX8_SG", .scope = .metal, .kind = .flag, .forms = "0 or 1 (with TF_WO_MLX8_FAST, 1 runs 16+ row affine projections on simdgroup_matrix tiles: not bit-exact; default 0)" },
    .{ .name = "TF_WO_MLX8_SG64", .scope = .metal, .kind = .flag, .forms = "0 or 1 (with TF_WO_MLX8_SG, 1 uses 64-row tiles from 64 rows: not bit-exact; default 0)" },
};
