//! TF_WO_* Metal weight-only opt-ins: one strict read before source selection, then the kernel each shape takes.
const std = @import("std");

/// Fixed at load. The defaults keep main's sources, pipelines and kernels; TILED and SG act only behind FAST.
pub const Policy = struct {
    bf16_fast: bool = false,
    bf16_tiled: bool = true,
    bf16_sg: bool = false,
    affine_fast: bool = false,
    affine_tiled: bool = true,
    affine_sg: bool = false,
    affine_sg64: bool = false,
    affine_deepk_4r: bool = false,
    /// TF_WO_SPLIT appends weight_only_split.metal on its own.
    split: bool = false,
    /// Only a set FAST parent compiles the four TF_WO_* sources and creates their pipelines.
    pub fn any(p: Policy) bool {
        return p.bf16_fast or p.affine_fast;
    }
};

/// All eight from `environment.get`; a blank or malformed value is refused. MLX8-named settings also select MLX4.
pub fn read(environment: anytype) !Policy {
    const env = @import("sys").environment;
    const p: Policy = .{
        .bf16_fast = try env.value(bool, "TF_WO_BF16_FAST", environment.get("TF_WO_BF16_FAST"), false),
        .bf16_tiled = try env.value(bool, "TF_WO_BF16_TILED", environment.get("TF_WO_BF16_TILED"), true),
        .bf16_sg = try env.value(bool, "TF_WO_BF16_SG", environment.get("TF_WO_BF16_SG"), false),
        .affine_fast = try env.value(bool, "TF_WO_MLX8_FAST", environment.get("TF_WO_MLX8_FAST"), false),
        .affine_tiled = try env.value(bool, "TF_WO_MLX8_TILED", environment.get("TF_WO_MLX8_TILED"), true),
        .affine_sg = try env.value(bool, "TF_WO_MLX8_SG", environment.get("TF_WO_MLX8_SG"), false),
        .affine_sg64 = try env.value(bool, "TF_WO_MLX8_SG64", environment.get("TF_WO_MLX8_SG64"), false),
        .affine_deepk_4r = try env.value(bool, "TF_WO_MLX8_DEEPK_4R", environment.get("TF_WO_MLX8_DEEPK_4R"), false),
        .split = try env.value(bool, "TF_WO_SPLIT", environment.get("TF_WO_SPLIT"), false),
    };
    // The split kernels keep the default's bits; an active SG setting's kernels do not.
    if (p.split and ((p.bf16_fast and p.bf16_sg) or (p.affine_fast and p.affine_sg))) {
        if (!@import("builtin").is_test) std.log.err("TF_WO_SPLIT=1: refused with TF_WO_BF16_SG=1 or TF_WO_MLX8_SG=1, whose kernels can change tokens", .{});
        return error.InvalidEnvironment;
    }
    return p;
}

/// Each opt-in kernel; its Metal symbol is "tf_wo_" followed by the tag, "tf_weight_only_" for the split kernels.
pub const Kind = enum {
    bf16_gemv_wide,
    bf16_gemv_deepk,
    bf16_gemm_wide_4r,
    bf16_gemm_deepk_4r,
    bf16_gemm_sg,
    bf16_gemm_sg32,
    mlx8_gemv_wide,
    mlx8_gemv_deepk,
    mlx8_gemm_wide_4r,
    mlx8_gemm_deepk_4r,
    mlx8_gemm_sg,
    mlx8_gemm_sg32,
    mlx8_gemm_sg64,
    mlx4_gemv_wide,
    mlx4_gemv_deepk,
    mlx4_gemm_wide_4r,
    mlx4_gemm_deepk_4r,
    mlx4_gemm_sg,
    mlx4_gemm_sg32,
    mlx4_gemm_sg64,
    /// TF_WO_SPLIT's kernels, launched by encodeSplit from weight_only_split.zig's plans, ahead of `pick`.
    split,
    tile,
    tile_parts,
    parts_sum,
};
pub const count = @typeInfo(Kind).@"enum".field_names.len;

pub fn symbol(kind: Kind) [:0]const u8 {
    return switch (kind) {
        inline .split, .tile, .tile_parts, .parts_sum => |k| "tf_weight_only_" ++ @tagName(k),
        inline else => |k| "tf_wo_" ++ @tagName(k),
    };
}

/// The threadgroup size the kernel is dispatched with, which its pipeline must allow.
pub fn threads(kind: Kind) usize {
    return switch (kind) {
        .bf16_gemv_deepk, .bf16_gemm_deepk_4r, .mlx8_gemv_deepk, .mlx8_gemm_deepk_4r, .mlx4_gemv_deepk, .mlx4_gemm_deepk_4r, .mlx8_gemm_sg64, .mlx4_gemm_sg64, .split, .tile, .tile_parts, .parts_sum => 256,
        else => 128,
    };
}

/// Whether `policy` can ever select `kind`; no pipeline is created for any other.
pub fn wanted(policy: Policy, kind: Kind) bool {
    const bf16 = policy.bf16_fast;
    const affine = policy.affine_fast;
    return switch (kind) {
        .bf16_gemv_wide, .bf16_gemv_deepk => bf16,
        .bf16_gemm_wide_4r, .bf16_gemm_deepk_4r => bf16 and policy.bf16_tiled,
        .bf16_gemm_sg, .bf16_gemm_sg32 => bf16 and policy.bf16_sg,
        .mlx8_gemv_wide, .mlx8_gemv_deepk, .mlx4_gemv_wide, .mlx4_gemv_deepk => affine,
        .mlx8_gemm_wide_4r, .mlx4_gemm_wide_4r => affine and policy.affine_tiled,
        .mlx8_gemm_deepk_4r, .mlx4_gemm_deepk_4r => affine and policy.affine_tiled and policy.affine_deepk_4r,
        .mlx8_gemm_sg, .mlx8_gemm_sg32, .mlx4_gemm_sg, .mlx4_gemm_sg32 => affine and policy.affine_sg,
        .mlx8_gemm_sg64, .mlx4_gemm_sg64 => affine and policy.affine_sg and policy.affine_sg64,
        .split, .tile, .tile_parts, .parts_sum => policy.split,
    };
}

pub const Have = std.EnumSet(Kind);
pub const Pick = struct { kind: Kind, grid_x: usize, grid_y: usize, threads: usize };

fn at(kind: Kind, gx: usize, gy: usize) Pick {
    return .{ .kind = kind, .grid_x = gx, .grid_y = gy, .threads = threads(kind) };
}

fn up(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// The opt-in kernel for a production projection, or null for the maintained one; `have` holds created pipelines.
pub fn pick(policy: Policy, have: Have, p: anytype, w_even: bool, scales_even: bool) ?Pick {
    if (p.group != 64 or @rem(p.k, 64) != 0) return null;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    const deep = k >= 1024 and k <= 16384 and n <= 512;
    if (p.format == .bf16) {
        if (!policy.bf16_fast or !w_even) return null;
        if (rows >= 16 and policy.bf16_sg) {
            if (rows >= 32 and have.contains(.bf16_gemm_sg32)) return at(.bf16_gemm_sg32, up(n, 64), up(rows, 32));
            if (have.contains(.bf16_gemm_sg)) return at(.bf16_gemm_sg, up(n, 64), up(rows, 16));
        }
        const tiled = rows > 1 and policy.bf16_tiled;
        if (deep) {
            if (tiled and n >= 64 and have.contains(.bf16_gemm_deepk_4r)) return at(.bf16_gemm_deepk_4r, n, up(rows, 4));
            if (have.contains(.bf16_gemv_deepk)) return at(.bf16_gemv_deepk, n, rows);
        }
        if (tiled and have.contains(.bf16_gemm_wide_4r)) return at(.bf16_gemm_wide_4r, up(n, 16), up(rows, 4));
        if (have.contains(.bf16_gemv_wide)) return at(.bf16_gemv_wide, up(n, 16), rows);
        return null;
    }
    if (p.format != .mlx8 and p.format != .mlx4) return null;
    if (!policy.affine_fast or p.scale_kind != .bf16 or !scales_even) return null;
    const four = p.format == .mlx4;
    const deepk: Kind = if (four) .mlx4_gemv_deepk else .mlx8_gemv_deepk;
    if (rows == 1 and deep and have.contains(deepk)) return at(deepk, n, rows);
    if (rows >= 16 and policy.affine_sg) {
        const sg64: Kind = if (four) .mlx4_gemm_sg64 else .mlx8_gemm_sg64;
        const sg32: Kind = if (four) .mlx4_gemm_sg32 else .mlx8_gemm_sg32;
        const sg: Kind = if (four) .mlx4_gemm_sg else .mlx8_gemm_sg;
        if (rows >= 64 and policy.affine_sg64 and have.contains(sg64)) return at(sg64, up(n, 64), up(rows, 64));
        if (rows >= 32 and have.contains(sg32)) return at(sg32, up(n, 64), up(rows, 32));
        if (have.contains(sg)) return at(sg, up(n, 64), up(rows, 16));
    }
    const deepk_4r: Kind = if (four) .mlx4_gemm_deepk_4r else .mlx8_gemm_deepk_4r;
    if (rows > 1 and deep and policy.affine_tiled and policy.affine_deepk_4r and n >= 64 and have.contains(deepk_4r)) {
        return at(deepk_4r, n, up(rows, 4));
    }
    const wide_4r: Kind = if (four) .mlx4_gemm_wide_4r else .mlx8_gemm_wide_4r;
    const wide: Kind = if (four) .mlx4_gemv_wide else .mlx8_gemv_wide;
    if (rows > 1 and policy.affine_tiled and have.contains(wide_4r)) return at(wide_4r, up(n, 16), up(rows, 4));
    if (have.contains(wide)) return at(wide, up(n, 16), rows);
    return null;
}
