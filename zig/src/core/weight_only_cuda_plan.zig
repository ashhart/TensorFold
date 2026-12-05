//! CUDA-owned projection geometry and literal function inventory.
const std = @import("std");
const wo = @import("weight_only.zig");
pub const FastKind = enum(u5) {
    bf16_k512_m1_n2,
    bf16_k512_m1,
    bf16_k512_m2,
    bf16_k512_m4,
    bf16_k512_m8,
    bf16_k512_m16,
    bf16_k256_m1,
    bf16_k256_m2,
    bf16_k256_m4,
    bf16_k256_m8,
    bf16_k256_m16,
    bf16_gen_m1,
    bf16_gen_m4,
    fp8_m1,
    fp8_m4,
    nvfp4_m1,
    nvfp4_m4,
    mlx4_m1,
    mlx4_m4,
    mlx8_m1,
    mlx8_m4,
};

pub const fast_kind_count = std.enums.values(FastKind).len;

pub const FastPlan = struct {
    kind: FastKind,
    grid_x: usize,
    grid_y: usize,
    threads: usize,
};

pub const fast_bases = [_][:0]const u8{
    "tf_qwen4_fast_bf16_k512_m1_n2", "tf_qwen4_fast_bf16_k512_m1",  "tf_qwen4_fast_bf16_k512_m2",
    "tf_qwen4_fast_bf16_k512_m4",    "tf_qwen4_fast_bf16_k512_m8",  "tf_qwen4_fast_bf16_k512_m16",
    "tf_qwen4_fast_bf16_k256_m1",    "tf_qwen4_fast_bf16_k256_m2",  "tf_qwen4_fast_bf16_k256_m4",
    "tf_qwen4_fast_bf16_k256_m8",    "tf_qwen4_fast_bf16_k256_m16", "tf_qwen4_fast_bf16_gen_m1",
    "tf_qwen4_fast_bf16_gen_m4",     "tf_qwen4_fast_fp8_m1",        "tf_qwen4_fast_fp8_m4",
    "tf_qwen4_fast_nvfp4_m1",        "tf_qwen4_fast_nvfp4_m4",      "tf_qwen4_fast_mlx4_m1",
    "tf_qwen4_fast_mlx4_m4",         "tf_qwen4_fast_mlx8_m1",       "tf_qwen4_fast_mlx8_m4",
};
const control_suffixes = [_][:0]const u8{ "", "_bad_nan", "_bad_repeat", "_bad_tail", "_bad_sums" };
pub const fast_names = blk: {
    var out: [control_suffixes.len * fast_bases.len][:0]const u8 = undefined;
    for (control_suffixes, 0..) |suffix, c| {
        for (fast_bases, 0..) |base, i| out[c * fast_bases.len + i] = base ++ suffix;
    }
    break :blk out;
};
pub fn fastPlan(p: wo.Params, x: wo.Range, w: wo.Range) FastPlan {
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    const aligned16 = (x.address & 15) == 0 and (w.address & 15) == 0 and (k & 7) == 0;
    switch (p.format) {
        .bf16 => {
            if (aligned16 and k >= 512) {
                if (rows == 1 and n > 512) {
                    return .{ .kind = .bf16_k512_m1_n2, .grid_x = (n + 7) / 8, .grid_y = 1, .threads = 128 };
                }
                const rm: usize = if (rows == 1) 1 else if (rows == 2) 2 else if (rows <= 4) 4 else if (rows <= 8) 8 else 16;
                const kind: FastKind = switch (rm) {
                    1 => .bf16_k512_m1,
                    2 => .bf16_k512_m2,
                    4 => .bf16_k512_m4,
                    8 => .bf16_k512_m8,
                    else => .bf16_k512_m16,
                };
                const warps: usize = if (n <= 512) 1 else 4;
                return .{ .kind = kind, .grid_x = (n + warps - 1) / warps, .grid_y = (rows + rm - 1) / rm, .threads = warps * 32 };
            }
            if (aligned16 and k >= 256) {
                const rm: usize = if (rows == 1) 1 else if (rows == 2) 2 else if (rows <= 4) 4 else if (rows <= 8) 8 else 16;
                const kind: FastKind = switch (rm) {
                    1 => .bf16_k256_m1,
                    2 => .bf16_k256_m2,
                    4 => .bf16_k256_m4,
                    8 => .bf16_k256_m8,
                    else => .bf16_k256_m16,
                };
                const warps: usize = if (n <= 512) 1 else 4;
                const cols_per_tg = warps * 2;
                return .{ .kind = kind, .grid_x = (n + cols_per_tg - 1) / cols_per_tg, .grid_y = (rows + rm - 1) / rm, .threads = warps * 32 };
            }
            const rm: usize = if (rows == 1) 1 else 4;
            return .{ .kind = if (rm == 1) .bf16_gen_m1 else .bf16_gen_m4, .grid_x = (n + 3) / 4, .grid_y = (rows + rm - 1) / rm, .threads = 128 };
        },
        .fp8 => {
            const rm: usize = if (rows == 1) 1 else 4;
            return .{ .kind = if (rm == 1) .fp8_m1 else .fp8_m4, .grid_x = (n + 3) / 4, .grid_y = (rows + rm - 1) / rm, .threads = 128 };
        },
        .nvfp4 => {
            const rm: usize = if (rows == 1) 1 else 4;
            return .{ .kind = if (rm == 1) .nvfp4_m1 else .nvfp4_m4, .grid_x = (n + 3) / 4, .grid_y = (rows + rm - 1) / rm, .threads = 128 };
        },
        .mlx4 => {
            const rm: usize = if (rows == 1) 1 else 4;
            return .{ .kind = if (rm == 1) .mlx4_m1 else .mlx4_m4, .grid_x = (n + 3) / 4, .grid_y = (rows + rm - 1) / rm, .threads = 128 };
        },
        .mlx8 => {
            const rm: usize = if (rows == 1) 1 else 4;
            return .{ .kind = if (rm == 1) .mlx8_m1 else .mlx8_m4, .grid_x = (n + 3) / 4, .grid_y = (rows + rm - 1) / rm, .threads = 128 };
        },
    }
}
