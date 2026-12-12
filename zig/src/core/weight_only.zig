//! Raw stored weight layouts with BF16 activations, shared by the Metal and CUDA projection adapters.
const std = @import("std");
pub const Format = enum(c_int) { bf16, mlx4, mlx8, fp8, nvfp4, f16 };
pub const Scale = enum(c_int) { bf16, f16, f32 };
pub const Params = extern struct {
    rows: c_int,
    n: c_int,
    k: c_int,
    format: Format,
    group: c_int,
    scale_kind: Scale,
    reserved0: c_int = 0,
    reserved1: c_int = 0,
    global_scale: f32 = 1,
};
/// The most rows one call takes; rows are independent, so a caller with more slices them.
pub const max_rows = 128;
/// The split one-to-eight-row launch plan (weight_only_split.zig).
pub const split = @import("weight_only_split.zig");
pub const Sizes = struct { x: usize, weight: usize, scales: usize, biases: usize, out: usize };
pub fn validate(p: Params) !Sizes {
    if (p.rows < 1 or p.rows > max_rows or p.n < 1 or p.k < 1 or p.reserved0 != 0 or p.reserved1 != 0) return error.WeightOnlyShape;
    if (!std.math.isFinite(p.global_scale)) return error.WeightOnlyScale;
    switch (p.format) {
        .mlx4, .mlx8 => if ((p.group != 32 and p.group != 64 and p.group != 128) or @mod(p.k, p.group) != 0) return error.WeightOnlyGroup,
        .nvfp4 => if (@mod(p.k, 16) != 0 or p.group != 64) return error.WeightOnlyGroup,
        .bf16, .f16, .fp8 => if (p.group != 64) return error.WeightOnlyGroup,
    }
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    const rows: usize = @intCast(p.rows);
    const nk = try std.math.mul(usize, n, k);
    const scale_bytes: usize = if (p.scale_kind == .f32) 4 else 2;
    const groups = switch (p.format) {
        .mlx4, .mlx8 => nk / @as(usize, @intCast(p.group)),
        else => 0,
    };
    const tables = try std.math.mul(usize, groups, scale_bytes);
    return .{
        .x = try std.math.mul(usize, try std.math.mul(usize, rows, k), 2),
        .weight = switch (p.format) {
            .bf16, .f16 => try std.math.mul(usize, nk, 2),
            .mlx4, .nvfp4 => nk / 2,
            .mlx8, .fp8 => nk,
        },
        .scales = if (p.format == .nvfp4) nk / 16 else tables,
        .biases = tables,
        .out = try std.math.mul(usize, try std.math.mul(usize, rows, n), 2),
    };
}
pub const Range = struct { address: usize, len: usize };
fn overlap(a: Range, b: Range) bool {
    if (a.len == 0 or b.len == 0) return false;
    return if (a.address <= b.address) b.address - a.address < a.len else a.address - b.address < b.len;
}
pub fn buffers(p: Params, x: Range, w: Range, s: Range, b: Range, out: Range) !void {
    const sizes = try validate(p);
    const ranges = [_]Range{ x, w, s, b, out };
    const needed = [_]usize{ sizes.x, sizes.weight, sizes.scales, sizes.biases, sizes.out };
    for (ranges, needed) |range, bytes| {
        if (range.len < bytes or (bytes > 0 and range.address == 0)) return error.WeightOnlyBuffer;
        _ = std.math.add(usize, range.address, range.len) catch return error.WeightOnlyBuffer;
    }
    if (x.address % 2 != 0 or out.address % 2 != 0) return error.WeightOnlyAlignment;
    for (ranges[0..4]) |input| if (overlap(out, input)) return error.WeightOnlyAlias;
}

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

pub const ArgmaxKind = enum(u3) { m1, m2, m4, m8, m16 };
pub const argmax_kind_count = std.enums.values(ArgmaxKind).len;

pub const ArgmaxMeta = extern struct {
    cols_per_tg: c_int,
    num_parts: c_int,
    aligned16: c_int,
    reserved: c_int = 0,
};

pub const FastPlan = struct {
    kind: FastKind,
    grid_x: usize,
    grid_y: usize,
    threads: usize,
};

pub const ArgmaxPlan = struct {
    kind: ArgmaxKind,
    rm: usize,
    meta: ArgmaxMeta,
    grid_x: usize,
    grid_y: usize,
    parts_u32_metal: usize,
    parts_u32_cuda: usize,
};

pub fn fastProjEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_FAST_PROJ", false);
}

pub fn fusedArgmaxEnabled() !bool {
    return @import("sys").environment.read(bool, "TF_QWEN4_FUSED_ARGMAX", false);
}

pub fn fastPlan(p: Params, x: Range, w: Range) ?FastPlan {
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
        .f16 => return null,
    }
}

pub fn argmaxPlan(p: Params, x: Range, w: Range) !ArgmaxPlan {
    if (p.format != .bf16) return error.WeightOnlyArgmaxFormat;
    _ = try validate(p);
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    const cols_per_tg: usize = 256;
    const num_parts = (n + cols_per_tg - 1) / cols_per_tg;
    const rm: usize = if (rows == 1) 1 else if (rows == 2) 2 else if (rows <= 4) 4 else if (rows <= 8) 8 else 16;
    const kind: ArgmaxKind = switch (rm) {
        1 => .m1,
        2 => .m2,
        4 => .m4,
        8 => .m8,
        else => .m16,
    };
    const aligned16: c_int = if ((x.address & 15) == 0 and (w.address & 15) == 0 and (k & 7) == 0) 1 else 0;
    const parts_metal = try std.math.mul(usize, try std.math.mul(usize, rows, num_parts), 2);
    const parts_cuda = try std.math.mul(usize, try std.math.mul(usize, rows, num_parts), 4);
    return .{
        .kind = kind,
        .rm = rm,
        .meta = .{
            .cols_per_tg = @intCast(cols_per_tg),
            .num_parts = @intCast(num_parts),
            .aligned16 = aligned16,
        },
        .grid_x = num_parts,
        .grid_y = (rows + rm - 1) / rm,
        .parts_u32_metal = parts_metal,
        .parts_u32_cuda = parts_cuda,
    };
}

pub fn argmaxBuffers(p: Params, x: Range, w: Range, parts: Range, out: Range, part_bytes: usize, part_align: usize) !void {
    if (p.format != .bf16) return error.WeightOnlyArgmaxFormat;
    const sizes = try validate(p);
    const out_bytes = try std.math.mul(usize, @as(usize, @intCast(p.rows)), 4);
    const ranges = [_]Range{ x, w, parts, out };
    const needed = [_]usize{ sizes.x, sizes.weight, part_bytes, out_bytes };
    for (ranges, needed) |range, bytes| {
        if (range.len < bytes or (bytes > 0 and range.address == 0)) return error.WeightOnlyBuffer;
        _ = std.math.add(usize, range.address, range.len) catch return error.WeightOnlyBuffer;
    }
    if (x.address % 2 != 0 or parts.address % part_align != 0 or out.address % 4 != 0) return error.WeightOnlyAlignment;
    if (overlap(parts, x) or overlap(parts, w) or overlap(out, x) or overlap(out, w) or overlap(out, parts)) return error.WeightOnlyAlias;
}
