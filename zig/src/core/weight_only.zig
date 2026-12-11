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
/// The most rows a pass takes on CUDA's wide and split prompt tiles: their grids grow with the rows, and a
/// matrix's weights come from memory once however many rows there are.
pub const prompt_rows = 1024;
pub const Sizes = struct { x: usize, weight: usize, scales: usize, biases: usize, out: usize };
pub fn validate(p: Params) !Sizes {
    return validateRows(p, max_rows);
}
pub fn validateRows(p: Params, most: usize) !Sizes {
    if (p.rows < 1 or p.rows > most or p.n < 1 or p.k < 1 or p.reserved0 != 0 or p.reserved1 != 0) return error.WeightOnlyShape;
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
    return buffersRows(p, max_rows, x, w, s, b, out);
}
/// buffers for a kernel that takes up to `most` rows a call.
pub fn buffersRows(p: Params, most: usize, x: Range, w: Range, s: Range, b: Range, out: Range) !void {
    const sizes = try validateRows(p, most);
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

/// CUDA's F16-weight row tiles (tf_qwen4_fast_f16_*): `index` counts k512 m1, m2, m4, m8, m16, then k256's.
pub const F16Plan = struct { index: usize, grid_x: usize, grid_y: usize, threads: usize };

/// The F16 tile a projection takes under TF_QWEN4_FAST_PROJ, or null for the reference kernel (ragged input widths).
pub fn f16Plan(p: Params, x: Range, w: Range) ?F16Plan {
    if (p.format != .f16) return null;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    if ((x.address & 15) != 0 or (w.address & 15) != 0 or rows == 0 or n == 0) return null;
    const rm: usize = if (rows == 1) 1 else if (rows == 2) 2 else if (rows <= 4) 4 else if (rows <= 8) 8 else 16;
    const m: usize = std.math.log2_int(usize, rm);
    const warps: usize = if (n <= 512) 1 else 4;
    const grid_y = (rows + rm - 1) / rm;
    if (k >= 512 and k % 512 == 0) return .{ .index = m, .grid_x = (n + warps - 1) / warps, .grid_y = grid_y, .threads = warps * 32 };
    if (k >= 256 and k % 256 == 0) return .{ .index = 5 + m, .grid_x = (n + warps * 2 - 1) / (warps * 2), .grid_y = grid_y, .threads = warps * 32 };
    return null;
}

/// CUDA's wide prompt tiles (tf_qwen4_wide_*): `tile_rows` rows by two columns a lane quad, over x regrouped by
/// tf_qwen4_wide_permute into `permuted_bytes` of 16-byte aligned scratch.
pub const WidePlan = struct { f16: bool, tile_rows: usize, grid_x: usize, grid_y: usize, threads: usize, permute_blocks: usize, permuted_bytes: usize };
pub const wide_permute_threads = 256;
/// Rows a wide tile, in the order of the tile kernels.
pub const wide_tile_rows = [_]usize{ 32, 24 };
/// The device a wide pass runs on: its multiprocessors and the tile blocks one of them holds at once; zero when unknown.
pub const WideDevice = struct { sms: usize = 0, resident: usize = 0 };
/// A block's weight loads take about as long as twelve of its rows (measured on a GB10 for both tiles).
const wide_weight_rows = 12;

/// A wide grid's running time in rows of one block: blocks start `resident` a multiprocessor, a multiprocessor
/// shares its time among them, and a wave of blocks ends together, however few blocks the last wave holds.
fn wideTime(tile_rows: usize, blocks: usize, dev: WideDevice) usize {
    const block = wide_weight_rows + tile_rows;
    if (blocks <= dev.sms) return block;
    const wave = dev.sms * dev.resident;
    return dev.resident * block * ((blocks + wave - 1) / wave);
}

/// Whether a pass of few outputs fills the wide tile's grid: a thirty-two-row block for every multiprocessor of
/// `dev`. From there the wide tile is the faster one (768 rows of 256x8192: 0.58 ms against the split tile's 0.75;
/// of 512x2048: 0.21 against 0.34), and below it the split tile is (128 rows of 256x8192: 0.13 against 0.24).
pub fn wideFills(p: Params, dev: WideDevice) bool {
    if (dev.sms == 0 or dev.resident == 0) return false;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    return ((rows + 31) / 32) * ((n + 63) / 64) >= dev.sms;
}

/// The wide tile a BF16 or F16 pass takes under TF_QWEN4_FAST_PROJ, or null for the row tiles: passes of at most
/// sixteen rows, fewer than 512 outputs that leave the grid short of `dev` (wideFills) and input widths that are
/// not whole groups.
/// Thirty-two rows a tile, or twenty-four where that grid ends sooner on `dev`: fewer rows a block cost more weight
/// loads, but a grid that fills its last wave wastes no multiprocessor.
pub fn widePlan(p: Params, w: Range, dev: WideDevice) ?WidePlan {
    if (p.format != .bf16 and p.format != .f16) return null;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    if (rows <= 16 or k % 64 != 0 or (w.address & 1) != 0) return null;
    if (n < 512 and !wideFills(p, dev)) return null;
    const elements = rows * k;
    const grid_y = (n + 63) / 64;
    var tile_rows = wide_tile_rows[0];
    if (dev.sms != 0 and dev.resident != 0) {
        var best = wideTime(tile_rows, grid_y * ((rows + tile_rows - 1) / tile_rows), dev);
        for (wide_tile_rows[1..]) |t| {
            const time = wideTime(t, grid_y * ((rows + t - 1) / t), dev);
            if (time < best) {
                best = time;
                tile_rows = t;
            }
        }
    }
    return .{
        .f16 = p.format == .f16,
        .tile_rows = tile_rows,
        .grid_x = (rows + tile_rows - 1) / tile_rows,
        .grid_y = grid_y,
        .threads = 128,
        .permute_blocks = (elements + wide_permute_threads - 1) / wide_permute_threads,
        .permuted_bytes = elements * 2,
    };
}

/// Rows a tile of the wide tiles over regrouped weights (tf_qwen4_wide4_*), in the order of the tile kernels.
pub const wide4_tile_rows = [_]usize{ 16, 8 };
pub const wide4_columns = 128;
/// Bytes of a matrix's regrouped copy, or null for a matrix no wide tile takes: other formats, partial groups.
pub fn regroupedBytes(p: Params) ?usize {
    if (p.format != .bf16 and p.format != .f16) return null;
    if (p.n < 1 or p.k < 64 or @mod(p.k, 64) != 0) return null;
    return @as(usize, @intCast(p.n)) * @as(usize, @intCast(p.k)) * 2;
}
/// The wide tile over a matrix's regrouped copy `wp`, for the passes widePlan takes: the same regrouped x, four columns
/// a lane quad. Sixteen rows a tile where a block runs long (wide inputs, many outputs, a pass of hundreds of rows);
/// eight otherwise, which measured faster on a GB10 for 256-wide inputs, few outputs and 128-row passes.
pub fn wide4Plan(p: Params, w: Range, wp: Range, dev: WideDevice) ?WidePlan {
    var plan = widePlan(p, w, dev) orelse return null;
    const bytes = regroupedBytes(p) orelse return null;
    if (wp.len < bytes or (wp.address & 15) != 0) return null;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    plan.tile_rows = if (p.k >= 1024 and n >= 1024 and rows >= 256) wide4_tile_rows[0] else wide4_tile_rows[1];
    plan.grid_x = (rows + plan.tile_rows - 1) / plan.tile_rows;
    plan.grid_y = (n + wide4_columns - 1) / wide4_columns;
    return plan;
}

pub const SplitPlan = struct { f16: bool, grid_x: usize, grid_y: usize, grid_z: usize, threads: usize, permute_blocks: usize, permuted_bytes: usize, cells: usize, sums_bytes: usize, finish_blocks: usize };
pub const split_finish_threads = 256;
pub const split_max_outputs = 512;

/// The split tile a BF16 or F16 pass of at most 512 outputs takes under TF_QWEN4_FAST_PROJ: so few columns leave a
/// wide tile's grid nearly empty, so blocks also divide the input width, one 64-element group each, and a finish
/// launch adds an output's group sums in order. Null for passes of at most sixteen rows and partial groups.
pub fn splitPlan(p: Params, w: Range) ?SplitPlan {
    if (p.format != .bf16 and p.format != .f16) return null;
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    if (rows <= 16 or n == 0 or n > split_max_outputs or k < 64 or k % 64 != 0 or (w.address & 1) != 0) return null;
    return splitSlice(p, rows);
}

/// A slice's regrouped x and group sums together stay under this, half of GB10's 24 MB L2: past it the finish
/// launch reads the sums back from memory (768 rows of 256x8192 are 96 MB of sums, 1.18 ms; in 80-row slices 0.76 ms).
pub const split_slice_bytes = 12 << 20;
const split_slice_least = 32;

/// The rows a slice of a split pass takes: the whole pass when it fits `split_slice_bytes`, else even slices of
/// whole sixteen-row tiles. `p` is a pass splitPlan took.
pub fn splitSliceRows(p: Params) usize {
    const rows: usize = @intCast(p.rows);
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    const most = @max(split_slice_least, split_slice_bytes / (n * (k / 64) * 4 + k * 2) / 16 * 16);
    if (rows <= most) return rows;
    const slices = (rows + most - 1) / most;
    return ((rows + slices - 1) / slices + 15) / 16 * 16;
}

/// The group sums a slice needs at most, for inputs up to `width`: the scratch a caller keeps for encodeSplit.
pub fn splitSumsBytes(width: usize) usize {
    return @max(split_slice_bytes, split_slice_least * split_max_outputs * (width / 64) * 4);
}

/// The launches of `rows` rows of a pass splitPlan took: a slice may hold any count of rows.
pub fn splitSlice(p: Params, rows: usize) SplitPlan {
    const n: usize = @intCast(p.n);
    const k: usize = @intCast(p.k);
    const warps: usize = @min(4, (n + 15) / 16);
    const cells = rows * n;
    const elements = rows * k;
    return .{
        .f16 = p.format == .f16,
        .grid_x = (rows + 15) / 16,
        .grid_y = (n + warps * 16 - 1) / (warps * 16),
        .grid_z = k / 64,
        .threads = warps * 32,
        .permute_blocks = (elements + wide_permute_threads - 1) / wide_permute_threads,
        .permuted_bytes = elements * 2,
        .cells = cells,
        .sums_bytes = cells * (k / 64) * 4,
        .finish_blocks = (cells + split_finish_threads - 1) / split_finish_threads,
    };
}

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

test "weight-only F16 tiles: whole 512- or 256-element input widths alone, the BF16 tiles' grids" {
    const x: Range = .{ .address = 0x1000, .len = 0 };
    var p: Params = .{ .rows = 128, .n = 256, .k = 8192, .format = .f16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(F16Plan{ .index = 4, .grid_x = 256, .grid_y = 8, .threads = 32 }, f16Plan(p, x, x).?);
    p = .{ .rows = 128, .n = 8192, .k = 256, .format = .f16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(F16Plan{ .index = 9, .grid_x = 1024, .grid_y = 8, .threads = 128 }, f16Plan(p, x, x).?);
    p = .{ .rows = 1, .n = 4, .k = 8192, .format = .f16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(F16Plan{ .index = 0, .grid_x = 4, .grid_y = 1, .threads = 32 }, f16Plan(p, x, x).?);
    p.k = 8192 + 64;
    try std.testing.expectEqual(@as(?F16Plan, null), f16Plan(p, x, x));
    p = .{ .rows = 3, .n = 8192, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?F16Plan, null), f16Plan(p, x, x));
    p.format = .f16;
    try std.testing.expectEqual(@as(?F16Plan, null), f16Plan(p, .{ .address = 0x1008, .len = 0 }, x));
}

test "weight-only split tiles: BF16 and F16 passes over sixteen rows with at most 512 outputs and whole groups" {
    const w: Range = .{ .address = 0x1000, .len = 0 };
    var p: Params = .{ .rows = 128, .n = 256, .k = 8192, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(SplitPlan{ .f16 = false, .grid_x = 8, .grid_y = 4, .grid_z = 128, .threads = 128, .permute_blocks = 4096, .permuted_bytes = 2097152, .cells = 32768, .sums_bytes = 16777216, .finish_blocks = 128 }, splitPlan(p, w).?);
    p = .{ .rows = 17, .n = 4, .k = 8192, .format = .f16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(SplitPlan{ .f16 = true, .grid_x = 2, .grid_y = 1, .grid_z = 128, .threads = 32, .permute_blocks = 544, .permuted_bytes = 278528, .cells = 68, .sums_bytes = 34816, .finish_blocks = 1 }, splitPlan(p, w).?);
    try std.testing.expectEqual(@as(?SplitPlan, null), splitPlan(p, .{ .address = 0x1001, .len = 0 }));
    p.rows = 16;
    try std.testing.expectEqual(@as(?SplitPlan, null), splitPlan(p, w));
    p = .{ .rows = 128, .n = 513, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?SplitPlan, null), splitPlan(p, w));
    p = .{ .rows = 128, .n = 512, .k = 2080, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?SplitPlan, null), splitPlan(p, w));
    p = .{ .rows = 128, .n = 512, .k = 2048, .format = .mlx8, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?SplitPlan, null), splitPlan(p, w));
    p = .{ .rows = 100, .n = 50, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(SplitPlan{ .f16 = false, .grid_x = 7, .grid_y = 1, .grid_z = 32, .threads = 128, .permute_blocks = 800, .permuted_bytes = 409600, .cells = 5000, .sums_bytes = 640000, .finish_blocks = 20 }, splitPlan(p, w).?);
}

test "weight-only wide tiles: few outputs take them once the grid holds a block for every multiprocessor" {
    const w: Range = .{ .address = 0x1000, .len = 0 };
    const gb10: WideDevice = .{ .sms = 48, .resident = 2 };
    // rows, outputs, inputs, the wide tile's rows (0: the split tile keeps the pass)
    const cases = [_][4]u16{
        .{ 768, 256, 8192, 32 }, .{ 576, 256, 8192, 24 }, .{ 512, 256, 8192, 24 },  .{ 384, 256, 8192, 32 },
        .{ 352, 256, 8192, 0 },  .{ 128, 256, 8192, 0 },  .{ 768, 4, 8192, 0 },     .{ 1024, 32, 2048, 0 },
        .{ 768, 256, 2048, 32 }, .{ 768, 128, 8192, 32 }, .{ 1024, 256, 8192, 24 }, .{ 256, 448, 2048, 24 },
    };
    for (cases) |c| {
        const p: Params = .{ .rows = c[0], .n = c[1], .k = c[2], .format = .bf16, .group = 64, .scale_kind = .bf16 };
        try std.testing.expectEqual(c[3] != 0, wideFills(p, gb10));
        try std.testing.expect(!wideFills(p, .{}));
        try std.testing.expectEqual(@as(?WidePlan, null), widePlan(p, w, .{}));
        if (widePlan(p, w, gb10)) |plan| {
            try std.testing.expectEqual(@as(usize, c[3]), plan.tile_rows);
            try std.testing.expectEqual((@as(usize, c[1]) + 63) / 64, plan.grid_y);
        } else try std.testing.expectEqual(@as(u16, 0), c[3]);
    }
    // 512 outputs keep a wide plan at any width; the split tile is asked first and declines only a full grid.
    var p: Params = .{ .rows = 128, .n = 512, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expect(!wideFills(p, gb10) and widePlan(p, w, gb10) != null);
    p.rows = 192;
    try std.testing.expect(wideFills(p, gb10));
}

test "weight-only split tiles: a wide pass runs in slices whose sums and regrouped x fit the slice budget" {
    // rows, outputs, inputs, rows a slice
    const cases = [_][4]u16{
        .{ 768, 256, 8192, 80 }, .{ 768, 512, 2048, 160 }, .{ 768, 256, 2048, 256 }, .{ 768, 4, 8192, 384 },
        .{ 768, 32, 2048, 768 }, .{ 128, 256, 8192, 64 },  .{ 128, 512, 2048, 128 }, .{ 1000, 512, 8192, 32 },
        .{ 17, 512, 8192, 17 },  .{ 33, 512, 8192, 32 },   .{ 1024, 256, 8192, 80 }, .{ 384, 256, 8192, 80 },
    };
    for (cases) |c| {
        const p: Params = .{ .rows = c[0], .n = c[1], .k = c[2], .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const per = splitSliceRows(p);
        try std.testing.expectEqual(@as(usize, c[3]), per);
        const widest = splitSlice(p, per);
        try std.testing.expect(widest.sums_bytes <= splitSumsBytes(8192));
        try std.testing.expect(per == c[0] or widest.sums_bytes + widest.permuted_bytes <= split_slice_bytes or per == split_slice_least);
    }
    try std.testing.expectEqual(@as(usize, 12 << 20), splitSumsBytes(8192));
    const p: Params = .{ .rows = 768, .n = 256, .k = 8192, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(SplitPlan{ .f16 = false, .grid_x = 3, .grid_y = 4, .grid_z = 128, .threads = 128, .permute_blocks = 1536, .permuted_bytes = 786432, .cells = 12288, .sums_bytes = 6291456, .finish_blocks = 48 }, splitSlice(p, 48));
}

test "weight-only wide tiles: BF16 and F16 passes over sixteen rows with at least 512 outputs and whole groups" {
    const w: Range = .{ .address = 0x1000, .len = 0 };
    const none: WideDevice = .{};
    var p: Params = .{ .rows = 128, .n = 8192, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(WidePlan{ .f16 = false, .tile_rows = 32, .grid_x = 4, .grid_y = 128, .threads = 128, .permute_blocks = 1024, .permuted_bytes = 524288 }, widePlan(p, w, none).?);
    p = .{ .rows = 17, .n = 513, .k = 2048, .format = .f16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(WidePlan{ .f16 = true, .tile_rows = 32, .grid_x = 1, .grid_y = 9, .threads = 128, .permute_blocks = 136, .permuted_bytes = 69632 }, widePlan(p, w, none).?);
    try std.testing.expectEqual(@as(?WidePlan, null), widePlan(p, .{ .address = 0x1001, .len = 0 }, none));
    p.rows = 16;
    try std.testing.expectEqual(@as(?WidePlan, null), widePlan(p, w, none));
    p = .{ .rows = 128, .n = 511, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?WidePlan, null), widePlan(p, w, none));
    p = .{ .rows = 128, .n = 512, .k = 2080, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?WidePlan, null), widePlan(p, w, none));
    p = .{ .rows = 128, .n = 512, .k = 2048, .format = .mlx8, .group = 64, .scale_kind = .bf16 };
    try std.testing.expectEqual(@as(?WidePlan, null), widePlan(p, w, none));
}

test "weight-only wide tiles: twenty-four rows a tile where that grid's waves end sooner on the device" {
    const w: Range = .{ .address = 0x1000, .len = 0 };
    const gb10: WideDevice = .{ .sms = 48, .resident = 2 };
    // Rows, outputs and expected tile height on GB10.
    const cases = [_][3]usize{
        .{ 128, 8192, 32 }, .{ 102, 8192, 24 }, .{ 96, 8192, 32 }, .{ 72, 8192, 24 },  .{ 57, 8192, 32 }, .{ 48, 8192, 24 },  .{ 17, 8192, 24 },
        .{ 128, 4096, 32 }, .{ 102, 4096, 32 }, .{ 96, 4096, 32 }, .{ 72, 4096, 24 },  .{ 57, 4096, 24 }, .{ 128, 2048, 24 }, .{ 96, 2048, 32 },
        .{ 72, 2048, 24 },  .{ 33, 2048, 24 },  .{ 17, 2048, 24 }, .{ 128, 1024, 24 }, .{ 96, 1024, 32 }, .{ 72, 1024, 24 },  .{ 128, 640, 32 },
        .{ 102, 640, 32 },  .{ 96, 640, 24 },
    };
    for (cases) |c| {
        const p: Params = .{ .rows = @intCast(c[0]), .n = @intCast(c[1]), .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const plan = widePlan(p, w, gb10).?;
        try std.testing.expectEqual(c[2], plan.tile_rows);
        try std.testing.expectEqual((c[0] + c[2] - 1) / c[2], plan.grid_x);
        try std.testing.expectEqual((c[1] + 63) / 64, plan.grid_y);
    }
}
