//! Model-agnostic FITQ 2.0 Metal 4 INT8 / Metal 3.2 runtime planner, ABI contract, and dispatch encoders.
const std = @import("std");

pub const alignment: u64 = 256;
pub const max_w8_scratch_bytes: u64 = 15 * 1024 * 1024;
pub const plain8_code_id: u32 = 15;
pub const tile_dim: u32 = 16;
pub const panel_n: u32 = 128;
pub const panel_k: u32 = 128;

pub const Spec = struct {
    name: []const u8,
    code: u32,
    V: u32,
    L: u32,
    kS: u32,
    f_bits: u32,
    fam: u32,
    sc: u32,
    delta: u32,
    W: u32,
    w_c: u32,
    centre256: i32,
    unit_bits: u32,
};

pub const specs = [15]Spec{
    .{ .name = "fq0p5", .code = 0, .V = 16, .L = 32, .kS = 8, .f_bits = 0, .fam = 0, .sc = 1, .delta = 0, .W = 4, .w_c = 4, .centre256 = 384, .unit_bits = 0x3F40BFF2 },
    .{ .name = "fq0p75", .code = 1, .V = 16, .L = 32, .kS = 12, .f_bits = 0, .fam = 1, .sc = 1, .delta = 0, .W = 6, .w_c = 6, .centre256 = 256, .unit_bits = 0x3FA43882 },
    .{ .name = "fq1", .code = 2, .V = 8, .L = 32, .kS = 8, .f_bits = 0, .fam = 2, .sc = 1, .delta = 0, .W = 8, .w_c = 8, .centre256 = 1920, .unit_bits = 0x3E56958A },
    .{ .name = "fq1p25", .code = 3, .V = 8, .L = 32, .kS = 10, .f_bits = 0, .fam = 3, .sc = 1, .delta = 0, .W = 10, .w_c = 10, .centre256 = 3840, .unit_bits = 0x3E18AD25 },
    .{ .name = "fq1p5", .code = 4, .V = 8, .L = 32, .kS = 12, .f_bits = 0, .fam = 3, .sc = 1, .delta = 0, .W = 12, .w_c = 12, .centre256 = 3840, .unit_bits = 0x3E19EED5 },
    .{ .name = "fq1p75", .code = 5, .V = 4, .L = 32, .kS = 7, .f_bits = 0, .fam = 4, .sc = 1, .delta = 0, .W = 14, .w_c = 14, .centre256 = 3840, .unit_bits = 0x3E24ED9B },
    .{ .name = "fq2", .code = 6, .V = 4, .L = 32, .kS = 8, .f_bits = 0, .fam = 5, .sc = 1, .delta = 0, .W = 16, .w_c = 16, .centre256 = 5760, .unit_bits = 0x3E004030 },
    .{ .name = "fq2p5", .code = 7, .V = 4, .L = 32, .kS = 10, .f_bits = 0, .fam = 5, .sc = 1, .delta = 0, .W = 20, .w_c = 20, .centre256 = 5760, .unit_bits = 0x3E05617A },
    .{ .name = "fq3", .code = 8, .V = 4, .L = 32, .kS = 8, .f_bits = 1, .fam = 4, .sc = 1, .delta = 8, .W = 24, .w_c = 16, .centre256 = 4864, .unit_bits = 0x3E18A01C },
    .{ .name = "fq3p5", .code = 9, .V = 4, .L = 24, .kS = 6, .f_bits = 2, .fam = 4, .sc = 1, .delta = 4, .W = 28, .w_c = 12, .centre256 = 5376, .unit_bits = 0x3E14F4B8 },
    .{ .name = "fq4", .code = 10, .V = 4, .L = 32, .kS = 8, .f_bits = 2, .fam = 5, .sc = 1, .delta = 4, .W = 32, .w_c = 16, .centre256 = 7296, .unit_bits = 0x3DF62ACF },
    .{ .name = "fq4p5", .code = 11, .V = 4, .L = 32, .kS = 10, .f_bits = 2, .fam = 5, .sc = 1, .delta = 4, .W = 36, .w_c = 20, .centre256 = 7296, .unit_bits = 0x3DFCE181 },
    .{ .name = "fq5", .code = 12, .V = 4, .L = 32, .kS = 8, .f_bits = 3, .fam = 5, .sc = 4, .delta = 7, .W = 40, .w_c = 16, .centre256 = 29312, .unit_bits = 0x3D073D59 },
    .{ .name = "fq5p5", .code = 13, .V = 4, .L = 24, .kS = 6, .f_bits = 4, .fam = 5, .sc = 3, .delta = 4, .W = 44, .w_c = 12, .centre256 = 24960, .unit_bits = 0x3D1DDC2B },
    .{ .name = "fq6", .code = 14, .V = 4, .L = 32, .kS = 8, .f_bits = 4, .fam = 6, .sc = 3, .delta = 4, .W = 48, .w_c = 16, .centre256 = 30720, .unit_bits = 0x3D116618 },
};

pub const GemvArgs = extern struct {
    n: u32,
    k: u32,
    rows: u32,
    rot_out: u32,
    has_out_signs: u32,
    out_f32: u32,
    split_k: u32,
    code: u32 = 0,
};

pub const QuantArgs = extern struct { rows: u32, k: u32, has_sign_in: u32, do_fwht: u32 };
pub const DecodeArgs = extern struct { n_tiles: u32, k_tiles: u32, n_panel0: u32, n_panels: u32 };
pub const PrefillArgs = extern struct { m: u32, n: u32, k: u32, out_f32: u32, n_panel0: u32, code: u32 = 0 };

comptime {
    if (@sizeOf(GemvArgs) != 32 or @alignOf(GemvArgs) != 4) @compileError("GemvArgs ABI mismatch");
    if (@sizeOf(QuantArgs) != 16 or @alignOf(QuantArgs) != 4) @compileError("QuantArgs ABI mismatch");
    if (@sizeOf(DecodeArgs) != 16 or @alignOf(DecodeArgs) != 4) @compileError("DecodeArgs ABI mismatch");
    if (@sizeOf(PrefillArgs) != 24 or @alignOf(PrefillArgs) != 4) @compileError("PrefillArgs ABI mismatch");
}

pub const Entry = struct {
    symbol: []const u8,
    threads: u32 = 128,
    tg_bytes: u32 = 0,
    buffers: u8,
    prefill: bool = false,
    nax: bool = false,
};

pub const entries = [_]Entry{
    .{ .symbol = "tf_fitq2_unpack_tiles", .buffers = 4 },
    .{ .symbol = "tf_fitq2_gemv_reduce_sk", .buffers = 3 },
    .{ .symbol = "tf_fitq2_gemv_reduce_sk_rot128", .buffers = 4 },
    .{ .symbol = "tf_fitq2_rot128_in", .buffers = 4 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_1_sk1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_1_sk1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_1_sk1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_1_sk1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_gen_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_gen_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq2_1", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq2_2", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq2_4", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq3_1", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq3_2", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq3_4", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq3p5_1", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq3p5_2", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq3p5_4", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq4_1", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq4_2", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_fq4_4", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_gen_1", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_a8_gen_4", .buffers = 8 },
    .{ .symbol = "tf_fitq2_gemv_plain8_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_quant_a8", .buffers = 6, .prefill = true },
    .{ .symbol = "tf_fitq2_quant_a8_row", .tg_bytes = 32, .buffers = 6, .prefill = true },
    .{ .symbol = "tf_fitq2_decode_w8_panel_fq2", .buffers = 3, .prefill = true },
    .{ .symbol = "tf_fitq2_decode_w8_panel_fq3", .buffers = 3, .prefill = true },
    .{ .symbol = "tf_fitq2_decode_w8_panel_fq3p5", .buffers = 3, .prefill = true },
    .{ .symbol = "tf_fitq2_decode_w8_panel_fq4", .buffers = 3, .prefill = true },
    .{ .symbol = "tf_fitq2_decode_w8_panel_gen", .buffers = 4, .prefill = true },
    .{ .symbol = "tf_fitq2_decode_w8_panel_plain8", .buffers = 3, .prefill = true },
    .{ .symbol = "tf_fitq2_prefill_fq2_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_fq3_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_fq3p5_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_fq4_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_fq5_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_fq6_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_gen_64x128", .threads = 256, .tg_bytes = 16896, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_fq2_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_fq3_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_fq3p5_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_fq4_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_gen_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_plain8_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_row_fq2_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_row_fq3_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_row_fq3p5_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_row_fq4_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_row_gen_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_panel_row_plain8_64x64", .tg_bytes = 16384, .buffers = 7, .prefill = true, .nax = true },
    .{ .symbol = "tf_fitq2_prefill_m32_fq2", .tg_bytes = 20480, .buffers = 5, .prefill = true },
    .{ .symbol = "tf_fitq2_prefill_m32_fq3", .tg_bytes = 20480, .buffers = 5, .prefill = true },
    .{ .symbol = "tf_fitq2_prefill_m32_fq3p5", .tg_bytes = 20480, .buffers = 5, .prefill = true },
    .{ .symbol = "tf_fitq2_prefill_m32_fq4", .tg_bytes = 20480, .buffers = 5, .prefill = true },
    .{ .symbol = "tf_fitq2_prefill_m32_gen", .tg_bytes = 20480, .buffers = 5, .prefill = true },
    .{ .symbol = "tf_fitq2_prefill_m32_plain8", .tg_bytes = 20480, .buffers = 5, .prefill = true },
};

pub const W8Plan = struct {
    chunk_panels: u32,
    total_panels: u32,
    scratch_bytes: u64,
    n_chunks: u32,
};

pub fn signBytes(n: u64) !u64 {
    const rounded = std.math.add(u64, n, 31) catch return error.Overflow;
    return (rounded / 32) * 4;
}

pub fn payloadBytes(n: u32, k: u32, code: u32) !u64 {
    if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % tile_dim) != 0) return error.BadShape;
    if (code == plain8_code_id) return std.math.mul(u64, n, k) catch error.Overflow;
    if (code >= specs.len) return error.BadCode;
    const nt = @as(u64, n / tile_dim);
    const kt = @as(u64, k / tile_dim);
    const tiles = std.math.mul(u64, nt, kt) catch return error.Overflow;
    return std.math.mul(u64, tiles, @as(u64, specs[code].W) * 4) catch error.Overflow;
}

pub fn validateShape(n: u32, k: u32, rot_in: u32, rot_out: u32, is_prefill: bool) !void {
    if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % tile_dim) != 0) return error.BadShape;
    if (is_prefill and (k % panel_k) != 0) return error.BadShape;
    if (rot_in != 1 and rot_in != 128) return error.BadRotation;
    if (rot_out != 1 and rot_out != 128) return error.BadRotation;
    if ((k % rot_in) != 0 or (n % rot_out) != 0) return error.BadRotation;
}

pub fn validateLayout(
    n: u32,
    k: u32,
    code: u32,
    weight_bytes: u64,
    scale_bytes: u64,
    sign_in_bytes: u64,
    sign_out_bytes: u64,
    rot_in: u32,
    rot_out: u32,
) !void {
    try validateShape(n, k, rot_in, rot_out, false);
    if (weight_bytes < try payloadBytes(n, k, code)) return error.ShortWeights;
    const want_s = std.math.mul(u64, n, 4) catch return error.Overflow;
    if (scale_bytes < want_s) return error.ShortScales;
    if (rot_in == 128 and sign_in_bytes < try signBytes(k)) return error.BadSigns;
    if (rot_out == 128 and sign_out_bytes < try signBytes(n)) return error.BadSigns;
}

/// Plans N-chunked panel-major `W8` scratch (`<= budget_bytes`, default 15 MiB `< 16 MB`).
pub fn planW8Scratch(n: u32, k: u32, budget_bytes: u64) !W8Plan {
    if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % panel_k) != 0) return error.BadShape;
    const total_panels = (n + panel_n - 1) / panel_n;
    const pbytes = std.math.mul(u64, panel_n, k) catch return error.Overflow;
    if (budget_bytes < pbytes) return error.ScratchBudgetTooSmall;
    const fit = budget_bytes / pbytes;
    const chunk_panels: u32 = @intCast(@min(@as(u64, total_panels), fit));
    const scratch_bytes = std.math.mul(u64, chunk_panels, pbytes) catch return error.Overflow;
    const n_chunks = (total_panels + chunk_panels - 1) / chunk_panels;
    return .{
        .chunk_panels = chunk_panels,
        .total_panels = total_panels,
        .scratch_bytes = scratch_bytes,
        .n_chunks = n_chunks,
    };
}

pub fn chooseSplitK(n: u32, k: u32, rows: u32, is_plain8: bool) u32 {
    const k_tiles = @max(1, k / tile_dim);
    if (is_plain8) return @min(k_tiles, if (n <= 1536 and k >= 4096) @as(u32, 4) else 1);
    const raw: u32 = if (rows > 1) blk: {
        if (n <= 1536) break :blk 32;
        if (k <= 1536) break :blk 16;
        break :blk 32;
    } else blk: {
        if (k <= 1536) break :blk 8;
        if (n <= 1536) break :blk 24;
        if (k >= 22528) break :blk 16;
        if (n >= 22528) break :blk 12;
        break :blk 16;
    };
    return @min(k_tiles, raw);
}

pub fn gemvGridX(n: u32, rows: u32, code: u32) u32 {
    if (code == plain8_code_id) return (n + 3) / 4;
    const n_tiles = n / tile_dim;
    const nt_tg: u32 = if (rows == 1 or code == 9 or code == 12 or code == 14 or (code != 6 and code != 8 and code != 10)) 8 else 32;
    return (n_tiles + nt_tg - 1) / nt_tg;
}

pub fn gemvKernel(code: u32, rows: u32, a8: bool, split_k: u32) ![]const u8 {
    if (rows == 0 or rows > 4) return error.BadRows;
    if (code == plain8_code_id) {
        if (a8) return error.UnsupportedMode;
        return if (rows == 1) "tf_fitq2_gemv_plain8_1" else if (rows == 2) "tf_fitq2_gemv_plain8_2" else "tf_fitq2_gemv_plain8_4";
    }
    if (code >= specs.len) return error.BadCode;
    if (!a8) {
        if (rows == 1 and split_k == 1) {
            return switch (code) {
                6 => "tf_fitq2_gemv_bw_fq2_1_sk1",
                8 => "tf_fitq2_gemv_bw_fq3_1_sk1",
                9 => "tf_fitq2_gemv_bw_fq3p5_1_sk1",
                10 => "tf_fitq2_gemv_bw_fq4_1_sk1",
                12 => "tf_fitq2_gemv_bw_fq5_1",
                14 => "tf_fitq2_gemv_bw_fq6_1",
                else => "tf_fitq2_gemv_bw_gen_1",
            };
        }
        return switch (code) {
            6 => if (rows == 1) "tf_fitq2_gemv_bw_fq2_1" else if (rows == 2) "tf_fitq2_gemv_bw_fq2_2" else "tf_fitq2_gemv_bw_fq2_4",
            8 => if (rows == 1) "tf_fitq2_gemv_bw_fq3_1" else if (rows == 2) "tf_fitq2_gemv_bw_fq3_2" else "tf_fitq2_gemv_bw_fq3_4",
            9 => if (rows == 1) "tf_fitq2_gemv_bw_fq3p5_1" else if (rows == 2) "tf_fitq2_gemv_bw_fq3p5_2" else "tf_fitq2_gemv_bw_fq3p5_4",
            10 => if (rows == 1) "tf_fitq2_gemv_bw_fq4_1" else if (rows == 2) "tf_fitq2_gemv_bw_fq4_2" else "tf_fitq2_gemv_bw_fq4_4",
            12 => if (rows == 1) "tf_fitq2_gemv_bw_fq5_1" else "tf_fitq2_gemv_bw_fq5_4",
            14 => if (rows == 1) "tf_fitq2_gemv_bw_fq6_1" else "tf_fitq2_gemv_bw_fq6_4",
            else => if (rows == 1) "tf_fitq2_gemv_bw_gen_1" else "tf_fitq2_gemv_bw_gen_4",
        };
    }
    return switch (code) {
        6 => if (rows == 1) "tf_fitq2_gemv_a8_fq2_1" else if (rows == 2) "tf_fitq2_gemv_a8_fq2_2" else "tf_fitq2_gemv_a8_fq2_4",
        8 => if (rows == 1) "tf_fitq2_gemv_a8_fq3_1" else if (rows == 2) "tf_fitq2_gemv_a8_fq3_2" else "tf_fitq2_gemv_a8_fq3_4",
        9 => if (rows == 1) "tf_fitq2_gemv_a8_fq3p5_1" else if (rows == 2) "tf_fitq2_gemv_a8_fq3p5_2" else "tf_fitq2_gemv_a8_fq3p5_4",
        10 => if (rows == 1) "tf_fitq2_gemv_a8_fq4_1" else if (rows == 2) "tf_fitq2_gemv_a8_fq4_2" else "tf_fitq2_gemv_a8_fq4_4",
        else => if (rows == 1) "tf_fitq2_gemv_a8_gen_1" else "tf_fitq2_gemv_a8_gen_4",
    };
}

pub fn decodePanelKernel(code: u32) ![]const u8 {
    if (code == plain8_code_id) return "tf_fitq2_decode_w8_panel_plain8";
    if (code >= specs.len) return error.BadCode;
    return switch (code) {
        6 => "tf_fitq2_decode_w8_panel_fq2",
        8 => "tf_fitq2_decode_w8_panel_fq3",
        9 => "tf_fitq2_decode_w8_panel_fq3p5",
        10 => "tf_fitq2_decode_w8_panel_fq4",
        else => "tf_fitq2_decode_w8_panel_gen",
    };
}

pub fn prefillFusedKernel(code: u32) ![]const u8 {
    if (code >= specs.len) return error.BadCode;
    return switch (code) {
        6 => "tf_fitq2_prefill_fq2_64x128",
        8 => "tf_fitq2_prefill_fq3_64x128",
        9 => "tf_fitq2_prefill_fq3p5_64x128",
        10 => "tf_fitq2_prefill_fq4_64x128",
        12 => "tf_fitq2_prefill_fq5_64x128",
        14 => "tf_fitq2_prefill_fq6_64x128",
        else => "tf_fitq2_prefill_gen_64x128",
    };
}

pub fn prefillPanelKernel(code: u32, per_row: bool) ![]const u8 {
    if (code == plain8_code_id) return if (per_row) "tf_fitq2_prefill_panel_row_plain8_64x64" else "tf_fitq2_prefill_panel_plain8_64x64";
    if (code >= specs.len) return error.BadCode;
    if (per_row) {
        return switch (code) {
            6 => "tf_fitq2_prefill_panel_row_fq2_64x64",
            8 => "tf_fitq2_prefill_panel_row_fq3_64x64",
            9 => "tf_fitq2_prefill_panel_row_fq3p5_64x64",
            10 => "tf_fitq2_prefill_panel_row_fq4_64x64",
            else => "tf_fitq2_prefill_panel_row_gen_64x64",
        };
    }
    return switch (code) {
        6 => "tf_fitq2_prefill_panel_fq2_64x64",
        8 => "tf_fitq2_prefill_panel_fq3_64x64",
        9 => "tf_fitq2_prefill_panel_fq3p5_64x64",
        10 => "tf_fitq2_prefill_panel_fq4_64x64",
        else => "tf_fitq2_prefill_panel_gen_64x64",
    };
}

pub fn prefillM32Kernel(code: u32) ![]const u8 {
    if (code == plain8_code_id) return "tf_fitq2_prefill_m32_plain8";
    if (code >= specs.len) return error.BadCode;
    return switch (code) {
        6 => "tf_fitq2_prefill_m32_fq2",
        8 => "tf_fitq2_prefill_m32_fq3",
        9 => "tf_fitq2_prefill_m32_fq3p5",
        10 => "tf_fitq2_prefill_m32_fq4",
        else => "tf_fitq2_prefill_m32_gen",
    };
}

pub fn encodeGemvG1(enc: anytype, pipe: anytype, w: anytype, s: anytype, x: anytype, y: anytype, p: anytype, args: GemvArgs, tg_x: u32, sk: u32, tg_size: anytype) void {
    enc.setPipeline(pipe);
    enc.setBuffer(w.buf, w.off, 0);
    enc.setBuffer(s.buf, s.off, 1);
    enc.setBuffer(x.buf, x.off, 2);
    enc.setBuffer(y.buf, y.off, 3);
    enc.setBuffer(p.buf, p.off, 4);
    enc.setValue(args, 5);
    enc.dispatchGroups(.{ .width = tg_x, .height = @max(1, sk), .depth = 1 }, tg_size);
}

pub fn encodeGemvA8(enc: anytype, pipe: anytype, w: anytype, s: anytype, a8: anytype, as: anytype, az: anytype, y: anytype, p: anytype, args: GemvArgs, tg_x: u32, sk: u32, tg_size: anytype) void {
    enc.setPipeline(pipe);
    enc.setBuffer(w.buf, w.off, 0);
    enc.setBuffer(s.buf, s.off, 1);
    enc.setBuffer(a8.buf, a8.off, 2);
    enc.setBuffer(as.buf, as.off, 3);
    enc.setBuffer(az.buf, az.off, 4);
    enc.setBuffer(y.buf, y.off, 5);
    enc.setBuffer(p.buf, p.off, 6);
    enc.setValue(args, 7);
    enc.dispatchGroups(.{ .width = tg_x, .height = @max(1, sk), .depth = 1 }, tg_size);
}

pub fn encodeQuantA8(enc: anytype, pipe: anytype, x: anytype, sign_in: anytype, a8: anytype, as: anytype, az: anytype, args: QuantArgs, per_row: bool, tg_size: anytype) void {
    enc.setPipeline(pipe);
    enc.setBuffer(x.buf, x.off, 0);
    enc.setBuffer(sign_in.buf, sign_in.off, 1);
    enc.setBuffer(a8.buf, a8.off, 2);
    enc.setBuffer(as.buf, as.off, 3);
    enc.setBuffer(az.buf, az.off, 4);
    enc.setValue(args, 5);
    if (per_row) {
        enc.dispatchGroups(.{ .width = args.rows, .height = 1, .depth = 1 }, tg_size);
    } else {
        const kb = args.k / panel_k;
        enc.dispatchGroups(.{ .width = (kb + 3) / 4, .height = args.rows, .depth = 1 }, tg_size);
    }
}

pub fn encodePrefillChunked(
    enc: anytype,
    dec_pipe: anytype,
    panel_pipe: anytype,
    a8: anytype,
    as: anytype,
    az: anytype,
    w: anytype,
    w8: anytype,
    s: anytype,
    y: anytype,
    m: u32,
    n: u32,
    k: u32,
    out_f32: u32,
    code: u32,
    plan: W8Plan,
    tg_size: anytype,
) void {
    const is_gen = (code != plain8_code_id and code != 6 and code != 8 and code != 9 and code != 10);
    var p0: u32 = 0;
    while (p0 < plan.total_panels) : (p0 += plan.chunk_panels) {
        const np = @min(plan.chunk_panels, plan.total_panels - p0);
        const da = DecodeArgs{ .n_tiles = n / tile_dim, .k_tiles = k / tile_dim, .n_panel0 = p0, .n_panels = np };
        enc.setPipeline(dec_pipe);
        enc.setBuffer(w.buf, w.off, 0);
        enc.setBuffer(w8.buf, w8.off, 1);
        enc.setValue(da, 2);
        if (is_gen) enc.setValue(code, 3);
        enc.dispatchGroups(.{ .width = np * 2, .height = k / tile_dim, .depth = 1 }, tg_size);
        const pa = PrefillArgs{ .m = m, .n = n, .k = k, .out_f32 = out_f32, .n_panel0 = p0, .code = code };
        enc.setPipeline(panel_pipe);
        enc.setBuffer(a8.buf, a8.off, 0);
        enc.setBuffer(as.buf, as.off, 1);
        enc.setBuffer(az.buf, az.off, 2);
        enc.setBuffer(w8.buf, w8.off, 3);
        enc.setBuffer(s.buf, s.off, 4);
        enc.setBuffer(y.buf, y.off, 5);
        enc.setValue(pa, 6);
        enc.dispatchGroups(.{ .width = (m + 63) / 64, .height = np * 2, .depth = 1 }, tg_size);
    }
}

pub fn encodePrefillM32(enc: anytype, pipe: anytype, x: anytype, w: anytype, s: anytype, y: anytype, args: PrefillArgs, tg_size: anytype) void {
    enc.setPipeline(pipe);
    enc.setBuffer(x.buf, x.off, 0);
    enc.setBuffer(w.buf, w.off, 1);
    enc.setBuffer(s.buf, s.off, 2);
    enc.setBuffer(y.buf, y.off, 3);
    enc.setValue(args, 4);
    enc.dispatchGroups(.{ .width = (args.n + 63) / 64, .height = (args.m + 63) / 64, .depth = 1 }, tg_size);
}

/// Loads one Metal library with explicit options; callers pass `kernel_sources.core_fitq2_*`.
pub fn loadLibrary(comptime Library: type, device: anytype, source: []const u8, options: anytype) @TypeOf(Library.fromSource(device, source, options)) {
    return Library.fromSource(device, source, options);
}

pub fn encodeReduce(enc: anytype, reduce_pipe: anytype, rot_pipe: anytype, p: anytype, out_signs: anytype, y: anytype, args: GemvArgs, tg_size: anytype) void {
    if (args.rot_out == 128) {
        const blocks = args.rows * (args.n / 128);
        enc.setPipeline(rot_pipe);
        enc.setBuffer(p.buf, p.off, 0);
        enc.setBuffer(out_signs.buf, out_signs.off, 1);
        enc.setBuffer(y.buf, y.off, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(.{ .width = (blocks + 3) / 4, .height = 1, .depth = 1 }, tg_size);
    } else {
        const total = args.rows * args.n;
        enc.setPipeline(reduce_pipe);
        enc.setBuffer(p.buf, p.off, 0);
        enc.setBuffer(y.buf, y.off, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(.{ .width = (total + 127) / 128, .height = 1, .depth = 1 }, tg_size);
    }
}
