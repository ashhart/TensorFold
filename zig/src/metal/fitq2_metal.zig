//! Model-agnostic FITQ 2.0 Metal 3.2 lossless FP32 decode GEMV planner, ABI, and dispatch encoders.
const std = @import("std");

pub const alignment: u64 = 256;
pub const plain8_code_id: u32 = 15;
pub const tile_dim: u32 = 16;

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

comptime {
    if (@sizeOf(GemvArgs) != 32 or @alignOf(GemvArgs) != 4) @compileError("GemvArgs ABI mismatch");
}

pub const Entry = struct {
    symbol: []const u8,
    threads: u32 = 128,
    tg_bytes: u32 = 0,
    buffers: u8,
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
    .{ .symbol = "tf_fitq2_gemv_plain8_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_4", .buffers = 6 },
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

pub fn validateShape(n: u32, k: u32, rot_in: u32, rot_out: u32) !void {
    if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % tile_dim) != 0) return error.BadShape;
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
    try validateShape(n, k, rot_in, rot_out);
    if (weight_bytes < try payloadBytes(n, k, code)) return error.ShortWeights;
    const want_s = std.math.mul(u64, n, 4) catch return error.Overflow;
    if (scale_bytes < want_s) return error.ShortScales;
    if (rot_in == 128 and sign_in_bytes < try signBytes(k)) return error.BadSigns;
    if (rot_out == 128 and sign_out_bytes < try signBytes(n)) return error.BadSigns;
}

/// Deterministic K-split strictly from `(n, k)` so `M = 1, 2, 4` match byte-for-byte per row.
pub fn chooseSplitK(n: u32, k: u32) u32 {
    const k_tiles = @max(1, k / tile_dim);
    const raw: u32 = if (k <= 1536) 8 else if (n <= 1536) 24 else if (k >= 22528) 16 else if (n >= 22528) 12 else 16;
    return @min(k_tiles, raw);
}

pub fn gemvGridX(n: u32, rows: u32, code: u32) u32 {
    if (code == plain8_code_id) return (n + 3) / 4;
    const n_tiles = n / tile_dim;
    const nt_tg: u32 = if (rows == 1 or code == 9 or code == 12 or code == 14 or (code != 6 and code != 8 and code != 10)) 8 else 32;
    return (n_tiles + nt_tg - 1) / nt_tg;
}

pub fn gemvKernel(code: u32, rows: u32, split_k: u32) ![]const u8 {
    if (rows == 0 or rows > 4) return error.BadRows;
    if (split_k == 0) return error.InvalidSplitK;
    if (code == plain8_code_id) {
        return if (rows == 1) "tf_fitq2_gemv_plain8_1" else if (rows == 2) "tf_fitq2_gemv_plain8_2" else "tf_fitq2_gemv_plain8_4";
    }
    if (code >= specs.len) return error.BadCode;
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

fn bufIdentity(buf: anytype) u64 {
    const T = @TypeOf(buf);
    if (@typeInfo(T) == .pointer) return @intFromPtr(buf);
    if (@hasDecl(T, "gpuAddress")) {
        const addr = buf.gpuAddress();
        if (addr != 0) return addr;
    }
    if (@hasField(T, "id")) {
        const id = buf.id;
        return switch (@typeInfo(@TypeOf(id))) {
            .pointer => @intFromPtr(id),
            .optional => if (id) |ptr| @intFromPtr(ptr) else 0,
            .int, .comptime_int => @intCast(id),
            else => 0,
        };
    }
    return 0;
}

/// Refuses overlapping byte ranges on the same backing buffer; adjacent ranges are allowed.
pub fn validateNoAlias(
    a_buf: anytype,
    a_off: usize,
    a_len: usize,
    b_buf: anytype,
    b_off: usize,
    b_len: usize,
) error{AliasedBuffer}!void {
    if (a_len == 0 or b_len == 0) return;
    const ka = bufIdentity(a_buf);
    const kb = bufIdentity(b_buf);
    if (ka == 0 or kb == 0 or ka != kb) return;
    const a_end = std.math.add(usize, a_off, a_len) catch return error.AliasedBuffer;
    const b_end = std.math.add(usize, b_off, b_len) catch return error.AliasedBuffer;
    if (a_off < b_end and b_off < a_end) return error.AliasedBuffer;
}

pub fn encodeGemvG1(
    enc: anytype,
    pipe: anytype,
    w: anytype,
    s: anytype,
    x: anytype,
    y: anytype,
    p: anytype,
    args: GemvArgs,
    tg_x: u32,
    tg_size: anytype,
) error{ AliasedBuffer, InvalidSplitK }!void {
    if (args.split_k == 0) return error.InvalidSplitK;
    const sk_eff = args.split_k;
    const w_len: usize = std.math.cast(usize, payloadBytes(args.n, args.k, args.code) catch 0) orelse std.math.maxInt(usize);
    const s_len: usize = std.math.mul(usize, args.n, 4) catch std.math.maxInt(usize);
    const x_len: usize = std.math.mul(usize, std.math.mul(usize, args.rows, args.k) catch std.math.maxInt(usize), 4) catch std.math.maxInt(usize);
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    const y_len: usize = std.math.mul(usize, std.math.mul(usize, args.rows, args.n) catch std.math.maxInt(usize), elem_b) catch std.math.maxInt(usize);
    const p_len: usize = std.math.mul(usize, sk_eff, std.math.mul(usize, std.math.mul(usize, args.rows, args.n) catch std.math.maxInt(usize), 4) catch std.math.maxInt(usize)) catch std.math.maxInt(usize);
    if (sk_eff == 1) {
        try validateNoAlias(y.buf, y.off, y_len, w.buf, w.off, w_len);
        try validateNoAlias(y.buf, y.off, y_len, s.buf, s.off, s_len);
        try validateNoAlias(y.buf, y.off, y_len, x.buf, x.off, x_len);
    } else {
        try validateNoAlias(p.buf, p.off, p_len, w.buf, w.off, w_len);
        try validateNoAlias(p.buf, p.off, p_len, s.buf, s.off, s_len);
        try validateNoAlias(p.buf, p.off, p_len, x.buf, x.off, x_len);
    }
    enc.setPipeline(pipe);
    enc.setBuffer(w.buf, w.off, 0);
    enc.setBuffer(s.buf, s.off, 1);
    enc.setBuffer(x.buf, x.off, 2);
    enc.setBuffer(y.buf, y.off, 3);
    enc.setBuffer(p.buf, p.off, 4);
    enc.setValue(args, 5);
    enc.dispatchGroups(.{ .width = tg_x, .height = sk_eff, .depth = 1 }, tg_size);
}

pub fn encodeRot128In(
    enc: anytype,
    pipe: anytype,
    x: anytype,
    sign_in: anytype,
    out: anytype,
    rows: u32,
    k: u32,
    has_sign_in: u32,
    tg_size: anytype,
) error{AliasedBuffer}!void {
    const x_len: usize = std.math.mul(usize, std.math.mul(usize, rows, k) catch std.math.maxInt(usize), 4) catch std.math.maxInt(usize);
    const si_len: usize = if (has_sign_in != 0) std.math.cast(usize, signBytes(k) catch 0) orelse std.math.maxInt(usize) else 0;
    try validateNoAlias(out.buf, out.off, x_len, x.buf, x.off, x_len);
    try validateNoAlias(out.buf, out.off, x_len, sign_in.buf, sign_in.off, si_len);
    enc.setPipeline(pipe);
    enc.setBuffer(x.buf, x.off, 0);
    enc.setBuffer(sign_in.buf, sign_in.off, 1);
    enc.setBuffer(out.buf, out.off, 2);
    enc.setValue([4]u32{ rows, k, has_sign_in, 0 }, 3);
    enc.dispatchGroups(.{ .width = (k / 128 + 3) / 4, .height = rows, .depth = 1 }, tg_size);
}

/// Loads one Metal library with explicit options; callers pass `kernel_sources.core_fitq2_gemv`.
pub fn loadLibrary(comptime Library: type, device: anytype, source: []const u8, options: anytype) @TypeOf(Library.fromSource(device, source, options)) {
    return Library.fromSource(device, source, options);
}

pub fn encodeReduce(
    enc: anytype,
    reduce_pipe: anytype,
    rot_pipe: anytype,
    p: anytype,
    out_signs: anytype,
    y: anytype,
    args: GemvArgs,
    tg_size: anytype,
) error{ AliasedBuffer, InvalidSplitK }!void {
    if (args.split_k == 0) return error.InvalidSplitK;
    const sk_eff = args.split_k;
    const p_len: usize = std.math.mul(usize, sk_eff, std.math.mul(usize, std.math.mul(usize, args.rows, args.n) catch std.math.maxInt(usize), 4) catch std.math.maxInt(usize)) catch std.math.maxInt(usize);
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    const y_len: usize = std.math.mul(usize, std.math.mul(usize, args.rows, args.n) catch std.math.maxInt(usize), elem_b) catch std.math.maxInt(usize);
    try validateNoAlias(y.buf, y.off, y_len, p.buf, p.off, p_len);
    if (args.rot_out == 128) {
        const so_len: usize = if (args.has_out_signs != 0) std.math.cast(usize, signBytes(args.n) catch 0) orelse std.math.maxInt(usize) else 0;
        try validateNoAlias(y.buf, y.off, y_len, out_signs.buf, out_signs.off, so_len);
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
