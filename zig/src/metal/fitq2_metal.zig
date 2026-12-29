//! Model-agnostic FITQ 2.0 Metal 3.2 lossless FP32 decode GEMV planner, ABI, and dispatch encoders.
const std = @import("std");

pub const alignment: u64 = 256;
pub const plain8_code_id: u32 = 15;
pub const tile_dim: u32 = 16;

pub const EncodeError = error{
    AliasedBuffer,
    InvalidSplitK,
    BadShape,
    BadRows,
    BadCode,
    UnknownKernel,
    MisalignedBuffer,
    Overflow,
};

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
    .{ .symbol = "tf_fitq2_gemv_reduce_sk_rot128", .tg_bytes = 512, .buffers = 4 },
    .{ .symbol = "tf_fitq2_rot128_in", .buffers = 4 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_1_sg1", .threads = 32, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_1_sg2", .threads = 64, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq2_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_1_sk1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_1_sg1", .threads = 32, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_1_sg1", .threads = 32, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_1_sg2", .threads = 64, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq3p5_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_1_sk1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_1_sg1", .threads = 32, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq4_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_1_sg1", .threads = 32, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_1_sg2", .threads = 64, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq5_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_1_sg1", .threads = 32, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_1_sg2", .threads = 64, .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_fq6_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_gen_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_bw_gen_4", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_1", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_2", .buffers = 6 },
    .{ .symbol = "tf_fitq2_gemv_plain8_4", .buffers = 6 },
};

pub fn payloadBytes(n: u32, k: u32, code: u32) !u64 {
    if (n == 0 or k == 0 or (n % tile_dim) != 0 or (k % tile_dim) != 0) return error.BadShape;
    if (code == plain8_code_id) return std.math.mul(u64, n, k) catch error.Overflow;
    if (code >= specs.len) return error.BadCode;
    const nt = @as(u64, n / tile_dim);
    const kt = @as(u64, k / tile_dim);
    const tiles = std.math.mul(u64, nt, kt) catch return error.Overflow;
    return std.math.mul(u64, tiles, @as(u64, specs[code].W) * 4) catch error.Overflow;
}

pub fn signBytes(n: u64) !u64 {
    const rounded = std.math.add(u64, n, 31) catch return error.Overflow;
    return (rounded / 32) * 4;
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

/// Monotonic row-independent K-split so `M = 1, 2, 4` match byte-for-byte per row.
pub fn chooseSplitK(n: u32, k: u32, code: u32) u32 {
    const k_tiles = @max(1, k / tile_dim);
    if (code == plain8_code_id) return @min(k_tiles, 1);
    const raw: u32 = if (n >= 65536) 4 else if (n >= 15360) 12 else if (n >= 7168) 8 else if (n >= 5120) 12 else if (n >= 2048) 24 else 32;
    return @min(k_tiles, raw);
}

/// Row-independent K-split delegate preserving byte-identical outputs across `rows`.
pub fn chooseSplitKForRows(n: u32, k: u32, rows: u32, code: u32) u32 {
    _ = rows;
    return chooseSplitK(n, k, code);
}

pub fn entryBySymbol(sym: []const u8) EncodeError!Entry {
    for (entries) |entry| if (std.mem.eql(u8, entry.symbol, sym)) return entry;
    return error.UnknownKernel;
}

fn validateGemvArgs(args: GemvArgs) EncodeError!void {
    if (args.rows == 0 or args.rows > 4) return error.BadRows;
    if (args.split_k == 0) return error.InvalidSplitK;
    if (args.n == 0 or args.k == 0 or (args.n % tile_dim) != 0 or (args.k % tile_dim) != 0) return error.BadShape;
    if (args.code != plain8_code_id and args.code >= specs.len) return error.BadCode;
}

fn symbolMatchesArgs(sym: []const u8, args: GemvArgs) bool {
    if (args.code == plain8_code_id) {
        const want = if (args.rows == 1) "tf_fitq2_gemv_plain8_1" else if (args.rows == 2) "tf_fitq2_gemv_plain8_2" else "tf_fitq2_gemv_plain8_4";
        return std.mem.eql(u8, sym, want);
    }
    const prefix = "tf_fitq2_gemv_bw_";
    if (!std.mem.startsWith(u8, sym, prefix)) return false;
    const rest = sym[prefix.len..];
    const name: []const u8 = switch (args.code) {
        6 => "fq2",
        8 => "fq3",
        9 => "fq3p5",
        10 => "fq4",
        12 => "fq5",
        14 => "fq6",
        else => return std.mem.eql(u8, rest, if (args.rows == 1) "gen_1" else "gen_4"),
    };
    if (!std.mem.startsWith(u8, rest, name) or rest.len <= name.len or rest[name.len] != '_') return false;
    const suf = rest[name.len + 1 ..];
    if (args.rows == 2) return std.mem.eql(u8, suf, "2");
    if (args.rows >= 3) return std.mem.eql(u8, suf, "4");
    if (args.code == 8 or args.code == 10) {
        if (std.mem.eql(u8, suf, "1_sk1")) return args.split_k == 1;
        return std.mem.eql(u8, suf, "1") or std.mem.eql(u8, suf, "1_sg1");
    }
    return std.mem.eql(u8, suf, "1_sg1") or std.mem.eql(u8, suf, "1_sg2") or std.mem.eql(u8, suf, "1");
}

pub fn gemvKernel(args: GemvArgs) EncodeError![]const u8 {
    try validateGemvArgs(args);
    if (args.code == plain8_code_id) {
        return if (args.rows == 1) "tf_fitq2_gemv_plain8_1" else if (args.rows == 2) "tf_fitq2_gemv_plain8_2" else "tf_fitq2_gemv_plain8_4";
    }
    if (args.code == 8) {
        if (args.rows == 1) return if (args.split_k == 1) "tf_fitq2_gemv_bw_fq3_1_sk1" else "tf_fitq2_gemv_bw_fq3_1";
        return if (args.rows == 2) "tf_fitq2_gemv_bw_fq3_2" else "tf_fitq2_gemv_bw_fq3_4";
    }
    if (args.code == 10) {
        if (args.rows == 1) {
            if (args.n >= 15360) return if (args.split_k == 1) "tf_fitq2_gemv_bw_fq4_1_sk1" else "tf_fitq2_gemv_bw_fq4_1";
            return "tf_fitq2_gemv_bw_fq4_1_sg1";
        }
        return if (args.rows == 2) "tf_fitq2_gemv_bw_fq4_2" else "tf_fitq2_gemv_bw_fq4_4";
    }
    const sg_pick: u8 = if (args.n >= 65536) 2 else if (args.n >= 1024 and args.n < 2048) 4 else if (args.n < 1024) 2 else if (args.k >= 16384 or args.k <= 2560 or (args.n <= 5632 and args.code != 12)) 2 else 1;
    return switch (args.code) {
        6 => if (args.rows == 1) (if (sg_pick == 1) "tf_fitq2_gemv_bw_fq2_1_sg1" else if (sg_pick == 2) "tf_fitq2_gemv_bw_fq2_1_sg2" else "tf_fitq2_gemv_bw_fq2_1") else if (args.rows == 2) "tf_fitq2_gemv_bw_fq2_2" else "tf_fitq2_gemv_bw_fq2_4",
        9 => if (args.rows == 1) (if (sg_pick == 1) "tf_fitq2_gemv_bw_fq3p5_1_sg1" else if (sg_pick == 2) "tf_fitq2_gemv_bw_fq3p5_1_sg2" else "tf_fitq2_gemv_bw_fq3p5_1") else if (args.rows == 2) "tf_fitq2_gemv_bw_fq3p5_2" else "tf_fitq2_gemv_bw_fq3p5_4",
        12 => if (args.rows == 1) (if (sg_pick == 1) "tf_fitq2_gemv_bw_fq5_1_sg1" else if (sg_pick == 2) "tf_fitq2_gemv_bw_fq5_1_sg2" else "tf_fitq2_gemv_bw_fq5_1") else if (args.rows == 2) "tf_fitq2_gemv_bw_fq5_2" else "tf_fitq2_gemv_bw_fq5_4",
        14 => if (args.rows == 1) (if (sg_pick == 1) "tf_fitq2_gemv_bw_fq6_1_sg1" else if (sg_pick == 2) "tf_fitq2_gemv_bw_fq6_1_sg2" else "tf_fitq2_gemv_bw_fq6_1") else if (args.rows == 2) "tf_fitq2_gemv_bw_fq6_2" else "tf_fitq2_gemv_bw_fq6_4",
        else => if (args.rows == 1) "tf_fitq2_gemv_bw_gen_1" else "tf_fitq2_gemv_bw_gen_4",
    };
}

pub fn gemvGridX(args: GemvArgs, sym: []const u8) EncodeError!u32 {
    try validateGemvArgs(args);
    const entry = try entryBySymbol(sym);
    if (!symbolMatchesArgs(sym, args)) return error.UnknownKernel;
    if (args.code == plain8_code_id) return (args.n + 3) / 4;
    const is_4rpl = (args.rows > 1 and (args.code == 6 or args.code == 8)) or (args.rows >= 3 and args.code == 10);
    const nt_tg: u32 = if (is_4rpl) 32 else (entry.threads / 32) * 2;
    return (args.n / tile_dim + nt_tg - 1) / nt_tg;
}

fn mulLen(a: usize, b: usize) EncodeError!usize {
    return std.math.mul(usize, a, b) catch error.Overflow;
}

fn refLen(ref: anytype, fallback: usize) usize {
    return if (@hasField(@TypeOf(ref), "len")) @intCast(ref.len) else fallback;
}

fn checkAlign(off: usize, align_bytes: usize) EncodeError!void {
    if ((off & (align_bytes - 1)) != 0) return error.MisalignedBuffer;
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
    sym: []const u8,
    w: anytype,
    s: anytype,
    x: anytype,
    y: anytype,
    p: anytype,
    args: GemvArgs,
) EncodeError!void {
    const entry = try entryBySymbol(sym);
    const tg_x = try gemvGridX(args, sym);
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    if (args.code != plain8_code_id) try checkAlign(w.off, 4);
    try checkAlign(s.off, 4);
    try checkAlign(x.off, 4);
    if (args.split_k == 1) try checkAlign(y.off, elem_b) else try checkAlign(p.off, 4);
    const w_fb = std.math.cast(usize, payloadBytes(args.n, args.k, args.code) catch return error.BadCode) orelse return error.Overflow;
    const w_len = refLen(w, w_fb);
    const s_len = refLen(s, try mulLen(args.n, 4));
    const x_len = refLen(x, try mulLen(try mulLen(args.rows, args.k), 4));
    const y_len = try mulLen(try mulLen(args.rows, args.n), elem_b);
    const p_len = try mulLen(args.split_k, try mulLen(try mulLen(args.rows, args.n), 4));
    if (args.split_k == 1) {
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
    enc.dispatchGroups(.{ .width = tg_x, .height = args.split_k, .depth = 1 }, .{ .width = entry.threads, .height = 1, .depth = 1 });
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
) EncodeError!void {
    if (rows == 0 or k == 0 or (k % 128) != 0) return error.BadShape;
    try checkAlign(x.off, 4);
    if (has_sign_in != 0) try checkAlign(sign_in.off, 4);
    try checkAlign(out.off, 4);
    const x_len = try mulLen(try mulLen(rows, k), 4);
    const si_fb: usize = if (has_sign_in != 0) (std.math.cast(usize, signBytes(k) catch return error.BadShape) orelse return error.Overflow) else 0;
    try validateNoAlias(out.buf, out.off, x_len, x.buf, x.off, refLen(x, x_len));
    try validateNoAlias(out.buf, out.off, x_len, sign_in.buf, sign_in.off, refLen(sign_in, si_fb));
    enc.setPipeline(pipe);
    enc.setBuffer(x.buf, x.off, 0);
    enc.setBuffer(sign_in.buf, sign_in.off, 1);
    enc.setBuffer(out.buf, out.off, 2);
    enc.setValue([4]u32{ rows, k, has_sign_in, 0 }, 3);
    enc.dispatchGroups(.{ .width = (k / 128 + 3) / 4, .height = rows, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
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
) EncodeError!void {
    try validateGemvArgs(args);
    if (args.rot_out != 1 and args.rot_out != 128) return error.BadShape;
    if (args.rot_out == 128 and (args.n % 128) != 0) return error.BadShape;
    const elem_b: usize = if (args.out_f32 != 0) 4 else 2;
    try checkAlign(p.off, 4);
    try checkAlign(y.off, elem_b);
    const p_len = try mulLen(args.split_k, try mulLen(try mulLen(args.rows, args.n), 4));
    const y_len = try mulLen(try mulLen(args.rows, args.n), elem_b);
    try validateNoAlias(y.buf, y.off, y_len, p.buf, p.off, refLen(p, p_len));
    if (args.rot_out == 128) {
        if (args.has_out_signs != 0) try checkAlign(out_signs.off, 4);
        const so_fb: usize = if (args.has_out_signs != 0) (std.math.cast(usize, signBytes(args.n) catch return error.BadShape) orelse return error.Overflow) else 0;
        try validateNoAlias(y.buf, y.off, y_len, out_signs.buf, out_signs.off, refLen(out_signs, so_fb));
        const blocks = try mulLen(args.rows, args.n / 128);
        const gx: u32 = std.math.cast(u32, blocks) orelse return error.Overflow;
        enc.setPipeline(rot_pipe);
        enc.setBuffer(p.buf, p.off, 0);
        enc.setBuffer(out_signs.buf, out_signs.off, 1);
        enc.setBuffer(y.buf, y.off, 2);
        enc.setValue(args, 3);
        enc.dispatchGroups(.{ .width = gx, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    } else {
        const total = try mulLen(args.rows, args.n);
        const gx: u32 = std.math.cast(u32, (total + 127) / 128) orelse return error.Overflow;
        enc.setPipeline(reduce_pipe);
        enc.setBuffer(p.buf, p.off, 0);
        enc.setBuffer(y.buf, y.off, 1);
        enc.setValue(args, 2);
        enc.dispatchGroups(.{ .width = gx, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}
