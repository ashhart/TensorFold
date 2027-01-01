//! Unified exact-rounded FITQ 2.0 Metal 3.2 decode + Metal 4.0 INT8 NAX prefill ABI and encoders.
const std = @import("std");
/// Tile word counts (W) matching fitq2_codes.zig / TF_FQ2_SPECS[0..14], verified in unit tests.
pub const code_w_words = [15]u32{ 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48 };

pub const Error = error{
    InvalidShape,
    InvalidCode,
    InvalidSplitK,
    MisalignedBuffer,
    AliasedBuffer,
    BufferTooSmall,
    InvalidSlices,
    InvalidTopK,
    UnsupportedCode,
};

pub const max_decode_rows: u32 = 4;
pub const plain8_code: u32 = 15;
pub const fq3p5_code: u32 = 9;
pub const fq5_code: u32 = 12;
pub const fq6_code: u32 = 14;
pub const nax_bk: u32 = 128;

/// Byte-size multiplication that reports InvalidShape instead of panicking on overflow.
fn checkedMul(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch Error.InvalidShape;
}

/// Exact ABI matching `struct TfFq2ExactArgs` in `fitq2_exact_nax.metal`.
pub const ExactArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    code: u32,
    slices: u32,
    split_k: u32,
    top_k: u32,
    flags: u32,
};

/// Exact ABI matching `struct TfFq2ExactRowMeta` in `fitq2_exact_nax.metal`.
pub const RowMeta = extern struct {
    e_cut: i32,
    s4_flag: u32,
    sum_x: i64,
    fb: u32,
    pad: u32,
};

/// Exact ABI matching `struct TfFq2MoeExactArgs` in `fitq2_exact_nax_moe.metal`.
pub const MoeExactArgs = extern struct {
    m: u32,
    n: u32,
    k: u32,
    top_k: u32,
    num_experts: u32,
    slices: u32,
    split_k: u32,
    flags: u32,
};

comptime {
    std.debug.assert(@sizeOf(ExactArgs) == 32);
    std.debug.assert(@offsetOf(ExactArgs, "flags") == 28);
    std.debug.assert(@sizeOf(RowMeta) == 24);
    std.debug.assert(@offsetOf(RowMeta, "sum_x") == 8);
    std.debug.assert(@offsetOf(RowMeta, "fb") == 16);
    std.debug.assert(@sizeOf(MoeExactArgs) == 32);
    std.debug.assert(@offsetOf(MoeExactArgs, "flags") == 28);
}

pub const dense_symbols = [_][]const u8{
    "tf_fq2_exact_encode_rows",
    "tf_fq2_exact_dec_fq5",
    "tf_fq2_exact_dec_fq6",
    "tf_fq2_exact_dec_gen",
    "tf_fq2_exact_reduce_sk",
    "tf_fq2_exact_kulisch_fb",
};

pub const dense_nax_symbols = [_][]const u8{
    "tf_fq2_nax_fq5_s3_8sg",
    "tf_fq2_nax_fq5_s4_8sg",
    "tf_fq2_nax_fq6_s3_8sg",
    "tf_fq2_nax_fq6_s4_8sg",
    "tf_fq2_nax_gen_s3_4sg",
    "tf_fq2_nax_gen_s4_4sg",
};

pub const moe_symbols = [_][]const u8{
    "tf_fq2_exact_moe_dec_fq3p5",
    "tf_fq2_exact_moe_reduce_sk",
    "tf_fq2_exact_moe_kulisch_fb",
};

pub const moe_nax_symbols = [_][]const u8{
    "tf_fq2_nax_moe_32x64_s3",
    "tf_fq2_nax_moe_32x64_s4",
    "tf_fq2_nax_moe_64x64_s3",
    "tf_fq2_nax_moe_64x64_s4",
};

pub const BufRange = struct {
    ptr: usize,
    len: usize,

    pub fn init(id: anytype, len: usize) BufRange {
        const T = @TypeOf(id);
        const addr: usize = switch (@typeInfo(T)) {
            .pointer => @intFromPtr(id),
            .int, .comptime_int => @intCast(id),
            else => @compileError("BufRange.init expects pointer or integer handle"),
        };
        return .{ .ptr = addr, .len = len };
    }
};

/// Rejects any overlapping pair of non-empty buffers.
pub fn validateNoAlias(ranges: []const BufRange) Error!void {
    for (ranges, 0..) |a, i| {
        if (a.len == 0) continue;
        const a_end = std.math.add(usize, a.ptr, a.len) catch return Error.BufferTooSmall;
        for (ranges[i + 1 ..]) |b| {
            if (b.len == 0) continue;
            const b_end = std.math.add(usize, b.ptr, b.len) catch return Error.BufferTooSmall;
            if (a.ptr < b_end and b.ptr < a_end) return Error.AliasedBuffer;
        }
    }
}

pub fn weightBytes(n: u32, k: u32, code: u32) Error!usize {
    if (n == 0 or k == 0 or (n & 15) != 0 or (k & 15) != 0) return Error.InvalidShape;
    if (code == plain8_code) {
        return std.math.mul(usize, n, k) catch Error.InvalidShape;
    }
    if (code >= plain8_code) return Error.InvalidCode;
    const words: usize = code_w_words[code];
    const tiles = std.math.mul(usize, n >> 4, k >> 4) catch return Error.InvalidShape;
    const bw = std.math.mul(usize, words, 4) catch return Error.InvalidShape;
    return std.math.mul(usize, tiles, bw) catch Error.InvalidShape;
}

pub fn moeExpertBytes(n: u32, k: u32) Error!usize {
    return weightBytes(n, k, fq3p5_code);
}

pub fn validateDenseArgs(a: ExactArgs, has_nax: bool) Error!void {
    if (a.m == 0 or a.n == 0 or a.k == 0) return Error.InvalidShape;
    if ((a.n & 15) != 0 or (a.k & 15) != 0) return Error.InvalidShape;
    if (has_nax and ((a.k & (nax_bk - 1)) != 0)) return Error.InvalidShape;
    if (a.code > plain8_code) return Error.InvalidCode;
    if (a.slices != 3 and a.slices != 4) return Error.InvalidSlices;
    if (a.split_k == 0 or a.split_k > 64) return Error.InvalidSplitK;
}

pub fn validateMoeArgs(a: MoeExactArgs, has_nax: bool) Error!void {
    if (a.m == 0 or a.n == 0 or a.k == 0) return Error.InvalidShape;
    if ((a.n & 15) != 0 or (a.k & 15) != 0) return Error.InvalidShape;
    if (has_nax and ((a.k & (nax_bk - 1)) != 0)) return Error.InvalidShape;
    if (a.top_k == 0 or a.num_experts == 0 or a.top_k > a.num_experts) return Error.InvalidTopK;
    if (a.slices != 3 and a.slices != 4) return Error.InvalidSlices;
    if (a.split_k == 0 or a.split_k > 64) return Error.InvalidSplitK;
}

pub fn pickDenseDecodeKernel(code: u32) []const u8 {
    return switch (code) {
        fq5_code => "tf_fq2_exact_dec_fq5",
        fq6_code => "tf_fq2_exact_dec_fq6",
        else => "tf_fq2_exact_dec_gen",
    };
}

pub fn pickDenseNaxKernel(code: u32, slices: u32) []const u8 {
    const s4 = slices >= 4;
    return switch (code) {
        fq5_code => if (s4) "tf_fq2_nax_fq5_s4_8sg" else "tf_fq2_nax_fq5_s3_8sg",
        fq6_code => if (s4) "tf_fq2_nax_fq6_s4_8sg" else "tf_fq2_nax_fq6_s3_8sg",
        else => if (s4) "tf_fq2_nax_gen_s4_4sg" else "tf_fq2_nax_gen_s3_4sg",
    };
}

pub fn pickMoeNaxKernel(avg_tok_per_exp: u32, slices: u32) []const u8 {
    const s4 = slices >= 4;
    if (avg_tok_per_exp >= 32) {
        return if (s4) "tf_fq2_nax_moe_64x64_s4" else "tf_fq2_nax_moe_64x64_s3";
    }
    return if (s4) "tf_fq2_nax_moe_32x64_s4" else "tf_fq2_nax_moe_32x64_s3";
}

/// Recommended split-K count for dense decode shapes.
pub fn recommendedDenseSplitK(n: u32, k: u32) u32 {
    if (n >= 131072) return 4;
    if (n >= 28672) return 12;
    if (k >= 16384 or n <= 8192) return 64;
    return 32;
}

pub fn recommendedMoeSplitK(n: u32, k: u32) u32 {
    if (n >= 6144 and k <= 2048) return 8;
    if (k >= 6144) return 12;
    return 12;
}

/// Exact identifier-boundary Metal shader symbol lookup (rejects prefix/suffix/comment fakes).
pub fn hasKernelSymbol(src: []const u8, sym: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, sym)) |at| {
        const prev_ok = at == 0 or !isIdentChar(src[at - 1]);
        const end = at + sym.len;
        const next_ok = end == src.len or !isIdentChar(src[end]);
        if (prev_ok and next_ok and !inLineComment(src, at)) return true;
        pos = at + 1;
    }
    return false;
}

fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn inLineComment(src: []const u8, at: usize) bool {
    const nl = if (std.mem.lastIndexOfScalar(u8, src[0..at], '\n')) |i| i + 1 else 0;
    return std.mem.indexOf(u8, src[nl..at], "//") != null;
}

pub fn encodeRows(
    enc: anytype,
    pso: anytype,
    x_buf: anytype,
    xs_buf: anytype,
    xi_buf: anytype,
    xlo_buf: anytype,
    xhi_buf: anytype,
    meta_buf: anytype,
    a: ExactArgs,
) Error!void {
    if (a.m == 0 or a.k == 0 or (a.k & 15) != 0) return Error.InvalidShape;
    if (a.slices != 3 and a.slices != 4) return Error.InvalidSlices;
    const mk = try checkedMul(a.m, a.k);
    const mk4 = try checkedMul(mk, 4);
    const mk_slices = try checkedMul(mk, a.slices);
    const mk2 = try checkedMul(mk, 2);
    const meta_bytes = try checkedMul(a.m, @sizeOf(RowMeta));
    try validateNoAlias(&.{
        BufRange.init(x_buf, mk4),
        BufRange.init(xs_buf, mk_slices),
        BufRange.init(xi_buf, mk4),
        BufRange.init(xlo_buf, mk2),
        BufRange.init(xhi_buf, mk2),
        BufRange.init(meta_buf, meta_bytes),
    });
    enc.setPipeline(pso);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(xs_buf, 0, 1);
    enc.setBuffer(xi_buf, 0, 2);
    enc.setBuffer(xlo_buf, 0, 3);
    enc.setBuffer(xhi_buf, 0, 4);
    enc.setBuffer(meta_buf, 0, 5);
    enc.setBytes(std.mem.asBytes(&a), 6);
    const tgs: usize = (@as(usize, a.m) + 3) / 4;
    enc.dispatchThreadgroups(.{ .width = tgs, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
}

pub fn encodeDenseDecode(
    enc: anytype,
    dec_pso: anytype,
    red_pso: anytype,
    w_buf: anytype,
    s_buf: anytype,
    xi_buf: anytype,
    xlo_buf: anytype,
    xhi_buf: anytype,
    meta_buf: anytype,
    y_buf: anytype,
    p_buf: anytype,
    a: ExactArgs,
) Error!void {
    try validateDenseArgs(a, false);
    _ = std.math.mul(u32, a.m, a.n) catch return Error.InvalidShape;
    if (a.m > max_decode_rows) return Error.InvalidShape;
    const wb = try weightBytes(a.n, a.k, a.code);
    const mk = try checkedMul(a.m, a.k);
    const mn = try checkedMul(a.m, a.n);
    const mk4 = try checkedMul(mk, 4);
    const mk2 = try checkedMul(mk, 2);
    const n4 = try checkedMul(a.n, 4);
    const meta_bytes = try checkedMul(a.m, @sizeOf(RowMeta));
    const mn4 = try checkedMul(mn, 4);
    const p_bytes = if (a.split_k > 1) try checkedMul(try checkedMul(mn, a.split_k), 8) else 0;
    try validateNoAlias(&.{
        BufRange.init(w_buf, wb),
        BufRange.init(s_buf, n4),
        BufRange.init(xi_buf, mk4),
        BufRange.init(xlo_buf, mk2),
        BufRange.init(xhi_buf, mk2),
        BufRange.init(meta_buf, meta_bytes),
        BufRange.init(y_buf, mn4),
        BufRange.init(p_buf, p_bytes),
    });
    enc.setPipeline(dec_pso);
    enc.setBuffer(w_buf, 0, 0);
    enc.setBuffer(s_buf, 0, 1);
    enc.setBuffer(xi_buf, 0, 2);
    enc.setBuffer(xlo_buf, 0, 3);
    enc.setBuffer(xhi_buf, 0, 4);
    enc.setBuffer(meta_buf, 0, 5);
    enc.setBuffer(y_buf, 0, 6);
    enc.setBuffer(p_buf, 0, 7);
    enc.setBytes(std.mem.asBytes(&a), 8);
    const gx: usize = (@as(usize, a.n) + 31) / 32;
    enc.dispatchThreadgroups(.{ .width = gx, .height = a.split_k, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    if (a.split_k > 1) {
        enc.memoryBarrierBuffers();
        enc.setPipeline(red_pso);
        enc.setBuffer(p_buf, 0, 0);
        enc.setBuffer(s_buf, 0, 1);
        enc.setBuffer(meta_buf, 0, 2);
        enc.setBuffer(y_buf, 0, 3);
        enc.setBytes(std.mem.asBytes(&a), 4);
        enc.dispatchThreads(.{ .width = mn, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}

pub fn encodeDenseNax(
    enc: anytype,
    nax_pso: anytype,
    xs_buf: anytype,
    w_buf: anytype,
    s_buf: anytype,
    meta_buf: anytype,
    y_buf: anytype,
    a: ExactArgs,
) Error!void {
    try validateDenseArgs(a, true);
    const wb = try weightBytes(a.n, a.k, a.code);
    const mk = try checkedMul(a.m, a.k);
    const mn = try checkedMul(a.m, a.n);
    const mk_slices = try checkedMul(mk, a.slices);
    const n4 = try checkedMul(a.n, 4);
    const meta_bytes = try checkedMul(a.m, @sizeOf(RowMeta));
    const mn4 = try checkedMul(mn, 4);
    try validateNoAlias(&.{
        BufRange.init(xs_buf, mk_slices),
        BufRange.init(w_buf, wb),
        BufRange.init(s_buf, n4),
        BufRange.init(meta_buf, meta_bytes),
        BufRange.init(y_buf, mn4),
    });
    const bm: usize = if (a.code == fq5_code or a.code == fq6_code) 128 else 64;
    const nsg: usize = if (bm == 128) 8 else 4;
    enc.setPipeline(nax_pso);
    enc.setBuffer(xs_buf, 0, 0);
    enc.setBuffer(w_buf, 0, 1);
    enc.setBuffer(s_buf, 0, 2);
    enc.setBuffer(meta_buf, 0, 3);
    enc.setBuffer(y_buf, 0, 4);
    enc.setBytes(std.mem.asBytes(&a), 5);
    enc.dispatchThreadgroups(
        .{ .width = (@as(usize, a.n) + 63) / 64, .height = (@as(usize, a.m) + bm - 1) / bm, .depth = 1 },
        .{ .width = nsg * 32, .height = 1, .depth = 1 },
    );
}

pub fn encodeDenseKulisch(
    enc: anytype,
    fb_pso: anytype,
    x_buf: anytype,
    w_buf: anytype,
    s_buf: anytype,
    meta_buf: anytype,
    y_buf: anytype,
    a: ExactArgs,
) Error!void {
    try validateDenseArgs(a, false);
    const wb = try weightBytes(a.n, a.k, a.code);
    const mk = try checkedMul(a.m, a.k);
    const mn = try checkedMul(a.m, a.n);
    const mk4 = try checkedMul(mk, 4);
    const n4 = try checkedMul(a.n, 4);
    const meta_bytes = try checkedMul(a.m, @sizeOf(RowMeta));
    const mn4 = try checkedMul(mn, 4);
    try validateNoAlias(&.{
        BufRange.init(x_buf, mk4),
        BufRange.init(w_buf, wb),
        BufRange.init(s_buf, n4),
        BufRange.init(meta_buf, meta_bytes),
        BufRange.init(y_buf, mn4),
    });
    enc.setPipeline(fb_pso);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_buf, 0, 1);
    enc.setBuffer(s_buf, 0, 2);
    enc.setBuffer(meta_buf, 0, 3);
    enc.setBuffer(y_buf, 0, 4);
    enc.setBytes(std.mem.asBytes(&a), 5);
    enc.dispatchThreads(.{ .width = a.n, .height = a.m, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
}

pub fn encodeMoeDecode(
    enc: anytype,
    dec_pso: anytype,
    red_pso: anytype,
    w_buf: anytype,
    s_buf: anytype,
    tids_buf: anytype,
    xi_buf: anytype,
    xlo_buf: anytype,
    xhi_buf: anytype,
    meta_buf: anytype,
    y_buf: anytype,
    p_buf: anytype,
    a: MoeExactArgs,
) Error!void {
    try validateMoeArgs(a, false);
    _ = std.math.mul(u32, a.top_k, a.n) catch return Error.InvalidShape;
    const eb = try moeExpertBytes(a.n, a.k);
    const wb = try checkedMul(eb, a.num_experts);
    const tk: usize = a.top_k;
    const tn = try checkedMul(tk, a.n);
    const tkk = try checkedMul(tk, a.k);
    const s_bytes = try checkedMul(try checkedMul(a.num_experts, a.n), 4);
    const tk4 = try checkedMul(tk, 4);
    const tkk4 = try checkedMul(tkk, 4);
    const tkk2 = try checkedMul(tkk, 2);
    const meta_bytes = try checkedMul(tk, @sizeOf(RowMeta));
    const tn4 = try checkedMul(tn, 4);
    const p_bytes = if (a.split_k > 1) try checkedMul(try checkedMul(tn, a.split_k), 8) else 0;
    try validateNoAlias(&.{
        BufRange.init(w_buf, wb),
        BufRange.init(s_buf, s_bytes),
        BufRange.init(tids_buf, tk4),
        BufRange.init(xi_buf, tkk4),
        BufRange.init(xlo_buf, tkk2),
        BufRange.init(xhi_buf, tkk2),
        BufRange.init(meta_buf, meta_bytes),
        BufRange.init(y_buf, tn4),
        BufRange.init(p_buf, p_bytes),
    });
    enc.setPipeline(dec_pso);
    enc.setBuffer(w_buf, 0, 0);
    enc.setBuffer(s_buf, 0, 1);
    enc.setBuffer(tids_buf, 0, 2);
    enc.setBuffer(xi_buf, 0, 3);
    enc.setBuffer(xlo_buf, 0, 4);
    enc.setBuffer(xhi_buf, 0, 5);
    enc.setBuffer(meta_buf, 0, 6);
    enc.setBuffer(y_buf, 0, 7);
    enc.setBuffer(p_buf, 0, 8);
    enc.setBytes(std.mem.asBytes(&a), 9);
    enc.dispatchThreadgroups(
        .{ .width = (@as(usize, a.n) + 63) / 64, .height = a.split_k, .depth = tk },
        .{ .width = 64, .height = 1, .depth = 1 },
    );
    if (a.split_k > 1) {
        enc.memoryBarrierBuffers();
        enc.setPipeline(red_pso);
        enc.setBuffer(p_buf, 0, 0);
        enc.setBuffer(s_buf, 0, 1);
        enc.setBuffer(tids_buf, 0, 2);
        enc.setBuffer(meta_buf, 0, 3);
        enc.setBuffer(y_buf, 0, 4);
        enc.setBytes(std.mem.asBytes(&a), 5);
        enc.dispatchThreads(.{ .width = tn, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }
}
pub fn encodeMoeNax(
    enc: anytype,
    nax_pso: anytype,
    xs_buf: anytype,
    w_buf: anytype,
    s_buf: anytype,
    boff_buf: anytype,
    bcnt_buf: anytype,
    beid_buf: anytype,
    rids_buf: anytype,
    meta_buf: anytype,
    y_buf: anytype,
    num_buckets: usize,
    max_bucket_rows: u32,
    bm: u32,
    a: MoeExactArgs,
) Error!void {
    try validateMoeArgs(a, true);
    if (bm != 32 and bm != 64) return Error.InvalidShape;
    if (num_buckets == 0 or max_bucket_rows == 0) return Error.InvalidShape;
    const eb = try moeExpertBytes(a.n, a.k);
    const wb = try checkedMul(eb, a.num_experts);
    const mk = try checkedMul(a.m, a.k);
    const mn = try checkedMul(a.m, a.n);
    const mk_slices = try checkedMul(mk, a.slices);
    const s_bytes = try checkedMul(try checkedMul(a.num_experts, a.n), 4);
    const nb4 = try checkedMul(num_buckets, 4);
    const m4 = try checkedMul(a.m, 4);
    const meta_bytes = try checkedMul(a.m, @sizeOf(RowMeta));
    const mn4 = try checkedMul(mn, 4);
    try validateNoAlias(&.{
        BufRange.init(xs_buf, mk_slices),
        BufRange.init(w_buf, wb),
        BufRange.init(s_buf, s_bytes),
        BufRange.init(boff_buf, nb4),
        BufRange.init(bcnt_buf, nb4),
        BufRange.init(beid_buf, nb4),
        BufRange.init(rids_buf, m4),
        BufRange.init(meta_buf, meta_bytes),
        BufRange.init(y_buf, mn4),
    });
    enc.setPipeline(nax_pso);
    enc.setBuffer(xs_buf, 0, 0);
    enc.setBuffer(w_buf, 0, 1);
    enc.setBuffer(s_buf, 0, 2);
    enc.setBuffer(boff_buf, 0, 3);
    enc.setBuffer(bcnt_buf, 0, 4);
    enc.setBuffer(beid_buf, 0, 5);
    enc.setBuffer(rids_buf, 0, 6);
    enc.setBuffer(meta_buf, 0, 7);
    enc.setBuffer(y_buf, 0, 8);
    enc.setBytes(std.mem.asBytes(&a), 9);
    enc.dispatchThreadgroups(
        .{ .width = (@as(usize, a.n) + 63) / 64, .height = (@as(usize, max_bucket_rows) + bm - 1) / bm, .depth = num_buckets },
        .{ .width = 128, .height = 1, .depth = 1 },
    );
}

pub fn encodeMoeKulisch(
    enc: anytype,
    fb_pso: anytype,
    x_buf: anytype,
    w_buf: anytype,
    s_buf: anytype,
    tids_buf: anytype,
    meta_buf: anytype,
    y_buf: anytype,
    a: MoeExactArgs,
) Error!void {
    try validateMoeArgs(a, false);
    const eb = try moeExpertBytes(a.n, a.k);
    const wb = try checkedMul(eb, a.num_experts);
    const tk: usize = a.top_k;
    const tkk = try checkedMul(tk, a.k);
    const tn = try checkedMul(tk, a.n);
    const s_bytes = try checkedMul(try checkedMul(a.num_experts, a.n), 4);
    const tkk4 = try checkedMul(tkk, 4);
    const tk4 = try checkedMul(tk, 4);
    const meta_bytes = try checkedMul(tk, @sizeOf(RowMeta));
    const tn4 = try checkedMul(tn, 4);
    try validateNoAlias(&.{
        BufRange.init(x_buf, tkk4),
        BufRange.init(w_buf, wb),
        BufRange.init(s_buf, s_bytes),
        BufRange.init(tids_buf, tk4),
        BufRange.init(meta_buf, meta_bytes),
        BufRange.init(y_buf, tn4),
    });
    enc.setPipeline(fb_pso);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(w_buf, 0, 1);
    enc.setBuffer(s_buf, 0, 2);
    enc.setBuffer(tids_buf, 0, 3);
    enc.setBuffer(meta_buf, 0, 4);
    enc.setBuffer(y_buf, 0, 5);
    enc.setBytes(std.mem.asBytes(&a), 6);
    enc.dispatchThreads(.{ .width = a.n, .height = tk, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 });
}
