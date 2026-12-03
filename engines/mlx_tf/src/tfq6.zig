//! Zero-copy mmap + `newBufferWithBytesNoCopy` loader, validator, and normative
//! CPU reference codec/GEMM for TensorFold TFQ v6 (`TFP6`, format version 6).
//!
//! Self-contained, zero-LUT pure-ALU native signed `int8` format (`1.5..6.0 bpw`):
//!   - ZERO external codebook file (eliminates `pw_v5_tables.bin`).
//!   - All 10 half-bit rates (`rate_x2 in 3..12` = `1.5..6.0 bpw`) decode directly
//!     into exact zero-centered signed `int8` in `[-125, +125]`.
//!   - Full support for `FLAG_HAS_SU`, `FLAG_HAS_SV`, `FLAG_PER_ROWBLK_RATE`,
//!     `FLAG_A8_HADAMARD`, shared `su_off` groups, dense shards (`*.tffp6`), and
//!     MoE shards (`moe_L{ll}.tffp6`: 2-proj Ergo, 3-proj GLM/Inkling, and optional
//!     `shared.{gate,up,down}`).
//!   - Strict conformance to all 9 reader integrity checks in `FORMAT_V6.md` §6,
//!     including per-tensor `XXH64(seed=0)` and finite `binary16` verification.
const std = @import("std");
const mtl = @import("metal4.zig");

const Buffer = mtl.Buffer;
const BufferRef = mtl.BufferRef;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;

pub const page_size: usize = 16384;
pub const magic_tfp6: u32 = 0x36504654; // "TFP6"
pub const format_version: u32 = 6;

pub const trellis_l: u32 = 18;
pub const trellis_mask: u32 = 0x0003FFFF;
pub const trellis_seed: u32 = 0x9E375A5A;

pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const flag_a8_hadamard: u32 = 1 << 3;
pub const valid_hdr_flags: u32 = flag_a8_hadamard;
pub const valid_meta_flags: u32 = flag_has_su | flag_has_sv | flag_per_rowblk_rate | flag_a8_hadamard;
pub const no_vec: u32 = 0xFFFFFFFF;

/// Nothing-up-my-sleeve decorrelated IH-4 multipliers: floor(frac(sqrt(prime_i)) * 2^32) | 1
/// M0: primes 2, 3, 5, 7; M1: primes 11, 13, 17, 19.
pub const m0_consts = [4]u32{ 0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B };
pub const m1_consts = [4]u32{ 0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19 };

pub const RateSpec = struct {
    kS_c: u32,
    f_bits: u32,
    a_mul: u32,
    b_mul: u32,
    bias_byte: u32,
    w_c: u32,
    w_tot: u32,
    unit_u32: u32, // exact IEEE-754 binary32 bit pattern

    pub inline fn unitF32(self: RateSpec) f32 {
        return @bitCast(self.unit_u32);
    }

    pub inline fn biasSwar(self: RateSpec) u32 {
        return self.bias_byte *% 0x01010101;
    }
};

/// Canonical 10-rate schedule (`rate_x2 in 3..12` -> `1.5..6.0 bpw`).
pub const rate_specs = [13]RateSpec{
    .{ .kS_c = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0x00000000 },
    .{ .kS_c = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0x00000000 },
    .{ .kS_c = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0x00000000 },
    .{ .kS_c = 6, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 12, .w_tot = 12, .unit_u32 = 0x3DD1EB85 }, // 1.5 bpw: 0.1025f
    .{ .kS_c = 8, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 16, .w_tot = 16, .unit_u32 = 0x3DE56042 }, // 2.0 bpw: 0.1120f
    .{ .kS_c = 6, .f_bits = 1, .a_mul = 1, .b_mul = 6, .bias_byte = 92, .w_c = 12, .w_tot = 20, .unit_u32 = 0x3DC7AE14 }, // 2.5 bpw: 0.0975f
    .{ .kS_c = 8, .f_bits = 1, .a_mul = 1, .b_mul = 5, .bias_byte = 93, .w_c = 16, .w_tot = 24, .unit_u32 = 0x3DD91687 }, // 3.0 bpw: 0.1060f
    .{ .kS_c = 6, .f_bits = 2, .a_mul = 1, .b_mul = 3, .bias_byte = 89, .w_c = 12, .w_tot = 28, .unit_u32 = 0x3DCCCCCD }, // 3.5 bpw: 0.1000f
    .{ .kS_c = 8, .f_bits = 2, .a_mul = 2, .b_mul = 5, .bias_byte = 53, .w_c = 16, .w_tot = 32, .unit_u32 = 0x3D54FDF4 }, // 4.0 bpw: 0.0520f
    .{ .kS_c = 6, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 12, .w_tot = 36, .unit_u32 = 0x3CFDF3B6 }, // 4.5 bpw: 0.0310f
    .{ .kS_c = 8, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 16, .w_tot = 40, .unit_u32 = 0x3CFDF3B6 }, // 5.0 bpw: 0.0310f
    .{ .kS_c = 6, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 12, .w_tot = 44, .unit_u32 = 0x3D1374BC }, // 5.5 bpw: 0.0360f
    .{ .kS_c = 8, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 16, .w_tot = 48, .unit_u32 = 0x3D16BB99 }, // 6.0 bpw: 0.0368f
};

pub const Tfp6Header = extern struct {
    magic: u32,
    version: u32,
    num_tensors: u32,
    flags: u32,
    off_meta: u64,
    off_scales: u64,
    off_su_sv: u64,
    off_weights: u64,
    total_scale_halfs: u64,
    total_weight_words: u64,
};

pub const Tfp6TensorMeta = extern struct {
    name: [56]u8,
    R: u32,
    C: u32,
    orig_R: u32,
    orig_C: u32,
    rate_x2: u32,
    flags: u32,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    snr_db: f32,
    word_off: u64,
    word_count: u64,
    weight_xxh64: u64,
    block_meta_off: u64,

    pub fn nameSlice(self: *const Tfp6TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn effR(self: *const Tfp6TensorMeta) u32 {
        return if (self.orig_R != 0) self.orig_R else self.R;
    }

    pub fn effC(self: *const Tfp6TensorMeta) u32 {
        return if (self.orig_C != 0) self.orig_C else self.C;
    }

    pub fn hasSu(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_has_su) != 0 and self.su_off != no_vec;
    }

    pub fn hasSv(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_has_sv) != 0 and self.sv_off != no_vec;
    }

    pub fn isPerRowblkRate(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }

    pub fn isA8(self: *const Tfp6TensorMeta) bool {
        return (self.flags & flag_a8_hadamard) != 0;
    }
};

/// GPU-side per-expert TFQ6 descriptor matching `struct Tfq6ExpertDesc` in `kernels/tfq6.metal`.
pub const ExpertDesc = extern struct {
    word_off: u64 = 0,
    sc_off: u32 = 0,
    su_off: u32 = no_vec,
    sv_off: u32 = no_vec,
    rate_x2: u32 = 6,
    flags: u32 = 0,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

/// GPU-side dense kernel parameter block matching `struct Tfq6Params` in `kernels/tfq6.metal`.
pub const DenseParams = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    ldx: u32,
    ldo: u32,
    rate_x2: u32,
    has_su: u32,
    has_sv: u32,
    is_mixed: u32,
    add_res: u32,
    n_experts: u32 = 1,
    row_off: u32 = 0,
    k_off: u32 = 0,
    pad0: u32 = 0,
};

/// GPU-side fused RMSNorm + su + FWHT-128 + A8 quant parameter block matching `struct Tfq6RmsNormParams`.
pub const RmsNormParams = extern struct {
    rows: u32,
    k: u32,
    orig_k: u32,
    ldx: u32,
    has_su: u32,
    has_res: u32,
    write_normed: u32,
    round_norm_bf16: u32,
    k_off: u32 = 0,
    eps: f32 = 1e-6,
};

/// Max tokens per expert work-tile in `tfq6_moe_{bucket_tokens,gu_swiglu_batched,down_batched,up_relu2_batched}`.
pub const moe_tile_bm: u32 = 16;

/// GPU-side parameter block matching `struct Tfq6MoeBucketParams` in `kernels/tfq6.metal`.
pub const MoeBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    tile_bm: u32 = moe_tile_bm,
};

/// GPU-side flat work-tile descriptor matching `struct Tfq6MoeTile` in `kernels/tfq6.metal`.
pub const MoeTile = extern struct {
    expert: u32 = 0,
    off: u32 = 0,
    nb: u32 = 0,
    pad0: u32 = 0,
};

/// GPU-side MoE kernel parameter block matching `struct Tfq6MoeParams` in `kernels/tfq6.metal`.
pub const MoeParams = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32,
    eps: f32,
};

pub inline fn moeMaxTiles(rows: u32, top_k: u32, n_experts: u32) u32 {
    const total: u32 = rows * top_k;
    return (total + moe_tile_bm - 1) / moe_tile_bm + n_experts;
}

pub inline fn moeMaxTilesUsize(rows: usize, top_k: usize, n_experts: usize) usize {
    const total: usize = rows * top_k;
    return (total + moe_tile_bm - 1) / moe_tile_bm + n_experts;
}

comptime {
    if (@sizeOf(Tfp6Header) != 64) @compileError("Tfp6Header must be 64 bytes");
    if (@sizeOf(Tfp6TensorMeta) != 128) @compileError("Tfp6TensorMeta must be 128 bytes");
    if (@sizeOf(ExpertDesc) != 40) @compileError("ExpertDesc must be 40 bytes");
    if (@sizeOf(DenseParams) != 64) @compileError("DenseParams must be 64 bytes");
    if (@sizeOf(RmsNormParams) != 40) @compileError("RmsNormParams must be 40 bytes");
    if (@sizeOf(MoeBucketParams) != 16) @compileError("MoeBucketParams must be 16 bytes");
    if (@sizeOf(MoeTile) != 16) @compileError("MoeTile must be 16 bytes");
    if (@sizeOf(MoeParams) != 32) @compileError("MoeParams must be 32 bytes");
}

// ============================================================================
// Zero-dependency exact XXH64 (seed = 0) matching FORMAT_V6.md §7
// ============================================================================
const prime64_1: u64 = 0x9E3779B185EBCA87;
const prime64_2: u64 = 0xC2B2AE3D27D4EB4F;
const prime64_3: u64 = 0x165667B19E3779F9;
const prime64_4: u64 = 0x85EBCA77C2B2AE63;
const prime64_5: u64 = 0x27D4EB2F165667C5;

inline fn round64(acc: u64, input: u64) u64 {
    var a = acc +% (input *% prime64_2);
    a = std.math.rotl(u64, a, 31);
    return a *% prime64_1;
}

inline fn mergeRound64(acc: u64, val: u64) u64 {
    const v = round64(0, val);
    return ((acc ^ v) *% prime64_1) +% prime64_4;
}

inline fn avalanche64(h_in: u64) u64 {
    var h = h_in;
    h ^= h >> 33;
    h *%= prime64_2;
    h ^= h >> 29;
    h *%= prime64_3;
    h ^= h >> 32;
    return h;
}

pub fn xxh64(data: []const u8, seed: u64) u64 {
    const len = data.len;
    var p: usize = 0;
    var h64: u64 = undefined;

    if (len >= 32) {
        var v1: u64 = seed +% prime64_1 +% prime64_2;
        var v2: u64 = seed +% prime64_2;
        var v3: u64 = seed;
        var v4: u64 = seed -% prime64_1;
        while (p + 32 <= len) : (p += 32) {
            v1 = round64(v1, std.mem.readInt(u64, data[p + 0 ..][0..8], .little));
            v2 = round64(v2, std.mem.readInt(u64, data[p + 8 ..][0..8], .little));
            v3 = round64(v3, std.mem.readInt(u64, data[p + 16 ..][0..8], .little));
            v4 = round64(v4, std.mem.readInt(u64, data[p + 24 ..][0..8], .little));
        }
        h64 = std.math.rotl(u64, v1, 1) +%
            std.math.rotl(u64, v2, 7) +%
            std.math.rotl(u64, v3, 12) +%
            std.math.rotl(u64, v4, 18);
        h64 = mergeRound64(h64, v1);
        h64 = mergeRound64(h64, v2);
        h64 = mergeRound64(h64, v3);
        h64 = mergeRound64(h64, v4);
    } else {
        h64 = seed +% prime64_5;
    }

    h64 +%= @as(u64, @intCast(len));

    while (p + 8 <= len) : (p += 8) {
        const k1 = round64(0, std.mem.readInt(u64, data[p..][0..8], .little));
        h64 ^= k1;
        h64 = (std.math.rotl(u64, h64, 27) *% prime64_1) +% prime64_4;
    }
    if (p + 4 <= len) {
        const w32: u64 = std.mem.readInt(u32, data[p..][0..4], .little);
        h64 ^= w32 *% prime64_1;
        h64 = (std.math.rotl(u64, h64, 23) *% prime64_2) +% prime64_3;
        p += 4;
    }
    while (p < len) : (p += 1) {
        h64 ^= @as(u64, data[p]) *% prime64_5;
        h64 = std.math.rotl(u64, h64, 11) *% prime64_1;
    }
    return avalanche64(h64);
}

pub fn hashF32Slice(vals: []const f32) u64 {
    return xxh64(std.mem.sliceAsBytes(vals), 0);
}

// ============================================================================
// TFP6 Format & FLAG_PER_ROWBLK_RATE ABI Helpers (FORMAT_V6.md §3 & §6)
// ============================================================================
pub inline fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

pub inline fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub inline fn validRateX2(r: u32) bool {
    return r >= 3 and r <= 12;
}

pub inline fn tileU32Words(r: u32) u32 {
    return 4 * r;
}

pub inline fn block128U32Words(r: u32) u32 {
    return 256 * r;
}

pub inline fn rowblkU32Words(pad_c: u32, rate_x2: u32) u64 {
    return @as(u64, pad_c / 128) * @as(u64, block128U32Words(rate_x2));
}

pub inline fn tensorU32Words(pad_r: u32, pad_c: u32, rate_x2: u32) u64 {
    return @as(u64, pad_r / 128) * rowblkU32Words(pad_c, rate_x2);
}

pub inline fn rowblkMetaPadBytes(nbr: u32) u64 {
    return (8 - (@as(u64, nbr) & 7)) & 7;
}

pub inline fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(@as(u64, nbr)) + (@as(u64, nbr) + 1) * @sizeOf(u64);
}

pub inline fn f16IsFinite(h: u16) bool {
    return (h & 0x7C00) != 0x7C00;
}

pub inline fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

inline fn checkRangeU64(off: u64, len: u64, limit: u64) bool {
    return off <= limit and len <= limit - off;
}

inline fn checkedMulU64(a: u64, b: u64) ?u64 {
    const res = @mulWithOverflow(a, b);
    if (res[1] != 0) return null;
    return res[0];
}

pub fn writeRowblkMeta(rowblk_rates: []const u8, nbr: u32, nbc: u32, dst: []u8) !u64 {
    if (rowblk_rates.len < nbr) return error.Tfq6BadRowblkMeta;
    const need: usize = @intCast(rowblkMetaBytes(nbr));
    if (dst.len < need) return error.Tfq6BadRowblkMeta;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = @as(usize, nbr) + pad;
    @memcpy(dst[0..nbr], rowblk_rates[0..nbr]);
    if (pad > 0) @memset(dst[nbr..offs_off], 0);
    var cur: u64 = 0;
    for (0..nbr) |br| {
        const r = rowblk_rates[br];
        if (!validRateX2(r)) return error.Tfq6BadRowblkMeta;
        std.mem.writeInt(u64, dst[offs_off + br * 8 ..][0..8], cur, .little);
        cur += @as(u64, nbc) * 256 * @as(u64, r);
    }
    std.mem.writeInt(u64, dst[offs_off + @as(usize, nbr) * 8 ..][0..8], cur, .little);
    return cur;
}

pub fn validateRowblkMeta(
    buf: []const u8,
    nbr: u32,
    nbc: u32,
    expected_word_count: u64,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
) bool {
    if (nbr == 0 or nbc == 0) return false;
    const need = rowblkMetaBytes(nbr);
    if (buf.len < need) return false;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = @as(usize, nbr) + pad;
    for (0..pad) |i| {
        if (buf[nbr + i] != 0) return false;
    }
    const o0 = std.mem.readInt(u64, buf[offs_off..][0..8], .little);
    if (o0 != 0) return false;
    if (out_word_offs) |ow| {
        if (ow.len < nbr + 1) return false;
        ow[0] = 0;
    }
    if (out_rates) |orr| {
        if (orr.len < nbr) return false;
    }

    var cur: u64 = 0;
    for (0..nbr) |br| {
        const r = buf[br];
        if (!validRateX2(r)) return false;
        const o_cur = std.mem.readInt(u64, buf[offs_off + br * 8 ..][0..8], .little);
        const o_next = std.mem.readInt(u64, buf[offs_off + (br + 1) * 8 ..][0..8], .little);
        if (o_cur != cur) return false;
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        if (step == 0 or cur > std.math.maxInt(u64) - step) return false;
        cur += step;
        if (o_next != cur) return false;
        if (out_rates) |orr| orr[br] = r;
        if (out_word_offs) |ow| ow[br + 1] = o_next;
    }
    return cur == expected_word_count;
}

/// Validate TFP6 header against all mandatory rules in `FORMAT_V6.md` §6.
pub fn validateTfp6Header(bytes: []const u8) !Tfp6Header {
    if (bytes.len < @sizeOf(Tfp6Header) or (bytes.len % page_size) != 0) {
        return error.Tfq6TruncatedOrUnaligned;
    }
    const hdr = std.mem.bytesToValue(Tfp6Header, bytes[0..@sizeOf(Tfp6Header)]);
    if (hdr.magic != magic_tfp6) return error.Tfq6BadMagic;
    if (hdr.version != format_version) return error.Tfq6BadVersion;
    if ((hdr.flags & ~valid_hdr_flags) != 0) return error.Tfq6BadFlags;
    if (hdr.off_scales % page_size != 0 or hdr.off_su_sv % page_size != 0 or hdr.off_weights % page_size != 0) {
        return error.Tfq6Unaligned;
    }
    const meta_bytes = checkedMulU64(@as(u64, hdr.num_tensors), @sizeOf(Tfp6TensorMeta)) orelse return error.Tfq6BadBounds;
    const sc_bytes = checkedMulU64(hdr.total_scale_halfs, 2) orelse return error.Tfq6BadBounds;
    const wt_bytes = checkedMulU64(hdr.total_weight_words, 4) orelse return error.Tfq6BadBounds;

    if (hdr.off_meta < @sizeOf(Tfp6Header)) return error.Tfq6BadBounds;
    if (!checkRangeU64(hdr.off_meta, meta_bytes, hdr.off_scales)) return error.Tfq6BadBounds;
    if (!checkRangeU64(hdr.off_scales, sc_bytes, hdr.off_su_sv)) return error.Tfq6BadBounds;
    if (hdr.off_su_sv > hdr.off_weights) return error.Tfq6BadBounds;
    if (!checkRangeU64(hdr.off_weights, wt_bytes, @as(u64, bytes.len))) return error.Tfq6BadBounds;
    return hdr;
}

/// Validate all tensor names, flags, dims, and `su`/`sv` bounds across a shard; returns `max_susv_end_byte`.
pub fn validateShardMetaTable(hdr: *const Tfp6Header, metas: []const Tfp6TensorMeta) !u64 {
    if (metas.len != hdr.num_tensors) return error.Tfq6BadBounds;
    const susv_cap_halfs: u64 = (hdr.off_weights - hdr.off_su_sv) / 2;
    var max_susv_end_byte: u64 = hdr.off_su_sv;

    for (metas, 0..) |*m, i| {
        const nul = std.mem.indexOfScalar(u8, &m.name, 0) orelse return error.Tfq6BadTensorName;
        if (nul == 0) return error.Tfq6BadTensorName;
        const name = m.name[0..nul];
        for (metas[0..i]) |*prev| {
            if (std.mem.eql(u8, prev.nameSlice(), name)) return error.Tfq6DuplicateTensor;
        }
        if ((m.flags & ~valid_meta_flags) != 0) return error.Tfq6BadFlags;
        if (!std.math.isFinite(m.snr_db)) return error.Tfq6BadTensorMeta;
        if (m.R == 0 or m.C == 0 or m.R % 128 != 0 or m.C % 128 != 0) return error.Tfq6BadTensorMeta;
        if (m.orig_R != 0 and (m.orig_R > m.R or m.R - m.orig_R >= 128)) return error.Tfq6BadTensorMeta;
        if (m.orig_C != 0 and (m.orig_C > m.C or m.C - m.orig_C >= 128)) return error.Tfq6BadTensorMeta;

        if ((m.flags & flag_has_su) != 0) {
            if (m.su_off == no_vec or !checkRangeU64(@as(u64, m.su_off), @as(u64, m.C), susv_cap_halfs)) {
                return error.Tfq6BadBounds;
            }
            const end_b = hdr.off_su_sv + (@as(u64, m.su_off) + @as(u64, m.C)) * 2;
            if (end_b > max_susv_end_byte) max_susv_end_byte = end_b;
        }
        if ((m.flags & flag_has_sv) != 0) {
            if (m.sv_off == no_vec or !checkRangeU64(@as(u64, m.sv_off), @as(u64, m.R), susv_cap_halfs)) {
                return error.Tfq6BadBounds;
            }
            const end_b = hdr.off_su_sv + (@as(u64, m.sv_off) + @as(u64, m.R)) * 2;
            if (end_b > max_susv_end_byte) max_susv_end_byte = end_b;
        }
    }
    return max_susv_end_byte;
}

/// Validate a single tensor's rates, block_meta, bounds, finite fp16 scales/su/sv, and exact XXH64 checksum.
pub fn validateTfp6TensorMeta(
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    max_susv_end_byte: u64,
    m: *const Tfp6TensorMeta,
    verify_xxh: bool,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
) !void {
    if ((m.flags & ~valid_meta_flags) != 0 or !std.math.isFinite(m.snr_db)) return error.Tfq6BadTensorMeta;
    if (m.R == 0 or m.C == 0 or m.R % 128 != 0 or m.C % 128 != 0) return error.Tfq6BadTensorMeta;
    if (m.orig_R != 0 and (m.orig_R > m.R or m.R - m.orig_R >= 128)) return error.Tfq6BadTensorMeta;
    if (m.orig_C != 0 and (m.orig_C > m.C or m.C - m.orig_C >= 128)) return error.Tfq6BadTensorMeta;

    const nbr: u32 = m.R / 128;
    const nbc: u32 = m.C / 128;
    const n_sc: u64 = @as(u64, nbr) * @as(u64, nbc);

    if (m.isPerRowblkRate()) {
        const bm_bytes = rowblkMetaBytes(nbr);
        if (m.rate_x2 != 0 or
            m.block_meta_off == 0 or
            (m.block_meta_off & 7) != 0 or
            m.block_meta_off < max_susv_end_byte or
            !checkRangeU64(m.block_meta_off, bm_bytes, hdr.off_weights))
        {
            return error.Tfq6BadRowblkMeta;
        }
        const off: usize = @intCast(m.block_meta_off);
        if (!validateRowblkMeta(file_bytes[off..], nbr, nbc, m.word_count, out_rates, out_word_offs)) {
            return error.Tfq6BadRowblkMeta;
        }
    } else {
        if (!validRateX2(m.rate_x2) or m.block_meta_off != 0) return error.Tfq6BadTensorMeta;
        const exp_w = tensorU32Words(m.R, m.C, m.rate_x2);
        if (m.word_count != exp_w) return error.Tfq6BadTensorMeta;
        if (out_rates) |orr| {
            if (orr.len < nbr) return error.Tfq6BadBounds;
            @memset(orr[0..nbr], @intCast(m.rate_x2));
        }
        if (out_word_offs) |ow| {
            if (ow.len < nbr + 1) return error.Tfq6BadBounds;
            var cur: u64 = 0;
            ow[0] = 0;
            for (0..nbr) |br| {
                cur += @as(u64, nbc) * 256 * @as(u64, m.rate_x2);
                ow[br + 1] = cur;
            }
        }
    }

    if (!checkRangeU64(@as(u64, m.sc_off), n_sc, hdr.total_scale_halfs) or
        !checkRangeU64(m.word_off, m.word_count, hdr.total_weight_words))
    {
        return error.Tfq6BadBounds;
    }

    // Verify finite binary16 scales, su, sv
    const sc_base: usize = @intCast(hdr.off_scales + @as(u64, m.sc_off) * 2);
    for (0..@as(usize, @intCast(n_sc))) |i| {
        const h = std.mem.readInt(u16, file_bytes[sc_base + i * 2 ..][0..2], .little);
        if (!f16IsFinite(h)) return error.Tfq6NonFiniteHalf;
    }
    if ((m.flags & flag_has_su) != 0) {
        const susv_cap_halfs: u64 = (hdr.off_weights - hdr.off_su_sv) / 2;
        if (m.su_off == no_vec or !checkRangeU64(@as(u64, m.su_off), @as(u64, m.C), susv_cap_halfs)) {
            return error.Tfq6BadBounds;
        }
        const su_base: usize = @intCast(hdr.off_su_sv + @as(u64, m.su_off) * 2);
        for (0..m.C) |c| {
            const h = std.mem.readInt(u16, file_bytes[su_base + c * 2 ..][0..2], .little);
            if (!f16IsFinite(h)) return error.Tfq6NonFiniteHalf;
        }
    }
    if ((m.flags & flag_has_sv) != 0) {
        const susv_cap_halfs: u64 = (hdr.off_weights - hdr.off_su_sv) / 2;
        if (m.sv_off == no_vec or !checkRangeU64(@as(u64, m.sv_off), @as(u64, m.R), susv_cap_halfs)) {
            return error.Tfq6BadBounds;
        }
        const sv_base: usize = @intCast(hdr.off_su_sv + @as(u64, m.sv_off) * 2);
        for (0..m.R) |r| {
            const h = std.mem.readInt(u16, file_bytes[sv_base + r * 2 ..][0..2], .little);
            if (!f16IsFinite(h)) return error.Tfq6NonFiniteHalf;
        }
    }

    if (verify_xxh) {
        const w_start: usize = @intCast(hdr.off_weights + m.word_off * 4);
        const w_bytes: usize = @intCast(m.word_count * 4);
        const got = xxh64(file_bytes[w_start..][0..w_bytes], 0);
        if (got != m.weight_xxh64) return error.Tfq6ChecksumMismatch;
    }
}

/// Normalize module names across `language_model.model.`, `model.language_model.`, `language_model.`, `model.`, `backbone.`.
pub fn canonicalModule(raw: []const u8) []const u8 {
    var s = raw;
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    const prefixes = [_][]const u8{
        "language_model.model.",
        "model.language_model.",
        "language_model.",
        "model.",
        "backbone.",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, s, p)) return s[p.len..];
    }
    return s;
}

/// Parse `moe_L{ll}.tffp6` (e.g. `moe_L01.tffp6` -> 1, `moe_L63.tffp6` -> 63).
pub fn parseMoeLayerFilename(name: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, "moe_L")) return null;
    if (!std.mem.endsWith(u8, name, ".tffp6")) return null;
    const digits = name["moe_L".len .. name.len - ".tffp6".len];
    if (digits.len == 0 or digits.len > 4) return null;
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

pub const MoeProj = enum { gate, up, down };

pub const ParsedMoeTensorName = union(enum) {
    routed: struct { expert_id: u32, proj: MoeProj },
    shared: MoeProj,
};

fn parseProjSuffix(suffix: []const u8) ?MoeProj {
    if (std.mem.eql(u8, suffix, "gate") or std.mem.eql(u8, suffix, "gate_proj")) return .gate;
    if (std.mem.eql(u8, suffix, "up") or std.mem.eql(u8, suffix, "up_proj")) return .up;
    if (std.mem.eql(u8, suffix, "down") or std.mem.eql(u8, suffix, "down_proj")) return .down;
    return null;
}

/// Parse canonical TFP6 MoE tensor names:
///   - Routed: `e{eee}.gate`, `e{eee}.up`, `e{eee}.down`
///   - Shared: `shared.gate`, `shared.up`, `shared.down`
pub fn parseMoeTensorName(raw: []const u8) ?ParsedMoeTensorName {
    const s = canonicalModule(raw);
    const dot = std.mem.indexOfScalar(u8, s, '.') orelse return null;
    const stem = s[0..dot];
    const proj = parseProjSuffix(s[dot + 1 ..]) orelse return null;
    if (std.mem.eql(u8, stem, "shared") or std.mem.eql(u8, stem, "shared_expert") or std.mem.eql(u8, stem, "shared_experts")) {
        return .{ .shared = proj };
    }
    if (stem.len >= 2 and stem[0] == 'e') {
        const eid = std.fmt.parseInt(u32, stem[1..], 10) catch return null;
        return .{ .routed = .{ .expert_id = eid, .proj = proj } };
    }
    return null;
}

pub const SharedTensorInfo = struct {
    desc: ExpertDesc,
    R: u32,
    C: u32,
    orig_R: u32,
    orig_C: u32,
};

pub const ParsedMoeShard = struct {
    num_experts: u32,
    has_gate: bool,
    has_all_gates: bool,
    is_a8: bool,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    gate_descs: ?[]ExpertDesc,
    gate_present: ?[]bool,
    up_descs: []ExpertDesc,
    down_descs: []ExpertDesc,
    shared_gate: ?SharedTensorInfo = null,
    shared_up: ?SharedTensorInfo = null,
    shared_down: ?SharedTensorInfo = null,
    rb_rates: []u8,
    rb_woffs: []u64,

    pub fn deinit(self: *ParsedMoeShard, a: std.mem.Allocator) void {
        if (self.gate_descs) |g| a.free(g);
        if (self.gate_present) |gp| a.free(gp);
        a.free(self.up_descs);
        a.free(self.down_descs);
        a.free(self.rb_rates);
        a.free(self.rb_woffs);
    }
};

/// Parse & validate a TFP6 MoE shard (`moe_L{ll}.tffp6` or `moe_sample.tffp6`).
/// Handles 2-proj Ergo (`up`/`down`), 3-proj GLM/Inkling (`gate`/`up`/`down`),
/// optional `shared.{gate,up,down}`, shared `su_off` groups, and mixed rowblk rates.
pub fn parseMoeShardMetas(
    a: std.mem.Allocator,
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    metas: []const Tfp6TensorMeta,
    verify_xxh: bool,
) !ParsedMoeShard {
    if (metas.len == 0) return error.Tfq6BadMoeShard;
    const max_susv_end_byte = try validateShardMetaTable(hdr, metas);

    var max_eid: u32 = 0;
    var saw_routed = false;
    var saw_gate = false;
    var is_a8 = (hdr.flags & flag_a8_hadamard) != 0;

    for (metas) |*m| {
        if (m.isA8()) is_a8 = true;
        const parsed = parseMoeTensorName(m.nameSlice()) orelse return error.Tfq6BadMoeShard;
        switch (parsed) {
            .routed => |r| {
                saw_routed = true;
                if (r.expert_id > max_eid) max_eid = r.expert_id;
                if (r.proj == .gate) saw_gate = true;
            },
            .shared => {},
        }
    }
    if (!saw_routed) return error.Tfq6BadMoeShard;

    const num_experts: u32 = max_eid + 1;
    const up_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(up_descs);
    @memset(up_descs, .{});
    const down_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(down_descs);
    @memset(down_descs, .{});
    const gate_descs: ?[]ExpertDesc = if (saw_gate) try a.alloc(ExpertDesc, num_experts) else null;
    errdefer if (gate_descs) |g| a.free(g);
    if (gate_descs) |g| @memset(g, .{});
    const gate_present: ?[]bool = if (saw_gate) try a.alloc(bool, num_experts) else null;
    errdefer if (gate_present) |gp| a.free(gp);
    if (gate_present) |gp| @memset(gp, false);

    const seen_up = try a.alloc(bool, num_experts);
    defer a.free(seen_up);
    @memset(seen_up, false);
    const seen_down = try a.alloc(bool, num_experts);
    defer a.free(seen_down);
    @memset(seen_down, false);

    var rb_rates: std.ArrayList(u8) = .empty;
    errdefer rb_rates.deinit(a);
    var rb_woffs: std.ArrayList(u64) = .empty;
    errdefer rb_woffs.deinit(a);

    var hidden_size: u32 = 0;
    var padded_hidden: u32 = 0;
    var moe_inter: u32 = 0;
    var padded_inter: u32 = 0;
    var have_up_shape = false;

    var shared_gate: ?SharedTensorInfo = null;
    var shared_up: ?SharedTensorInfo = null;
    var shared_down: ?SharedTensorInfo = null;

    for (metas) |*m| {
        const parsed = parseMoeTensorName(m.nameSlice()).?;
        var desc = ExpertDesc{
            .word_off = m.word_off,
            .sc_off = m.sc_off,
            .su_off = if (m.hasSu()) m.su_off else no_vec,
            .sv_off = if (m.hasSv()) m.sv_off else no_vec,
            .rate_x2 = m.rate_x2,
            .flags = m.flags,
        };

        if (m.isPerRowblkRate()) {
            const nbr: usize = m.R / 128;
            const r_off: u32 = @intCast(rb_rates.items.len);
            const w_off: u32 = @intCast(rb_woffs.items.len);
            try rb_rates.resize(a, rb_rates.items.len + nbr);
            try rb_woffs.resize(a, rb_woffs.items.len + nbr + 1);
            try validateTfp6TensorMeta(
                hdr,
                file_bytes,
                max_susv_end_byte,
                m,
                verify_xxh,
                rb_rates.items[r_off..][0..nbr],
                rb_woffs.items[w_off..][0 .. nbr + 1],
            );
            desc.rb_rates_off = r_off;
            desc.rb_woffs_off = w_off;
        } else {
            try validateTfp6TensorMeta(hdr, file_bytes, max_susv_end_byte, m, verify_xxh, null, null);
        }

        const er = m.effR();
        const ec = m.effC();
        switch (parsed) {
            .routed => |r| switch (r.proj) {
                .up => {
                    if (seen_up[r.expert_id]) return error.Tfq6DuplicateTensor;
                    seen_up[r.expert_id] = true;
                    if (!have_up_shape) {
                        moe_inter = er;
                        padded_inter = m.R;
                        hidden_size = ec;
                        padded_hidden = m.C;
                        have_up_shape = true;
                    } else if (er != moe_inter or m.R != padded_inter or ec != hidden_size or m.C != padded_hidden) {
                        return error.Tfq6BadMoeShard;
                    }
                    up_descs[r.expert_id] = desc;
                },
                .gate => {
                    if (gate_present.?[r.expert_id]) return error.Tfq6DuplicateTensor;
                    gate_present.?[r.expert_id] = true;
                    if (!have_up_shape) {
                        moe_inter = er;
                        padded_inter = m.R;
                        hidden_size = ec;
                        padded_hidden = m.C;
                        have_up_shape = true;
                    } else if (er != moe_inter or m.R != padded_inter or ec != hidden_size or m.C != padded_hidden) {
                        return error.Tfq6BadMoeShard;
                    }
                    gate_descs.?[r.expert_id] = desc;
                },
                .down => {
                    if (seen_down[r.expert_id]) return error.Tfq6DuplicateTensor;
                    seen_down[r.expert_id] = true;
                    down_descs[r.expert_id] = desc;
                },
            },
            .shared => |proj| {
                const info = SharedTensorInfo{
                    .desc = desc,
                    .R = m.R,
                    .C = m.C,
                    .orig_R = er,
                    .orig_C = ec,
                };
                switch (proj) {
                    .gate => {
                        if (shared_gate != null) return error.Tfq6DuplicateTensor;
                        shared_gate = info;
                    },
                    .up => {
                        if (shared_up != null) return error.Tfq6DuplicateTensor;
                        shared_up = info;
                    },
                    .down => {
                        if (shared_down != null) return error.Tfq6DuplicateTensor;
                        shared_down = info;
                    },
                }
            },
        }
    }

    if (!have_up_shape) return error.Tfq6BadMoeShard;
    var has_all_gates = saw_gate;
    for (0..num_experts) |e| {
        if (!seen_up[e] or !seen_down[e]) return error.Tfq6BadMoeShard;
        if (saw_gate and !gate_present.?[e]) has_all_gates = false;
    }
    for (metas) |*m| {
        const parsed = parseMoeTensorName(m.nameSlice()).?;
        switch (parsed) {
            .routed => |r| if (r.proj == .down) {
                if (m.effR() != hidden_size or m.R != padded_hidden or m.effC() != moe_inter or m.C != padded_inter) {
                    return error.Tfq6BadMoeShard;
                }
            },
            .shared => {},
        }
    }

    return .{
        .num_experts = num_experts,
        .has_gate = saw_gate,
        .has_all_gates = has_all_gates,
        .is_a8 = is_a8,
        .hidden_size = hidden_size,
        .padded_hidden = padded_hidden,
        .moe_inter = moe_inter,
        .padded_inter = padded_inter,
        .gate_descs = gate_descs,
        .gate_present = gate_present,
        .up_descs = up_descs,
        .down_descs = down_descs,
        .shared_gate = shared_gate,
        .shared_up = shared_up,
        .shared_down = shared_down,
        .rb_rates = try rb_rates.toOwnedSlice(a),
        .rb_woffs = try rb_woffs.toOwnedSlice(a),
    };
}

// ============================================================================
// Normative Pure-ALU IH-4 SWAR Tile Decoder, 1D/2D FWHT-128, A16 & A8 CPU Ref
// ============================================================================
pub inline fn ror18_7(x: u32) u32 {
    return ((x >> 7) | (x << 11)) & trellis_mask;
}

/// Branchless 32-lane SWAR decoder mirroring `tfq6_decode_lane8_swar` in `kernels/tfq6.metal`.
/// Lane `l in 0..31` decodes steps `t0 = 2*l` and `t1 = 2*l + 1` -> 8 contiguous `i8` weights.
pub fn decodeLane8I8Cpu(words: []const u32, rate_x2: u32, lane: u32) [8]i8 {
    const rp = rate_specs[rate_x2];
    const kS = rp.kS_c;
    const W_c = rp.w_c;
    const fb = rp.f_bits;
    const b2: u32 = 2 * rp.b_mul;
    const bias_swar = rp.biasSwar();

    const b0: u32 = (32 - trellis_l + kS) + (2 * kS) * lane;
    const widx: u32 = b0 >> 5;
    const off: u6 = @intCast(b0 & 31);
    const win_sh: u6 = @intCast(64 - (trellis_l + kS));
    const t0w: u32 = if (widx == 0) trellis_seed else words[widx - 1];
    const t1w: u32 = words[@min(widx, W_c - 1)];
    const win: u32 = @truncate((((@as(u64, t0w) << 32) | @as(u64, t1w)) << off) >> win_sh);
    const x0: u32 = (win >> @intCast(kS)) & trellis_mask;
    const x1: u32 = win & trellis_mask;

    const ph0: u32 = (lane & 1) << 1;
    const A0 = x0 *% m0_consts[ph0];
    const B0 = ror18_7(x0) *% m1_consts[ph0];
    const s0 = (A0 & 0x0F0F0F0F) +% ((A0 >> 4) & 0x0F0F0F0F) +% (B0 & 0x0F0F0F0F) +% ((B0 >> 4) & 0x0F0F0F0F);

    const A1 = x1 *% m0_consts[ph0 + 1];
    const B1 = ror18_7(x1) *% m1_consts[ph0 + 1];
    const s1 = (A1 & 0x0F0F0F0F) +% ((A1 >> 4) & 0x0F0F0F0F) +% (B1 & 0x0F0F0F0F) +% ((B1 >> 4) & 0x0F0F0F0F);

    var v0 = s0 *% rp.a_mul;
    var v1 = s1 *% rp.a_mul;
    switch (fb) {
        0 => {},
        1 => {
            const fw = words[W_c + (lane >> 2)] >> @intCast((lane & 3) * 2);
            v0 +%= (fw & 0x01010101) *% b2;
            v1 +%= ((fw >> 1) & 0x01010101) *% b2;
        },
        2 => {
            const fw = words[W_c + (lane >> 1)] >> @intCast((lane & 1) * 4);
            v0 +%= (fw & 0x03030303) *% b2;
            v1 +%= ((fw >> 2) & 0x03030303) *% b2;
        },
        3 => {
            const wi = lane >> 2;
            const sh: u5 = @intCast((lane & 3) * 2);
            const p0 = words[W_c + wi] >> sh;
            const p1 = words[W_c + wi + 8] >> sh;
            const p2 = words[W_c + wi + 16] >> sh;
            const f0 = (p0 & 0x01010101) | ((p1 & 0x01010101) << 1) | ((p2 & 0x01010101) << 2);
            const f1 = ((p0 >> 1) & 0x01010101) | (((p1 >> 1) & 0x01010101) << 1) | (((p2 >> 1) & 0x01010101) << 2);
            v0 +%= f0 *% b2;
            v1 +%= f1 *% b2;
        },
        4 => {
            const fw = words[W_c + lane];
            v0 +%= (fw & 0x0F0F0F0F) *% b2;
            v1 +%= ((fw >> 4) & 0x0F0F0F0F) *% b2;
        },
        else => unreachable,
    }

    const pk0 = (v0 +% bias_swar) ^ 0x80808080;
    const pk1 = (v1 +% bias_swar) ^ 0x80808080;
    var out: [8]i8 = undefined;
    inline for (0..4) |v| {
        out[v] = @bitCast(@as(u8, @truncate(pk0 >> @intCast(v * 8))));
        out[4 + v] = @bitCast(@as(u8, @truncate(pk1 >> @intCast(v * 8))));
    }
    return out;
}

/// Normative tile decoder cross-checking sequential open-start shift register vs 32-lane extractor.
pub fn decodeTileI8Cpu(
    words: []const u32,
    rate_x2: u32,
    out_i8: *[256]i8,
    out_states: ?*[64]u32,
) !void {
    if (!validRateX2(rate_x2)) return error.Tfq6InvalidRate;
    const rp = rate_specs[rate_x2];
    if (words.len < rp.w_tot) return error.Tfq6BadBounds;

    // 1. Sequential open-start 18-bit shift register
    var st_seq: [64]u32 = undefined;
    var st: u32 = trellis_seed & trellis_mask;
    var bit_pos: u32 = 0;
    for (0..64) |t| {
        var sym: u32 = 0;
        for (0..rp.kS_c) |_| {
            const bit = (words[bit_pos >> 5] >> @intCast(31 - (bit_pos & 31))) & 1;
            sym = (sym << 1) | bit;
            bit_pos += 1;
        }
        st = ((st << @intCast(rp.kS_c)) | sym) & trellis_mask;
        st_seq[t] = st;
        if (out_states) |os| os[t] = st;
    }

    // 2. Cross-check 32-lane branchless extractor and decode exact signed int8 in [-125, +125]
    const b0_base: u32 = 32 - trellis_l + rp.kS_c;
    const win_sh: u6 = @intCast(64 - (trellis_l + rp.kS_c));
    for (0..32) |l_usize| {
        const l: u32 = @intCast(l_usize);
        const b0: u32 = b0_base + (2 * rp.kS_c) * l;
        const widx: u32 = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);
        const t0w: u32 = if (widx == 0) trellis_seed else words[widx - 1];
        const t1w: u32 = if (widx < rp.w_c) words[widx] else 0;
        const win: u32 = @truncate((((@as(u64, t0w) << 32) | @as(u64, t1w)) << off) >> win_sh);
        const x0: u32 = (win >> @intCast(rp.kS_c)) & trellis_mask;
        const x1: u32 = win & trellis_mask;
        if (x0 != st_seq[2 * l_usize] or x1 != st_seq[2 * l_usize + 1]) {
            return error.Tfq6StateMismatch;
        }
        const lane_w = decodeLane8I8Cpu(words, rate_x2, l);
        for (lane_w, 0..) |wv, j| {
            if (wv < -125 or wv > 125) return error.Tfq6WeightOutOfRange;
            out_i8[l_usize * 8 + j] = wv;
        }
    }
}

pub fn fwht128F64(x: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * h) {
            for (0..h) |j| {
                const a = x[i + j];
                const b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const inv: f64 = 1.0 / @sqrt(@as(f64, 128.0));
    for (x) |*v| v.* *= inv;
}

pub fn fwht128I32(x: *[128]i32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * h) {
            for (0..h) |j| {
                const a = x[i + j];
                const b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
}

pub fn fwht128_2dI32(blk: *[128 * 128]i32) void {
    for (0..128) |r| {
        fwht128I32(blk[r * 128 ..][0..128]);
    }
    var col: [128]i32 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col[r] = blk[r * 128 + c];
        fwht128I32(&col);
        for (0..128) |r| blk[r * 128 + c] = col[r];
    }
}

/// Decode full padded `[R, C]` signed `i8` matrix from shard bytes (exact `tc8`-major layout).
pub fn decodeMatrixI8Cpu(
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    m: *const Tfp6TensorMeta,
    rb_rates: []const u8,
    rb_offs: []const u64,
    out_i8: []i8,
) !void {
    const nbr: usize = m.R / 128;
    const nbc: usize = m.C / 128;
    const w_base: usize = @intCast(hdr.off_weights + m.word_off * 4);
    var tile_w: [48]u32 = undefined;
    var tile_i8: [256]i8 = undefined;

    for (0..nbr) |br| {
        const r2: u32 = rb_rates[br];
        const tw: usize = tileU32Words(r2);
        const rb_base: u64 = rb_offs[br];
        for (0..nbc) |bc| {
            const blk_base: u64 = rb_base + @as(u64, bc) * 64 * @as(u64, tw);
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_base: u64 = blk_base + @as(u64, 8 * tc8 + tr8) * @as(u64, tw);
                    for (0..tw) |wi| {
                        const boff: usize = w_base + @as(usize, @intCast((t_base + wi) * 4));
                        tile_w[wi] = std.mem.readInt(u32, file_bytes[boff..][0..4], .little);
                    }
                    try decodeTileI8Cpu(tile_w[0..tw], r2, &tile_i8, null);
                    for (0..16) |rr| {
                        const dst_off = (br * 128 + tr8 * 16 + rr) * m.C + (bc * 128 + tc8 * 16);
                        @memcpy(out_i8[dst_off..][0..16], tile_i8[rr * 16 ..][0..16]);
                    }
                }
            }
        }
    }
}

/// Normative full-matrix dequantization matching `tfq6_dequant_matrix_f32` in `FORMAT_V6.md` §7.
pub fn dequantMatrixF32Cpu(
    a: std.mem.Allocator,
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    m: *const Tfp6TensorMeta,
    rb_rates: []const u8,
    rb_offs: []const u64,
    out_f32: []f32,
) !void {
    const nbr: usize = m.R / 128;
    const nbc: usize = m.C / 128;
    const eff_r: usize = m.effR();
    const eff_c: usize = m.effC();

    const w_i8 = try a.alloc(i8, @as(usize, m.R) * @as(usize, m.C));
    defer a.free(w_i8);
    const w_f64 = try a.alloc(f64, @as(usize, m.R) * @as(usize, m.C));
    defer a.free(w_f64);

    try decodeMatrixI8Cpu(hdr, file_bytes, m, rb_rates, rb_offs, w_i8);

    var blk: [128 * 128]i32 = undefined;
    for (0..nbr) |br| {
        const unit: f64 = @floatCast(rate_specs[rb_rates[br]].unitF32());
        for (0..nbc) |bc| {
            const sc_off: usize = @intCast(hdr.off_scales + (@as(u64, m.sc_off) + @as(u64, br) * nbc + bc) * 2);
            const sc_h = std.mem.readInt(u16, file_bytes[sc_off..][0..2], .little);
            if (!f16IsFinite(sc_h)) return error.Tfq6NonFiniteHalf;
            const sc_u_inv: f64 = @as(f64, f16BitsToF32(sc_h)) * unit * 0.0078125; // exact 1/128
            for (0..128) |rr| {
                const srow = w_i8[(br * 128 + rr) * m.C + bc * 128 ..][0..128];
                for (0..128) |cc| blk[rr * 128 + cc] = @intCast(srow[cc]);
            }
            fwht128_2dI32(&blk);
            for (0..128) |rr| {
                const drow = w_f64[(br * 128 + rr) * m.C + bc * 128 ..][0..128];
                for (0..128) |cc| drow[cc] = @as(f64, @floatFromInt(blk[rr * 128 + cc])) * sc_u_inv;
            }
        }
    }

    if (m.hasSv()) {
        const sv_base: usize = @intCast(hdr.off_su_sv + @as(u64, m.sv_off) * 2);
        for (0..m.R) |r| {
            const h = std.mem.readInt(u16, file_bytes[sv_base + r * 2 ..][0..2], .little);
            if (!f16IsFinite(h)) return error.Tfq6NonFiniteHalf;
            const sv: f64 = @floatCast(f16BitsToF32(h));
            const row = w_f64[r * m.C ..][0..m.C];
            for (row) |*v| v.* *= sv;
        }
    }
    if (m.hasSu()) {
        const su_base: usize = @intCast(hdr.off_su_sv + @as(u64, m.su_off) * 2);
        for (0..m.C) |c| {
            const h = std.mem.readInt(u16, file_bytes[su_base + c * 2 ..][0..2], .little);
            if (!f16IsFinite(h)) return error.Tfq6NonFiniteHalf;
            const su: f64 = @floatCast(f16BitsToF32(h));
            for (0..m.R) |r| w_f64[r * m.C + c] *= su;
        }
    }

    for (0..eff_r) |r| {
        for (0..eff_c) |c| {
            out_f32[r * eff_c + c] = @floatCast(w_f64[r * m.C + c]);
        }
    }
}

/// Normative `A16` (unquantized activation) reference GEMM matching `tfq6_gemm_a16_ref` in `FORMAT_V6.md` §7.
pub fn gemmA16RefCpu(
    a: std.mem.Allocator,
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    m: *const Tfp6TensorMeta,
    rb_rates: []const u8,
    rb_offs: []const u64,
    x_f32: []const f32,
    M: u32,
    y_out_f32: []f32,
) !void {
    const nbr: usize = m.R / 128;
    const nbc: usize = m.C / 128;
    const eff_r: usize = m.effR();
    const eff_c: usize = m.effC();

    const w_i8 = try a.alloc(i8, @as(usize, m.R) * @as(usize, m.C));
    defer a.free(w_i8);
    const x_rot = try a.alloc(f64, @as(usize, M) * @as(usize, m.C));
    defer a.free(x_rot);
    try decodeMatrixI8Cpu(hdr, file_bytes, m, rb_rates, rb_offs, w_i8);

    const su: ?[]f64 = if (m.hasSu()) blk: {
        const s = try a.alloc(f64, m.C);
        const base: usize = @intCast(hdr.off_su_sv + @as(u64, m.su_off) * 2);
        for (0..m.C) |c| s[c] = @floatCast(f16BitsToF32(std.mem.readInt(u16, file_bytes[base + c * 2 ..][0..2], .little)));
        break :blk s;
    } else null;
    defer if (su) |s| a.free(s);

    const sv: ?[]f64 = if (m.hasSv()) blk: {
        const s = try a.alloc(f64, m.R);
        const base: usize = @intCast(hdr.off_su_sv + @as(u64, m.sv_off) * 2);
        for (0..m.R) |r| s[r] = @floatCast(f16BitsToF32(std.mem.readInt(u16, file_bytes[base + r * 2 ..][0..2], .little)));
        break :blk s;
    } else null;
    defer if (sv) |s| a.free(s);

    for (0..M) |row| {
        for (0..nbc) |bc| {
            var v: [128]f64 = undefined;
            const c0 = bc * 128;
            for (0..128) |j| {
                const c = c0 + j;
                var xv: f64 = if (c < eff_c) @floatCast(x_f32[row * eff_c + c]) else 0.0;
                if (su) |s| xv *= s[c];
                v[j] = xv;
            }
            fwht128F64(&v);
            @memcpy(x_rot[row * m.C + c0 ..][0..128], &v);
        }
    }

    for (0..M) |row| {
        for (0..nbr) |br| {
            const unit: f64 = @floatCast(rate_specs[rb_rates[br]].unitF32());
            var y_rot: [128]f64 = @splat(0.0);
            for (0..nbc) |bc| {
                const sc_off: usize = @intCast(hdr.off_scales + (@as(u64, m.sc_off) + @as(u64, br) * nbc + bc) * 2);
                const sc_u: f64 = @as(f64, f16BitsToF32(std.mem.readInt(u16, file_bytes[sc_off..][0..2], .little))) * unit;
                const xr = x_rot[row * m.C + bc * 128 ..][0..128];
                for (0..128) |rr| {
                    const wr = w_i8[(br * 128 + rr) * m.C + bc * 128 ..][0..128];
                    var acc: f64 = 0.0;
                    for (0..128) |cc| acc += xr[cc] * @as(f64, @floatFromInt(wr[cc]));
                    y_rot[rr] += acc * sc_u;
                }
            }
            fwht128F64(&y_rot);
            for (0..128) |rr| {
                const gr = br * 128 + rr;
                const yv = if (sv) |s| y_rot[rr] * s[gr] else y_rot[rr];
                if (gr < eff_r) y_out_f32[row * eff_r + gr] = @floatCast(yv);
            }
        }
    }
}

/// Normative `A8` (`FLAG_A8_HADAMARD`) reference GEMM matching `tfq6_gemm_a8_ref` in `FORMAT_V6.md` §7.
pub fn gemmA8RefCpu(
    a: std.mem.Allocator,
    hdr: *const Tfp6Header,
    file_bytes: []const u8,
    m: *const Tfp6TensorMeta,
    rb_rates: []const u8,
    rb_offs: []const u64,
    x_f32: []const f32,
    M: u32,
    y_out_f32: []f32,
) !void {
    const nbr: usize = m.R / 128;
    const nbc: usize = m.C / 128;
    const eff_r: usize = m.effR();
    const eff_c: usize = m.effC();

    const w_i8 = try a.alloc(i8, @as(usize, m.R) * @as(usize, m.C));
    defer a.free(w_i8);
    const x_i8 = try a.alloc(i8, @as(usize, M) * @as(usize, m.C));
    defer a.free(x_i8);
    const x_sc = try a.alloc(f64, @as(usize, M) * nbc);
    defer a.free(x_sc);
    try decodeMatrixI8Cpu(hdr, file_bytes, m, rb_rates, rb_offs, w_i8);

    const su: ?[]f64 = if (m.hasSu()) blk: {
        const s = try a.alloc(f64, m.C);
        const base: usize = @intCast(hdr.off_su_sv + @as(u64, m.su_off) * 2);
        for (0..m.C) |c| s[c] = @floatCast(f16BitsToF32(std.mem.readInt(u16, file_bytes[base + c * 2 ..][0..2], .little)));
        break :blk s;
    } else null;
    defer if (su) |s| a.free(s);

    const sv: ?[]f64 = if (m.hasSv()) blk: {
        const s = try a.alloc(f64, m.R);
        const base: usize = @intCast(hdr.off_su_sv + @as(u64, m.sv_off) * 2);
        for (0..m.R) |r| s[r] = @floatCast(f16BitsToF32(std.mem.readInt(u16, file_bytes[base + r * 2 ..][0..2], .little)));
        break :blk s;
    } else null;
    defer if (sv) |s| a.free(s);

    // 1. FWHT-128(X * su) -> dynamic per-row-group symmetric INT8 quantization (IEEE round-to-nearest-even)
    for (0..M) |row| {
        for (0..nbc) |bc| {
            var v: [128]f64 = undefined;
            const c0 = bc * 128;
            for (0..128) |j| {
                const c = c0 + j;
                var xv: f64 = if (c < eff_c) @floatCast(x_f32[row * eff_c + c]) else 0.0;
                if (su) |s| xv *= s[c];
                v[j] = xv;
            }
            fwht128F64(&v);
            var amax: f64 = 0.0;
            for (v) |val| {
                const av = @abs(val);
                if (av > amax) amax = av;
            }
            const xdst = x_i8[row * m.C + c0 ..][0..128];
            if (amax > 0.0) {
                const sc = amax / 127.0;
                const inv_sc = 1.0 / sc;
                x_sc[row * nbc + bc] = sc;
                for (0..128) |j| {
                    const q = std.math.clamp(rintF64(v[j] * inv_sc), -127.0, 127.0);
                    xdst[j] = @intFromFloat(q);
                }
            } else {
                x_sc[row * nbc + bc] = 0.0;
                @memset(xdst, 0);
            }
        }
    }

    // 2. Exact int32 inner product -> rescale -> inv-FWHT-128 -> sv
    for (0..M) |row| {
        for (0..nbr) |br| {
            const unit: f64 = @floatCast(rate_specs[rb_rates[br]].unitF32());
            var y_rot: [128]f64 = @splat(0.0);
            for (0..nbc) |bc| {
                const sc_off: usize = @intCast(hdr.off_scales + (@as(u64, m.sc_off) + @as(u64, br) * nbc + bc) * 2);
                const sc_tot: f64 = x_sc[row * nbc + bc] * (@as(f64, f16BitsToF32(std.mem.readInt(u16, file_bytes[sc_off..][0..2], .little))) * unit);
                const xi = x_i8[row * m.C + bc * 128 ..][0..128];
                for (0..128) |rr| {
                    const wr = w_i8[(br * 128 + rr) * m.C + bc * 128 ..][0..128];
                    var dot_i32: i32 = 0;
                    for (0..128) |cc| dot_i32 += @as(i32, wr[cc]) * @as(i32, xi[cc]);
                    y_rot[rr] += @as(f64, @floatFromInt(dot_i32)) * sc_tot;
                }
            }
            fwht128F64(&y_rot);
            for (0..128) |rr| {
                const gr = br * 128 + rr;
                const yv = if (sv) |s| y_rot[rr] * s[gr] else y_rot[rr];
                if (gr < eff_r) y_out_f32[row * eff_r + gr] = @floatCast(yv);
            }
        }
    }
}

extern "c" fn rint(x: f64) f64;

inline fn rintF64(x: f64) f64 {
    return rint(x);
}

// ============================================================================
// Zero-Copy mmap + Metal `newBufferWithBytesNoCopy` Store (ZERO External Table!)
// ============================================================================
pub const Matrix = struct {
    words: BufferRef,
    scales: BufferRef,
    su: ?BufferRef = null,
    sv: ?BufferRef = null,
    rb_rates: ?BufferRef = null,
    rb_woffs: ?BufferRef = null,
    n: u32, // padded multiple of 128
    k: u32, // padded multiple of 128
    orig_n: u32, // unpadded output rows (1..n)
    orig_k: u32, // unpadded input cols (1..k)
    rate_x2: u8, // 3..12 for uniform, 0 for FLAG_PER_ROWBLK_RATE
    flags: u32 = 0,
    su_off: u32 = no_vec,

    pub fn hasSu(self: Matrix) bool {
        return self.su != null and (self.flags & flag_has_su) != 0;
    }

    pub fn hasSv(self: Matrix) bool {
        return self.sv != null and (self.flags & flag_has_sv) != 0;
    }

    pub fn isMixed(self: Matrix) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }

    pub fn isA8(self: Matrix) bool {
        return (self.flags & flag_a8_hadamard) != 0;
    }

    /// True if `self` and `other` share identical input dims and the exact same `su` vector slice,
    /// enabling a single shared `RMSNorm + su + FWHT-128 (+ A8 quant)` across grouped projections.
    pub fn sharesSuWith(self: Matrix, other: Matrix) bool {
        if (self.k != other.k or self.orig_k != other.orig_k) return false;
        if (self.hasSu() != other.hasSu()) return false;
        if (!self.hasSu()) return true;
        return self.su.?.buf_id == other.su.?.buf_id and self.su.?.offset == other.su.?.offset;
    }
};

pub const MappedFile = struct {
    bytes: []u8,

    pub fn map(a: std.mem.Allocator, path: []const u8) !?MappedFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        const fd = open(zpath.ptr, O_RDONLY);
        if (fd < 0) return null;
        const sz_i64 = lseek(fd, 0, SEEK_END);
        if (sz_i64 <= 0) {
            _ = close(fd);
            return error.Tfq6TruncatedOrUnaligned;
        }
        const len: usize = @intCast(sz_i64);
        const raw = mmap(null, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        _ = close(fd);
        if (raw == null or @intFromPtr(raw) == std.math.maxInt(usize)) return error.Tfq6MapFailed;
        const ptr: [*]u8 = @ptrCast(raw.?);
        return .{ .bytes = ptr[0..len] };
    }

    pub fn deinit(self: MappedFile) void {
        _ = munmap(@ptrCast(self.bytes.ptr), self.bytes.len);
    }
};

const DenseEntry = struct {
    shard_idx: usize,
    meta_idx: usize,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
};

pub const DenseShard = struct {
    hdr: Tfp6Header,
    map: MappedFile,
    scales_buf: Buffer,
    su_sv_buf: Buffer,
    weights_buf: Buffer,
    rb_rates_buf: Buffer,
    rb_woffs_buf: Buffer,
    metas: []Tfp6TensorMeta,
    r_offs: []u32,
    w_offs: []u32,

    pub fn openFile(a: std.mem.Allocator, ctx: *mtl.Context, path: []const u8, verify_xxh: bool) !DenseShard {
        const mf = (try MappedFile.map(a, path)) orelse return error.Tfq6FileNotFound;
        errdefer mf.deinit();
        return openMapped(a, ctx, mf, verify_xxh);
    }

    pub fn openMapped(a: std.mem.Allocator, ctx: *mtl.Context, mf: MappedFile, verify_xxh: bool) !DenseShard {
        const hdr = try validateTfp6Header(mf.bytes);
        const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(Tfp6TensorMeta);
        const metas = try a.alloc(Tfp6TensorMeta, hdr.num_tensors);
        errdefer a.free(metas);
        @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0..meta_bytes]);

        const max_susv_end_byte = try validateShardMetaTable(&hdr, metas);

        var rb_rates: std.ArrayList(u8) = .empty;
        defer rb_rates.deinit(a);
        var rb_woffs: std.ArrayList(u64) = .empty;
        defer rb_woffs.deinit(a);
        const r_offs = try a.alloc(u32, metas.len);
        errdefer a.free(r_offs);
        const w_offs = try a.alloc(u32, metas.len);
        errdefer a.free(w_offs);

        for (metas, 0..) |*m, mi| {
            if (m.isPerRowblkRate()) {
                const nbr: usize = m.R / 128;
                r_offs[mi] = @intCast(rb_rates.items.len);
                w_offs[mi] = @intCast(rb_woffs.items.len);
                try rb_rates.resize(a, rb_rates.items.len + nbr);
                try rb_woffs.resize(a, rb_woffs.items.len + nbr + 1);
                try validateTfp6TensorMeta(
                    &hdr,
                    mf.bytes,
                    max_susv_end_byte,
                    m,
                    verify_xxh,
                    rb_rates.items[r_offs[mi]..][0..nbr],
                    rb_woffs.items[w_offs[mi]..][0 .. nbr + 1],
                );
            } else {
                r_offs[mi] = 0;
                w_offs[mi] = 0;
                try validateTfp6TensorMeta(&hdr, mf.bytes, max_susv_end_byte, m, verify_xxh, null, null);
            }
        }

        const sc_off: usize = @intCast(hdr.off_scales);
        const sc_sec_len: usize = @intCast(hdr.off_su_sv - hdr.off_scales);
        const su_sv_off: usize = @intCast(hdr.off_su_sv);
        const su_sv_sec_len: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
        const wt_off: usize = @intCast(hdr.off_weights);
        const wt_sec_len: usize = mf.bytes.len - wt_off;

        const sc_buf = if (sc_sec_len >= page_size)
            try ctx.allocBufferNoCopy(mf.bytes.ptr + sc_off, sc_sec_len)
        else
            try allocZeroBuffer(ctx, 64);
        errdefer sc_buf.deinit();

        const su_sv_buf = if (su_sv_sec_len >= page_size)
            try ctx.allocBufferNoCopy(mf.bytes.ptr + su_sv_off, su_sv_sec_len)
        else
            try allocZeroBuffer(ctx, 64);
        errdefer su_sv_buf.deinit();

        const wt_buf = if (wt_sec_len >= page_size)
            try ctx.allocBufferNoCopy(mf.bytes.ptr + wt_off, wt_sec_len)
        else
            try allocZeroBuffer(ctx, 64);
        errdefer wt_buf.deinit();

        const rb_r_buf = try allocOrCopySlice(ctx, u8, rb_rates.items);
        errdefer rb_r_buf.deinit();
        const rb_w_buf = try allocOrCopySlice(ctx, u64, rb_woffs.items);
        errdefer rb_w_buf.deinit();

        return .{
            .hdr = hdr,
            .map = mf,
            .scales_buf = sc_buf,
            .su_sv_buf = su_sv_buf,
            .weights_buf = wt_buf,
            .rb_rates_buf = rb_r_buf,
            .rb_woffs_buf = rb_w_buf,
            .metas = metas,
            .r_offs = r_offs,
            .w_offs = w_offs,
        };
    }

    pub fn matrixAt(self: *const DenseShard, meta_idx: usize) Matrix {
        const m = &self.metas[meta_idx];
        return .{
            .words = self.weights_buf.view(@intCast(m.word_off * 4)),
            .scales = self.scales_buf.view(@as(usize, m.sc_off) * 2),
            .su = if (m.hasSu()) self.su_sv_buf.view(@as(usize, m.su_off) * 2) else null,
            .sv = if (m.hasSv()) self.su_sv_buf.view(@as(usize, m.sv_off) * 2) else null,
            .rb_rates = if (m.isPerRowblkRate()) self.rb_rates_buf.view(self.r_offs[meta_idx]) else null,
            .rb_woffs = if (m.isPerRowblkRate()) self.rb_woffs_buf.view(@as(usize, self.w_offs[meta_idx]) * 8) else null,
            .n = m.R,
            .k = m.C,
            .orig_n = m.effR(),
            .orig_k = m.effC(),
            .rate_x2 = @intCast(m.rate_x2),
            .flags = m.flags | (self.hdr.flags & flag_a8_hadamard),
            .su_off = if (m.hasSu()) m.su_off else no_vec,
        };
    }

    pub fn findByName(self: *const DenseShard, name: []const u8) ?Matrix {
        for (self.metas, 0..) |*m, mi| {
            if (std.mem.eql(u8, m.nameSlice(), name)) return self.matrixAt(mi);
        }
        return null;
    }

    pub fn deinit(self: *DenseShard, a: std.mem.Allocator) void {
        self.rb_woffs_buf.deinit();
        self.rb_rates_buf.deinit();
        self.weights_buf.deinit();
        self.su_sv_buf.deinit();
        self.scales_buf.deinit();
        a.free(self.w_offs);
        a.free(self.r_offs);
        a.free(self.metas);
        self.map.deinit();
    }
};

pub const MoeLayer = struct {
    layer_idx: u32,
    num_experts: u32,
    has_gate: bool,
    has_all_gates: bool,
    is_a8: bool,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    map: MappedFile,
    scales_buf: Buffer,
    su_sv_buf: Buffer,
    weights_buf: Buffer,
    rb_rates_buf: Buffer,
    rb_woffs_buf: Buffer,
    gate_descs_buf: ?Buffer = null,
    up_descs_buf: Buffer,
    down_descs_buf: Buffer,
    shared_gate: ?Matrix = null,
    shared_up: ?Matrix = null,
    shared_down: ?Matrix = null,

    fn makeSharedMatrix(
        info_opt: ?SharedTensorInfo,
        is_a8: bool,
        wt_buf: Buffer,
        sc_buf: Buffer,
        su_sv_buf: Buffer,
        rb_r_buf: Buffer,
        rb_w_buf: Buffer,
    ) ?Matrix {
        const info = info_opt orelse return null;
        const d = info.desc;
        const has_su = ((d.flags & flag_has_su) != 0) and (d.su_off != no_vec);
        const has_sv = ((d.flags & flag_has_sv) != 0) and (d.sv_off != no_vec);
        const is_mixed = (d.flags & flag_per_rowblk_rate) != 0;
        return .{
            .words = wt_buf.view(@intCast(d.word_off * 4)),
            .scales = sc_buf.view(@as(usize, d.sc_off) * 2),
            .su = if (has_su) su_sv_buf.view(@as(usize, d.su_off) * 2) else null,
            .sv = if (has_sv) su_sv_buf.view(@as(usize, d.sv_off) * 2) else null,
            .rb_rates = if (is_mixed) rb_r_buf.view(d.rb_rates_off) else null,
            .rb_woffs = if (is_mixed) rb_w_buf.view(@as(usize, d.rb_woffs_off) * 8) else null,
            .n = info.R,
            .k = info.C,
            .orig_n = info.orig_R,
            .orig_k = info.orig_C,
            .rate_x2 = @intCast(d.rate_x2),
            .flags = d.flags | (if (is_a8) flag_a8_hadamard else 0),
            .su_off = if (has_su) d.su_off else no_vec,
        };
    }

    pub fn deinit(self: *MoeLayer) void {
        if (self.gate_descs_buf) |b| b.deinit();
        self.down_descs_buf.deinit();
        self.up_descs_buf.deinit();
        self.rb_woffs_buf.deinit();
        self.rb_rates_buf.deinit();
        self.weights_buf.deinit();
        self.su_sv_buf.deinit();
        self.scales_buf.deinit();
        self.map.deinit();
    }
};

fn listTffp6Files(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
    const zdir = try a.dupeSentinel(u8, dir, 0);
    defer a.free(zdir);
    const dp = std.c.opendir(zdir.ptr) orelse return &.{};
    defer _ = std.c.closedir(dp);

    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |n| a.free(n);
        out.deinit(a);
    }

    while (std.c.readdir(dp)) |ent| {
        const name = ent.name[0..ent.namlen];
        if (std.mem.endsWith(u8, name, ".tffp6")) {
            try out.append(a, try a.dupe(u8, name));
        }
    }
    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

fn allocZeroBuffer(ctx: *mtl.Context, byte_len: usize) !Buffer {
    const buf = try ctx.allocBuffer(byte_len);
    @memset(buf.ptr[0..buf.len], 0);
    return buf;
}

pub fn allocOrCopySlice(ctx: *mtl.Context, comptime T: type, items: []const T) !Buffer {
    const byte_len = @max(@as(usize, 16), items.len * @sizeOf(T));
    const buf = try ctx.allocBuffer(byte_len);
    if (items.len > 0) {
        @memcpy(buf.ptr[0 .. items.len * @sizeOf(T)], std.mem.sliceAsBytes(items));
    } else {
        @memset(buf.ptr[0..byte_len], 0);
    }
    return buf;
}

pub const Store = struct {
    a: std.mem.Allocator,
    dummy_buf: Buffer,
    shards: std.ArrayList(DenseShard) = .empty,
    index: std.StringHashMapUnmanaged(DenseEntry) = .empty,
    moe_layers: std.AutoHashMapUnmanaged(u32, MoeLayer) = .empty,
    total_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) !?Store {
        return openWithOptions(a, ctx, dir, true);
    }

    pub fn openWithOptions(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8, verify_xxh: bool) !?Store {
        const names = try listTffp6Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) return null;

        const dummy_buf = try allocZeroBuffer(ctx, 64);
        errdefer dummy_buf.deinit();

        var store = Store{
            .a = a,
            .dummy_buf = dummy_buf,
        };
        errdefer store.deinit();

        for (names) |fname| {
            const path = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(path);
            const mf = (try MappedFile.map(a, path)) orelse continue;
            errdefer mf.deinit();

            if (parseMoeLayerFilename(fname)) |layer_idx| {
                const hdr = try validateTfp6Header(mf.bytes);
                const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(Tfp6TensorMeta);
                const metas = try a.alloc(Tfp6TensorMeta, hdr.num_tensors);
                defer a.free(metas);
                @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0..meta_bytes]);

                var parsed = try parseMoeShardMetas(a, &hdr, mf.bytes, metas, verify_xxh);
                defer parsed.deinit(a);

                const sc_off: usize = @intCast(hdr.off_scales);
                const sc_sec_len: usize = @intCast(hdr.off_su_sv - hdr.off_scales);
                const su_sv_off: usize = @intCast(hdr.off_su_sv);
                const su_sv_sec_len: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
                const wt_off: usize = @intCast(hdr.off_weights);
                const wt_sec_len: usize = mf.bytes.len - wt_off;

                const sc_buf = if (sc_sec_len >= page_size)
                    try ctx.allocBufferNoCopy(mf.bytes.ptr + sc_off, sc_sec_len)
                else
                    try allocZeroBuffer(ctx, 64);
                errdefer sc_buf.deinit();
                const su_sv_buf = if (su_sv_sec_len >= page_size)
                    try ctx.allocBufferNoCopy(mf.bytes.ptr + su_sv_off, su_sv_sec_len)
                else
                    try allocZeroBuffer(ctx, 64);
                errdefer su_sv_buf.deinit();
                const wt_buf = if (wt_sec_len >= page_size)
                    try ctx.allocBufferNoCopy(mf.bytes.ptr + wt_off, wt_sec_len)
                else
                    try allocZeroBuffer(ctx, 64);
                errdefer wt_buf.deinit();

                const rb_r_buf = try allocOrCopySlice(ctx, u8, parsed.rb_rates);
                errdefer rb_r_buf.deinit();
                const rb_w_buf = try allocOrCopySlice(ctx, u64, parsed.rb_woffs);
                errdefer rb_w_buf.deinit();
                const up_d_buf = try allocOrCopySlice(ctx, ExpertDesc, parsed.up_descs);
                errdefer up_d_buf.deinit();
                const dn_d_buf = try allocOrCopySlice(ctx, ExpertDesc, parsed.down_descs);
                errdefer dn_d_buf.deinit();
                const gt_d_buf: ?Buffer = if (parsed.gate_descs) |gd| try allocOrCopySlice(ctx, ExpertDesc, gd) else null;
                errdefer if (gt_d_buf) |b| b.deinit();

                const gop = try store.moe_layers.getOrPut(a, layer_idx);
                if (gop.found_existing) return error.Tfq6DuplicateLayer;
                gop.value_ptr.* = .{
                    .layer_idx = layer_idx,
                    .num_experts = parsed.num_experts,
                    .has_gate = parsed.has_gate,
                    .has_all_gates = parsed.has_all_gates,
                    .is_a8 = parsed.is_a8,
                    .hidden_size = parsed.hidden_size,
                    .padded_hidden = parsed.padded_hidden,
                    .moe_inter = parsed.moe_inter,
                    .padded_inter = parsed.padded_inter,
                    .map = mf,
                    .scales_buf = sc_buf,
                    .su_sv_buf = su_sv_buf,
                    .weights_buf = wt_buf,
                    .rb_rates_buf = rb_r_buf,
                    .rb_woffs_buf = rb_w_buf,
                    .gate_descs_buf = gt_d_buf,
                    .up_descs_buf = up_d_buf,
                    .down_descs_buf = dn_d_buf,
                    .shared_gate = MoeLayer.makeSharedMatrix(parsed.shared_gate, parsed.is_a8, wt_buf, sc_buf, su_sv_buf, rb_r_buf, rb_w_buf),
                    .shared_up = MoeLayer.makeSharedMatrix(parsed.shared_up, parsed.is_a8, wt_buf, sc_buf, su_sv_buf, rb_r_buf, rb_w_buf),
                    .shared_down = MoeLayer.makeSharedMatrix(parsed.shared_down, parsed.is_a8, wt_buf, sc_buf, su_sv_buf, rb_r_buf, rb_w_buf),
                };
                store.total_bytes += mf.bytes.len;
            } else {
                var sh = try DenseShard.openMapped(a, ctx, mf, verify_xxh);
                errdefer sh.deinit(a);
                const si = store.shards.items.len;
                const sh_len = sh.map.bytes.len;
                try store.shards.append(a, sh);
                store.total_bytes += sh_len;

                for (store.shards.items[si].metas, 0..) |*m, mi| {
                    const key = canonicalModule(m.nameSlice());
                    const gop = try store.index.getOrPut(a, key);
                    if (gop.found_existing) return error.Tfq6DuplicateTensor;
                    gop.value_ptr.* = .{
                        .shard_idx = si,
                        .meta_idx = mi,
                        .rb_rates_off = store.shards.items[si].r_offs[mi],
                        .rb_woffs_off = store.shards.items[si].w_offs[mi],
                    };
                }
            }
        }

        if (store.shards.items.len == 0 and store.moe_layers.count() == 0) {
            store.deinit();
            return null;
        }
        return store;
    }

    pub fn find(self: *const Store, module: []const u8, expected_n: usize, expected_k: usize) ?Matrix {
        const key = canonicalModule(module);
        const e = self.index.get(key) orelse return null;
        const sh = &self.shards.items[e.shard_idx];
        const m = &sh.metas[e.meta_idx];
        const eff_r = m.effR();
        const eff_c = m.effC();
        if (!((eff_r == expected_n and eff_c == expected_k) or (m.R == expected_n and m.C == expected_k))) {
            return null;
        }
        return sh.matrixAt(e.meta_idx);
    }

    pub fn findMoeLayer(self: *const Store, layer_idx: usize) ?*const MoeLayer {
        return self.moe_layers.getPtr(@intCast(layer_idx));
    }

    pub fn dummyRef(self: *const Store) BufferRef {
        return self.dummy_buf.view(0);
    }

    pub fn deinit(self: *Store) void {
        self.index.deinit(self.a);
        for (self.shards.items) |*sh| sh.deinit(self.a);
        self.shards.deinit(self.a);
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| ml.deinit();
        self.moe_layers.deinit(self.a);
        self.dummy_buf.deinit();
    }
};

// ============================================================================
// Normative Unit Tests & Live Metal GPU Verification
// ============================================================================
test "TFP6 normative 10-rate pure-ALU IH-4 SWAR tile vectors (FORMAT_V6.md §8)" {
    const TileVec = struct {
        rate_x2: u32,
        words: []const u32,
        first8_states: [8]u32,
        last8_states: [8]u32,
        max_abs_i8: i32,
        tile_i8_xxh64: u64,
        tile_f32_xxh64: u64,
        tile_sum_i64: i64,
        tile_l2_i64: i64,
    };

    const vecs = [_]TileVec{
        .{
            .rate_x2 = 3,
            .words = &.{ 0xdbfa27b5, 0xddfee48f, 0x3cfa8610, 0x9ccbaca2, 0xf6a1b10a, 0xf1115a90, 0xf774d7f6, 0xae7aff1b, 0xe43303c2, 0xb4afdf01, 0x68a0e9ae, 0x0a1e0beb },
            .first8_states = .{ 169654, 110015, 225256, 260647, 166381, 162653, 186231, 122366 },
            .last8_states = .{ 141370, 134810, 239288, 110090, 230023, 41440, 30767, 134123 },
            .max_abs_i8 = 24,
            .tile_i8_xxh64 = 0xd0e43863801faa1a,
            .tile_f32_xxh64 = 0x2c1a95457ccb9352,
            .tile_sum_i64 = 193,
            .tile_l2_i64 = 18097,
        },
        .{
            .rate_x2 = 4,
            .words = &.{ 0xa445b598, 0x7fd76471, 0x83c7d229, 0x319e27c3, 0xbd5820d4, 0xbaf7c0b3, 0x9ed2c2d1, 0x08b49a2c, 0xd1c15ff4, 0xa236244e, 0x775d9bba, 0x09b03c39, 0x10253fe3, 0xfb4a6017, 0x859bdcb7, 0xfe416621 },
            .first8_states = .{ 154276, 173125, 17845, 112024, 104575, 32727, 251748, 222321 },
            .last8_states = .{ 6021, 230811, 105436, 253111, 47102, 261697, 147814, 91681 },
            .max_abs_i8 = 27,
            .tile_i8_xxh64 = 0x632d0560c2e052fd,
            .tile_f32_xxh64 = 0x9f5150fa8bc7c47d,
            .tile_sum_i64 = -184,
            .tile_l2_i64 = 22046,
        },
        .{
            .rate_x2 = 5,
            .words = &.{ 0x074e9496, 0x30123e25, 0x4d76b1e6, 0x798b3772, 0x3877a9b0, 0x9cd90ab0, 0xefeb31ab, 0x161feeb3, 0x3f5fa116, 0x422bd41d, 0x549362eb, 0x44592a2f, 0xd45b5780, 0x7f5cbbf4, 0x3cba8668, 0x24c58815, 0x1dcda988, 0x388f7f0f, 0xfa427cff, 0xd8f1ce6e },
            .first8_states = .{ 169601, 106612, 7482, 216724, 238885, 84323, 153792, 143378 },
            .last8_states = .{ 74968, 79406, 101293, 191300, 184598, 17810, 91304, 76335 },
            .max_abs_i8 = 31,
            .tile_i8_xxh64 = 0xf0ef198420730ece,
            .tile_f32_xxh64 = 0x5df70337a0ed911c,
            .tile_sum_i64 = 456,
            .tile_l2_i64 = 27344,
        },
        .{
            .rate_x2 = 6,
            .words = &.{ 0xb4471ee9, 0x1e221489, 0x6beba640, 0x2ef8611b, 0xa6d06ccd, 0x9120f0f2, 0xaabca900, 0x68f99f48, 0xa4d6d4b6, 0xc5a75ba7, 0xd43004b4, 0x6f7a945b, 0xfabd95f3, 0xae279a1c, 0x6dcfffc7, 0xcc4aae6b, 0xf06fae1d, 0xe2b644ba, 0x319a0392, 0xae89d05e, 0x2ceb7fb4, 0xe852fa26, 0xc1170d66, 0x47df48a3 },
            .first8_states = .{ 154292, 177223, 18206, 204521, 190750, 73250, 139796, 136329 },
            .last8_states = .{ 138349, 28111, 118783, 262087, 247756, 248906, 19118, 175723 },
            .max_abs_i8 = 28,
            .tile_i8_xxh64 = 0x619b50de978e9d4f,
            .tile_f32_xxh64 = 0xd490ecb920eb62b7,
            .tile_sum_i64 = 198,
            .tile_l2_i64 = 26922,
        },
        .{
            .rate_x2 = 7,
            .words = &.{ 0x53f1fa36, 0xd6228bc0, 0xef0d2938, 0x509a2d78, 0x1984caf0, 0xcf897755, 0x2f5328fe, 0x8f157028, 0x9ed0ce83, 0x41f9d273, 0xb8d0b091, 0x0eeb24b2, 0x18d274c6, 0x07e29357, 0xd87ed945, 0xc5dfd366, 0x0a8adb6c, 0x4093c896, 0x4c04e191, 0x19190418, 0xe4f60995, 0x98d00fbb, 0x47f0b52f, 0xe9dc3852, 0x4b24eb53, 0xa4d3e556, 0x5b07b8e8, 0xb4406f89 },
            .first8_states = .{ 169620, 107839, 85959, 258554, 32397, 238445, 56152, 185890 },
            .last8_states = .{ 144428, 68361, 180804, 37134, 17338, 61106, 240786, 206002 },
            .max_abs_i8 = 32,
            .tile_i8_xxh64 = 0x76e00733b9d5b629,
            .tile_f32_xxh64 = 0x20514d0bfb8c629a,
            .tile_sum_i64 = -245,
            .tile_l2_i64 = 36037,
        },
        .{
            .rate_x2 = 8,
            .words = &.{ 0x7782a325, 0xc022a3ef, 0xa0449390, 0x8bc35607, 0x7cfafa40, 0xf9bebf45, 0x4c87b8c1, 0x00d76532, 0x0c8ef153, 0xc392382d, 0xca01eafa, 0xa77cdfbc, 0x690901e0, 0x79d2f118, 0xe0d0b3b0, 0xcbb885d9, 0x6cb7370a, 0x7df14c37, 0x011050b1, 0x1c8b09c6, 0xd3b0f0df, 0x9555dfb7, 0xc09a9a7d, 0x0ce0b910, 0xdea2e8b7, 0x843cef14, 0x002e7e49, 0x62fafd4a, 0x1cb647d8, 0xa10d9037, 0xb3216695, 0xf98de9ea },
            .first8_states = .{ 154231, 161666, 230051, 172837, 206272, 114722, 8867, 173039 },
            .last8_states = .{ 71904, 57552, 53427, 46000, 241867, 52152, 243845, 34265 },
            .max_abs_i8 = 57,
            .tile_i8_xxh64 = 0xf293aee177a99b73,
            .tile_f32_xxh64 = 0xa3db5ebca10dc6ed,
            .tile_sum_i64 = 290,
            .tile_l2_i64 = 129888,
        },
        .{
            .rate_x2 = 9,
            .words = &.{ 0x4f666a14, 0x1cbf1059, 0x9485c71a, 0x9c2bba72, 0x0699b9d0, 0x4df06e07, 0x840ffa56, 0xa382bfec, 0xf27fca7c, 0x106a447f, 0x718cea84, 0x499f1068, 0x4c983c93, 0xcf8dfc1e, 0x880866b1, 0x4b9d385b, 0x6d8dba76, 0x476bfd6e, 0x36b5030c, 0x7c4037d3, 0x97838ad1, 0x08b84efb, 0xbdb28795, 0x4c616ade, 0x6ae701da, 0xf8b21237, 0x256991d1, 0xf97facb5, 0x1523d50a, 0x2b1ac477, 0xc8c6bf73, 0x2fefe9de, 0x09f89a0d, 0x04240b10, 0xb2072374, 0x15c53c48 },
            .first8_states = .{ 169619, 107766, 81305, 222826, 105093, 172353, 20594, 7359 },
            .last8_states = .{ 25402, 52904, 240145, 164937, 70247, 39409, 162881, 200808 },
            .max_abs_i8 = 91,
            .tile_i8_xxh64 = 0xe572febc9769556f,
            .tile_f32_xxh64 = 0x7c48c7f0433c7584,
            .tile_sum_i64 = 418,
            .tile_l2_i64 = 336630,
        },
        .{
            .rate_x2 = 10,
            .words = &.{ 0xf3d362fa, 0x5c391937, 0xf647e489, 0xd19c9c66, 0x29d781ec, 0xdb39f605, 0xb28f4e10, 0x7875ec04, 0x44d9e596, 0x41269e47, 0xcf0dcf4f, 0x09b2b668, 0xa9da53d2, 0x4e769d09, 0x0ff403c1, 0xe14aa404, 0x4ca088de, 0xb1f65195, 0x232410ec, 0x6fcdb06b, 0xb28a564a, 0xcbb8e8f6, 0x118c76a6, 0x9d5cafc4, 0xd3ea7f21, 0x120b1fad, 0xbc994a43, 0x8f935c5c, 0x03e41626, 0xf70e80d8, 0x09c547d8, 0x42240435, 0xc1e15f74, 0x3b34dd2e, 0xd5fdd4de, 0x11e598a1, 0x1495cdce, 0x133b3a6b, 0xf72624c1, 0x36fd6b68 },
            .first8_states = .{ 154355, 193491, 250722, 221946, 195164, 154681, 14617, 71991 },
            .last8_states = .{ 67855, 69620, 259075, 961, 246241, 123210, 84644, 173060 },
            .max_abs_i8 = 98,
            .tile_i8_xxh64 = 0x7dcda53dc34f9998,
            .tile_f32_xxh64 = 0x92697e32f9f652b1,
            .tile_sum_i64 = -216,
            .tile_l2_i64 = 297804,
        },
        .{
            .rate_x2 = 11,
            .words = &.{ 0x033a9234, 0x79e8d21a, 0xc9549156, 0xaf4107a7, 0x610de283, 0x46519fa7, 0xa67a4233, 0x5cce1404, 0xdc94e0f6, 0x53e4d2bf, 0xf3e8e726, 0xce74492f, 0xc7358bd0, 0xc70d2402, 0x7356d02c, 0x63891854, 0xff6c14bf, 0x26abf88b, 0xb3d56a1e, 0x520f4473, 0x76dc7438, 0x75b00f25, 0x4eb3b2aa, 0x8a3939eb, 0x8bd9526f, 0x2d221013, 0x0152abc7, 0xe78633a1, 0x837b2b08, 0x1e7be240, 0x94d0b36b, 0x519d83fe, 0x115b60bc, 0xcbfdfa18, 0xcb56197f, 0x6b5849d7, 0x88656aa9, 0xc6304295, 0xb5faa0e0, 0xec2cbb82, 0x58843d98, 0x5a676447, 0xb9e9b4f7, 0x49f3897c },
            .first8_states = .{ 169600, 106547, 3306, 211602, 173197, 74567, 53735, 31208 },
            .last8_states = .{ 64057, 167538, 236699, 206542, 111517, 59204, 119076, 18735 },
            .max_abs_i8 = 82,
            .tile_i8_xxh64 = 0xf9d089906c549e06,
            .tile_f32_xxh64 = 0x3ee4c34913140a6f,
            .tile_sum_i64 = -18,
            .tile_l2_i64 = 248248,
        },
        .{
            .rate_x2 = 12,
            .words = &.{ 0x764cf0ff, 0x1669d4ee, 0x2a759be9, 0x26bf20e2, 0x61280e12, 0xf0520417, 0x3bfdaf1b, 0x14fe0de2, 0xe250b837, 0x2e21cf9c, 0xdb0400c4, 0x07a7e4b7, 0x6a7d501b, 0x0b08aa0c, 0x014c276f, 0x3fe5770e, 0x0687004f, 0xd7b11da2, 0x813de913, 0xff0dcea9, 0x7fc1e42a, 0xa4dabf49, 0x7f1540c9, 0x23dcd0c1, 0x9c3bc16d, 0xe606de1b, 0x927568ef, 0x592008c6, 0x937cb9eb, 0xfc6ea3fb, 0x7d900dec, 0x4bd64337, 0x8b5856b9, 0x60ba2d74, 0x3803245b, 0xf3396378, 0xf478b758, 0xb237da3e, 0x522e5980, 0xe7aa4eb9, 0x3f37180d, 0xe0c418d6, 0x78660ed7, 0x989825fe, 0x092e5a08, 0x32d3aaf5, 0xf51c10fe, 0x40043f91 },
            .first8_states = .{ 154230, 161356, 150768, 61695, 65302, 202345, 158164, 120046 },
            .last8_states = .{ 134145, 332, 85031, 10095, 225087, 212965, 255351, 96014 },
            .max_abs_i8 = 106,
            .tile_i8_xxh64 = 0x570ce70ee3303ac1,
            .tile_f32_xxh64 = 0x178debab5176a94d,
            .tile_sum_i64 = 303,
            .tile_l2_i64 = 281189,
        },
    };

    for (vecs) |tv| {
        var tile_i8: [256]i8 = undefined;
        var states: [64]u32 = undefined;
        try decodeTileI8Cpu(tv.words, tv.rate_x2, &tile_i8, &states);
        try std.testing.expectEqualSlices(u32, &tv.first8_states, states[0..8]);
        try std.testing.expectEqualSlices(u32, &tv.last8_states, states[56..64]);

        var max_abs: i32 = 0;
        var sum_i64: i64 = 0;
        var l2_i64: i64 = 0;
        var tile_f32: [256]f32 = undefined;
        const unit = rate_specs[tv.rate_x2].unitF32();
        for (tile_i8, 0..) |wv, i| {
            const v: i32 = @intCast(wv);
            const av = if (v < 0) -v else v;
            if (av > max_abs) max_abs = av;
            sum_i64 += v;
            l2_i64 += @as(i64, v) * @as(i64, v);
            tile_f32[i] = @as(f32, @floatFromInt(v)) * unit;
        }
        try std.testing.expectEqual(tv.max_abs_i8, max_abs);
        try std.testing.expectEqual(tv.tile_sum_i64, sum_i64);
        try std.testing.expectEqual(tv.tile_l2_i64, l2_i64);
        try std.testing.expectEqual(tv.tile_i8_xxh64, xxh64(std.mem.sliceAsBytes(&tile_i8), 0));
        try std.testing.expectEqual(tv.tile_f32_xxh64, hashF32Slice(&tile_f32));
    }
}

test "TFP6 header, rowblk_meta, XXH64, and mandatory fault rejection (FORMAT_V6.md §6)" {
    const alloc = std.testing.allocator;
    const R: u32 = 384; // nbr = 3 (odd -> 5 zero pad bytes)
    const C: u32 = 256; // nbc = 2
    const nbr: u32 = R / 128;
    const nbc: u32 = C / 128;
    const rates = [3]u8{ 3, 8, 12 }; // 1.5, 4.0, 6.0 bpw
    var bm_raw: [64]u8 = @splat(0xAA);
    const total_words = try writeRowblkMeta(&rates, nbr, nbc, &bm_raw);
    const bm_len: usize = @intCast(rowblkMetaBytes(nbr));
    try std.testing.expectEqual(@as(u64, 5), rowblkMetaPadBytes(nbr));

    const off_meta: u64 = 64;
    const off_scales: u64 = page_size;
    const off_su_sv: u64 = 2 * page_size;
    const su_sv_bytes: u64 = (@as(u64, C) + @as(u64, R)) * 2;
    const bm_off: u64 = alignUp8(off_su_sv + su_sv_bytes);
    const off_weights: u64 = 3 * page_size;
    const total_len: usize = @intCast(off_weights + align16K(@intCast(total_words * 4)));

    const buf = try alloc.alloc(u8, total_len);
    defer alloc.free(buf);
    @memset(buf, 0);

    var prng = std.Random.DefaultPrng.init(0x7F60_2026);
    const rand = prng.random();
    const sc_ptr: [*]u16 = @ptrCast(@alignCast(buf.ptr + off_scales));
    for (0..nbr * nbc) |i| sc_ptr[i] = @bitCast(@as(f16, @floatCast(0.05 + 0.01 * @as(f32, @floatFromInt(i)))));
    const susv_ptr: [*]u16 = @ptrCast(@alignCast(buf.ptr + off_su_sv));
    for (0..C + R) |i| susv_ptr[i] = @bitCast(@as(f16, @floatCast(0.8 + 0.001 * @as(f32, @floatFromInt(i % 128)))));
    @memcpy(buf[@intCast(bm_off)..][0..bm_len], bm_raw[0..bm_len]);
    const w_ptr: [*]u32 = @ptrCast(@alignCast(buf.ptr + off_weights));
    for (0..@as(usize, @intCast(total_words))) |i| w_ptr[i] = rand.int(u32);
    const w_xxh = xxh64(buf[@intCast(off_weights)..][0..@intCast(total_words * 4)], 0);

    var hdr = Tfp6Header{
        .magic = magic_tfp6,
        .version = format_version,
        .num_tensors = 1,
        .flags = flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = nbr * nbc,
        .total_weight_words = total_words,
    };
    @memcpy(buf[0..@sizeOf(Tfp6Header)], std.mem.asBytes(&hdr));

    var meta = std.mem.zeroes(Tfp6TensorMeta);
    @memcpy(meta.name[0.."layers.0.mlp.down_proj".len], "layers.0.mlp.down_proj");
    meta.R = R;
    meta.C = C;
    meta.orig_R = 300;
    meta.orig_C = 200;
    meta.rate_x2 = 0;
    meta.flags = flag_has_su | flag_has_sv | flag_per_rowblk_rate | flag_a8_hadamard;
    meta.sc_off = 0;
    meta.su_off = 0;
    meta.sv_off = C;
    meta.snr_db = 24.5;
    meta.word_off = 0;
    meta.word_count = total_words;
    meta.weight_xxh64 = w_xxh;
    meta.block_meta_off = bm_off;
    @memcpy(buf[@intCast(off_meta)..][0..@sizeOf(Tfp6TensorMeta)], std.mem.asBytes(&meta));

    const parsed_hdr = try validateTfp6Header(buf);
    const max_susv = try validateShardMetaTable(&parsed_hdr, (&meta)[0..1]);
    var out_r: [3]u8 = undefined;
    var out_w: [4]u64 = undefined;
    try validateTfp6TensorMeta(&parsed_hdr, buf, max_susv, &meta, true, &out_r, &out_w);
    try std.testing.expectEqualSlices(u8, &rates, &out_r);

    // Fault 1: bad XXH64 checksum
    buf[@intCast(off_weights)] ^= 1;
    try std.testing.expectError(error.Tfq6ChecksumMismatch, validateTfp6TensorMeta(&parsed_hdr, buf, max_susv, &meta, true, null, null));
    buf[@intCast(off_weights)] ^= 1;

    // Fault 2: non-zero padding byte in block_meta
    buf[@intCast(bm_off + nbr)] = 1;
    try std.testing.expectError(error.Tfq6BadRowblkMeta, validateTfp6TensorMeta(&parsed_hdr, buf, max_susv, &meta, true, null, null));
    buf[@intCast(bm_off + nbr)] = 0;

    // Fault 3: non-finite binary16 scale (NaN = 0x7E00)
    const saved_sc = sc_ptr[0];
    sc_ptr[0] = 0x7E00;
    try std.testing.expectError(error.Tfq6NonFiniteHalf, validateTfp6TensorMeta(&parsed_hdr, buf, max_susv, &meta, true, null, null));
    sc_ptr[0] = saved_sc;

    // Fault 4: unknown header flag bit
    hdr.flags = 0x10;
    @memcpy(buf[0..@sizeOf(Tfp6Header)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Tfq6BadFlags, validateTfp6Header(buf));

    // Fault 5: wrong magic / version
    hdr.flags = flag_a8_hadamard;
    hdr.version = 5;
    @memcpy(buf[0..@sizeOf(Tfp6Header)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Tfq6BadVersion, validateTfp6Header(buf));
}

test "TFP6 MoE filename and shared-su 2-proj + 3-proj + shared expert parsing" {
    try std.testing.expectEqual(@as(?u32, 1), parseMoeLayerFilename("moe_L01.tffp6"));
    try std.testing.expectEqual(@as(?u32, 63), parseMoeLayerFilename("moe_L63.tffp6"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeLayerFilename("moe_L01.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeLayerFilename("tfq6-00001-of-00008.tffp6"));

    const alloc = std.testing.allocator;
    const H: u32 = 128;
    const I: u32 = 128;

    // Synthetic mixed MoE shard: e000.{gate,up,down} (shared su_off=0), e001.{up,down} (2-proj), shared.{gate,up,down}
    const specs = [_]struct { name: []const u8, r2: u32, su: u32 }{
        .{ .name = "e000.gate", .r2 = 9, .su = 0 },
        .{ .name = "e000.up", .r2 = 9, .su = 0 }, // shared su_off with e000.gate!
        .{ .name = "e000.down", .r2 = 9, .su = 128 },
        .{ .name = "e001.up", .r2 = 6, .su = 256 },
        .{ .name = "e001.down", .r2 = 6, .su = 384 },
        .{ .name = "shared.gate", .r2 = 10, .su = 512 },
        .{ .name = "shared.up", .r2 = 10, .su = 512 }, // shared su_off with shared.gate!
        .{ .name = "shared.down", .r2 = 10, .su = 640 },
    };
    var metas: [specs.len]Tfp6TensorMeta = undefined;
    var w_cur: u64 = 0;
    for (specs, 0..) |sp, idx| {
        var m = std.mem.zeroes(Tfp6TensorMeta);
        @memcpy(m.name[0..sp.name.len], sp.name);
        m.R = if (std.mem.endsWith(u8, sp.name, ".down")) H else I;
        m.C = if (std.mem.endsWith(u8, sp.name, ".down")) I else H;
        m.orig_R = m.R;
        m.orig_C = m.C;
        m.rate_x2 = sp.r2;
        m.flags = flag_has_su | flag_has_sv;
        m.sc_off = @intCast(idx);
        m.su_off = sp.su;
        m.sv_off = 768 + @as(u32, @intCast(idx)) * 128;
        m.snr_db = 25.0;
        m.word_off = w_cur;
        m.word_count = tensorU32Words(m.R, m.C, sp.r2);
        w_cur += m.word_count;
        metas[idx] = m;
    }

    const off_weights: u64 = 3 * page_size;
    const total_len: usize = @intCast(off_weights + align16K(@intCast(w_cur * 4)));
    const buf = try alloc.alloc(u8, total_len);
    defer alloc.free(buf);
    @memset(buf, 0);

    for (&metas) |*m| {
        const w_start: usize = @intCast(off_weights + m.word_off * 4);
        m.weight_xxh64 = xxh64(buf[w_start..][0..@intCast(m.word_count * 4)], 0);
    }

    const hdr = Tfp6Header{
        .magic = magic_tfp6,
        .version = format_version,
        .num_tensors = specs.len,
        .flags = 0,
        .off_meta = 64,
        .off_scales = page_size,
        .off_su_sv = 2 * page_size,
        .off_weights = off_weights,
        .total_scale_halfs = specs.len,
        .total_weight_words = w_cur,
    };

    var parsed = try parseMoeShardMetas(alloc, &hdr, buf, &metas, true);
    defer parsed.deinit(alloc);
    try std.testing.expectEqual(@as(u32, 2), parsed.num_experts);
    try std.testing.expect(parsed.has_gate);
    try std.testing.expect(!parsed.has_all_gates);
    try std.testing.expectEqual(parsed.gate_descs.?[0].su_off, parsed.up_descs[0].su_off);
    try std.testing.expect(parsed.shared_gate != null and parsed.shared_up != null and parsed.shared_down != null);
    try std.testing.expectEqual(parsed.shared_gate.?.desc.su_off, parsed.shared_up.?.desc.su_off);
}


fn testF32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

fn testBf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn testCosMaxAbs(a: []const f32, b: []const f32) struct { cos: f64, max_abs: f32, bit_diffs: usize } {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var max_abs: f32 = 0.0;
    var diffs: usize = 0;
    for (a, b) |x, y| {
        const dx: f64 = @floatCast(x);
        const dy: f64 = @floatCast(y);
        dot += dx * dy;
        na += dx * dx;
        nb += dy * dy;
        const d = @abs(x - y);
        if (d > max_abs) max_abs = d;
        const ux: u32 = @bitCast(x);
        const uy: u32 = @bitCast(y);
        if (ux != uy) diffs += 1;
    }
    const denom = @sqrt(na * nb);
    return .{
        .cos = if (denom > 0.0) dot / denom else 1.0,
        .max_abs = max_abs,
        .bit_diffs = diffs,
    };
}

fn buildSynthShardBytes(
    a: std.mem.Allocator,
    seed: u64,
    R: u32,
    C: u32,
    orig_R: u32,
    orig_C: u32,
    rb_rates_in: []const u8,
    is_mixed: bool,
    flags: u32,
) ![]u8 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const nbr: usize = R / 128;
    const nbc: usize = C / 128;
    std.debug.assert(rb_rates_in.len == nbr);

    var total_words: u64 = 0;
    for (rb_rates_in) |r2| {
        total_words += rowblkU32Words(C, r2);
    }

    const su_count: usize = if ((flags & flag_has_su) != 0) C else 0;
    const sv_count: usize = if ((flags & flag_has_sv) != 0) R else 0;
    const bmeta_pad: usize = @intCast(rowblkMetaPadBytes(@intCast(nbr)));
    const bmeta_bytes: usize = if (is_mixed) @intCast(rowblkMetaBytes(@intCast(nbr))) else 0;

    const off_meta: u64 = 64;
    const off_scales: u64 = align16K(64 + @sizeOf(Tfp6TensorMeta));
    const off_su_sv: u64 = off_scales + align16K(@max(@as(usize, 1), nbr * nbc) * 2);
    const bmeta_off_rel: usize = align64((su_count + sv_count) * 2);
    const susv_sec_len: usize = align16K(@max(@as(usize, 1), bmeta_off_rel + bmeta_bytes));
    const off_weights: u64 = off_su_sv + susv_sec_len;
    const wt_sec_len: usize = align16K(@intCast(@max(@as(u64, 1), total_words) * 4));
    const total_len: usize = @intCast(off_weights + wt_sec_len);

    const buf = try a.alloc(u8, total_len);
    errdefer a.free(buf);
    @memset(buf, 0);

    // Scales in [0.05, 0.25]
    const sc_base: usize = @intCast(off_scales);
    for (0..nbr * nbc) |i| {
        const sv_f: f32 = 0.05 + rand.float(f32) * 0.20;
        const hbits: u16 = @bitCast(@as(f16, @floatCast(sv_f)));
        std.mem.writeInt(u16, buf[sc_base + i * 2 ..][0..2], hbits, .little);
    }

    // su / sv in ±1 or [0.7, 1.3]
    const susv_base: usize = @intCast(off_su_sv);
    for (0..su_count) |i| {
        const sgn: f32 = if ((rand.int(u8) & 1) != 0) 1.0 else -1.0;
        const hbits: u16 = @bitCast(@as(f16, @floatCast(sgn * (0.75 + rand.float(f32) * 0.5))));
        std.mem.writeInt(u16, buf[susv_base + i * 2 ..][0..2], hbits, .little);
    }
    for (0..sv_count) |i| {
        const sgn: f32 = if ((rand.int(u8) & 1) != 0) 1.0 else -1.0;
        const hbits: u16 = @bitCast(@as(f16, @floatCast(sgn * (0.75 + rand.float(f32) * 0.5))));
        std.mem.writeInt(u16, buf[susv_base + (su_count + i) * 2 ..][0..2], hbits, .little);
    }

    // Per-rowblk block_meta if mixed
    if (is_mixed) {
        const bm_pos = susv_base + bmeta_off_rel;
        @memcpy(buf[bm_pos..][0..nbr], rb_rates_in);
        const woffs_pos = bm_pos + nbr + bmeta_pad;
        var cur: u64 = 0;
        for (0..nbr) |br| {
            std.mem.writeInt(u64, buf[woffs_pos + br * 8 ..][0..8], cur, .little);
            cur += rowblkU32Words(C, rb_rates_in[br]);
        }
        std.mem.writeInt(u64, buf[woffs_pos + nbr * 8 ..][0..8], cur, .little);
    }

    // Random weight words
    const wt_base: usize = @intCast(off_weights);
    for (0..@as(usize, @intCast(total_words))) |wi| {
        std.mem.writeInt(u32, buf[wt_base + wi * 4 ..][0..4], rand.int(u32), .little);
    }
    const w_xxh = xxh64(buf[wt_base..][0..@intCast(total_words * 4)], 0);

    var meta = std.mem.zeroes(Tfp6TensorMeta);
    const tname = "synth.weight";
    @memcpy(meta.name[0..tname.len], tname);
    meta.R = R;
    meta.C = C;
    meta.orig_R = orig_R;
    meta.orig_C = orig_C;
    meta.rate_x2 = if (is_mixed) 0 else rb_rates_in[0];
    meta.flags = flags | (if (is_mixed) flag_per_rowblk_rate else 0);
    meta.sc_off = 0;
    meta.su_off = if ((flags & flag_has_su) != 0) 0 else no_vec;
    meta.sv_off = if ((flags & flag_has_sv) != 0) @intCast(su_count) else no_vec;
    meta.snr_db = 24.0;
    meta.word_off = 0;
    meta.word_count = total_words;
    meta.weight_xxh64 = w_xxh;
    meta.block_meta_off = if (is_mixed) off_su_sv + bmeta_off_rel else 0;

    const hdr = Tfp6Header{
        .magic = magic_tfp6,
        .version = format_version,
        .num_tensors = 1,
        .flags = flags & flag_a8_hadamard,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = nbr * nbc,
        .total_weight_words = total_words,
    };

    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[64..][0..@sizeOf(Tfp6TensorMeta)], std.mem.asBytes(&meta));
    return buf;
}

fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

test "Metal GPU live verification: TFQ6 dense all 10 rates + mixed rowblk + su/sv + Metal 4 NAX vs Metal 3.1 + 0 bit diffs" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib_m31 = try ctx.compileSource(shaders.tfq6, .fast);
    defer lib_m31.deinit();
    const lib_m4_opt: ?mtl.Library = ctx.compileSourceM4(shaders.tfq6, .fast) catch null;
    defer if (lib_m4_opt) |l4| l4.deinit();
    if (ctx.isMetal4()) try std.testing.expect(lib_m4_opt != null);

    const p_deq = try ctx.makePipeline(lib_m31, "tfq6_dequant_f32");
    defer p_deq.deinit();
    const p_fx_a16 = try ctx.makePipeline(lib_m31, "tfq6_fwht128_x_a16_f32");
    defer p_fx_a16.deinit();
    const p_fx_a8 = try ctx.makePipeline(lib_m31, "tfq6_fwht128_x_a8_f32");
    defer p_fx_a8.deinit();

    const p_m1_a16 = try ctx.makePipeline(lib_m31, "tfq6_decode_m1_a16_f32");
    defer p_m1_a16.deinit();
    const p_mtp_a16 = try ctx.makePipeline(lib_m31, "tfq6_decode_mtp_a16_f32");
    defer p_mtp_a16.deinit();

    const p_m1_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_decode_m1_a8_f32");
    defer p_m1_a8_m31.deinit();
    const p_mtp_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_decode_mtp_a8_f32");
    defer p_mtp_a8_m31.deinit();
    const p_pre_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_prefill_a8_f32");
    defer p_pre_a8_m31.deinit();

    const p_mtp_a8_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_decode_mtp_a8_f32") else null;
    defer if (p_mtp_a8_m4) |p| p.deinit();
    const p_pre_a8_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_prefill_a8_f32") else null;
    defer if (p_pre_a8_m4) |p| p.deinit();
    const p_pre_a8_r6_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_prefill_a8_f32_r6") else null;
    defer if (p_pre_a8_r6_m4) |p| p.deinit();
    const p_m1_a8_r6: mtl.Pipeline = try ctx.makePipeline(lib_m31, "tfq6_decode_m1_a8_f32_r6");
    defer p_m1_a8_r6.deinit();

    const alloc = std.testing.allocator;
    const dummy = try allocZeroBuffer(&ctx, 64);
    defer dummy.deinit();

    // Case A: Mixed 10-rowblock tensor exercising ALL 10 rates (3..12) + su + sv + unpadded dims + A8
    {
        const R: u32 = 1280;
        const C: u32 = 256;
        const orig_R: u32 = 1213;
        const orig_C: u32 = 200;
        const rates = [_]u8{ 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        const shard_bytes = try buildSynthShardBytes(
            alloc,
            0x7F06_A110_5EED,
            R,
            C,
            orig_R,
            orig_C,
            &rates,
            true,
            flag_has_su | flag_has_sv | flag_a8_hadamard,
        );
        defer alloc.free(shard_bytes);

        const hdr = try validateTfp6Header(shard_bytes);
        var meta: Tfp6TensorMeta = undefined;
        @memcpy(std.mem.asBytes(&meta), shard_bytes[64..][0..@sizeOf(Tfp6TensorMeta)]);
        var rb_r: [10]u8 = undefined;
        var rb_o: [11]u64 = undefined;
        const max_susv_end = try validateShardMetaTable(&hdr, (&meta)[0..1]);
        try validateTfp6TensorMeta(&hdr, shard_bytes, max_susv_end, &meta, true, &rb_r, &rb_o);

        // Upload sections to Metal buffers
        const b_w = try ctx.allocBuffer(@intCast(meta.word_count * 4));
        defer b_w.deinit();
        @memcpy(b_w.ptr[0..@intCast(meta.word_count * 4)], shard_bytes[@intCast(hdr.off_weights)..][0..@intCast(meta.word_count * 4)]);
        const sc_bytes = @as(usize, R / 128) * (C / 128) * 2;
        const b_sc = try ctx.allocBuffer(sc_bytes);
        defer b_sc.deinit();
        @memcpy(b_sc.ptr[0..sc_bytes], shard_bytes[@intCast(hdr.off_scales)..][0..sc_bytes]);
        const b_su = try ctx.allocBuffer(@as(usize, C) * 2);
        defer b_su.deinit();
        @memcpy(b_su.ptr[0 .. @as(usize, C) * 2], shard_bytes[@intCast(hdr.off_su_sv + @as(u64, meta.su_off) * 2)..][0 .. @as(usize, C) * 2]);
        const b_sv = try ctx.allocBuffer(@as(usize, R) * 2);
        defer b_sv.deinit();
        @memcpy(b_sv.ptr[0 .. @as(usize, R) * 2], shard_bytes[@intCast(hdr.off_su_sv + @as(u64, meta.sv_off) * 2)..][0 .. @as(usize, R) * 2]);
        const b_rbr = try allocOrCopySlice(&ctx, u8, &rb_r);
        defer b_rbr.deinit();
        const b_rbo = try allocOrCopySlice(&ctx, u64, &rb_o);
        defer b_rbo.deinit();

        // 1. Dequant parity across all 10 rates
        const w_cpu = try alloc.alloc(f32, @as(usize, orig_R) * orig_C);
        defer alloc.free(w_cpu);
        try dequantMatrixF32Cpu(alloc, &hdr, shard_bytes, &meta, &rb_r, &rb_o, w_cpu);

        const b_wout = try ctx.allocBuffer(@as(usize, orig_R) * orig_C * 4);
        defer b_wout.deinit();
        {
            const p_dp = DenseParams{
                .rows = 1,
                .n = R,
                .k = C,
                .orig_n = orig_R,
                .orig_k = orig_C,
                .ldx = orig_C,
                .ldo = orig_C,
                .rate_x2 = 0,
                .has_su = 1,
                .has_sv = 1,
                .is_mixed = 1,
                .add_res = 0,
            };
            ctx.commitResidency();
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_deq);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_su, 0, 2);
            enc.setBuffer(b_sv, 0, 3);
            enc.setBuffer(b_rbr, 0, 4);
            enc.setBuffer(b_rbo, 0, 5);
            enc.setBuffer(b_wout, 0, 6);
            enc.setValue(p_dp, 7);
            enc.dispatchGroups(.{ .width = R / 128, .height = C / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }
        const deq_stat = testCosMaxAbs(w_cpu, b_wout.slice(f32, @as(usize, orig_R) * orig_C));
        try std.testing.expect(deq_stat.cos >= 0.99999999);
        try std.testing.expect(deq_stat.max_abs <= 1e-5);

        // 2. GEMM parity across M = 1, 4, 16, 65 (A16 + A8 Metal 4 NAX + A8 Metal 3.1)
        const M_max: u32 = 65;
        const b_x = try ctx.allocBuffer(@as(usize, M_max) * orig_C * 4);
        defer b_x.deinit();
        const x_sl = b_x.slice(f32, @as(usize, M_max) * orig_C);
        var prng = std.Random.DefaultPrng.init(0xC0FFEE_1234);
        const rand = prng.random();
        for (x_sl) |*xv| xv.* = (rand.float(f32) * 2.0 - 1.0) * 1.5;

        const y_a16_cpu = try alloc.alloc(f32, @as(usize, M_max) * orig_R);
        defer alloc.free(y_a16_cpu);
        try gemmA16RefCpu(alloc, &hdr, shard_bytes, &meta, &rb_r, &rb_o, x_sl, M_max, y_a16_cpu);

        const y_a8_cpu = try alloc.alloc(f32, @as(usize, M_max) * orig_R);
        defer alloc.free(y_a8_cpu);
        try gemmA8RefCpu(alloc, &hdr, shard_bytes, &meta, &rb_r, &rb_o, x_sl, M_max, y_a8_cpu);

        const b_xrot = try ctx.allocBuffer(@as(usize, M_max) * C * 4);
        defer b_xrot.deinit();
        const b_xi8 = try ctx.allocBuffer(@as(usize, M_max) * C);
        defer b_xi8.deinit();
        const b_xsc = try ctx.allocBuffer(@as(usize, M_max) * (C / 128) * 4);
        defer b_xsc.deinit();

        const b_y_a16_m1 = try ctx.allocBuffer(@as(usize, orig_R) * 4);
        defer b_y_a16_m1.deinit();
        const b_y_a16_m4 = try ctx.allocBuffer(@as(usize, 4) * orig_R * 4);
        defer b_y_a16_m4.deinit();
        const b_y_a16_m65 = try ctx.allocBuffer(@as(usize, M_max) * orig_R * 4);
        defer b_y_a16_m65.deinit();

        const b_y_a8_m1 = try ctx.allocBuffer(@as(usize, orig_R) * 4);
        defer b_y_a8_m1.deinit();
        const b_y_a8_m4_m31 = try ctx.allocBuffer(@as(usize, 4) * orig_R * 4);
        defer b_y_a8_m4_m31.deinit();
        const b_y_a8_m65_m31 = try ctx.allocBuffer(@as(usize, M_max) * orig_R * 4);
        defer b_y_a8_m65_m31.deinit();
        const b_y_a8_m4_m4 = try ctx.allocBuffer(@as(usize, 4) * orig_R * 4);
        defer b_y_a8_m4_m4.deinit();
        const b_y_a8_m65_m4 = try ctx.allocBuffer(@as(usize, M_max) * orig_R * 4);
        defer b_y_a8_m65_m4.deinit();

        const dp65 = DenseParams{
            .rows = M_max,
            .n = R,
            .k = C,
            .orig_n = orig_R,
            .orig_k = orig_C,
            .ldx = orig_C,
            .ldo = orig_R,
            .rate_x2 = 0,
            .has_su = 1,
            .has_sv = 1,
            .is_mixed = 1,
            .add_res = 0,
        };
        var dp1 = dp65;
        dp1.rows = 1;
        var dp4 = dp65;
        dp4.rows = 4;

        ctx.commitResidency();
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // Pre-rotate X for A16 and A8
        enc.setPipeline(p_fx_a16);
        enc.setBuffer(b_x, 0, 0);
        enc.setBuffer(b_su, 0, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setValue(dp65, 3);
        enc.dispatchGroups(.{ .width = C / 128, .height = M_max, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        enc.setPipeline(p_fx_a8);
        enc.setBuffer(b_x, 0, 0);
        enc.setBuffer(b_su, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setValue(dp65, 4);
        enc.dispatchGroups(.{ .width = C / 128, .height = M_max, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        // A16 M=1, M=4, M=65
        enc.setPipeline(p_m1_a16);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setBuffer(b_y_a16_m1, 0, 3);
        enc.setBuffer(b_sv, 0, 4);
        enc.setBuffer(b_rbr, 0, 5);
        enc.setBuffer(b_rbo, 0, 6);
        enc.setValue(dp1, 7);
        enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_mtp_a16);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setBuffer(b_y_a16_m4, 0, 3);
        enc.setBuffer(b_sv, 0, 4);
        enc.setBuffer(b_rbr, 0, 5);
        enc.setBuffer(b_rbo, 0, 6);
        enc.setValue(dp4, 7);
        enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_mtp_a16);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setBuffer(b_y_a16_m65, 0, 3);
        enc.setBuffer(b_sv, 0, 4);
        enc.setBuffer(b_rbr, 0, 5);
        enc.setBuffer(b_rbo, 0, 6);
        enc.setValue(dp65, 7);
        enc.dispatchGroups(.{ .width = R / 128, .height = (M_max + 7) / 8, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // A8 Metal 3.1 M=1, M=4, M=65
        enc.setPipeline(p_m1_a8_m31);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_y_a8_m1, 0, 4);
        enc.setBuffer(b_sv, 0, 5);
        enc.setBuffer(b_rbr, 0, 6);
        enc.setBuffer(b_rbo, 0, 7);
        enc.setValue(dp1, 8);
        enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_mtp_a8_m31);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_y_a8_m4_m31, 0, 4);
        enc.setBuffer(b_sv, 0, 5);
        enc.setBuffer(b_rbr, 0, 6);
        enc.setBuffer(b_rbo, 0, 7);
        enc.setValue(dp4, 8);
        enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_pre_a8_m31);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_y_a8_m65_m31, 0, 4);
        enc.setBuffer(b_sv, 0, 5);
        enc.setBuffer(b_rbr, 0, 6);
        enc.setBuffer(b_rbo, 0, 7);
        enc.setValue(dp65, 8);
        enc.dispatchGroups(.{ .width = R / 128, .height = (M_max + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // A8 Metal 4 NAX M=4 & M=65
        if (p_mtp_a8_m4) |pm4| {
            enc.setPipeline(pm4);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_xi8, 0, 2);
            enc.setBuffer(b_xsc, 0, 3);
            enc.setBuffer(b_y_a8_m4_m4, 0, 4);
            enc.setBuffer(b_sv, 0, 5);
            enc.setBuffer(b_rbr, 0, 6);
            enc.setBuffer(b_rbo, 0, 7);
            enc.setValue(dp4, 8);
            enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        if (p_pre_a8_m4) |pp4| {
            enc.setPipeline(pp4);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_xi8, 0, 2);
            enc.setBuffer(b_xsc, 0, 3);
            enc.setBuffer(b_y_a8_m65_m4, 0, 4);
            enc.setBuffer(b_sv, 0, 5);
            enc.setBuffer(b_rbr, 0, 6);
            enc.setBuffer(b_rbo, 0, 7);
            enc.setValue(dp65, 8);
            enc.dispatchGroups(.{ .width = R / 128, .height = (M_max + 63) / 64, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Check A16 parity & 0 bit diffs M=1 vs M=4[0] vs M=65[0]
        const ya16_m1 = b_y_a16_m1.slice(f32, orig_R);
        const ya16_m4 = b_y_a16_m4.slice(f32, 4 * orig_R);
        const ya16_m65 = b_y_a16_m65.slice(f32, @as(usize, M_max) * orig_R);
        const s_a16_cpu = testCosMaxAbs(y_a16_cpu, ya16_m65);
        try std.testing.expect(s_a16_cpu.cos >= 0.99999999);
        try std.testing.expect(s_a16_cpu.max_abs <= 1e-4);
        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(ya16_m1, ya16_m4[0..orig_R]).bit_diffs);
        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(ya16_m1, ya16_m65[0..orig_R]).bit_diffs);

        // Check A8 Metal 3.1 parity & 0 bit diffs M=1 vs M=4 vs M=65
        const ya8_m1 = b_y_a8_m1.slice(f32, orig_R);
        const ya8_m4_31 = b_y_a8_m4_m31.slice(f32, 4 * orig_R);
        const ya8_m65_31 = b_y_a8_m65_m31.slice(f32, @as(usize, M_max) * orig_R);
        const s_a8_cpu = testCosMaxAbs(y_a8_cpu, ya8_m65_31);
        try std.testing.expect(s_a8_cpu.cos >= 0.99999999);
        try std.testing.expect(s_a8_cpu.max_abs <= 1e-5);
        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(ya8_m1, ya8_m4_31[0..orig_R]).bit_diffs);
        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(ya8_m1, ya8_m65_31[0..orig_R]).bit_diffs);

        // Check Metal 4 NAX matches Metal 3.1 with 0 bit diffs & CPU ref <= 1e-5!
        if (p_mtp_a8_m4 != null and p_pre_a8_m4 != null) {
            const ya8_m4_4 = b_y_a8_m4_m4.slice(f32, 4 * orig_R);
            const ya8_m65_4 = b_y_a8_m65_m4.slice(f32, @as(usize, M_max) * orig_R);
            try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(ya8_m4_31, ya8_m4_4).bit_diffs);
            try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(ya8_m65_31, ya8_m65_4).bit_diffs);
            const s_m4 = testCosMaxAbs(y_a8_cpu, ya8_m65_4);
            try std.testing.expect(s_m4.max_abs <= 1e-5);
        }
    }

    // Case B: Uniform r2=6 specialized `_r6` Metal 4 NAX prefill vs M=1 `_r6` + add_res=1
    if (p_pre_a8_r6_m4) |pp6| {
        const R: u32 = 256;
        const C: u32 = 256;
        const M: u32 = 64;
        const rates = [_]u8{ 6, 6 };
        const shard_bytes = try buildSynthShardBytes(alloc, 0x6666_7777, R, C, R, C, &rates, false, flag_a8_hadamard);
        defer alloc.free(shard_bytes);
        const hdr = try validateTfp6Header(shard_bytes);
        var meta: Tfp6TensorMeta = undefined;
        @memcpy(std.mem.asBytes(&meta), shard_bytes[64..][0..@sizeOf(Tfp6TensorMeta)]);

        const b_w = try ctx.allocBuffer(@intCast(meta.word_count * 4));
        defer b_w.deinit();
        @memcpy(b_w.ptr[0..@intCast(meta.word_count * 4)], shard_bytes[@intCast(hdr.off_weights)..][0..@intCast(meta.word_count * 4)]);
        const b_sc = try ctx.allocBuffer(8);
        defer b_sc.deinit();
        @memcpy(b_sc.ptr[0..8], shard_bytes[@intCast(hdr.off_scales)..][0..8]);
        const b_x = try ctx.allocBuffer(@as(usize, M) * C * 4);
        defer b_x.deinit();
        const x_sl = b_x.slice(f32, @as(usize, M) * C);
        for (x_sl, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13);
        const b_xi8 = try ctx.allocBuffer(@as(usize, M) * C);
        defer b_xi8.deinit();
        const b_xsc = try ctx.allocBuffer(@as(usize, M) * (C / 128) * 4);
        defer b_xsc.deinit();
        const b_y1 = try ctx.allocBuffer(@as(usize, R) * 4);
        defer b_y1.deinit();
        const b_y64 = try ctx.allocBuffer(@as(usize, M) * R * 4);
        defer b_y64.deinit();
        // Seed output with residual 0.25f to verify add_res=1
        for (b_y1.slice(f32, R)) |*v| v.* = 0.25;
        for (b_y64.slice(f32, @as(usize, M) * R)) |*v| v.* = 0.25;

        const dp64 = DenseParams{
            .rows = M,
            .n = R,
            .k = C,
            .orig_n = R,
            .orig_k = C,
            .ldx = C,
            .ldo = R,
            .rate_x2 = 6,
            .has_su = 0,
            .has_sv = 0,
            .is_mixed = 0,
            .add_res = 1,
        };
        var dp1 = dp64;
        dp1.rows = 1;

        ctx.commitResidency();
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(p_fx_a8);
        enc.setBuffer(b_x, 0, 0);
        enc.setBuffer(dummy, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setValue(dp64, 4);
        enc.dispatchGroups(.{ .width = C / 128, .height = M, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_m1_a8_r6);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_y1, 0, 4);
        enc.setBuffer(dummy, 0, 5);
        enc.setBuffer(dummy, 0, 6);
        enc.setBuffer(dummy, 0, 7);
        enc.setValue(dp1, 8);
        enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(pp6);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_y64, 0, 4);
        enc.setBuffer(dummy, 0, 5);
        enc.setBuffer(dummy, 0, 6);
        enc.setBuffer(dummy, 0, 7);
        enc.setValue(dp64, 8);
        enc.dispatchGroups(.{ .width = R / 128, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.end();
        cb.commit();
        try ctx.waitIdle();

        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(b_y1.slice(f32, R), b_y64.slice(f32, @as(usize, M) * R)[0..R]).bit_diffs);
    }
}

test "Metal GPU live verification: TFQ6 fused RMSNorm + residual + su + FWHT-128 + A8 quant" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.tfq6, .fast);
    defer lib.deinit();
    const p_rn_a8 = try ctx.makePipeline(lib, "tfq6_rmsnorm_fwht128_a8");
    defer p_rn_a8.deinit();
    const p_rn_a16 = try ctx.makePipeline(lib, "tfq6_rmsnorm_fwht128_a16");
    defer p_rn_a16.deinit();
    const p_fx_a8 = try ctx.makePipeline(lib, "tfq6_fwht128_x_a8_bf16");
    defer p_fx_a8.deinit();
    const p_fx_a16 = try ctx.makePipeline(lib, "tfq6_fwht128_x_a16_bf16");
    defer p_fx_a16.deinit();

    const M: u32 = 8;
    const orig_K: u32 = 200;
    const K: u32 = 256;
    const eps: f32 = 1e-6;

    const b_h = try ctx.allocBuffer(@as(usize, M) * orig_K * 2);
    defer b_h.deinit();
    const b_h_a16 = try ctx.allocBuffer(@as(usize, M) * orig_K * 2);
    defer b_h_a16.deinit();
    const b_delta = try ctx.allocBuffer(@as(usize, M) * orig_K * 2);
    defer b_delta.deinit();
    const b_nw = try ctx.allocBuffer(@as(usize, orig_K) * 2);
    defer b_nw.deinit();
    const b_su = try ctx.allocBuffer(@as(usize, K) * 2);
    defer b_su.deinit();
    const b_normed = try ctx.allocBuffer(@as(usize, M) * orig_K * 2);
    defer b_normed.deinit();
    const b_normed_a16 = try ctx.allocBuffer(@as(usize, M) * orig_K * 2);
    defer b_normed_a16.deinit();

    const b_xi8_fused = try ctx.allocBuffer(@as(usize, M) * K);
    defer b_xi8_fused.deinit();
    const b_xsc_fused = try ctx.allocBuffer(@as(usize, M) * (K / 128) * 4);
    defer b_xsc_fused.deinit();
    const b_xi8_ref = try ctx.allocBuffer(@as(usize, M) * K);
    defer b_xi8_ref.deinit();
    const b_xsc_ref = try ctx.allocBuffer(@as(usize, M) * (K / 128) * 4);
    defer b_xsc_ref.deinit();

    const b_xrot_fused = try ctx.allocBuffer(@as(usize, M) * K * 4);
    defer b_xrot_fused.deinit();
    const b_xrot_ref = try ctx.allocBuffer(@as(usize, M) * K * 4);
    defer b_xrot_ref.deinit();

    var prng = std.Random.DefaultPrng.init(0x908A_F05E);
    const rand = prng.random();
    for (b_h.slice(u16, @as(usize, M) * orig_K), b_h_a16.slice(u16, @as(usize, M) * orig_K)) |*a, *b| {
        const bf = testF32ToBf16((rand.float(f32) * 2.0 - 1.0) * 1.2);
        a.* = bf;
        b.* = bf;
    }
    for (b_delta.slice(u16, @as(usize, M) * orig_K)) |*v| v.* = testF32ToBf16((rand.float(f32) * 2.0 - 1.0) * 0.4);
    for (b_nw.slice(u16, orig_K)) |*v| v.* = testF32ToBf16(0.8 + rand.float(f32) * 0.4);
    for (b_su.slice(u16, K)) |*v| {
        const sgn: f32 = if ((rand.int(u8) & 1) != 0) 1.0 else -1.0;
        v.* = @bitCast(@as(f16, @floatCast(sgn)));
    }

    const rp = RmsNormParams{
        .rows = M,
        .k = K,
        .orig_k = orig_K,
        .ldx = orig_K,
        .has_su = 1,
        .has_res = 1,
        .write_normed = 1,
        .round_norm_bf16 = 1,
        .k_off = 0,
        .eps = eps,
    };
    const dp = DenseParams{
        .rows = M,
        .n = 128,
        .k = K,
        .orig_n = 128,
        .orig_k = orig_K,
        .ldx = orig_K,
        .ldo = 128,
        .rate_x2 = 6,
        .has_su = 1,
        .has_sv = 0,
        .is_mixed = 0,
        .add_res = 0,
    };

    ctx.commitResidency();
    const cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(p_rn_a8);
    enc.setBuffer(b_h, 0, 0);
    enc.setBuffer(b_delta, 0, 1);
    enc.setBuffer(b_nw, 0, 2);
    enc.setBuffer(b_su, 0, 3);
    enc.setBuffer(b_normed, 0, 4);
    enc.setBuffer(b_xi8_fused, 0, 5);
    enc.setBuffer(b_xsc_fused, 0, 6);
    enc.setValue(rp, 7);
    enc.dispatchGroups(.{ .width = M, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.setPipeline(p_rn_a16);
    enc.setBuffer(b_h_a16, 0, 0);
    enc.setBuffer(b_delta, 0, 1);
    enc.setBuffer(b_nw, 0, 2);
    enc.setBuffer(b_su, 0, 3);
    enc.setBuffer(b_normed_a16, 0, 4);
    enc.setBuffer(b_xrot_fused, 0, 5);
    enc.setValue(rp, 6);
    enc.dispatchGroups(.{ .width = M, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // Run standalone fwht128_x on the BF16 normed output -> must match fused BIT-EXACT!
    enc.setPipeline(p_fx_a8);
    enc.setBuffer(b_normed, 0, 0);
    enc.setBuffer(b_su, 0, 1);
    enc.setBuffer(b_xi8_ref, 0, 2);
    enc.setBuffer(b_xsc_ref, 0, 3);
    enc.setValue(dp, 4);
    enc.dispatchGroups(.{ .width = K / 128, .height = M, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.setPipeline(p_fx_a16);
    enc.setBuffer(b_normed_a16, 0, 0);
    enc.setBuffer(b_su, 0, 1);
    enc.setBuffer(b_xrot_ref, 0, 2);
    enc.setValue(dp, 3);
    enc.dispatchGroups(.{ .width = K / 128, .height = M, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    try std.testing.expectEqualSlices(u16, b_h.slice(u16, @as(usize, M) * orig_K), b_h_a16.slice(u16, @as(usize, M) * orig_K));
    try std.testing.expectEqualSlices(u16, b_normed.slice(u16, @as(usize, M) * orig_K), b_normed_a16.slice(u16, @as(usize, M) * orig_K));
    try std.testing.expectEqualSlices(i8, b_xi8_ref.slice(i8, @as(usize, M) * K), b_xi8_fused.slice(i8, @as(usize, M) * K));
    try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(b_xsc_ref.slice(f32, @as(usize, M) * (K / 128)), b_xsc_fused.slice(f32, @as(usize, M) * (K / 128))).bit_diffs);
    try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(b_xrot_ref.slice(f32, @as(usize, M) * K), b_xrot_fused.slice(f32, @as(usize, M) * K)).bit_diffs);
}

test "Metal GPU live verification: TFQ6 2-proj Ergo & 3-proj SwiGLU MoE (0 bit diffs solo vs batched + A8 M4 NAX vs M3.1)" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib_m31 = try ctx.compileSource(shaders.tfq6, .fast);
    defer lib_m31.deinit();
    const lib_m4_opt: ?mtl.Library = ctx.compileSourceM4(shaders.tfq6, .fast) catch null;
    defer if (lib_m4_opt) |l4| l4.deinit();
    if (ctx.isMetal4()) try std.testing.expect(lib_m4_opt != null);

    const p_bucket = try ctx.makePipeline(lib_m31, "tfq6_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_up_solo = try ctx.makePipeline(lib_m31, "tfq6_moe_up_relu2_bf16");
    defer p_up_solo.deinit();
    const p_gu_solo = try ctx.makePipeline(lib_m31, "tfq6_moe_gate_up_silu_bf16");
    defer p_gu_solo.deinit();
    const p_dn_f32_solo = try ctx.makePipeline(lib_m31, "tfq6_moe_down_f32");
    defer p_dn_f32_solo.deinit();
    const p_dn_bf16_solo = try ctx.makePipeline(lib_m31, "tfq6_moe_down_bf16");
    defer p_dn_bf16_solo.deinit();

    const p_up_bat = try ctx.makePipeline(lib_m31, "tfq6_moe_up_relu2_batched");
    defer p_up_bat.deinit();
    const p_gu_bat = try ctx.makePipeline(lib_m31, "tfq6_moe_gu_swiglu_batched");
    defer p_gu_bat.deinit();
    const p_dn_bat_f32 = try ctx.makePipeline(lib_m31, "tfq6_moe_down_batched");
    defer p_dn_bat_f32.deinit();
    const p_dn_bat_bf16 = try ctx.makePipeline(lib_m31, "tfq6_moe_down_batched_bf16");
    defer p_dn_bat_bf16.deinit();

    const p_up_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_moe_up_relu2_batched_a8");
    defer p_up_a8_m31.deinit();
    const p_gu_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_moe_gu_swiglu_batched_a8");
    defer p_gu_a8_m31.deinit();
    const p_dn_a8_f32_m31 = try ctx.makePipeline(lib_m31, "tfq6_moe_down_batched_a8");
    defer p_dn_a8_f32_m31.deinit();
    const p_dn_a8_bf16_m31 = try ctx.makePipeline(lib_m31, "tfq6_moe_down_batched_a8_bf16");
    defer p_dn_a8_bf16_m31.deinit();

    const p_up_a8_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_moe_up_relu2_batched_a8") else null;
    defer if (p_up_a8_m4) |p| p.deinit();
    const p_gu_a8_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_moe_gu_swiglu_batched_a8") else null;
    defer if (p_gu_a8_m4) |p| p.deinit();
    const p_dn_a8_f32_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_moe_down_batched_a8") else null;
    defer if (p_dn_a8_f32_m4) |p| p.deinit();
    const p_dn_a8_bf16_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_moe_down_batched_a8_bf16") else null;
    defer if (p_dn_a8_bf16_m4) |p| p.deinit();

    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7F06_0E00_BA7C);
    const rand = prng.random();

    // 12 experts covering all 10 uniform rates (3..12) + mixed per-rowblk (e=10) + empty expert (e=11),
    // unpadded orig_H=240 (pad 256), orig_I=244 (pad 256), shared su_off on even experts, distinct su_off on odd experts!
    const E: u32 = 12;
    const top_k: u32 = 4;
    const orig_H: u32 = 240;
    const pad_H: u32 = 256;
    const orig_I: u32 = 244;
    const pad_I: u32 = 256;
    const n_rb_H: u32 = pad_H / 128;
    const n_rb_I: u32 = pad_I / 128;
    const max_M: u32 = 32;

    var w_list: std.ArrayList(u32) = .empty;
    defer w_list.deinit(alloc);
    var sc_list: std.ArrayList(u16) = .empty;
    defer sc_list.deinit(alloc);
    var susv_list: std.ArrayList(u16) = .empty;
    defer susv_list.deinit(alloc);
    var rb_rates: std.ArrayList(u8) = .empty;
    defer rb_rates.deinit(alloc);
    var rb_woffs: std.ArrayList(u64) = .empty;
    defer rb_woffs.deinit(alloc);

    var gate_descs: [E]ExpertDesc = undefined;
    var up_descs: [E]ExpertDesc = undefined;
    var dn_descs: [E]ExpertDesc = undefined;

    const addExpertProj = struct {
        fn call(
            a: std.mem.Allocator,
            rnd: std.Random,
            wl: *std.ArrayList(u32),
            scl: *std.ArrayList(u16),
            ssv: *std.ArrayList(u16),
            rbr: *std.ArrayList(u8),
            rbo: *std.ArrayList(u64),
            R: u32,
            C: u32,
            r2_0: u8,
            r2_1: u8,
            is_mixed: bool,
            has_su: bool,
            reuse_su_off: ?u32,
            has_sv: bool,
        ) !ExpertDesc {
            const nbr: u32 = R / 128;
            const nbc: u32 = C / 128;
            const w_off: u64 = wl.items.len;
            const sc_off: u32 = @intCast(scl.items.len);
            for (0..nbr * nbc) |_| {
                const sv_f: f32 = 0.05 + rnd.float(f32) * 0.15;
                try scl.append(a, @bitCast(@as(f16, @floatCast(sv_f))));
            }
            const su_off: u32 = if (!has_su) no_vec else if (reuse_su_off) |ro| ro else blk: {
                const o: u32 = @intCast(ssv.items.len);
                for (0..C) |_| {
                    const sgn: f32 = if ((rnd.int(u8) & 1) != 0) 1.0 else -1.0;
                    try ssv.append(a, @bitCast(@as(f16, @floatCast(sgn))));
                }
                break :blk o;
            };
            const sv_off: u32 = if (!has_sv) no_vec else blk: {
                const o: u32 = @intCast(ssv.items.len);
                for (0..R) |_| {
                    const sgn: f32 = if ((rnd.int(u8) & 1) != 0) 1.0 else -1.0;
                    try ssv.append(a, @bitCast(@as(f16, @floatCast(sgn))));
                }
                break :blk o;
            };

            var r_off: u32 = 0;
            var o_off: u32 = 0;
            const rates = [2]u8{ r2_0, r2_1 };
            if (is_mixed) {
                r_off = @intCast(rbr.items.len);
                o_off = @intCast(rbo.items.len);
                var cur: u64 = 0;
                for (0..nbr) |br| {
                    try rbr.append(a, rates[br]);
                    try rbo.append(a, cur);
                    const nw = rowblkU32Words(C, rates[br]);
                    cur += nw;
                    for (0..@as(usize, @intCast(nw))) |_| try wl.append(a, rnd.int(u32));
                }
                try rbo.append(a, cur);
            } else {
                const nw = tensorU32Words(R, C, r2_0);
                for (0..@as(usize, @intCast(nw))) |_| try wl.append(a, rnd.int(u32));
            }
            return .{
                .word_off = w_off,
                .sc_off = sc_off,
                .su_off = su_off,
                .sv_off = sv_off,
                .rate_x2 = if (is_mixed) 0 else r2_0,
                .flags = (if (has_su) flag_has_su else 0) | (if (has_sv) flag_has_sv else 0) | (if (is_mixed) flag_per_rowblk_rate else 0) | flag_a8_hadamard,
                .rb_rates_off = r_off,
                .rb_woffs_off = o_off,
            };
        }
    }.call;

    for (0..E) |e| {
        const is_mixed = (e == 10);
        const r2_0: u8 = if (e < 10) @intCast(3 + e) else if (e == 10) 4 else 6;
        const r2_1: u8 = if (is_mixed) 11 else r2_0;
        const has_su = (e % 3) != 0;
        const has_sv = (e % 2) == 0;
        const share_gu_su = has_su and ((e % 2) == 0);
        gate_descs[e] = try addExpertProj(alloc, rand, &w_list, &sc_list, &susv_list, &rb_rates, &rb_woffs, pad_I, pad_H, r2_0, r2_1, is_mixed, has_su, null, has_sv);
        up_descs[e] = try addExpertProj(alloc, rand, &w_list, &sc_list, &susv_list, &rb_rates, &rb_woffs, pad_I, pad_H, r2_0, r2_1, is_mixed, has_su, if (share_gu_su) gate_descs[e].su_off else null, has_sv);
        dn_descs[e] = try addExpertProj(alloc, rand, &w_list, &sc_list, &susv_list, &rb_rates, &rb_woffs, pad_H, pad_I, r2_0, r2_1, is_mixed, has_su, null, has_sv);
    }

    const b_w = try allocOrCopySlice(&ctx, u32, w_list.items);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, sc_list.items);
    defer b_sc.deinit();
    const b_susv = try allocOrCopySlice(&ctx, u16, susv_list.items);
    defer b_susv.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, rb_rates.items);
    defer b_rbr.deinit();
    const b_rbo = try allocOrCopySlice(&ctx, u64, rb_woffs.items);
    defer b_rbo.deinit();
    const b_gd = try allocOrCopySlice(&ctx, ExpertDesc, &gate_descs);
    defer b_gd.deinit();
    const b_ud = try allocOrCopySlice(&ctx, ExpertDesc, &up_descs);
    defer b_ud.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &dn_descs);
    defer b_dd.deinit();

    const b_x = try ctx.allocBuffer(@as(usize, max_M) * orig_H * 2);
    defer b_x.deinit();
    for (b_x.slice(u16, @as(usize, max_M) * orig_H)) |*v| v.* = testF32ToBf16((rand.float(f32) * 2.0 - 1.0) * 1.2);

    const b_inds = try ctx.allocBuffer(@as(usize, max_M) * top_k * 4);
    defer b_inds.deinit();
    const b_tiles = try ctx.allocBuffer(moeMaxTilesUsize(max_M, top_k, E) * @sizeOf(MoeTile));
    defer b_tiles.deinit();
    const b_buckets = try ctx.allocBuffer(@as(usize, max_M) * top_k * 4);
    defer b_buckets.deinit();

    const act_len: usize = @as(usize, max_M) * top_k * orig_I;
    const out_len: usize = @as(usize, max_M) * top_k * orig_H;
    const b_act_solo = try ctx.allocBuffer(act_len * 2);
    defer b_act_solo.deinit();
    const b_act_bat = try ctx.allocBuffer(act_len * 2);
    defer b_act_bat.deinit();
    const b_act_a8_31 = try ctx.allocBuffer(act_len * 2);
    defer b_act_a8_31.deinit();
    const b_act_a8_4 = try ctx.allocBuffer(act_len * 2);
    defer b_act_a8_4.deinit();

    const b_y_f32_solo = try ctx.allocBuffer(out_len * 4);
    defer b_y_f32_solo.deinit();
    const b_y_f32_bat = try ctx.allocBuffer(out_len * 4);
    defer b_y_f32_bat.deinit();
    const b_y_f32_a8_31 = try ctx.allocBuffer(out_len * 4);
    defer b_y_f32_a8_31.deinit();
    const b_y_f32_a8_4 = try ctx.allocBuffer(out_len * 4);
    defer b_y_f32_a8_4.deinit();

    const b_y_bf16_solo = try ctx.allocBuffer(out_len * 2);
    defer b_y_bf16_solo.deinit();
    const b_y_bf16_bat = try ctx.allocBuffer(out_len * 2);
    defer b_y_bf16_bat.deinit();
    const b_y_bf16_a8_31 = try ctx.allocBuffer(out_len * 2);
    defer b_y_bf16_a8_31.deinit();
    const b_y_bf16_a8_4 = try ctx.allocBuffer(out_len * 2);
    defer b_y_bf16_a8_4.deinit();

    const ms = [_]u32{ 16, 21, 32 };
    for (ms) |M| {
        const inds = b_inds.slice(u32, @as(usize, M) * top_k);
        // Skewed routing leaving expert 11 empty and forcing >16 tokens onto expert 0!
        for (0..M) |r| {
            inds[r * top_k + 0] = 0;
            inds[r * top_k + 1] = @intCast((r % 10) + 1);
            inds[r * top_k + 2] = @intCast(((r * 3 + 2) % 10) + 1);
            inds[r * top_k + 3] = 10; // mixed-rate expert
        }
        const max_tiles = moeMaxTiles(M, top_k, E);
        const up_p = MoeParams{ .rows = M, .top_k = top_k, .n = pad_I, .k = pad_H, .orig_n = orig_I, .orig_k = orig_H, .add_res = 0, .eps = 1e-6 };
        const dn_p = MoeParams{ .rows = M, .top_k = top_k, .n = pad_H, .k = pad_I, .orig_n = orig_H, .orig_k = orig_I, .add_res = 0, .eps = 1e-6 };

        // ---- 1. 2-proj Ergo MoE (up_relu2 + down_f32) ----
        {
            ctx.commitResidency();
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_bucket);
            enc.setBuffer(b_inds, 0, 0);
            enc.setBuffer(b_tiles, 0, 1);
            enc.setBuffer(b_buckets, 0, 2);
            enc.setValue(MoeBucketParams{ .rows = M, .top_k = top_k, .n_experts = E }, 3);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // Solo A16
            enc.setPipeline(p_up_solo);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_ud, 0, 5);
            enc.setBuffer(b_x, 0, 6);
            enc.setBuffer(b_inds, 0, 7);
            enc.setBuffer(b_act_solo, 0, 8);
            enc.setValue(up_p, 9);
            enc.dispatchGroups(.{ .width = n_rb_I, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });

            // Batched A16
            enc.setPipeline(p_up_bat);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_ud, 0, 5);
            enc.setBuffer(b_x, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_buckets, 0, 8);
            enc.setBuffer(b_act_bat, 0, 9);
            enc.setValue(up_p, 10);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // Batched A8 M3.1 & M4 NAX
            enc.setPipeline(p_up_a8_m31);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_ud, 0, 5);
            enc.setBuffer(b_x, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_buckets, 0, 8);
            enc.setBuffer(b_act_a8_31, 0, 9);
            enc.setValue(up_p, 10);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (p_up_a8_m4) |p4| {
                enc.setPipeline(p4);
                enc.setBuffer(b_w, 0, 0);
                enc.setBuffer(b_sc, 0, 1);
                enc.setBuffer(b_susv, 0, 2);
                enc.setBuffer(b_rbr, 0, 3);
                enc.setBuffer(b_rbo, 0, 4);
                enc.setBuffer(b_ud, 0, 5);
                enc.setBuffer(b_x, 0, 6);
                enc.setBuffer(b_tiles, 0, 7);
                enc.setBuffer(b_buckets, 0, 8);
                enc.setBuffer(b_act_a8_4, 0, 9);
                enc.setValue(up_p, 10);
                enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.barrier();

            // Down solo A16, batched A16, batched A8 M3.1 & M4
            enc.setPipeline(p_dn_f32_solo);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act_solo, 0, 6);
            enc.setBuffer(b_inds, 0, 7);
            enc.setBuffer(b_y_f32_solo, 0, 8);
            enc.setValue(dn_p, 9);
            enc.dispatchGroups(.{ .width = n_rb_H, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_dn_bat_f32);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act_bat, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_buckets, 0, 8);
            enc.setBuffer(b_y_f32_bat, 0, 9);
            enc.setValue(dn_p, 10);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_dn_a8_f32_m31);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act_a8_31, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_buckets, 0, 8);
            enc.setBuffer(b_y_f32_a8_31, 0, 9);
            enc.setValue(dn_p, 10);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (p_dn_a8_f32_m4) |p4| {
                enc.setPipeline(p4);
                enc.setBuffer(b_w, 0, 0);
                enc.setBuffer(b_sc, 0, 1);
                enc.setBuffer(b_susv, 0, 2);
                enc.setBuffer(b_rbr, 0, 3);
                enc.setBuffer(b_rbo, 0, 4);
                enc.setBuffer(b_dd, 0, 5);
                enc.setBuffer(b_act_a8_4, 0, 6);
                enc.setBuffer(b_tiles, 0, 7);
                enc.setBuffer(b_buckets, 0, 8);
                enc.setBuffer(b_y_f32_a8_4, 0, 9);
                enc.setValue(dn_p, 10);
                enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            const cur_act = @as(usize, M) * top_k * orig_I;
            const cur_out = @as(usize, M) * top_k * orig_H;
            try std.testing.expectEqualSlices(u16, b_act_solo.slice(u16, cur_act), b_act_bat.slice(u16, cur_act));
            try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(b_y_f32_solo.slice(f32, cur_out), b_y_f32_bat.slice(f32, cur_out)).bit_diffs);
            if (p_up_a8_m4 != null and p_dn_a8_f32_m4 != null) {
                try std.testing.expectEqualSlices(u16, b_act_a8_31.slice(u16, cur_act), b_act_a8_4.slice(u16, cur_act));
                try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(b_y_f32_a8_31.slice(f32, cur_out), b_y_f32_a8_4.slice(f32, cur_out)).bit_diffs);
            }
            const a8_vs_a16 = testCosMaxAbs(b_y_f32_bat.slice(f32, cur_out), b_y_f32_a8_31.slice(f32, cur_out));
            try std.testing.expect(a8_vs_a16.cos >= 0.999);
        }

        // ---- 2. 3-proj GLM/Inkling SwiGLU MoE (gu_swiglu + down_bf16) ----
        {
            ctx.commitResidency();
            const cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();

            enc.setPipeline(p_gu_solo);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_gd, 0, 5);
            enc.setBuffer(b_ud, 0, 6);
            enc.setBuffer(b_x, 0, 7);
            enc.setBuffer(b_inds, 0, 8);
            enc.setBuffer(b_act_solo, 0, 9);
            enc.setValue(up_p, 10);
            enc.dispatchGroups(.{ .width = n_rb_I, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_gu_bat);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_gd, 0, 5);
            enc.setBuffer(b_ud, 0, 6);
            enc.setBuffer(b_x, 0, 7);
            enc.setBuffer(b_tiles, 0, 8);
            enc.setBuffer(b_buckets, 0, 9);
            enc.setBuffer(b_act_bat, 0, 10);
            enc.setValue(up_p, 11);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_gu_a8_m31);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_gd, 0, 5);
            enc.setBuffer(b_ud, 0, 6);
            enc.setBuffer(b_x, 0, 7);
            enc.setBuffer(b_tiles, 0, 8);
            enc.setBuffer(b_buckets, 0, 9);
            enc.setBuffer(b_act_a8_31, 0, 10);
            enc.setValue(up_p, 11);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (p_gu_a8_m4) |p4| {
                enc.setPipeline(p4);
                enc.setBuffer(b_w, 0, 0);
                enc.setBuffer(b_sc, 0, 1);
                enc.setBuffer(b_susv, 0, 2);
                enc.setBuffer(b_rbr, 0, 3);
                enc.setBuffer(b_rbo, 0, 4);
                enc.setBuffer(b_gd, 0, 5);
                enc.setBuffer(b_ud, 0, 6);
                enc.setBuffer(b_x, 0, 7);
                enc.setBuffer(b_tiles, 0, 8);
                enc.setBuffer(b_buckets, 0, 9);
                enc.setBuffer(b_act_a8_4, 0, 10);
                enc.setValue(up_p, 11);
                enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }
            enc.barrier();

            enc.setPipeline(p_dn_bf16_solo);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act_solo, 0, 6);
            enc.setBuffer(b_inds, 0, 7);
            enc.setBuffer(b_y_bf16_solo, 0, 8);
            enc.setValue(dn_p, 9);
            enc.dispatchGroups(.{ .width = n_rb_H, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_dn_bat_bf16);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act_bat, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_buckets, 0, 8);
            enc.setBuffer(b_y_bf16_bat, 0, 9);
            enc.setValue(dn_p, 10);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            enc.setPipeline(p_dn_a8_bf16_m31);
            enc.setBuffer(b_w, 0, 0);
            enc.setBuffer(b_sc, 0, 1);
            enc.setBuffer(b_susv, 0, 2);
            enc.setBuffer(b_rbr, 0, 3);
            enc.setBuffer(b_rbo, 0, 4);
            enc.setBuffer(b_dd, 0, 5);
            enc.setBuffer(b_act_a8_31, 0, 6);
            enc.setBuffer(b_tiles, 0, 7);
            enc.setBuffer(b_buckets, 0, 8);
            enc.setBuffer(b_y_bf16_a8_31, 0, 9);
            enc.setValue(dn_p, 10);
            enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            if (p_dn_a8_bf16_m4) |p4| {
                enc.setPipeline(p4);
                enc.setBuffer(b_w, 0, 0);
                enc.setBuffer(b_sc, 0, 1);
                enc.setBuffer(b_susv, 0, 2);
                enc.setBuffer(b_rbr, 0, 3);
                enc.setBuffer(b_rbo, 0, 4);
                enc.setBuffer(b_dd, 0, 5);
                enc.setBuffer(b_act_a8_4, 0, 6);
                enc.setBuffer(b_tiles, 0, 7);
                enc.setBuffer(b_buckets, 0, 8);
                enc.setBuffer(b_y_bf16_a8_4, 0, 9);
                enc.setValue(dn_p, 10);
                enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            }

            enc.end();
            cb.commit();
            try ctx.waitIdle();

            const cur_act = @as(usize, M) * top_k * orig_I;
            const cur_out = @as(usize, M) * top_k * orig_H;
            try std.testing.expectEqualSlices(u16, b_act_solo.slice(u16, cur_act), b_act_bat.slice(u16, cur_act));
            try std.testing.expectEqualSlices(u16, b_y_bf16_solo.slice(u16, cur_out), b_y_bf16_bat.slice(u16, cur_out));
            if (p_gu_a8_m4 != null and p_dn_a8_bf16_m4 != null) {
                try std.testing.expectEqualSlices(u16, b_act_a8_31.slice(u16, cur_act), b_act_a8_4.slice(u16, cur_act));
                try std.testing.expectEqualSlices(u16, b_y_bf16_a8_31.slice(u16, cur_out), b_y_bf16_a8_4.slice(u16, cur_out));
            }
        }
    }
}

test "Metal GPU live conformance: FORMAT_V6 spec vectors (uniform_rates, mixed_susv_a8, moe_sample, gemm_x_4x200)" {
    const dir_z = getenv("TFQ6_SPEC_VECTORS_DIR") orelse return;
    const spec_dir = std.mem.span(dir_z);

    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib_m31 = try ctx.compileSource(shaders.tfq6, .fast);
    defer lib_m31.deinit();
    const lib_m4_opt: ?mtl.Library = ctx.compileSourceM4(shaders.tfq6, .fast) catch null;
    defer if (lib_m4_opt) |l4| l4.deinit();
    if (ctx.isMetal4()) try std.testing.expect(lib_m4_opt != null);

    const p_deq = try ctx.makePipeline(lib_m31, "tfq6_dequant_f32");
    defer p_deq.deinit();
    const p_fx_a16 = try ctx.makePipeline(lib_m31, "tfq6_fwht128_x_a16_f32");
    defer p_fx_a16.deinit();
    const p_fx_a8 = try ctx.makePipeline(lib_m31, "tfq6_fwht128_x_a8_f32");
    defer p_fx_a8.deinit();
    const p_m1_a16 = try ctx.makePipeline(lib_m31, "tfq6_decode_m1_a16_f32");
    defer p_m1_a16.deinit();
    const p_mtp_a16 = try ctx.makePipeline(lib_m31, "tfq6_decode_mtp_a16_f32");
    defer p_mtp_a16.deinit();
    const p_m1_a8 = try ctx.makePipeline(lib_m31, "tfq6_decode_m1_a8_f32");
    defer p_m1_a8.deinit();
    const p_mtp_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_decode_mtp_a8_f32");
    defer p_mtp_a8_m31.deinit();
    const p_pre_a8_m31 = try ctx.makePipeline(lib_m31, "tfq6_prefill_a8_f32");
    defer p_pre_a8_m31.deinit();
    const p_mtp_a8_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_decode_mtp_a8_f32") else null;
    defer if (p_mtp_a8_m4) |p| p.deinit();
    const p_pre_a8_m4: ?mtl.Pipeline = if (lib_m4_opt) |l4| try ctx.makePipeline(l4, "tfq6_prefill_a8_f32") else null;
    defer if (p_pre_a8_m4) |p| p.deinit();

    const alloc = std.testing.allocator;
    const dummy = try allocZeroBuffer(&ctx, 64);
    defer dummy.deinit();

    const ExpectedTensor = struct { name: []const u8, w_f32_xxh64: u64 };
    const verifyShard = struct {
        fn run(
            a: std.mem.Allocator,
            c: *mtl.Context,
            deq_pso: mtl.Pipeline,
            dummy_buf: Buffer,
            path: []const u8,
            expected: []const ExpectedTensor,
        ) !DenseShard {
            var shard = try DenseShard.openFile(a, c, path, true);
            errdefer shard.deinit(a);
            try std.testing.expectEqual(expected.len, shard.metas.len);

            var worst_max_abs: f32 = 0.0;
            var worst_cos: f64 = 1.0;

            for (shard.metas, 0..) |*m, mi| {
                try std.testing.expectEqualStrings(expected[mi].name, m.nameSlice());
                const nbr: usize = m.R / 128;
                const rb_r = try a.alloc(u8, nbr);
                defer a.free(rb_r);
                const rb_o = try a.alloc(u64, nbr + 1);
                defer a.free(rb_o);
                if (m.isPerRowblkRate()) {
                    const max_susv = try validateShardMetaTable(&shard.hdr, shard.metas);
                    try validateTfp6TensorMeta(&shard.hdr, shard.map.bytes, max_susv, m, false, rb_r, rb_o);
                } else {
                    @memset(rb_r, @intCast(m.rate_x2));
                    const wpr = rowblkU32Words(m.C, m.rate_x2);
                    for (0..nbr + 1) |i| rb_o[i] = @as(u64, i) * wpr;
                }

                const er = m.effR();
                const ec = m.effC();
                const w_cpu = try a.alloc(f32, @as(usize, er) * ec);
                defer a.free(w_cpu);
                try dequantMatrixF32Cpu(a, &shard.hdr, shard.map.bytes, m, rb_r, rb_o, w_cpu);
                const got_hash = xxh64(std.mem.sliceAsBytes(w_cpu), 0);
                try std.testing.expectEqual(expected[mi].w_f32_xxh64, got_hash);

                // GPU dequant parity check
                const mat = shard.matrixAt(mi);
                const b_wout = try c.allocBuffer(@as(usize, er) * ec * 4);
                defer b_wout.deinit();
                const dp = DenseParams{
                    .rows = 1,
                    .n = mat.n,
                    .k = mat.k,
                    .orig_n = er,
                    .orig_k = ec,
                    .ldx = ec,
                    .ldo = ec,
                    .rate_x2 = mat.rate_x2,
                    .has_su = if (mat.hasSu()) 1 else 0,
                    .has_sv = if (mat.hasSv()) 1 else 0,
                    .is_mixed = if (mat.isMixed()) 1 else 0,
                    .add_res = 0,
                };
                c.commitResidency();
                const cb = c.beginCommandBuffer();
                var enc = cb.beginCompute();
                enc.setPipeline(deq_pso);
                enc.setRef(mat.words, 0);
                enc.setRef(mat.scales, 1);
                enc.setRef(mat.su orelse dummy_buf.view(0), 2);
                enc.setRef(mat.sv orelse dummy_buf.view(0), 3);
                enc.setRef(mat.rb_rates orelse dummy_buf.view(0), 4);
                enc.setRef(mat.rb_woffs orelse dummy_buf.view(0), 5);
                enc.setBuffer(b_wout, 0, 6);
                enc.setValue(dp, 7);
                enc.dispatchGroups(.{ .width = mat.n / 128, .height = mat.k / 128, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.end();
                cb.commit();
                try c.waitIdle();

                const st = testCosMaxAbs(w_cpu, b_wout.slice(f32, @as(usize, er) * ec));
                if (st.max_abs > worst_max_abs) worst_max_abs = st.max_abs;
                if (st.cos < worst_cos) worst_cos = st.cos;
                try std.testing.expect(st.cos >= 0.99999999);
                try std.testing.expect(st.max_abs <= 1e-5);
            }
            std.debug.print("  [TFQ6 SPEC] {s}: {d}/{d} tensors exact XXH64 + GPU dequant cos={d:.9} max_abs={e:.2}\n", .{
                std.fs.path.basename(path), expected.len, expected.len, worst_cos, worst_max_abs,
            });
            return shard;
        }
    }.run;

    // 1. uniform_rates.tffp6 (all 10 rates 1.5..6.0 bpw)
    {
        const p = try std.fs.path.join(alloc, &.{ spec_dir, "uniform_rates.tffp6" });
        defer alloc.free(p);
        var s = try verifyShard(alloc, &ctx, p_deq, dummy, p, &.{
            .{ .name = "uniform.rate_1p5", .w_f32_xxh64 = 0x94f72b5a83e012b3 },
            .{ .name = "uniform.rate_2p0", .w_f32_xxh64 = 0xae8f8afe8a085182 },
            .{ .name = "uniform.rate_2p5", .w_f32_xxh64 = 0xe57aa9ebd5a2d64f },
            .{ .name = "uniform.rate_3p0", .w_f32_xxh64 = 0x19b56598a8f87112 },
            .{ .name = "uniform.rate_3p5", .w_f32_xxh64 = 0xe438a90ddc8667a1 },
            .{ .name = "uniform.rate_4p0", .w_f32_xxh64 = 0x8165c8adab79dfa2 },
            .{ .name = "uniform.rate_4p5", .w_f32_xxh64 = 0xec9ce6e4f4b78a56 },
            .{ .name = "uniform.rate_5p0", .w_f32_xxh64 = 0xad49887cfa7d6f3b },
            .{ .name = "uniform.rate_5p5", .w_f32_xxh64 = 0xf87d51783957f429 },
            .{ .name = "uniform.rate_6p0", .w_f32_xxh64 = 0x5dcbc8bceb3c9e7a },
        });
        s.deinit(alloc);
    }

    // 2. mixed_susv_a8.tffp6 + gemm_x_4x200.f32 normative A16 & A8 GEMM parity!
    {
        const p = try std.fs.path.join(alloc, &.{ spec_dir, "mixed_susv_a8.tffp6" });
        defer alloc.free(p);
        var s = try verifyShard(alloc, &ctx, p_deq, dummy, p, &.{
            .{ .name = "mixed_all10_susv_pad", .w_f32_xxh64 = 0xccee033eb1c11450 },
            .{ .name = "mixed_odd_nbr_pad", .w_f32_xxh64 = 0x8a9c3035303879ce },
            .{ .name = "uniform_su_only", .w_f32_xxh64 = 0x9e0a621a2f9cc345 },
        });
        defer s.deinit(alloc);

        const x_path = try std.fs.path.join(alloc, &.{ spec_dir, "gemm_x_4x200.f32" });
        defer alloc.free(x_path);
        const x_map = (try MappedFile.map(alloc, x_path)).?;
        defer x_map.deinit();
        try std.testing.expectEqual(@as(usize, 4 * 200 * 4), x_map.bytes.len);

        const x_cpu = try alloc.alloc(f32, 4 * 200);
        defer alloc.free(x_cpu);
        @memcpy(std.mem.sliceAsBytes(x_cpu), x_map.bytes);

        const meta = &s.metas[1]; // mixed_odd_nbr_pad: orig_R=300, orig_C=200, R=384, C=256
        const mat = s.matrixAt(1);
        var rb_r: [3]u8 = undefined;
        var rb_o: [4]u64 = undefined;
        const max_susv_s = try validateShardMetaTable(&s.hdr, s.metas);
        try validateTfp6TensorMeta(&s.hdr, s.map.bytes, max_susv_s, meta, false, &rb_r, &rb_o);

        const y_a16_ref = try alloc.alloc(f32, 4 * 300);
        defer alloc.free(y_a16_ref);
        try gemmA16RefCpu(alloc, &s.hdr, s.map.bytes, meta, &rb_r, &rb_o, x_cpu, 4, y_a16_ref);
        try std.testing.expectEqual(@as(u64, 0x0279f3f6e8bfc99e), xxh64(std.mem.sliceAsBytes(y_a16_ref), 0));

        const y_a8_ref = try alloc.alloc(f32, 4 * 300);
        defer alloc.free(y_a8_ref);
        try gemmA8RefCpu(alloc, &s.hdr, s.map.bytes, meta, &rb_r, &rb_o, x_cpu, 4, y_a8_ref);
        try std.testing.expectEqual(@as(u64, 0x0463d91384d3e885), xxh64(std.mem.sliceAsBytes(y_a8_ref), 0));

        // Tile 4 rows -> 16 rows so we also test M=16 (prefill 64x128 NAX & A16 batched M=16)
        const b_x16 = try ctx.allocBuffer(16 * 200 * 4);
        defer b_x16.deinit();
        const x16_sl = b_x16.slice(f32, 16 * 200);
        for (0..4) |rep| @memcpy(x16_sl[rep * 4 * 200 ..][0 .. 4 * 200], x_cpu);

        const b_xrot = try ctx.allocBuffer(16 * 256 * 4);
        defer b_xrot.deinit();
        const b_xi8 = try ctx.allocBuffer(16 * 256);
        defer b_xi8.deinit();
        const b_xsc = try ctx.allocBuffer(16 * 2 * 4);
        defer b_xsc.deinit();

        const b_a16_m1 = try ctx.allocBuffer(300 * 4);
        defer b_a16_m1.deinit();
        const b_a16_m4 = try ctx.allocBuffer(4 * 300 * 4);
        defer b_a16_m4.deinit();
        const b_a16_m16 = try ctx.allocBuffer(16 * 300 * 4);
        defer b_a16_m16.deinit();

        const b_a8_m1 = try ctx.allocBuffer(300 * 4);
        defer b_a8_m1.deinit();
        const b_a8_m4_31 = try ctx.allocBuffer(4 * 300 * 4);
        defer b_a8_m4_31.deinit();
        const b_a8_m4_4 = try ctx.allocBuffer(4 * 300 * 4);
        defer b_a8_m4_4.deinit();
        const b_a8_m16_31 = try ctx.allocBuffer(16 * 300 * 4);
        defer b_a8_m16_31.deinit();
        const b_a8_m16_4 = try ctx.allocBuffer(16 * 300 * 4);
        defer b_a8_m16_4.deinit();

        const dp16 = DenseParams{
            .rows = 16,
            .n = mat.n,
            .k = mat.k,
            .orig_n = 300,
            .orig_k = 200,
            .ldx = 200,
            .ldo = 300,
            .rate_x2 = 0,
            .has_su = 1,
            .has_sv = 1,
            .is_mixed = 1,
            .add_res = 0,
        };
        var dp1 = dp16;
        dp1.rows = 1;
        var dp4 = dp16;
        dp4.rows = 4;

        ctx.commitResidency();
        const cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        enc.setPipeline(p_fx_a16);
        enc.setBuffer(b_x16, 0, 0);
        enc.setRef(mat.su.?, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setValue(dp16, 3);
        enc.dispatchGroups(.{ .width = 2, .height = 16, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });

        enc.setPipeline(p_fx_a8);
        enc.setBuffer(b_x16, 0, 0);
        enc.setRef(mat.su.?, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setValue(dp16, 4);
        enc.dispatchGroups(.{ .width = 2, .height = 16, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        // A16 M=1, M=4, M=16
        enc.setPipeline(p_m1_a16);
        enc.setRef(mat.words, 0);
        enc.setRef(mat.scales, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setBuffer(b_a16_m1, 0, 3);
        enc.setRef(mat.sv.?, 4);
        enc.setRef(mat.rb_rates.?, 5);
        enc.setRef(mat.rb_woffs.?, 6);
        enc.setValue(dp1, 7);
        enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_mtp_a16);
        enc.setRef(mat.words, 0);
        enc.setRef(mat.scales, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setBuffer(b_a16_m4, 0, 3);
        enc.setRef(mat.sv.?, 4);
        enc.setRef(mat.rb_rates.?, 5);
        enc.setRef(mat.rb_woffs.?, 6);
        enc.setValue(dp4, 7);
        enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_mtp_a16);
        enc.setRef(mat.words, 0);
        enc.setRef(mat.scales, 1);
        enc.setBuffer(b_xrot, 0, 2);
        enc.setBuffer(b_a16_m16, 0, 3);
        enc.setRef(mat.sv.?, 4);
        enc.setRef(mat.rb_rates.?, 5);
        enc.setRef(mat.rb_woffs.?, 6);
        enc.setValue(dp16, 7);
        enc.dispatchGroups(.{ .width = 3, .height = 2, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        // A8 M=1, M=4 (M3.1 & M4 NAX), M=16 (M3.1 & M4 NAX)
        enc.setPipeline(p_m1_a8);
        enc.setRef(mat.words, 0);
        enc.setRef(mat.scales, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_a8_m1, 0, 4);
        enc.setRef(mat.sv.?, 5);
        enc.setRef(mat.rb_rates.?, 6);
        enc.setRef(mat.rb_woffs.?, 7);
        enc.setValue(dp1, 8);
        enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_mtp_a8_m31);
        enc.setRef(mat.words, 0);
        enc.setRef(mat.scales, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_a8_m4_31, 0, 4);
        enc.setRef(mat.sv.?, 5);
        enc.setRef(mat.rb_rates.?, 6);
        enc.setRef(mat.rb_woffs.?, 7);
        enc.setValue(dp4, 8);
        enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.setPipeline(p_pre_a8_m31);
        enc.setRef(mat.words, 0);
        enc.setRef(mat.scales, 1);
        enc.setBuffer(b_xi8, 0, 2);
        enc.setBuffer(b_xsc, 0, 3);
        enc.setBuffer(b_a8_m16_31, 0, 4);
        enc.setRef(mat.sv.?, 5);
        enc.setRef(mat.rb_rates.?, 6);
        enc.setRef(mat.rb_woffs.?, 7);
        enc.setValue(dp16, 8);
        enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        if (p_mtp_a8_m4) |pm4| {
            enc.setPipeline(pm4);
            enc.setRef(mat.words, 0);
            enc.setRef(mat.scales, 1);
            enc.setBuffer(b_xi8, 0, 2);
            enc.setBuffer(b_xsc, 0, 3);
            enc.setBuffer(b_a8_m4_4, 0, 4);
            enc.setRef(mat.sv.?, 5);
            enc.setRef(mat.rb_rates.?, 6);
            enc.setRef(mat.rb_woffs.?, 7);
            enc.setValue(dp4, 8);
            enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }
        if (p_pre_a8_m4) |pp4| {
            enc.setPipeline(pp4);
            enc.setRef(mat.words, 0);
            enc.setRef(mat.scales, 1);
            enc.setBuffer(b_xi8, 0, 2);
            enc.setBuffer(b_xsc, 0, 3);
            enc.setBuffer(b_a8_m16_4, 0, 4);
            enc.setRef(mat.sv.?, 5);
            enc.setRef(mat.rb_rates.?, 6);
            enc.setRef(mat.rb_woffs.?, 7);
            enc.setValue(dp16, 8);
            enc.dispatchGroups(.{ .width = 3, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        enc.end();
        cb.commit();
        try ctx.waitIdle();

        const g_a16_m1 = b_a16_m1.slice(f32, 300);
        const g_a16_m4 = b_a16_m4.slice(f32, 4 * 300);
        const g_a16_m16 = b_a16_m16.slice(f32, 16 * 300);
        const st_a16 = testCosMaxAbs(y_a16_ref, g_a16_m4);
        const bd_m1_m4 = testCosMaxAbs(g_a16_m1, g_a16_m4[0..300]).bit_diffs;
        const bd_m1_m16 = testCosMaxAbs(g_a16_m1, g_a16_m16[0..300]).bit_diffs;
        try std.testing.expect(st_a16.cos >= 0.99999999);
        try std.testing.expect(st_a16.max_abs <= 1e-4);
        try std.testing.expectEqual(@as(usize, 0), bd_m1_m4);
        try std.testing.expectEqual(@as(usize, 0), bd_m1_m16);

        const g_a8_m1 = b_a8_m1.slice(f32, 300);
        const g_a8_m4_31 = b_a8_m4_31.slice(f32, 4 * 300);
        const g_a8_m16_31 = b_a8_m16_31.slice(f32, 16 * 300);
        const st_a8_31 = testCosMaxAbs(y_a8_ref, g_a8_m4_31);
        try std.testing.expect(st_a8_31.cos >= 0.99999999);
        try std.testing.expect(st_a8_31.max_abs <= 1e-5);
        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(g_a8_m1, g_a8_m4_31[0..300]).bit_diffs);
        try std.testing.expectEqual(@as(usize, 0), testCosMaxAbs(g_a8_m4_31, g_a8_m16_31[0 .. 4 * 300]).bit_diffs);

        var st_a8_4 = st_a8_31;
        var bd_nax_31: usize = 0;
        if (p_mtp_a8_m4 != null and p_pre_a8_m4 != null) {
            const g_a8_m4_4 = b_a8_m4_4.slice(f32, 4 * 300);
            const g_a8_m16_4 = b_a8_m16_4.slice(f32, 16 * 300);
            st_a8_4 = testCosMaxAbs(y_a8_ref, g_a8_m4_4);
            bd_nax_31 = testCosMaxAbs(g_a8_m4_31, g_a8_m4_4).bit_diffs +
                testCosMaxAbs(g_a8_m16_31, g_a8_m16_4).bit_diffs;
            try std.testing.expect(st_a8_4.max_abs <= 1e-5);
            try std.testing.expectEqual(@as(usize, 0), bd_nax_31);
        }

        std.debug.print(
            "  [TFQ6 SPEC GEMM] mixed_odd_nbr_pad: A16 cos={d:.9} max_abs={e:.2} (M1vsM4={d} M1vsM16={d} bit_diffs) | A8 NAX max_abs={e:.2} (NAXvsM31={d} bit_diffs)\n",
            .{ st_a16.cos, st_a16.max_abs, bd_m1_m4, bd_m1_m16, st_a8_4.max_abs, bd_nax_31 },
        );
    }

    // 3. moe_sample.tffp6 (2-proj e001 + 3-proj e000 + shared.{gate,up,down} + shared su_off)
    {
        const p = try std.fs.path.join(alloc, &.{ spec_dir, "moe_sample.tffp6" });
        defer alloc.free(p);
        var s = try verifyShard(alloc, &ctx, p_deq, dummy, p, &.{
            .{ .name = "e000.gate", .w_f32_xxh64 = 0x0d1cbf385298da5a },
            .{ .name = "e000.up", .w_f32_xxh64 = 0x42fb994295fc92e6 },
            .{ .name = "e000.down", .w_f32_xxh64 = 0xf2f1b40326280eff },
            .{ .name = "e001.up", .w_f32_xxh64 = 0x54b83c7b013e0bdb },
            .{ .name = "e001.down", .w_f32_xxh64 = 0x5bdd27bdef27e96c },
            .{ .name = "shared.gate", .w_f32_xxh64 = 0x3361a1b27ab8ecab },
            .{ .name = "shared.up", .w_f32_xxh64 = 0xdc5f46ee17fcfa31 },
            .{ .name = "shared.down", .w_f32_xxh64 = 0x3813c70f2d66c6f4 },
        });
        defer s.deinit(alloc);

        var parsed = try parseMoeShardMetas(alloc, &s.hdr, s.map.bytes, s.metas, true);
        defer parsed.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 2), parsed.num_experts);
        try std.testing.expect(parsed.has_gate);
        try std.testing.expect(!parsed.has_all_gates);
        try std.testing.expectEqual(parsed.gate_descs.?[0].su_off, parsed.up_descs[0].su_off);
        try std.testing.expect(parsed.shared_gate != null and parsed.shared_up != null and parsed.shared_down != null);
        try std.testing.expectEqual(parsed.shared_gate.?.desc.su_off, parsed.shared_up.?.desc.su_off);
    }
}
