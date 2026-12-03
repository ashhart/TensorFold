//! Zero-copy mmap + `newBufferWithBytesNoCopy` loader and CPU reference codec for
//! TensorFold TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw Weyl-Golden-Angle Trellis).
//!
//! Validates and maps cross-platform TFQ5 v5 artifacts byte-identically with CUDA/CPU:
//!   - `pw_v5_tables.bin` (`PWV5`, 16 KiB, canonical payload XXH64 `0x199fbd51c959fd69`)
//!   - Dense shards `*.tffp5` (`TFP5` v5, uniform `rate_x2 in 3..10` or `FLAG_PER_ROWBLK_RATE`)
//!   - MoE shards `moe_L{ll}.tffp5` supporting BOTH:
//!       * 2-projection Ergo non-gated ReLU^2 (`e{eee}.up`, `e{eee}.down`, `has_gate = false`)
//!       * 3-projection gated SwiGLU (`e{eee}.gate`, `e{eee}.up`, `e{eee}.down`, `has_gate = true`)
const std = @import("std");
const mtl = @import("metal4.zig");
pub const tables = @import("tfq5_tables.zig");

const Buffer = mtl.Buffer;
const BufferRef = mtl.BufferRef;

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;

const O_RDONLY: c_int = 0;
const SEEK_END: c_int = 2;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;

pub const page_size: usize = 16384;
pub const magic_pwv5: u32 = 0x35565750; // "PWV5"
pub const magic_tfp5: u32 = 0x35504654; // "TFP5"
pub const format_version: u32 = 5;
pub const lut_size: u32 = 2048;
pub const lut_shift: u32 = 21;
pub const mul_const: u32 = 0x61C88647;
pub const seed_init: u32 = 0x5A5A;

pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const no_vec: u32 = 0xFFFFFFFF;

pub const canonical_pwv5_xxh64: u64 = 0xd94ffc03d8b9c9d8;
pub const canonical_payload_xxh64: u64 = 0x199fbd51c959fd69;
pub const tables_filename = "pw_v5_tables.bin";
pub const tables_bytes: usize = 16384;
pub const lut_fp16_byte_offset: usize = 64;

pub const PwV5TablesFile = extern struct {
    magic: u32,
    version: u32,
    lut_size: u32,
    mul_const: u32,
    seed_init: u32,
    lut_shift: u32,
    table_kind: u32,
    flags: u32,
    payload_xxh64: u64,
    pad0: [6]u32,
    lut_fp16: [2048]u16,
    lut_e4m3: [2048]u8,
    pad1: [16384 - 64 - 4096 - 2048]u8,
};

pub const Tfp5Header = extern struct {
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

pub const Tfp5TensorMeta = extern struct {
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

    pub fn nameSlice(self: *const Tfp5TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn hasSu(self: *const Tfp5TensorMeta) bool {
        return (self.flags & flag_has_su) != 0 and self.su_off != no_vec;
    }

    pub fn hasSv(self: *const Tfp5TensorMeta) bool {
        return (self.flags & flag_has_sv) != 0 and self.sv_off != no_vec;
    }

    pub fn isPerRowblkRate(self: *const Tfp5TensorMeta) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

/// GPU-side per-expert TFQ5 descriptor matching `struct Tfq5ExpertDesc` in `kernels/tfq5.metal`.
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

/// Max tokens per expert work-tile in `tfq5_moe_{bucket_tokens,up_relu2_batched_bf16,down_batched_f32}`.
pub const moe_tile_bm: u32 = 20;

/// GPU-side parameter block matching `struct Tfq5MoeBucketParams` in `kernels/tfq5.metal`.
pub const MoeBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    pad0: u32 = 0,
};

/// GPU-side flat work-tile descriptor matching `struct Tfq5MoeTile` in `kernels/tfq5.metal`.
pub const MoeTile = extern struct {
    expert: u32 = 0,
    off: u32 = 0,
    nb: u32 = 0,
    pad0: u32 = 0,
};

/// Upper bound on flat expert work-tiles emitted by `tfq5_moe_bucket_tokens`.
pub inline fn moeMaxTiles(rows: u32, top_k: u32, n_experts: u32) u32 {
    const total: u32 = rows * top_k;
    return (total + moe_tile_bm - 1) / moe_tile_bm + n_experts;
}

pub inline fn moeMaxTilesUsize(rows: usize, top_k: usize, n_experts: usize) usize {
    const total: usize = rows * top_k;
    return (total + moe_tile_bm - 1) / moe_tile_bm + n_experts;
}

comptime {
    if (@sizeOf(PwV5TablesFile) != 16384) @compileError("PwV5TablesFile must be 16384 bytes");
    if (@offsetOf(PwV5TablesFile, "lut_fp16") != lut_fp16_byte_offset) @compileError("lut_fp16 offset mismatch");
    if (@sizeOf(Tfp5Header) != 64) @compileError("Tfp5Header must be 64 bytes");
    if (@sizeOf(MoeBucketParams) != 16) @compileError("MoeBucketParams must be 16 bytes");
    if (@sizeOf(MoeTile) != 16) @compileError("MoeTile must be 16 bytes");
    if (@sizeOf(Tfp5TensorMeta) != 128) @compileError("Tfp5TensorMeta must be 128 bytes");
    if (@sizeOf(ExpertDesc) != 40) @compileError("ExpertDesc must be 40 bytes");
}

// ============================================================================
// Zero-dependency exact XXH64 (seed=0) matching tfq_xxh64.hpp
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

// ============================================================================
// TFQ5 Format & FLAG_PER_ROWBLK_RATE ABI Helpers
// ============================================================================
pub inline fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

pub inline fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub inline fn validRateX2(r: u32) bool {
    return r >= 3 and r <= 10;
}

pub inline fn rateKEven(r: u32) u32 {
    return r >> 1;
}

pub inline fn rateKOdd(r: u32) u32 {
    return (r + 1) >> 1;
}

pub inline fn tileU32Words(r: u32) u32 {
    return 4 * r;
}

pub inline fn block128U32Words(r: u32) u32 {
    return 256 * r;
}

pub inline fn tensorU32Words(pad_r: u32, pad_c: u32, rate_x2: u32) u64 {
    return @as(u64, pad_r / 128) * @as(u64, pad_c / 128) * @as(u64, block128U32Words(rate_x2));
}

pub inline fn rowblkMetaPadBytes(nbr: u32) u64 {
    return (8 - (@as(u64, nbr) & 7)) & 7;
}

pub inline fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(@as(u64, nbr)) + (@as(u64, nbr) + 1) * @sizeOf(u64);
}

pub fn writeRowblkMeta(rowblk_rates: []const u8, nbr: u32, nbc: u32, dst: []u8) !u64 {
    if (rowblk_rates.len < nbr) return error.Tfq5BadRowblkMeta;
    const need: usize = @intCast(rowblkMetaBytes(nbr));
    if (dst.len < need) return error.Tfq5BadRowblkMeta;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = @as(usize, nbr) + pad;
    @memcpy(dst[0..nbr], rowblk_rates[0..nbr]);
    if (pad > 0) @memset(dst[nbr..offs_off], 0);
    var cur: u64 = 0;
    for (0..nbr) |br| {
        const r = rowblk_rates[br];
        if (!validRateX2(r)) return error.Tfq5BadRowblkMeta;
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

pub fn buildCanonicalPwV5() PwV5TablesFile {
    var t = std.mem.zeroes(PwV5TablesFile);
    t.magic = magic_pwv5;
    t.version = format_version;
    t.lut_size = lut_size;
    t.mul_const = mul_const;
    t.seed_init = seed_init;
    t.lut_shift = lut_shift;
    t.table_kind = 0;
    t.flags = 0;
    t.lut_fp16 = tables.canonical_lut_fp16;
    t.lut_e4m3 = tables.canonical_lut_e4m3;
    const raw = std.mem.asBytes(&t);
    t.payload_xxh64 = xxh64(raw[lut_fp16_byte_offset .. lut_fp16_byte_offset + 4096 + 2048], 0);
    return t;
}

pub fn validatePwV5Tables(bytes: []const u8) !void {
    if (bytes.len < tables_bytes) return error.Tfq5InvalidTables;
    const tbl: *align(1) const PwV5TablesFile = @ptrCast(bytes.ptr);
    if (tbl.magic != magic_pwv5) return error.Tfq5InvalidTables;
    if (tbl.version != format_version) return error.Tfq5InvalidTables;
    if (tbl.lut_size != lut_size or tbl.mul_const != mul_const or tbl.seed_init != seed_init or tbl.lut_shift != lut_shift) {
        return error.Tfq5InvalidTables;
    }
    const got = xxh64(bytes[lut_fp16_byte_offset .. lut_fp16_byte_offset + 4096 + 2048], 0);
    if (got != tbl.payload_xxh64) return error.Tfq5ChecksumMismatch;
}

pub fn validateTfp5Header(bytes: []const u8) !Tfp5Header {
    if (bytes.len < @sizeOf(Tfp5Header)) return error.Tfq5Truncated;
    const hdr = std.mem.bytesToValue(Tfp5Header, bytes[0..@sizeOf(Tfp5Header)]);
    if (hdr.magic != magic_tfp5) return error.Tfq5BadMagic;
    if (hdr.version != format_version) return error.Tfq5BadVersion;
    if (hdr.off_meta < @sizeOf(Tfp5Header)) return error.Tfq5BadBounds;
    if (hdr.off_scales % page_size != 0 or hdr.off_su_sv % page_size != 0 or hdr.off_weights % page_size != 0) {
        return error.Tfq5Unaligned;
    }
    const meta_bytes = @as(u64, hdr.num_tensors) * @sizeOf(Tfp5TensorMeta);
    if (hdr.off_meta + meta_bytes > hdr.off_scales) return error.Tfq5BadBounds;
    if (hdr.off_scales > hdr.off_su_sv or hdr.off_su_sv > hdr.off_weights) return error.Tfq5BadBounds;
    const sc_bytes = hdr.total_scale_halfs * 2;
    const wt_bytes = hdr.total_weight_words * 4;
    if (hdr.off_scales + sc_bytes > hdr.off_su_sv) return error.Tfq5BadBounds;
    if (hdr.off_weights + wt_bytes > bytes.len) return error.Tfq5BadBounds;
    return hdr;
}

pub fn validateTfp5TensorMeta(
    hdr: *const Tfp5Header,
    file_bytes: []const u8,
    m: *const Tfp5TensorMeta,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
) !void {
    if (m.R == 0 or m.C == 0 or m.R % 128 != 0 or m.C % 128 != 0) return error.Tfq5BadTensorMeta;
    if (m.orig_R == 0 or m.orig_C == 0 or m.orig_R > m.R or m.orig_C > m.C) return error.Tfq5BadTensorMeta;

    const nbr: u32 = m.R / 128;
    const nbc: u32 = m.C / 128;
    const expected_sc: u64 = @as(u64, nbr) * @as(u64, nbc);
    if (@as(u64, m.sc_off) + expected_sc > hdr.total_scale_halfs) return error.Tfq5BadBounds;
    if (m.word_off + m.word_count > hdr.total_weight_words) return error.Tfq5BadBounds;

    const su_sv_halfs: u64 = (hdr.off_weights - hdr.off_su_sv) / 2;
    if (m.hasSu()) {
        if (@as(u64, m.su_off) + m.C > su_sv_halfs) return error.Tfq5BadBounds;
    }
    if (m.hasSv()) {
        if (@as(u64, m.sv_off) + m.R > su_sv_halfs) return error.Tfq5BadBounds;
    }

    if (m.isPerRowblkRate()) {
        if (m.rate_x2 != 0 or m.block_meta_off == 0) return error.Tfq5BadRowblkMeta;
        if (m.block_meta_off >= file_bytes.len) return error.Tfq5BadRowblkMeta;
        const off: usize = @intCast(m.block_meta_off);
        if (!validateRowblkMeta(file_bytes[off..], nbr, nbc, m.word_count, out_rates, out_word_offs)) {
            return error.Tfq5BadRowblkMeta;
        }
    } else {
        if (!validRateX2(m.rate_x2)) return error.Tfq5BadTensorMeta;
        if (m.word_count != tensorU32Words(m.R, m.C, m.rate_x2)) return error.Tfq5BadTensorMeta;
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

/// Parse `moe_L{ll}.tffp5` (e.g. `moe_L01.tffp5` -> 1, `moe_L63.tffp5` -> 63).
pub fn parseMoeLayerFilename(name: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, name, "moe_L")) return null;
    if (!std.mem.endsWith(u8, name, ".tffp5")) return null;
    const digits = name["moe_L".len .. name.len - ".tffp5".len];
    if (digits.len == 0 or digits.len > 4) return null;
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

pub const MoeProj = enum { gate, up, down };

pub const ParsedExpertName = struct {
    expert_id: u32,
    proj: MoeProj,
};

/// Parse `e{eee}.up`, `e{eee}.down`, `e{eee}.gate` (canonical TFP5 MoE tensor naming).
pub fn parseExpertTensorName(raw: []const u8) ?ParsedExpertName {
    const s = canonicalModule(raw);
    if (s.len < 5 or s[0] != 'e') return null;
    const dot = std.mem.indexOfScalar(u8, s, '.') orelse return null;
    const eid = std.fmt.parseInt(u32, s[1..dot], 10) catch return null;
    const suffix = s[dot + 1 ..];
    const proj: MoeProj = if (std.mem.eql(u8, suffix, "gate") or std.mem.eql(u8, suffix, "gate_proj"))
        .gate
    else if (std.mem.eql(u8, suffix, "up") or std.mem.eql(u8, suffix, "up_proj"))
        .up
    else if (std.mem.eql(u8, suffix, "down") or std.mem.eql(u8, suffix, "down_proj"))
        .down
    else
        return null;
    return .{ .expert_id = eid, .proj = proj };
}

pub const ParsedMoeShard = struct {
    num_experts: u32,
    has_gate: bool,
    hidden_size: u32,
    padded_hidden: u32,
    moe_inter: u32,
    padded_inter: u32,
    gate_descs: ?[]ExpertDesc,
    up_descs: []ExpertDesc,
    down_descs: []ExpertDesc,
    rb_rates: []u8,
    rb_woffs: []u64,

    pub fn deinit(self: *ParsedMoeShard, a: std.mem.Allocator) void {
        if (self.gate_descs) |g| a.free(g);
        a.free(self.up_descs);
        a.free(self.down_descs);
        a.free(self.rb_rates);
        a.free(self.rb_woffs);
    }
};

/// Parse & validate a TFP5 MoE shard's tensor metadata into contiguous per-expert descriptor tables.
/// Automatically detects BOTH 2-proj Ergo (`up`/`down`, `has_gate = false`) and 3-proj SwiGLU (`gate`/`up`/`down`).
pub fn parseMoeShardMetas(
    a: std.mem.Allocator,
    hdr: *const Tfp5Header,
    file_bytes: []const u8,
    metas: []const Tfp5TensorMeta,
) !ParsedMoeShard {
    if (metas.len == 0) return error.Tfq5BadMoeShard;

    var max_eid: u32 = 0;
    var saw_gate = false;
    var saw_any = false;
    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()) orelse return error.Tfq5BadMoeShard;
        if (pn.expert_id > max_eid) max_eid = pn.expert_id;
        if (pn.proj == .gate) saw_gate = true;
        saw_any = true;
    }
    if (!saw_any) return error.Tfq5BadMoeShard;

    const num_experts: u32 = max_eid + 1;
    const expected_tensors: usize = @as(usize, num_experts) * (if (saw_gate) @as(usize, 3) else @as(usize, 2));
    if (metas.len != expected_tensors) return error.Tfq5BadMoeShard;

    const up_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(up_descs);
    const down_descs = try a.alloc(ExpertDesc, num_experts);
    errdefer a.free(down_descs);
    const gate_descs: ?[]ExpertDesc = if (saw_gate) try a.alloc(ExpertDesc, num_experts) else null;
    errdefer if (gate_descs) |g| a.free(g);

    const seen_up = try a.alloc(bool, num_experts);
    defer a.free(seen_up);
    @memset(seen_up, false);
    const seen_down = try a.alloc(bool, num_experts);
    defer a.free(seen_down);
    @memset(seen_down, false);
    const seen_gate = try a.alloc(bool, num_experts);
    defer a.free(seen_gate);
    @memset(seen_gate, false);

    var rb_rates: std.ArrayList(u8) = .empty;
    errdefer rb_rates.deinit(a);
    var rb_woffs: std.ArrayList(u64) = .empty;
    errdefer rb_woffs.deinit(a);

    var hidden_size: u32 = 0;
    var padded_hidden: u32 = 0;
    var moe_inter: u32 = 0;
    var padded_inter: u32 = 0;
    var have_up_shape = false;

    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()).?;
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
            try validateTfp5TensorMeta(
                hdr,
                file_bytes,
                m,
                rb_rates.items[r_off..][0..nbr],
                rb_woffs.items[w_off..][0 .. nbr + 1],
            );
            desc.rb_rates_off = r_off;
            desc.rb_woffs_off = w_off;
        } else {
            try validateTfp5TensorMeta(hdr, file_bytes, m, null, null);
        }

        switch (pn.proj) {
            .up => {
                if (seen_up[pn.expert_id]) return error.Tfq5DuplicateTensor;
                seen_up[pn.expert_id] = true;
                if (!have_up_shape) {
                    moe_inter = m.orig_R;
                    padded_inter = m.R;
                    hidden_size = m.orig_C;
                    padded_hidden = m.C;
                    have_up_shape = true;
                } else if (m.orig_R != moe_inter or m.R != padded_inter or m.orig_C != hidden_size or m.C != padded_hidden) {
                    return error.Tfq5BadMoeShard;
                }
                up_descs[pn.expert_id] = desc;
            },
            .gate => {
                if (seen_gate[pn.expert_id]) return error.Tfq5DuplicateTensor;
                seen_gate[pn.expert_id] = true;
                if (!have_up_shape) {
                    moe_inter = m.orig_R;
                    padded_inter = m.R;
                    hidden_size = m.orig_C;
                    padded_hidden = m.C;
                    have_up_shape = true;
                } else if (m.orig_R != moe_inter or m.R != padded_inter or m.orig_C != hidden_size or m.C != padded_hidden) {
                    return error.Tfq5BadMoeShard;
                }
                gate_descs.?[pn.expert_id] = desc;
            },
            .down => {
                if (seen_down[pn.expert_id]) return error.Tfq5DuplicateTensor;
                seen_down[pn.expert_id] = true;
                down_descs[pn.expert_id] = desc;
            },
        }
    }

    if (!have_up_shape) return error.Tfq5BadMoeShard;
    for (0..num_experts) |e| {
        if (!seen_up[e] or !seen_down[e]) return error.Tfq5BadMoeShard;
        if (saw_gate and !seen_gate[e]) return error.Tfq5BadMoeShard;
    }
    for (metas) |*m| {
        const pn = parseExpertTensorName(m.nameSlice()).?;
        if (pn.proj == .down) {
            if (m.orig_R != hidden_size or m.R != padded_hidden or m.orig_C != moe_inter or m.C != padded_inter) {
                return error.Tfq5BadMoeShard;
            }
        }
    }

    return .{
        .num_experts = num_experts,
        .has_gate = saw_gate,
        .hidden_size = hidden_size,
        .padded_hidden = padded_hidden,
        .moe_inter = moe_inter,
        .padded_inter = padded_inter,
        .gate_descs = gate_descs,
        .up_descs = up_descs,
        .down_descs = down_descs,
        .rb_rates = try rb_rates.toOwnedSlice(a),
        .rb_woffs = try rb_woffs.toOwnedSlice(a),
    };
}

// ============================================================================
// CPU Reference Trellis Codec, FWHT-128, and MatVec (exact bit-for-bit spec)
// ============================================================================
pub fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

pub fn packTileSymbols(syms: *const [256]u32, rate_x2: u32, words_out: []u32) void {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    @memset(words_out[0..nw], 0);
    var bit_pos: u32 = 0;
    for (0..256) |p| {
        const k: u32 = if ((p & 1) != 0) ko else ke;
        const mask: u32 = (@as(u32, 1) << @intCast(k)) - 1;
        const sym = syms[p] & mask;
        var b: i32 = @intCast(k);
        b -= 1;
        while (b >= 0) : (b -= 1) {
            if (((sym >> @intCast(b)) & 1) != 0) {
                const w = bit_pos >> 5;
                const off: u5 = @intCast(31 - (bit_pos & 31));
                words_out[w] |= (@as(u32, 1) << off);
            }
            bit_pos += 1;
        }
    }
}

/// Exact branchless 8-weight-per-lane decoder mirroring `tfq5_decode_lane8` in `kernels/tfq5.metal`.
pub fn decodeLane8Cpu(words: []const u32, lut_fp16: *const [2048]u16, rate_x2: u32, lane: u32) [8]u16 {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    const b0: u32 = 16 + 4 * lane * rate_x2 + ke;
    const widx: u32 = b0 >> 5;
    const off: u6 = @intCast(b0 & 31);
    const t0: u32 = if (widx == 0) seed_init else if (widx <= nw) words[widx - 1] else 0;
    const t1: u32 = if (widx + 1 <= nw) words[widx] else 0;
    const t2: u32 = if (widx + 2 <= nw) words[widx + 1] else 0;
    const hi: u64 = (@as(u64, t0) << 32) | @as(u64, t1);
    const bits: u64 = (hi << off) | ((@as(u64, t2) << off) >> 32);

    var out: [8]u16 = undefined;
    for (0..4) |pair| {
        const sh_e: u6 = @intCast(48 - @as(u32, @intCast(pair)) * rate_x2);
        const sh_o: u6 = @intCast(48 - @as(u32, @intCast(pair)) * rate_x2 - ko);
        const se: u32 = @truncate((bits >> sh_e) & 0xFFFF);
        const so: u32 = @truncate((bits >> sh_o) & 0xFFFF);
        out[2 * pair + 0] = lut_fp16[(se *% mul_const) >> lut_shift];
        out[2 * pair + 1] = lut_fp16[(so *% mul_const) >> lut_shift];
    }
    return out;
}

/// Decode one 16x16 MMA tile into row-major `[16, 16]` FP32 weights.
pub fn decodeTileCpu(words: []const u32, lut_fp16: *const [2048]u16, rate_x2: u32, out_16x16: *[256]f32) void {
    for (0..32) |lane_usize| {
        const lane: u32 = @intCast(lane_usize);
        const wv = decodeLane8Cpu(words, lut_fp16, rate_x2, lane);
        const out_r0 = lane >> 2;
        const out_r1 = out_r0 + 8;
        const t = (lane & 3) << 1;
        out_16x16[out_r0 * 16 + t + 0] = f16BitsToF32(wv[0]);
        out_16x16[out_r0 * 16 + t + 1] = f16BitsToF32(wv[1]);
        out_16x16[out_r0 * 16 + t + 8] = f16BitsToF32(wv[2]);
        out_16x16[out_r0 * 16 + t + 9] = f16BitsToF32(wv[3]);
        out_16x16[out_r1 * 16 + t + 0] = f16BitsToF32(wv[4]);
        out_16x16[out_r1 * 16 + t + 1] = f16BitsToF32(wv[5]);
        out_16x16[out_r1 * 16 + t + 8] = f16BitsToF32(wv[6]);
        out_16x16[out_r1 * 16 + t + 9] = f16BitsToF32(wv[7]);
    }
}

/// Orthonormal length-128 Fast Walsh-Hadamard Transform (`H_128 @ H_128 = I`).
pub fn fwht128Cpu(v: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (i .. i + h) |j| {
                const x = v[j];
                const y = v[j + h];
                v[j] = x + y;
                v[j + h] = x - y;
            }
        }
    }
    const scale: f32 = 0.08838834764831845; // 1 / sqrt(128)
    for (v) |*e| e.* *= scale;
}

/// CPU reference dense matvec `y = W @ x` matching `kernels/tfq5.metal`.
pub fn matvecCpu(
    words: []const u32,
    scales: []const u16,
    su: ?[]const u16,
    sv: ?[]const u16,
    lut_fp16: *const [2048]u16,
    rb_rates: ?[]const u8,
    rb_woffs: ?[]const u64,
    R: u32,
    C: u32,
    rate_x2: u32,
    x: []const f32,
    y_out: []f32,
) void {
    const n_rb = R / 128;
    const n_bc = C / 128;

    for (0..n_rb) |rb| {
        const r2: u32 = if (rb_rates) |rr| rr[rb] else rate_x2;
        const tw: u64 = tileU32Words(r2);
        const w_rb_off: usize = @intCast(if (rb_woffs) |rw| rw[rb] else @as(u64, rb) * n_bc * 64 * tw);

        var y_rot: [128]f32 = @splat(0.0);
        for (0..n_bc) |bc| {
            var x_rot: [128]f32 = @splat(0.0);
            for (0..128) |j| {
                const col = bc * 128 + j;
                var xv = if (col < x.len) x[col] else 0.0;
                if (su) |s| xv *= f16BitsToF32(s[col]);
                x_rot[j] = xv;
            }
            fwht128Cpu(&x_rot);
            for (&x_rot) |*e| {
                const clamped = std.math.clamp(e.*, -65504.0, 65504.0);
                const h: f16 = @floatCast(clamped);
                e.* = @floatCast(h);
            }

            const fsc = f16BitsToF32(scales[rb * n_bc + bc]);
            const blk_off = w_rb_off + bc * @as(usize, @intCast(64 * tw));
            for (0..8) |tc8| {
                for (0..8) |tr| {
                    const tile_off = blk_off + (8 * tc8 + tr) * @as(usize, @intCast(tw));
                    var tile_w: [256]f32 = undefined;
                    decodeTileCpu(words[tile_off .. tile_off + @as(usize, @intCast(tw))], lut_fp16, r2, &tile_w);
                    for (0..16) |ir| {
                        var sum: f32 = 0.0;
                        for (0..16) |ic| {
                            sum += tile_w[ir * 16 + ic] * x_rot[tc8 * 16 + ic];
                        }
                        y_rot[tr * 16 + ir] += sum * fsc;
                    }
                }
            }
        }
        fwht128Cpu(&y_rot);
        for (0..128) |j| {
            const row = rb * 128 + j;
            if (row < y_out.len) {
                var val = y_rot[j];
                if (sv) |s| val *= f16BitsToF32(s[row]);
                y_out[row] = val;
            }
        }
    }
}

// ============================================================================
// Zero-Copy mmap + Metal `newBufferWithBytesNoCopy` Store
// ============================================================================
pub const Matrix = struct {
    words: BufferRef,
    scales: BufferRef,
    su: ?BufferRef = null,
    sv: ?BufferRef = null,
    lut_fp16: BufferRef,
    rb_rates: ?BufferRef = null,
    rb_woffs: ?BufferRef = null,
    n: u32, // padded multiple of 128
    k: u32, // padded multiple of 128
    orig_n: u32,
    orig_k: u32,
    rate_x2: u8, // 3..10 for uniform, 0 for FLAG_PER_ROWBLK_RATE
    flags: u32 = 0,

    pub fn hasSu(self: Matrix) bool {
        return self.su != null and (self.flags & flag_has_su) != 0;
    }

    pub fn hasSv(self: Matrix) bool {
        return self.sv != null and (self.flags & flag_has_sv) != 0;
    }

    pub fn isMixed(self: Matrix) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

const MappedFile = struct {
    bytes: []u8,

    fn map(a: std.mem.Allocator, path: []const u8) !?MappedFile {
        const zpath = try a.dupeSentinel(u8, path, 0);
        defer a.free(zpath);
        const fd = open(zpath.ptr, O_RDONLY);
        if (fd < 0) return null;
        const sz_i64 = lseek(fd, 0, SEEK_END);
        if (sz_i64 <= 0) {
            _ = close(fd);
            return error.Tfq5Truncated;
        }
        const len: usize = @intCast(sz_i64);
        const raw = mmap(null, len, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        _ = close(fd);
        if (raw == null or @intFromPtr(raw) == std.math.maxInt(usize)) return error.Tfq5MapFailed;
        const ptr: [*]u8 = @ptrCast(raw.?);
        return .{ .bytes = ptr[0..len] };
    }

    fn deinit(self: MappedFile) void {
        _ = munmap(@ptrCast(self.bytes.ptr), self.bytes.len);
    }
};

const DenseEntry = struct {
    shard_idx: usize,
    meta_idx: usize,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
};

const DenseShard = struct {
    map: MappedFile,
    scales_buf: Buffer,
    su_sv_buf: Buffer,
    weights_buf: Buffer,
    rb_rates_buf: Buffer,
    rb_woffs_buf: Buffer,
    metas: []Tfp5TensorMeta,

    fn deinit(self: *DenseShard, a: std.mem.Allocator) void {
        self.rb_woffs_buf.deinit();
        self.rb_rates_buf.deinit();
        self.weights_buf.deinit();
        self.su_sv_buf.deinit();
        self.scales_buf.deinit();
        a.free(self.metas);
        self.map.deinit();
    }
};

pub const MoeLayer = struct {
    layer_idx: u32,
    num_experts: u32,
    has_gate: bool,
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
    lut_fp16: BufferRef,

    fn deinit(self: *MoeLayer) void {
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

fn listTffp5Files(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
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
        if (std.mem.endsWith(u8, name, ".tffp5")) {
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

fn allocOrCopySlice(ctx: *mtl.Context, comptime T: type, items: []const T) !Buffer {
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
    tables_map: MappedFile,
    tables_buf: Buffer,
    dummy_buf: Buffer,
    shards: std.ArrayList(DenseShard) = .empty,
    index: std.StringHashMapUnmanaged(DenseEntry) = .empty,
    moe_layers: std.AutoHashMapUnmanaged(u32, MoeLayer) = .empty,
    total_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *mtl.Context, dir: []const u8) !?Store {
        const tbl_path = try std.fs.path.join(a, &.{ dir, tables_filename });
        defer a.free(tbl_path);
        const tbl_opt = try MappedFile.map(a, tbl_path);
        if (tbl_opt == null) return null;

        const names = try listTffp5Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) {
            tbl_opt.?.deinit();
            return null;
        }

        const tbl_map = tbl_opt.?;
        errdefer tbl_map.deinit();
        try validatePwV5Tables(tbl_map.bytes);

        const tbl_buf = try ctx.allocBufferNoCopy(tbl_map.bytes.ptr, align16K(tables_bytes));
        errdefer tbl_buf.deinit();
        const dummy_buf = try ctx.allocBuffer(64);
        errdefer dummy_buf.deinit();
        @memset(dummy_buf.ptr[0..64], 0);

        var store = Store{
            .a = a,
            .tables_map = tbl_map,
            .tables_buf = tbl_buf,
            .dummy_buf = dummy_buf,
            .total_bytes = tbl_map.bytes.len,
        };
        errdefer store.deinit();

        const lut_ref = store.tables_buf.view(lut_fp16_byte_offset);

        for (names) |fname| {
            const path = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(path);
            const mf = (try MappedFile.map(a, path)) orelse continue;
            errdefer mf.deinit();

            const hdr = try validateTfp5Header(mf.bytes);
            const meta_bytes = @as(usize, hdr.num_tensors) * @sizeOf(Tfp5TensorMeta);
            const metas = try a.alloc(Tfp5TensorMeta, hdr.num_tensors);
            errdefer a.free(metas);
            @memcpy(std.mem.sliceAsBytes(metas), mf.bytes[@intCast(hdr.off_meta)..][0..meta_bytes]);

            const sc_off: usize = @intCast(hdr.off_scales);
            const sc_len = align16K(@max(@as(usize, @intCast(hdr.total_scale_halfs)) * 2, page_size));
            const su_sv_off: usize = @intCast(hdr.off_su_sv);
            const su_sv_raw_len: usize = @intCast(hdr.off_weights - hdr.off_su_sv);
            const wt_off: usize = @intCast(hdr.off_weights);
            const wt_len = align16K(@max(@as(usize, @intCast(hdr.total_weight_words)) * 4, page_size));
            if (sc_off + sc_len > mf.bytes.len or wt_off + wt_len > mf.bytes.len) return error.Tfq5BadBounds;

            const sc_buf = try ctx.allocBufferNoCopy(mf.bytes.ptr + sc_off, sc_len);
            errdefer sc_buf.deinit();
            const su_sv_buf = if (su_sv_raw_len >= page_size)
                try ctx.allocBufferNoCopy(mf.bytes.ptr + su_sv_off, align16K(su_sv_raw_len))
            else
                try ctx.allocBuffer(64);
            errdefer su_sv_buf.deinit();
            const wt_buf = try ctx.allocBufferNoCopy(mf.bytes.ptr + wt_off, wt_len);
            errdefer wt_buf.deinit();

            if (parseMoeLayerFilename(fname)) |layer_idx| {
                var parsed = try parseMoeShardMetas(a, &hdr, mf.bytes, metas);
                defer parsed.deinit(a);
                a.free(metas);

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
                if (gop.found_existing) return error.Tfq5DuplicateLayer;
                gop.value_ptr.* = .{
                    .layer_idx = layer_idx,
                    .num_experts = parsed.num_experts,
                    .has_gate = parsed.has_gate,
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
                    .lut_fp16 = lut_ref,
                };
                store.total_bytes += mf.bytes.len;
            } else {
                var rb_rates: std.ArrayList(u8) = .empty;
                defer rb_rates.deinit(a);
                var rb_woffs: std.ArrayList(u64) = .empty;
                defer rb_woffs.deinit(a);
                const r_offs = try a.alloc(u32, metas.len);
                defer a.free(r_offs);
                const w_offs = try a.alloc(u32, metas.len);
                defer a.free(w_offs);

                for (metas, 0..) |*m, mi| {
                    if (m.isPerRowblkRate()) {
                        const nbr: usize = m.R / 128;
                        r_offs[mi] = @intCast(rb_rates.items.len);
                        w_offs[mi] = @intCast(rb_woffs.items.len);
                        try rb_rates.resize(a, rb_rates.items.len + nbr);
                        try rb_woffs.resize(a, rb_woffs.items.len + nbr + 1);
                        try validateTfp5TensorMeta(
                            &hdr,
                            mf.bytes,
                            m,
                            rb_rates.items[r_offs[mi]..][0..nbr],
                            rb_woffs.items[w_offs[mi]..][0 .. nbr + 1],
                        );
                    } else {
                        r_offs[mi] = 0;
                        w_offs[mi] = 0;
                        try validateTfp5TensorMeta(&hdr, mf.bytes, m, null, null);
                    }
                }

                const rb_r_buf = try allocOrCopySlice(ctx, u8, rb_rates.items);
                errdefer rb_r_buf.deinit();
                const rb_w_buf = try allocOrCopySlice(ctx, u64, rb_woffs.items);
                errdefer rb_w_buf.deinit();

                const si = store.shards.items.len;
                try store.shards.append(a, .{
                    .map = mf,
                    .scales_buf = sc_buf,
                    .su_sv_buf = su_sv_buf,
                    .weights_buf = wt_buf,
                    .rb_rates_buf = rb_r_buf,
                    .rb_woffs_buf = rb_w_buf,
                    .metas = metas,
                });
                store.total_bytes += mf.bytes.len;

                for (store.shards.items[si].metas, 0..) |*m, mi| {
                    const key = canonicalModule(m.nameSlice());
                    const gop = try store.index.getOrPut(a, key);
                    if (gop.found_existing) return error.Tfq5DuplicateTensor;
                    gop.value_ptr.* = .{
                        .shard_idx = si,
                        .meta_idx = mi,
                        .rb_rates_off = r_offs[mi],
                        .rb_woffs_off = w_offs[mi],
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
        if (!((m.orig_R == expected_n and m.orig_C == expected_k) or (m.R == expected_n and m.C == expected_k))) {
            return null;
        }
        return .{
            .words = sh.weights_buf.view(@intCast(m.word_off * 4)),
            .scales = sh.scales_buf.view(@as(usize, m.sc_off) * 2),
            .su = if (m.hasSu()) sh.su_sv_buf.view(@as(usize, m.su_off) * 2) else null,
            .sv = if (m.hasSv()) sh.su_sv_buf.view(@as(usize, m.sv_off) * 2) else null,
            .lut_fp16 = self.tables_buf.view(lut_fp16_byte_offset),
            .rb_rates = if (m.isPerRowblkRate()) sh.rb_rates_buf.view(e.rb_rates_off) else null,
            .rb_woffs = if (m.isPerRowblkRate()) sh.rb_woffs_buf.view(@as(usize, e.rb_woffs_off) * 8) else null,
            .n = m.R,
            .k = m.C,
            .orig_n = m.orig_R,
            .orig_k = m.orig_C,
            .rate_x2 = @intCast(m.rate_x2),
            .flags = m.flags,
        };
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
        self.tables_buf.deinit();
        self.tables_map.deinit();
    }
};

// ============================================================================
// Unit Tests
// ============================================================================
test "canonical PWV5 v5 LUT checksum and header validation" {
    var tbl = buildCanonicalPwV5();
    try std.testing.expectEqual(canonical_payload_xxh64, tbl.payload_xxh64);

    const bytes = std.mem.asBytes(&tbl);
    try std.testing.expectEqual(@as(usize, 16384), bytes.len);
    try std.testing.expectEqual(canonical_pwv5_xxh64, xxh64(bytes, 0));
    try validatePwV5Tables(bytes);

    // Flipping a single payload bit must fail checksum verification
    tbl.lut_fp16[17] ^= 1;
    try std.testing.expectError(error.Tfq5ChecksumMismatch, validatePwV5Tables(std.mem.asBytes(&tbl)));
}

test "TFP5 header and uniform tensor metadata validation" {
    const alloc = std.testing.allocator;
    const R: u32 = 256;
    const C: u32 = 128;
    const rate_x2: u32 = 6; // 3.0 bpw
    const sc_count: u64 = (R / 128) * (C / 128);
    const wd_count: u64 = tensorU32Words(R, C, rate_x2);

    const off_meta: u64 = 64;
    const off_scales: u64 = page_size;
    const off_su_sv: u64 = 2 * page_size;
    const off_weights: u64 = 3 * page_size;
    const total_len: usize = @intCast(off_weights + align16K(@intCast(wd_count * 4)));

    const buf = try alloc.alloc(u8, total_len);
    defer alloc.free(buf);
    @memset(buf, 0);

    var hdr = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = 1,
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = sc_count,
        .total_weight_words = wd_count,
    };
    @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));

    var meta = std.mem.zeroes(Tfp5TensorMeta);
    @memcpy(meta.name[0.."layers.0.wo".len], "layers.0.wo");
    meta.R = R;
    meta.C = C;
    meta.orig_R = R;
    meta.orig_C = C;
    meta.rate_x2 = rate_x2;
    meta.flags = flag_has_su | flag_has_sv;
    meta.sc_off = 0;
    meta.su_off = 0;
    meta.sv_off = C;
    meta.word_off = 0;
    meta.word_count = wd_count;

    const parsed_hdr = try validateTfp5Header(buf);
    try validateTfp5TensorMeta(&parsed_hdr, buf, &meta, null, null);

    // Corrupt magic must fail
    hdr.magic = 0xDEADBEEF;
    @memcpy(buf[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));
    try std.testing.expectError(error.Tfq5BadMagic, validateTfp5Header(buf));
}

test "FLAG_PER_ROWBLK_RATE write and validate ABI" {
    const nbr: u32 = 5; // non-multiple of 8 to verify 3-byte zero padding
    const nbc: u32 = 4;
    const rates = [5]u8{ 3, 5, 6, 8, 10 };
    try std.testing.expectEqual(@as(u64, 3), rowblkMetaPadBytes(nbr));
    try std.testing.expectEqual(@as(u64, 8 + 6 * 8), rowblkMetaBytes(nbr));

    var raw: [64]u8 = @splat(0xAA);
    const total_words = try writeRowblkMeta(&rates, nbr, nbc, &raw);
    const expected_words: u64 = @as(u64, nbc) * 256 * (3 + 5 + 6 + 8 + 10);
    try std.testing.expectEqual(expected_words, total_words);

    var out_r: [5]u8 = undefined;
    var out_w: [6]u64 = undefined;
    try std.testing.expect(validateRowblkMeta(&raw, nbr, nbc, total_words, &out_r, &out_w));
    try std.testing.expectEqualSlices(u8, &rates, &out_r);
    try std.testing.expectEqual(@as(u64, 0), out_w[0]);
    try std.testing.expectEqual(total_words, out_w[5]);

    // Non-zero pad byte must fail validation
    raw[nbr] = 1;
    try std.testing.expect(!validateRowblkMeta(&raw, nbr, nbc, total_words, null, null));
    raw[nbr] = 0;

    // Invalid rate_x2 = 11 must fail validation
    raw[2] = 11;
    try std.testing.expect(!validateRowblkMeta(&raw, nbr, nbc, total_words, null, null));
}

test "Weyl trellis decode matches sequential shift register across all 8 rates (1.5..5.0 bpw)" {
    var prng = std.Random.DefaultPrng.init(0x5A5A2026);
    const rand = prng.random();

    for (3..11) |r_usize| {
        const rate_x2: u32 = @intCast(r_usize);
        const ke = rateKEven(rate_x2);
        const ko = rateKOdd(rate_x2);
        var syms: [256]u32 = undefined;
        for (0..256) |p| {
            const k: u5 = @intCast(if ((p & 1) != 0) ko else ke);
            syms[p] = rand.int(u32) & ((@as(u32, 1) << k) - 1);
        }

        var words: [40]u32 = @splat(0);
        packTileSymbols(&syms, rate_x2, &words);

        // Sequential shift-register reference
        var state: u32 = seed_init;
        var seq_lut: [256]u16 = undefined;
        for (0..256) |p| {
            const k: u5 = @intCast(if ((p & 1) != 0) ko else ke);
            state = ((state << k) | syms[p]) & 0xFFFF;
            seq_lut[p] = tables.canonical_lut_fp16[(state *% mul_const) >> lut_shift];
        }

        // Branchless lane decoder must match every weight bit-for-bit
        for (0..32) |lane| {
            const got = decodeLane8Cpu(&words, &tables.canonical_lut_fp16, rate_x2, @intCast(lane));
            for (0..8) |j| {
                try std.testing.expectEqual(seq_lut[lane * 8 + j], got[j]);
            }
        }
    }

    // Verify FWHT-128 is an exact involution (H @ H == I)
    var v: [128]f32 = undefined;
    var orig: [128]f32 = undefined;
    for (0..128) |i| {
        v[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.125;
        orig[i] = v[i];
    }
    fwht128Cpu(&v);
    fwht128Cpu(&v);
    for (0..128) |i| {
        try std.testing.expectApproxEqAbs(orig[i], v[i], 1e-5);
    }
}

test "2-proj Ergo MoE shard discovery and 3-proj SwiGLU MoE shard parsing" {
    try std.testing.expectEqual(@as(?u32, 1), parseMoeLayerFilename("moe_L01.tffp5"));
    try std.testing.expectEqual(@as(?u32, 63), parseMoeLayerFilename("moe_L63.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeLayerFilename("dense_00.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeLayerFilename("moe_L01.tffpw"));

    const alloc = std.testing.allocator;
    const E: u32 = 4;
    const H: u32 = 256;
    const I: u32 = 128;
    const rate_x2: u32 = 6;
    const up_words = tensorU32Words(I, H, rate_x2);
    const dn_words = tensorU32Words(H, I, rate_x2);
    const sc_per = (I / 128) * (H / 128);

    // 1. Synthetic 2-proj Ergo MoE shard (e000.up, e000.down, ..., e003.up, e003.down)
    var metas_2p: [E * 2]Tfp5TensorMeta = undefined;
    var w_cur: u64 = 0;
    var sc_cur: u32 = 0;
    var sv_cur: u32 = 0;
    for (0..E) |e| {
        var mu = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&mu.name, "e{d:0>3}.up", .{e});
        mu.R = I;
        mu.C = H;
        mu.orig_R = I;
        mu.orig_C = H;
        mu.rate_x2 = rate_x2;
        mu.flags = flag_has_su | flag_has_sv;
        mu.sc_off = sc_cur;
        mu.su_off = sv_cur;
        mu.sv_off = sv_cur + H;
        mu.word_off = w_cur;
        mu.word_count = up_words;
        sc_cur += sc_per;
        sv_cur += H + I;
        w_cur += up_words;
        metas_2p[2 * e + 0] = mu;

        var md = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&md.name, "e{d:0>3}.down", .{e});
        md.R = H;
        md.C = I;
        md.orig_R = H;
        md.orig_C = I;
        md.rate_x2 = rate_x2;
        md.flags = flag_has_su | flag_has_sv;
        md.sc_off = sc_cur;
        md.su_off = sv_cur;
        md.sv_off = sv_cur + I;
        md.word_off = w_cur;
        md.word_count = dn_words;
        sc_cur += sc_per;
        sv_cur += I + H;
        w_cur += dn_words;
        metas_2p[2 * e + 1] = md;
    }

    const hdr_2p = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = E * 2,
        .flags = 0,
        .off_meta = 64,
        .off_scales = page_size,
        .off_su_sv = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_scale_halfs = sc_cur,
        .total_weight_words = w_cur,
    };
    const dummy_file = try alloc.alloc(u8, @intCast(hdr_2p.off_weights + w_cur * 4));
    defer alloc.free(dummy_file);
    @memset(dummy_file, 0);

    var parsed_2p = try parseMoeShardMetas(alloc, &hdr_2p, dummy_file, &metas_2p);
    defer parsed_2p.deinit(alloc);
    try std.testing.expectEqual(E, parsed_2p.num_experts);
    try std.testing.expect(!parsed_2p.has_gate);
    try std.testing.expect(parsed_2p.gate_descs == null);
    try std.testing.expectEqual(H, parsed_2p.hidden_size);
    try std.testing.expectEqual(I, parsed_2p.moe_inter);
    try std.testing.expectEqual(@as(u32, 6), parsed_2p.up_descs[3].rate_x2);
    try std.testing.expectEqual(@as(u32, 6), parsed_2p.down_descs[3].rate_x2);

    // 2. Synthetic 3-proj SwiGLU MoE shard (e000.gate, e000.up, e000.down, ...)
    var metas_3p: [E * 3]Tfp5TensorMeta = undefined;
    w_cur = 0;
    sc_cur = 0;
    for (0..E) |e| {
        var mg = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&mg.name, "e{d:0>3}.gate", .{e});
        mg.R = I;
        mg.C = H;
        mg.orig_R = I;
        mg.orig_C = H;
        mg.rate_x2 = 8;
        mg.sc_off = sc_cur;
        mg.su_off = no_vec;
        mg.sv_off = no_vec;
        mg.word_off = w_cur;
        mg.word_count = tensorU32Words(I, H, 8);
        sc_cur += sc_per;
        w_cur += mg.word_count;
        metas_3p[3 * e + 0] = mg;

        var mu = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&mu.name, "e{d:0>3}.up", .{e});
        mu.R = I;
        mu.C = H;
        mu.orig_R = I;
        mu.orig_C = H;
        mu.rate_x2 = 6;
        mu.sc_off = sc_cur;
        mu.su_off = no_vec;
        mu.sv_off = no_vec;
        mu.word_off = w_cur;
        mu.word_count = tensorU32Words(I, H, 6);
        sc_cur += sc_per;
        w_cur += mu.word_count;
        metas_3p[3 * e + 1] = mu;

        var md = std.mem.zeroes(Tfp5TensorMeta);
        _ = try std.fmt.bufPrint(&md.name, "e{d:0>3}.down", .{e});
        md.R = H;
        md.C = I;
        md.orig_R = H;
        md.orig_C = I;
        md.rate_x2 = 6;
        md.sc_off = sc_cur;
        md.su_off = no_vec;
        md.sv_off = no_vec;
        md.word_off = w_cur;
        md.word_count = tensorU32Words(H, I, 6);
        sc_cur += sc_per;
        w_cur += md.word_count;
        metas_3p[3 * e + 2] = md;
    }

    const hdr_3p = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = E * 3,
        .flags = 0,
        .off_meta = 64,
        .off_scales = page_size,
        .off_su_sv = 2 * page_size,
        .off_weights = 3 * page_size,
        .total_scale_halfs = sc_cur,
        .total_weight_words = w_cur,
    };
    const dummy_file_3p = try alloc.alloc(u8, @intCast(hdr_3p.off_weights + w_cur * 4));
    defer alloc.free(dummy_file_3p);
    @memset(dummy_file_3p, 0);

    var parsed_3p = try parseMoeShardMetas(alloc, &hdr_3p, dummy_file_3p, &metas_3p);
    defer parsed_3p.deinit(alloc);
    try std.testing.expectEqual(E, parsed_3p.num_experts);
    try std.testing.expect(parsed_3p.has_gate);
    try std.testing.expect(parsed_3p.gate_descs != null);
    try std.testing.expectEqual(@as(u32, 8), parsed_3p.gate_descs.?[2].rate_x2);
    try std.testing.expectEqual(@as(u32, 6), parsed_3p.up_descs[2].rate_x2);
}

test "Metal GPU live verification: tfq5_gemv_bf16 (mixed rate + su/sv), tfq5_gemm_bf16, and MoE kernels" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return; // skip gracefully only if no Metal device
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib.deinit();

    const p_gemv = try ctx.makePipeline(lib, "tfq5_gemv_bf16");
    defer p_gemv.deinit();
    const p_gemm = try ctx.makePipeline(lib, "tfq5_gemm_bf16");
    defer p_gemm.deinit();
    const p_up_relu2 = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_bf16");
    defer p_up_relu2.deinit();
    const p_dn_f32 = try ctx.makePipeline(lib, "tfq5_moe_down_f32");
    defer p_dn_f32.deinit();
    const p_dn_rms = try ctx.makePipeline(lib, "tfq5_moe_down_rmsnorm_sum_bf16");
    defer p_dn_rms.deinit();
    const p_gu_silu = try ctx.makePipeline(lib, "tfq5_moe_gate_up_silu_bf16");
    defer p_gu_silu.deinit();
    const p_dn_sum = try ctx.makePipeline(lib, "tfq5_moe_down_sum_bf16");
    defer p_dn_sum.deinit();

    const R: u32 = 256;
    const C: u32 = 256;
    const nbr: u32 = R / 128; // 2
    const nbc: u32 = C / 128; // 2
    const rb_rates = [2]u8{ 3, 10 }; // 1.5 bpw on rb=0, 5.0 bpw on rb=1
    const rb_woffs = [3]u64{ 0, @as(u64, nbc) * 256 * 3, @as(u64, nbc) * 256 * (3 + 10) };
    const total_words: usize = @intCast(rb_woffs[2]);

    const alloc = std.testing.allocator;
    const words = try alloc.alloc(u32, total_words);
    defer alloc.free(words);
    var prng = std.Random.DefaultPrng.init(0x7F05BEEF);
    const rand = prng.random();
    for (words) |*w| w.* = rand.int(u32);

    var scales: [nbr * nbc]u16 = undefined;
    for (&scales, 0..) |*s, i| {
        const h: f16 = @floatCast(0.25 + 0.1 * @as(f32, @floatFromInt(i)));
        s.* = @bitCast(h);
    }
    var su: [C]u16 = undefined;
    var sv: [R]u16 = undefined;
    for (0..C) |i| {
        const h: f16 = @floatCast(0.75 + 0.002 * @as(f32, @floatFromInt(i)));
        su[i] = @bitCast(h);
    }
    for (0..R) |i| {
        const h: f16 = @floatCast(1.25 - 0.0015 * @as(f32, @floatFromInt(i)));
        sv[i] = @bitCast(h);
    }

    const rows: u32 = 3;
    var x_bf16: [rows * C]u16 = undefined;
    var x_f32: [rows * C]f32 = undefined;
    for (0..rows * C) |i| {
        const v: f32 = @sin(@as(f32, @floatFromInt(i)) * 0.037) * 1.5;
        const u: u32 = @bitCast(v);
        const bf: u16 = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
        x_bf16[i] = bf;
        x_f32[i] = @bitCast(@as(u32, bf) << 16);
    }

    // CPU reference for all 3 rows (mixed rate + su + sv)
    var y_ref: [rows * R]f32 = undefined;
    for (0..rows) |r| {
        matvecCpu(
            words,
            &scales,
            &su,
            &sv,
            &tables.canonical_lut_fp16,
            &rb_rates,
            &rb_woffs,
            R,
            C,
            0,
            x_f32[r * C ..][0..C],
            y_ref[r * R ..][0..R],
        );
    }

    const b_w = try allocOrCopySlice(&ctx, u32, words);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, &scales);
    defer b_sc.deinit();
    const b_su = try allocOrCopySlice(&ctx, u16, &su);
    defer b_su.deinit();
    const b_sv = try allocOrCopySlice(&ctx, u16, &sv);
    defer b_sv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &tables.canonical_lut_fp16);
    defer b_lut.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, &rb_rates);
    defer b_rbr.deinit();
    const b_rbw = try allocOrCopySlice(&ctx, u64, &rb_woffs);
    defer b_rbw.deinit();
    const b_x = try allocOrCopySlice(&ctx, u16, &x_bf16);
    defer b_x.deinit();
    const b_y1 = try ctx.allocBuffer(R * 2);
    defer b_y1.deinit();
    const b_ym = try ctx.allocBuffer(rows * R * 2);
    defer b_ym.deinit();
    ctx.commitResidency();

    const Params = extern struct {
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
        ksplit: u32,
        row_off: u32,
        k_off: u32,
        pad0: u32 = 0,
    };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    // 1. Single-row mixed-rate GEMV
    enc.setPipeline(p_gemv);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_su, 0, 2);
    enc.setBuffer(b_sv, 0, 3);
    enc.setBuffer(b_lut, 0, 4);
    enc.setBuffer(b_rbr, 0, 5);
    enc.setBuffer(b_rbw, 0, 6);
    enc.setBuffer(b_x, 0, 7);
    enc.setBuffer(b_y1, 0, 8);
    enc.setValue(Params{
        .rows = 1,
        .n = R,
        .k = C,
        .orig_n = R,
        .orig_k = C,
        .ldx = C,
        .ldo = R,
        .rate_x2 = 0,
        .has_su = 1,
        .has_sv = 1,
        .is_mixed = 1,
        .add_res = 0,
        .ksplit = 1,
        .row_off = 0,
        .k_off = 0,
    }, 9);
    enc.dispatchGroups(.{ .width = nbr, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // 2. Multi-row mixed-rate simdgroup_matrix GEMM (rows = 3)
    enc.setPipeline(p_gemm);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_su, 0, 2);
    enc.setBuffer(b_sv, 0, 3);
    enc.setBuffer(b_lut, 0, 4);
    enc.setBuffer(b_rbr, 0, 5);
    enc.setBuffer(b_rbw, 0, 6);
    enc.setBuffer(b_x, 0, 7);
    enc.setBuffer(b_ym, 0, 8);
    enc.setValue(Params{
        .rows = rows,
        .n = R,
        .k = C,
        .orig_n = R,
        .orig_k = C,
        .ldx = C,
        .ldo = R,
        .rate_x2 = 0,
        .has_su = 1,
        .has_sv = 1,
        .is_mixed = 1,
        .add_res = 0,
        .ksplit = 1,
        .row_off = 0,
        .k_off = 0,
    }, 9);
    enc.dispatchGroups(.{ .width = nbr, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const got_y1 = b_y1.slice(u16, R);
    for (0..R) |i| {
        const gf: f32 = @bitCast(@as(u32, got_y1[i]) << 16);
        try std.testing.expectApproxEqAbs(y_ref[i], gf, 0.08);
    }

    const got_ym = b_ym.slice(u16, rows * R);
    for (0..rows * R) |i| {
        const gf: f32 = @bitCast(@as(u32, got_ym[i]) << 16);
        try std.testing.expectApproxEqAbs(y_ref[i], gf, 0.08);
    }
}

test "Metal GPU live verification: Ergo 2-proj ReLU2+RMSNorm MoE (fused & split) and 3-proj SwiGLU MoE" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib5 = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib5.deinit();
    const libe = try ctx.compileSource(shaders.ergo, .precise);
    defer libe.deinit();

    const p_up_relu2 = try ctx.makePipeline(lib5, "tfq5_moe_up_relu2_bf16");
    defer p_up_relu2.deinit();
    const p_dn_f32 = try ctx.makePipeline(lib5, "tfq5_moe_down_f32");
    defer p_dn_f32.deinit();
    const p_dn_rms = try ctx.makePipeline(lib5, "tfq5_moe_down_rmsnorm_sum_bf16");
    defer p_dn_rms.deinit();
    const p_gu_silu = try ctx.makePipeline(lib5, "tfq5_moe_gate_up_silu_bf16");
    defer p_gu_silu.deinit();
    const p_dn_sum = try ctx.makePipeline(lib5, "tfq5_moe_down_sum_bf16");
    defer p_dn_sum.deinit();
    const p_ergo_comb = try ctx.makePipeline(libe, "ergo_expert_rmsnorm_weighted_sum_f32");
    defer p_ergo_comb.deinit();

    const H: u32 = 128;
    const I: u32 = 128;
    const E: u32 = 4;
    const top_k: u32 = 2;
    const rate_x2: u32 = 6; // 3.0 bpw
    const blk_words: usize = @intCast(tensorU32Words(128, 128, rate_x2)); // 1536 words per 128x128 tensor
    const n_tensors: usize = E * 3; // gate, up, down for each expert

    const alloc = std.testing.allocator;
    const words = try alloc.alloc(u32, n_tensors * blk_words);
    defer alloc.free(words);
    var prng = std.Random.DefaultPrng.init(0xE0602026);
    const rand = prng.random();
    for (words) |*w| w.* = rand.int(u32);

    var scales: [n_tensors]u16 = undefined;
    for (&scales, 0..) |*s, i| {
        const h: f16 = @floatCast(0.2 + 0.03 * @as(f32, @floatFromInt(i)));
        s.* = @bitCast(h);
    }

    var su_sv: [n_tensors * 256]u16 = undefined;
    for (&su_sv, 0..) |*v, i| {
        const h: f16 = @floatCast(0.85 + 0.001 * @as(f32, @floatFromInt(i % 256)));
        v.* = @bitCast(h);
    }

    var gate_descs: [E]ExpertDesc = undefined;
    var up_descs: [E]ExpertDesc = undefined;
    var down_descs: [E]ExpertDesc = undefined;
    for (0..E) |e| {
        const g_idx = e * 3 + 0;
        const u_idx = e * 3 + 1;
        const d_idx = e * 3 + 2;
        gate_descs[e] = .{ .word_off = @intCast(g_idx * blk_words), .sc_off = @intCast(g_idx), .su_off = @intCast(g_idx * 256), .sv_off = @intCast(g_idx * 256 + 128), .rate_x2 = rate_x2, .flags = flag_has_su | flag_has_sv };
        up_descs[e] = .{ .word_off = @intCast(u_idx * blk_words), .sc_off = @intCast(u_idx), .su_off = @intCast(u_idx * 256), .sv_off = @intCast(u_idx * 256 + 128), .rate_x2 = rate_x2, .flags = flag_has_su | flag_has_sv };
        down_descs[e] = .{ .word_off = @intCast(d_idx * blk_words), .sc_off = @intCast(d_idx), .su_off = @intCast(d_idx * 256), .sv_off = @intCast(d_idx * 256 + 128), .rate_x2 = rate_x2, .flags = flag_has_su | flag_has_sv };
    }

    var x_bf16: [H]u16 = undefined;
    var x_f32: [H]f32 = undefined;
    for (0..H) |i| {
        const fv = @sin(@as(f32, @floatFromInt(i)) * 0.09) * 1.2;
        const u: u32 = @bitCast(fv);
        x_bf16[i] = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
        x_f32[i] = @bitCast(@as(u32, x_bf16[i]) << 16);
    }

    var norm_scales: [E * H]u16 = undefined;
    for (0..E * H) |i| {
        const fv: f32 = 0.9 + 0.002 * @as(f32, @floatFromInt(i % H));
        const u: u32 = @bitCast(fv);
        norm_scales[i] = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
    }

    const inds = [top_k]u32{ 3, 1 };
    const wts = [top_k]f32{ 1.75, 1.0784271 };
    const eps: f32 = 1e-12;

    // CPU reference for Ergo 2-proj ReLU^2 + per-expert RMSNorm + weighted sum
    var ergo_ref: [H]f32 = @splat(0.0);
    // CPU reference for 3-proj SwiGLU MoE
    var swiglu_ref: [H]f32 = @splat(0.0);

    for (0..top_k) |slot| {
        const e = inds[slot];
        const gd = gate_descs[e];
        const ud = up_descs[e];
        const dd = down_descs[e];

        var u_out: [I]f32 = undefined;
        matvecCpu(
            words[@intCast(ud.word_off) ..][0..blk_words],
            scales[ud.sc_off..][0..1],
            su_sv[ud.su_off..][0..H],
            su_sv[ud.sv_off..][0..I],
            &tables.canonical_lut_fp16,
            null,
            null,
            I,
            H,
            rate_x2,
            &x_f32,
            &u_out,
        );
        var act_ergo: [I]f32 = undefined;
        for (0..I) |j| {
            const r = @max(u_out[j], 0.0);
            const rr = r * r;
            const u_bits: u32 = @bitCast(rr);
            const bf: u16 = @truncate((u_bits +% 0x7FFF +% ((u_bits >> 16) & 1)) >> 16);
            act_ergo[j] = @bitCast(@as(u32, bf) << 16);
        }
        var d_out: [H]f32 = undefined;
        matvecCpu(
            words[@intCast(dd.word_off) ..][0..blk_words],
            scales[dd.sc_off..][0..1],
            su_sv[dd.su_off..][0..I],
            su_sv[dd.sv_off..][0..H],
            &tables.canonical_lut_fp16,
            null,
            null,
            H,
            I,
            rate_x2,
            &act_ergo,
            &d_out,
        );
        var sq: f32 = 0.0;
        for (d_out) |v| sq = @mulAdd(f32, v, v, sq);
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(H)) + eps);
        for (0..H) |c| {
            const sc_f: f32 = @bitCast(@as(u32, norm_scales[e * H + c]) << 16);
            const yn_raw = d_out[c] * inv * sc_f;
            const yb: u32 = @bitCast(yn_raw);
            const ybf: u16 = @truncate((yb +% 0x7FFF +% ((yb >> 16) & 1)) >> 16);
            const ynf: f32 = @bitCast(@as(u32, ybf) << 16);
            ergo_ref[c] += wts[slot] * ynf;
        }

        // 3-proj SwiGLU reference
        var g_out: [I]f32 = undefined;
        matvecCpu(
            words[@intCast(gd.word_off) ..][0..blk_words],
            scales[gd.sc_off..][0..1],
            su_sv[gd.su_off..][0..H],
            su_sv[gd.sv_off..][0..I],
            &tables.canonical_lut_fp16,
            null,
            null,
            I,
            H,
            rate_x2,
            &x_f32,
            &g_out,
        );
        var act_sw: [I]f32 = undefined;
        for (0..I) |j| {
            const sv_act = (g_out[j] / (1.0 + @exp(-g_out[j]))) * u_out[j];
            const sb: u32 = @bitCast(sv_act);
            const sbf: u16 = @truncate((sb +% 0x7FFF +% ((sb >> 16) & 1)) >> 16);
            act_sw[j] = @bitCast(@as(u32, sbf) << 16);
        }
        var sw_d: [H]f32 = undefined;
        matvecCpu(
            words[@intCast(dd.word_off) ..][0..blk_words],
            scales[dd.sc_off..][0..1],
            su_sv[dd.su_off..][0..I],
            su_sv[dd.sv_off..][0..H],
            &tables.canonical_lut_fp16,
            null,
            null,
            H,
            I,
            rate_x2,
            &act_sw,
            &sw_d,
        );
        for (0..H) |c| swiglu_ref[c] += wts[slot] * sw_d[c];
    }

    const b_w = try allocOrCopySlice(&ctx, u32, words);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, &scales);
    defer b_sc.deinit();
    const b_susv = try allocOrCopySlice(&ctx, u16, &su_sv);
    defer b_susv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &tables.canonical_lut_fp16);
    defer b_lut.deinit();
    const b_dummy = try ctx.allocBuffer(64);
    defer b_dummy.deinit();
    const b_gd = try allocOrCopySlice(&ctx, ExpertDesc, &gate_descs);
    defer b_gd.deinit();
    const b_ud = try allocOrCopySlice(&ctx, ExpertDesc, &up_descs);
    defer b_ud.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &down_descs);
    defer b_dd.deinit();
    const b_x = try allocOrCopySlice(&ctx, u16, &x_bf16);
    defer b_x.deinit();
    const b_inds = try allocOrCopySlice(&ctx, u32, &inds);
    defer b_inds.deinit();
    const b_wts = try allocOrCopySlice(&ctx, f32, &wts);
    defer b_wts.deinit();
    const b_nsc = try allocOrCopySlice(&ctx, u16, &norm_scales);
    defer b_nsc.deinit();

    const b_act = try ctx.allocBuffer(top_k * I * 2);
    defer b_act.deinit();
    const b_yf32 = try ctx.allocBuffer(top_k * H * 4);
    defer b_yf32.deinit();
    const b_yscr = try ctx.allocBuffer(2 * H * 4);
    defer b_yscr.deinit();
    const b_out_split = try ctx.allocBuffer(H * 2);
    defer b_out_split.deinit();
    const b_out_fused = try ctx.allocBuffer(H * 2);
    defer b_out_fused.deinit();
    const b_act_sw = try ctx.allocBuffer(top_k * I * 2);
    defer b_act_sw.deinit();
    const b_out_sw = try ctx.allocBuffer(H * 2);
    defer b_out_sw.deinit();
    ctx.commitResidency();

    const MoeP = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32, eps: f32 };
    const CombP = extern struct { rows: u32, hidden: u32, top_k: u32, eps: f32 };

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    // Ergo up + ReLU^2
    enc.setPipeline(p_up_relu2);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_ud, 0, 6);
    enc.setBuffer(b_x, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_act, 0, 9);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = eps }, 10);
    enc.dispatchGroups(.{ .width = 1, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    // Path A: high-occupancy parallel tfq5_moe_down_f32 -> ergo_expert_rmsnorm_weighted_sum_f32
    enc.setPipeline(p_dn_f32);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_yf32, 0, 9);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = eps }, 10);
    enc.dispatchGroups(.{ .width = 1, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_ergo_comb);
    enc.setBuffer(b_yf32, 0, 0);
    enc.setBuffer(b_inds, 0, 1);
    enc.setBuffer(b_wts, 0, 2);
    enc.setBuffer(b_nsc, 0, 3);
    enc.setBuffer(b_out_split, 0, 4);
    enc.setValue(CombP{ .rows = 1, .hidden = H, .top_k = top_k, .eps = eps }, 5);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    // Path B: single-dispatch fused tfq5_moe_down_rmsnorm_sum_bf16
    enc.setPipeline(p_dn_rms);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_wts, 0, 9);
    enc.setBuffer(b_nsc, 0, 10);
    enc.setBuffer(b_yscr, 0, 11);
    enc.setBuffer(b_out_fused, 0, 12);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = eps }, 13);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    // 3-proj SwiGLU MoE: gate+up+silu -> down_sum
    enc.setPipeline(p_gu_silu);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_gd, 0, 6);
    enc.setBuffer(b_ud, 0, 7);
    enc.setBuffer(b_x, 0, 8);
    enc.setBuffer(b_inds, 0, 9);
    enc.setBuffer(b_act_sw, 0, 10);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = I, .k = H, .orig_n = I, .orig_k = H, .add_res = 0, .eps = eps }, 11);
    enc.dispatchGroups(.{ .width = 1, .height = top_k, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_dn_sum);
    enc.setBuffer(b_w, 0, 0);
    enc.setBuffer(b_sc, 0, 1);
    enc.setBuffer(b_susv, 0, 2);
    enc.setBuffer(b_lut, 0, 3);
    enc.setBuffer(b_dummy, 0, 4);
    enc.setBuffer(b_dummy, 0, 5);
    enc.setBuffer(b_dd, 0, 6);
    enc.setBuffer(b_act_sw, 0, 7);
    enc.setBuffer(b_inds, 0, 8);
    enc.setBuffer(b_wts, 0, 9);
    enc.setBuffer(b_out_sw, 0, 10);
    enc.setValue(MoeP{ .rows = 1, .top_k = top_k, .n = H, .k = I, .orig_n = H, .orig_k = I, .add_res = 0, .eps = eps }, 11);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const got_split = b_out_split.slice(u16, H);
    const got_fused = b_out_fused.slice(u16, H);
    const got_sw = b_out_sw.slice(u16, H);

    for (0..H) |c| {
        // Split and fused Ergo MoE GPU kernels must agree bit-for-bit!
        try std.testing.expectEqual(got_split[c], got_fused[c]);
        const gf: f32 = @bitCast(@as(u32, got_fused[c]) << 16);
        try std.testing.expectApproxEqAbs(ergo_ref[c], gf, 0.05);
        const sf: f32 = @bitCast(@as(u32, got_sw[c]) << 16);
        try std.testing.expectApproxEqAbs(swiglu_ref[c], sf, @max(@as(f32, 0.05), @abs(swiglu_ref[c]) * 0.01));
    }
}

test "Metal GPU live verification: bit-exact batched Ergo MoE prefill (all rates 3..10, mixed rowblk, su/sv, unpadded, M=16/21/32/64)" {
    const shaders = @import("shaders");
    var ctx = mtl.Context.init(256) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.tfq5, .fast);
    defer lib.deinit();

    const p_up_dec = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_bf16");
    defer p_up_dec.deinit();
    const p_dn_dec = try ctx.makePipeline(lib, "tfq5_moe_down_f32");
    defer p_dn_dec.deinit();
    const p_bucket = try ctx.makePipeline(lib, "tfq5_moe_bucket_tokens");
    defer p_bucket.deinit();
    const p_up_bat = try ctx.makePipeline(lib, "tfq5_moe_up_relu2_batched_bf16");
    defer p_up_bat.deinit();
    const p_dn_bat = try ctx.makePipeline(lib, "tfq5_moe_down_batched_f32");
    defer p_dn_bat.deinit();

    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_B47C_E260);
    const rand = prng.random();

    // Canonical LUT in [-2, 2]
    var lut: [2048]u16 = undefined;
    for (0..2048) |i| {
        const v: f32 = (@as(f32, @floatFromInt(i)) / 2047.0) * 4.0 - 2.0;
        lut[i] = @bitCast(@as(f16, @floatCast(v)));
    }

    // 10 experts covering ALL 8 uniform rates (3..10), mixed per-rowblk rates, su/sv combinations,
    // plus unpadded orig_k=240 (k=256), orig_n_inter=244 (n=256), and intentionally empty expert 9!
    const E: u32 = 10;
    const top_k: u32 = 4;
    const orig_H: u32 = 240;
    const pad_H: u32 = 256;
    const orig_I: u32 = 244;
    const pad_I: u32 = 256;
    const n_rb_H: u32 = pad_H / 128;
    const n_rb_I: u32 = pad_I / 128;
    const max_M: u32 = 64;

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

    var up_descs: [E]ExpertDesc = undefined;
    var dn_descs: [E]ExpertDesc = undefined;

    for (0..E) |e| {
        // Up projection: [pad_I, pad_H]
        const up_mixed = (e == 8);
        const up_rate: u32 = if (e < 8) @intCast(3 + e) else 6;
        const up_has_su = (e % 2 == 0);
        const up_has_sv = (e % 3 != 0);
        const up_woff: u64 = w_list.items.len;
        const up_scoff: u32 = @intCast(sc_list.items.len);
        const up_suoff: u32 = if (up_has_su) @intCast(susv_list.items.len) else no_vec;
        if (up_has_su) {
            for (0..pad_H) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const up_svoff: u32 = if (up_has_sv) @intCast(susv_list.items.len) else no_vec;
        if (up_has_sv) {
            for (0..pad_I) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const up_rbr_off: u32 = @intCast(rb_rates.items.len);
        const up_rbw_off: u32 = @intCast(rb_woffs.items.len);
        if (up_mixed) {
            var rel_w: u64 = 0;
            for (0..n_rb_I) |rb| {
                const r2: u8 = if (rb == 0) 3 else 9;
                try rb_rates.append(alloc, r2);
                try rb_woffs.append(alloc, rel_w);
                const nw: usize = @as(usize, n_rb_H) * 64 * 4 * r2;
                for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
                rel_w += nw;
            }
        } else {
            const nw: usize = @intCast(tensorU32Words(pad_I, pad_H, @intCast(up_rate)));
            for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
        }
        for (0..n_rb_I * n_rb_H) |_| try sc_list.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.03))));
        up_descs[e] = .{
            .word_off = up_woff,
            .sc_off = up_scoff,
            .su_off = up_suoff,
            .sv_off = up_svoff,
            .rate_x2 = if (up_mixed) 0 else up_rate,
            .flags = (if (up_has_su) flag_has_su else 0) | (if (up_has_sv) flag_has_sv else 0) | (if (up_mixed) flag_per_rowblk_rate else 0),
            .rb_rates_off = up_rbr_off,
            .rb_woffs_off = up_rbw_off,
        };

        // Down projection: [pad_H, pad_I]
        const dn_mixed = (e == 7);
        const dn_rate: u32 = if (e < 8) @intCast(10 - e) else 5;
        const dn_has_su = (e % 3 != 1);
        const dn_has_sv = (e % 2 == 1);
        const dn_woff: u64 = w_list.items.len;
        const dn_scoff: u32 = @intCast(sc_list.items.len);
        const dn_suoff: u32 = if (dn_has_su) @intCast(susv_list.items.len) else no_vec;
        if (dn_has_su) {
            for (0..pad_I) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const dn_svoff: u32 = if (dn_has_sv) @intCast(susv_list.items.len) else no_vec;
        if (dn_has_sv) {
            for (0..pad_H) |_| try susv_list.append(alloc, @bitCast(@as(f16, @floatCast(0.6 + rand.float(f32) * 0.8))));
        }
        const dn_rbr_off: u32 = @intCast(rb_rates.items.len);
        const dn_rbw_off: u32 = @intCast(rb_woffs.items.len);
        if (dn_mixed) {
            var rel_w: u64 = 0;
            for (0..n_rb_H) |rb| {
                const r2: u8 = if (rb == 0) 4 else 10;
                try rb_rates.append(alloc, r2);
                try rb_woffs.append(alloc, rel_w);
                const nw: usize = @as(usize, n_rb_I) * 64 * 4 * r2;
                for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
                rel_w += nw;
            }
        } else {
            const nw: usize = @intCast(tensorU32Words(pad_H, pad_I, @intCast(dn_rate)));
            for (0..nw) |_| try w_list.append(alloc, rand.int(u32));
        }
        for (0..n_rb_H * n_rb_I) |_| try sc_list.append(alloc, @bitCast(@as(f16, @floatCast(0.02 + rand.float(f32) * 0.03))));
        dn_descs[e] = .{
            .word_off = dn_woff,
            .sc_off = dn_scoff,
            .su_off = dn_suoff,
            .sv_off = dn_svoff,
            .rate_x2 = if (dn_mixed) 0 else dn_rate,
            .flags = (if (dn_has_su) flag_has_su else 0) | (if (dn_has_sv) flag_has_sv else 0) | (if (dn_mixed) flag_per_rowblk_rate else 0),
            .rb_rates_off = dn_rbr_off,
            .rb_woffs_off = dn_rbw_off,
        };
    }

    const x_host = try alloc.alloc(u16, @as(usize, max_M) * orig_H);
    defer alloc.free(x_host);
    for (x_host) |*v| {
        const f: f32 = (rand.float(f32) - 0.5) * 2.0;
        const u: u32 = @bitCast(f);
        v.* = @intCast((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
    }

    // Skewed routing: expert 0 gets EVERY token (cnt > 20 -> multi-tile), expert 9 gets ZERO tokens!
    const inds_host = try alloc.alloc(u32, @as(usize, max_M) * top_k);
    defer alloc.free(inds_host);
    for (0..max_M) |m_i| {
        inds_host[m_i * top_k + 0] = 0; // hot expert (always active)
        inds_host[m_i * top_k + 1] = @intCast(1 + (m_i % 8));
        inds_host[m_i * top_k + 2] = @intCast(1 + ((m_i + 3) % 8));
        inds_host[m_i * top_k + 3] = @intCast(1 + ((m_i + 6) % 8));
    }

    const b_w = try allocOrCopySlice(&ctx, u32, w_list.items);
    defer b_w.deinit();
    const b_sc = try allocOrCopySlice(&ctx, u16, sc_list.items);
    defer b_sc.deinit();
    const b_susv = try allocOrCopySlice(&ctx, u16, susv_list.items);
    defer b_susv.deinit();
    const b_lut = try allocOrCopySlice(&ctx, u16, &lut);
    defer b_lut.deinit();
    const b_rbr = try allocOrCopySlice(&ctx, u8, rb_rates.items);
    defer b_rbr.deinit();
    const b_rbw = try allocOrCopySlice(&ctx, u64, rb_woffs.items);
    defer b_rbw.deinit();
    const b_ud = try allocOrCopySlice(&ctx, ExpertDesc, &up_descs);
    defer b_ud.deinit();
    const b_dd = try allocOrCopySlice(&ctx, ExpertDesc, &dn_descs);
    defer b_dd.deinit();
    const b_x = try allocOrCopySlice(&ctx, u16, x_host);
    defer b_x.deinit();
    const b_inds = try allocOrCopySlice(&ctx, u32, inds_host);
    defer b_inds.deinit();
    const b_tiles = try ctx.allocBuffer(moeMaxTilesUsize(max_M, top_k, E) * @sizeOf(MoeTile));
    defer b_tiles.deinit();
    const b_buck = try ctx.allocBuffer(@as(usize, max_M) * top_k * 4);
    defer b_buck.deinit();
    const b_act_dec = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_I * 2);
    defer b_act_dec.deinit();
    const b_act_bat = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_I * 2);
    defer b_act_bat.deinit();
    const b_y_dec = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_H * 4);
    defer b_y_dec.deinit();
    const b_y_bat = try ctx.allocBuffer(@as(usize, max_M) * top_k * orig_H * 4);
    defer b_y_bat.deinit();
    ctx.commitResidency();

    const MoeP = extern struct {
        rows: u32,
        top_k: u32,
        n: u32,
        k: u32,
        orig_n: u32,
        orig_k: u32,
        add_res: u32,
        eps: f32,
    };

    const test_ms = [_]u32{ 16, 21, 32, 64 };
    for (test_ms) |M| {
        const up_p = MoeP{ .rows = M, .top_k = top_k, .n = pad_I, .k = pad_H, .orig_n = orig_I, .orig_k = orig_H, .add_res = 0, .eps = 1e-12 };
        const dn_p = MoeP{ .rows = M, .top_k = top_k, .n = pad_H, .k = pad_I, .orig_n = orig_H, .orig_k = orig_I, .add_res = 0, .eps = 1e-12 };
        const max_tiles = moeMaxTiles(M, top_k, E);

        // Poison batched output buffers before each run to catch any skipped writes.
        @memset(b_act_bat.slice(u16, @as(usize, M) * top_k * orig_I), 0xDEAD);
        @memset(b_y_bat.slice(u32, @as(usize, M) * top_k * orig_H), 0xDEADBEEF);

        var cb = ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        // Reference single-token decode kernels
        enc.setPipeline(p_up_dec);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_ud, 0, 6);
        enc.setBuffer(b_x, 0, 7);
        enc.setBuffer(b_inds, 0, 8);
        enc.setBuffer(b_act_dec, 0, 9);
        enc.setValue(up_p, 10);
        enc.dispatchGroups(.{ .width = n_rb_I, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_dec);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_dd, 0, 6);
        enc.setBuffer(b_act_dec, 0, 7);
        enc.setBuffer(b_inds, 0, 8);
        enc.setBuffer(b_y_dec, 0, 9);
        enc.setValue(dn_p, 10);
        enc.dispatchGroups(.{ .width = n_rb_H, .height = top_k, .depth = M }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        // Bit-exact batched path
        enc.setPipeline(p_bucket);
        enc.setBuffer(b_inds, 0, 0);
        enc.setBuffer(b_tiles, 0, 1);
        enc.setBuffer(b_buck, 0, 2);
        enc.setValue(MoeBucketParams{ .rows = M, .top_k = top_k, .n_experts = E }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_up_bat);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_ud, 0, 6);
        enc.setBuffer(b_x, 0, 7);
        enc.setBuffer(b_tiles, 0, 8);
        enc.setBuffer(b_buck, 0, 9);
        enc.setBuffer(b_act_bat, 0, 10);
        enc.setValue(up_p, 11);
        enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_I, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_dn_bat);
        enc.setBuffer(b_w, 0, 0);
        enc.setBuffer(b_sc, 0, 1);
        enc.setBuffer(b_susv, 0, 2);
        enc.setBuffer(b_lut, 0, 3);
        enc.setBuffer(b_rbr, 0, 4);
        enc.setBuffer(b_rbw, 0, 5);
        enc.setBuffer(b_dd, 0, 6);
        enc.setBuffer(b_act_bat, 0, 7);
        enc.setBuffer(b_tiles, 0, 8);
        enc.setBuffer(b_buck, 0, 9);
        enc.setBuffer(b_y_bat, 0, 10);
        enc.setValue(dn_p, 11);
        enc.dispatchGroups(.{ .width = max_tiles, .height = n_rb_H, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        try ctx.waitIdle();

        // Assert 100% BIT-FOR-BIT EQUALITY on BOTH BF16 ACT_OUT and FP32 Y_OUT!
        const act_d = b_act_dec.slice(u16, @as(usize, M) * top_k * orig_I);
        const act_b = b_act_bat.slice(u16, @as(usize, M) * top_k * orig_I);
        for (act_d, act_b) |d, b| {
            try std.testing.expectEqual(d, b);
        }
        const y_d = b_y_dec.slice(u32, @as(usize, M) * top_k * orig_H);
        const y_b = b_y_bat.slice(u32, @as(usize, M) * top_k * orig_H);
        for (y_d, y_b) |d, b| {
            try std.testing.expectEqual(d, b);
        }
    }
}
