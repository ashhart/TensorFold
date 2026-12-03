// Native TensorFold TFQ5 (PWV5 v5 + TFP5 v5, 1.5..5.0 bpw Weyl-Golden-Angle Gaussian Trellis)
// binary parser, XXH64 integrity verifier, CPU reference codec, and Vulkan GPU loader.
// Supports both 3-projection gated MoE (e{eee}.{gate,up,down}) and 2-projection Ergo MoE
// (has_gate=false, e{eee}.{up,down} in moe_L{ll}.tffp5), plus uniform & per-128-row-block
// mixed rates (FLAG_PER_ROWBLK_RATE).
const std = @import("std");
const builtin = @import("builtin");
const os = @import("os.zig");
const gpu = @import("gpu.zig");

const is_windows = builtin.os.tag == .windows;

pub const page_size: usize = 16384;
pub const magic_pwv5: u32 = 0x35565750; // "PWV5"
pub const magic_tfp5: u32 = 0x35504654; // "TFP5"
pub const format_version: u32 = 5;

pub const lut_size: u32 = 2048;
pub const lut_shift: u32 = 21;
pub const mul_const: u32 = 0x61C88647; // round((1 - phi^-1) * 2^32) | 1
pub const seed_init: u32 = 0x5A5A;

pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const no_vec: u32 = 0xFFFFFFFF;

pub const expert_flag_has_gate: u32 = 1 << 0;

// Canonical XXH64 checksums (seed = 0)
pub const canonical_pwv5_xxh64: u64 = 0xd94ffc03d8b9c9d8; // full 16 KiB PWV5 file
pub const canonical_payload_xxh64: u64 = 0x199fbd51c959fd69; // lut_fp16[4096B] || lut_e4m3[2048B]

pub const Error = error{
    Tfq5Truncated,
    Tfq5BadMagic,
    Tfq5BadVersion,
    Tfq5BadParams,
    Tfq5BadChecksum,
    Tfq5Unaligned,
    Tfq5BadBounds,
    Tfq5BadTensorMeta,
    Tfq5BadRate,
    Tfq5BadRowblkMeta,
    Tfq5DuplicateTensor,
    Tfq5InvalidMoeLayout,
    Tfq5WriteFailed,
    OutOfMemory,
};

pub const PwV5Tables = extern struct {
    magic: u32 = magic_pwv5,
    version: u32 = format_version,
    lut_size: u32 = lut_size,
    mul_const: u32 = mul_const,
    seed_init: u32 = seed_init,
    lut_shift: u32 = lut_shift,
    table_kind: u32 = 0, // 0 = exact symmetric normal bin-means
    flags: u32 = 0,
    payload_xxh64: u64 = 0, // XXH64(lut_fp16[4096B] || lut_e4m3[2048B])
    pad0: [6]u32 = @splat(0),
    lut_fp16: [2048]u16 = @splat(0),
    lut_e4m3: [2048]u8 = @splat(0),
    pad1: [16384 - 64 - 4096 - 2048]u8 = @splat(0),
};

pub const Tfp5Header = extern struct {
    magic: u32 = magic_tfp5,
    version: u32 = format_version,
    num_tensors: u32 = 0,
    flags: u32 = 0,
    off_meta: u64 = 0,
    off_scales: u64 = 0,
    off_su_sv: u64 = 0,
    off_weights: u64 = 0,
    total_scale_halfs: u64 = 0,
    total_weight_words: u64 = 0,
};

pub const Tfp5TensorMeta = extern struct {
    name: [56]u8 = @splat(0),
    R: u32 = 0, // padded multiple of 128
    C: u32 = 0, // padded multiple of 128
    orig_R: u32 = 0,
    orig_C: u32 = 0,
    rate_x2: u32 = 0, // 3..10 (1.5..5.0 bpw), or 0 when FLAG_PER_ROWBLK_RATE is set
    flags: u32 = 0, // bit0=has_su, bit1=has_sv, bit2=per_rowblk_rate
    sc_off: u32 = 0, // offset in fp16 scales array
    su_off: u32 = no_vec, // offset in fp16 su_sv array (C halfs), no_vec if none
    sv_off: u32 = no_vec, // offset in fp16 su_sv array (R halfs), no_vec if none
    snr_db: f32 = 0.0,
    word_off: u64 = 0, // offset in u32 words
    word_count: u64 = 0, // total u32 words
    weight_xxh64: u64 = 0, // XXH64 of weight words
    block_meta_off: u64 = 0, // byte offset in file for FLAG_PER_ROWBLK_RATE, 0 if uniform

    pub fn nameSlice(self: *align(1) const Tfp5TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn setName(self: *Tfp5TensorMeta, s: []const u8) !void {
        if (s.len > self.name.len) return error.Tfq5BadTensorMeta;
        @memset(&self.name, 0);
        @memcpy(self.name[0..s.len], s);
    }
};

// GPU-aligned 80-byte per-expert metadata descriptor shared with kernels_tfq5.zig.
// Supports both 3-projection gated MoE (expert_flag_has_gate set) and 2-projection Ergo MoE
// (expert_flag_has_gate clear: gate_rate_x2 = 0, gate_su_off = no_vec, gate_sv_off = no_vec).
pub const Tfq5ExpertMeta = extern struct {
    gate_rate_x2: u32 = 0,
    up_rate_x2: u32 = 6,
    down_rate_x2: u32 = 6,
    flags: u32 = 0,
    gate_word_off: u64 = 0,
    up_word_off: u64 = 0,
    down_word_off: u64 = 0,
    gate_sc_off: u32 = 0,
    up_sc_off: u32 = 0,
    down_sc_off: u32 = 0,
    gate_su_off: u32 = no_vec,
    gate_sv_off: u32 = no_vec,
    up_su_off: u32 = no_vec,
    up_sv_off: u32 = no_vec,
    down_su_off: u32 = no_vec,
    down_sv_off: u32 = no_vec,
    _pad0: u32 = 0,
};

comptime {
    if (@sizeOf(PwV5Tables) != 16384) @compileError("PwV5Tables must be 16384 bytes");
    if (@offsetOf(PwV5Tables, "payload_xxh64") != 32) @compileError("PwV5Tables.payload_xxh64 offset mismatch");
    if (@offsetOf(PwV5Tables, "lut_fp16") != 64) @compileError("PwV5Tables.lut_fp16 offset mismatch");
    if (@offsetOf(PwV5Tables, "lut_e4m3") != 64 + 4096) @compileError("PwV5Tables.lut_e4m3 offset mismatch");
    if (@sizeOf(Tfp5Header) != 64) @compileError("Tfp5Header must be 64 bytes");
    if (@sizeOf(Tfp5TensorMeta) != 128) @compileError("Tfp5TensorMeta must be 128 bytes");
    if (@sizeOf(Tfq5ExpertMeta) != 80) @compileError("Tfq5ExpertMeta must be 80 bytes");
    if (@offsetOf(Tfq5ExpertMeta, "gate_word_off") != 16) @compileError("Tfq5ExpertMeta.gate_word_off offset mismatch");
    if (@offsetOf(Tfq5ExpertMeta, "up_word_off") != 24) @compileError("Tfq5ExpertMeta.up_word_off offset mismatch");
    if (@offsetOf(Tfq5ExpertMeta, "down_word_off") != 32) @compileError("Tfq5ExpertMeta.down_word_off offset mismatch");
    if (@offsetOf(Tfq5ExpertMeta, "up_sc_off") != 44) @compileError("Tfq5ExpertMeta.up_sc_off offset mismatch");
    if (@offsetOf(Tfq5ExpertMeta, "down_sc_off") != 48) @compileError("Tfq5ExpertMeta.down_sc_off offset mismatch");
    if (@offsetOf(Tfq5ExpertMeta, "up_su_off") != 60) @compileError("Tfq5ExpertMeta.up_su_off offset mismatch");
    if (@offsetOf(Tfq5ExpertMeta, "down_sv_off") != 72) @compileError("Tfq5ExpertMeta.down_sv_off offset mismatch");
}

// ============================================================================
// Exact Zero-Dependency XXH64 (xxHash64, bit-identical to tfq_xxh64.hpp)
// ============================================================================
const XXH_PRIME64_1: u64 = 0x9E3779B185EBCA87;
const XXH_PRIME64_2: u64 = 0xC2B2AE3D27D4EB4F;
const XXH_PRIME64_3: u64 = 0x165667B19E3779F9;
const XXH_PRIME64_4: u64 = 0x85EBCA77C2B2AE63;
const XXH_PRIME64_5: u64 = 0x27D4EB2F165667C5;

inline fn xxhRound64(acc: u64, input: u64) u64 {
    var a = acc +% (input *% XXH_PRIME64_2);
    a = std.math.rotl(u64, a, 31);
    return a *% XXH_PRIME64_1;
}

inline fn xxhMergeRound64(acc: u64, val: u64) u64 {
    const v = xxhRound64(0, val);
    return ((acc ^ v) *% XXH_PRIME64_1) +% XXH_PRIME64_4;
}

inline fn xxhAvalanche64(h_in: u64) u64 {
    var h = h_in;
    h ^= h >> 33;
    h *%= XXH_PRIME64_2;
    h ^= h >> 29;
    h *%= XXH_PRIME64_3;
    h ^= h >> 32;
    return h;
}

pub const Xxh64State = struct {
    total_len: u64 = 0,
    v1: u64 = 0,
    v2: u64 = 0,
    v3: u64 = 0,
    v4: u64 = 0,
    mem: [32]u8 = @splat(0),
    memsize: usize = 0,

    pub fn init(seed: u64) Xxh64State {
        return .{
            .total_len = 0,
            .v1 = seed +% XXH_PRIME64_1 +% XXH_PRIME64_2,
            .v2 = seed +% XXH_PRIME64_2,
            .v3 = seed,
            .v4 = seed -% XXH_PRIME64_1,
            .mem = @splat(0),
            .memsize = 0,
        };
    }

    pub fn update(self: *Xxh64State, data: []const u8) void {
        if (data.len == 0) return;
        self.total_len +%= data.len;
        var p: usize = 0;

        if (self.memsize + data.len < 32) {
            @memcpy(self.mem[self.memsize .. self.memsize + data.len], data);
            self.memsize += data.len;
            return;
        }
        if (self.memsize > 0) {
            const fill = 32 - self.memsize;
            @memcpy(self.mem[self.memsize..32], data[0..fill]);
            self.v1 = xxhRound64(self.v1, std.mem.readInt(u64, self.mem[0..8], .little));
            self.v2 = xxhRound64(self.v2, std.mem.readInt(u64, self.mem[8..16], .little));
            self.v3 = xxhRound64(self.v3, std.mem.readInt(u64, self.mem[16..24], .little));
            self.v4 = xxhRound64(self.v4, std.mem.readInt(u64, self.mem[24..32], .little));
            p += fill;
            self.memsize = 0;
        }
        while (p + 32 <= data.len) : (p += 32) {
            self.v1 = xxhRound64(self.v1, std.mem.readInt(u64, data[p..][0..8], .little));
            self.v2 = xxhRound64(self.v2, std.mem.readInt(u64, data[p + 8 ..][0..8], .little));
            self.v3 = xxhRound64(self.v3, std.mem.readInt(u64, data[p + 16 ..][0..8], .little));
            self.v4 = xxhRound64(self.v4, std.mem.readInt(u64, data[p + 24 ..][0..8], .little));
        }
        if (p < data.len) {
            const rem = data.len - p;
            @memcpy(self.mem[0..rem], data[p..]);
            self.memsize = rem;
        }
    }

    pub fn digest(self: *const Xxh64State) u64 {
        var h64: u64 = if (self.total_len >= 32) blk: {
            var h = std.math.rotl(u64, self.v1, 1) +%
                std.math.rotl(u64, self.v2, 7) +%
                std.math.rotl(u64, self.v3, 12) +%
                std.math.rotl(u64, self.v4, 18);
            h = xxhMergeRound64(h, self.v1);
            h = xxhMergeRound64(h, self.v2);
            h = xxhMergeRound64(h, self.v3);
            h = xxhMergeRound64(h, self.v4);
            break :blk h;
        } else self.v3 +% XXH_PRIME64_5;

        h64 +%= self.total_len;

        var p: usize = 0;
        while (p + 8 <= self.memsize) : (p += 8) {
            const k1 = xxhRound64(0, std.mem.readInt(u64, self.mem[p..][0..8], .little));
            h64 ^= k1;
            h64 = (std.math.rotl(u64, h64, 27) *% XXH_PRIME64_1) +% XXH_PRIME64_4;
        }
        if (p + 4 <= self.memsize) {
            const k1: u64 = std.mem.readInt(u32, self.mem[p..][0..4], .little);
            h64 ^= k1 *% XXH_PRIME64_1;
            h64 = (std.math.rotl(u64, h64, 23) *% XXH_PRIME64_2) +% XXH_PRIME64_3;
            p += 4;
        }
        while (p < self.memsize) : (p += 1) {
            h64 ^= @as(u64, self.mem[p]) *% XXH_PRIME64_5;
            h64 = std.math.rotl(u64, h64, 11) *% XXH_PRIME64_1;
        }
        return xxhAvalanche64(h64);
    }
};

pub fn xxh64Seed(data: []const u8, seed: u64) u64 {
    var st = Xxh64State.init(seed);
    st.update(data);
    return st.digest();
}

pub fn xxh64(data: []const u8) u64 {
    return xxh64Seed(data, 0);
}

// ============================================================================
// Alignment, Rate Ladder & Locked FLAG_PER_ROWBLK_RATE ABI Helpers
// ============================================================================
pub inline fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

pub inline fn alignUp16K(x: u64) u64 {
    return (x + @as(u64, page_size) - 1) & ~(@as(u64, page_size) - 1);
}

fn alignUp16KChecked(x: u64) Error!u64 {
    if (x > std.math.maxInt(u64) - (page_size - 1)) return error.Tfq5BadBounds;
    return alignUp16K(x);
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

pub inline fn tensorU32Words(pad_r: u32, pad_c: u32, r: u32) u64 {
    return @as(u64, pad_r / 128) * @as(u64, pad_c / 128) * @as(u64, block128U32Words(r));
}

pub inline fn rowblkMetaPadBytes(nbr: u32) u64 {
    return (8 - (@as(u64, nbr) & 7)) & 7;
}

pub inline fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(@as(u64, nbr)) + (@as(u64, nbr) + 1) * @sizeOf(u64);
}

pub fn writeRowblkMeta(rowblk_rates: []const u8, nbc: u32, dst: []u8) Error!u64 {
    const nbr: u32 = @intCast(rowblk_rates.len);
    if (nbr == 0 or nbc == 0) return error.Tfq5BadRowblkMeta;
    const need: usize = @intCast(rowblkMetaBytes(nbr));
    if (dst.len < need) return error.Tfq5BadRowblkMeta;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = rowblk_rates.len + pad;

    @memcpy(dst[0..rowblk_rates.len], rowblk_rates);
    if (pad > 0) @memset(dst[rowblk_rates.len .. rowblk_rates.len + pad], 0);

    var cur: u64 = 0;
    for (rowblk_rates, 0..) |r, br| {
        if (!validRateX2(r)) return error.Tfq5BadRate;
        std.mem.writeInt(u64, dst[offs_off + br * 8 ..][0..8], cur, .little);
        cur += @as(u64, nbc) * 256 * @as(u64, r);
    }
    std.mem.writeInt(u64, dst[offs_off + rowblk_rates.len * 8 ..][0..8], cur, .little);
    return cur;
}

pub fn validateRowblkMeta(
    buf: []const u8,
    nbr: u32,
    nbc: u32,
    expected_word_count: u64,
    out_rates: ?[]u8,
    out_word_offs: ?[]u64,
) Error!void {
    if (nbr == 0 or nbc == 0) return error.Tfq5BadRowblkMeta;
    const need: usize = @intCast(rowblkMetaBytes(nbr));
    if (buf.len < need) return error.Tfq5BadRowblkMeta;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = @as(usize, nbr) + pad;
    for (0..pad) |i| {
        if (buf[@as(usize, nbr) + i] != 0) return error.Tfq5BadRowblkMeta;
    }
    const o0 = std.mem.readInt(u64, buf[offs_off..][0..8], .little);
    if (o0 != 0) return error.Tfq5BadRowblkMeta;
    if (out_word_offs) |ow| {
        if (ow.len < @as(usize, nbr) + 1) return error.Tfq5BadRowblkMeta;
        ow[0] = 0;
    }
    if (out_rates) |orates| {
        if (orates.len < nbr) return error.Tfq5BadRowblkMeta;
    }

    var cur: u64 = 0;
    for (0..nbr) |br| {
        const r = buf[br];
        if (!validRateX2(r)) return error.Tfq5BadRate;
        const o_cur = std.mem.readInt(u64, buf[offs_off + br * 8 ..][0..8], .little);
        const o_next = std.mem.readInt(u64, buf[offs_off + (br + 1) * 8 ..][0..8], .little);
        if (o_cur != cur) return error.Tfq5BadRowblkMeta;
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        if (step == 0 or cur > std.math.maxInt(u64) - step) return error.Tfq5BadRowblkMeta;
        cur += step;
        if (o_next != cur) return error.Tfq5BadRowblkMeta;
        if (out_rates) |orates| orates[br] = r;
        if (out_word_offs) |ow| ow[br + 1] = o_next;
    }
    if (cur != expected_word_count) return error.Tfq5BadRowblkMeta;
}

// ============================================================================
// Canonical PWV5 v5 Tables (Exact Symmetric Normal Bin-Means)
// ============================================================================
pub const canonical_lut_fp16: [2048]u16 = .{
    0xc31f, 0xc260, 0xc211, 0xc1db, 0xc1b3, 0xc192, 0xc176, 0xc15d, 0xc148, 0xc134, 0xc122, 0xc112, 0xc103, 0xc0f5, 0xc0e8, 0xc0dc,
    0xc0d0, 0xc0c5, 0xc0bb, 0xc0b1, 0xc0a7, 0xc09e, 0xc095, 0xc08c, 0xc084, 0xc07c, 0xc075, 0xc06d, 0xc066, 0xc05f, 0xc059, 0xc052,
    0xc04c, 0xc045, 0xc03f, 0xc039, 0xc034, 0xc02e, 0xc029, 0xc023, 0xc01e, 0xc019, 0xc014, 0xc00f, 0xc00a, 0xc005, 0xc000, 0xbff8,
    0xbfef, 0xbfe6, 0xbfdd, 0xbfd5, 0xbfcc, 0xbfc4, 0xbfbc, 0xbfb4, 0xbfac, 0xbfa4, 0xbf9c, 0xbf94, 0xbf8d, 0xbf86, 0xbf7e, 0xbf77,
    0xbf70, 0xbf69, 0xbf62, 0xbf5b, 0xbf54, 0xbf4e, 0xbf47, 0xbf41, 0xbf3a, 0xbf34, 0xbf2e, 0xbf27, 0xbf21, 0xbf1b, 0xbf15, 0xbf0f,
    0xbf09, 0xbf03, 0xbefd, 0xbef8, 0xbef2, 0xbeec, 0xbee7, 0xbee1, 0xbedc, 0xbed6, 0xbed1, 0xbecc, 0xbec6, 0xbec1, 0xbebc, 0xbeb7,
    0xbeb2, 0xbead, 0xbea8, 0xbea3, 0xbe9e, 0xbe99, 0xbe94, 0xbe8f, 0xbe8a, 0xbe86, 0xbe81, 0xbe7c, 0xbe77, 0xbe73, 0xbe6e, 0xbe6a,
    0xbe65, 0xbe61, 0xbe5c, 0xbe58, 0xbe53, 0xbe4f, 0xbe4b, 0xbe46, 0xbe42, 0xbe3e, 0xbe3a, 0xbe36, 0xbe31, 0xbe2d, 0xbe29, 0xbe25,
    0xbe21, 0xbe1d, 0xbe19, 0xbe15, 0xbe11, 0xbe0d, 0xbe09, 0xbe05, 0xbe01, 0xbdfd, 0xbdfa, 0xbdf6, 0xbdf2, 0xbdee, 0xbdea, 0xbde7,
    0xbde3, 0xbddf, 0xbddc, 0xbdd8, 0xbdd4, 0xbdd1, 0xbdcd, 0xbdca, 0xbdc6, 0xbdc2, 0xbdbf, 0xbdbb, 0xbdb8, 0xbdb4, 0xbdb1, 0xbdae,
    0xbdaa, 0xbda7, 0xbda3, 0xbda0, 0xbd9d, 0xbd99, 0xbd96, 0xbd93, 0xbd8f, 0xbd8c, 0xbd89, 0xbd86, 0xbd82, 0xbd7f, 0xbd7c, 0xbd79,
    0xbd75, 0xbd72, 0xbd6f, 0xbd6c, 0xbd69, 0xbd66, 0xbd63, 0xbd60, 0xbd5c, 0xbd59, 0xbd56, 0xbd53, 0xbd50, 0xbd4d, 0xbd4a, 0xbd47,
    0xbd44, 0xbd41, 0xbd3e, 0xbd3b, 0xbd38, 0xbd35, 0xbd33, 0xbd30, 0xbd2d, 0xbd2a, 0xbd27, 0xbd24, 0xbd21, 0xbd1e, 0xbd1c, 0xbd19,
    0xbd16, 0xbd13, 0xbd10, 0xbd0d, 0xbd0b, 0xbd08, 0xbd05, 0xbd02, 0xbd00, 0xbcfd, 0xbcfa, 0xbcf8, 0xbcf5, 0xbcf2, 0xbcef, 0xbced,
    0xbcea, 0xbce7, 0xbce5, 0xbce2, 0xbcdf, 0xbcdd, 0xbcda, 0xbcd8, 0xbcd5, 0xbcd2, 0xbcd0, 0xbccd, 0xbccb, 0xbcc8, 0xbcc6, 0xbcc3,
    0xbcc0, 0xbcbe, 0xbcbb, 0xbcb9, 0xbcb6, 0xbcb4, 0xbcb1, 0xbcaf, 0xbcac, 0xbcaa, 0xbca7, 0xbca5, 0xbca3, 0xbca0, 0xbc9e, 0xbc9b,
    0xbc99, 0xbc96, 0xbc94, 0xbc92, 0xbc8f, 0xbc8d, 0xbc8a, 0xbc88, 0xbc86, 0xbc83, 0xbc81, 0xbc7e, 0xbc7c, 0xbc7a, 0xbc77, 0xbc75,
    0xbc73, 0xbc70, 0xbc6e, 0xbc6c, 0xbc6a, 0xbc67, 0xbc65, 0xbc63, 0xbc60, 0xbc5e, 0xbc5c, 0xbc5a, 0xbc57, 0xbc55, 0xbc53, 0xbc51,
    0xbc4e, 0xbc4c, 0xbc4a, 0xbc48, 0xbc45, 0xbc43, 0xbc41, 0xbc3f, 0xbc3d, 0xbc3a, 0xbc38, 0xbc36, 0xbc34, 0xbc32, 0xbc2f, 0xbc2d,
    0xbc2b, 0xbc29, 0xbc27, 0xbc25, 0xbc23, 0xbc20, 0xbc1e, 0xbc1c, 0xbc1a, 0xbc18, 0xbc16, 0xbc14, 0xbc12, 0xbc0f, 0xbc0d, 0xbc0b,
    0xbc09, 0xbc07, 0xbc05, 0xbc03, 0xbc01, 0xbbfe, 0xbbfa, 0xbbf5, 0xbbf1, 0xbbed, 0xbbe9, 0xbbe5, 0xbbe1, 0xbbdd, 0xbbd9, 0xbbd5,
    0xbbd1, 0xbbcd, 0xbbc9, 0xbbc5, 0xbbc1, 0xbbbd, 0xbbb9, 0xbbb5, 0xbbb1, 0xbbad, 0xbba9, 0xbba5, 0xbba1, 0xbb9d, 0xbb99, 0xbb95,
    0xbb91, 0xbb8d, 0xbb89, 0xbb85, 0xbb81, 0xbb7e, 0xbb7a, 0xbb76, 0xbb72, 0xbb6e, 0xbb6a, 0xbb66, 0xbb63, 0xbb5f, 0xbb5b, 0xbb57,
    0xbb53, 0xbb4f, 0xbb4c, 0xbb48, 0xbb44, 0xbb40, 0xbb3d, 0xbb39, 0xbb35, 0xbb31, 0xbb2d, 0xbb2a, 0xbb26, 0xbb22, 0xbb1f, 0xbb1b,
    0xbb17, 0xbb13, 0xbb10, 0xbb0c, 0xbb08, 0xbb05, 0xbb01, 0xbafd, 0xbafa, 0xbaf6, 0xbaf2, 0xbaef, 0xbaeb, 0xbae7, 0xbae4, 0xbae0,
    0xbadc, 0xbad9, 0xbad5, 0xbad2, 0xbace, 0xbaca, 0xbac7, 0xbac3, 0xbac0, 0xbabc, 0xbab8, 0xbab5, 0xbab1, 0xbaae, 0xbaaa, 0xbaa7,
    0xbaa3, 0xbaa0, 0xba9c, 0xba99, 0xba95, 0xba92, 0xba8e, 0xba8b, 0xba87, 0xba84, 0xba80, 0xba7d, 0xba79, 0xba76, 0xba72, 0xba6f,
    0xba6b, 0xba68, 0xba64, 0xba61, 0xba5d, 0xba5a, 0xba57, 0xba53, 0xba50, 0xba4c, 0xba49, 0xba45, 0xba42, 0xba3f, 0xba3b, 0xba38,
    0xba34, 0xba31, 0xba2e, 0xba2a, 0xba27, 0xba24, 0xba20, 0xba1d, 0xba1a, 0xba16, 0xba13, 0xba0f, 0xba0c, 0xba09, 0xba05, 0xba02,
    0xb9ff, 0xb9fc, 0xb9f8, 0xb9f5, 0xb9f2, 0xb9ee, 0xb9eb, 0xb9e8, 0xb9e4, 0xb9e1, 0xb9de, 0xb9db, 0xb9d7, 0xb9d4, 0xb9d1, 0xb9cd,
    0xb9ca, 0xb9c7, 0xb9c4, 0xb9c0, 0xb9bd, 0xb9ba, 0xb9b7, 0xb9b4, 0xb9b0, 0xb9ad, 0xb9aa, 0xb9a7, 0xb9a3, 0xb9a0, 0xb99d, 0xb99a,
    0xb997, 0xb993, 0xb990, 0xb98d, 0xb98a, 0xb987, 0xb983, 0xb980, 0xb97d, 0xb97a, 0xb977, 0xb974, 0xb970, 0xb96d, 0xb96a, 0xb967,
    0xb964, 0xb961, 0xb95e, 0xb95a, 0xb957, 0xb954, 0xb951, 0xb94e, 0xb94b, 0xb948, 0xb945, 0xb941, 0xb93e, 0xb93b, 0xb938, 0xb935,
    0xb932, 0xb92f, 0xb92c, 0xb929, 0xb926, 0xb922, 0xb91f, 0xb91c, 0xb919, 0xb916, 0xb913, 0xb910, 0xb90d, 0xb90a, 0xb907, 0xb904,
    0xb901, 0xb8fe, 0xb8fb, 0xb8f8, 0xb8f5, 0xb8f2, 0xb8ef, 0xb8ec, 0xb8e8, 0xb8e5, 0xb8e2, 0xb8df, 0xb8dc, 0xb8d9, 0xb8d6, 0xb8d3,
    0xb8d0, 0xb8cd, 0xb8ca, 0xb8c7, 0xb8c4, 0xb8c1, 0xb8be, 0xb8bb, 0xb8b8, 0xb8b5, 0xb8b2, 0xb8af, 0xb8ac, 0xb8aa, 0xb8a7, 0xb8a4,
    0xb8a1, 0xb89e, 0xb89b, 0xb898, 0xb895, 0xb892, 0xb88f, 0xb88c, 0xb889, 0xb886, 0xb883, 0xb880, 0xb87d, 0xb87a, 0xb877, 0xb874,
    0xb872, 0xb86f, 0xb86c, 0xb869, 0xb866, 0xb863, 0xb860, 0xb85d, 0xb85a, 0xb857, 0xb854, 0xb851, 0xb84f, 0xb84c, 0xb849, 0xb846,
    0xb843, 0xb840, 0xb83d, 0xb83a, 0xb837, 0xb835, 0xb832, 0xb82f, 0xb82c, 0xb829, 0xb826, 0xb823, 0xb821, 0xb81e, 0xb81b, 0xb818,
    0xb815, 0xb812, 0xb80f, 0xb80d, 0xb80a, 0xb807, 0xb804, 0xb801, 0xb7fd, 0xb7f7, 0xb7f1, 0xb7ec, 0xb7e6, 0xb7e0, 0xb7db, 0xb7d5,
    0xb7cf, 0xb7ca, 0xb7c4, 0xb7be, 0xb7b9, 0xb7b3, 0xb7ad, 0xb7a8, 0xb7a2, 0xb79d, 0xb797, 0xb791, 0xb78c, 0xb786, 0xb781, 0xb77b,
    0xb775, 0xb770, 0xb76a, 0xb765, 0xb75f, 0xb759, 0xb754, 0xb74e, 0xb749, 0xb743, 0xb73e, 0xb738, 0xb733, 0xb72d, 0xb727, 0xb722,
    0xb71c, 0xb717, 0xb711, 0xb70c, 0xb706, 0xb701, 0xb6fb, 0xb6f6, 0xb6f0, 0xb6eb, 0xb6e5, 0xb6e0, 0xb6da, 0xb6d5, 0xb6cf, 0xb6ca,
    0xb6c4, 0xb6bf, 0xb6b9, 0xb6b4, 0xb6ae, 0xb6a9, 0xb6a3, 0xb69e, 0xb699, 0xb693, 0xb68e, 0xb688, 0xb683, 0xb67d, 0xb678, 0xb672,
    0xb66d, 0xb668, 0xb662, 0xb65d, 0xb657, 0xb652, 0xb64c, 0xb647, 0xb642, 0xb63c, 0xb637, 0xb631, 0xb62c, 0xb627, 0xb621, 0xb61c,
    0xb616, 0xb611, 0xb60c, 0xb606, 0xb601, 0xb5fb, 0xb5f6, 0xb5f1, 0xb5eb, 0xb5e6, 0xb5e1, 0xb5db, 0xb5d6, 0xb5d1, 0xb5cb, 0xb5c6,
    0xb5c0, 0xb5bb, 0xb5b6, 0xb5b0, 0xb5ab, 0xb5a6, 0xb5a0, 0xb59b, 0xb596, 0xb590, 0xb58b, 0xb586, 0xb580, 0xb57b, 0xb576, 0xb571,
    0xb56b, 0xb566, 0xb561, 0xb55b, 0xb556, 0xb551, 0xb54b, 0xb546, 0xb541, 0xb53c, 0xb536, 0xb531, 0xb52c, 0xb526, 0xb521, 0xb51c,
    0xb517, 0xb511, 0xb50c, 0xb507, 0xb501, 0xb4fc, 0xb4f7, 0xb4f2, 0xb4ec, 0xb4e7, 0xb4e2, 0xb4dd, 0xb4d7, 0xb4d2, 0xb4cd, 0xb4c8,
    0xb4c2, 0xb4bd, 0xb4b8, 0xb4b3, 0xb4ae, 0xb4a8, 0xb4a3, 0xb49e, 0xb499, 0xb493, 0xb48e, 0xb489, 0xb484, 0xb47e, 0xb479, 0xb474,
    0xb46f, 0xb46a, 0xb464, 0xb45f, 0xb45a, 0xb455, 0xb450, 0xb44a, 0xb445, 0xb440, 0xb43b, 0xb436, 0xb430, 0xb42b, 0xb426, 0xb421,
    0xb41c, 0xb417, 0xb411, 0xb40c, 0xb407, 0xb402, 0xb3f9, 0xb3ef, 0xb3e5, 0xb3da, 0xb3d0, 0xb3c6, 0xb3bb, 0xb3b1, 0xb3a7, 0xb39c,
    0xb392, 0xb388, 0xb37d, 0xb373, 0xb369, 0xb35f, 0xb354, 0xb34a, 0xb340, 0xb335, 0xb32b, 0xb321, 0xb317, 0xb30c, 0xb302, 0xb2f8,
    0xb2ed, 0xb2e3, 0xb2d9, 0xb2cf, 0xb2c4, 0xb2ba, 0xb2b0, 0xb2a6, 0xb29b, 0xb291, 0xb287, 0xb27d, 0xb272, 0xb268, 0xb25e, 0xb254,
    0xb24a, 0xb23f, 0xb235, 0xb22b, 0xb221, 0xb216, 0xb20c, 0xb202, 0xb1f8, 0xb1ee, 0xb1e3, 0xb1d9, 0xb1cf, 0xb1c5, 0xb1bb, 0xb1b1,
    0xb1a6, 0xb19c, 0xb192, 0xb188, 0xb17e, 0xb173, 0xb169, 0xb15f, 0xb155, 0xb14b, 0xb141, 0xb136, 0xb12c, 0xb122, 0xb118, 0xb10e,
    0xb104, 0xb0fa, 0xb0ef, 0xb0e5, 0xb0db, 0xb0d1, 0xb0c7, 0xb0bd, 0xb0b3, 0xb0a8, 0xb09e, 0xb094, 0xb08a, 0xb080, 0xb076, 0xb06c,
    0xb061, 0xb057, 0xb04d, 0xb043, 0xb039, 0xb02f, 0xb025, 0xb01b, 0xb011, 0xb006, 0xaff9, 0xafe5, 0xafd0, 0xafbc, 0xafa8, 0xaf94,
    0xaf80, 0xaf6b, 0xaf57, 0xaf43, 0xaf2f, 0xaf1b, 0xaf06, 0xaef2, 0xaede, 0xaeca, 0xaeb6, 0xaea2, 0xae8d, 0xae79, 0xae65, 0xae51,
    0xae3d, 0xae29, 0xae15, 0xae00, 0xadec, 0xadd8, 0xadc4, 0xadb0, 0xad9c, 0xad88, 0xad73, 0xad5f, 0xad4b, 0xad37, 0xad23, 0xad0f,
    0xacfb, 0xace7, 0xacd2, 0xacbe, 0xacaa, 0xac96, 0xac82, 0xac6e, 0xac5a, 0xac46, 0xac32, 0xac1e, 0xac09, 0xabeb, 0xabc3, 0xab9a,
    0xab72, 0xab4a, 0xab22, 0xaafa, 0xaad1, 0xaaa9, 0xaa81, 0xaa59, 0xaa31, 0xaa09, 0xa9e1, 0xa9b8, 0xa990, 0xa968, 0xa940, 0xa918,
    0xa8f0, 0xa8c8, 0xa89f, 0xa877, 0xa84f, 0xa827, 0xa7fe, 0xa7ae, 0xa75d, 0xa70d, 0xa6bd, 0xa66d, 0xa61c, 0xa5cc, 0xa57c, 0xa52c,
    0xa4db, 0xa48b, 0xa43b, 0xa3d5, 0xa335, 0xa295, 0xa1f4, 0xa154, 0xa0b3, 0xa013, 0x9ee5, 0x9da4, 0x9c63, 0x9a44, 0x9785, 0x9103,
    0x1103, 0x1785, 0x1a44, 0x1c63, 0x1da4, 0x1ee5, 0x2013, 0x20b3, 0x2154, 0x21f4, 0x2295, 0x2335, 0x23d5, 0x243b, 0x248b, 0x24db,
    0x252c, 0x257c, 0x25cc, 0x261c, 0x266d, 0x26bd, 0x270d, 0x275d, 0x27ae, 0x27fe, 0x2827, 0x284f, 0x2877, 0x289f, 0x28c8, 0x28f0,
    0x2918, 0x2940, 0x2968, 0x2990, 0x29b8, 0x29e1, 0x2a09, 0x2a31, 0x2a59, 0x2a81, 0x2aa9, 0x2ad1, 0x2afa, 0x2b22, 0x2b4a, 0x2b72,
    0x2b9a, 0x2bc3, 0x2beb, 0x2c09, 0x2c1e, 0x2c32, 0x2c46, 0x2c5a, 0x2c6e, 0x2c82, 0x2c96, 0x2caa, 0x2cbe, 0x2cd2, 0x2ce7, 0x2cfb,
    0x2d0f, 0x2d23, 0x2d37, 0x2d4b, 0x2d5f, 0x2d73, 0x2d88, 0x2d9c, 0x2db0, 0x2dc4, 0x2dd8, 0x2dec, 0x2e00, 0x2e15, 0x2e29, 0x2e3d,
    0x2e51, 0x2e65, 0x2e79, 0x2e8d, 0x2ea2, 0x2eb6, 0x2eca, 0x2ede, 0x2ef2, 0x2f06, 0x2f1b, 0x2f2f, 0x2f43, 0x2f57, 0x2f6b, 0x2f80,
    0x2f94, 0x2fa8, 0x2fbc, 0x2fd0, 0x2fe5, 0x2ff9, 0x3006, 0x3011, 0x301b, 0x3025, 0x302f, 0x3039, 0x3043, 0x304d, 0x3057, 0x3061,
    0x306c, 0x3076, 0x3080, 0x308a, 0x3094, 0x309e, 0x30a8, 0x30b3, 0x30bd, 0x30c7, 0x30d1, 0x30db, 0x30e5, 0x30ef, 0x30fa, 0x3104,
    0x310e, 0x3118, 0x3122, 0x312c, 0x3136, 0x3141, 0x314b, 0x3155, 0x315f, 0x3169, 0x3173, 0x317e, 0x3188, 0x3192, 0x319c, 0x31a6,
    0x31b1, 0x31bb, 0x31c5, 0x31cf, 0x31d9, 0x31e3, 0x31ee, 0x31f8, 0x3202, 0x320c, 0x3216, 0x3221, 0x322b, 0x3235, 0x323f, 0x324a,
    0x3254, 0x325e, 0x3268, 0x3272, 0x327d, 0x3287, 0x3291, 0x329b, 0x32a6, 0x32b0, 0x32ba, 0x32c4, 0x32cf, 0x32d9, 0x32e3, 0x32ed,
    0x32f8, 0x3302, 0x330c, 0x3317, 0x3321, 0x332b, 0x3335, 0x3340, 0x334a, 0x3354, 0x335f, 0x3369, 0x3373, 0x337d, 0x3388, 0x3392,
    0x339c, 0x33a7, 0x33b1, 0x33bb, 0x33c6, 0x33d0, 0x33da, 0x33e5, 0x33ef, 0x33f9, 0x3402, 0x3407, 0x340c, 0x3411, 0x3417, 0x341c,
    0x3421, 0x3426, 0x342b, 0x3430, 0x3436, 0x343b, 0x3440, 0x3445, 0x344a, 0x3450, 0x3455, 0x345a, 0x345f, 0x3464, 0x346a, 0x346f,
    0x3474, 0x3479, 0x347e, 0x3484, 0x3489, 0x348e, 0x3493, 0x3499, 0x349e, 0x34a3, 0x34a8, 0x34ae, 0x34b3, 0x34b8, 0x34bd, 0x34c2,
    0x34c8, 0x34cd, 0x34d2, 0x34d7, 0x34dd, 0x34e2, 0x34e7, 0x34ec, 0x34f2, 0x34f7, 0x34fc, 0x3501, 0x3507, 0x350c, 0x3511, 0x3517,
    0x351c, 0x3521, 0x3526, 0x352c, 0x3531, 0x3536, 0x353c, 0x3541, 0x3546, 0x354b, 0x3551, 0x3556, 0x355b, 0x3561, 0x3566, 0x356b,
    0x3571, 0x3576, 0x357b, 0x3580, 0x3586, 0x358b, 0x3590, 0x3596, 0x359b, 0x35a0, 0x35a6, 0x35ab, 0x35b0, 0x35b6, 0x35bb, 0x35c0,
    0x35c6, 0x35cb, 0x35d1, 0x35d6, 0x35db, 0x35e1, 0x35e6, 0x35eb, 0x35f1, 0x35f6, 0x35fb, 0x3601, 0x3606, 0x360c, 0x3611, 0x3616,
    0x361c, 0x3621, 0x3627, 0x362c, 0x3631, 0x3637, 0x363c, 0x3642, 0x3647, 0x364c, 0x3652, 0x3657, 0x365d, 0x3662, 0x3668, 0x366d,
    0x3672, 0x3678, 0x367d, 0x3683, 0x3688, 0x368e, 0x3693, 0x3699, 0x369e, 0x36a3, 0x36a9, 0x36ae, 0x36b4, 0x36b9, 0x36bf, 0x36c4,
    0x36ca, 0x36cf, 0x36d5, 0x36da, 0x36e0, 0x36e5, 0x36eb, 0x36f0, 0x36f6, 0x36fb, 0x3701, 0x3706, 0x370c, 0x3711, 0x3717, 0x371c,
    0x3722, 0x3727, 0x372d, 0x3733, 0x3738, 0x373e, 0x3743, 0x3749, 0x374e, 0x3754, 0x3759, 0x375f, 0x3765, 0x376a, 0x3770, 0x3775,
    0x377b, 0x3781, 0x3786, 0x378c, 0x3791, 0x3797, 0x379d, 0x37a2, 0x37a8, 0x37ad, 0x37b3, 0x37b9, 0x37be, 0x37c4, 0x37ca, 0x37cf,
    0x37d5, 0x37db, 0x37e0, 0x37e6, 0x37ec, 0x37f1, 0x37f7, 0x37fd, 0x3801, 0x3804, 0x3807, 0x380a, 0x380d, 0x380f, 0x3812, 0x3815,
    0x3818, 0x381b, 0x381e, 0x3821, 0x3823, 0x3826, 0x3829, 0x382c, 0x382f, 0x3832, 0x3835, 0x3837, 0x383a, 0x383d, 0x3840, 0x3843,
    0x3846, 0x3849, 0x384c, 0x384f, 0x3851, 0x3854, 0x3857, 0x385a, 0x385d, 0x3860, 0x3863, 0x3866, 0x3869, 0x386c, 0x386f, 0x3872,
    0x3874, 0x3877, 0x387a, 0x387d, 0x3880, 0x3883, 0x3886, 0x3889, 0x388c, 0x388f, 0x3892, 0x3895, 0x3898, 0x389b, 0x389e, 0x38a1,
    0x38a4, 0x38a7, 0x38aa, 0x38ac, 0x38af, 0x38b2, 0x38b5, 0x38b8, 0x38bb, 0x38be, 0x38c1, 0x38c4, 0x38c7, 0x38ca, 0x38cd, 0x38d0,
    0x38d3, 0x38d6, 0x38d9, 0x38dc, 0x38df, 0x38e2, 0x38e5, 0x38e8, 0x38ec, 0x38ef, 0x38f2, 0x38f5, 0x38f8, 0x38fb, 0x38fe, 0x3901,
    0x3904, 0x3907, 0x390a, 0x390d, 0x3910, 0x3913, 0x3916, 0x3919, 0x391c, 0x391f, 0x3922, 0x3926, 0x3929, 0x392c, 0x392f, 0x3932,
    0x3935, 0x3938, 0x393b, 0x393e, 0x3941, 0x3945, 0x3948, 0x394b, 0x394e, 0x3951, 0x3954, 0x3957, 0x395a, 0x395e, 0x3961, 0x3964,
    0x3967, 0x396a, 0x396d, 0x3970, 0x3974, 0x3977, 0x397a, 0x397d, 0x3980, 0x3983, 0x3987, 0x398a, 0x398d, 0x3990, 0x3993, 0x3997,
    0x399a, 0x399d, 0x39a0, 0x39a3, 0x39a7, 0x39aa, 0x39ad, 0x39b0, 0x39b4, 0x39b7, 0x39ba, 0x39bd, 0x39c0, 0x39c4, 0x39c7, 0x39ca,
    0x39cd, 0x39d1, 0x39d4, 0x39d7, 0x39db, 0x39de, 0x39e1, 0x39e4, 0x39e8, 0x39eb, 0x39ee, 0x39f2, 0x39f5, 0x39f8, 0x39fc, 0x39ff,
    0x3a02, 0x3a05, 0x3a09, 0x3a0c, 0x3a0f, 0x3a13, 0x3a16, 0x3a1a, 0x3a1d, 0x3a20, 0x3a24, 0x3a27, 0x3a2a, 0x3a2e, 0x3a31, 0x3a34,
    0x3a38, 0x3a3b, 0x3a3f, 0x3a42, 0x3a45, 0x3a49, 0x3a4c, 0x3a50, 0x3a53, 0x3a57, 0x3a5a, 0x3a5d, 0x3a61, 0x3a64, 0x3a68, 0x3a6b,
    0x3a6f, 0x3a72, 0x3a76, 0x3a79, 0x3a7d, 0x3a80, 0x3a84, 0x3a87, 0x3a8b, 0x3a8e, 0x3a92, 0x3a95, 0x3a99, 0x3a9c, 0x3aa0, 0x3aa3,
    0x3aa7, 0x3aaa, 0x3aae, 0x3ab1, 0x3ab5, 0x3ab8, 0x3abc, 0x3ac0, 0x3ac3, 0x3ac7, 0x3aca, 0x3ace, 0x3ad2, 0x3ad5, 0x3ad9, 0x3adc,
    0x3ae0, 0x3ae4, 0x3ae7, 0x3aeb, 0x3aef, 0x3af2, 0x3af6, 0x3afa, 0x3afd, 0x3b01, 0x3b05, 0x3b08, 0x3b0c, 0x3b10, 0x3b13, 0x3b17,
    0x3b1b, 0x3b1f, 0x3b22, 0x3b26, 0x3b2a, 0x3b2d, 0x3b31, 0x3b35, 0x3b39, 0x3b3d, 0x3b40, 0x3b44, 0x3b48, 0x3b4c, 0x3b4f, 0x3b53,
    0x3b57, 0x3b5b, 0x3b5f, 0x3b63, 0x3b66, 0x3b6a, 0x3b6e, 0x3b72, 0x3b76, 0x3b7a, 0x3b7e, 0x3b81, 0x3b85, 0x3b89, 0x3b8d, 0x3b91,
    0x3b95, 0x3b99, 0x3b9d, 0x3ba1, 0x3ba5, 0x3ba9, 0x3bad, 0x3bb1, 0x3bb5, 0x3bb9, 0x3bbd, 0x3bc1, 0x3bc5, 0x3bc9, 0x3bcd, 0x3bd1,
    0x3bd5, 0x3bd9, 0x3bdd, 0x3be1, 0x3be5, 0x3be9, 0x3bed, 0x3bf1, 0x3bf5, 0x3bfa, 0x3bfe, 0x3c01, 0x3c03, 0x3c05, 0x3c07, 0x3c09,
    0x3c0b, 0x3c0d, 0x3c0f, 0x3c12, 0x3c14, 0x3c16, 0x3c18, 0x3c1a, 0x3c1c, 0x3c1e, 0x3c20, 0x3c23, 0x3c25, 0x3c27, 0x3c29, 0x3c2b,
    0x3c2d, 0x3c2f, 0x3c32, 0x3c34, 0x3c36, 0x3c38, 0x3c3a, 0x3c3d, 0x3c3f, 0x3c41, 0x3c43, 0x3c45, 0x3c48, 0x3c4a, 0x3c4c, 0x3c4e,
    0x3c51, 0x3c53, 0x3c55, 0x3c57, 0x3c5a, 0x3c5c, 0x3c5e, 0x3c60, 0x3c63, 0x3c65, 0x3c67, 0x3c6a, 0x3c6c, 0x3c6e, 0x3c70, 0x3c73,
    0x3c75, 0x3c77, 0x3c7a, 0x3c7c, 0x3c7e, 0x3c81, 0x3c83, 0x3c86, 0x3c88, 0x3c8a, 0x3c8d, 0x3c8f, 0x3c92, 0x3c94, 0x3c96, 0x3c99,
    0x3c9b, 0x3c9e, 0x3ca0, 0x3ca3, 0x3ca5, 0x3ca7, 0x3caa, 0x3cac, 0x3caf, 0x3cb1, 0x3cb4, 0x3cb6, 0x3cb9, 0x3cbb, 0x3cbe, 0x3cc0,
    0x3cc3, 0x3cc6, 0x3cc8, 0x3ccb, 0x3ccd, 0x3cd0, 0x3cd2, 0x3cd5, 0x3cd8, 0x3cda, 0x3cdd, 0x3cdf, 0x3ce2, 0x3ce5, 0x3ce7, 0x3cea,
    0x3ced, 0x3cef, 0x3cf2, 0x3cf5, 0x3cf8, 0x3cfa, 0x3cfd, 0x3d00, 0x3d02, 0x3d05, 0x3d08, 0x3d0b, 0x3d0d, 0x3d10, 0x3d13, 0x3d16,
    0x3d19, 0x3d1c, 0x3d1e, 0x3d21, 0x3d24, 0x3d27, 0x3d2a, 0x3d2d, 0x3d30, 0x3d33, 0x3d35, 0x3d38, 0x3d3b, 0x3d3e, 0x3d41, 0x3d44,
    0x3d47, 0x3d4a, 0x3d4d, 0x3d50, 0x3d53, 0x3d56, 0x3d59, 0x3d5c, 0x3d60, 0x3d63, 0x3d66, 0x3d69, 0x3d6c, 0x3d6f, 0x3d72, 0x3d75,
    0x3d79, 0x3d7c, 0x3d7f, 0x3d82, 0x3d86, 0x3d89, 0x3d8c, 0x3d8f, 0x3d93, 0x3d96, 0x3d99, 0x3d9d, 0x3da0, 0x3da3, 0x3da7, 0x3daa,
    0x3dae, 0x3db1, 0x3db4, 0x3db8, 0x3dbb, 0x3dbf, 0x3dc2, 0x3dc6, 0x3dca, 0x3dcd, 0x3dd1, 0x3dd4, 0x3dd8, 0x3ddc, 0x3ddf, 0x3de3,
    0x3de7, 0x3dea, 0x3dee, 0x3df2, 0x3df6, 0x3dfa, 0x3dfd, 0x3e01, 0x3e05, 0x3e09, 0x3e0d, 0x3e11, 0x3e15, 0x3e19, 0x3e1d, 0x3e21,
    0x3e25, 0x3e29, 0x3e2d, 0x3e31, 0x3e36, 0x3e3a, 0x3e3e, 0x3e42, 0x3e46, 0x3e4b, 0x3e4f, 0x3e53, 0x3e58, 0x3e5c, 0x3e61, 0x3e65,
    0x3e6a, 0x3e6e, 0x3e73, 0x3e77, 0x3e7c, 0x3e81, 0x3e86, 0x3e8a, 0x3e8f, 0x3e94, 0x3e99, 0x3e9e, 0x3ea3, 0x3ea8, 0x3ead, 0x3eb2,
    0x3eb7, 0x3ebc, 0x3ec1, 0x3ec6, 0x3ecc, 0x3ed1, 0x3ed6, 0x3edc, 0x3ee1, 0x3ee7, 0x3eec, 0x3ef2, 0x3ef8, 0x3efd, 0x3f03, 0x3f09,
    0x3f0f, 0x3f15, 0x3f1b, 0x3f21, 0x3f27, 0x3f2e, 0x3f34, 0x3f3a, 0x3f41, 0x3f47, 0x3f4e, 0x3f54, 0x3f5b, 0x3f62, 0x3f69, 0x3f70,
    0x3f77, 0x3f7e, 0x3f86, 0x3f8d, 0x3f94, 0x3f9c, 0x3fa4, 0x3fac, 0x3fb4, 0x3fbc, 0x3fc4, 0x3fcc, 0x3fd5, 0x3fdd, 0x3fe6, 0x3fef,
    0x3ff8, 0x4000, 0x4005, 0x400a, 0x400f, 0x4014, 0x4019, 0x401e, 0x4023, 0x4029, 0x402e, 0x4034, 0x4039, 0x403f, 0x4045, 0x404c,
    0x4052, 0x4059, 0x405f, 0x4066, 0x406d, 0x4075, 0x407c, 0x4084, 0x408c, 0x4095, 0x409e, 0x40a7, 0x40b1, 0x40bb, 0x40c5, 0x40d0,
    0x40dc, 0x40e8, 0x40f5, 0x4103, 0x4112, 0x4122, 0x4134, 0x4148, 0x415d, 0x4176, 0x4192, 0x41b3, 0x41db, 0x4211, 0x4260, 0x431f,
};

pub const canonical_lut_e4m3: [2048]u8 = .{
    0xc6, 0xc5, 0xc4, 0xc4, 0xc3, 0xc3, 0xc3, 0xc3, 0xc3, 0xc2, 0xc2, 0xc2, 0xc2, 0xc2, 0xc2, 0xc2,
    0xc2, 0xc2, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1, 0xc1,
    0xc1, 0xc1, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0,
    0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xc0, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf,
    0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbf, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe,
    0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbe, 0xbd, 0xbd,
    0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd,
    0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbd, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc,
    0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc,
    0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbc, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
    0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
    0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb, 0xbb,
    0xbb, 0xbb, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba,
    0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba,
    0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba, 0xba,
    0xba, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9,
    0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9,
    0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9,
    0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb9, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8,
    0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8,
    0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb8,
    0xb8, 0xb8, 0xb8, 0xb8, 0xb8, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7,
    0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb7,
    0xb7, 0xb7, 0xb7, 0xb7, 0xb7, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6,
    0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6,
    0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb6, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5,
    0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5,
    0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb5, 0xb4, 0xb4, 0xb4,
    0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4,
    0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4, 0xb4,
    0xb4, 0xb4, 0xb4, 0xb4, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3,
    0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3,
    0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb3, 0xb2, 0xb2, 0xb2, 0xb2,
    0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2,
    0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2,
    0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb2, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1,
    0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1,
    0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1, 0xb1,
    0xb1, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0,
    0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0, 0xb0,
    0xb0, 0xb0, 0xb0, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf,
    0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xaf, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae,
    0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae, 0xae,
    0xae, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad,
    0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xad, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac,
    0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac, 0xac,
    0xac, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab,
    0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xab, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
    0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
    0xaa, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9,
    0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa9, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8,
    0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa8, 0xa7, 0xa7, 0xa7, 0xa7,
    0xa7, 0xa7, 0xa7, 0xa7, 0xa7, 0xa7, 0xa7, 0xa7, 0xa6, 0xa6, 0xa6, 0xa6, 0xa6, 0xa6, 0xa6, 0xa6,
    0xa6, 0xa6, 0xa6, 0xa6, 0xa6, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5, 0xa5,
    0xa5, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa3, 0xa3,
    0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa3, 0xa2, 0xa2, 0xa2, 0xa2, 0xa2,
    0xa2, 0xa2, 0xa2, 0xa2, 0xa2, 0xa2, 0xa2, 0xa1, 0xa1, 0xa1, 0xa1, 0xa1, 0xa1, 0xa1, 0xa1, 0xa1,
    0xa1, 0xa1, 0xa1, 0xa1, 0xa0, 0xa0, 0xa0, 0xa0, 0xa0, 0xa0, 0xa0, 0xa0, 0xa0, 0x9f, 0x9f, 0x9f,
    0x9f, 0x9f, 0x9f, 0x9f, 0x9e, 0x9e, 0x9e, 0x9e, 0x9e, 0x9e, 0x9d, 0x9d, 0x9d, 0x9d, 0x9d, 0x9d,
    0x9c, 0x9c, 0x9c, 0x9c, 0x9c, 0x9c, 0x9c, 0x9b, 0x9b, 0x9b, 0x9b, 0x9b, 0x9b, 0x9a, 0x9a, 0x9a,
    0x9a, 0x9a, 0x9a, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x99, 0x98, 0x98, 0x98, 0x98, 0x98, 0x97,
    0x97, 0x97, 0x96, 0x96, 0x96, 0x95, 0x95, 0x95, 0x94, 0x94, 0x94, 0x93, 0x93, 0x93, 0x92, 0x92,
    0x92, 0x92, 0x91, 0x91, 0x91, 0x90, 0x90, 0x8f, 0x8f, 0x8e, 0x8d, 0x8d, 0x8c, 0x8c, 0x8b, 0x8a,
    0x8a, 0x89, 0x88, 0x88, 0x87, 0x87, 0x86, 0x85, 0x85, 0x84, 0x83, 0x83, 0x82, 0x82, 0x81, 0x80,
    0x00, 0x01, 0x02, 0x02, 0x03, 0x03, 0x04, 0x05, 0x05, 0x06, 0x07, 0x07, 0x08, 0x08, 0x09, 0x0a,
    0x0a, 0x0b, 0x0c, 0x0c, 0x0d, 0x0d, 0x0e, 0x0f, 0x0f, 0x10, 0x10, 0x11, 0x11, 0x11, 0x12, 0x12,
    0x12, 0x12, 0x13, 0x13, 0x13, 0x14, 0x14, 0x14, 0x15, 0x15, 0x15, 0x16, 0x16, 0x16, 0x17, 0x17,
    0x17, 0x18, 0x18, 0x18, 0x18, 0x18, 0x19, 0x19, 0x19, 0x19, 0x19, 0x19, 0x19, 0x1a, 0x1a, 0x1a,
    0x1a, 0x1a, 0x1a, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1b, 0x1c, 0x1c, 0x1c, 0x1c, 0x1c, 0x1c, 0x1c,
    0x1d, 0x1d, 0x1d, 0x1d, 0x1d, 0x1d, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1e, 0x1f, 0x1f, 0x1f, 0x1f,
    0x1f, 0x1f, 0x1f, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x20, 0x21, 0x21, 0x21, 0x21,
    0x21, 0x21, 0x21, 0x21, 0x21, 0x21, 0x21, 0x21, 0x21, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22,
    0x22, 0x22, 0x22, 0x22, 0x22, 0x23, 0x23, 0x23, 0x23, 0x23, 0x23, 0x23, 0x23, 0x23, 0x23, 0x23,
    0x23, 0x23, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x24, 0x25,
    0x25, 0x25, 0x25, 0x25, 0x25, 0x25, 0x25, 0x25, 0x25, 0x25, 0x25, 0x26, 0x26, 0x26, 0x26, 0x26,
    0x26, 0x26, 0x26, 0x26, 0x26, 0x26, 0x26, 0x26, 0x27, 0x27, 0x27, 0x27, 0x27, 0x27, 0x27, 0x27,
    0x27, 0x27, 0x27, 0x27, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28,
    0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29,
    0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x29, 0x2a,
    0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a,
    0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2a, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b,
    0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2b, 0x2c,
    0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c,
    0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2c, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d,
    0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2d, 0x2e,
    0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e,
    0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2e, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f,
    0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x2f, 0x30, 0x30, 0x30,
    0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30,
    0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x31,
    0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31,
    0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31,
    0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x31, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
    0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
    0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
    0x32, 0x32, 0x32, 0x32, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
    0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33,
    0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x33, 0x34, 0x34, 0x34, 0x34,
    0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34,
    0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34, 0x34,
    0x34, 0x34, 0x34, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35,
    0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35,
    0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x35, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36,
    0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x36, 0x37, 0x37, 0x37, 0x37, 0x37,
    0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37,
    0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x37, 0x38, 0x38, 0x38, 0x38, 0x38,
    0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38,
    0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38,
    0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x38, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39,
    0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39,
    0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39,
    0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x39, 0x3a,
    0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a,
    0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a,
    0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3a, 0x3b, 0x3b,
    0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b,
    0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b,
    0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3b, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c,
    0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c,
    0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3c, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d,
    0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d, 0x3d,
    0x3d, 0x3d, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e,
    0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3e, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f,
    0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x3f, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40,
    0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x41, 0x41,
    0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x41, 0x42, 0x42,
    0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x43, 0x43, 0x43, 0x43, 0x43, 0x44, 0x44, 0x45, 0x46,
};

pub fn buildCanonicalPwV5() PwV5Tables {
    var t = PwV5Tables{};
    t.lut_fp16 = canonical_lut_fp16;
    t.lut_e4m3 = canonical_lut_e4m3;
    const raw = std.mem.asBytes(&t);
    t.payload_xxh64 = xxh64(raw[64 .. 64 + 4096 + 2048]);
    return t;
}

pub fn parsePwV5Bytes(bytes: []const u8) Error!PwV5Tables {
    if (bytes.len != page_size) return error.Tfq5Truncated;
    var t: PwV5Tables = undefined;
    @memcpy(std.mem.asBytes(&t), bytes);
    if (t.magic != magic_pwv5) return error.Tfq5BadMagic;
    if (t.version != format_version) return error.Tfq5BadVersion;
    if (t.lut_size != lut_size or t.mul_const != mul_const or t.seed_init != seed_init or t.lut_shift != lut_shift) {
        return error.Tfq5BadParams;
    }
    const got = xxh64(bytes[64 .. 64 + 4096 + 2048]);
    if (got != t.payload_xxh64) return error.Tfq5BadChecksum;
    return t;
}

// ============================================================================
// TFP5 v5 Binary Parser, Validator, and Serializer
// ============================================================================
pub const ParsedTfp5Shard = struct {
    hdr: Tfp5Header,
    raw: []const u8,
    metas: []align(1) const Tfp5TensorMeta,
    scales: []align(1) const u16,
    su_sv: []align(1) const u16,
    weights: []align(1) const u32,
};

pub fn parseTfp5Bytes(bytes: []const u8, verify_checksums: bool) Error!ParsedTfp5Shard {
    if (bytes.len < @sizeOf(Tfp5Header)) return error.Tfq5Truncated;
    var hdr: Tfp5Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(Tfp5Header)]);

    if (hdr.magic != magic_tfp5) return error.Tfq5BadMagic;
    if (hdr.version != format_version) return error.Tfq5BadVersion;

    if ((hdr.off_scales % page_size) != 0 or (hdr.off_su_sv % page_size) != 0 or (hdr.off_weights % page_size) != 0) {
        return error.Tfq5Unaligned;
    }

    const off_meta: usize = @intCast(hdr.off_meta);
    const meta_bytes: usize = @as(usize, hdr.num_tensors) * @sizeOf(Tfp5TensorMeta);
    const off_scales: usize = @intCast(hdr.off_scales);
    const sc_bytes: usize = std.math.mul(usize, @as(usize, @intCast(hdr.total_scale_halfs)), @sizeOf(u16)) catch return error.Tfq5BadBounds;
    const off_su_sv: usize = @intCast(hdr.off_su_sv);
    const off_weights: usize = @intCast(hdr.off_weights);
    const w_bytes: usize = std.math.mul(usize, @as(usize, @intCast(hdr.total_weight_words)), @sizeOf(u32)) catch return error.Tfq5BadBounds;

    if (off_meta < @sizeOf(Tfp5Header)) return error.Tfq5BadBounds;
    if (off_meta > off_scales or meta_bytes > off_scales - off_meta) return error.Tfq5BadBounds;
    if (off_scales > off_su_sv or sc_bytes > off_su_sv - off_scales) return error.Tfq5BadBounds;
    if (off_su_sv > off_weights) return error.Tfq5BadBounds;
    if (off_weights > bytes.len or w_bytes > bytes.len - off_weights) return error.Tfq5BadBounds;

    const metas = std.mem.bytesAsSlice(Tfp5TensorMeta, bytes[off_meta .. off_meta + meta_bytes]);
    const scales = std.mem.bytesAsSlice(u16, bytes[off_scales .. off_scales + sc_bytes]);
    const weights = std.mem.bytesAsSlice(u32, bytes[off_weights .. off_weights + w_bytes]);

    var max_susv_halfs: usize = 0;
    var min_bmeta_off: usize = off_weights;

    for (metas) |m| {
        if (m.R == 0 or m.C == 0 or (m.R & 127) != 0 or (m.C & 127) != 0) return error.Tfq5BadTensorMeta;
        if (m.orig_R == 0 or m.orig_C == 0 or m.orig_R > m.R or m.orig_C > m.C) return error.Tfq5BadTensorMeta;

        const nbr: u32 = m.R / 128;
        const nbc: u32 = m.C / 128;
        const sc_need: u64 = @as(u64, nbr) * @as(u64, nbc);
        if (@as(u64, m.sc_off) + sc_need > hdr.total_scale_halfs) return error.Tfq5BadBounds;

        if ((m.flags & flag_has_su) != 0) {
            if (m.su_off == no_vec) return error.Tfq5BadTensorMeta;
            const end_su = @as(usize, m.su_off) + @as(usize, m.C);
            if (end_su > max_susv_halfs) max_susv_halfs = end_su;
        } else if (m.su_off != no_vec) {
            return error.Tfq5BadTensorMeta;
        }

        if ((m.flags & flag_has_sv) != 0) {
            if (m.sv_off == no_vec) return error.Tfq5BadTensorMeta;
            const end_sv = @as(usize, m.sv_off) + @as(usize, m.R);
            if (end_sv > max_susv_halfs) max_susv_halfs = end_sv;
        } else if (m.sv_off != no_vec) {
            return error.Tfq5BadTensorMeta;
        }

        if (m.word_off > hdr.total_weight_words or m.word_count > hdr.total_weight_words - m.word_off) {
            return error.Tfq5BadBounds;
        }

        if ((m.flags & flag_per_rowblk_rate) != 0) {
            if (m.rate_x2 != 0) return error.Tfq5BadRate;
            if (m.block_meta_off < hdr.off_su_sv or m.block_meta_off >= hdr.off_weights) return error.Tfq5BadRowblkMeta;
            const bm_off: usize = @intCast(m.block_meta_off);
            const bm_need: usize = @intCast(rowblkMetaBytes(nbr));
            if (bm_off > off_weights or bm_need > off_weights - bm_off) return error.Tfq5BadRowblkMeta;
            try validateRowblkMeta(bytes[bm_off..off_weights], nbr, nbc, m.word_count, null, null);
            if (bm_off < min_bmeta_off) min_bmeta_off = bm_off;
        } else {
            if (!validRateX2(m.rate_x2)) return error.Tfq5BadRate;
            if (m.block_meta_off != 0) return error.Tfq5BadRowblkMeta;
            if (m.word_count != tensorU32Words(m.R, m.C, m.rate_x2)) return error.Tfq5BadTensorMeta;
        }

        if (verify_checksums and m.weight_xxh64 != 0) {
            const w_start: usize = off_weights + @as(usize, @intCast(m.word_off)) * @sizeOf(u32);
            const w_len: usize = @as(usize, @intCast(m.word_count)) * @sizeOf(u32);
            const got = xxh64(bytes[w_start .. w_start + w_len]);
            if (got != m.weight_xxh64) return error.Tfq5BadChecksum;
        }
    }

    const susv_need = std.math.mul(usize, max_susv_halfs, @sizeOf(u16)) catch return error.Tfq5BadBounds;
    if (off_su_sv > min_bmeta_off or susv_need > min_bmeta_off - off_su_sv) return error.Tfq5BadBounds;
    const susv_bytes = min_bmeta_off - off_su_sv;
    const su_sv = std.mem.bytesAsSlice(u16, bytes[off_su_sv .. off_su_sv + (susv_bytes & ~@as(usize, 1))]);

    return .{
        .hdr = hdr,
        .raw = bytes,
        .metas = metas,
        .scales = scales,
        .su_sv = su_sv,
        .weights = weights,
    };
}

pub fn writeTfp5ShardBytes(
    a: std.mem.Allocator,
    metas_in: []const Tfp5TensorMeta,
    scales: []const u16,
    su_sv: []const u16,
    words: []const u32,
    block_meta_all: []const u8,
    rel_bmeta_offs: []const u64,
) ![]u8 {
    const off_meta: u64 = @sizeOf(Tfp5Header);
    const meta_bytes: u64 = @as(u64, metas_in.len) * @sizeOf(Tfp5TensorMeta);
    const off_scales: u64 = alignUp16K(off_meta + meta_bytes);
    const sc_bytes: u64 = @as(u64, scales.len) * @sizeOf(u16);
    const off_su_sv: u64 = alignUp16K(off_scales + sc_bytes);
    const susv_bytes: u64 = @as(u64, su_sv.len) * @sizeOf(u16);
    const bmeta_off: u64 = alignUp8(off_su_sv + susv_bytes);
    const bmeta_bytes: u64 = block_meta_all.len;
    const off_weights: u64 = alignUp16K(bmeta_off + bmeta_bytes);
    const w_bytes: u64 = @as(u64, words.len) * @sizeOf(u32);
    const total_size: usize = @intCast(alignUp16K(off_weights + w_bytes));

    const out = try a.alloc(u8, total_size);
    errdefer a.free(out);
    @memset(out, 0);

    const metas_copy = try a.alloc(Tfp5TensorMeta, metas_in.len);
    defer a.free(metas_copy);
    @memcpy(metas_copy, metas_in);

    for (metas_copy, 0..) |*m, i| {
        if ((m.flags & flag_per_rowblk_rate) != 0) {
            if (i >= rel_bmeta_offs.len or rel_bmeta_offs[i] == std.math.maxInt(u64)) {
                return error.Tfq5BadRowblkMeta;
            }
            m.block_meta_off = bmeta_off + rel_bmeta_offs[i];
        } else {
            m.block_meta_off = 0;
        }
        if (m.weight_xxh64 == 0 and m.word_count > 0) {
            const ws: usize = @intCast(m.word_off);
            const wc: usize = @intCast(m.word_count);
            if (ws + wc > words.len) return error.Tfq5BadBounds;
            m.weight_xxh64 = xxh64(std.mem.sliceAsBytes(words[ws .. ws + wc]));
        }
    }

    const hdr = Tfp5Header{
        .magic = magic_tfp5,
        .version = format_version,
        .num_tensors = @intCast(metas_copy.len),
        .flags = 0,
        .off_meta = off_meta,
        .off_scales = off_scales,
        .off_su_sv = off_su_sv,
        .off_weights = off_weights,
        .total_scale_halfs = scales.len,
        .total_weight_words = words.len,
    };

    @memcpy(out[0..@sizeOf(Tfp5Header)], std.mem.asBytes(&hdr));
    if (meta_bytes > 0) @memcpy(out[@intCast(off_meta)..][0..@intCast(meta_bytes)], std.mem.sliceAsBytes(metas_copy));
    if (sc_bytes > 0) @memcpy(out[@intCast(off_scales)..][0..@intCast(sc_bytes)], std.mem.sliceAsBytes(scales));
    if (susv_bytes > 0) @memcpy(out[@intCast(off_su_sv)..][0..@intCast(susv_bytes)], std.mem.sliceAsBytes(su_sv));
    if (bmeta_bytes > 0) @memcpy(out[@intCast(bmeta_off)..][0..@intCast(bmeta_bytes)], block_meta_all);
    if (w_bytes > 0) @memcpy(out[@intCast(off_weights)..][0..@intCast(w_bytes)], std.mem.sliceAsBytes(words));
    return out;
}

// ============================================================================
// MoE Shard Metadata Builder (Supports 3-proj Gated & 2-proj Ergo Up+Down)
// ============================================================================
pub const ParsedMoeMetaLayout = struct {
    metas: []Tfq5ExpertMeta,
    num_experts: u32,
    hidden_size: u32,
    moe_inter: u32,
    orig_hidden: u32,
    orig_inter: u32,
    has_gate: bool,
};

const ParsedExpertProj = struct {
    expert_idx: u32,
    proj: enum { gate, up, down },
};

fn parseExpertTensorName(name: []const u8) ?ParsedExpertProj {
    if (name.len < 5 or name[0] != 'e') return null;
    const dot = std.mem.indexOfScalar(u8, name, '.') orelse return null;
    if (dot <= 1) return null;
    const eid = std.fmt.parseInt(u32, name[1..dot], 10) catch return null;
    const suffix = name[dot + 1 ..];
    if (std.mem.eql(u8, suffix, "gate") or std.mem.eql(u8, suffix, "gate_proj")) {
        return .{ .expert_idx = eid, .proj = .gate };
    } else if (std.mem.eql(u8, suffix, "up") or std.mem.eql(u8, suffix, "up_proj")) {
        return .{ .expert_idx = eid, .proj = .up };
    } else if (std.mem.eql(u8, suffix, "down") or std.mem.eql(u8, suffix, "down_proj")) {
        return .{ .expert_idx = eid, .proj = .down };
    }
    return null;
}

// Parse a TFP5 MoE shard into GPU-ready Tfq5ExpertMeta[num_experts].
// Automatically detects 3-projection gated MoE (e{eee}.{gate,up,down}) vs
// 2-projection Ergo MoE (e{eee}.{up,down}, has_gate = false).
pub fn parseMoeShardMetas(a: std.mem.Allocator, parsed: ParsedTfp5Shard) !ParsedMoeMetaLayout {
    var max_eid: ?u32 = null;
    var any_gate = false;
    var any_up = false;
    var any_down = false;

    for (parsed.metas) |m| {
        const ep = parseExpertTensorName(m.nameSlice()) orelse continue;
        if (max_eid == null or ep.expert_idx > max_eid.?) max_eid = ep.expert_idx;
        switch (ep.proj) {
            .gate => any_gate = true,
            .up => any_up = true,
            .down => any_down = true,
        }
    }
    if (max_eid == null or !any_up or !any_down) return error.Tfq5InvalidMoeLayout;

    const num_experts: u32 = max_eid.? + 1;
    const metas = try a.alloc(Tfq5ExpertMeta, num_experts);
    errdefer a.free(metas);
    for (metas) |*em| em.* = .{ .flags = if (any_gate) expert_flag_has_gate else 0 };

    const seen_mask = try a.alloc(u8, num_experts);
    defer a.free(seen_mask);
    @memset(seen_mask, 0);

    var hidden_size: u32 = 0;
    var moe_inter: u32 = 0;
    var orig_hidden: u32 = 0;
    var orig_inter: u32 = 0;

    for (parsed.metas) |m| {
        const ep = parseExpertTensorName(m.nameSlice()) orelse continue;
        if ((m.flags & flag_per_rowblk_rate) != 0) return error.Tfq5BadRate;
        if (!validRateX2(m.rate_x2)) return error.Tfq5BadRate;
        const em = &metas[ep.expert_idx];
        switch (ep.proj) {
            .gate => {
                if ((seen_mask[ep.expert_idx] & 1) != 0) return error.Tfq5DuplicateTensor;
                seen_mask[ep.expert_idx] |= 1;
                if (moe_inter == 0) {
                    moe_inter = m.R;
                    hidden_size = m.C;
                    orig_inter = m.orig_R;
                    orig_hidden = m.orig_C;
                } else if (m.R != moe_inter or m.C != hidden_size) {
                    return error.Tfq5InvalidMoeLayout;
                }
                em.gate_rate_x2 = m.rate_x2;
                em.gate_word_off = m.word_off;
                em.gate_sc_off = m.sc_off;
                em.gate_su_off = m.su_off;
                em.gate_sv_off = m.sv_off;
            },
            .up => {
                if ((seen_mask[ep.expert_idx] & 2) != 0) return error.Tfq5DuplicateTensor;
                seen_mask[ep.expert_idx] |= 2;
                if (moe_inter == 0) {
                    moe_inter = m.R;
                    hidden_size = m.C;
                    orig_inter = m.orig_R;
                    orig_hidden = m.orig_C;
                } else if (m.R != moe_inter or m.C != hidden_size) {
                    return error.Tfq5InvalidMoeLayout;
                }
                em.up_rate_x2 = m.rate_x2;
                em.up_word_off = m.word_off;
                em.up_sc_off = m.sc_off;
                em.up_su_off = m.su_off;
                em.up_sv_off = m.sv_off;
            },
            .down => {
                if ((seen_mask[ep.expert_idx] & 4) != 0) return error.Tfq5DuplicateTensor;
                seen_mask[ep.expert_idx] |= 4;
                if (hidden_size == 0) {
                    hidden_size = m.R;
                    moe_inter = m.C;
                    orig_hidden = m.orig_R;
                    orig_inter = m.orig_C;
                } else if (m.R != hidden_size or m.C != moe_inter) {
                    return error.Tfq5InvalidMoeLayout;
                }
                em.down_rate_x2 = m.rate_x2;
                em.down_word_off = m.word_off;
                em.down_sc_off = m.sc_off;
                em.down_su_off = m.su_off;
                em.down_sv_off = m.sv_off;
            },
        }
    }

    const expected_mask: u8 = if (any_gate) 0b111 else 0b110;
    for (seen_mask) |sm| {
        if (sm != expected_mask) return error.Tfq5InvalidMoeLayout;
    }

    return .{
        .metas = metas,
        .num_experts = num_experts,
        .hidden_size = hidden_size,
        .moe_inter = moe_inter,
        .orig_hidden = orig_hidden,
        .orig_inter = orig_inter,
        .has_gate = any_gate,
    };
}

// ============================================================================
// CPU Reference TFQ5 Codec & Decode (Bit-Exact with reference/tfq5_trellis.py)
// ============================================================================
pub fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

pub fn f32ToF16Bits(f: f32) u16 {
    const clamped = std.math.clamp(f, -65504.0, 65504.0);
    const h: f16 = @floatCast(clamped);
    return @bitCast(h);
}

pub const TilePlacement = struct {
    out_r: u32,
    in_c: u32,
};

pub inline fn placement(p: u32) TilePlacement {
    const l = p >> 3;
    const j = p & 7;
    return .{
        .out_r = (l >> 2) + 8 * (j >> 2),
        .in_c = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1),
    };
}

pub fn packTileSymbols(syms: *const [256]u32, rate_x2: u32, words_out: []u32) void {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    @memset(words_out[0..nw], 0);
    var bit_pos: u32 = 0;
    for (0..256) |p_us| {
        const p: u32 = @intCast(p_us);
        const k: u32 = if ((p & 1) != 0) ko else ke;
        const mask: u32 = (@as(u32, 1) << @intCast(k)) - 1;
        const sym = syms[p_us] & mask;
        var b: i32 = @as(i32, @intCast(k)) - 1;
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

pub fn decodeTileStatesLaneExact(words: []const u32, rate_x2: u32) [256]u32 {
    const ke = rateKEven(rate_x2);
    const ko = rateKOdd(rate_x2);
    const nw = tileU32Words(rate_x2);
    var states: [256]u32 = undefined;

    for (0..32) |l_us| {
        const l: u32 = @intCast(l_us);
        const b0: u32 = 16 + 4 * l * rate_x2 + ke;
        const widx: u32 = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);

        const t0: u32 = if (widx == 0) seed_init else if (widx <= nw) words[widx - 1] else 0;
        const t1: u32 = if (widx + 1 <= nw) words[widx] else 0;
        const t2: u32 = if (widx + 2 <= nw) words[widx + 1] else 0;

        const hi: u64 = (@as(u64, t0) << 32) | @as(u64, t1);
        const bits: u64 = (hi << off) | ((@as(u64, t2) << off) >> 32);

        for (0..4) |pair_us| {
            const pair: u32 = @intCast(pair_us);
            const sh_e: u6 = @intCast(48 - pair * rate_x2);
            const sh_o: u6 = @intCast(48 - pair * rate_x2 - ko);
            states[8 * l_us + 2 * pair_us] = @intCast((bits >> sh_e) & 0xFFFF);
            states[8 * l_us + 2 * pair_us + 1] = @intCast((bits >> sh_o) & 0xFFFF);
        }
    }
    return states;
}

// Decodes one 16x16 tile into row-major [16, 16] FP16 bit patterns (u16).
pub fn decodeTileFp16Bits(words: []const u32, rate_x2: u32, lut_fp16: *const [2048]u16) [256]u16 {
    const states = decodeTileStatesLaneExact(words, rate_x2);
    var tile: [256]u16 = undefined;
    for (0..256) |p_us| {
        const st = states[p_us];
        const idx: usize = @intCast((st *% mul_const) >> lut_shift);
        const pl = placement(@intCast(p_us));
        tile[pl.out_r * 16 + pl.in_c] = lut_fp16[idx];
    }
    return tile;
}

pub fn decodeTileFp16(words: []const u32, rate_x2: u32, lut_fp16: *const [2048]u16) [256]f32 {
    const bits = decodeTileFp16Bits(words, rate_x2, lut_fp16);
    var tile: [256]f32 = undefined;
    for (0..256) |i| tile[i] = f16BitsToF32(bits[i]);
    return tile;
}

pub fn fwht128Vec(v: *[128]f64) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = v[i + j];
                const b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    const inv = 1.0 / @sqrt(128.0);
    for (v) |*x| x.* *= inv;
}

pub fn fwht128_2d(blk: *[128 * 128]f64) void {
    for (0..128) |r| {
        fwht128Vec(blk[r * 128 ..][0..128]);
    }
    var col: [128]f64 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col[r] = blk[r * 128 + c];
        fwht128Vec(&col);
        for (0..128) |r| blk[r * 128 + c] = col[r];
    }
}

pub fn dequantizeMatrixMixed(
    a: std.mem.Allocator,
    words: []const u32,
    scales_f16: []const u16,
    R: u32,
    C: u32,
    rowblk_rates: []const u8,
    rowblk_word_offs: []const u64,
    lut_fp16: *const [2048]u16,
    su_f16: ?[]const u16,
    sv_f16: ?[]const u16,
) ![]f32 {
    if ((R & 127) != 0 or (C & 127) != 0) return error.Tfq5BadTensorMeta;
    const nbr = R / 128;
    const nbc = C / 128;
    if (rowblk_rates.len != nbr or rowblk_word_offs.len != nbr + 1) return error.Tfq5BadRowblkMeta;
    if (scales_f16.len != @as(usize, nbr) * @as(usize, nbc)) return error.Tfq5BadBounds;

    const out = try a.alloc(f32, @as(usize, R) * @as(usize, C));
    errdefer a.free(out);

    var q_blk: [128 * 128]f64 = undefined;
    for (0..nbr) |br| {
        const r2: u32 = rowblk_rates[br];
        if (!validRateX2(r2)) return error.Tfq5BadRate;
        const tw = tileU32Words(r2);
        const rb_off: usize = @intCast(rowblk_word_offs[br]);
        for (0..nbc) |bc| {
            const blk_off = rb_off + bc * 64 * tw;
            const sc: f64 = @floatCast(f16BitsToF32(scales_f16[br * nbc + bc]));
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_off = blk_off + (8 * tc8 + tr8) * tw;
                    const tile = decodeTileFp16(words[t_off .. t_off + tw], r2, lut_fp16);
                    for (0..16) |r_loc| {
                        for (0..16) |c_loc| {
                            q_blk[(tr8 * 16 + r_loc) * 128 + (tc8 * 16 + c_loc)] =
                                @as(f64, tile[r_loc * 16 + c_loc]) * sc;
                        }
                    }
                }
            }
            fwht128_2d(&q_blk);
            for (0..128) |r_loc| {
                const rg = br * 128 + r_loc;
                const sv_val: f64 = if (sv_f16) |sv| @floatCast(f16BitsToF32(sv[rg])) else 1.0;
                for (0..128) |c_loc| {
                    const cg = bc * 128 + c_loc;
                    const su_val: f64 = if (su_f16) |su| @floatCast(f16BitsToF32(su[cg])) else 1.0;
                    out[rg * C + cg] = @floatCast(q_blk[r_loc * 128 + c_loc] * sv_val * su_val);
                }
            }
        }
    }
    return out;
}

pub fn dequantizeMatrix(
    a: std.mem.Allocator,
    words: []const u32,
    scales_f16: []const u16,
    R: u32,
    C: u32,
    rate_x2: u32,
    lut_fp16: *const [2048]u16,
    su_f16: ?[]const u16,
    sv_f16: ?[]const u16,
) ![]f32 {
    if (!validRateX2(rate_x2)) return error.Tfq5BadRate;
    const nbr = R / 128;
    const nbc = C / 128;
    const rates = try a.alloc(u8, nbr);
    defer a.free(rates);
    @memset(rates, @intCast(rate_x2));
    const offs = try a.alloc(u64, nbr + 1);
    defer a.free(offs);
    for (0..nbr + 1) |br| {
        offs[br] = @as(u64, br) * @as(u64, nbc) * 256 * @as(u64, rate_x2);
    }
    return dequantizeMatrixMixed(a, words, scales_f16, R, C, rates, offs, lut_fp16, su_f16, sv_f16);
}

// Fast CPU reference matvec matching GPU shader flow:
//   x_rot = H_128(su * x) -> y_rot = sum_bc scale[br,bc] * Q_blk @ x_rot_bc -> y = sv * H_128(y_rot)
pub fn matvecRef(
    words: []const u32,
    scales_f16: []const u16,
    R: u32,
    C: u32,
    rate_x2: u32,
    lut_fp16: *const [2048]u16,
    su_f16: ?[]const u16,
    sv_f16: ?[]const u16,
    x_f32: []const f32,
    y_out: []f32,
) Error!void {
    if ((R & 127) != 0 or (C & 127) != 0 or !validRateX2(rate_x2)) return error.Tfq5BadTensorMeta;
    if (x_f32.len < C or y_out.len < R) return error.Tfq5BadBounds;
    const nbr = R / 128;
    const nbc = C / 128;
    const tw = tileU32Words(rate_x2);

    var x_blk: [128]f64 = undefined;
    var y_blk: [128]f64 = undefined;

    for (0..nbr) |br| {
        @memset(&y_blk, 0.0);
        for (0..nbc) |bc| {
            for (0..128) |c_loc| {
                const cg = bc * 128 + c_loc;
                const su_v: f64 = if (su_f16) |su| @floatCast(f16BitsToF32(su[cg])) else 1.0;
                x_blk[c_loc] = @as(f64, x_f32[cg]) * su_v;
            }
            fwht128Vec(&x_blk);

            const sc: f64 = @floatCast(f16BitsToF32(scales_f16[br * nbc + bc]));
            const blk_off = (br * nbc + bc) * 64 * tw;
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_off = blk_off + (8 * tc8 + tr8) * tw;
                    const tile = decodeTileFp16(words[t_off .. t_off + tw], rate_x2, lut_fp16);
                    for (0..16) |r_loc| {
                        var dot: f64 = 0.0;
                        for (0..16) |c_loc| {
                            dot += @as(f64, tile[r_loc * 16 + c_loc]) * x_blk[tc8 * 16 + c_loc];
                        }
                        y_blk[tr8 * 16 + r_loc] += dot * sc;
                    }
                }
            }
        }
        fwht128Vec(&y_blk);
        for (0..128) |r_loc| {
            const rg = br * 128 + r_loc;
            const sv_v: f64 = if (sv_f16) |sv| @floatCast(f16BitsToF32(sv[rg])) else 1.0;
            y_out[rg] = @floatCast(y_blk[r_loc] * sv_v);
        }
    }
}

// ============================================================================
// Vulkan GPU Uploaders & Runtime Types (Tfq5Tables, Tfq5Matrix, Tfq5MoeLayer, Store)
// ============================================================================
fn uploadOrImportRegion(
    ctx: *gpu.Context,
    host_ptr: [*]const u8,
    aligned_len: usize,
    force_zero_copy: bool,
    used_zc: *bool,
    zc_bytes: *usize,
) !gpu.Buffer {
    if (ctx.caps.is_uma and ctx.caps.has_ext_host_mem) {
        const zc_opt = if (force_zero_copy)
            ctx.tryAllocBufferNoCopy(host_ptr, aligned_len)
        else
            ctx.tryAllocBufferNoCopyDeviceLocal(host_ptr, aligned_len);
        if (zc_opt) |buf| {
            used_zc.* = true;
            zc_bytes.* += aligned_len;
            return buf;
        }
    }
    const db = try ctx.allocDeviceBuffer(aligned_len);
    errdefer ctx.freeBuffer(db);
    try ctx.upload(db, 0, host_ptr[0..aligned_len]);
    return db;
}

pub const Tfq5Tables = struct {
    ctx: *gpu.Context,
    lut_fp16_buf: gpu.Buffer,
    lut_e4m3_buf: gpu.Buffer,
    lut_fp16_host: [2048]u16,
    lut_e4m3_host: [2048]u8,
    payload_xxh64: u64,

    pub fn initFromTables(ctx: *gpu.Context, tbl: PwV5Tables) !Tfq5Tables {
        const fp16_buf = try ctx.allocDeviceBuffer(2048 * @sizeOf(u16));
        errdefer ctx.freeBuffer(fp16_buf);
        try ctx.upload(fp16_buf, 0, std.mem.sliceAsBytes(&tbl.lut_fp16));

        const e4m3_buf = try ctx.allocDeviceBuffer(2048 * @sizeOf(u8));
        errdefer ctx.freeBuffer(e4m3_buf);
        try ctx.upload(e4m3_buf, 0, &tbl.lut_e4m3);

        return .{
            .ctx = ctx,
            .lut_fp16_buf = fp16_buf,
            .lut_e4m3_buf = e4m3_buf,
            .lut_fp16_host = tbl.lut_fp16,
            .lut_e4m3_host = tbl.lut_e4m3,
            .payload_xxh64 = tbl.payload_xxh64,
        };
    }

    pub fn initCanonical(ctx: *gpu.Context) !Tfq5Tables {
        return initFromTables(ctx, buildCanonicalPwV5());
    }

    pub fn loadFile(a: std.mem.Allocator, ctx: *gpu.Context, path: []const u8) !Tfq5Tables {
        const raw = try os.mapFile(a, path);
        defer os.unmapFile(raw);
        const tbl = try parsePwV5Bytes(raw);
        return initFromTables(ctx, tbl);
    }

    pub fn deinit(self: *Tfq5Tables) void {
        self.ctx.freeBuffer(self.lut_e4m3_buf);
        self.ctx.freeBuffer(self.lut_fp16_buf);
    }
};

pub const Tfq5Matrix = struct {
    w_u32: gpu.BufferRef = .{},
    scales_f16: gpu.BufferRef = .{},
    su_f16: gpu.BufferRef = .{},
    sv_f16: gpu.BufferRef = .{},
    rowblk_rates_u8: gpu.BufferRef = .{},
    rowblk_word_offs_u64: gpu.BufferRef = .{},
    R: u32 = 0,
    C: u32 = 0,
    orig_R: u32 = 0,
    orig_C: u32 = 0,
    rate_x2: u32 = 0,
    flags: u32 = 0,

    pub inline fn hasSu(self: Tfq5Matrix) bool {
        return (self.flags & flag_has_su) != 0 and self.su_f16.gpu_addr != 0;
    }

    pub inline fn hasSv(self: Tfq5Matrix) bool {
        return (self.flags & flag_has_sv) != 0 and self.sv_f16.gpu_addr != 0;
    }

    pub inline fn isPerRowblkRate(self: Tfq5Matrix) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

pub const Tfq5MoeLayer = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    mapped: ?[]const u8 = null,
    weights_buf: gpu.Buffer,
    scales_buf: gpu.Buffer,
    su_sv_buf: ?gpu.Buffer = null,
    metas_buf: gpu.Buffer,
    metas: []Tfq5ExpertMeta,
    layer_idx: u32,
    num_experts: u32,
    hidden_size: u32,
    moe_inter: u32,
    orig_hidden: u32,
    orig_inter: u32,
    has_gate: bool,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn loadFromFile(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        path: []const u8,
        layer_idx: u32,
        force_zero_copy: bool,
        verify_checksums: bool,
    ) !Tfq5MoeLayer {
        const mapped = try os.mapFile(a, path);
        var keep_map = true;
        defer if (!keep_map) os.unmapFile(mapped);

        const parsed = try parseTfp5Bytes(mapped, verify_checksums);
        const layout = try parseMoeShardMetas(a, parsed);
        errdefer a.free(layout.metas);

        const hdr = parsed.hdr;
        const sc_off: usize = @intCast(hdr.off_scales);
        const susv_off: usize = @intCast(hdr.off_su_sv);
        const wt_off: usize = @intCast(hdr.off_weights);

        const sc_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_scale_halfs, @sizeOf(u16)) catch return error.Tfq5BadBounds, 4096)));
        const susv_raw_len = wt_off - susv_off;
        const wt_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_weight_words, @sizeOf(u32)) catch return error.Tfq5BadBounds, 4096)));
        if (sc_off > susv_off or sc_len > susv_off - sc_off or wt_off > mapped.len or wt_len > mapped.len - wt_off) {
            keep_map = false;
            return error.Tfq5BadBounds;
        }

        var used_zc = false;
        var zc_bytes: usize = 0;

        const scales_buf = try uploadOrImportRegion(ctx, mapped.ptr + sc_off, sc_len, force_zero_copy, &used_zc, &zc_bytes);
        errdefer ctx.freeBuffer(scales_buf);

        var su_sv_buf: ?gpu.Buffer = null;
        errdefer if (su_sv_buf) |b| ctx.freeBuffer(b);
        if (susv_raw_len > 0) {
            const susv_len: usize = @intCast(alignUp16K(@max(susv_raw_len, 4096)));
            if (susv_off > mapped.len or susv_len > mapped.len - susv_off) {
                keep_map = false;
                return error.Tfq5BadBounds;
            }
            su_sv_buf = try uploadOrImportRegion(ctx, mapped.ptr + susv_off, susv_len, force_zero_copy, &used_zc, &zc_bytes);
        }

        const weights_buf = try uploadOrImportRegion(ctx, mapped.ptr + wt_off, wt_len, force_zero_copy, &used_zc, &zc_bytes);
        errdefer ctx.freeBuffer(weights_buf);

        const metas_bytes = std.mem.sliceAsBytes(layout.metas);
        const metas_buf = try ctx.allocDeviceBuffer(@max(metas_bytes.len, 64));
        errdefer ctx.freeBuffer(metas_buf);
        try ctx.upload(metas_buf, 0, metas_bytes);

        if (!used_zc) keep_map = false;

        var total: usize = scales_buf.len + weights_buf.len + metas_buf.len;
        if (su_sv_buf) |b| total += b.len;

        return .{
            .a = a,
            .ctx = ctx,
            .mapped = if (used_zc) mapped else null,
            .weights_buf = weights_buf,
            .scales_buf = scales_buf,
            .su_sv_buf = su_sv_buf,
            .metas_buf = metas_buf,
            .metas = layout.metas,
            .layer_idx = layer_idx,
            .num_experts = layout.num_experts,
            .hidden_size = layout.hidden_size,
            .moe_inter = layout.moe_inter,
            .orig_hidden = layout.orig_hidden,
            .orig_inter = layout.orig_inter,
            .has_gate = layout.has_gate,
            .total_bytes = total,
            .zero_copy_bytes = zc_bytes,
        };
    }

    pub fn deinit(self: *Tfq5MoeLayer) void {
        self.ctx.freeBuffer(self.metas_buf);
        self.ctx.freeBuffer(self.weights_buf);
        if (self.su_sv_buf) |b| self.ctx.freeBuffer(b);
        self.ctx.freeBuffer(self.scales_buf);
        self.a.free(self.metas);
        if (self.mapped) |m| os.unmapFile(m);
    }
};

// Parse `moe_L{ll}.tffp5` filename -> layer index u32, or null if not a MoE shard filename.
pub fn parseMoeShardLayerIdx(fname: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, fname, "moe_L")) return null;
    if (!std.mem.endsWith(u8, fname, ".tffp5")) return null;
    const digits = fname["moe_L".len .. fname.len - ".tffp5".len];
    if (digits.len == 0) return null;
    return std.fmt.parseInt(u32, digits, 10) catch null;
}

pub fn canonicalModule(name: []const u8) []const u8 {
    var s = name;
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    if (std.mem.startsWith(u8, s, "language_model.model.")) {
        s = s["language_model.model.".len..];
    } else if (std.mem.startsWith(u8, s, "model.language_model.")) {
        s = s["model.language_model.".len..];
    } else if (std.mem.startsWith(u8, s, "language_model.")) {
        s = s["language_model.".len..];
    } else if (std.mem.startsWith(u8, s, "model.")) {
        s = s["model.".len..];
    }
    return s;
}

pub fn listTffp5Files(a: std.mem.Allocator, dir: []const u8) ![][]u8 {
    var out: std.ArrayList([]u8) = .empty;
    errdefer {
        for (out.items) |n| a.free(n);
        out.deinit(a);
    }

    if (comptime is_windows) {
        const win = struct {
            const INVALID_HANDLE_VALUE: usize = @bitCast(@as(isize, -1));
            const WIN32_FIND_DATAA = extern struct {
                dwFileAttributes: u32,
                ftCreationTime: [2]u32,
                ftLastAccessTime: [2]u32,
                ftLastWriteTime: [2]u32,
                nFileSizeHigh: u32,
                nFileSizeLow: u32,
                dwReserved0: u32,
                dwReserved1: u32,
                cFileName: [260]u8,
                cAlternateFileName: [14]u8,
            };
            extern "kernel32" fn FindFirstFileA(lpFileName: [*:0]const u8, lpFindFileData: *WIN32_FIND_DATAA) callconv(.winapi) *anyopaque;
            extern "kernel32" fn FindNextFileA(hFindFile: *anyopaque, lpFindFileData: *WIN32_FIND_DATAA) callconv(.winapi) i32;
            extern "kernel32" fn FindClose(hFindFile: *anyopaque) callconv(.winapi) i32;
        };
        const pattern = try std.fmt.allocPrint(a, "{s}\\*.tffp5", .{dir});
        defer a.free(pattern);
        const zpat = try a.dupeSentinel(u8, pattern, 0);
        defer a.free(zpat);

        var fd_data: win.WIN32_FIND_DATAA = std.mem.zeroes(win.WIN32_FIND_DATAA);
        const h = win.FindFirstFileA(zpat.ptr, &fd_data);
        if (@intFromPtr(h) == win.INVALID_HANDLE_VALUE) return out.toOwnedSlice(a);
        defer _ = win.FindClose(h);

        while (true) {
            const name = std.mem.sliceTo(&fd_data.cFileName, 0);
            if (name.len > 0 and name[0] != 0x2e and std.mem.endsWith(u8, name, ".tffp5")) {
                try out.append(a, try a.dupe(u8, name));
            }
            if (win.FindNextFileA(h, &fd_data) == 0) break;
        }
    } else {
        const zdir = try a.dupeSentinel(u8, dir, 0);
        defer a.free(zdir);
        const dp = std.c.opendir(zdir.ptr) orelse return out.toOwnedSlice(a);
        defer _ = std.c.closedir(dp);

        while (std.c.readdir(dp)) |ent| {
            const name = std.mem.sliceTo(&ent.name, 0);
            if (name.len > 0 and name[0] != 0x2e and std.mem.endsWith(u8, name, ".tffp5")) {
                try out.append(a, try a.dupe(u8, name));
            }
        }
    }

    std.mem.sort([]u8, out.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

pub fn hasTfq5Files(a: std.mem.Allocator, dir: []const u8) bool {
    const names = listTffp5Files(a, dir) catch return false;
    defer {
        for (names) |n| a.free(n);
        a.free(names);
    }
    return names.len > 0;
}

const LoadedDenseShard = struct {
    mapped: ?[]const u8 = null,
    scales_buf: gpu.Buffer,
    su_sv_buf: ?gpu.Buffer = null,
    weights_buf: gpu.Buffer,
    bmeta_buf: ?gpu.Buffer = null,
    bmeta_base_file_off: u64 = 0,
    metas: []Tfp5TensorMeta,
};

const DenseIndexEntry = struct {
    shard_idx: usize,
    meta_idx: usize,
};

pub const Store = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    tables: Tfq5Tables,
    dense_shards: std.ArrayList(LoadedDenseShard) = .empty,
    dense_index: std.StringHashMapUnmanaged(DenseIndexEntry) = .empty,
    moe_layers: std.AutoHashMapUnmanaged(u32, Tfq5MoeLayer) = .empty,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    pub fn open(a: std.mem.Allocator, ctx: *gpu.Context, dir: []const u8, force_zero_copy: bool) !?Store {
        const names = try listTffp5Files(a, dir);
        defer {
            for (names) |n| a.free(n);
            a.free(names);
        }
        if (names.len == 0) return null;

        const pw_path = try std.fs.path.join(a, &.{ dir, "pw_v5_tables.bin" });
        defer a.free(pw_path);
        const tables = Tfq5Tables.loadFile(a, ctx, pw_path) catch |err| switch (err) {
            error.FileNotFound, error.MapFailed => try Tfq5Tables.initCanonical(ctx),
            else => return err,
        };

        var store = Store{
            .a = a,
            .ctx = ctx,
            .tables = tables,
            .total_bytes = tables.lut_fp16_buf.len + tables.lut_e4m3_buf.len,
        };
        errdefer store.deinit();

        for (names) |fname| {
            const spath = try std.fs.path.join(a, &.{ dir, fname });
            defer a.free(spath);

            if (parseMoeShardLayerIdx(fname)) |layer_idx| {
                var moe_l = try Tfq5MoeLayer.loadFromFile(a, ctx, spath, layer_idx, force_zero_copy, true);
                errdefer moe_l.deinit();
                const gop = try store.moe_layers.getOrPut(a, layer_idx);
                if (gop.found_existing) return error.Tfq5DuplicateTensor;
                gop.value_ptr.* = moe_l;
                store.total_bytes += moe_l.total_bytes;
                store.zero_copy_bytes += moe_l.zero_copy_bytes;
                continue;
            }

            const mapped = try os.mapFile(a, spath);
            var keep_map = true;
            defer if (!keep_map) os.unmapFile(mapped);

            const parsed = try parseTfp5Bytes(mapped, true);
            const hdr = parsed.hdr;
            const metas_copy = try a.alloc(Tfp5TensorMeta, parsed.metas.len);
            errdefer a.free(metas_copy);
            @memcpy(std.mem.sliceAsBytes(metas_copy), std.mem.sliceAsBytes(parsed.metas));

            const sc_off: usize = @intCast(hdr.off_scales);
            const susv_off: usize = @intCast(hdr.off_su_sv);
            const wt_off: usize = @intCast(hdr.off_weights);
            const sc_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_scale_halfs, @sizeOf(u16)) catch return error.Tfq5BadBounds, 4096)));
            const wt_len: usize = @intCast(try alignUp16KChecked(@max(std.math.mul(u64, hdr.total_weight_words, @sizeOf(u32)) catch return error.Tfq5BadBounds, 4096)));
            if (sc_off > susv_off or sc_len > susv_off - sc_off or wt_off > mapped.len or wt_len > mapped.len - wt_off) {
                keep_map = false;
                return error.Tfq5BadBounds;
            }

            var used_zc = false;
            const sc_buf = try uploadOrImportRegion(ctx, mapped.ptr + sc_off, sc_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(sc_buf);

            var su_sv_buf: ?gpu.Buffer = null;
            errdefer if (su_sv_buf) |b| ctx.freeBuffer(b);
            if (wt_off > susv_off) {
                const susv_len: usize = @intCast(alignUp16K(@max(wt_off - susv_off, 4096)));
                if (susv_off > mapped.len or susv_len > mapped.len - susv_off) {
                    keep_map = false;
                    return error.Tfq5BadBounds;
                }
                su_sv_buf = try uploadOrImportRegion(ctx, mapped.ptr + susv_off, susv_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            }

            const wt_buf = try uploadOrImportRegion(ctx, mapped.ptr + wt_off, wt_len, force_zero_copy, &used_zc, &store.zero_copy_bytes);
            errdefer ctx.freeBuffer(wt_buf);

            var min_bm: u64 = std.math.maxInt(u64);
            var max_bm: u64 = 0;
            for (metas_copy) |m| {
                if ((m.flags & flag_per_rowblk_rate) != 0) {
                    const bm_end = m.block_meta_off + rowblkMetaBytes(m.R / 128);
                    if (m.block_meta_off < min_bm) min_bm = m.block_meta_off;
                    if (bm_end > max_bm) max_bm = bm_end;
                }
            }
            var bmeta_buf: ?gpu.Buffer = null;
            errdefer if (bmeta_buf) |b| ctx.freeBuffer(b);
            if (min_bm < max_bm) {
                const bm_bytes: usize = @intCast(max_bm - min_bm);
                const db = try ctx.allocDeviceBuffer(@max(bm_bytes, 64));
                errdefer ctx.freeBuffer(db);
                try ctx.upload(db, 0, mapped[@intCast(min_bm)..][0..bm_bytes]);
                bmeta_buf = db;
            }

            const si = store.dense_shards.items.len;
            try store.dense_shards.append(a, .{
                .mapped = if (used_zc) mapped else null,
                .scales_buf = sc_buf,
                .su_sv_buf = su_sv_buf,
                .weights_buf = wt_buf,
                .bmeta_buf = bmeta_buf,
                .bmeta_base_file_off = if (min_bm < max_bm) min_bm else 0,
                .metas = metas_copy,
            });
            if (!used_zc) keep_map = false;
            store.total_bytes += sc_buf.len + wt_buf.len;
            if (su_sv_buf) |b| store.total_bytes += b.len;
            if (bmeta_buf) |b| store.total_bytes += b.len;

            for (store.dense_shards.items[si].metas, 0..) |*m, mi| {
                const key = canonicalModule(m.nameSlice());
                const gop = try store.dense_index.getOrPut(a, key);
                if (gop.found_existing) return error.Tfq5DuplicateTensor;
                gop.value_ptr.* = .{ .shard_idx = si, .meta_idx = mi };
            }
        }

        return store;
    }

    pub fn findDense(self: *const Store, module: []const u8, orig_r: usize, orig_c: usize) ?Tfq5Matrix {
        const key = canonicalModule(module);
        const e = self.dense_index.get(key) orelse return null;
        const sh = &self.dense_shards.items[e.shard_idx];
        const m = &sh.metas[e.meta_idx];
        if (m.orig_R != orig_r or m.orig_C != orig_c) return null;

        var mat = Tfq5Matrix{
            .w_u32 = sh.weights_buf.view(@intCast(m.word_off * @sizeOf(u32))),
            .scales_f16 = sh.scales_buf.view(@as(usize, m.sc_off) * @sizeOf(u16)),
            .R = m.R,
            .C = m.C,
            .orig_R = m.orig_R,
            .orig_C = m.orig_C,
            .rate_x2 = m.rate_x2,
            .flags = m.flags,
        };
        if ((m.flags & flag_has_su) != 0 and sh.su_sv_buf != null) {
            mat.su_f16 = sh.su_sv_buf.?.view(@as(usize, m.su_off) * @sizeOf(u16));
        }
        if ((m.flags & flag_has_sv) != 0 and sh.su_sv_buf != null) {
            mat.sv_f16 = sh.su_sv_buf.?.view(@as(usize, m.sv_off) * @sizeOf(u16));
        }
        if ((m.flags & flag_per_rowblk_rate) != 0 and sh.bmeta_buf != null) {
            const rel: usize = @intCast(m.block_meta_off - sh.bmeta_base_file_off);
            const nbr = m.R / 128;
            const offs_delta: usize = @intCast(@as(u64, nbr) + rowblkMetaPadBytes(nbr));
            mat.rowblk_rates_u8 = sh.bmeta_buf.?.view(rel);
            mat.rowblk_word_offs_u64 = sh.bmeta_buf.?.view(rel + offs_delta);
        }
        return mat;
    }

    pub fn getMoeLayer(self: *const Store, layer_idx: u32) ?*const Tfq5MoeLayer {
        return self.moe_layers.getPtr(layer_idx);
    }

    pub fn deinit(self: *Store) void {
        self.dense_index.deinit(self.a);
        for (self.dense_shards.items) |sh| {
            if (sh.bmeta_buf) |b| self.ctx.freeBuffer(b);
            self.ctx.freeBuffer(sh.weights_buf);
            if (sh.su_sv_buf) |b| self.ctx.freeBuffer(b);
            self.ctx.freeBuffer(sh.scales_buf);
            self.a.free(sh.metas);
            if (sh.mapped) |m| os.unmapFile(m);
        }
        self.dense_shards.deinit(self.a);
        var it = self.moe_layers.valueIterator();
        while (it.next()) |ml| ml.deinit();
        self.moe_layers.deinit(self.a);
        self.tables.deinit();
    }
};

// ============================================================================
// Unit Tests
// ============================================================================
test "tfq5 canonical PWV5 tables XXH64 checksums, antisymmetry, and validation" {
    const tbl = buildCanonicalPwV5();
    try std.testing.expectEqual(canonical_payload_xxh64, tbl.payload_xxh64);
    try std.testing.expectEqual(@as(u64, 0xd4cd964a0c5fe993), xxh64(std.mem.sliceAsBytes(&tbl.lut_fp16)));
    try std.testing.expectEqual(@as(u64, 0xf85817b591d59aa9), xxh64(&tbl.lut_e4m3));

    const raw = std.mem.asBytes(&tbl);
    try std.testing.expectEqual(@as(usize, 16384), raw.len);
    try std.testing.expectEqual(canonical_pwv5_xxh64, xxh64(raw));

    // Verify exact antisymmetry and unit RMS of canonical normal bin-means LUT
    var sum_sq: f64 = 0.0;
    for (0..1024) |i| {
        try std.testing.expectEqual(tbl.lut_fp16[i], tbl.lut_fp16[2047 - i] ^ 0x8000);
        const v: f64 = @floatCast(f16BitsToF32(tbl.lut_fp16[i]));
        sum_sq += 2.0 * v * v;
    }
    const rms = @sqrt(sum_sq / 2048.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), rms, 1e-4);

    // Round-trip parse & bad-checksum rejection
    const parsed = try parsePwV5Bytes(raw);
    try std.testing.expectEqual(canonical_payload_xxh64, parsed.payload_xxh64);

    var corrupted: [16384]u8 = undefined;
    @memcpy(&corrupted, raw);
    corrupted[100] ^= 0x01;
    try std.testing.expectError(error.Tfq5BadChecksum, parsePwV5Bytes(&corrupted));
}

test "tfq5 golden tile decode matches reference vectors bit-exact for r2=3 and r2=6" {
    // Golden rate_x2 = 3 (1.5 bpw) vector from canonical TFQ5 reference
    const w_r3 = [_]u32{
        0x8d11a787, 0x4f15643e, 0x4ab11354, 0x10b9aa7e, 0xf6e7e079, 0xcbb69a61,
        0x7858baad, 0xbe11defc, 0x2d4de36d, 0x8ae8ca7e, 0x4244c83f, 0x0daa3ae6,
    };
    const st_r3 = decodeTileStatesLaneExact(&w_r3, 3);
    try std.testing.expectEqualSlices(u32, &.{ 46261, 53972, 42408, 38563, 11590, 46362, 27188, 43217 }, st_r3[0..8]);
    try std.testing.expectEqualSlices(u32, &.{ 46407, 54557, 43578, 43243, 20951, 18268, 36537, 15078 }, st_r3[248..256]);
    const tile_r3 = decodeTileFp16Bits(&w_r3, 3, &canonical_lut_fp16);
    try std.testing.expectEqual(@as(u64, 0x53965213d895f9af), xxh64(std.mem.sliceAsBytes(&tile_r3)));

    // Golden rate_x2 = 6 (3.0 bpw) vector from canonical TFQ5 reference
    const w_r6 = [_]u32{
        0x540d785a, 0xb12ff9e8, 0x45702be0, 0x20e46193, 0x056f6143, 0xff55802c,
        0x0f555f28, 0x2d5ab7ce, 0x4e0f69a3, 0x52b4af46, 0x59cdf972, 0xa13b1877,
        0x9587d9ad, 0x11e831ad, 0x7675b074, 0x9233f6b0, 0x8a312f0b, 0xdd62e348,
        0x0c9b0567, 0xfa9c1268, 0x600dd0cd, 0xf35bef9e, 0xd9b44212, 0x81489677,
    };
    const st_r6 = decodeTileStatesLaneExact(&w_r6, 6);
    try std.testing.expectEqualSlices(u32, &.{ 53970, 38549, 46248, 42304, 10758, 20533, 33199, 3448 }, st_r6[0..8]);
    try std.testing.expectEqualSlices(u32, &.{ 37898, 41042, 657, 5257, 42059, 8793, 4814, 38519 }, st_r6[248..256]);
    const tile_r6 = decodeTileFp16Bits(&w_r6, 6, &canonical_lut_fp16);
    try std.testing.expectEqual(@as(u64, 0x4677f4193a41968e), xxh64(std.mem.sliceAsBytes(&tile_r6)));

    // Verify forward shift-register identity vs lane extractor across ALL 8 rates (3..10)
    var prng = std.Random.DefaultPrng.init(0x54465135);
    const rng = prng.random();
    var r2: u32 = 3;
    while (r2 <= 10) : (r2 += 1) {
        const ke = rateKEven(r2);
        const ko = rateKOdd(r2);
        var syms: [256]u32 = undefined;
        var st_seq: [256]u32 = undefined;
        var st: u32 = seed_init;
        for (0..256) |p| {
            const k: u32 = if ((p & 1) != 0) ko else ke;
            const sym = rng.uintLessThan(u32, @as(u32, 1) << @intCast(k));
            syms[p] = sym;
            st = ((st << @intCast(k)) | sym) & 0xFFFF;
            st_seq[p] = st;
        }
        var words: [40]u32 = @splat(0);
        packTileSymbols(&syms, r2, words[0..tileU32Words(r2)]);
        const st_lane = decodeTileStatesLaneExact(words[0..tileU32Words(r2)], r2);
        try std.testing.expectEqualSlices(u32, &st_seq, &st_lane);
    }
}

test "tfq5 TFP5 shard round-trip, FLAG_PER_ROWBLK_RATE ABI, and matvec parity" {
    const a = std.testing.allocator;

    // 1. Validate locked FLAG_PER_ROWBLK_RATE binary ABI (nbr=3 requires 5 zero pad bytes)
    const rates = [_]u8{ 4, 6, 8 }; // 2.0, 3.0, 4.0 bpw
    const nbc: u32 = 2;
    const bm_size: usize = @intCast(rowblkMetaBytes(3));
    try std.testing.expectEqual(@as(usize, 8 + 4 * 8), bm_size);
    const bm = try a.alloc(u8, bm_size);
    defer a.free(bm);
    const total_mixed_words = try writeRowblkMeta(&rates, nbc, bm);
    try std.testing.expectEqual(@as(u64, 2 * 256 * (4 + 6 + 8)), total_mixed_words);

    var out_r: [3]u8 = undefined;
    var out_o: [4]u64 = undefined;
    try validateRowblkMeta(bm, 3, nbc, total_mixed_words, &out_r, &out_o);
    try std.testing.expectEqualSlices(u8, &rates, &out_r);
    try std.testing.expectEqualSlices(u64, &.{ 0, 2048, 5120, 9216 }, &out_o);

    // Non-zero pad byte must fail strict validation
    bm[4] = 0xFF;
    try std.testing.expectError(error.Tfq5BadRowblkMeta, validateRowblkMeta(bm, 3, nbc, total_mixed_words, null, null));
    bm[4] = 0;

    // Out-of-range rate must fail strict validation
    bm[1] = 11;
    try std.testing.expectError(error.Tfq5BadRate, validateRowblkMeta(bm, 3, nbc, total_mixed_words, null, null));
    bm[1] = 6;

    // 2. Round-trip TFP5 v5 shard containing 1 uniform tensor (with su+sv) + 1 mixed-rowblk tensor
    const uni_words: usize = @intCast(tensorU32Words(128, 128, 6));
    const mix_words: usize = @intCast(total_mixed_words);
    const all_words = try a.alloc(u32, uni_words + mix_words);
    defer a.free(all_words);
    for (all_words, 0..) |*w, i| w.* = @truncate(0x9E3779B9 ^ (i *% 2654435761));

    const all_scales = try a.alloc(u16, 1 + 3 * 2);
    defer a.free(all_scales);
    for (all_scales) |*s| s.* = f32ToF16Bits(0.05);

    const su_sv = try a.alloc(u16, 256);
    defer a.free(su_sv);
    for (0..128) |i| {
        su_sv[i] = f32ToF16Bits(0.8 + 0.003 * @as(f32, @floatFromInt(i)));
        su_sv[128 + i] = f32ToF16Bits(1.1 - 0.002 * @as(f32, @floatFromInt(i)));
    }

    var m0 = Tfp5TensorMeta{
        .R = 128,
        .C = 128,
        .orig_R = 128,
        .orig_C = 128,
        .rate_x2 = 6,
        .flags = flag_has_su | flag_has_sv,
        .sc_off = 0,
        .su_off = 0,
        .sv_off = 128,
        .snr_db = 21.0,
        .word_off = 0,
        .word_count = uni_words,
    };
    try m0.setName("layers.0.attention.wo");

    var m1 = Tfp5TensorMeta{
        .R = 384,
        .C = 256,
        .orig_R = 380,
        .orig_C = 250,
        .rate_x2 = 0,
        .flags = flag_per_rowblk_rate,
        .sc_off = 1,
        .su_off = no_vec,
        .sv_off = no_vec,
        .snr_db = 20.5,
        .word_off = uni_words,
        .word_count = mix_words,
    };
    try m1.setName("layers.0.feed_forward.up_proj");

    const shard_bytes = try writeTfp5ShardBytes(a, &.{ m0, m1 }, all_scales, su_sv, all_words, bm, &.{ std.math.maxInt(u64), 0 });
    defer a.free(shard_bytes);
    try std.testing.expectEqual(@as(usize, 0), shard_bytes.len % page_size);

    const parsed = try parseTfp5Bytes(shard_bytes, true);
    try std.testing.expectEqual(@as(u32, 2), parsed.hdr.num_tensors);
    try std.testing.expectEqualStrings("layers.0.attention.wo", parsed.metas[0].nameSlice());
    try std.testing.expectEqualStrings("layers.0.feed_forward.up_proj", parsed.metas[1].nameSlice());

    // Verify XXH64 catches single-bit corruption in weights
    shard_bytes[@intCast(parsed.hdr.off_weights)] ^= 0x80;
    try std.testing.expectError(error.Tfq5BadChecksum, parseTfp5Bytes(shard_bytes, true));
    shard_bytes[@intCast(parsed.hdr.off_weights)] ^= 0x80;

    // Verify dequantizeMatrix @ x == matvecRef (proving FWHT-128 duality!)
    const W = try dequantizeMatrix(a, all_words[0..uni_words], all_scales[0..1], 128, 128, 6, &canonical_lut_fp16, su_sv[0..128], su_sv[128..256]);
    defer a.free(W);
    var x: [128]f32 = undefined;
    for (0..128) |i| x[i] = @sin(@as(f32, @floatFromInt(i)) * 0.13);
    var y_mv: [128]f32 = undefined;
    try matvecRef(all_words[0..uni_words], all_scales[0..1], 128, 128, 6, &canonical_lut_fp16, su_sv[0..128], su_sv[128..256], &x, &y_mv);
    for (0..128) |r| {
        var ref_dot: f64 = 0.0;
        for (0..128) |c| ref_dot += @as(f64, W[r * 128 + c]) * @as(f64, x[c]);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_dot)), y_mv[r], 1e-4);
    }
}

test "tfq5 2-projection Ergo MoE and 3-projection gated MoE metadata layout" {
    const a = std.testing.allocator;

    // Filename parser checks
    try std.testing.expectEqual(@as(?u32, 1), parseMoeShardLayerIdx("moe_L01.tffp5"));
    try std.testing.expectEqual(@as(?u32, 63), parseMoeShardLayerIdx("moe_L63.tffp5"));
    try std.testing.expectEqual(@as(?u32, null), parseMoeShardLayerIdx("dense_00.tffp5"));

    // Build synthetic 2-projection Ergo MoE shard: E=2, H=256, I=128 (e000.up, e000.down, e001.up, e001.down)
    const H: u32 = 256;
    const I: u32 = 128;
    const r2: u32 = 6;
    const proj_words: u64 = tensorU32Words(I, H, r2); // same word count for [128,256] and [256,128]
    const total_w: usize = @intCast(proj_words * 4);
    const words = try a.alloc(u32, total_w);
    defer a.free(words);
    @memset(words, 0x13579BDF);

    const scales = try a.alloc(u16, 4 * 2);
    defer a.free(scales);
    @memset(scales, f32ToF16Bits(0.1));

    // Each projection has su (C) and sv (R): total (256+128)*4 = 1536 halfs
    const susv = try a.alloc(u16, 1536);
    defer a.free(susv);
    @memset(susv, f32ToF16Bits(1.0));

    var metas: [4]Tfp5TensorMeta = undefined;
    const names = [_][]const u8{ "e000.up", "e000.down", "e001.up", "e001.down" };
    var w_cur: u64 = 0;
    var sc_cur: u32 = 0;
    var sv_cur: u32 = 0;
    for (0..4) |i| {
        const is_down = (i & 1) == 1;
        const R = if (is_down) H else I;
        const C = if (is_down) I else H;
        metas[i] = .{
            .R = R,
            .C = C,
            .orig_R = R,
            .orig_C = C,
            .rate_x2 = r2,
            .flags = flag_has_su | flag_has_sv,
            .sc_off = sc_cur,
            .su_off = sv_cur,
            .sv_off = sv_cur + C,
            .word_off = w_cur,
            .word_count = proj_words,
        };
        try metas[i].setName(names[i]);
        w_cur += proj_words;
        sc_cur += (R / 128) * (C / 128);
        sv_cur += C + R;
    }

    const bytes = try writeTfp5ShardBytes(a, &metas, scales, susv, words, &.{}, &.{});
    defer a.free(bytes);

    const parsed = try parseTfp5Bytes(bytes, true);
    const moe = try parseMoeShardMetas(a, parsed);
    defer a.free(moe.metas);

    try std.testing.expect(!moe.has_gate);
    try std.testing.expectEqual(@as(u32, 2), moe.num_experts);
    try std.testing.expectEqual(H, moe.hidden_size);
    try std.testing.expectEqual(I, moe.moe_inter);
    try std.testing.expectEqual(@as(u32, 0), moe.metas[0].gate_rate_x2);
    try std.testing.expectEqual(no_vec, moe.metas[0].gate_su_off);
    try std.testing.expectEqual(no_vec, moe.metas[0].gate_sv_off);
    try std.testing.expectEqual(r2, moe.metas[0].up_rate_x2);
    try std.testing.expectEqual(r2, moe.metas[1].down_rate_x2);
    try std.testing.expectEqual(proj_words * 3, moe.metas[1].down_word_off);

    // Build synthetic 3-projection gated MoE shard: E=1, H=128, I=128 (e000.gate, e000.up, e000.down)
    const g_words: u64 = tensorU32Words(128, 128, 5);
    const gw_buf = try a.alloc(u32, @intCast(g_words * 3));
    defer a.free(gw_buf);
    @memset(gw_buf, 0x2468ACE0);
    const g_scales = [_]u16{ f32ToF16Bits(0.2), f32ToF16Bits(0.2), f32ToF16Bits(0.2) };
    var g_metas: [3]Tfp5TensorMeta = undefined;
    const g_names = [_][]const u8{ "e000.gate", "e000.up", "e000.down" };
    for (0..3) |i| {
        g_metas[i] = .{
            .R = 128,
            .C = 128,
            .orig_R = 128,
            .orig_C = 128,
            .rate_x2 = 5,
            .flags = 0,
            .sc_off = @intCast(i),
            .su_off = no_vec,
            .sv_off = no_vec,
            .word_off = @as(u64, i) * g_words,
            .word_count = g_words,
        };
        try g_metas[i].setName(g_names[i]);
    }
    const g_bytes = try writeTfp5ShardBytes(a, &g_metas, &g_scales, &.{}, gw_buf, &.{}, &.{});
    defer a.free(g_bytes);
    const g_parsed = try parseTfp5Bytes(g_bytes, true);
    const g_moe = try parseMoeShardMetas(a, g_parsed);
    defer a.free(g_moe.metas);
    try std.testing.expect(g_moe.has_gate);
    try std.testing.expectEqual(@as(u32, 1), g_moe.num_experts);
    try std.testing.expectEqual(@as(u32, 5), g_moe.metas[0].gate_rate_x2);
    try std.testing.expectEqual(expert_flag_has_gate, g_moe.metas[0].flags);
}

test "TFP5 shard bounds refuse wrapped offsets and counts" {
    var storage: [65536]u8 align(@alignOf(Tfp5Header)) = @splat(0);
    const buf = storage[0..];
    const hdr: *Tfp5Header = @ptrCast(buf.ptr);
    hdr.* = .{};
    hdr.num_tensors = 0;
    hdr.off_meta = @sizeOf(Tfp5Header);
    hdr.off_scales = 16384;
    hdr.off_su_sv = 32768;
    hdr.off_weights = 49152;
    hdr.total_scale_halfs = 256;
    hdr.total_weight_words = 512;

    // Sane header parses.
    _ = try parseTfp5Bytes(buf, false);

    // A scale count whose byte size wraps usize must not read as empty.
    hdr.total_scale_halfs = @as(u64, 1) << 63;
    try std.testing.expectError(error.Tfq5BadBounds, parseTfp5Bytes(buf, false));

    // A weights count whose byte size wraps usize must not read as empty.
    hdr.total_scale_halfs = 256;
    hdr.total_weight_words = @as(u64, 1) << 62;
    try std.testing.expectError(error.Tfq5BadBounds, parseTfp5Bytes(buf, false));

    // A meta offset beyond the scales section is refused without wrapping.
    hdr.total_weight_words = 512;
    hdr.off_meta = std.math.maxInt(u64) - 8;
    try std.testing.expectError(error.Tfq5BadBounds, parseTfp5Bytes(buf, false));
}
