//! TFQ5 format constants and headers, the XXH64 integrity hash, and row-block rate metadata layout.

const std = @import("std");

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

pub fn alignUp16KChecked(x: u64) Error!u64 {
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
    const nbr = std.math.cast(u32, rowblk_rates.len) orelse return error.Tfq5BadRowblkMeta;
    if (nbr == 0 or nbc == 0) return error.Tfq5BadRowblkMeta;
    const need = std.math.cast(usize, rowblkMetaBytes(nbr)) orelse return error.Tfq5BadRowblkMeta;
    if (dst.len < need) return error.Tfq5BadRowblkMeta;
    const pad: usize = @intCast(rowblkMetaPadBytes(nbr));
    const offs_off: usize = rowblk_rates.len + pad;

    // Validate every fallible condition before publishing destination bytes.
    var total: u64 = 0;
    for (rowblk_rates) |r| {
        if (!validRateX2(r)) return error.Tfq5BadRate;
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        total = std.math.add(u64, total, step) catch return error.Tfq5BadRowblkMeta;
    }

    @memcpy(dst[0..rowblk_rates.len], rowblk_rates);
    if (pad > 0) @memset(dst[rowblk_rates.len .. rowblk_rates.len + pad], 0);

    var cur: u64 = 0;
    for (rowblk_rates, 0..) |r, br| {
        std.mem.writeInt(u64, dst[offs_off + br * 8 ..][0..8], cur, .little);
        const step: u64 = @as(u64, nbc) * 256 * @as(u64, r);
        cur += step;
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
    const need = std.math.cast(usize, rowblkMetaBytes(nbr)) orelse return error.Tfq5BadRowblkMeta;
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
    }
    if (cur != expected_word_count) return error.Tfq5BadRowblkMeta;

    if (out_rates) |orates| @memcpy(orates[0..nbr], buf[0..nbr]);
    if (out_word_offs) |ow| {
        ow[0] = 0;
        for (0..nbr) |br| {
            ow[br + 1] = std.mem.readInt(u64, buf[offs_off + (br + 1) * 8 ..][0..8], .little);
        }
    }
}

test "FX121 row-block metadata errors preserve destination bytes" {
    for ([_]u8{ 0, 2, 11, 255 }) |bad_rate| {
        for (0..3) |bad_index| {
            var rates = [_]u8{ 3, 6, 10 };
            rates[bad_index] = bad_rate;
            var dst: [48]u8 = @splat(0xa5);
            try std.testing.expectError(error.Tfq5BadRate, writeRowblkMeta(&rates, 4, &dst));
            try std.testing.expect(std.mem.allEqual(u8, &dst, 0xa5));
        }
    }
}

test "FX121 row-block cumulative overflow preserves destination bytes" {
    const a = std.testing.allocator;
    const nbc = std.math.maxInt(u32);
    const step: u64 = @as(u64, nbc) * 256 * 10;
    const nbr: u32 = @intCast(std.math.maxInt(u64) / step + 1);
    const rates = try a.alloc(u8, nbr);
    defer a.free(rates);
    @memset(rates, 10);
    const dst = try a.alloc(u8, @intCast(rowblkMetaBytes(nbr)));
    defer a.free(dst);
    @memset(dst, 0xa5);
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(rates, nbc, dst));
    try std.testing.expect(std.mem.allEqual(u8, dst, 0xa5));
}

test "FX121 row-block metadata retains exact bytes and untouched tail" {
    var dst: [64]u8 = @splat(0xa5);
    const rates = [_]u8{ 3, 5, 6, 8, 10 };
    try std.testing.expectEqual(@as(u64, 32768), try writeRowblkMeta(&rates, 4, &dst));
    var expected: [64]u8 = undefined;
    _ = try std.fmt.hexToBytes(&expected, "030506080a000000" ++
        "0000000000000000" ++ "000c000000000000" ++ "0020000000000000" ++
        "0038000000000000" ++ "0058000000000000" ++ "0080000000000000" ++
        "a5a5a5a5a5a5a5a5");
    try std.testing.expectEqualSlices(u8, &expected, &dst);
    try validateRowblkMeta(&dst, rates.len, 4, 32768, null, null);
}

test "FX121 row-block empty geometry and short output refuse without writes" {
    const rates = [_]u8{ 3, 6, 10 };
    var dst: [40]u8 = @splat(0xa5);
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(&.{}, 4, &dst));
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(&rates, 0, &dst));
    try std.testing.expectError(error.Tfq5BadRowblkMeta, writeRowblkMeta(&rates, 4, dst[0..39]));
    try std.testing.expect(std.mem.allEqual(u8, &dst, 0xa5));
}

test "validateRowblkMeta preserves caller output slices on every failure path" {
    const rates = [_]u8{ 3, 6, 8 };
    const nbc: u32 = 4;
    var buf: [40]u8 = @splat(0);
    const total = try writeRowblkMeta(&rates, nbc, &buf);

    // Short out_rates must not clobber out_word_offs[0].
    var short_rates = [_]u8{ 0xaa, 0xaa };
    var offs = [_]u64{ 0xdead, 0xdead, 0xdead, 0xdead };
    try std.testing.expectError(error.Tfq5BadRowblkMeta, validateRowblkMeta(&buf, 3, nbc, total, &short_rates, &offs));
    try std.testing.expect(std.mem.allEqual(u8, &short_rates, 0xaa));
    try std.testing.expect(std.mem.allEqual(u64, &offs, 0xdead));

    // Late invalid rate must leave both output slices untouched.
    var bad_rate_buf = buf;
    bad_rate_buf[2] = 99;
    var out_rates = [_]u8{ 0xaa, 0xaa, 0xaa };
    try std.testing.expectError(error.Tfq5BadRate, validateRowblkMeta(&bad_rate_buf, 3, nbc, total, &out_rates, &offs));
    try std.testing.expect(std.mem.allEqual(u8, &out_rates, 0xaa));
    try std.testing.expect(std.mem.allEqual(u64, &offs, 0xdead));

    // Mismatched expected_word_count must also leave both output slices untouched.
    try std.testing.expectError(error.Tfq5BadRowblkMeta, validateRowblkMeta(&buf, 3, nbc, total + 1, &out_rates, &offs));
    try std.testing.expect(std.mem.allEqual(u8, &out_rates, 0xaa));
    try std.testing.expect(std.mem.allEqual(u64, &offs, 0xdead));

    // Valid metadata publishes exact rates and cumulative word offsets.
    try validateRowblkMeta(&buf, 3, nbc, total, &out_rates, &offs);
    try std.testing.expectEqualSlices(u8, &rates, &out_rates);
    try std.testing.expectEqual(@as(u64, 0), offs[0]);
    try std.testing.expectEqual(total, offs[3]);
}
