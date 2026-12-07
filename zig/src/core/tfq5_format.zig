//! TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw Weyl-Golden-Angle Gaussian Trellis) format, validators, and CPU ref.
const std = @import("std");
pub const tables = @import("tfq5_tables.zig");
pub const mixed = @import("tfq5_mixed.zig");
pub const RowblkMeta = mixed.RowblkMeta;
pub const ExpertMeta = mixed.ExpertMeta;
pub const MoeActMode = mixed.MoeActMode;
pub const rowblkMetaBytes = mixed.rowblkMetaBytes;
pub const dequantizeMixed = mixed.dequantizeMixed;
pub const matvecRefMixed = mixed.matvecRefMixed;

pub const magic_pwv5: u32 = 0x35565750;
pub const magic_tfp5: u32 = 0x35504654;
pub const format_version: u32 = 5;
pub const align_16k: usize = 16384;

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

pub const lut_fp16_offset: usize = 64;
pub const lut_fp16_bytes: usize = 2048 * 2;
pub const lut_e4m3_offset: usize = lut_fp16_offset + lut_fp16_bytes;
pub const lut_e4m3_bytes: usize = 2048;
pub const payload_bytes: usize = lut_fp16_bytes + lut_e4m3_bytes;

pub const PwV5Header = extern struct {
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
};

pub const PwV5Tables = extern struct {
    header: PwV5Header,
    lut_fp16: [2048]u16,
    lut_e4m3: [2048]u8,
    pad1: [align_16k - 64 - 4096 - 2048]u8,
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
    r: u32,
    c: u32,
    orig_r: u32,
    orig_c: u32,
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

    pub fn nameSlice(self: *align(1) const Tfp5TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn origR(self: *align(1) const Tfp5TensorMeta) u32 {
        return if (self.orig_r != 0) self.orig_r else self.r;
    }
    pub fn origC(self: *align(1) const Tfp5TensorMeta) u32 {
        return if (self.orig_c != 0) self.orig_c else self.c;
    }
    pub fn hasSu(self: *align(1) const Tfp5TensorMeta) bool {
        return (self.flags & flag_has_su) != 0;
    }
    pub fn hasSv(self: *align(1) const Tfp5TensorMeta) bool {
        return (self.flags & flag_has_sv) != 0;
    }
    pub fn isMixed(self: *align(1) const Tfp5TensorMeta) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(PwV5Header) == 64);
    std.debug.assert(@sizeOf(PwV5Tables) == align_16k);
    std.debug.assert(@offsetOf(PwV5Tables, "lut_fp16") == lut_fp16_offset);
    std.debug.assert(@offsetOf(PwV5Tables, "lut_e4m3") == lut_e4m3_offset);
    std.debug.assert(@sizeOf(Tfp5Header) == 64);
    std.debug.assert(@sizeOf(Tfp5TensorMeta) == 128);
}

pub const Error = error{
    InvalidTfq5Tables,
    InvalidTfq5Shard,
    InvalidTfq5Rate,
    InvalidTfq5Geometry,
    Tfq5ChecksumMismatch,
    Tfq5Overflow,
    Tfq5SharedTable, // two mixed-rate tensors' row-block tables share bytes, other than as one exact copy
};

pub const RateParams = struct {
    k_even: u32,
    k_odd: u32,
    tile_words: u32,
    block128_words: u32,
};

pub const PwV5TablesInfo = struct {
    header: PwV5Header,
    lut_fp16: []align(1) const u16,
    lut_e4m3: []const u8,
};

pub const Tfp5Shard = struct {
    bytes: []const u8,
    header: Tfp5Header,
    metas: []align(1) const Tfp5TensorMeta,
    scales: []align(1) const u16,
    su_sv: []align(1) const u16,
    weights: []align(1) const u32,
    hashes_verified: bool = true,

    pub fn find(self: Tfp5Shard, name: []const u8) ?*align(1) const Tfp5TensorMeta {
        for (self.metas) |*m| if (std.mem.eql(u8, m.nameSlice(), name)) return m;
        return null;
    }
    pub fn tensorWords(self: Tfp5Shard, m: *align(1) const Tfp5TensorMeta) []align(1) const u32 {
        return self.weights[@intCast(m.word_off)..][0..@intCast(m.word_count)];
    }
    pub fn tensorScales(self: Tfp5Shard, m: *align(1) const Tfp5TensorMeta) []align(1) const u16 {
        return self.scales[m.sc_off..][0..@intCast(matScales(m.r, m.c))];
    }
    pub fn tensorSu(self: Tfp5Shard, m: *align(1) const Tfp5TensorMeta) ?[]align(1) const u16 {
        return if (m.hasSu()) self.su_sv[m.su_off..][0..m.c] else null;
    }
    pub fn tensorSv(self: Tfp5Shard, m: *align(1) const Tfp5TensorMeta) ?[]align(1) const u16 {
        return if (m.hasSv()) self.su_sv[m.sv_off..][0..m.r] else null;
    }
    pub fn rowblkMeta(self: Tfp5Shard, m: *align(1) const Tfp5TensorMeta) ?RowblkMeta {
        if (!m.isMixed()) return null;
        return mixed.validateRowblkMeta(self.bytes, m.block_meta_off, m.r, m.c, m.word_count) catch null;
    }
};

pub fn alignUp16k(x: u64) u64 {
    return (x + @as(u64, align_16k) - 1) & ~(@as(u64, align_16k) - 1);
}

pub fn validRateX2(rate_x2: u32) bool {
    return rate_x2 >= 3 and rate_x2 <= 10;
}

pub fn rateParams(rate_x2: u32) Error!RateParams {
    if (!validRateX2(rate_x2)) return error.InvalidTfq5Rate;
    const tw = 4 * rate_x2;
    return .{
        .k_even = rate_x2 >> 1,
        .k_odd = (rate_x2 + 1) >> 1,
        .tile_words = tw,
        .block128_words = 64 * tw,
    };
}

pub fn matScales(r: u32, c: u32) u64 {
    return @as(u64, r / 128) * @as(u64, c / 128);
}

pub fn tensorU32Words(r: u32, c: u32, rate_x2: u32) Error!u64 {
    if (r == 0 or c == 0 or (r % 128) != 0 or (c % 128) != 0) return error.InvalidTfq5Geometry;
    const rp = try rateParams(rate_x2);
    const nblk = std.math.mul(u64, r / 128, c / 128) catch return error.Tfq5Overflow;
    return std.math.mul(u64, nblk, rp.block128_words) catch return error.Tfq5Overflow;
}

pub fn optimalCbScale(rate_x2: u32) f32 {
    if (rate_x2 <= 6) return 1.00;
    if (rate_x2 == 7) return 1.02;
    if (rate_x2 == 8) return 1.03;
    return 1.05;
}

/// Builds the canonical 16 KiB `PWV5` v5 binary table with exact XXH64 payload checksum.
pub fn buildCanonicalPwV5() PwV5Tables {
    var out: PwV5Tables = std.mem.zeroes(PwV5Tables);
    out.header = .{
        .magic = magic_pwv5,
        .version = format_version,
        .lut_size = lut_size,
        .mul_const = mul_const,
        .seed_init = seed_init,
        .lut_shift = lut_shift,
        .table_kind = 0,
        .flags = 0,
        .payload_xxh64 = 0,
        .pad0 = .{ 0, 0, 0, 0, 0, 0 },
    };
    out.lut_fp16 = tables.canonical_lut_fp16;
    out.lut_e4m3 = tables.canonical_lut_e4m3;
    const raw = std.mem.asBytes(&out);
    out.header.payload_xxh64 = std.hash.XxHash64.hash(0, raw[lut_fp16_offset..][0..payload_bytes]);
    return out;
}

fn finiteHalf(bits: u16) bool {
    return (bits & 0x7c00) != 0x7c00;
}

fn finiteE4m3(bits: u8) bool {
    return (bits & 0x7f) != 0x7f;
}

/// Validates a 16 KiB `PWV5` v5 table buffer including magic, parameters, finite entries, and payload XXH64.
pub fn validatePwV5Tables(bytes: []const u8) Error!PwV5TablesInfo {
    if (bytes.len != align_16k) return error.InvalidTfq5Tables;
    const h: PwV5Header = std.mem.bytesToValue(PwV5Header, bytes[0..@sizeOf(PwV5Header)]);
    if (h.magic != magic_pwv5 or h.version != format_version) return error.InvalidTfq5Tables;
    if (h.lut_size != lut_size or h.mul_const != mul_const) return error.InvalidTfq5Tables;
    if (h.seed_init != seed_init or h.lut_shift != lut_shift) return error.InvalidTfq5Tables;
    if (h.table_kind != 0 or h.flags != 0) return error.InvalidTfq5Tables;

    const payload = bytes[lut_fp16_offset..][0..payload_bytes];
    if (std.hash.XxHash64.hash(0, payload) != h.payload_xxh64) return error.Tfq5ChecksumMismatch;

    const lut_fp16 = std.mem.bytesAsSlice(u16, bytes[lut_fp16_offset..][0..lut_fp16_bytes]);
    const lut_e4m3 = bytes[lut_e4m3_offset..][0..lut_e4m3_bytes];
    for (lut_fp16) |raw| if (!finiteHalf(raw)) return error.InvalidTfq5Tables;
    for (lut_e4m3) |raw| if (!finiteE4m3(raw)) return error.InvalidTfq5Tables;
    return .{ .header = h, .lut_fp16 = lut_fp16, .lut_e4m3 = lut_e4m3 };
}

/// Validates a `TFP5` v5 dense shard header, section alignments/bounds, tensor metadata, and per-tensor XXH64.
pub fn validateTfp5Shard(bytes: []const u8) Error!Tfp5Shard {
    return validateTfp5ShardMode(bytes, true);
}

/// Validates a `TFP5` v5 shard's header, alignments, bounds, and metadata without hashing the weight payload.
pub fn validateTfp5ShardLayout(bytes: []const u8) Error!Tfp5Shard {
    return validateTfp5ShardMode(bytes, false);
}

fn validateTfp5ShardMode(bytes: []const u8, verify_hash: bool) Error!Tfp5Shard {
    if (bytes.len < @sizeOf(Tfp5Header)) return error.InvalidTfq5Shard;
    const h: Tfp5Header = std.mem.bytesToValue(Tfp5Header, bytes[0..@sizeOf(Tfp5Header)]);
    if (h.magic != magic_tfp5 or h.version != format_version) return error.InvalidTfq5Shard;
    if ((h.off_scales % align_16k) != 0 or (h.off_su_sv % align_16k) != 0 or (h.off_weights % align_16k) != 0) {
        return error.InvalidTfq5Shard;
    }
    const meta_bytes = std.math.mul(u64, h.num_tensors, @sizeOf(Tfp5TensorMeta)) catch return error.Tfq5Overflow;
    const meta_end = std.math.add(u64, h.off_meta, meta_bytes) catch return error.Tfq5Overflow;
    const sc_bytes = std.math.mul(u64, h.total_scale_halfs, 2) catch return error.Tfq5Overflow;
    const sc_end = std.math.add(u64, h.off_scales, sc_bytes) catch return error.Tfq5Overflow;
    const w_bytes = std.math.mul(u64, h.total_weight_words, 4) catch return error.Tfq5Overflow;
    const w_end = std.math.add(u64, h.off_weights, w_bytes) catch return error.Tfq5Overflow;
    if (h.off_meta < @sizeOf(Tfp5Header) or meta_end > h.off_scales) return error.InvalidTfq5Shard;
    if (sc_end > h.off_su_sv or h.off_su_sv > h.off_weights or w_end > bytes.len) return error.InvalidTfq5Shard;
    const su_sv_bytes = h.off_weights - h.off_su_sv;
    if ((su_sv_bytes % 2) != 0) return error.InvalidTfq5Shard;
    const su_sv_cap = su_sv_bytes / 2;
    const raw_meta = bytes[@intCast(h.off_meta)..@intCast(meta_end)];
    const metas: []align(1) const Tfp5TensorMeta = std.mem.bytesAsSlice(Tfp5TensorMeta, raw_meta);
    const raw_scales = bytes[@intCast(h.off_scales)..@intCast(sc_end)];
    const raw_su_sv = bytes[@intCast(h.off_su_sv)..@intCast(h.off_weights)];
    const raw_weights = bytes[@intCast(h.off_weights)..@intCast(w_end)];
    const susv_end = try mixed.susvUsedEnd(h.off_su_sv, metas);
    for (metas) |*m| {
        if (m.nameSlice().len == 0) return error.InvalidTfq5Shard;
        if (m.r == 0 or m.c == 0 or (m.r % 128) != 0 or (m.c % 128) != 0) return error.InvalidTfq5Geometry;
        if (m.orig_r > m.r or m.orig_c > m.c) return error.InvalidTfq5Geometry;
        if (m.isMixed()) {
            if (m.rate_x2 != 0) return error.InvalidTfq5Rate;
            try mixed.checkBlockMetaNonOverlap(h, m, meta_end, sc_end, susv_end, w_end);
            _ = try mixed.validateRowblkMeta(bytes, m.block_meta_off, m.r, m.c, m.word_count);
        } else {
            if (m.block_meta_off != 0) return error.InvalidTfq5Shard;
            if (m.word_count != try tensorU32Words(m.r, m.c, m.rate_x2)) return error.InvalidTfq5Shard;
        }
        const es = matScales(m.r, m.c);
        const w_last = std.math.add(u64, m.word_off, m.word_count) catch return error.Tfq5Overflow;
        const s_last = std.math.add(u64, m.sc_off, es) catch return error.Tfq5Overflow;
        if (w_last > h.total_weight_words or s_last > h.total_scale_halfs) return error.InvalidTfq5Shard;
        if (m.hasSu()) {
            if (m.su_off == no_vec) return error.InvalidTfq5Shard;
            const end = std.math.add(u64, m.su_off, m.c) catch return error.Tfq5Overflow;
            if (end > su_sv_cap) return error.InvalidTfq5Shard;
        } else if (m.su_off != no_vec) return error.InvalidTfq5Shard;
        if (m.hasSv()) {
            if (m.sv_off == no_vec) return error.InvalidTfq5Shard;
            const end = std.math.add(u64, m.sv_off, m.r) catch return error.Tfq5Overflow;
            if (end > su_sv_cap) return error.InvalidTfq5Shard;
        } else if (m.sv_off != no_vec) return error.InvalidTfq5Shard;
        if (verify_hash) {
            const wb_off: usize = @intCast(m.word_off * 4);
            const wb_len: usize = @intCast(m.word_count * 4);
            if (std.hash.XxHash64.hash(0, raw_weights[wb_off..][0..wb_len]) != m.weight_xxh64) {
                return error.Tfq5ChecksumMismatch;
            }
        }
    }
    try mixed.checkBlockMetaTablesDisjoint(metas);
    return .{
        .bytes = bytes,
        .header = h,
        .metas = metas,
        .scales = std.mem.bytesAsSlice(u16, raw_scales),
        .su_sv = std.mem.bytesAsSlice(u16, raw_su_sv),
        .weights = std.mem.bytesAsSlice(u32, raw_weights),
        .hashes_verified = verify_hash,
    };
}

pub const Coord = struct { out_r: u32, in_c: u32 };

/// MMA m16n8k16 placement: stream index `p in 0..255` -> `(out_r, in_c)` in `0..15`.
pub fn placement(p: u32) Coord {
    const l = p >> 3;
    const j = p & 7;
    return .{
        .out_r = (l >> 2) + 8 * (j >> 2),
        .in_c = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1),
    };
}

/// Packs 256 symbols (even: `k_even` bits, odd: `k_odd` bits) MSB-first into `4 * rate_x2` u32 words.
pub fn packTileSymbols(syms: *const [256]u32, rate_x2: u32, words_out: []u32) Error!void {
    const rp = try rateParams(rate_x2);
    if (words_out.len < rp.tile_words) return error.InvalidTfq5Geometry;
    @memset(words_out[0..rp.tile_words], 0);
    var bit_pos: u32 = 0;
    for (0..256) |p| {
        const k: u5 = @intCast(if ((p & 1) != 0) rp.k_odd else rp.k_even);
        const mask: u32 = (@as(u32, 1) << k) - 1;
        const sym: u32 = syms[p] & mask;
        var rem: u32 = k;
        while (rem > 0) {
            rem -= 1;
            if (((sym >> @intCast(rem)) & 1) != 0) {
                const w = bit_pos >> 5;
                const off: u5 = @intCast(31 - (bit_pos & 31));
                words_out[w] |= @as(u32, 1) << off;
            }
            bit_pos += 1;
        }
    }
}

fn virtualWord(words: []align(1) const u32, idx: u32, nwords: u32) u32 {
    if (idx == 0) return seed_init;
    if (idx <= nwords) return words[idx - 1];
    return 0;
}

/// Exact lane-parallel 64-bit state extraction matching CUDA/Metal kernels for all 32 lanes (256 states).
pub fn decodeTileStatesLane(words: []align(1) const u32, rate_x2: u32, states_out: *[256]u16) Error!void {
    const rp = try rateParams(rate_x2);
    if (words.len < rp.tile_words) return error.InvalidTfq5Geometry;
    for (0..32) |l_usize| {
        const l: u32 = @intCast(l_usize);
        const b0 = 16 + 4 * l * rate_x2 + rp.k_even;
        const widx = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);
        const t0: u64 = virtualWord(words, widx, rp.tile_words);
        const t1: u64 = virtualWord(words, widx + 1, rp.tile_words);
        const t2: u64 = virtualWord(words, widx + 2, rp.tile_words);
        const hi: u64 = (t0 << 32) | t1;
        const bits: u64 = if (off != 0) ((hi << off) | (t2 >> @intCast(32 - @as(u32, off)))) else hi;
        for (0..4) |pair_usize| {
            const pair: u32 = @intCast(pair_usize);
            const sh_even: u6 = @intCast(48 - pair * rate_x2);
            const sh_odd: u6 = @intCast(48 - pair * rate_x2 - rp.k_odd);
            states_out[8 * l_usize + 2 * pair_usize] = @truncate(bits >> sh_even);
            states_out[8 * l_usize + 2 * pair_usize + 1] = @truncate(bits >> sh_odd);
        }
    }
}

/// Weyl-Golden-Angle hash index `((state * 0x61C88647) >> 21)` in `0..2047`.
pub inline fn lutIndex(state: u16) u32 {
    return (@as(u32, state) *% mul_const) >> lut_shift;
}

/// Decodes one 16x16 tile into row-major `[256]u16` exact IEEE-754 fp16 bit patterns.
pub fn decodeTileFp16Bits(
    words: []align(1) const u32,
    rate_x2: u32,
    lut_fp16: []align(1) const u16,
    tile_out: *[256]u16,
) Error!void {
    if (lut_fp16.len < lut_size) return error.InvalidTfq5Tables;
    var states: [256]u16 = undefined;
    try decodeTileStatesLane(words, rate_x2, &states);
    for (0..256) |p| {
        const c = placement(@intCast(p));
        tile_out[c.out_r * 16 + c.in_c] = lut_fp16[lutIndex(states[p])];
    }
}

/// Orthonormal Sylvester FWHT-128 in place (`v <- H_128 v`, dividing by `sqrt(128)`).
pub fn fwht128(v: *[128]f64) void {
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
    for (v) |*e| e.* *= inv;
}

/// Orthonormal 2D Sylvester FWHT-128 in place on row-major `[128, 128]`.
pub fn fwht128_2d(block: *[128 * 128]f64) void {
    for (0..128) |r| fwht128(block[r * 128 ..][0..128]);
    var col: [128]f64 = undefined;
    for (0..128) |c| {
        for (0..128) |r| col[r] = block[r * 128 + c];
        fwht128(&col);
        for (0..128) |r| block[r * 128 + c] = col[r];
    }
}

/// Decodes one 128x128 super-block (`tc8`-major tiles) and applies `scale * H_128 Q H_128^T` in f64.
pub fn dequantizeBlock128(
    blk_words: []align(1) const u32,
    scale_u16: u16,
    rate_x2: u32,
    lut_fp16: []align(1) const u16,
    out_block: *[128 * 128]f64,
) Error!void {
    const rp = try rateParams(rate_x2);
    if (blk_words.len < rp.block128_words) return error.InvalidTfq5Geometry;
    const scale: f64 = @floatCast(@as(f16, @bitCast(scale_u16)));
    var tile_bits: [256]u16 = undefined;
    for (0..8) |tc8| {
        for (0..8) |tr8| {
            const t_off = (8 * tc8 + tr8) * rp.tile_words;
            try decodeTileFp16Bits(blk_words[t_off..][0..rp.tile_words], rate_x2, lut_fp16, &tile_bits);
            for (0..16) |r| {
                const dst = (tr8 * 16 + r) * 128 + tc8 * 16;
                for (0..16) |c| {
                    const v: f64 = @floatCast(@as(f16, @bitCast(tile_bits[r * 16 + c])));
                    out_block[dst + c] = v * scale;
                }
            }
        }
    }
    fwht128_2d(out_block);
}

/// Reference f64 dequantization of a full `[r, c]` TFQ5 matrix (`br`-major blocks) with optional `su`/`sv`.
pub fn dequantizeMatrix(
    words: []align(1) const u32,
    scales_u16: []align(1) const u16,
    r: u32,
    c: u32,
    rate_x2: u32,
    lut_fp16: []align(1) const u16,
    su_u16: ?[]align(1) const u16,
    sv_u16: ?[]align(1) const u16,
    out_w: []f64,
) Error!void {
    const ew = try tensorU32Words(r, c, rate_x2);
    const es = matScales(r, c);
    if (words.len < ew or scales_u16.len < es or out_w.len < @as(usize, r) * @as(usize, c)) {
        return error.InvalidTfq5Geometry;
    }
    if (su_u16) |su| if (su.len < c) return error.InvalidTfq5Geometry;
    if (sv_u16) |sv| if (sv.len < r) return error.InvalidTfq5Geometry;

    const rp = try rateParams(rate_x2);
    const nbr: usize = r / 128;
    const nbc: usize = c / 128;
    var blk: [128 * 128]f64 = undefined;
    for (0..nbr) |br| {
        for (0..nbc) |bc| {
            const idx = br * nbc + bc;
            const b_off = idx * rp.block128_words;
            try dequantizeBlock128(words[b_off..][0..rp.block128_words], scales_u16[idx], rate_x2, lut_fp16, &blk);
            for (0..128) |lr| {
                const row_off = (br * 128 + lr) * @as(usize, c) + bc * 128;
                @memcpy(out_w[row_off..][0..128], blk[lr * 128 ..][0..128]);
            }
        }
    }
    if (sv_u16) |sv| {
        for (0..r) |row| {
            const sv_f: f64 = @floatCast(@as(f16, @bitCast(sv[row])));
            const row_off = row * @as(usize, c);
            for (0..c) |col| out_w[row_off + col] *= sv_f;
        }
    }
    if (su_u16) |su| {
        for (0..r) |row| {
            const row_off = row * @as(usize, c);
            for (0..c) |col| {
                const su_f: f64 = @floatCast(@as(f16, @bitCast(su[col])));
                out_w[row_off + col] *= su_f;
            }
        }
    }
}

/// Reference f64 matvec `y = W @ x` using factored FWHT (`sv * H_128(sum_bc S_blk Q (H_128(su * x)))`).
pub fn matvecRef(
    words: []align(1) const u32,
    scales_u16: []align(1) const u16,
    r: u32,
    c: u32,
    rate_x2: u32,
    lut_fp16: []align(1) const u16,
    su_u16: ?[]align(1) const u16,
    sv_u16: ?[]align(1) const u16,
    x: []const f32,
    y_out: []f64,
) Error!void {
    const ew = try tensorU32Words(r, c, rate_x2);
    const es = matScales(r, c);
    if (words.len < ew or scales_u16.len < es or x.len < c or y_out.len < r) return error.InvalidTfq5Geometry;
    if (su_u16) |su| if (su.len < c) return error.InvalidTfq5Geometry;
    if (sv_u16) |sv| if (sv.len < r) return error.InvalidTfq5Geometry;

    const rp = try rateParams(rate_x2);
    const nbr: usize = r / 128;
    const nbc: usize = c / 128;
    var tile_bits: [256]u16 = undefined;
    var x_rot: [128]f64 = undefined;
    var acc: [128]f64 = undefined;

    for (0..nbr) |br| {
        @memset(&acc, 0.0);
        for (0..nbc) |bc| {
            for (0..128) |lc| {
                const col = bc * 128 + lc;
                const su_f: f64 = if (su_u16) |su| @floatCast(@as(f16, @bitCast(su[col]))) else 1.0;
                x_rot[lc] = @as(f64, x[col]) * su_f;
            }
            fwht128(&x_rot);
            const idx = br * nbc + bc;
            const scale: f64 = @floatCast(@as(f16, @bitCast(scales_u16[idx])));
            const b_off = idx * rp.block128_words;
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    const t_off = b_off + (8 * tc8 + tr8) * rp.tile_words;
                    try decodeTileFp16Bits(words[t_off..][0..rp.tile_words], rate_x2, lut_fp16, &tile_bits);
                    for (0..16) |lr| {
                        var sum: f64 = 0.0;
                        for (0..16) |lc| {
                            const w: f64 = @floatCast(@as(f16, @bitCast(tile_bits[lr * 16 + lc])));
                            sum += w * x_rot[tc8 * 16 + lc];
                        }
                        acc[tr8 * 16 + lr] += sum * scale;
                    }
                }
            }
        }
        fwht128(&acc);
        for (0..128) |lr| {
            const row = br * 128 + lr;
            const sv_f: f64 = if (sv_u16) |sv| @floatCast(@as(f16, @bitCast(sv[row]))) else 1.0;
            y_out[row] = acc[lr] * sv_f;
        }
    }
}

test {
    _ = @import("tfq5_format_test.zig");
}
