//! TFQ v6 (`TFQ`, 1.5..6.0 bpw zero-LUT pure-ALU IH-4 SWAR) format parser, validator, and CPU reference.
const std = @import("std");

pub const magic_tfp6: u32 = 0x36504654;
pub const format_version: u32 = 6;
pub const align_16k: usize = 16384;
pub const tfq6_l: u32 = 18;
pub const tfq6_mask: u32 = 0x3FFFF;
pub const tfq6_seed: u32 = 0x9E375A5A;

pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const flag_a8_hadamard: u32 = 1 << 3;
pub const valid_hdr_flags: u32 = flag_a8_hadamard;
pub const valid_meta_flags: u32 = flag_has_su | flag_has_sv | flag_per_rowblk_rate | flag_a8_hadamard;
pub const no_vec: u32 = 0xFFFFFFFF;

pub const m0 = [4]u32{ 0x6A09E667, 0xBB67AE85, 0x3C6EF373, 0xA54FF53B };
pub const m1 = [4]u32{ 0x510E527F, 0x9B05688D, 0x1F83D9AB, 0x5BE0CD19 };

pub const RateSpec = struct {
    k_sc: u32,
    f_bits: u32,
    a_mul: u32,
    b_mul: u32,
    bias_byte: u32,
    w_c: u32,
    w_tot: u32,
    unit_u32: u32,

    pub fn unitF32(self: RateSpec) f32 {
        return @bitCast(self.unit_u32);
    }
    pub fn block128Words(self: RateSpec) u32 {
        return self.w_tot * 64;
    }
};

pub const rate_specs = [13]RateSpec{
    .{ .k_sc = 0, .f_bits = 0, .a_mul = 0, .b_mul = 0, .bias_byte = 0, .w_c = 0, .w_tot = 0, .unit_u32 = 0 },
    .{ .k_sc = 2, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 4, .w_tot = 4, .unit_u32 = 0x3D99999A },
    .{ .k_sc = 4, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 8, .w_tot = 8, .unit_u32 = 0x3DC28F5C },
    .{ .k_sc = 6, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 12, .w_tot = 12, .unit_u32 = 0x3DD1EB85 },
    .{ .k_sc = 8, .f_bits = 0, .a_mul = 1, .b_mul = 0, .bias_byte = 98, .w_c = 16, .w_tot = 16, .unit_u32 = 0x3DE56042 },
    .{ .k_sc = 6, .f_bits = 1, .a_mul = 1, .b_mul = 6, .bias_byte = 92, .w_c = 12, .w_tot = 20, .unit_u32 = 0x3DC7AE14 },
    .{ .k_sc = 8, .f_bits = 1, .a_mul = 1, .b_mul = 5, .bias_byte = 93, .w_c = 16, .w_tot = 24, .unit_u32 = 0x3DD91687 },
    .{ .k_sc = 6, .f_bits = 2, .a_mul = 1, .b_mul = 3, .bias_byte = 89, .w_c = 12, .w_tot = 28, .unit_u32 = 0x3DCCCCCD },
    .{ .k_sc = 8, .f_bits = 2, .a_mul = 2, .b_mul = 5, .bias_byte = 53, .w_c = 16, .w_tot = 32, .unit_u32 = 0x3D54FDF4 },
    .{ .k_sc = 6, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 12, .w_tot = 36, .unit_u32 = 0x3CFDF3B6 },
    .{ .k_sc = 8, .f_bits = 3, .a_mul = 3, .b_mul = 5, .bias_byte = 3, .w_c = 16, .w_tot = 40, .unit_u32 = 0x3CFDF3B6 },
    .{ .k_sc = 6, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 12, .w_tot = 44, .unit_u32 = 0x3D1374BC },
    .{ .k_sc = 8, .f_bits = 4, .a_mul = 3, .b_mul = 2, .bias_byte = 8, .w_c = 16, .w_tot = 48, .unit_u32 = 0x3D16BB99 },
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

    pub fn nameSlice(self: *align(1) const Tfp6TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }
    pub fn origR(self: *align(1) const Tfp6TensorMeta) u32 {
        return if (self.orig_r != 0) self.orig_r else self.r;
    }
    pub fn origC(self: *align(1) const Tfp6TensorMeta) u32 {
        return if (self.orig_c != 0) self.orig_c else self.c;
    }
    pub fn hasSu(self: *align(1) const Tfp6TensorMeta) bool {
        return (self.flags & flag_has_su) != 0;
    }
    pub fn hasSv(self: *align(1) const Tfp6TensorMeta) bool {
        return (self.flags & flag_has_sv) != 0;
    }
    pub fn isMixed(self: *align(1) const Tfp6TensorMeta) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
    pub fn hasA8(self: *align(1) const Tfp6TensorMeta) bool {
        return (self.flags & flag_a8_hadamard) != 0;
    }
};

pub const RowblkMeta = struct { rates: []const u8, word_offs: []align(1) const u64 };
pub const MoeActMode = enum(u32) { swiglu_clamp = 0, swiglu_plain = 1, swiglu_softcap = 2, relu2 = 3 };

pub const ExpertMeta = extern struct {
    gate_word_off: u64,
    up_word_off: u64,
    down_word_off: u64,
    gate_sc_off: u32,
    up_sc_off: u32,
    down_sc_off: u32,
    gate_su_off: u32,
    gate_sv_off: u32,
    up_su_off: u32,
    up_sv_off: u32,
    down_su_off: u32,
    down_sv_off: u32,
    gate_rate_x2: u32,
    up_rate_x2: u32,
    down_rate_x2: u32,
    flags: u32,
    pad0: u32 = 0,

    pub fn hasGate(self: ExpertMeta) bool {
        return self.gate_rate_x2 != 0;
    }
};

comptime {
    std.debug.assert(@sizeOf(Tfp6Header) == 64);
    std.debug.assert(@sizeOf(Tfp6TensorMeta) == 128);
    std.debug.assert(@sizeOf(ExpertMeta) == 80);
    std.debug.assert(@alignOf(ExpertMeta) == 8);
}

pub const Error = error{ InvalidTfq6Shard, InvalidTfq6Rate, InvalidTfq6Geometry, Tfq6ChecksumMismatch, Tfq6Overflow };

pub fn validRateX2(rate_x2: u32) bool {
    return rate_x2 >= 1 and rate_x2 <= 12;
}
pub fn rateSpec(rate_x2: u32) Error!RateSpec {
    return if (validRateX2(rate_x2)) rate_specs[rate_x2] else error.InvalidTfq6Rate;
}
pub fn alignUp16k(x: u64) u64 {
    return (x + align_16k - 1) & ~@as(u64, align_16k - 1);
}
pub fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}
pub fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(nbr) + (@as(u64, nbr) + 1) * 8;
}
pub fn matScales(r: u32, c: u32) u64 {
    return @as(u64, r / 128) * @as(u64, c / 128);
}
pub fn f16IsFinite(h: u16) bool {
    return (h & 0x7C00) != 0x7C00;
}
fn checkRange(off: u64, len: u64, limit: u64) bool {
    return off <= limit and len <= limit - off;
}

pub fn tensorU32Words(r: u32, c: u32, rate_x2: u32) Error!u64 {
    if (r == 0 or c == 0 or (r % 128) != 0 or (c % 128) != 0) return error.InvalidTfq6Geometry;
    const rp = try rateSpec(rate_x2);
    const blks = std.math.mul(u64, r / 128, c / 128) catch return error.Tfq6Overflow;
    return std.math.mul(u64, blks, rp.block128Words()) catch return error.Tfq6Overflow;
}

pub const Tfp6Shard = struct {
    bytes: []const u8,
    header: Tfp6Header,
    metas: []align(1) const Tfp6TensorMeta,
    scales: []align(1) const u16,
    su_sv: []align(1) const u16,
    weights: []align(1) const u32,

    pub fn find(self: Tfp6Shard, name: []const u8) ?*align(1) const Tfp6TensorMeta {
        for (self.metas) |*m| if (std.mem.eql(u8, m.nameSlice(), name)) return m;
        return null;
    }
    pub fn tensorWords(self: Tfp6Shard, m: *align(1) const Tfp6TensorMeta) []align(1) const u32 {
        return self.weights[@intCast(m.word_off)..][0..@intCast(m.word_count)];
    }
    pub fn tensorScales(self: Tfp6Shard, m: *align(1) const Tfp6TensorMeta) []align(1) const u16 {
        return self.scales[m.sc_off..][0..@intCast(matScales(m.r, m.c))];
    }
    pub fn tensorSu(self: Tfp6Shard, m: *align(1) const Tfp6TensorMeta) ?[]align(1) const u16 {
        return if (m.hasSu()) self.su_sv[m.su_off..][0..m.c] else null;
    }
    pub fn tensorSv(self: Tfp6Shard, m: *align(1) const Tfp6TensorMeta) ?[]align(1) const u16 {
        return if (m.hasSv()) self.su_sv[m.sv_off..][0..m.r] else null;
    }
    pub fn rowblkMeta(self: Tfp6Shard, m: *align(1) const Tfp6TensorMeta) ?RowblkMeta {
        if (!m.isMixed()) return null;
        const nbr: usize = m.r / 128;
        const base: usize = @intCast(m.block_meta_off);
        const offs_off: usize = @intCast(alignUp8(m.r / 128));
        return .{
            .rates = self.bytes[base..][0..nbr],
            .word_offs = std.mem.bytesAsSlice(u64, self.bytes[base + offs_off ..][0 .. (nbr + 1) * 8]),
        };
    }
};

/// Validates a `TFQ` v6 shard against all normative container, finite-fp16, mixed-meta, and XXH64 checks.
pub fn validateTfp6Shard(bytes: []const u8) Error!Tfp6Shard {
    const shard = try validateTfp6Layout(bytes);
    for (shard.metas) |*m| try checkWords(m, std.mem.sliceAsBytes(shard.tensorWords(m)));
    return shard;
}

/// Refuses a tensor's stored words when their XXH64 is not the one its meta holds.
pub fn checkWords(m: *align(1) const Tfp6TensorMeta, words: []const u8) Error!void {
    if (std.hash.XxHash64.hash(0, words) != m.weight_xxh64) return error.Tfq6ChecksumMismatch;
}

/// As validateTfp6Shard without reading the weights: the caller owes every tensor's words a checkWords.
pub fn validateTfp6Layout(bytes: []const u8) Error!Tfp6Shard {
    if (bytes.len < @sizeOf(Tfp6Header) or (bytes.len % align_16k) != 0) return error.InvalidTfq6Shard;
    const h = std.mem.bytesToValue(Tfp6Header, bytes[0..@sizeOf(Tfp6Header)]);
    if (h.magic != magic_tfp6 or h.version != format_version or (h.flags & ~valid_hdr_flags) != 0) {
        return error.InvalidTfq6Shard;
    }
    if ((h.off_scales % align_16k) != 0 or (h.off_su_sv % align_16k) != 0 or (h.off_weights % align_16k) != 0) {
        return error.InvalidTfq6Shard;
    }
    const meta_bytes = std.math.mul(u64, h.num_tensors, @sizeOf(Tfp6TensorMeta)) catch return error.Tfq6Overflow;
    const sc_bytes = std.math.mul(u64, h.total_scale_halfs, 2) catch return error.Tfq6Overflow;
    const w_bytes = std.math.mul(u64, h.total_weight_words, 4) catch return error.Tfq6Overflow;
    if (h.off_meta < @sizeOf(Tfp6Header) or !checkRange(h.off_meta, meta_bytes, h.off_scales) or
        !checkRange(h.off_scales, sc_bytes, h.off_su_sv) or h.off_su_sv > h.off_weights or
        !checkRange(h.off_weights, w_bytes, bytes.len)) return error.InvalidTfq6Shard;

    const metas = std.mem.bytesAsSlice(Tfp6TensorMeta, bytes[@intCast(h.off_meta)..][0..@intCast(meta_bytes)]);
    const scales = std.mem.bytesAsSlice(u16, bytes[@intCast(h.off_scales)..][0..@intCast(sc_bytes)]);
    const susv_cap_halfs: u64 = (h.off_weights - h.off_su_sv) / 2;
    const su_sv = std.mem.bytesAsSlice(u16, bytes[@intCast(h.off_su_sv)..@intCast(h.off_weights)]);
    const weights = std.mem.bytesAsSlice(u32, bytes[@intCast(h.off_weights)..][0..@intCast(w_bytes)]);

    var max_susv_end: u64 = h.off_su_sv;
    for (metas, 0..) |*m, i| {
        const nul = std.mem.indexOfScalar(u8, &m.name, 0) orelse return error.InvalidTfq6Shard;
        if (nul == 0) return error.InvalidTfq6Shard;
        for (metas[0..i]) |*prev| if (std.mem.eql(u8, prev.nameSlice(), m.name[0..nul])) return error.InvalidTfq6Shard;
        if ((m.flags & ~valid_meta_flags) != 0 or !std.math.isFinite(m.snr_db)) return error.InvalidTfq6Shard;
        if (m.r == 0 or m.c == 0 or (m.r % 128) != 0 or (m.c % 128) != 0) return error.InvalidTfq6Geometry;
        if (m.orig_r != 0 and (m.orig_r > m.r or m.r - m.orig_r >= 128)) return error.InvalidTfq6Geometry;
        if (m.orig_c != 0 and (m.orig_c > m.c or m.c - m.orig_c >= 128)) return error.InvalidTfq6Geometry;
        // S_u and S_v start on four-half boundaries: the kernels read them four halves (8 bytes) at a time.
        if (m.hasSu()) {
            if (m.su_off == no_vec or m.su_off % 4 != 0 or !checkRange(m.su_off, m.c, susv_cap_halfs)) return error.InvalidTfq6Shard;
            for (su_sv[m.su_off..][0..m.c]) |hv| if (!f16IsFinite(hv)) return error.InvalidTfq6Shard;
            max_susv_end = @max(max_susv_end, h.off_su_sv + (@as(u64, m.su_off) + m.c) * 2);
        }
        if (m.hasSv()) {
            if (m.sv_off == no_vec or m.sv_off % 4 != 0 or !checkRange(m.sv_off, m.r, susv_cap_halfs)) return error.InvalidTfq6Shard;
            for (su_sv[m.sv_off..][0..m.r]) |hv| if (!f16IsFinite(hv)) return error.InvalidTfq6Shard;
            max_susv_end = @max(max_susv_end, h.off_su_sv + (@as(u64, m.sv_off) + m.r) * 2);
        }
    }

    for (metas) |*m| {
        const nbr: u32 = m.r / 128;
        const nbc: u64 = m.c / 128;
        const n_sc = matScales(m.r, m.c);
        if (!checkRange(m.sc_off, n_sc, h.total_scale_halfs) or !checkRange(m.word_off, m.word_count, h.total_weight_words)) {
            return error.InvalidTfq6Shard;
        }
        for (scales[m.sc_off..][0..@intCast(n_sc)]) |hv| if (!f16IsFinite(hv)) return error.InvalidTfq6Shard;
        if (!m.isMixed()) {
            if (!validRateX2(m.rate_x2) or m.block_meta_off != 0) return error.InvalidTfq6Shard;
            if (m.word_count != try tensorU32Words(m.r, m.c, m.rate_x2)) return error.InvalidTfq6Shard;
        } else {
            const bm_len = rowblkMetaBytes(nbr);
            if (m.rate_x2 != 0 or m.block_meta_off == 0 or (m.block_meta_off & 7) != 0 or
                m.block_meta_off < max_susv_end or !checkRange(m.block_meta_off, bm_len, h.off_weights))
            {
                return error.InvalidTfq6Shard;
            }
            const bm = bytes[@intCast(m.block_meta_off)..][0..@intCast(bm_len)];
            const offs_pos: usize = @intCast(alignUp8(nbr));
            for (bm[nbr..offs_pos]) |pb| if (pb != 0) return error.InvalidTfq6Shard;
            const offs = std.mem.bytesAsSlice(u64, bm[offs_pos..]);
            if (offs[0] != 0) return error.InvalidTfq6Shard;
            var cur: u64 = 0;
            for (0..nbr) |br| {
                const r2: u32 = bm[br];
                if (!validRateX2(r2)) return error.InvalidTfq6Rate;
                cur = std.math.add(u64, cur, nbc * 256 * r2) catch return error.Tfq6Overflow;
                if (offs[br + 1] != cur) return error.InvalidTfq6Shard;
            }
            if (cur != m.word_count) return error.InvalidTfq6Shard;
        }
    }
    return .{ .bytes = bytes, .header = h, .metas = metas, .scales = scales, .su_sv = su_sv, .weights = weights };
}

fn ror18_7(x: u32) u32 {
    return ((x >> 7) | (x << 11)) & tfq6_mask;
}

/// Pure-ALU zero-LUT IH-4 SWAR tile decoder producing exact signed `int8` weights in `[-125, +125]`.
pub fn decodeTileI8(words: []align(1) const u32, rate_x2: u32, out_i8: *[256]i8, out_states: ?*[64]u32) Error!void {
    const rp = try rateSpec(rate_x2);
    if (words.len < rp.w_tot) return error.InvalidTfq6Geometry;
    const k_sc: u5 = @intCast(rp.k_sc);
    const b0_base: u32 = 32 - tfq6_l + rp.k_sc;
    const win_sh: u6 = @intCast(64 - (tfq6_l + rp.k_sc));
    const b2: u32 = 2 * rp.b_mul;
    const bias_swar: u32 = rp.bias_byte *% 0x01010101;

    var states: [64]u32 = undefined;
    for (0..32) |l| {
        const b0: u32 = b0_base + (2 * rp.k_sc) * @as(u32, @intCast(l));
        const widx = b0 >> 5;
        const off: u6 = @intCast(b0 & 31);
        const t0w: u64 = if (widx == 0) tfq6_seed else words[widx - 1];
        const t1w: u64 = if (widx < rp.w_c) words[widx] else 0;
        const win: u32 = @truncate((((t0w << 32) | t1w) << off) >> win_sh);
        states[2 * l] = (win >> k_sc) & tfq6_mask;
        states[2 * l + 1] = win & tfq6_mask;
    }

    for (0..64) |t| {
        const x = states[t];
        if (out_states) |os| os[t] = x;
        const a = x *% m0[t & 3];
        const b = ror18_7(x) *% m1[t & 3];
        const s4 = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F) +% ((b >> 4) & 0x0F0F0F0F);
        var u = s4 *% rp.a_mul;
        switch (rp.f_bits) {
            0 => {},
            1 => u +%= ((words[rp.w_c + (t >> 3)] >> @as(u5, @intCast(t & 7))) & 0x01010101) *% b2,
            2 => u +%= ((words[rp.w_c + (t >> 2)] >> @as(u5, @intCast((t & 3) * 2))) & 0x03030303) *% b2,
            3 => {
                const wi = t >> 3;
                const sh: u5 = @intCast(t & 7);
                const p0 = (words[rp.w_c + wi] >> sh) & 0x01010101;
                const p1 = (words[rp.w_c + wi + 8] >> sh) & 0x01010101;
                const p2 = (words[rp.w_c + wi + 16] >> sh) & 0x01010101;
                u +%= (p0 | (p1 << 1) | (p2 << 2)) *% b2;
            },
            4 => u +%= ((words[rp.w_c + (t >> 1)] >> @as(u5, @intCast((t & 1) * 4))) & 0x0F0F0F0F) *% b2,
            else => return error.InvalidTfq6Rate,
        }
        const pk = (u +% bias_swar) ^ 0x80808080;
        for (0..4) |v| {
            const wv: i8 = @bitCast(@as(u8, @truncate(pk >> @as(u5, @intCast(8 * v)))));
            if (wv < -125 or wv > 125) return error.InvalidTfq6Shard;
            out_i8[t * 4 + v] = wv;
        }
    }
}

/// Orthonormal 1D Sylvester FWHT-128 in f64 (`H_128 / sqrt(128)`).
pub fn fwht128(x: *[128]f64) void {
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
    const inv = 1.0 / @sqrt(128.0);
    for (x) |*v| v.* *= inv;
}

pub fn rintF64(x: f64) f64 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    return if (@rem(f, 2.0) == 0.0) f else f + 1.0;
}

/// Normative f64 `A16` or `A8` (`use_a8=true`) matvec (`y = W @ x`) for one uniform TFQ matrix.
pub fn matvecRef(
    words: []align(1) const u32,
    scales_u16: []align(1) const u16,
    r: u32,
    c: u32,
    rate_x2: u32,
    su_u16: ?[]align(1) const u16,
    sv_u16: ?[]align(1) const u16,
    x: []const f32,
    use_a8: bool,
    y_out: []f64,
) Error!void {
    const rp = try rateSpec(rate_x2);
    if (words.len < try tensorU32Words(r, c, rate_x2) or scales_u16.len < matScales(r, c) or x.len < c or y_out.len < r) {
        return error.InvalidTfq6Geometry;
    }
    const nbr: usize = r / 128;
    const nbc: usize = c / 128;
    const unit: f64 = @floatCast(rp.unitF32());
    var tile: [256]i8 = undefined;
    var x_rot: [128]f64 = undefined;
    var x_i8: [128]i8 = undefined;
    var acc: [128]f64 = undefined;
    for (0..nbr) |br| {
        @memset(&acc, 0.0);
        for (0..nbc) |bc| {
            for (0..128) |lc| {
                const col = bc * 128 + lc;
                const suf: f64 = if (su_u16) |su| @floatCast(@as(f16, @bitCast(su[col]))) else 1.0;
                x_rot[lc] = @as(f64, x[col]) * suf;
            }
            fwht128(&x_rot);
            var x_sc: f64 = 1.0;
            if (use_a8) {
                var amax: f64 = 0.0;
                for (x_rot) |v| amax = @max(amax, @abs(v));
                if (amax > 0.0) {
                    x_sc = amax / 127.0;
                    const inv_sc = 1.0 / x_sc;
                    for (0..128) |j| x_i8[j] = @intFromFloat(std.math.clamp(rintF64(x_rot[j] * inv_sc), -127.0, 127.0));
                } else {
                    x_sc = 0.0;
                    @memset(&x_i8, 0);
                }
            }
            const idx = br * nbc + bc;
            const sc_tot: f64 = x_sc * (@as(f64, @floatCast(@as(f16, @bitCast(scales_u16[idx])))) * unit);
            const b_off = idx * rp.block128Words();
            for (0..8) |tc8| {
                for (0..8) |tr8| {
                    try decodeTileI8(words[b_off + (8 * tc8 + tr8) * rp.w_tot ..][0..rp.w_tot], rate_x2, &tile, null);
                    for (0..16) |lr| {
                        if (use_a8) {
                            var dot: i32 = 0;
                            for (0..16) |lc| dot += @as(i32, tile[lr * 16 + lc]) * @as(i32, x_i8[tc8 * 16 + lc]);
                            acc[tr8 * 16 + lr] += @as(f64, @floatFromInt(dot)) * sc_tot;
                        } else {
                            var sum: f64 = 0.0;
                            for (0..16) |lc| sum += @as(f64, @floatFromInt(tile[lr * 16 + lc])) * x_rot[tc8 * 16 + lc];
                            acc[tr8 * 16 + lr] += sum * sc_tot;
                        }
                    }
                }
            }
        }
        fwht128(&acc);
        for (0..128) |lr| {
            const row = br * 128 + lr;
            const svf: f64 = if (sv_u16) |sv| @floatCast(@as(f16, @bitCast(sv[row]))) else 1.0;
            y_out[row] = acc[lr] * svf;
        }
    }
}

test "TFQ format: all 10 normative tile vectors match FORMAT_V6.md" {
    const Vec = struct { r2: u32, max_abs: i32, i8_xxh: u64, f32_xxh: u64, sum: i64, l2: i64, s0: u32, s63: u32, words: []const u32 };
    const vecs = [_]Vec{
        .{ .r2 = 3, .max_abs = 24, .i8_xxh = 0xd0e43863801faa1a, .f32_xxh = 0x2c1a95457ccb9352, .sum = 193, .l2 = 18097, .s0 = 169654, .s63 = 134123, .words = &.{ 0xdbfa27b5, 0xddfee48f, 0x3cfa8610, 0x9ccbaca2, 0xf6a1b10a, 0xf1115a90, 0xf774d7f6, 0xae7aff1b, 0xe43303c2, 0xb4afdf01, 0x68a0e9ae, 0x0a1e0beb } },
        .{ .r2 = 4, .max_abs = 27, .i8_xxh = 0x632d0560c2e052fd, .f32_xxh = 0x9f5150fa8bc7c47d, .sum = -184, .l2 = 22046, .s0 = 154276, .s63 = 91681, .words = &.{ 0xa445b598, 0x7fd76471, 0x83c7d229, 0x319e27c3, 0xbd5820d4, 0xbaf7c0b3, 0x9ed2c2d1, 0x08b49a2c, 0xd1c15ff4, 0xa236244e, 0x775d9bba, 0x09b03c39, 0x10253fe3, 0xfb4a6017, 0x859bdcb7, 0xfe416621 } },
        .{ .r2 = 5, .max_abs = 31, .i8_xxh = 0xf0ef198420730ece, .f32_xxh = 0x5df70337a0ed911c, .sum = 456, .l2 = 27344, .s0 = 169601, .s63 = 76335, .words = &.{ 0x074e9496, 0x30123e25, 0x4d76b1e6, 0x798b3772, 0x3877a9b0, 0x9cd90ab0, 0xefeb31ab, 0x161feeb3, 0x3f5fa116, 0x422bd41d, 0x549362eb, 0x44592a2f, 0xd45b5780, 0x7f5cbbf4, 0x3cba8668, 0x24c58815, 0x1dcda988, 0x388f7f0f, 0xfa427cff, 0xd8f1ce6e } },
        .{ .r2 = 6, .max_abs = 28, .i8_xxh = 0x619b50de978e9d4f, .f32_xxh = 0xd490ecb920eb62b7, .sum = 198, .l2 = 26922, .s0 = 154292, .s63 = 175723, .words = &.{ 0xb4471ee9, 0x1e221489, 0x6beba640, 0x2ef8611b, 0xa6d06ccd, 0x9120f0f2, 0xaabca900, 0x68f99f48, 0xa4d6d4b6, 0xc5a75ba7, 0xd43004b4, 0x6f7a945b, 0xfabd95f3, 0xae279a1c, 0x6dcfffc7, 0xcc4aae6b, 0xf06fae1d, 0xe2b644ba, 0x319a0392, 0xae89d05e, 0x2ceb7fb4, 0xe852fa26, 0xc1170d66, 0x47df48a3 } },
        .{ .r2 = 7, .max_abs = 32, .i8_xxh = 0x76e00733b9d5b629, .f32_xxh = 0x20514d0bfb8c629a, .sum = -245, .l2 = 36037, .s0 = 169620, .s63 = 206002, .words = &.{ 0x53f1fa36, 0xd6228bc0, 0xef0d2938, 0x509a2d78, 0x1984caf0, 0xcf897755, 0x2f5328fe, 0x8f157028, 0x9ed0ce83, 0x41f9d273, 0xb8d0b091, 0x0eeb24b2, 0x18d274c6, 0x07e29357, 0xd87ed945, 0xc5dfd366, 0x0a8adb6c, 0x4093c896, 0x4c04e191, 0x19190418, 0xe4f60995, 0x98d00fbb, 0x47f0b52f, 0xe9dc3852, 0x4b24eb53, 0xa4d3e556, 0x5b07b8e8, 0xb4406f89 } },
        .{ .r2 = 8, .max_abs = 57, .i8_xxh = 0xf293aee177a99b73, .f32_xxh = 0xa3db5ebca10dc6ed, .sum = 290, .l2 = 129888, .s0 = 154231, .s63 = 34265, .words = &.{ 0x7782a325, 0xc022a3ef, 0xa0449390, 0x8bc35607, 0x7cfafa40, 0xf9bebf45, 0x4c87b8c1, 0x00d76532, 0x0c8ef153, 0xc392382d, 0xca01eafa, 0xa77cdfbc, 0x690901e0, 0x79d2f118, 0xe0d0b3b0, 0xcbb885d9, 0x6cb7370a, 0x7df14c37, 0x011050b1, 0x1c8b09c6, 0xd3b0f0df, 0x9555dfb7, 0xc09a9a7d, 0x0ce0b910, 0xdea2e8b7, 0x843cef14, 0x002e7e49, 0x62fafd4a, 0x1cb647d8, 0xa10d9037, 0xb3216695, 0xf98de9ea } },
        .{ .r2 = 9, .max_abs = 91, .i8_xxh = 0xe572febc9769556f, .f32_xxh = 0x7c48c7f0433c7584, .sum = 418, .l2 = 336630, .s0 = 169619, .s63 = 200808, .words = &.{ 0x4f666a14, 0x1cbf1059, 0x9485c71a, 0x9c2bba72, 0x0699b9d0, 0x4df06e07, 0x840ffa56, 0xa382bfec, 0xf27fca7c, 0x106a447f, 0x718cea84, 0x499f1068, 0x4c983c93, 0xcf8dfc1e, 0x880866b1, 0x4b9d385b, 0x6d8dba76, 0x476bfd6e, 0x36b5030c, 0x7c4037d3, 0x97838ad1, 0x08b84efb, 0xbdb28795, 0x4c616ade, 0x6ae701da, 0xf8b21237, 0x256991d1, 0xf97facb5, 0x1523d50a, 0x2b1ac477, 0xc8c6bf73, 0x2fefe9de, 0x09f89a0d, 0x04240b10, 0xb2072374, 0x15c53c48 } },
        .{ .r2 = 10, .max_abs = 98, .i8_xxh = 0x7dcda53dc34f9998, .f32_xxh = 0x92697e32f9f652b1, .sum = -216, .l2 = 297804, .s0 = 154355, .s63 = 173060, .words = &.{ 0xf3d362fa, 0x5c391937, 0xf647e489, 0xd19c9c66, 0x29d781ec, 0xdb39f605, 0xb28f4e10, 0x7875ec04, 0x44d9e596, 0x41269e47, 0xcf0dcf4f, 0x09b2b668, 0xa9da53d2, 0x4e769d09, 0x0ff403c1, 0xe14aa404, 0x4ca088de, 0xb1f65195, 0x232410ec, 0x6fcdb06b, 0xb28a564a, 0xcbb8e8f6, 0x118c76a6, 0x9d5cafc4, 0xd3ea7f21, 0x120b1fad, 0xbc994a43, 0x8f935c5c, 0x03e41626, 0xf70e80d8, 0x09c547d8, 0x42240435, 0xc1e15f74, 0x3b34dd2e, 0xd5fdd4de, 0x11e598a1, 0x1495cdce, 0x133b3a6b, 0xf72624c1, 0x36fd6b68 } },
        .{ .r2 = 11, .max_abs = 82, .i8_xxh = 0xf9d089906c549e06, .f32_xxh = 0x3ee4c34913140a6f, .sum = -18, .l2 = 248248, .s0 = 169600, .s63 = 18735, .words = &.{ 0x033a9234, 0x79e8d21a, 0xc9549156, 0xaf4107a7, 0x610de283, 0x46519fa7, 0xa67a4233, 0x5cce1404, 0xdc94e0f6, 0x53e4d2bf, 0xf3e8e726, 0xce74492f, 0xc7358bd0, 0xc70d2402, 0x7356d02c, 0x63891854, 0xff6c14bf, 0x26abf88b, 0xb3d56a1e, 0x520f4473, 0x76dc7438, 0x75b00f25, 0x4eb3b2aa, 0x8a3939eb, 0x8bd9526f, 0x2d221013, 0x0152abc7, 0xe78633a1, 0x837b2b08, 0x1e7be240, 0x94d0b36b, 0x519d83fe, 0x115b60bc, 0xcbfdfa18, 0xcb56197f, 0x6b5849d7, 0x88656aa9, 0xc6304295, 0xb5faa0e0, 0xec2cbb82, 0x58843d98, 0x5a676447, 0xb9e9b4f7, 0x49f3897c } },
        .{ .r2 = 12, .max_abs = 106, .i8_xxh = 0x570ce70ee3303ac1, .f32_xxh = 0x178debab5176a94d, .sum = 303, .l2 = 281189, .s0 = 154230, .s63 = 96014, .words = &.{ 0x764cf0ff, 0x1669d4ee, 0x2a759be9, 0x26bf20e2, 0x61280e12, 0xf0520417, 0x3bfdaf1b, 0x14fe0de2, 0xe250b837, 0x2e21cf9c, 0xdb0400c4, 0x07a7e4b7, 0x6a7d501b, 0x0b08aa0c, 0x014c276f, 0x3fe5770e, 0x0687004f, 0xd7b11da2, 0x813de913, 0xff0dcea9, 0x7fc1e42a, 0xa4dabf49, 0x7f1540c9, 0x23dcd0c1, 0x9c3bc16d, 0xe606de1b, 0x927568ef, 0x592008c6, 0x937cb9eb, 0xfc6ea3fb, 0x7d900dec, 0x4bd64337, 0x8b5856b9, 0x60ba2d74, 0x3803245b, 0xf3396378, 0xf478b758, 0xb237da3e, 0x522e5980, 0xe7aa4eb9, 0x3f37180d, 0xe0c418d6, 0x78660ed7, 0x989825fe, 0x092e5a08, 0x32d3aaf5, 0xf51c10fe, 0x40043f91 } },
    };
    for (vecs) |v| {
        var tile_i8: [256]i8 = undefined;
        var states: [64]u32 = undefined;
        try decodeTileI8(v.words, v.r2, &tile_i8, &states);
        var max_abs: i32 = 0;
        var sum: i64 = 0;
        var l2: i64 = 0;
        var tile_f32: [256]f32 = undefined;
        const unit = (try rateSpec(v.r2)).unitF32();
        for (0..256) |i| {
            const iv: i32 = tile_i8[i];
            max_abs = @max(max_abs, if (iv < 0) -iv else iv);
            sum += iv;
            l2 += @as(i64, iv) * @as(i64, iv);
            tile_f32[i] = @as(f32, @floatFromInt(iv)) * unit;
        }
        try std.testing.expectEqual(v.s0, states[0]);
        try std.testing.expectEqual(v.s63, states[63]);
        try std.testing.expectEqual(v.max_abs, max_abs);
        try std.testing.expectEqual(v.sum, sum);
        try std.testing.expectEqual(v.l2, l2);
        try std.testing.expectEqual(v.i8_xxh, std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&tile_i8)));
        try std.testing.expectEqual(v.f32_xxh, std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&tile_f32)));
    }
}

test "TFQ format: shard validation, corruption refusal, and A16/A8 matvec agreement" {
    const gpa = std.testing.allocator;
    const wc: usize = @intCast(try tensorU32Words(128, 128, 9));
    const off_scales: u64 = align_16k;
    const off_su_sv: u64 = 2 * align_16k;
    const off_weights: u64 = 3 * align_16k;
    const buf = try gpa.alloc(u8, @intCast(alignUp16k(off_weights + wc * 4)));
    defer gpa.free(buf);
    @memset(buf, 0);

    var prng = std.Random.DefaultPrng.init(0x7F666001);
    const rng = prng.random();
    for (std.mem.bytesAsSlice(u32, buf[@intCast(off_weights)..][0 .. wc * 4])) |*w| w.* = rng.int(u32);
    const sc = std.mem.bytesAsSlice(u16, buf[@intCast(off_scales)..][0..2]);
    sc[0] = @bitCast(@as(f16, 0.125));
    for (std.mem.bytesAsSlice(u16, buf[@intCast(off_su_sv)..][0 .. 256 * 2])) |*v| v.* = @bitCast(@as(f16, @floatCast(0.8 + rng.float(f32) * 0.4)));

    var meta = std.mem.zeroes(Tfp6TensorMeta);
    @memcpy(meta.name[0..6], "proj.0");
    meta.r = 128;
    meta.c = 128;
    meta.rate_x2 = 9;
    meta.flags = flag_has_su | flag_has_sv | flag_a8_hadamard;
    meta.su_off = 0;
    meta.sv_off = 128;
    meta.snr_db = 24.5;
    meta.word_count = wc;
    meta.weight_xxh64 = std.hash.XxHash64.hash(0, buf[@intCast(off_weights)..][0 .. wc * 4]);
    const hdr: Tfp6Header = .{ .magic = magic_tfp6, .version = format_version, .num_tensors = 1, .flags = flag_a8_hadamard, .off_meta = 64, .off_scales = off_scales, .off_su_sv = off_su_sv, .off_weights = off_weights, .total_scale_halfs = 1, .total_weight_words = wc };
    @memcpy(buf[0..64], std.mem.asBytes(&hdr));
    @memcpy(buf[64..192], std.mem.asBytes(&meta));

    const parsed = try validateTfp6Shard(buf);
    const m = parsed.find("proj.0").?;
    var x: [128]f32 = undefined;
    for (&x) |*xv| xv.* = rng.float(f32) * 2.0 - 1.0;
    var y16: [128]f64 = undefined;
    var y8: [128]f64 = undefined;
    try matvecRef(parsed.tensorWords(m), parsed.tensorScales(m), 128, 128, 9, parsed.tensorSu(m), parsed.tensorSv(m), &x, false, &y16);
    try matvecRef(parsed.tensorWords(m), parsed.tensorScales(m), 128, 128, 9, parsed.tensorSu(m), parsed.tensorSv(m), &x, true, &y8);
    var dot: f64 = 0.0;
    var n16: f64 = 0.0;
    var n8: f64 = 0.0;
    for (0..128) |i| {
        dot += y16[i] * y8[i];
        n16 += y16[i] * y16[i];
        n8 += y8[i] * y8[i];
    }
    try std.testing.expect(dot / @sqrt(n16 * n8) > 0.9999);
    buf[@intCast(off_weights)] ^= 1;
    try std.testing.expectError(error.Tfq6ChecksumMismatch, validateTfp6Shard(buf));
    const unread = try validateTfp6Layout(buf); // the layout alone: the words' check is the caller's
    try std.testing.expectError(error.Tfq6ChecksumMismatch, checkWords(&unread.metas[0], std.mem.sliceAsBytes(unread.tensorWords(&unread.metas[0]))));
    buf[@intCast(off_weights)] ^= 1;
    sc[0] = 0x7E00;
    try std.testing.expectError(error.InvalidTfq6Shard, validateTfp6Shard(buf));
    sc[0] = @bitCast(@as(f16, 0.125));
    _ = try validateTfp6Shard(buf);
    // in range and finite, but not on a four-half boundary
    for ([_]u32{ 2, 130 }, [_]bool{ true, false }) |off, su| {
        var bad = meta;
        if (su) bad.su_off = off else bad.sv_off = off;
        @memcpy(buf[64..192], std.mem.asBytes(&bad));
        try std.testing.expectError(error.InvalidTfq6Shard, validateTfp6Shard(buf));
    }
}
