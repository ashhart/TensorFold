const std = @import("std");
const kv = @import("root.zig");
const exp_pack = kv.exp_pack;
const t = std.testing;

const ScalarBitWriter = struct {
    dst: []u8,
    at: usize = 0,
    acc: u32 = 0,
    bits: u6 = 0,

    fn putByte(self: *ScalarBitWriter, byte: u8) bool {
        if (self.at == self.dst.len) return false;
        self.dst[self.at] = byte;
        self.at += 1;
        return true;
    }

    fn writeBits(self: *ScalarBitWriter, val: u16, nbits: u5) bool {
        if (nbits == 0) return true;
        const mask: u32 = (@as(u32, 1) << nbits) - 1;
        self.acc = (self.acc << nbits) | (@as(u32, val) & mask);
        self.bits += nbits;
        while (self.bits >= 8) {
            self.bits -= 8;
            const shift: u5 = @intCast(self.bits);
            if (!self.putByte(@truncate(self.acc >> shift))) return false;
            self.acc &= (@as(u32, 1) << shift) - 1;
        }
        return true;
    }

    fn flushZeroPad(self: *ScalarBitWriter) bool {
        if (self.bits == 0) return true;
        const shift: u3 = @intCast(8 - self.bits);
        const byte: u8 = @truncate(self.acc << shift);
        self.bits = 0;
        self.acc = 0;
        return self.putByte(byte);
    }
};

// Independent bit-by-bit reference encoder matching the published exp_plane_pack wire format.
fn referenceEncode(raw: []const u8, dtype: kv.KvDtype, p: *const exp_pack.Plan, out: []u8) bool {
    const count = raw.len / 2;
    const n: usize = p.num_syms;
    var w: ScalarBitWriter = .{ .dst = out };
    if (!w.putByte(p.flags) or !w.putByte(@intCast(n - 1))) return false;
    if (n == 1) {
        if (!w.putByte(p.syms[0])) return false;
    } else {
        for (0..n) |i| if (!w.putByte(p.syms[i])) return false;
        const nibbles = (n + 1) / 2;
        for (0..nibbles) |b| {
            const lo: u8 = p.lens[2 * b];
            const hi: u8 = if (2 * b + 1 < n) p.lens[2 * b + 1] else 0;
            if (!w.putByte(lo | (hi << 4))) return false;
        }
        for (0..count) |i| {
            const word = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
            const exp: u8 = if (dtype == .bf16) @truncate(word >> 7) else @truncate((word >> 10) & 0x1f);
            if (!w.writeBits(p.sym_code[exp], p.sym_len[exp])) return false;
        }
        if (!w.flushZeroPad()) return false;
    }
    const sign_bits: u5 = if (p.sign_mode == .mixed) 1 else 0;
    const sm_bits: u5 = sign_bits + @as(u5, p.stored_mant_bits);
    if (sm_bits > 0) {
        const mant_mask: u16 = if (dtype == .bf16) 0x007f else 0x03ff;
        for (0..count) |i| {
            const word = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
            const sign: u1 = @truncate(word >> 15);
            const shifted: u16 = (word & mant_mask) >> p.mant_shift;
            const sm: u16 = if (p.sign_mode == .mixed) (@as(u16, sign) << p.stored_mant_bits) | shifted else shifted;
            if (sm_bits == 8) {
                if (!w.putByte(@truncate(sm))) return false;
            } else {
                if (!w.writeBits(sm, sm_bits)) return false;
            }
        }
        if (sm_bits != 8 and !w.flushZeroPad()) return false;
    }
    return w.at == p.payload_len;
}

fn fillPattern(raw: []u8, dtype: kv.KvDtype, mode: exp_pack.SignMode, mant_shift: u4, kind: u8, seed: u64) void {
    var s = seed;
    const count = raw.len / 2;
    const mant_mask: u16 = if (dtype == .bf16) 0x007f else 0x03ff;
    const shifted_mask: u16 = mant_mask & ~((@as(u16, 1) << mant_shift) - 1);
    for (0..count) |i| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const sign: u16 = switch (mode) {
            .mixed => @truncate(s & 1),
            .all_pos => 0,
            .all_neg => 1,
        };
        const exp: u16 = switch (kind) {
            // 2 symbols (max_len = 1): exercises 3-symbol LUT packing on every lookup.
            0 => if ((s & 3) == 0) 0x10 else 0x11,
            // Skewed 12-bit lengths: mixes 1-, 2-, and 3-symbol entries in the 12-bit LUT.
            1 => blk: {
                const r = s & 4095;
                if (r < 2048) break :blk 0x0f;
                if (r < 3072) break :blk 0x10;
                if (r < 3584) break :blk 0x0e;
                if (r < 3840) break :blk 0x11;
                if (r < 3968) break :blk 0x0d;
                if (r < 4032) break :blk 0x12;
                if (r < 4064) break :blk 0x0c;
                if (r < 4080) break :blk 0x13;
                if (r < 4088) break :blk 0x0b;
                if (r < 4092) break :blk 0x14;
                if (r < 4094) break :blk 0x0a;
                break :blk if (dtype == .bf16) @as(u16, @truncate(0x20 + (i % 16))) else @as(u16, @truncate(i & 0x1f));
            },
            // Uniform full alphabet: forces 8-bit BF16 codes where no pair fits in 12 bits.
            else => if (dtype == .bf16) @as(u16, @truncate(i & 0xff)) else @as(u16, @truncate(i & 0x1f)),
        };
        const mant: u16 = @as(u16, @truncate(s >> 16)) & shifted_mask;
        const word: u16 = if (dtype == .bf16)
            (sign << 15) | ((exp & 0xff) << 7) | mant
        else
            (sign << 15) | ((exp & 0x1f) << 10) | mant;
        std.mem.writeInt(u16, raw[2 * i ..][0..2], word, .little);
    }
}

fn checkAgainstOracle(raw: []const u8, dtype: kv.KvDtype, out_buf: []u8, ref_buf: []u8, dec_buf: []u8) !void {
    const p = exp_pack.plan(raw, dtype);
    @memset(out_buf, 0xa5);
    @memset(ref_buf, 0x5a);
    try t.expect(referenceEncode(raw, dtype, &p, ref_buf[0..p.payload_len]));
    // Pass oversized output slice to prove fast block writes never touch sentinel bytes past payload_len.
    try t.expect(exp_pack.encode(raw, dtype, &p, .{ .output = out_buf }));
    try t.expectEqualSlices(u8, ref_buf[0..p.payload_len], out_buf[0..p.payload_len]);
    try t.expect(std.mem.allEqual(u8, out_buf[p.payload_len..], 0xa5));
    try t.expect(!exp_pack.encode(raw, dtype, &p, .{ .output = out_buf[0 .. p.payload_len - 1] }));

    try t.expect(exp_pack.encode(raw, dtype, &p, .{ .expected = out_buf[0..p.payload_len] }));
    const probe_offsets = [_]usize{ 0, 1, p.payload_len / 4, p.payload_len / 2, p.payload_len - 1 };
    for (probe_offsets) |off| {
        if (off >= p.payload_len) continue;
        out_buf[off] ^= 0x01;
        try t.expect(!exp_pack.encode(raw, dtype, &p, .{ .expected = out_buf[0..p.payload_len] }));
        out_buf[off] ^= 0x01;
    }

    @memset(dec_buf, 0xcc);
    try exp_pack.decode(out_buf[0..p.payload_len], dtype, dec_buf[0..raw.len]);
    try t.expectEqualSlices(u8, raw, dec_buf[0..raw.len]);
    try t.expect(std.mem.allEqual(u8, dec_buf[raw.len..], 0xcc));
}

test "exp_pack fast paths match scalar bit oracle across sizes, sign modes, shifts, and LUT regimes" {
    const alloc = t.allocator;
    const raw_all = try alloc.alloc(u8, kv.max_page_bytes);
    defer alloc.free(raw_all);
    const out_all = try alloc.alloc(u8, kv.max_page_bytes + 64);
    defer alloc.free(out_all);
    const ref_all = try alloc.alloc(u8, kv.max_page_bytes + 64);
    defer alloc.free(ref_all);
    const dec_all = try alloc.alloc(u8, kv.max_page_bytes + 16);
    defer alloc.free(dec_all);

    const counts = [_]usize{ 1, 2, 3, 4, 5, 15, 16, 17, 33, 65, 4095, 4096, 4097, 4108, 4109, 4110, 32768 };
    const modes = [_]exp_pack.SignMode{ .mixed, .all_pos, .all_neg };
    for (counts, 0..) |count, ci| {
        const len = count * 2;
        const mode = modes[ci % modes.len];
        const kind: u8 = @intCast(ci % 3);
        const bf_shift: u4 = @intCast(ci % 8);
        fillPattern(raw_all[0..len], .bf16, mode, bf_shift, kind, 0x1100 + ci * 31);
        try checkAgainstOracle(raw_all[0..len], .bf16, out_all[0 .. len + 64], ref_all[0 .. len + 64], dec_all[0 .. len + 16]);

        const fp_shift: u4 = @intCast((ci * 3) % 11);
        fillPattern(raw_all[0..len], .fp16, mode, fp_shift, kind, 0x2200 + ci * 37);
        try checkAgainstOracle(raw_all[0..len], .fp16, out_all[0 .. len + 64], ref_all[0 .. len + 64], dec_all[0 .. len + 16]);
    }

    // Exercise every sm_bits width on the 3-symbol LUT path (count = 4109).
    const big_len = 4109 * 2;
    for ([_]u4{ 0, 1, 2, 3, 4, 5, 6, 7 }) |shift| {
        for (modes) |mode| {
            fillPattern(raw_all[0..big_len], .bf16, mode, shift, 1, 0x3300 + @as(u64, shift) * 19 + @backingInt(mode));
            try checkAgainstOracle(raw_all[0..big_len], .bf16, out_all[0 .. big_len + 64], ref_all[0 .. big_len + 64], dec_all[0 .. big_len + 16]);
        }
    }
    for ([_]u4{ 0, 2, 3, 5, 10 }) |shift| {
        for (modes) |mode| {
            fillPattern(raw_all[0..big_len], .fp16, mode, shift, 1, 0x4400 + @as(u64, shift) * 23 + @backingInt(mode));
            try checkAgainstOracle(raw_all[0..big_len], .fp16, out_all[0 .. big_len + 64], ref_all[0 .. big_len + 64], dec_all[0 .. big_len + 16]);
        }
    }
}

test "exp_pack large-page 3-symbol LUT rejects truncation, trailing bytes, and non-zero pad bits" {
    const alloc = t.allocator;
    const count: usize = 4109;
    const raw = try alloc.alloc(u8, count * 2);
    defer alloc.free(raw);
    const out = try alloc.alloc(u8, count * 2 + 64);
    defer alloc.free(out);
    const dec = try alloc.alloc(u8, count * 2);
    defer alloc.free(dec);

    // 4109 all-positive BF16 words with shift=2 (sm_bits=5) leave non-zero pad positions in both bitstreams.
    fillPattern(raw, .bf16, .all_pos, 2, 1, 0x5555);
    const p = exp_pack.plan(raw, .bf16);
    try t.expect(exp_pack.encode(raw, .bf16, &p, .{ .output = out[0..p.payload_len] }));

    for ([_]usize{ 1, 2, 7, 8, 16 }) |cut| {
        try t.expectError(error.TruncatedPayload, exp_pack.decode(out[0 .. p.payload_len - cut], .bf16, dec));
    }
    out[p.payload_len] = 0;
    try t.expectError(error.TrailingPayload, exp_pack.decode(out[0 .. p.payload_len + 1], .bf16, dec));

    // 4109 * 5 = 20545 bits -> 2568 bytes + 1 bit, so the final 7 bits of the payload are mandatory zero pad.
    out[p.payload_len - 1] ^= 0x01;
    try t.expectError(error.NonCanonicalPayload, exp_pack.decode(out[0..p.payload_len], .bf16, dec));
    out[p.payload_len - 1] ^= 0x01;
    try exp_pack.decode(out[0..p.payload_len], .bf16, dec);
    try t.expectEqualSlices(u8, raw, dec);
}
