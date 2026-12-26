//! Parity, edge-case, multi-table, and error-equivalence tests for `dfloat11_fast.zig`.

const std = @import("std");
const testing = std.testing;
const dfloat11 = @import("dfloat11.zig");
const fast = @import("dfloat11_fast.zig");
const fixtures = @import("dfloat11_fixtures.zig");

const pointer: u8 = 240;

fn oraclePosition(p: []const u8, b: usize) u32 {
    return std.mem.readInt(u32, p[4 * b ..][0..4], .little);
}

fn oracleGap(gaps: []const u8, j: u64) u64 {
    const q: usize = @intCast(5 * j / 8);
    const pair = @as(u16, if (q < gaps.len) gaps[q] else 0) << 8 | @as(u16, if (q + 1 < gaps.len) gaps[q + 1] else 0);
    return (pair >> @intCast(11 - 5 * j % 8)) & 31;
}

fn oracleByteAt(s: []const u8, bit: u64) u8 {
    const q = bit / 8;
    const hi: u16 = if (q < s.len) s[@intCast(q)] else 0;
    const lo: u16 = if (q + 1 < s.len) s[@intCast(q + 1)] else 0;
    return @truncate((hi << 8 | lo) >> @intCast(8 - bit % 8));
}

/// Independent scalar byte-by-byte reference decoder matching the specification line for line.
fn oracleDecode(g: dfloat11.Group, out: []u8) dfloat11.Error!void {
    if (out.len != 2 * g.sign_mantissa.len) return error.OutputSize;
    try dfloat11.check(g);
    const k = g.luts.len / 256 - 1;
    const lengths = g.luts[256 * k ..][0..256];
    const s = g.encoded_exponent;
    const s_bits = 8 * @as(u64, s.len);
    const n = g.sign_mantissa.len;
    const blocks = g.output_positions.len / 4 - 1;
    for (0..blocks) |b| {
        const last = b + 1 == blocks;
        const first = b * @as(u64, g.threads_per_block);
        const end = (first + g.threads_per_block) * 64;
        const stop: usize = oraclePosition(g.output_positions, b + 1);
        var i: usize = oraclePosition(g.output_positions, b);
        if (b == 0 and oracleGap(g.gaps, 0) != 0) return error.GapMismatch;
        var pos = first * 64 + oracleGap(g.gaps, first);
        var thread = first;
        while (pos < end) {
            if (i == stop) {
                if (last) break;
                return error.BlockCount;
            }
            const at = pos / 64;
            if (at != thread) {
                if (pos - at * 64 != oracleGap(g.gaps, at)) return error.GapMismatch;
                thread = at;
            }
            var e = g.luts[oracleByteAt(s, pos)];
            var d: u64 = 1;
            while (e >= pointer) : (d += 1) e = g.luts[256 * (256 - @as(usize, e)) + oracleByteAt(s, pos + 8 * d)];
            const len: u64 = lengths[e];
            if (len == 0) return error.CodeLength;
            if ((len + 7) / 8 != d) return error.CodeDepth;
            const sm = g.sign_mantissa[i];
            const v = @as(u16, sm & 0x80) << 8 | @as(u16, e) << 7 | (sm & 0x7f);
            std.mem.writeInt(u16, out[2 * i ..][0..2], v, .little);
            pos += len;
            i += 1;
            if (i == n and (pos > s_bits or pos + 8 <= s_bits)) return error.StreamEnd;
        }
        if (i != stop) return error.BlockCount;
        if (!last and pos != end + oracleGap(g.gaps, first + g.threads_per_block)) return error.GapMismatch;
    }
}

const Code = struct { sym: u8, bits: u32, len: u6 };

const OwnedGroup = struct {
    gpa: std.mem.Allocator,
    luts: []u8,
    encoded_exponent: []u8,
    sign_mantissa: []u8,
    output_positions: []u8,
    gaps: []u8,
    want: []u8,
    threads_per_block: u32,

    fn deinit(self: *OwnedGroup) void {
        self.gpa.free(self.luts);
        self.gpa.free(self.encoded_exponent);
        self.gpa.free(self.sign_mantissa);
        self.gpa.free(self.output_positions);
        self.gpa.free(self.gaps);
        self.gpa.free(self.want);
    }

    fn group(self: *const OwnedGroup) dfloat11.Group {
        return .{
            .luts = self.luts,
            .encoded_exponent = self.encoded_exponent,
            .sign_mantissa = self.sign_mantissa,
            .output_positions = self.output_positions,
            .gaps = self.gaps,
            .threads_per_block = self.threads_per_block,
        };
    }
};

fn buildLutsFromCodes(gpa: std.mem.Allocator, codes: []const Code) ![]u8 {
    var tables: std.ArrayList([256]u8) = .empty;
    defer tables.deinit(gpa);
    try tables.append(gpa, @splat(0));
    var lengths: [256]u8 = @splat(0);
    for (codes) |c| {
        std.debug.assert(c.sym < pointer and c.len >= 1 and c.len <= 32);
        lengths[c.sym] = @intCast(c.len);
        const depth = (c.len + 7) / 8;
        var tbl: usize = 0;
        for (0..depth - 1) |lvl| {
            const shift: u5 = @intCast(c.len - 8 * (lvl + 1));
            const byte: usize = (c.bits >> shift) & 0xff;
            if (tables.items[tbl][byte] == 0) {
                const child = tables.items.len;
                std.debug.assert(child <= 16);
                try tables.append(gpa, @splat(0));
                tables.items[tbl][byte] = @intCast(256 - child);
            }
            tbl = 256 - @as(usize, tables.items[tbl][byte]);
        }
        const rem_bits: u6 = c.len - @as(u6, @intCast((depth - 1) * 8));
        const prefix: usize = (c.bits & ((@as(u32, 1) << @intCast(rem_bits)) - 1)) << @intCast(8 - rem_bits);
        const span: usize = @as(usize, 1) << @intCast(8 - rem_bits);
        @memset(tables.items[tbl][prefix .. prefix + span], c.sym);
    }
    const out = try gpa.alloc(u8, (tables.items.len + 1) * 256);
    for (tables.items, 0..) |tbl, idx| @memcpy(out[256 * idx ..][0..256], &tbl);
    @memcpy(out[256 * tables.items.len ..][0..256], &lengths);
    return out;
}

fn encodeGroup(
    gpa: std.mem.Allocator,
    codes: []const Code,
    exps: []const u8,
    sm: []const u8,
    threads_per_block: u32,
) !OwnedGroup {
    var code_map: [256]Code = @splat(.{ .sym = 0, .bits = 0, .len = 0 });
    for (codes) |c| code_map[c.sym] = c;
    const luts = try buildLutsFromCodes(gpa, codes);
    errdefer gpa.free(luts);

    var total_bits: u64 = 0;
    for (exps) |e| total_bits += code_map[e].len;
    const enc_len: usize = @intCast(@max(@as(u64, 1), (total_bits + 7) / 8));
    const enc = try gpa.alloc(u8, enc_len);
    errdefer gpa.free(enc);
    @memset(enc, 0);

    const threads: u64 = (@as(u64, enc_len) + 7) / 8;
    const blocks: usize = @intCast((threads + threads_per_block - 1) / threads_per_block);
    const total_threads: u64 = @as(u64, blocks) * threads_per_block;
    const gaps_len: usize = @intCast((5 * total_threads + 7) / 8);
    const gaps = try gpa.alloc(u8, gaps_len);
    errdefer gpa.free(gaps);
    @memset(gaps, 0);

    const pos_bytes = try gpa.alloc(u8, (blocks + 1) * 4);
    errdefer gpa.free(pos_bytes);
    @memset(pos_bytes, 0);

    const want = try gpa.alloc(u8, 2 * exps.len);
    errdefer gpa.free(want);
    const sign_mantissa = try gpa.dupe(u8, sm);
    errdefer gpa.free(sign_mantissa);

    var bit_pos: u64 = 0;
    var cur_thread: u64 = 0;
    var cur_block: usize = 0;
    std.mem.writeInt(u32, pos_bytes[0..4], 0, .little);
    for (exps, sm, 0..) |e, s, i| {
        const th = bit_pos / 64;
        if (th != cur_thread) {
            setGapBit(gaps, th, @intCast(bit_pos - th * 64));
            cur_thread = th;
            const blk: usize = @intCast(th / threads_per_block);
            while (cur_block < blk) {
                cur_block += 1;
                std.mem.writeInt(u32, pos_bytes[4 * cur_block ..][0..4], @intCast(i), .little);
            }
        }
        const c = code_map[e];
        var b: u6 = 0;
        while (b < c.len) : (b += 1) {
            if (((c.bits >> @intCast(c.len - 1 - b)) & 1) != 0) {
                const p = bit_pos + b;
                enc[@intCast(p / 8)] |= @as(u8, 0x80) >> @intCast(p % 8);
            }
        }
        const v: u16 = (@as(u16, s & 0x80) << 8) | (@as(u16, e) << 7) | (s & 0x7f);
        std.mem.writeInt(u16, want[2 * i ..][0..2], v, .little);
        bit_pos += c.len;
    }
    while (cur_block < blocks) {
        cur_block += 1;
        std.mem.writeInt(u32, pos_bytes[4 * cur_block ..][0..4], @intCast(exps.len), .little);
    }

    return .{
        .gpa = gpa,
        .luts = luts,
        .encoded_exponent = enc,
        .sign_mantissa = sign_mantissa,
        .output_positions = pos_bytes,
        .gaps = gaps,
        .want = want,
        .threads_per_block = threads_per_block,
    };
}

fn setGapBit(gaps: []u8, j: u64, v: u5) void {
    for (0..5) |k| {
        const bit = 5 * j + k;
        const mask = @as(u8, 0x80) >> @intCast(bit % 8);
        if (((v >> @intCast(4 - k)) & 1) != 0) gaps[@intCast(bit / 8)] |= mask else gaps[@intCast(bit / 8)] &= ~mask;
    }
}

fn expectAllModesMatchOracle(gpa: std.mem.Allocator, g: dfloat11.Group) !void {
    const n = g.sign_mantissa.len;
    const ref_out = try gpa.alloc(u8, 2 * n);
    defer gpa.free(ref_out);
    const got_out = try gpa.alloc(u8, 2 * n);
    defer gpa.free(got_out);
    @memset(ref_out, 0xaa);
    const ref_res = oracleDecode(g, ref_out);
    const auto_res = dfloat11.decode(g, got_out);
    if (ref_res) |_| {
        try auto_res;
        try testing.expectEqualSlices(u8, ref_out, got_out);
        for ([_]fast.Mode{ .single, .multi }) |mode| {
            @memset(got_out, 0x55);
            try fast.decodeWithMode(.{
                .luts = g.luts,
                .encoded_exponent = g.encoded_exponent,
                .sign_mantissa = g.sign_mantissa,
                .output_positions = g.output_positions,
                .gaps = g.gaps,
                .threads_per_block = g.threads_per_block,
            }, got_out, mode);
            try testing.expectEqualSlices(u8, ref_out, got_out);
        }
    } else |want_err| {
        try testing.expectError(want_err, auto_res);
        if (dfloat11.check(g)) |_| {
            for ([_]fast.Mode{ .single, .multi }) |mode| {
                const res = fast.decodeWithMode(.{
                    .luts = g.luts,
                    .encoded_exponent = g.encoded_exponent,
                    .sign_mantissa = g.sign_mantissa,
                    .output_positions = g.output_positions,
                    .gaps = g.gaps,
                    .threads_per_block = g.threads_per_block,
                }, got_out, mode);
                try testing.expectError(want_err, res);
            }
        } else |_| {}
    }
}

/// Complete binary prefix tree spanning lengths 2..30 across all four table depths (1, 2, 3, and 4).
const four_depth_codes = [_]Code{
    .{ .sym = 0x78, .bits = 0b00, .len = 2 },
    .{ .sym = 0x79, .bits = 0b01, .len = 2 },
    .{ .sym = 0x7a, .bits = 0b100, .len = 3 },
    .{ .sym = 0x77, .bits = 0b101, .len = 3 },
    .{ .sym = 0x7b, .bits = 0b1100, .len = 4 },
    .{ .sym = 0x76, .bits = 0b1101, .len = 4 },
    .{ .sym = 0x7c, .bits = 0b11100, .len = 5 },
    .{ .sym = 0x75, .bits = 0b111010, .len = 6 },
    .{ .sym = 0x7d, .bits = 0b1110110, .len = 7 },
    .{ .sym = 0x74, .bits = 0b11101110, .len = 8 },
    .{ .sym = 0x7e, .bits = 0b11101111, .len = 8 },
    .{ .sym = 0x73, .bits = 0b1111_1111_0, .len = 9 },
    .{ .sym = 0x72, .bits = 0b1111_1111_10, .len = 10 },
    .{ .sym = 0x71, .bits = 0b1111_1111_110, .len = 11 },
    .{ .sym = 0x70, .bits = 0b1111_1111_1110, .len = 12 },
    .{ .sym = 0x6f, .bits = 0b1111_1111_1111_0, .len = 13 },
    .{ .sym = 0x6e, .bits = 0b1111_1111_1111_1111_0, .len = 17 },
    .{ .sym = 0x6d, .bits = 0b1111_1111_1111_1111_1111_0, .len = 21 },
    .{ .sym = 0x6c, .bits = 0b1111_1111_1111_1111_1111_1111_0, .len = 25 },
    .{ .sym = 0x6b, .bits = 0b1111_1111_1111_1111_1111_1111_1111_10, .len = 30 },
};

test "dfloat11 fast: all fixture groups match oracle in single and multi modes" {
    for (fixtures.groups) |f| {
        const g: dfloat11.Group = .{
            .luts = f.luts,
            .encoded_exponent = f.encoded_exponent,
            .sign_mantissa = f.sign_mantissa,
            .output_positions = f.output_positions,
            .gaps = f.gaps,
            .threads_per_block = f.threads_per_block,
        };
        try expectAllModesMatchOracle(testing.allocator, g);
    }
}

test "dfloat11 fast: 4-depth codes across sizes, SIMD tails, and multi-threshold boundaries" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xdf11_2026);
    const r = prng.random();
    const counts = [_]usize{ 1, 2, 7, 15, 16, 17, 31, 32, 33, 255, 256, 257, 2047, 2048, 2049, 16_383, 16_384, 16_385 };
    const block_widths = [_]u32{ 1, 4, 17, 512 };
    for (counts, 0..) |count, ci| {
        const exps = try gpa.alloc(u8, count);
        defer gpa.free(exps);
        const sm = try gpa.alloc(u8, count);
        defer gpa.free(sm);
        for (0..count) |i| {
            const p = r.uintLessThan(u32, 1000);
            exps[i] = if (p < 320) 0x78 else if (p < 620) 0x79 else if (p < 760) 0x7a else if (p < 860) 0x77 else if (p < 910) 0x7b else if (p < 940) 0x76 else if (p < 960) 0x7c else if (p < 972) 0x75 else if (p < 980) 0x7d else if (p < 986) 0x74 else if (p < 990) 0x7e else if (p < 992) 0x73 else if (p < 994) 0x72 else if (p < 995) 0x71 else if (p < 996) 0x70 else if (p < 997) 0x6f else if (p < 998) 0x6e else if (p < 999) 0x6d else if ((i & 1) == 0) 0x6c else 0x6b;
            sm[i] = r.int(u8);
        }
        // Guarantee every code length including 25-bit and 30-bit depth-4 codes appears when count >= 20.
        if (count >= four_depth_codes.len) {
            for (four_depth_codes, 0..) |c, idx| exps[idx] = c.sym;
        }
        var og = try encodeGroup(gpa, &four_depth_codes, exps, sm, block_widths[ci % block_widths.len]);
        defer og.deinit();
        try expectAllModesMatchOracle(gpa, og.group());
    }
}

test "dfloat11 fast: 1-bit skewed code saturates max symbols per lookup" {
    const gpa = testing.allocator;
    const skewed = [_]Code{
        .{ .sym = 0x78, .bits = 0b0, .len = 1 },
        .{ .sym = 0x79, .bits = 0b10, .len = 2 },
        .{ .sym = 0x7a, .bits = 0b11, .len = 2 },
    };
    const n: usize = 8192;
    const exps = try gpa.alloc(u8, n);
    defer gpa.free(exps);
    const sm = try gpa.alloc(u8, n);
    defer gpa.free(sm);
    var prng = std.Random.DefaultPrng.init(0x1b17);
    const r = prng.random();
    for (0..n) |i| {
        const v = r.uintLessThan(u8, 10);
        exps[i] = if (v < 8) 0x78 else if (v == 8) 0x79 else 0x7a;
        sm[i] = r.int(u8);
    }
    var og = try encodeGroup(gpa, &skewed, exps, sm, 64);
    defer og.deinit();
    try expectAllModesMatchOracle(gpa, og.group());
}

test "dfloat11 fast: non-canonical LUT mutation and large-group errors match oracle exactly" {
    const gpa = testing.allocator;
    const n: usize = 4096;
    const exps = try gpa.alloc(u8, n);
    defer gpa.free(exps);
    const sm = try gpa.alloc(u8, n);
    defer gpa.free(sm);
    var prng = std.Random.DefaultPrng.init(0xbad1_0001);
    const r = prng.random();
    for (0..n) |i| {
        exps[i] = four_depth_codes[r.uintLessThan(usize, 15)].sym;
        sm[i] = r.int(u8);
    }
    var base = try encodeGroup(gpa, &four_depth_codes, exps, sm, 32);
    defer base.deinit();
    try expectAllModesMatchOracle(gpa, base.group());

    // Mutate one entry inside table 0's 2-bit symbol prefix: breaks prefix consistency for that slot only.
    const saved_t0 = base.luts[0x15];
    base.luts[0x15] = 0x79;
    try expectAllModesMatchOracle(gpa, base.group());
    base.luts[0x15] = saved_t0;

    // Mutate mid-block thread gaps across all four lane positions inside a 4-thread lockstep group.
    for ([_]u64{ 4, 5, 6, 7, 8 }) |th| {
        const orig_gap: u5 = @intCast(oracleGap(base.gaps, th));
        setGapBit(base.gaps, th, orig_gap ^ 1);
        try expectAllModesMatchOracle(gpa, base.group());
        setGapBit(base.gaps, th, orig_gap);
    }

    // Mutate block 0's initial gap and inter-block boundary gap.
    setGapBit(base.gaps, 0, 3);
    try expectAllModesMatchOracle(gpa, base.group());
    setGapBit(base.gaps, 0, 0);

    const blk1_thread: u64 = 32;
    const orig_blk_gap: u5 = @intCast(oracleGap(base.gaps, blk1_thread));
    setGapBit(base.gaps, blk1_thread, orig_blk_gap ^ 1);
    try expectAllModesMatchOracle(gpa, base.group());
    setGapBit(base.gaps, blk1_thread, orig_blk_gap);

    // Corrupt a symbol length to 0 (CodeLength) and to wrong depth (CodeDepth) on a large group.
    const k = base.luts.len / 256 - 1;
    const saved_len = base.luts[256 * k + 0x7a];
    base.luts[256 * k + 0x7a] = 0;
    try expectAllModesMatchOracle(gpa, base.group());
    base.luts[256 * k + 0x7a] = 9;
    try expectAllModesMatchOracle(gpa, base.group());
    base.luts[256 * k + 0x7a] = saved_len;

    // Corrupt block element count on a non-last block (BlockCount).
    const orig_pos1 = oraclePosition(base.output_positions, 1);
    std.mem.writeInt(u32, base.output_positions[4..8], orig_pos1 - 1, .little);
    try expectAllModesMatchOracle(gpa, base.group());
    std.mem.writeInt(u32, base.output_positions[4..8], orig_pos1 + 1, .little);
    try expectAllModesMatchOracle(gpa, base.group());
    std.mem.writeInt(u32, base.output_positions[4..8], orig_pos1, .little);

    // Confirm StreamEnd parity when encoded stream is shortened by one byte.
    var trunc = base.group();
    trunc.encoded_exponent = base.encoded_exponent[0 .. base.encoded_exponent.len - 1];
    try expectAllModesMatchOracle(gpa, trunc);
}

test "dfloat11 fast: seeded byte mutations on large multi-block group match oracle error-for-error" {
    const gpa = testing.allocator;
    const n: usize = 3000;
    const exps = try gpa.alloc(u8, n);
    defer gpa.free(exps);
    const sm = try gpa.alloc(u8, n);
    defer gpa.free(sm);
    var prng = std.Random.DefaultPrng.init(0x5eed_f022);
    const r = prng.random();
    for (0..n) |i| {
        exps[i] = four_depth_codes[r.uintLessThan(usize, four_depth_codes.len)].sym;
        sm[i] = r.int(u8);
    }
    var base = try encodeGroup(gpa, &four_depth_codes, exps, sm, 16);
    defer base.deinit();

    const luts_mut = try gpa.dupe(u8, base.luts);
    defer gpa.free(luts_mut);
    const enc_mut = try gpa.dupe(u8, base.encoded_exponent);
    defer gpa.free(enc_mut);
    const gaps_mut = try gpa.dupe(u8, base.gaps);
    defer gpa.free(gaps_mut);
    const pos_mut = try gpa.dupe(u8, base.output_positions);
    defer gpa.free(pos_mut);

    var errs: usize = 0;
    var oks: usize = 0;
    for (0..500) |_| {
        @memcpy(luts_mut, base.luts);
        @memcpy(enc_mut, base.encoded_exponent);
        @memcpy(gaps_mut, base.gaps);
        @memcpy(pos_mut, base.output_positions);
        const target = r.uintLessThan(usize, 4);
        const buf: []u8 = switch (target) {
            0 => luts_mut,
            1 => enc_mut,
            2 => gaps_mut,
            else => pos_mut,
        };
        buf[r.uintLessThan(usize, buf.len)] = r.int(u8);
        const g: dfloat11.Group = .{
            .luts = luts_mut,
            .encoded_exponent = enc_mut,
            .sign_mantissa = base.sign_mantissa,
            .output_positions = pos_mut,
            .gaps = gaps_mut,
            .threads_per_block = base.threads_per_block,
        };
        try expectAllModesMatchOracle(gpa, g);
        var tmp: [2 * n]u8 = undefined;
        if (dfloat11.decode(g, &tmp)) |_| oks += 1 else |_| errs += 1;
    }
    try testing.expect(errs > 0 and oks > 0);
}

test "dfloat11 fast: output slice guard sentinels remain untouched on small and large groups" {
    const gpa = testing.allocator;
    for ([_]usize{ 31, 4097, 20_000 }) |n| {
        const exps = try gpa.alloc(u8, n);
        defer gpa.free(exps);
        const sm = try gpa.alloc(u8, n);
        defer gpa.free(sm);
        var prng = std.Random.DefaultPrng.init(0x9a4d_0000 + n);
        const r = prng.random();
        for (0..n) |i| {
            exps[i] = four_depth_codes[r.uintLessThan(usize, four_depth_codes.len)].sym;
            sm[i] = r.int(u8);
        }
        var og = try encodeGroup(gpa, &four_depth_codes, exps, sm, 64);
        defer og.deinit();
        const pad: usize = 32;
        const backing = try gpa.alloc(u8, 2 * n + 2 * pad);
        defer gpa.free(backing);
        @memset(backing, 0xcd);
        try dfloat11.decode(og.group(), backing[pad .. pad + 2 * n]);
        for (backing[0..pad]) |b| try testing.expectEqual(@as(u8, 0xcd), b);
        for (backing[pad + 2 * n ..]) |b| try testing.expectEqual(@as(u8, 0xcd), b);
        try testing.expectEqualSlices(u8, og.want, backing[pad .. pad + 2 * n]);
    }
}
