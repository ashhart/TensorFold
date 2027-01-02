//! Host-only M3 format, layout, BF16-rounding and dispatch-geometry tests.
const std = @import("std");
const p = @import("experts_plan.zig");
const ex = @import("experts.zig");

/// `tf_ink2_band_compact` on the host beside the expert-major enumeration; the bands, as thread 127 leaves in the grid.
fn worklist(counts: *const [128]u32) !usize {
    var totals: [4]usize = @splat(0);
    var cover: [128][1024]u8 = @splat(@splat(0));
    var k: usize = 0;
    var bands: usize = 0;
    for (counts, 0..) |c, e| {
        const b: usize = (c + 31) / 32;
        var first = totals[e / 32];
        for (totals[0 .. e / 32]) |t| first += t;
        for (0..b) |i| {
            try std.testing.expectEqual(k, first + i);
            for (32 * i..@min(32 * i + 32, c)) |m| cover[e][m] += 1;
            k += 1;
        }
        totals[e / 32] += b;
        bands = first + b;
    }
    try std.testing.expectEqual(k, bands);
    try std.testing.expect(bands <= 380);
    var bad: u32 = 0;
    for (counts, 0..) |c, e| for (0..c) |m| {
        bad += @intFromBool(cover[e][m] != 1);
    };
    try std.testing.expectEqual(@as(u32, 0), bad);
    return bands;
}

test "the band worklist is every expert's bands once, in order, within the exact bound at every width" {
    for (1..1025) |rows| {
        const r: u32 = @intCast(rows);
        const pairs = r * 8;
        var counts: [128]u32 = @splat(0);
        // The bound's witness: through 16 rows a pair its own expert, through 32 every expert one pair, then 32-blocks.
        if (rows > 32) {
            const q = (pairs - 128) / 32;
            for (&counts, 0..) |*c, e| c.* = 1 + 32 * @as(u32, @intCast(q * (e + 1) / 128 - q * e / 128));
            counts[0] += pairs - 128 - q * 32;
        } else if (rows > 16) {
            @memset(&counts, 1);
            @memset(counts[0 .. pairs - 128], 2);
        } else @memset(counts[0..pairs], 1);
        try std.testing.expectEqual(@as(usize, if (rows <= 16) pairs else if (rows <= 32) 128 else 124 + r / 4), try worklist(&counts));
        @memset(&counts, 0);
        @memset(counts[0..8], r);
        _ = try worklist(&counts);
    }
    var edges: [128]u32 = @splat(0);
    for ([_]u32{ 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 512, 513, 992, 993, 1023, 1024 }, [_]usize{ 0, 31, 32, 63, 64, 95, 96, 127, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }) |c, e| edges[e] = c;
    _ = try worklist(&edges);
    const nv = p.Call{ .rows = 1024, .k = 2304, .n = 1152, .format = .nvfp4 };
    try std.testing.expect(ex.flatEligible(true, nv) and !ex.flatEligible(false, nv));
    // 512 rows stay direct, 513 go flat; top-k 2 or 9, MXFP8 and 64 experts stay direct.
    for ([_]p.Call{
        .{ .rows = 512, .k = 2304, .n = 1152, .format = .nvfp4 },             .{ .rows = 513, .k = 1152, .n = 2304, .format = .nvfp4 },  .{ .rows = 1024, .k = 2304, .n = 1152, .topk = 2, .format = .nvfp4 },
        .{ .rows = 1024, .k = 2304, .n = 1152, .topk = 9, .format = .nvfp4 }, .{ .rows = 1024, .k = 2304, .n = 1152, .format = .mxfp8 }, .{ .rows = 1024, .k = 2304, .n = 1152, .experts = 64, .format = .nvfp4 },
    }) |c| try std.testing.expectEqual(c.rows == 513, ex.flatEligible(true, c));
}

fn bf16Chain(terms: []const f32, stride: usize, first: usize) f32 {
    var sum: f32 = 0;
    var i = first;
    while (i < terms.len) : (i += stride) sum = p.roundBf16(sum + p.roundBf16(terms[i]));
    return sum;
}

fn bf16Halves(terms: []const f32) f32 {
    if (terms.len == 0) return 0;
    if (terms.len == 1) return p.roundBf16(terms[0]);
    const mid = terms.len / 2;
    return p.roundBf16(bf16Halves(terms[0..mid]) + bf16Halves(terms[mid..]));
}

fn bf16Strided(terms: []const f32) f32 {
    var lanes: [32]f32 = @splat(0);
    for (&lanes, 0..) |*lane, i| lane.* = bf16Chain(terms, 32, i);
    return bf16Halves(&lanes);
}

test "Mini layer formats and dimensions are a clean cut at layer 20" {
    for (0..20) |layer| try std.testing.expectEqual(p.Format.nvfp4, try p.formatForLayer(@intCast(layer)));
    for (20..24) |layer| try std.testing.expectEqual(p.Format.mxfp8, try p.formatForLayer(@intCast(layer)));
    try std.testing.expectError(error.BadExpertLayer, p.formatForLayer(24));
    try std.testing.expectEqual(@as(u32, 2304), p.hidden);
    try std.testing.expectEqual(@as(u32, 1152), p.intermediate);
    try std.testing.expectEqual(@as(u32, 128), p.expert_count);
    try std.testing.expectEqual(@as(u32, 8), p.top_k);
}

test "every E2M1 code decodes low/high nibble and signed zero" {
    const magnitude = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (0..16) |code| {
        const want = if (code & 8 != 0) -magnitude[code & 7] else magnitude[code & 7];
        try std.testing.expectEqual(want, p.e2m1(@intCast(code)));
    }
    const byte: u8 = 0xa7; // low 7 = 6, high 10 = -1
    try std.testing.expectEqual(@as(f32, 6), p.nvWeight(byte, 0, 0x38, 1));
    try std.testing.expectEqual(@as(f32, -1), p.nvWeight(byte, 1, 0x38, 1));
    try std.testing.expectEqual(@as(f32, 0), p.e2m1(8));
}

test "all E4M3 values match the independent half-bit decode" {
    for (0..256) |raw| {
        const code: u8 = @intCast(raw);
        const h: f16 = @bitCast(@as(u16, code & 0x7f) << 7);
        const magnitude = @as(f32, h) * 256;
        const want = if ((code & 0x80) != 0) -magnitude else magnitude;
        const got = p.e4m3(code);
        // E4M3FN reserves 0x7f for NaN; the half-bit helper alone does not encode that case.
        if ((code & 0x7f) == 0x7f) {
            try std.testing.expect(std.math.isNan(got));
        } else try std.testing.expectEqual(want, got);
    }
}

test "NVFP4 globals round to BF16 before one FP32 division" {
    const amax: f32 = @bitCast(@as(u32, 0x3f80_8001));
    const den: f32 = @bitCast(@as(u32, 0x4534_0001));
    const rounded_den = p.roundBf16(den);
    try std.testing.expect(den != rounded_den);
    try std.testing.expectEqual(p.roundBf16(amax) / rounded_den, p.phi(amax, den));
    try std.testing.expect(p.phi(amax, den) != amax / den); // A2: the reference rounds both loader inputs.
    const raw = p.e2m1(7) * p.e4m3(0x40) * p.phi(amax, den);
    try std.testing.expectEqual(p.roundBf16(raw), p.nvWeight(7, 0, 0x40, p.phi(amax, den)));
}

test "every MXFP8 value and UE8M0 exponent is exactly BF16 decoded" {
    for ([_]u8{ 0, 1, 126, 127, 128, 129, 254, 255 }) |scale| for (0..256) |raw| {
        const code: u8 = @intCast(raw);
        const x = p.e4m3(code);
        const want = if (x == 0) x else std.math.ldexp(x, @as(i32, scale) - 127);
        try std.testing.expectEqual(@as(u32, @bitCast(p.roundBf16(want))), @as(u32, @bitCast(p.mxWeight(code, scale))));
    };
}

test "GU BF16 round precedes cap sigmoid cap and final BF16 activation" {
    const raw_gate: f32 = -10;
    const raw_up: f32 = -9.4;
    const g = p.roundBf16(raw_gate);
    const u = p.roundBf16(raw_up);
    const capped_g: f64 = 4 * std.math.tanh(@as(f64, g) / 4);
    const sigmoid: f64 = 1 / (1 + @exp(-@as(f64, g)));
    const capped_u: f64 = 25 * std.math.tanh(@as(f64, u) / 25);
    const wide = capped_g * sigmoid * capped_u;
    try std.testing.expectEqual(@as(f32, @floatCast(@import("bf16_round").bf16(wide))), p.swiglu(g, u));
    try std.testing.expect(p.swiglu(raw_gate, raw_up) != p.swiglu(g, u));
}

test "combine route control overflows slot order while ascending experts remain finite" {
    const values = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const weights = [_]f32{ 0x1p127, 0x1p126, -0x1p127 / 3.0, 0.25, -0.2, 1.0 / 3.0, -2.0 / 7.0, 0.375 };
    var terms: [8]f32 = undefined;
    for (&terms, values, weights) |*term, value, weight| term.* = value * weight;
    var route_sum: f32 = 0;
    for (terms) |term| route_sum += term;
    try std.testing.expect(std.math.isInf(route_sum) and route_sum > 0);

    const ids = [_]i32{ 2, 0, 1, 7, 3, 6, 4, 5 };
    var expert_sum: f32 = 0;
    for (0..8) |expert| for (0..8) |slot| if (ids[slot] == expert) {
        expert_sum += terms[slot];
    };
    try std.testing.expect(std.math.isFinite(expert_sum) and expert_sum > 0);
}

test "eight-term combine stress separates FP32 and BF16 in every contract order" {
    const terms = [_]f32{ 1024, 1, 1, 1, 1, 1, 1, -1029 };
    var forward: f32 = 0;
    var reverse: f32 = 0;
    for (terms) |term| forward += term;
    for (1..terms.len + 1) |n| reverse += terms[terms.len - n];
    try std.testing.expectEqual(@as(f32, 1), forward);
    try std.testing.expectEqual(@as(f32, 1), reverse);

    const reduced = [_]f32{ bf16Chain(&terms, 1, 0), bf16Halves(&terms), bf16Strided(&terms) };
    for (reduced) |sum| try std.testing.expectEqual(@as(f32, -8), sum);
    const exact_allowance = (3 * 0x1p-24 + 0x1p-8) + 0x1p-38;
    try std.testing.expect(9.0 / exact_allowance >= 100);
}

test "launch geometry is one thread an output over every route pair and validates block/layout edges" {
    const nv = p.Call{ .rows = 3, .k = 2304, .n = 1152, .format = .nvfp4 };
    try p.check(nv);
    try std.testing.expectEqual(@as(u32, 24), p.geometry(nv).groups);
    try std.testing.expectEqual(@as(u32, 36), p.geometry(nv).blocks);
    try std.testing.expectEqual(@as(u32, 32), p.geometry(nv).threads);
    try std.testing.expectEqual(@as(u32, 3), p.combineGeometry(nv).groups);
    try std.testing.expectEqual(@as(u32, 9), p.combineGeometry(nv).blocks);
    try std.testing.expectEqual(@as(u32, 128), p.combineGeometry(nv).threads);
    const mx = p.Call{ .rows = 1, .k = 1152, .n = 2304, .format = .mxfp8 };
    try p.check(mx);
    var bad = nv;
    bad.k = 17;
    try std.testing.expectError(error.BadExpertBlock, p.check(bad));
    bad = nv;
    bad.topk = 129;
    try std.testing.expectError(error.BadExpertShape, p.check(bad));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(p.MatrixArgs));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(p.DecodeArgs));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(p.MatrixArgs, "k"));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(p.MatrixArgs, "experts"));
}

test "grouped expert tile upper bound, buffer sizing and ABI layouts hold across all row tiers" {
    const expected = [_][2]u32{ .{ 1, 8 }, .{ 2, 16 }, .{ 4, 32 }, .{ 8, 64 }, .{ 16, 128 }, .{ 32, 144 }, .{ 64, 176 } };
    for (expected) |pair| {
        const c = p.Call{ .rows = pair[0], .k = 2304, .n = 1152, .format = .nvfp4 };
        try p.checkGrouped(c);
        try std.testing.expectEqual(pair[1], p.maxTiles(c));
        try std.testing.expectEqual(pair[1], p.groupedGeometry(c).groups);
        try std.testing.expectEqual(@as(u32, 18), p.groupedGeometry(c).blocks);
        try std.testing.expectEqual(@as(u32, 64), p.groupedGeometry(c).threads);
    }
    const edge_mx = p.Call{ .rows = 8, .k = 64, .n = 65, .experts = 4, .topk = 2, .format = .mxfp8 };
    try std.testing.expectEqual(@as(u32, 5), p.maxTiles(edge_mx));
    try std.testing.expectEqual(@as(u32, 2), p.groupedGeometry(edge_mx).blocks);
    try std.testing.expectEqual(@as(u32, 64), p.groupedGeometry(edge_mx).threads);
    try std.testing.expectEqual(@as(usize, 4100), p.groupBytes(64, 8));
    try std.testing.expectError(error.BadExpertShape, p.checkGrouped(.{ .rows = 65, .k = 2304, .n = 1152, .format = .nvfp4 }));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(p.GroupArgs));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(p.GroupedMatrixArgs));
}

const metal_src = @import("inkling2_metal");

fn parseLut() ![256]u32 {
    const marker = "ink2_e4m3_lut[256] = {";
    const start = (std.mem.indexOf(u8, metal_src.experts, marker) orelse return error.MissingLut) + marker.len;
    const end = std.mem.indexOfScalarPos(u8, metal_src.experts, start, '}') orelse return error.MissingLut;
    var lut: [256]u32 = undefined;
    var n: usize = 0;
    var it = std.mem.tokenizeAny(u8, metal_src.experts[start..end], " \r\n\t,");
    while (it.next()) |tok| {
        if (!std.mem.startsWith(u8, tok, "0x") or !std.mem.endsWith(u8, tok, "u")) return error.BadLutToken;
        if (n >= lut.len) return error.BadLutCount;
        lut[n] = try std.fmt.parseInt(u32, tok[2 .. tok.len - 1], 16);
        n += 1;
    }
    if (n != 256) return error.BadLutCount;
    return lut;
}

fn bfRound(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn simMxEdgeBf(lut: *const [256]u32, code: u8, scale: u8) u16 {
    const x: f32 = @bitCast(lut[code]);
    if (scale == 255) return bfRound((x * 2.0) * @as(f32, @bitCast(@as(u32, 254) << 23)));
    const u: u32 = @bitCast(x * @as(f32, @bitCast((@as(u32, scale) + 16) << 23)));
    if ((u & 0x7fff_ffff) == 0 or (u & 0x7f80_0000) == 0x7f80_0000) return @truncate(u >> 16);
    const sign16: u32 = (u >> 16) & 0x8000;
    const e: i32 = @as(i32, @intCast((u >> 23) & 0xff)) - 16;
    if (e >= 1) {
        const un = (u & 0x807f_ffff) | (@as(u32, @intCast(e)) << 23);
        return @truncate((un +% 0x7fff +% ((un >> 16) & 1)) >> 16);
    }
    if (17 - e > 25) return @truncate(sign16);
    const shift: u5 = @intCast(17 - e);
    const sig: u32 = 0x80_0000 | (u & 0x7f_ffff);
    const half_bit: u32 = @as(u32, 1) << (shift - 1);
    const rem: u32 = sig & ((@as(u32, 1) << shift) - 1);
    var q: u32 = sig >> shift;
    if (rem > half_bit or (rem == half_bit and (q & 1) != 0)) q += 1;
    return @truncate(sign16 | q);
}

fn simMxBf(lut: *const [256]u32, code: u8, scale: u8) u16 {
    const s: u32 = scale;
    if (s -% 10 < 245) return bfRound(@as(f32, @bitCast(lut[code])) * @as(f32, @bitCast(s << 23)));
    return simMxEdgeBf(lut, code, scale);
}

test "every MXFP8 value and UE8M0 exponent is exactly BF16 decoded across all 65536 pairs" {
    const lut = try parseLut();
    for (0..256) |raw| {
        const code: u8 = @intCast(raw);
        try std.testing.expectEqual(p.e4m3Bits(code), lut[raw]);
    }
    for (0..256) |s_raw| {
        const scale: u8 = @intCast(s_raw);
        for (0..256) |raw| {
            const code: u8 = @intCast(raw);
            const base = p.e4m3(code);
            const want = if (base == 0) base else std.math.ldexp(base, @as(i32, scale) - 127);
            const got = p.mxWeight(code, scale);
            const sim_bits = simMxBf(&lut, code, scale);
            const want_bf = p.roundBf16(want);
            const want_bits: u16 = @truncate(@as(u32, @bitCast(want_bf)) >> 16);
            try std.testing.expectEqual(@as(u32, @bitCast(want_bf)), @as(u32, @bitCast(got)));
            try std.testing.expectEqual(want_bits, sim_bits);
        }
    }
}

test "wide dispatch keeps the 256-pair cutoff and serial grouping clamps counts without touching tails" {
    var call = p.Call{ .rows = 32, .topk = 8, .k = 64, .n = 64, .format = .mxfp8 };
    try std.testing.expect(!p.wideGroup(call));
    call.rows = 33;
    try std.testing.expect(p.wideGroup(call));
    const ids = [_]i32{ -1, 2, 0, 2, 3, 128, 2, 0, 127, 2 };
    var counts: [128]u32 = undefined;
    var members: [128 * 3]u32 = @splat(0xffff_ffff);
    p.groupReference(&ids, 128, 3, &counts, &members);
    try std.testing.expectEqual(@as(u32, 3), counts[2]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 6 }, members[6..9]);
    try std.testing.expectEqualSlices(u32, &.{ 2, 7, 0xffff_ffff }, members[0..3]);
    try std.testing.expectEqual(@as(u32, 8), members[127 * 3]);
    try std.testing.expectEqual(@as(u32, 0xffff_ffff), members[127 * 3 + 1]);
    for (counts, 0..) |n, e| if (e != 0 and e != 2 and e != 3 and e != 127) {
        try std.testing.expectEqual(@as(u32, 0), n);
        try std.testing.expectEqualSlices(u32, &.{ 0xffff_ffff, 0xffff_ffff, 0xffff_ffff }, members[e * 3 ..][0..3]);
    };
}

test "MMA MXFP8 edges: packed decode uses the exact helper for all sixteen bytes" {
    const text = metal_src.experts_mma;
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, text, "as_type<ushort>(ink2_mx_bf("));
    try std.testing.expect(std.mem.indexOf(u8, text, "max(raw.code, 1u) << 23u") == null);
    const old_scale: f32 = @bitCast(@as(u32, 255) << 23);
    const old_result = p.roundBf16(p.e4m3(0x28) * old_scale);
    try std.testing.expect(std.math.isInf(old_result));
    const exact = p.mxWeight(0x28, 255);
    try std.testing.expectEqual(@as(u32, 0x7e80_0000), @as(u32, @bitCast(exact)));
    try std.testing.expectEqual(@as(u32, 0x0010_0000), @as(u32, @bitCast(p.mxWeight(0x28, 0))));
}
