//! Bit-plane FP4 unpack in xnax_stage16 and xdec against 805796615's pair unpack: every nibble and scale, bit for bit.
const std = @import("std");
const sources = @import("kernel_sources");

/// 805796615's unpack of one word in xnax_stage16 (a pair of nibbles a call, p0..p3 stored in nibble order).
pub const pair_unpack =
    \\    const float2 p0 = xnax_fp4_pair(v & 0xFFu) * sc;
    \\    const float2 p1 = xnax_fp4_pair((v >> 8u) & 0xFFu) * sc;
    \\    const float2 p2 = xnax_fp4_pair((v >> 16u) & 0xFFu) * sc;
    \\    const float2 p3 = xnax_fp4_pair((v >> 24u) & 0xFFu) * sc;
    \\    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    \\    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
    \\
;

/// The same word by bit-plane shifts: even/odd nibble planes, then four half2 lanes stored back in nibble order.
pub const bitplane_unpack =
    \\    const uint even = ((v & 0x07070707u) << 1u) | ((v & 0x08080808u) << 4u);
    \\    const uint odd  = ((v & 0x70707070u) >> 3u) | (v & 0x80808080u);
    \\    const float2 p04 = float2(as_type<half2>((even & 0x00ff00ffu) << 8u)) * sc;
    \\    const float2 p15 = float2(as_type<half2>((odd & 0x00ff00ffu) << 8u)) * sc;
    \\    const float2 p26 = float2(as_type<half2>(even & 0xff00ff00u)) * sc;
    \\    const float2 p37 = float2(as_type<half2>(odd & 0xff00ff00u)) * sc;
    \\    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p04.x, p15.x, p26.x, p37.x));
    \\    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p04.y, p15.y, p26.y, p37.y));
    \\
;

/// xdec_planes helper and its two call sites in experts_mxfp4_dec.metal (reverted to 805796615 in exact_dispatch_test).
pub const xdec_planes_def =
    \\
    \\inline void xdec_planes(uint w, thread half2& a, thread half2& b, thread half2& c, thread half2& d) {
    \\  const uint even = ((w & 0x07070707u) << 1u) | ((w & 0x08080808u) << 4u);
    \\  const uint odd  = ((w & 0x70707070u) >> 3u) | (w & 0x80808080u);
    \\  a = as_type<half2>((even & 0x00ff00ffu) << 8u);
    \\  b = as_type<half2>((odd & 0x00ff00ffu) << 8u);
    \\  c = as_type<half2>(even & 0xff00ff00u);
    \\  d = as_type<half2>(odd & 0xff00ff00u);
    \\}
    \\
;
pub const xdec_stage_new =
    \\    half2 h04, h15, h26, h37;
    \\    xdec_planes(v, h04, h15, h26, h37);
    \\    const float2 p04 = float2(h04) * sc;
    \\    const float2 p15 = float2(h15) * sc;
    \\    const float2 p26 = float2(h26) * sc;
    \\    const float2 p37 = float2(h37) * sc;
    \\    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p04.x, p15.x, p26.x, p37.x));
    \\    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p04.y, p15.y, p26.y, p37.y));
;
pub const xdec_stage_old =
    \\    const float2 p0 = xdec_fp4_pair(v & 0xFFu) * sc;
    \\    const float2 p1 = xdec_fp4_pair((v >> 8u) & 0xFFu) * sc;
    \\    const float2 p2 = xdec_fp4_pair((v >> 16u) & 0xFFu) * sc;
    \\    const float2 p3 = xdec_fp4_pair((v >> 24u) & 0xFFu) * sc;
    \\    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p0.x, p0.y, p1.x, p1.y));
    \\    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p2.x, p2.y, p3.x, p3.y));
;
pub const xdec_dot_new =
    \\    half2 h04, h15, h26, h37;
    \\    xdec_planes(v, h04, h15, h26, h37);
    \\    const float2 f0 = float2(h04.x, h15.x);
    \\    const float2 f1 = float2(h26.x, h37.x);
    \\    const float2 f2 = float2(h04.y, h15.y);
    \\    const float2 f3 = float2(h26.y, h37.y);
;
pub const xdec_dot_old =
    \\    const float2 f0 = xdec_fp4_pair(v & 0xFFu);
    \\    const float2 f1 = xdec_fp4_pair((v >> 8u) & 0xFFu);
    \\    const float2 f2 = xdec_fp4_pair((v >> 16u) & 0xFFu);
    \\    const float2 f3 = xdec_fp4_pair((v >> 24u) & 0xFFu);
;

/// One bit-plane step: `(x & mag) shifted by mag_by | (x & sign) shifted by sign_by` (negative: right).
const Plane = struct { mag: u32, mag_by: i8, sign: u32, sign_by: i8 };
const Extract = struct { from_odd: bool, mask: u32, by: i8 };
const Planes = struct { even: Plane, odd: Plane, out: [4]Extract };

fn shifted(x: u32, by: i8) u32 {
    return if (by >= 0) x << @intCast(by) else x >> @intCast(-by);
}

fn parseTerm(t: []const u8, var_name: []const u8) !struct { mask: u32, by: i8 } {
    var pat_buf: [32]u8 = undefined;
    const pat = try std.fmt.bufPrint(&pat_buf, "{s} & 0x", .{var_name});
    const at = (std.mem.indexOf(u8, t, pat) orelse return error.BadUnpackLine) + pat.len;
    const end = std.mem.indexOfScalarPos(u8, t, at, 'u') orelse return error.BadUnpackLine;
    const mask = try std.fmt.parseInt(u32, t[at..end], 16);
    const rest = t[end + 1 ..];
    for ([_][]const u8{ ") << ", ") >> " }, [_]i8{ 1, -1 }) |op, sign| if (std.mem.startsWith(u8, rest, op)) {
        const n = rest[op.len..];
        const stop = std.mem.indexOfScalar(u8, n, 'u') orelse return error.BadUnpackLine;
        const k = try std.fmt.parseInt(i8, n[0..stop], 10);
        return .{ .mask = mask, .by = sign * k };
    };
    if (rest.len != 0 and !std.mem.startsWith(u8, rest, ")")) return error.BadUnpackLine;
    return .{ .mask = mask, .by = 0 };
}

fn parsePlane(src: []const u8, head: []const u8, var_name: []const u8) !Plane {
    if (std.mem.count(u8, src, head) != 1) return error.BadUnpackLine;
    const at = std.mem.indexOf(u8, src, head).? + head.len;
    const end = std.mem.indexOfScalarPos(u8, src, at, ';') orelse return error.BadUnpackLine;
    var parts = std.mem.splitSequence(u8, src[at..end], " | ");
    const m = try parseTerm(parts.next() orelse return error.BadUnpackLine, var_name);
    const s = try parseTerm(parts.next() orelse return error.BadUnpackLine, var_name);
    if (parts.next() != null) return error.BadUnpackLine;
    return .{ .mag = m.mask, .mag_by = m.by, .sign = s.mask, .sign_by = s.by };
}

fn parseExtract(src: []const u8, head: []const u8, tail: []const u8) !Extract {
    if (std.mem.count(u8, src, head) != 1) return error.BadUnpackLine;
    const at = std.mem.indexOf(u8, src, head).? + head.len;
    const end = std.mem.indexOfPos(u8, src, at, tail) orelse return error.BadUnpackLine;
    const expr = src[at..end];
    const from_odd = std.mem.indexOf(u8, expr, "odd") != null;
    const vname: []const u8 = if (from_odd) "odd" else "even";
    const t = try parseTerm(expr, vname);
    return .{ .from_odd = from_odd, .mask = t.mask, .by = t.by };
}

/// Parse the bit-plane masks and shifts directly from kernel source text (`xnax` or `xdec`).
fn kernelPlanes(src: []const u8, var_name: []const u8, heads: [4][]const u8, tail: []const u8) !Planes {
    const even = try parsePlane(src, "const uint even = ", var_name);
    const odd = try parsePlane(src, "const uint odd  = ", var_name);
    var out: [4]Extract = undefined;
    for (&out, heads) |*o, h| o.* = try parseExtract(src, h, tail);
    return .{ .even = even, .odd = odd, .out = out };
}

/// xnax_fp4_pair's half2 bits of byte `b`: the low nibble in .x, the high one in .y.
fn pairHalves(b: u32) [2]u16 {
    const mags = ((b & 0x77) *% 0x00200200) & 0x0E000E00;
    const signs = ((b & 0x88) *% 0x01001000) & 0x80008000;
    const h = mags | signs;
    return .{ @truncate(h), @truncate(h >> 16) };
}

/// The f16 bits of a word's eight values in store order: by pair (null) or by the parsed bit-planes.
fn halves(v: u32, planes: ?Planes) [8]u16 {
    var out: [8]u16 = undefined;
    if (planes) |pl| {
        const even = shifted(v & pl.even.mag, pl.even.mag_by) | shifted(v & pl.even.sign, pl.even.sign_by);
        const odd = shifted(v & pl.odd.mag, pl.odd.mag_by) | shifted(v & pl.odd.sign, pl.odd.sign_by);
        for (pl.out, 0..) |ex, i| {
            const src_plane = if (ex.from_odd) odd else even;
            const h = shifted(src_plane & ex.mask, ex.by);
            out[i] = @truncate(h);
            out[i + 4] = @truncate(h >> 16);
        }
    } else for (0..4) |b| {
        const p = pairHalves((v >> @intCast(8 * b)) & 0xFF);
        out[2 * b] = p[0];
        out[2 * b + 1] = p[1];
    }
    return out;
}

fn widen(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

fn stage16(raw: [2]u32, scode: u8, planes: ?Planes) [16]u16 {
    var out: [16]u16 = undefined;
    if (scode > 240) {
        if (scode == 255) {
            @memset(&out, 0x7FC0);
            return out;
        }
        const d: i32 = @as(i32, scode) - 127;
        const d1 = @divTrunc(d, 2);
        const f1: f32 = 16384.0 * @as(f32, @bitCast(@as(u32, @intCast(d1 + 127)) << 23));
        const f2: f32 = @bitCast(@as(u32, @intCast(d - d1 + 127)) << 23);
        for (raw, 0..) |v, w| for (0..4) |b| {
            const p = pairHalves((v >> @intCast(8 * b)) & 0xFF);
            for (p, 0..) |h, j| out[8 * w + 2 * b + j] = bf16((widen(h) * f1) * f2);
        };
        return out;
    }
    const sc: f32 = @bitCast((@as(u32, scode) + 14) << 23);
    for (raw, 0..) |v, w| for (halves(v, planes), 0..) |h, i| {
        out[8 * w + i] = bf16(widen(h) * sc);
    };
    return out;
}

fn planted(n: u4, pos: u5) [2]u32 {
    var raw: [2]u32 = .{ 0, 0 };
    for (0..16) |j| {
        const nib: u32 = if (j == pos) n else (@as(u32, n) + 7 * @as(u32, @intCast(j)) + 3) & 0xF;
        raw[j / 8] |= nib << @intCast(4 * (j % 8));
    }
    return raw;
}

const Case = struct { scode: u8, nibble: u4, pos: u5 };

fn firstMismatch(planes: Planes) ?Case {
    for (0..256) |s| for (0..16) |n| for (0..16) |p| {
        const c: Case = .{ .scode = @intCast(s), .nibble = @intCast(n), .pos = @intCast(p) };
        const raw = planted(c.nibble, c.pos);
        for (raw) |v| if (!std.mem.eql(u16, &halves(v, null), &halves(v, planes))) return c;
        if (!std.mem.eql(u16, &stage16(raw, c.scode, null), &stage16(raw, c.scode, planes))) return c;
    };
    return null;
}

const xnax_heads = [4][]const u8{
    "const float2 p04 = float2(as_type<half2>(",
    "const float2 p15 = float2(as_type<half2>(",
    "const float2 p26 = float2(as_type<half2>(",
    "const float2 p37 = float2(as_type<half2>(",
};
const xdec_heads = [4][]const u8{
    "  a = as_type<half2>(",
    "  b = as_type<half2>(",
    "  c = as_type<half2>(",
    "  d = as_type<half2>(",
};

test "xnax and xdec unpack: kernels run the bit-plane lines, fallback and nan paths keep pair unpack" {
    const src = sources.dsv41.xnax;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, bitplane_unpack));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, src, pair_unpack));
    try std.testing.expect(std.mem.indexOf(u8, src, "const float2 p = xnax_fp4_pair((v >> (8u * b)) & 0xFFu);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "if (scode > 240u) {\n    if (scode == 255u) {") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "const float sc = as_type<float>((uint(scode) + 14u) << 23);") != null);

    const dsrc = sources.dsv41.xdec;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, dsrc, xdec_planes_def));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, dsrc, xdec_stage_new));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, dsrc, xdec_dot_new));
    try std.testing.expect(std.mem.indexOf(u8, dsrc, "const float2 p = xdec_fp4_pair((v >> (8u * b)) & 0xFFu);") != null);
}

test "xnax and xdec unpack: all 16 nibbles at all 16 positions and all 256 scale codes match bit for bit" {
    const xnax_pl = try kernelPlanes(sources.dsv41.xnax, "v", xnax_heads, ")) * sc;");
    const xdec_pl = try kernelPlanes(sources.dsv41.xdec, "w", xdec_heads, ");");
    try std.testing.expectEqual(xnax_pl, xdec_pl);
    try std.testing.expectEqual(@as(?Case, null), firstMismatch(xnax_pl));
    for (0..255) |s| {
        const out = stage16(planted(8, 0), @intCast(s), xnax_pl);
        try std.testing.expectEqual(@as(u16, 0x8000), out[0]);
    }
    try std.testing.expectEqual(@as(u16, 0x8000), halves(0x8, xnax_pl)[0]);
    try std.testing.expectEqual(@as(u16, 0x7FC0), stage16(planted(3, 5), 255, xnax_pl)[5]);
}

test "xnax and xdec unpack: every 16-bit pattern in either half of a word gives the same f16 bits" {
    const pl = try kernelPlanes(sources.dsv41.xnax, "v", xnax_heads, ")) * sc;");
    for (0..1 << 16) |i| {
        const u: u32 = @intCast(i);
        for ([_]u32{ u | ((u ^ 0x5A3C) << 16), (u << 16) | (u ^ 0xC3A5) }) |v|
            try std.testing.expectEqualSlices(u16, &halves(v, null), &halves(v, pl));
    }
}

test "xnax and xdec unpack: a planted wrong shift, mask, or swapped plane is a mismatch" {
    const pl = try kernelPlanes(sources.dsv41.xnax, "v", xnax_heads, ")) * sc;");
    for ([_]i8{ -1, 1 }) |d| {
        var bad = pl;
        bad.even.mag_by += d;
        try std.testing.expect(firstMismatch(bad) != null);
        bad = pl;
        bad.odd.mag_by += d;
        try std.testing.expect(firstMismatch(bad) != null);
        bad = pl;
        bad.even.sign_by += d;
        try std.testing.expect(firstMismatch(bad) != null);
    }
    var swapped = pl;
    std.mem.swap(Extract, &swapped.out[1], &swapped.out[2]);
    try std.testing.expect(firstMismatch(swapped) != null);
    var narrow = pl;
    narrow.odd.mag &= 0x30303030;
    try std.testing.expect(firstMismatch(narrow) != null);
    try std.testing.expectError(error.BadUnpackLine, kernelPlanes("const uint even = (v);", "v", xnax_heads, ")) * sc;"));
}
