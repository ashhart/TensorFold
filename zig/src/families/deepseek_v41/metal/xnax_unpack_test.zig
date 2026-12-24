//! xnax_stage16's shift-only FP4 unpack against 805796615's xnax_fp4_pair: every nibble and scale, bit for bit.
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

/// The same word by shifts alone: lane i holds nibbles i and i + 4, stored back in nibble order.
pub const shift_unpack =
    \\    const float2 p04 = float2(as_type<half2>(((v & 0x00070007u) << 9u) | ((v & 0x00080008u) << 12u))) * sc;
    \\    const float2 p15 = float2(as_type<half2>(((v & 0x00700070u) << 5u) | ((v & 0x00800080u) << 8u))) * sc;
    \\    const float2 p26 = float2(as_type<half2>(((v & 0x07000700u) << 1u) | ((v & 0x08000800u) << 4u))) * sc;
    \\    const float2 p37 = float2(as_type<half2>(((v & 0x70007000u) >> 3u) | (v & 0x80008000u))) * sc;
    \\    *(threadgroup bfloat4*)(dst + 8u * w) = bfloat4(float4(p04.x, p15.x, p26.x, p37.x));
    \\    *(threadgroup bfloat4*)(dst + 8u * w + 4u) = bfloat4(float4(p04.y, p15.y, p26.y, p37.y));
    \\
;

/// One `pNM` lane: (v & mag) shifted by `mag_by` or'd with (v & sign) shifted by `sign_by` (negative: right).
const Lane = struct { mag: u32, mag_by: i8, sign: u32, sign_by: i8 };

fn shifted(x: u32, by: i8) u32 {
    return if (by >= 0) x << @intCast(by) else x >> @intCast(-by);
}

/// `(v & 0x...u) << Nu`, `>> Nu` or bare, inside one or'd term of a lane's line.
fn term(t: []const u8) !struct { mask: u32, by: i8 } {
    const at = (std.mem.indexOf(u8, t, "v & 0x") orelse return error.BadUnpackLine) + 6;
    const end = std.mem.indexOfScalarPos(u8, t, at, 'u') orelse return error.BadUnpackLine;
    const mask = try std.fmt.parseInt(u32, t[at..end], 16);
    const rest = t[end + 1 ..];
    for ([_][]const u8{ ") << ", ") >> " }, [_]i8{ 1, -1 }) |op, sign| if (std.mem.startsWith(u8, rest, op)) {
        const n = rest[op.len..];
        const stop = std.mem.indexOfScalar(u8, n, 'u') orelse return error.BadUnpackLine;
        const k = try std.fmt.parseInt(i8, n[0..stop], 10);
        return .{ .mask = mask, .by = sign * k };
    };
    if (!std.mem.startsWith(u8, rest, ")")) return error.BadUnpackLine;
    return .{ .mask = mask, .by = 0 };
}

/// The four lanes as the kernel source writes them: its masks and shifts are what the model below runs.
fn kernelLanes(src: []const u8) ![4]Lane {
    var out: [4]Lane = undefined;
    for (&out, [_][]const u8{ "p04", "p15", "p26", "p37" }) |*lane, name| {
        var head_buf: [64]u8 = undefined;
        const head = try std.fmt.bufPrint(&head_buf, "const float2 {s} = float2(as_type<half2>(", .{name});
        if (std.mem.count(u8, src, head) != 1) return error.BadUnpackLine;
        const at = std.mem.indexOf(u8, src, head).? + head.len;
        const end = std.mem.indexOfPos(u8, src, at, "))) * sc;") orelse return error.BadUnpackLine;
        var parts = std.mem.splitSequence(u8, src[at .. end + 1], " | ");
        const m = try term(parts.next() orelse return error.BadUnpackLine);
        const s = try term(parts.next() orelse return error.BadUnpackLine);
        if (parts.next() != null) return error.BadUnpackLine;
        lane.* = .{ .mag = m.mask, .mag_by = m.by, .sign = s.mask, .sign_by = s.by };
    }
    return out;
}

/// xnax_fp4_pair's half2 bits of byte `b`: the low nibble in .x, the high one in .y.
fn pairHalves(b: u32) [2]u16 {
    const mags = ((b & 0x77) *% 0x00200200) & 0x0E000E00;
    const signs = ((b & 0x88) *% 0x01001000) & 0x80008000;
    const h = mags | signs;
    return .{ @truncate(h), @truncate(h >> 16) };
}

/// The f16 bits of a word's eight values in store order: by xnax_fp4_pair (null) or by the shift lanes.
fn halves(v: u32, lanes: ?[4]Lane) [8]u16 {
    var out: [8]u16 = undefined;
    if (lanes) |ls| {
        for (ls, 0..) |l, i| {
            const h = shifted(v & l.mag, l.mag_by) | shifted(v & l.sign, l.sign_by);
            out[i] = @truncate(h);
            out[4 + i] = @truncate(h >> 16);
        }
    } else for (0..4) |k| {
        const p = pairHalves((v >> @intCast(8 * k)) & 0xFF);
        out[2 * k] = p[0];
        out[2 * k + 1] = p[1];
    }
    return out;
}

fn widen(h: u16) f32 {
    return @as(f16, @bitCast(h));
}

/// Metal's float to bfloat: round to nearest even, a NaN kept quiet.
fn bf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((b >> 16) | 0x40);
    return @truncate((b +% 0x7FFF +% ((b >> 16) & 1)) >> 16);
}

/// xnax_stage16's 16 bf16 values of `raw` at E8M0 `scode`, its unpack by xnax_fp4_pair (null) or by `lanes`.
fn stage16(raw: [2]u32, scode: u8, lanes: ?[4]Lane) [16]u16 {
    var out: [16]u16 = undefined;
    if (scode > 240) {
        if (scode == 255) return @splat(bf16(std.math.nan(f32)));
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
    for (raw, 0..) |v, w| for (halves(v, lanes), 0..) |h, i| {
        out[8 * w + i] = bf16(widen(h) * sc);
    };
    return out;
}

/// Nibble `n` at `pos` of a uint2, the other 15 positions a bijection of `n` each: all 16 values everywhere.
fn planted(n: u4, pos: u5) [2]u32 {
    var raw: [2]u32 = .{ 0, 0 };
    for (0..16) |j| {
        const nib: u32 = if (j == pos) n else (@as(u32, n) + 7 * @as(u32, @intCast(j)) + 3) & 0xF;
        raw[j / 8] |= nib << @intCast(4 * (j % 8));
    }
    return raw;
}

const Case = struct { scode: u8, nibble: u4, pos: u5 };

/// The first (scode, nibble, position) whose f16 or bf16 bits differ between the two unpacks; null: none of 65536.
fn firstMismatch(lanes: [4]Lane) ?Case {
    for (0..256) |s| for (0..16) |n| for (0..16) |p| {
        const c: Case = .{ .scode = @intCast(s), .nibble = @intCast(n), .pos = @intCast(p) };
        const raw = planted(c.nibble, c.pos);
        for (raw) |v| if (!std.mem.eql(u16, &halves(v, null), &halves(v, lanes))) return c;
        if (!std.mem.eql(u16, &stage16(raw, c.scode, null), &stage16(raw, c.scode, lanes))) return c;
    };
    return null;
}

test "xnax unpack: the kernel runs the shift-only lines, its fallback and nan paths keep xnax_fp4_pair" {
    const src = sources.dsv41.xnax;
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, src, shift_unpack));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, src, pair_unpack));
    try std.testing.expect(std.mem.indexOf(u8, src, "  const uint mags = ((b & 0x77u) * 0x00200200u) & 0x0E000E00u;\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "  const uint signs = ((b & 0x88u) * 0x01001000u) & 0x80008000u;\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "const float2 p = xnax_fp4_pair((v >> (8u * b)) & 0xFFu);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "if (scode > 240u) {\n    if (scode == 255u) {") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "const float sc = as_type<float>((uint(scode) + 14u) << 23);") != null);
}

test "xnax unpack: all 16 nibbles at all 16 positions and all 256 scale codes give the same f16 and bf16 bits" {
    const lanes = try kernelLanes(sources.dsv41.xnax);
    try std.testing.expectEqual(@as(?Case, null), firstMismatch(lanes));
    // -0 (nibble 8) stays -0 at every scale but 255's nan, through the shift lanes and the fallback alike
    for (0..255) |s| {
        const out = stage16(planted(8, 0), @intCast(s), lanes);
        try std.testing.expectEqual(@as(u16, 0x8000), out[0]);
    }
    try std.testing.expectEqual(@as(u16, 0x8000), halves(0x8, lanes)[0]);
    try std.testing.expectEqual(@as(u16, 0x7FC0), stage16(planted(3, 5), 255, lanes)[5]);
}

test "xnax unpack: every 16-bit pattern in either half of a word gives the same f16 bits" {
    const lanes = try kernelLanes(sources.dsv41.xnax);
    for (0..1 << 16) |i| {
        const u: u32 = @intCast(i);
        for ([_]u32{ u | ((u ^ 0x5A3C) << 16), (u << 16) | (u ^ 0xC3A5) }) |v|
            try std.testing.expectEqualSlices(u16, &halves(v, null), &halves(v, lanes));
    }
}

test "xnax unpack: a planted wrong shift or mask in any lane is a mismatch" {
    const lanes = try kernelLanes(sources.dsv41.xnax);
    for (0..4) |i| for ([_]i8{ -1, 1 }) |d| {
        var bad = lanes;
        bad[i].mag_by += d;
        try std.testing.expect(firstMismatch(bad) != null);
        bad = lanes;
        bad[i].sign_by += d;
        try std.testing.expect(firstMismatch(bad) != null);
    };
    var swapped = lanes;
    std.mem.swap(Lane, &swapped[1], &swapped[2]);
    try std.testing.expect(firstMismatch(swapped) != null);
    var narrow = lanes;
    narrow[3].mag &= 0x30003000;
    try std.testing.expect(firstMismatch(narrow) != null);
    try std.testing.expectError(error.BadUnpackLine, kernelLanes("const float2 p04 = float2(as_type<half2>((v)))"));
}
