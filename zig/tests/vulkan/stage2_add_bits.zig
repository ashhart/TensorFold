// Host ports of binary_vec.comp's bf16 add: main's (TF_VULKAN_BF16_ADD_FIX unset or 0) and -DBF16_ADD_FIX's (1).
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;

fn f(h: u32) f32 {
    return @bitCast((h & 0xffff) << 16);
}

/// GLSL findMSB: the highest set bit, -1 for zero.
fn msb(x: u32) i32 {
    return 31 - @as(i32, @clz(x));
}

/// binary_vec's f32_to_bf16 on F32 bits: RNE by the carry trick, a NaN keeps its class with the quiet bit set.
pub fn store(u: u32) u16 {
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// main's bf16_add_bits; null where its GLSL is undefined (a shift of 32 or more that decides the result).
pub fn mainAdd(ha: u32, hb: u32) ?u32 {
    const ea = (ha >> 7) & 0xff;
    const eb = (hb >> 7) & 0xff;
    if (ea > 36 or eb > 36) return @as(u32, @bitCast(f(ha) + f(hb)));
    const siga: u32 = if (ea == 0) ha & 0x7f else 0x80 | (ha & 0x7f);
    const sigb: u32 = if (eb == 0) hb & 0x7f else 0x80 | (hb & 0x7f);
    const sha: u32 = if (ea == 0) 16 else ea + 15;
    const shb: u32 = if (eb == 0) 16 else eb + 15;
    if (sha > 31 or shb > 31) return null;
    // u32 shifts drop high bits and i32 adds wrap, as SPIR-V's do: 0x0500 + 0x0500 sums to zero here.
    var va: i32 = @bitCast(siga << @intCast(sha));
    var vb: i32 = @bitCast(sigb << @intCast(shb));
    if (ha & 0x8000 != 0) va = -%va;
    if (hb & 0x8000 != 0) vb = -%vb;
    const sum = va +% vb;
    if (sum == 0) return if ((ha & hb) & 0x8000 != 0) 0x80000000 else 0;
    const sgn: u32 = if (sum < 0) 0x80000000 else 0;
    const mag: u32 = @abs(sum); // two's complement: abs of the minimum int is itself, read as 2^31
    const p = msb(mag);
    if (p < 23) return sgn | mag;
    var efield: u32 = @intCast(p - 22);
    var keep = mag >> @intCast(p - 23);
    const rem = mag & ((@as(u32, 1) << @intCast(p - 23)) - 1);
    // At p == 23 main shifts by uint(-1) for halfway; only an odd kept bit lets that undefined value matter.
    if (p == 23) return if (keep & 1 != 0) null else sgn | (efield << 23) | (keep & 0x7fffff);
    const halfway = @as(u32, 1) << @intCast(p - 24);
    if (rem > halfway or (rem == halfway and keep & 1 != 0)) {
        keep += 1;
        if (keep == 1 << 24) {
            keep >>= 1;
            efield += 1;
        }
    }
    return sgn | (efield << 23) | (keep & 0x7fffff);
}

/// The hardware f32 add; `ftz` flushes subnormal inputs and result, the most a driver may do without DenormPreserve.
fn hwAdd(ha: u32, hb: u32, ftz: bool) u32 {
    const s = flushed(flushed(f(ha), ftz) + flushed(f(hb), ftz), ftz);
    return @bitCast(s);
}

fn flushed(x: f32, ftz: bool) f32 {
    return if (ftz and x != 0 and @abs(x) < std.math.floatMin(f32)) std.math.copysign(@as(f32, 0), x) else x;
}

fn packF32(sgn: u32, mag: u32, shift: u32) u32 {
    var p = msb(mag);
    const s: i32 = @intCast(shift);
    if (p < 23 - s) return sgn | ((mag << @intCast(shift)) & 0x7fffff);
    var keep: u32 = if (p > 23) mag >> @intCast(p - 23) else mag << @intCast(23 - p);
    var rem: u32 = 0;
    var halfway: u32 = 0;
    if (p > 23) {
        rem = mag & ((@as(u32, 1) << @intCast(p - 23)) - 1);
        halfway = @as(u32, 1) << @intCast(p - 24);
    }
    if (rem > halfway or (halfway != 0 and rem == halfway and keep & 1 != 0)) {
        keep += 1;
        if (keep == 1 << 24) {
            keep >>= 1;
            p += 1;
        }
    }
    return sgn | (@as(u32, @intCast(p - 22 + s)) << 23) | (keep & 0x7fffff);
}

fn addMixed(hn: u32, hs: u32) u32 {
    const en = (hn >> 7) & 0xff;
    if (en == 0) return (hs & 0xffff) << 16;
    var hnf = (hn & 0xffff) << 16;
    if (en == 0xff or en >= 26) return hnf;
    if (en == 25) {
        if ((hn ^ hs) & 0x8000 != 0 and hn & 0x7f == 0 and hs & 0x7f > 64) hnf -= 1;
        return hnf;
    }
    var t: i32 = @intCast((0x80 | (hn & 0x7f)) << @intCast(en - 1));
    const m: i32 = @intCast(hs & 0x7f);
    t += if ((hn ^ hs) & 0x8000 != 0) -m else m;
    return packF32((hn & 0x8000) << 16, @intCast(t), 16);
}

/// -DBF16_ADD_FIX's bf16_add_bits, its one hardware add run with or without flush-to-zero.
pub fn fixAdd(ha: u32, hb: u32, ftz: bool) u32 {
    const ea = (ha >> 7) & 0xff;
    const eb = (hb >> 7) & 0xff;
    const a_sub = ea == 0 and ha & 0x7f != 0;
    const b_sub = eb == 0 and hb & 0x7f != 0;
    if (a_sub != b_sub) return addMixed(if (a_sub) hb else ha, if (a_sub) ha else hb);
    if (ea > 7 or eb > 7) {
        if ((ha ^ hb) & 0x8000 == 0 or ea > 8 or eb > 8) return hwAdd(ha, hb, ftz);
    }
    const siga: u32 = if (ea == 0) ha & 0x7f else 0x80 | (ha & 0x7f);
    const sigb: u32 = if (eb == 0) hb & 0x7f else 0x80 | (hb & 0x7f);
    var va: i32 = @intCast(siga << @intCast(if (ea == 0) 16 else ea + 15));
    var vb: i32 = @intCast(sigb << @intCast(if (eb == 0) 16 else eb + 15));
    if (ha & 0x8000 != 0) va = -va;
    if (hb & 0x8000 != 0) vb = -vb;
    const sum = va + vb;
    if (sum == 0) return if ((ha & hb) & 0x8000 != 0) 0x80000000 else 0;
    return packF32(if (sum < 0) 0x80000000 else 0, @abs(sum), 0);
}

/// The corrected oracle: IEEE f32 add on the host, one RNE bf16 store.
pub fn oracle(ha: u16, hb: u16) u16 {
    return c.toBf16(c.fromBf16(ha) + c.fromBf16(hb));
}

const testing = std.testing;

/// Exact bits for a finite want, the class for a nonfinite one (NaN payloads vary by driver).
fn expectSame(want: u16, got: u16) !void {
    if (std.math.isFinite(c.fromBf16(want))) return testing.expectEqual(want, got);
    try testing.expectEqual(c.classOf(c.fromBf16(want)), c.classOf(c.fromBf16(got)));
}

fn fixed(ha: u16, hb: u16, ftz: bool) u16 {
    return store(fixAdd(ha, hb, ftz));
}

test "the corrected add hits the oracle at the reviewed edges, with or without flush-to-zero" {
    const edges = [_][3]u16{
        .{ 0x0500, 0x0500, 0x0580 }, // exponent 10 doubled: main wraps to +0
        .{ 0x0400, 0x83ff, 0x0040 }, // exponent-8 cancellation to 2^-127, an F32 subnormal
        .{ 0x83ff, 0x0400, 0x0040 },
        .{ 0x8400, 0x03ff, 0x8040 },
        .{ 0x0400, 0x0041, 0x0401 }, // normal + subnormal, both orders
        .{ 0x0041, 0x0400, 0x0401 },
        .{ 0x0080, 0x8001, 0x007f }, // min normal - min subnormal, both orders
        .{ 0x8001, 0x0080, 0x007f },
        .{ 0x0c80, 0x807f, 0x0c80 }, // exponent 25 against the largest subnormal rounds back
        .{ 0x0000, 0x8000, 0x0000 }, // signed zeros
        .{ 0x8000, 0x0000, 0x0000 },
        .{ 0x8000, 0x8000, 0x8000 },
        .{ 0x8000, 0x0001, 0x0001 }, // a zero leaves a subnormal unchanged
        .{ 0x0000, 0x8001, 0x8001 },
        .{ 0x7f80, 0x3f80, 0x7f80 }, // nonfinite classes
        .{ 0xff80, 0x0001, 0xff80 },
        .{ 0x7f80, 0xff80, 0x7fc0 },
        .{ 0x7fc0, 0x0001, 0x7fc0 },
        .{ 0x7f7f, 0x7f7f, 0x7f80 },
        .{ 0xff7f, 0xff7f, 0xff80 },
    };
    for (edges) |e| {
        try expectSame(e[2], oracle(e[0], e[1]));
        try expectSame(e[2], fixed(e[0], e[1], false));
        try expectSame(e[2], fixed(e[0], e[1], true));
    }
}

test "the corrected add equals the oracle on every pair of small, boundary and nonfinite operands, flushing or not" {
    const exps = [_]u16{ 0, 1, 7, 8, 9, 10, 17, 24, 25, 26, 127, 255 };
    var values: [exps.len * 256]u16 = undefined;
    for (exps, 0..) |e, i| for (0..256) |j| {
        values[i * 256 + j] = @intCast((j & 0x80) << 8 | @as(usize, e) << 7 | (j & 0x7f));
    };
    for (values) |a| for (values) |b| {
        const want = oracle(a, b);
        try expectSame(want, fixed(a, b, false));
        try expectSame(want, fixed(a, b, true));
    };
}

test "main's add, the TF_VULKAN_BF16_ADD_FIX=0 baseline, is defined on every fixture pair and wraps 0x0500 + 0x0500 to +0" {
    const fx = @import("stage2_fixture_ops.zig");
    try testing.expectEqual(@as(?u32, 0), mainAdd(0x0500, 0x0500));
    try testing.expect(oracle(0x0500, 0x0500) != store(mainAdd(0x0500, 0x0500).?));
    for (fx.class_pairs, 0..) |pair, i| {
        const got = store(mainAdd(pair[0], pair[1]) orelse return error.MainUndefined);
        // main shipped the first twenty pairs and met the oracle on each
        if (i < 20) try expectSame(oracle(pair[0], pair[1]), got);
    }
    // The fixture's flag-off wants are main's bytes; only the flag-on wants are the corrected oracle.
    const off = try fx.Add.initFor(testing.allocator, fx.add_cases[2], 0x57b0, false);
    defer off.deinit();
    const on = try fx.Add.initFor(testing.allocator, fx.add_cases[2], 0x57b0, true);
    defer on.deinit();
    for (fx.class_pairs, 0..) |pair, i| {
        try testing.expectEqual(store(mainAdd(pair[0], pair[1]).?), off.want[i]);
        try testing.expectEqual(oracle(pair[0], pair[1]), on.want[i]);
        if (pair[0] == 0x0500 and pair[1] == 0x0500) try testing.expectEqual([2]u16{ 0x0000, 0x0580 }, [2]u16{ off.want[i], on.want[i] });
    }
}

test "the nearest-even store rewrite keeps main's carry-trick bits for every kept and dropped half" {
    const old = struct {
        fn bf16(bits: u32) u16 {
            return @truncate((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
        }
    };
    const new = struct {
        fn bf16(bits: u32) u16 {
            var kept = bits >> 16;
            const dropped = bits & 0xffff;
            if (dropped > 0x8000 or (dropped == 0x8000 and kept & 1 != 0)) kept += 1;
            return @truncate(kept);
        }
    };
    // Every dropped half against an even and an odd kept half, then every kept half at the rounding edges.
    for (0..0x10000) |d| for ([_]u32{ 0x3f80, 0x3f81 }) |k| {
        const bits = k << 16 | @as(u32, @intCast(d));
        try testing.expectEqual(old.bf16(bits), new.bf16(bits));
    };
    for (0..0x10000) |k| for ([_]u32{ 0, 0x7fff, 0x8000, 0x8001, 0xffff }) |d| {
        const bits = @as(u32, @intCast(k)) << 16 | d;
        if ((bits & 0x7fffffff) > 0x7f800000) continue; // NaNs take the shared quiet-bit branch
        try testing.expectEqual(old.bf16(bits), new.bf16(bits));
    };
}
